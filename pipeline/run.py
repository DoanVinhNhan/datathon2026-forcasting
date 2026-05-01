"""
Two-Phase Hierarchical Revenue Forecasting — main pipeline entry point.

Pipeline overview
-----------------
The pipeline is structured as five sequential stages, each delegating to the
appropriate sub-package:

1. **Data ingestion** (:mod:`data.loader`) — load and validate all raw CSVs.

2. **Walk-forward cross-validation** (:mod:`evaluation.cross_validation`) —
   two temporally-ordered folds (P1 = 2021, P1 = 2022) that mirror the
   two-phase autoregressive inference structure.  CV is executed on
   historical data only and serves as the primary model-quality gate.

3. **Final model training** (:mod:`models.trainer`) — re-train on the full
   historical period with TME maps derived from all available training data.

4. **Hierarchical reconciliation** — scale daily predictions to match monthly
   forecasts using a proportional (top-down) MinTrace-simplified approach.
   This dramatically reduces accumulation bias across the 18-month horizon.

5. **Post-processing (Recovery Scaling)** — apply a data-driven momentum factor
   to compensate for the low-base effect in the post-COVID recovery regime.

6. **COGS modelling and submission assembly** — predict the daily COGS margin,
   apply COGS ≤ Revenue constraints, and write ``submission.csv``.

Temporal integrity guarantees
------------------------------
* All lag features use a minimum offset of 365 days (daily) / 12 months
  (monthly), ensuring zero look-ahead contamination.
* TME maps are always computed on the training-only partition before being
  applied to forecast rows.
* Phase-2 autoregressive lags consume Phase-1 *predictions*, not actuals,
  replicating real-world deployment conditions during CV.

Usage
-----
    python pipeline/run.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from config import (
    OUT_DIR,
    PRED_START,
    PRED_END,
    TRAIN_END,
    LGBM_MONTHLY_PARAMS,
    LGBM_DAILY_PARAMS,
    CV_P1_YEARS,
)
from data import load_all
from features import (
    compute_tme_maps,
    build_monthly_features,
    build_daily_features,
    build_cogs_features,
    MONTHLY_FEATS,
    DAILY_BASE_FEATS,
    COGS_FEATS,
)
from models import (
    train_monthly_model,
    train_daily_model,
    train_cogs_model,
    predict_revenue,
    predict_margin,
)
from evaluation import (
    run_walk_forward_cv,
    reconcile_daily_to_monthly,
)
from post_processing.processor import apply_recovery_scaling


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------



def _print_submission_summary(submission: pd.DataFrame) -> None:
    """Print a formatted summary of the assembled submission DataFrame."""
    avg_margin = (
        (submission["Revenue"] - submission["COGS"]) / submission["Revenue"]
    ).mean()
    print("\n" + "=" * 65)
    print(f"  ✓ Submission written  ({len(submission)} rows)")
    print(f"  Date range   : {submission['Date'].min()} → {submission['Date'].max()}")
    print(f"  Revenue mean : {submission['Revenue'].mean():>14,.2f} VND")
    print(f"  Revenue min  : {submission['Revenue'].min():>14,.2f} VND")
    print(f"  Revenue max  : {submission['Revenue'].max():>14,.2f} VND")
    print(f"  COGS mean    : {submission['COGS'].mean():>14,.2f} VND")
    print(f"  Avg margin   : {avg_margin * 100:.2f}%")
    print("=" * 65)


def _print_feature_importance(
    model,
    feature_names: list[str],
    top_n: int = 30,
) -> None:
    """Print the top-*n* feature importances of a fitted LightGBM model."""
    fi = (
        pd.Series(model.feature_importances_, index=feature_names)
        .sort_values(ascending=False)
    )
    print("\n" + "=" * 65)
    print("  FEATURE IMPORTANCE (daily model — top " + str(top_n) + ")")
    print("=" * 65)
    for feat, imp in fi.head(top_n).items():
        print(f"    {feat:<35}: {imp}")


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def run() -> None:
    """Execute the full forecasting pipeline end-to-end.

    Stages executed (in order):

    1. Data ingestion and integrity validation.
    2. Walk-forward cross-validation (reporting only; does not affect
       final model parameters).
    3. Final model training with TME maps derived from all training data.
    4. Autoregressive Phase-1 and Phase-2 inference.
    5. Hierarchical reconciliation (daily → monthly alignment).
    6. COGS margin modelling and final submission assembly.
    """
    print("=" * 65)
    print("  Two-Phase Hierarchical Revenue Forecasting Pipeline")
    print(f"  Horizon : {PRED_START.date()} → {PRED_END.date()}")
    print("=" * 65)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Data ingestion ─────────────────────────────────────────────────
    print("\n[1/6] Loading data …")
    dataset = load_all()
    sales = dataset.sales

    # ── 2. Cross-validation ───────────────────────────────────────────────
    print("\n[2/6] Running walk-forward cross-validation …")
    run_walk_forward_cv(sales, p1_years=CV_P1_YEARS)

    # ── 3. Final model training ───────────────────────────────────────────
    print("\n[3/6] Training final models …")
    final_tme_maps = compute_tme_maps(sales)

    # Scaffold future months for lag indexing
    sales_ext = pd.concat(
        [sales, pd.DataFrame({"Date": pd.date_range("2023-01-01", "2024-07-01")})],
        ignore_index=True,
    )

    # Monthly model — Phase 1
    m_final = build_monthly_features(
        sales_ext, tme_map=final_tme_maps["month_monthly"]
    )
    m_final_train = m_final[m_final["year"] <= 2022].dropna(
        subset=MONTHLY_FEATS + ["log_rev"]
    )
    monthly_model, m_sc = train_monthly_model(
        m_final_train[MONTHLY_FEATS], m_final_train["log_rev"], LGBM_MONTHLY_PARAMS
    )

    # Monthly predictions — Phase 1 (2023)
    monthly_preds: dict[tuple[int, int], float] = {}
    for mo in range(1, 13):
        row = m_final[(m_final["year"] == 2023) & (m_final["month"] == mo)]
        if len(row) > 0:
            monthly_preds[(2023, mo)] = float(
                predict_revenue(monthly_model, row[MONTHLY_FEATS], m_sc)[0]
            )

    # Monthly model — Phase 2 (recursive: 2023 predictions as lag inputs)
    m_final2 = build_monthly_features(
        sales_ext,
        lag12_override=monthly_preds,
        tme_map=final_tme_maps["month_monthly"],
    )
    monthly_model2, m_sc2 = train_monthly_model(
        m_final_train[MONTHLY_FEATS], m_final_train["log_rev"], LGBM_MONTHLY_PARAMS
    )
    for mo in range(1, 8):
        row = m_final2[(m_final2["year"] == 2024) & (m_final2["month"] == mo)]
        if len(row) > 0:
            monthly_preds[(2024, mo)] = float(
                predict_revenue(monthly_model2, row[MONTHLY_FEATS], m_sc2)[0]
            )

    # Daily model
    df_final = build_daily_features(sales, tme_maps=final_tme_maps)
    df_final_train = df_final[df_final["Date"] <= TRAIN_END].dropna(
        subset=DAILY_BASE_FEATS + ["Revenue"]
    )
    daily_model, d_sc = train_daily_model(
        df_final_train[DAILY_BASE_FEATS],
        np.log(df_final_train["Revenue"].replace(0, 1)),
        LGBM_DAILY_PARAMS,
    )

    # ── 4. Inference ──────────────────────────────────────────────────────
    print("\n[4/6] Generating daily predictions …")

    p1_dates = pd.date_range("2023-01-01", "2023-12-31")
    df_p1_ext = build_daily_features(
        pd.concat([sales, pd.DataFrame({"Date": p1_dates})], ignore_index=True),
        tme_maps=final_tme_maps,
    )
    p1_rows = df_p1_ext[df_p1_ext["Date"].isin(p1_dates)].dropna(subset=DAILY_BASE_FEATS)
    p1_preds = dict(zip(
        p1_rows["Date"],
        predict_revenue(daily_model, p1_rows[DAILY_BASE_FEATS], d_sc),
    ))

    p2_dates = pd.date_range("2024-01-01", "2024-07-01")
    df_p2_ext = build_daily_features(
        pd.concat(
            [sales, pd.DataFrame({"Date": p1_dates.union(p2_dates)})],
            ignore_index=True,
        ),
        daily_override=p1_preds,
        tme_maps=final_tme_maps,
    )
    p2_rows = df_p2_ext[df_p2_ext["Date"].isin(p2_dates)].dropna(subset=DAILY_BASE_FEATS)
    p2_preds = dict(zip(
        p2_rows["Date"],
        predict_revenue(daily_model, p2_rows[DAILY_BASE_FEATS], d_sc),
    ))

    all_daily_preds = {**p1_preds, **p2_preds}

    # ── 5. Hierarchical reconciliation ────────────────────────────────────
    print("\n[5/6] Applying hierarchical reconciliation (monthly → daily) …")
    all_daily_preds = reconcile_daily_to_monthly(all_daily_preds, monthly_preds)

    # ── Post-processing (Recovery Scaling) ───────────────────────────────
    # Apply regime-aware scaling based on historical potential vs recent baseline
    df_all_preds = pd.DataFrame({"Date": list(all_daily_preds.keys()), "Revenue": list(all_daily_preds.values())})
    df_all_preds, recovery_factor = apply_recovery_scaling(df_all_preds, sales)
    all_daily_preds = dict(zip(df_all_preds["Date"], df_all_preds["Revenue"]))
    print(f"\n[Post-Processing] Applied Recovery Factor: {recovery_factor:.4f}")

    # ── 6. COGS model + submission assembly ───────────────────────────────
    print("\n[6/6] Training COGS model and assembling submission …")

    sales_cogs = build_cogs_features(sales)
    cogs_train = (
        sales_cogs[sales_cogs["Date"] <= TRAIN_END]
        .dropna(subset=COGS_FEATS + ["margin"])
        .pipe(lambda df: df[df["Revenue"] > 0])
        .copy()
    )
    cogs_train["log_margin"] = np.log(cogs_train["margin"])

    cogs_params = {**LGBM_MONTHLY_PARAMS, "n_estimators": 1000}
    cogs_model, cogs_smear = train_cogs_model(
        cogs_train[COGS_FEATS], cogs_train["log_margin"], cogs_params
    )

    # Extend COGS feature matrix with Revenue predictions for lag computation
    future_cogs_dates = pd.date_range("2023-01-01", "2024-07-01")
    future_cogs_base = pd.DataFrame({
        "Date":    future_cogs_dates,
        "Revenue": [all_daily_preds.get(d, np.nan) for d in future_cogs_dates],
        "COGS":    np.nan,
    })
    cogs_ext = build_cogs_features(
        pd.concat([sales[["Date", "Revenue", "COGS"]], future_cogs_base], ignore_index=True)
    )
    sub_cogs_rows = cogs_ext[
        (cogs_ext["Date"] >= PRED_START) & (cogs_ext["Date"] <= PRED_END)
    ].copy()
    sub_cogs_rows["margin_pred"] = predict_margin(
        cogs_model, sub_cogs_rows[COGS_FEATS], cogs_smear
    )
    cogs_daily = dict(zip(
        sub_cogs_rows["Date"],
        sub_cogs_rows["Revenue"] * sub_cogs_rows["margin_pred"],
    ))

    # Assemble submission
    pred_dates = pd.date_range(PRED_START, PRED_END)
    rows = [
        {"Date": d.date(),
         "Revenue": all_daily_preds.get(d, np.nan),
         "COGS": cogs_daily.get(d, np.nan)}
        for d in pred_dates
    ]
    submission = pd.DataFrame(rows).dropna()

    # Enforce COGS ≤ Revenue (business constraint)
    submission["COGS"] = np.minimum(submission["COGS"], submission["Revenue"] * 0.98)

    out_path = OUT_DIR / "submission.csv"
    submission.to_csv(out_path, index=False)

    _print_submission_summary(submission)
    _print_feature_importance(daily_model, DAILY_BASE_FEATS)


# ---------------------------------------------------------------------------
# Script entry
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run()
