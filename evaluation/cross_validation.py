"""
Model evaluation — metrics and walk-forward cross-validation.

Walk-forward cross-validation
------------------------------
Standard k-fold CV is inappropriate for time-series data because random
splits contaminate the training set with future information.  This module
implements a **walk-forward** (expanding-window) CV scheme that mirrors the
exact two-phase inference procedure used at submission time:

* **Phase 1** — forecast the full calendar year ``phase1_val_year`` using
  only data prior to that year.
* **Phase 2** — forecast Jan–Jul of ``phase1_val_year + 1`` using Phase-1
  predictions as autoregressive lag inputs (recursive strategy).

This design guarantees:

1. No look-ahead bias: the training window never overlaps the validation
   window.
2. Regime awareness: each fold's TME maps are derived exclusively from its
   own training window, preventing global statistics from leaking across
   folds.
3. Structural alignment: the CV folds exercise the same autoregressive
   roll-forward logic and **post-processing recovery scaling** as final 
   inference, so CV metrics are a faithful proxy for submission performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
)

from config import LGBM_MONTHLY_PARAMS, LGBM_DAILY_PARAMS, TRAIN_END
from features import (
    compute_tme_maps,
    build_monthly_features,
    build_daily_features,
    MONTHLY_FEATS,
    DAILY_BASE_FEATS,
)
from models import (
    train_monthly_model,
    train_daily_model,
    predict_revenue,
)
from post_processing.processor import apply_recovery_scaling


# ---------------------------------------------------------------------------
# Reconciliation logic
# ---------------------------------------------------------------------------

def reconcile_daily_to_monthly(
    all_daily_preds: dict[pd.Timestamp, float],
    monthly_preds: dict[tuple[int, int], float],
    verbose: bool = False,
) -> dict[pd.Timestamp, float]:
    """Proportionally scale daily predictions to match monthly totals.

    Only applies reconciliation to months where all days are present in 
    *all_daily_preds* to prevent massive inflation in partial months (e.g. July).
    """
    reconciled = dict(all_daily_preds)
    
    if verbose:
        print("\n    [Reconciliation Debug]")
        print("    Month    | Daily Sum (M) | Monthly Fcst (M) | Scale Factor")
        print("    ---------|---------------|------------------|-------------")

    for (yr, mo), monthly_total in monthly_preds.items():
        # Get date range for the specific month
        start_date = pd.Timestamp(f"{yr}-{mo:02d}-01")
        total_days = start_date.days_in_month
        dates_in_month = pd.date_range(start_date, periods=total_days)
        
        day_preds = {d: reconciled[d] for d in dates_in_month if d in reconciled}
        n_days = len(day_preds)
        
        if n_days == 0:
            continue
            
        raw_sum = sum(day_preds.values())
        
        # CRITICAL FIX: Only reconcile if we have most of the month
        # If we only have 1 day (like July 1st), scaling to the full month is wrong.
        if n_days < total_days:
            # Proportional target: Scale the monthly forecast to the available days
            target = monthly_total * (n_days / total_days)
        else:
            target = monthly_total
            
        if raw_sum > 0:
            scale = target / raw_sum
            
            if verbose:
                print(f"    {yr}-{mo:02d}  | {raw_sum/1e6:13.2f} | {target/1e6:16.2f} | {scale:11.4f}")
                
            for d in day_preds:
                reconciled[d] *= scale
                
    return reconciled


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_metrics(
    actual: np.ndarray | pd.Series,
    predicted: np.ndarray | list,
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE, and R² for a set of predictions.

    Parameters
    ----------
    actual:
        Ground-truth revenue values.
    predicted:
        Model predictions aligned with *actual*.

    Returns
    -------
    dict[str, float]
        Keys: ``"mape"``, ``"mae"``, ``"rmse"``, ``"r2"``.
        MAPE is expressed as a fraction (multiply by 100 for percentage).
    """
    y_true = np.asarray(actual)
    y_pred = np.asarray(predicted)

    mape = float(mean_absolute_percentage_error(y_true, y_pred))
    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    r2   = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0

    return {"mape": mape, "mae": mae, "rmse": rmse, "r2": r2}


# ---------------------------------------------------------------------------
# Walk-forward CV fold
# ---------------------------------------------------------------------------

def run_cv_fold(
    phase1_val_year: int,
    sales_df: pd.DataFrame,
    verbose: bool = True,
    monthly_params: dict | None = None,
    daily_params: dict | None = None,
) -> dict[str, float]:
    """Execute a single walk-forward CV fold.

    Parameters
    ----------
    phase1_val_year:
        Calendar year treated as the Phase-1 validation window.
        Phase-2 validation covers Jan–Jul of ``phase1_val_year + 1``.
    sales_df:
        Full historical sales DataFrame (all years up to ``TRAIN_END``).
        The function internally restricts the training partition to rows
        before *phase1_val_year*.
    verbose:
        Print per-fold metric summary when ``True``.
    monthly_params:
        Override for ``LGBM_MONTHLY_PARAMS``.
    daily_params:
        Override for ``LGBM_DAILY_PARAMS``.

    Returns
    -------
    dict[str, float]
        Metric dictionary with keys
        ``"p1_mape"``, ``"p1_mae"``, ``"p1_rmse"``, ``"p1_r2"``,
        ``"p2_mape"``, ``"p2_mae"``, ``"p2_rmse"``, ``"p2_r2"``.
        Phase-2 metrics are ``np.nan`` when no actual Phase-2 data exist
        within *sales_df* (e.g. the fold extends beyond TRAIN_END).
    """
    phase2_val_year = phase1_val_year + 1
    train_sales = sales_df[sales_df["Date"].dt.year < phase1_val_year]

    # Use provided params or fall back to defaults
    m_params = monthly_params or LGBM_MONTHLY_PARAMS
    d_params = daily_params or LGBM_DAILY_PARAMS

    # Derive TME maps from training partition only (no leakage)
    tme_maps = compute_tme_maps(train_sales)

    p1_dates = pd.date_range(f"{phase1_val_year}-01-01",   f"{phase1_val_year}-12-31")
    p2_dates = pd.date_range(f"{phase2_val_year}-01-01",   f"{phase2_val_year}-07-01")

    # ── Phase-1: monthly model ────────────────────────────────────────────
    m_cv = build_monthly_features(sales_df, tme_map=tme_maps["month_monthly"])
    mdf_train = m_cv[m_cv["year"] < phase1_val_year].dropna(
        subset=MONTHLY_FEATS + ["log_rev"]
    )
    m_mod, m_sc = train_monthly_model(
        mdf_train[MONTHLY_FEATS], mdf_train["log_rev"], m_params
    )

    p1_monthly_preds: dict[tuple[int, int], float] = {}
    for mo in range(1, 13):
        row = m_cv[(m_cv["year"] == phase1_val_year) & (m_cv["month"] == mo)]
        if len(row) > 0:
            p1_monthly_preds[(phase1_val_year, mo)] = float(
                predict_revenue(m_mod, row[MONTHLY_FEATS], m_sc)[0]
            )

    # ── Phase-2: monthly model (recursive — uses Phase-1 predictions) ─────
    m_cv2 = build_monthly_features(
        sales_df,
        lag12_override=p1_monthly_preds,
        tme_map=tme_maps["month_monthly"],
    )
    mdf_train2 = m_cv2[m_cv2["year"] < phase1_val_year].dropna(
        subset=MONTHLY_FEATS + ["log_rev"]
    )
    m_mod2, m_sc2 = train_monthly_model(
        mdf_train2[MONTHLY_FEATS], mdf_train2["log_rev"], m_params
    )

    p2_monthly_preds: dict[tuple[int, int], float] = {}
    for mo in range(1, 8):
        row = m_cv2[(m_cv2["year"] == phase2_val_year) & (m_cv2["month"] == mo)]
        if len(row) > 0:
            p2_monthly_preds[(phase2_val_year, mo)] = float(
                predict_revenue(m_mod2, row[MONTHLY_FEATS], m_sc2)[0]
            )

    # ── Daily model ───────────────────────────────────────────────────────
    df_cv = build_daily_features(sales_df, tme_maps=tme_maps)
    df_train_daily = df_cv[df_cv["year"] < phase1_val_year].dropna(
        subset=DAILY_BASE_FEATS + ["Revenue"]
    )
    d_mod, d_sc = train_daily_model(
        df_train_daily[DAILY_BASE_FEATS],
        np.log(df_train_daily["Revenue"].replace(0, 1)),
        d_params,
    )

    # Phase-1 daily predictions
    df_p1_val = df_cv[df_cv["Date"].dt.year == phase1_val_year].dropna(
        subset=DAILY_BASE_FEATS
    )
    p1_daily_dict: dict[pd.Timestamp, float] = {}
    if len(df_p1_val) > 0:
        p1_raw = predict_revenue(d_mod, df_p1_val[DAILY_BASE_FEATS], d_sc)
        p1_daily_dict = dict(zip(df_p1_val["Date"], p1_raw))

    # Phase-2 daily predictions (lag inputs replaced by Phase-1 actuals)
    df_p2_cv = build_daily_features(
        sales_df, daily_override=p1_daily_dict, tme_maps=tme_maps
    )
    df_p2_val = df_p2_cv[
        (df_p2_cv["Date"].dt.year == phase2_val_year)
        & (df_p2_cv["Date"] <= p2_dates.max())
    ].dropna(subset=DAILY_BASE_FEATS)
    p2_daily_dict: dict[pd.Timestamp, float] = {}
    if len(df_p2_val) > 0:
        p2_daily_dict = dict(zip(
            df_p2_val["Date"],
            predict_revenue(d_mod, df_p2_val[DAILY_BASE_FEATS], d_sc),
        ))

    # ── Hierarchical Reconciliation ───────────────────────────────────────
    # Apply top-down reconciliation to match monthly forecasts
    all_monthly_preds = {**p1_monthly_preds, **p2_monthly_preds}
    all_daily_preds = {**p1_daily_dict, **p2_daily_dict}
    
    reconciled_daily = reconcile_daily_to_monthly(
        all_daily_preds, all_monthly_preds, verbose=verbose
    )
    
    # Update dictionaries with reconciled values for metric calculation
    p1_daily_dict = {d: reconciled_daily[d] for d in p1_dates if d in reconciled_daily}
    p2_daily_dict = {d: reconciled_daily[d] for d in p2_dates if d in reconciled_daily}

    # ── Post-processing (Regime-aware recovery scaling) ───────────────────
    # We apply PP here to ensure CV metrics reflect the final refined strategy
    # Note: apply_recovery_scaling uses historical data available up to train_sales
    df_p1_final = pd.DataFrame({"Date": list(p1_daily_dict.keys()), "Revenue": list(p1_daily_dict.values())})
    df_p1_final, _ = apply_recovery_scaling(df_p1_final, train_sales)
    p1_daily_dict = dict(zip(df_p1_final["Date"], df_p1_final["Revenue"]))

    df_p2_final = pd.DataFrame({"Date": list(p2_daily_dict.keys()), "Revenue": list(p2_daily_dict.values())})
    df_p2_final, _ = apply_recovery_scaling(df_p2_final, train_sales)
    p2_daily_dict = dict(zip(df_p2_final["Date"], df_p2_final["Revenue"]))

    # ── Evaluation ────────────────────────────────────────────────────────
    actual_p1 = sales_df[sales_df["Date"].isin(p1_dates)].set_index("Date")["Revenue"]
    m_p1 = compute_metrics(actual_p1, [p1_daily_dict.get(d, 0) for d in p1_dates])

    actual_p2 = sales_df[sales_df["Date"].isin(p2_dates)].set_index("Date")["Revenue"]
    if len(actual_p2) > 0:
        m_p2 = compute_metrics(actual_p2, [p2_daily_dict.get(d, 0) for d in p2_dates])
    else:
        m_p2 = {k: np.nan for k in ["mape", "mae", "rmse", "r2"]}

    if verbose:
        print(
            f"  Fold [P1={phase1_val_year}]  "
            f"MAPE={m_p1['mape']*100:.2f}%  "
            f"MAE={m_p1['mae']/1e6:.2f}M  "
            f"RMSE={m_p1['rmse']/1e6:.2f}M  "
            f"R²={m_p1['r2']:.4f}"
        )
        if p2_daily_dict:
            print(
                f"  Fold [P2={phase2_val_year}]  "
                f"MAPE={m_p2['mape']*100:.2f}%  "
                f"MAE={m_p2['mae']/1e6:.2f}M  "
                f"RMSE={m_p2['rmse']/1e6:.2f}M  "
                f"R²={m_p2['r2']:.4f}"
            )

    return {
        "p1_mape": m_p1["mape"], "p1_r2": m_p1["r2"],
        "p1_mae":  m_p1["mae"],  "p1_rmse": m_p1["rmse"],
        "p2_mape": m_p2["mape"], "p2_r2": m_p2["r2"],
        "p2_mae":  m_p2["mae"],  "p2_rmse": m_p2["rmse"],
    }


# ---------------------------------------------------------------------------
# CV runner
# ---------------------------------------------------------------------------

def run_walk_forward_cv(
    sales_df: pd.DataFrame,
    p1_years: list[int],
    verbose: bool = True,
    monthly_params: dict | None = None,
    daily_params: dict | None = None,
) -> list[dict[str, float]]:
    """Execute all walk-forward CV folds and print a summary.

    Parameters
    ----------
    sales_df:
        Full historical sales DataFrame.
    p1_years:
        List of Phase-1 validation years (one fold per entry).
    verbose:
        Forward to :func:`run_cv_fold`.
    monthly_params:
        Override for ``LGBM_MONTHLY_PARAMS``.
    daily_params:
        Override for ``LGBM_DAILY_PARAMS``.

    Returns
    -------
    list[dict[str, float]]
        One result dictionary per fold (see :func:`run_cv_fold`).
    """
    print("\n" + "=" * 65)
    print("  CROSS-VALIDATION  (walk-forward, regime-aware, no look-ahead)")
    print("=" * 65)

    results = []
    for year in p1_years:
        res = run_cv_fold(
            year, sales_df, verbose=verbose,
            monthly_params=monthly_params, daily_params=daily_params
        )
        results.append(res)

    # Aggregate summary
    p1_mapes = [r["p1_mape"] for r in results]
    p1_r2s   = [r["p1_r2"]   for r in results]
    print(
        f"\n  → [Phase-1] Avg MAPE={np.mean(p1_mapes)*100:.2f}% "
        f"±{np.std(p1_mapes)*100:.2f}%  "
        f"Avg R²={np.mean(p1_r2s):.4f}"
    )

    p2_mapes = [r["p2_mape"] for r in results if not np.isnan(r["p2_mape"])]
    p2_r2s   = [r["p2_r2"]   for r in results if not np.isnan(r["p2_r2"])]
    if p2_mapes:
        print(
            f"  → [Phase-2] Avg MAPE={np.mean(p2_mapes)*100:.2f}%  "
            f"Avg R²={np.mean(p2_r2s):.4f}"
        )
    print("=" * 65)

    return results
