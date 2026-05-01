"""
Daily feature engineering for the hierarchical revenue forecasting pipeline.

This module constructs the feature matrix consumed by the daily LightGBM
model, which predicts per-day revenue directly.  All lag-based features use
a minimum offset of 365 days, eliminating any possibility of look-ahead
contamination for a same-year forecast.

Key feature groups
------------------
* **Promotional calendar** — binary flags for known recurring promotions
  (Spring, Mid-Year, Fall, Year-End, Urban Blowout, Rural Special) derived
  solely from the date, requiring no external promo data at inference time.
* **Seasonality flags** — peak-season window (Mar–Jun), month-end surge,
  super-spike (peak season × final 3 days of month), Tết window, and 
  payday flags (15th, 30/31st) to capture systematic monthly liquidity.
* **Target Mean Encoding (TME)** — day-of-week, day-of-month, month, and
  promo-status encodings computed on the training partition only.
* **Safe autoregressive lags** — Revenue at offsets 365, 366, 367, 730,
  731, 732, 1095, 1096 days to capture same-day-of-year effects across
  multiple prior years while respecting leap-year alignment.
* **Rolling statistics** — rolling means over 3, 7, 14, 30-day windows
  anchored at lag-730 to prevent recursive error compounding.
* **Regime-aware YoY growth** - Correlation of growth between even and odd years
* **Cyclic calendar encoding** — sine/cosine projections of day-of-week
  and month.
* **Monthly context** — all features from :mod:`features.monthly` merged
  on (year, month), providing the model with the long-horizon trend signal
  at daily resolution without leaking future monthly totals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from features.monthly import build_monthly_features, MONTHLY_FEATS


# ---------------------------------------------------------------------------
# Feature name registry
# ---------------------------------------------------------------------------

#: Ordered list of columns consumed by the daily LightGBM model.
#: This list is the single source of truth shared across training, CV,
#: inference, and feature-importance reporting.
DAILY_BASE_FEATS: list[str] = (
    [
        "dow", "dom", "month", "year", "is_odd_year", "dom_norm",
        "dow_tme", "dom_tme", "month_tme", "is_promo_tme",
        "promo_spring", "promo_midyear", "promo_fall", "promo_yearend",
        "promo_urban_blowout", "promo_rural_special", "is_promo",
        "is_peak_season", "is_month_end", "super_spike", "is_tet_window", "is_payday",
        "dow_sin", "dow_cos", "month_sin", "month_cos",
        "yoy_d_2y4y_even", "yoy_d_1y3y_odd",
        "days_until_promo_end", "days_to_tet", "ratio_l365", "ratio_l730",
    ]
    + ["r" + str(w) + "_l" + str(lag)
       for w in [3, 7, 14, 30] for lag in [365, 730]]
    + [
        c for c in MONTHLY_FEATS
        if c not in ["year", "month", "month_sin", "month_cos",
                     "is_odd_year", "month_tme"]
    ]
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _attach_promo_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Append binary promotional-period columns to *df* in-place.

    All boundaries are encoded as exact calendar rules derived from domain
    knowledge of the business's promotional cycle.  No external promotions
    file is required at inference time, making the pipeline self-contained.

    Parameters
    ----------
    df:
        Daily DataFrame containing ``month``, ``dom``, ``is_odd_year``.

    Returns
    -------
    pd.DataFrame
        The same DataFrame with promotional flag columns appended.
    """
    m, d = df["month"], df["dom"]
    odd  = df["is_odd_year"]

    df["promo_spring"]  = (((m == 3) & (d >= 18)) | ((m == 4) & (d <= 16))).astype(int)
    df["promo_midyear"] = (((m == 6) & (d >= 23)) | ((m == 7) & (d <= 21))).astype(int)
    df["promo_fall"]    = (((m == 8) & (d >= 30)) | ((m == 9) & (d <= 30))).astype(int)
    df["promo_yearend"] = (((m == 11) & (d >= 18)) | (m == 12)).astype(int)

    # Biennial promotions active only in odd-numbered calendar years
    df["promo_urban_blowout"] = (odd & m.isin([7, 8, 9])).astype(int)
    df["promo_rural_special"] = (odd & m.isin([1, 2, 3])).astype(int)

    promo_cols = [
        "promo_spring", "promo_midyear", "promo_fall",
        "promo_yearend", "promo_urban_blowout", "promo_rural_special",
    ]
    df["is_promo"] = df[promo_cols].max(axis=1)
    return df


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------

def build_daily_features(
    sales_df: pd.DataFrame,
    daily_override: dict[pd.Timestamp, float] | None = None,
    tme_maps: dict[str, dict] | None = None,
) -> pd.DataFrame:
    """Construct the full daily feature matrix.

    Parameters
    ----------
    sales_df:
        Daily sales DataFrame with at minimum columns ``Date``, ``Revenue``.
        Future scaffold rows (Revenue = NaN) may be present and are used
        only for lag-index alignment.
    daily_override:
        Mapping of date → predicted Revenue injected during the Phase-2
        autoregressive roll-forward.  Rows matching a key in this dict are
        replaced before lags are computed, so that Phase-1 predictions
        propagate correctly into Phase-2 lag features.
    tme_maps:
        Pre-computed TME maps from :func:`features.encoding.compute_tme_maps`.
        Must be derived from the training window only.  Pass ``None`` to
        zero-fill all TME columns (acceptable only during unit tests).

    Returns
    -------
    pd.DataFrame
        Row-aligned with the input *sales_df* (after override application),
        containing all columns listed in :data:`DAILY_BASE_FEATS` plus
        ``Date``, ``Revenue``, ``COGS``.
    """
    df = sales_df.copy().sort_values("Date").reset_index(drop=True)

    # Inject autoregressive Phase-2 predictions before lag computation
    if daily_override:
        df = df[~df["Date"].isin(daily_override.keys())]
        extra = pd.DataFrame({
            "Date": list(daily_override.keys()),
            "Revenue": list(daily_override.values()),
            "COGS": [np.nan] * len(daily_override),
        })
        df = (
            pd.concat([df, extra], ignore_index=True)
            .sort_values("Date")
            .reset_index(drop=True)
        )

    # Base calendar decomposition
    df["year"]          = df["Date"].dt.year
    df["month"]         = df["Date"].dt.month
    df["dow"]           = df["Date"].dt.dayofweek
    df["dom"]           = df["Date"].dt.day
    df["is_odd_year"]   = (df["year"] % 2 != 0).astype(int)
    df["days_in_month"] = df["Date"].dt.days_in_month
    df["dom_norm"]      = df["dom"] / df["days_in_month"]

    # Promotional flags
    df = _attach_promo_flags(df)

    # Days until promo end
    is_promo_bool = df["is_promo"] == 1
    promo_groups = (~is_promo_bool).cumsum()
    promo_end_dates = df[is_promo_bool].groupby(promo_groups)["Date"].transform("max")
    df.loc[is_promo_bool, "days_until_promo_end"] = (promo_end_dates - df.loc[is_promo_bool, "Date"]).dt.days
    df["days_until_promo_end"] = df["days_until_promo_end"].fillna(-1)

    # Days to Tet
    tet_dates = pd.to_datetime([
        "2012-01-23", "2013-02-10", "2014-01-31", "2015-02-19", "2016-02-08",
        "2017-01-28", "2018-02-16", "2019-02-05", "2020-01-25", "2021-02-12",
        "2022-02-01", "2023-01-22", "2024-02-10", "2025-01-29"
    ])
    def get_days_to_tet(d):
        future_tets = [t for t in tet_dates if t >= d]
        if not future_tets:
            return 999
        return (min(future_tets) - d).days
    df["days_to_tet"] = df["Date"].apply(get_days_to_tet)

    # Seasonality signals
    # Include March (3) in peak season to capture strong month-end spikes
    df["is_peak_season"]   = df["month"].isin([3, 4, 5, 6]).astype(int)
    df["days_to_month_end"]= df["days_in_month"] - df["dom"]
    df["is_month_end"]     = (df["days_to_month_end"] <= 6).astype(int)
    df["super_spike"]      = (
        df["is_peak_season"] & (df["days_to_month_end"] <= 3)
    ).astype(int)
    # Payday flag (15th and month-end)
    df["is_payday"] = (df["dom"].isin([15, 30, 31])).astype(int)
    df["is_tet_window"]    = (
        ((df["month"] == 1) & (df["dom"] >= 20))
        | ((df["month"] == 2) & (df["dom"] <= 10))
    ).astype(int)

    # Target Mean Encoding
    tme_features = ["dow", "dom", "month", "is_promo"]
    if tme_maps:
        for feat in tme_features:
            if feat in tme_maps:
                df[feat + "_tme"] = df[feat].map(tme_maps[feat]).fillna(0)
    else:
        for feat in tme_features:
            df[feat + "_tme"] = 0

    # Safe autoregressive lags (minimum 365-day offset)
    for lag in [365, 366, 367, 730, 731, 732, 1095, 1096]:
        df["l" + str(lag)] = df["Revenue"].shift(lag)

    # Ratio lags
    df["monthly_avg"] = df.groupby(["year", "month"])["Revenue"].transform("mean")
    df["revenue_ratio"] = df["Revenue"] / df["monthly_avg"].replace(0, np.nan)
    df["ratio_l365"] = df["revenue_ratio"].shift(365)
    df["ratio_l730"] = df["revenue_ratio"].shift(730)

    # Rolling statistics anchored at lag-365 and lag-730
    for w in [3, 7, 14, 30]:
        df["r" + str(w) + "_l365"] = (
            df["Revenue"].shift(365).rolling(w, min_periods=1).mean()
        )
        df["r" + str(w) + "_l730"] = (
            df["Revenue"].shift(730).rolling(w, min_periods=1).mean()
        )

    # Year-over-year growth ratio (daily granularity)
    df["yoy_d_2y4y"] = (
        df["Revenue"].shift(730) / df["Revenue"].shift(1460).replace(0, np.nan)
    )
    df["yoy_d_1y3y"] = (
        df["Revenue"].shift(365) / df["Revenue"].shift(1095).replace(0, np.nan)
    )
    # Regime-aware interactions
    df["yoy_d_2y4y_even"] = df["yoy_d_2y4y"] * (1 - df["is_odd_year"])
    df["yoy_d_1y3y_odd"] = df["yoy_d_1y3y"] * df["is_odd_year"]

    # Cyclic calendar encoding
    df["dow_sin"]   = np.sin(2 * np.pi * df["dow"]   / 7)
    df["dow_cos"]   = np.cos(2 * np.pi * df["dow"]   / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Merge monthly-level features as contextual signal
    m_tme = tme_maps.get("month_monthly") if tme_maps else None
    m_for_merge = build_monthly_features(df, tme_map=m_tme)
    extra_monthly_cols = [
        c for c in MONTHLY_FEATS
        if c not in df.columns and c not in ["year", "month"]
    ]
    df = df.merge(
        m_for_merge[["year", "month"] + extra_monthly_cols],
        on=["year", "month"],
        how="left",
    )

    return df
