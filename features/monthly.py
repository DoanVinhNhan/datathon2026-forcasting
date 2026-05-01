"""
Monthly feature engineering for the hierarchical revenue forecasting pipeline.

This module constructs the feature matrix consumed by the monthly LightGBM
model.  All lag-based features reference observations that are at least
12 months before the target row, so the feature set is inherently safe from
look-ahead bias for a one-year-ahead forecast horizon.

Key feature groups
------------------
* **Autoregressive lags** — log-revenue at lags 12, 13, 24, 36, 48 months.
* **Regime-aware YoY growth rates** — log-differences calculated for parity alignment and recovery momentum (`myoy_12_24`), capturing trend acceleration from COVID lows.
* **Rolling statistics** — rolling mean of lagged log-revenue over 3, 6, and
  12-month windows anchored at lag-12 and lag-24 to avoid short-term noise.
* **Trend slope** — OLS slope of the 6-observation lag-24 rolling window,
  providing a compact trend-direction signal without using Phase 1 predictions.
* **Calendar encoding** — sine/cosine projections of the month index to
  represent periodicity without ordinal bias.
* **Target Mean Encoding (TME)** — month-level mean of historical log-revenue,
  computed exclusively on the training partition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Feature name registry (used by models and evaluation as a shared contract)
# ---------------------------------------------------------------------------

#: Ordered list of column names consumed by the monthly LightGBM model.
MONTHLY_FEATS: list[str] = (
    ["year", "month", "month_sin", "month_cos", "is_odd_year", "month_tme",
     "myoy_12_24", "myoy_24_48_even", "myoy_12_36_odd", "q_growth", "m_slope6"]
    + ["ml" + str(x) for x in [12, 13, 24, 36, 48]]
    + ["mr" + str(w) + "_l" + str(lag)
       for w in [3, 6, 12] for lag in [24]]
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _rolling_ols_slope(series: pd.Series) -> float:
    """Estimate the OLS slope of a short numeric series.

    Parameters
    ----------
    series:
        Numeric series passed by ``pd.Series.rolling().apply()``.

    Returns
    -------
    float
        OLS slope coefficient, or ``np.nan`` when fewer than 3 non-null
        observations are present.
    """
    vals = series.dropna()
    if len(vals) < 3:
        return np.nan
    idx = np.arange(len(vals))
    return float(np.polyfit(idx, vals, 1)[0])


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------

def build_monthly_features(
    sales_df: pd.DataFrame,
    lag12_override: dict[tuple[int, int], float] | None = None,
    tme_map: dict[int, float] | None = None,
) -> pd.DataFrame:
    """Aggregate daily sales to monthly granularity and engineer all features.

    Parameters
    ----------
    sales_df:
        Daily sales DataFrame containing at minimum columns ``Date`` and
        ``Revenue``.  Rows beyond ``TRAIN_END`` (future scaffold rows) are
        permitted and are used for feature indexing only.
    lag12_override:
        Mapping of ``(year, month)`` → predicted monthly revenue used during
        the autoregressive Phase-2 roll-forward.  When a key matches an
        existing month, the ``Revenue`` and ``log_rev`` values are replaced
        in-place before lags are computed; when a key is absent from the
        aggregated series, a new row is appended.  Pass ``None`` (default)
        during Phase-1 training and CV.
    tme_map:
        Pre-computed month → mean-log-revenue mapping from
        :func:`features.encoding.compute_tme_maps`.  Must be derived from
        training data only.  Pass ``None`` to disable TME (feature filled
        with zeros).

    Returns
    -------
    pd.DataFrame
        Monthly DataFrame containing all columns listed in
        :data:`MONTHLY_FEATS` plus ``Revenue`` and ``log_rev``.
    """
    # Aggregate daily → monthly
    m = (
        sales_df
        .groupby(
            [sales_df["Date"].dt.year.rename("year"),
             sales_df["Date"].dt.month.rename("month")]
        )["Revenue"]
        .sum()
        .reset_index()
        .sort_values(["year", "month"])
        .reset_index(drop=True)
    )
    m["log_rev"] = np.log(m["Revenue"].replace(0, 1))

    # Phase-2 recursive override — inject previously-predicted months
    if lag12_override:
        for (yr, mo), val in lag12_override.items():
            mask = (m["year"] == yr) & (m["month"] == mo)
            if mask.any():
                m.loc[mask, "Revenue"] = val
                m.loc[mask, "log_rev"] = np.log(max(val, 1))
            else:
                new_row = pd.DataFrame(
                    {"year": [yr], "month": [mo],
                     "Revenue": [val], "log_rev": [np.log(max(val, 1))]}
                )
                m = (
                    pd.concat([m, new_row], ignore_index=True)
                    .sort_values(["year", "month"])
                    .reset_index(drop=True)
                )

    # Autoregressive lags (all ≥ 12 months — no look-ahead)
    for lag in [12, 13, 24, 36, 48]:
        m["ml" + str(lag)] = m["log_rev"].shift(lag)

    # Odd/even year indicator (captures biennial promotional cycles)
    m["is_odd_year"] = (m["year"] % 2 != 0).astype(int)

    # Year-over-year growth and quarterly recovery signals
    m["myoy_12_24"] = m["log_rev"].shift(12) - m["log_rev"].shift(24)
    m["myoy_24_48"] = m["log_rev"].shift(24) - m["log_rev"].shift(48)
    m["myoy_12_36"] = m["log_rev"].shift(12) - m["log_rev"].shift(36)
    m["myoy_24_48_even"] = m["myoy_24_48"] * (1 - m["is_odd_year"])
    m["myoy_12_36_odd"] = m["myoy_12_36"] * m["is_odd_year"]
    m["q_growth"] = (
        m["log_rev"].shift(12).rolling(3).mean()
        - m["log_rev"].shift(24).rolling(3).mean()
    )

    # Target Mean Encoding
    m["month_tme"] = m["month"].map(tme_map) if tme_map else 0

    # Rolling statistics over lagged series
    for w in [3, 6, 12]:
        m["mr" + str(w) + "_l24"] = (
            m["log_rev"].shift(24).rolling(w, min_periods=1).mean()
        )

    # Trend slope over the 6-observation lag-24 rolling window
    m["m_slope6"] = (
        m["log_rev"]
        .shift(24)
        .rolling(6, min_periods=3)
        .apply(_rolling_ols_slope, raw=False)
    )

    # Cyclic calendar encoding
    m["month_sin"] = np.sin(2 * np.pi * m["month"] / 12)
    m["month_cos"] = np.cos(2 * np.pi * m["month"] / 12)

    return m
