"""
Target Mean Encoding (TME) utilities.

TME replaces each category value with its historical mean of the log-revenue
target, computed exclusively on the training partition.  This provides the
model with a compact, ordinal representation of categorical features without
introducing data leakage from the validation or test windows.

All encoding maps are derived inside :func:`compute_tme_maps` and must be
passed forward — they must never be recomputed on a fold that includes
hold-out observations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_tme_maps(train_df: pd.DataFrame) -> dict[str, dict]:
    """Derive target mean encoding maps from a training-only DataFrame.

    The function computes one map per categorical feature.  Each map is a
    plain ``dict`` keyed by category value and valued by the mean of
    ``log(Revenue)`` observed for that category in *train_df*.

    Parameters
    ----------
    train_df:
        Daily sales DataFrame restricted to the training window.
        Must contain columns ``Date``, ``Revenue``.

    Returns
    -------
    dict[str, dict]
        Keys: ``"month_monthly"``, ``"dow"``, ``"dom"``, ``"month"``,
        ``"is_promo"``.  Values: category → mean-log-revenue mapping.

    Notes
    -----
    * ``"month_monthly"`` is derived from monthly-aggregated revenue so that
      the monthly model receives a seasonality signal at the correct
      granularity.
    * ``"is_promo"`` uses the same promotional calendar as
      :mod:`features.daily` to guarantee consistency.
    """
    df = train_df.copy()
    df["year"]  = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df["dow"]   = df["Date"].dt.dayofweek
    df["dom"]   = df["Date"].dt.day
    df["log_rev"] = np.log(df["Revenue"].replace(0, 1))

    maps: dict[str, dict] = {}

    # Monthly-granularity TME (used by the monthly model)
    m_agg = (
        df.groupby(["year", "month"])["Revenue"]
        .sum()
        .reset_index()
        .assign(log_rev=lambda x: np.log(x["Revenue"].replace(0, 1)))
    )
    maps["month_monthly"] = (
        m_agg.groupby("month")["log_rev"].mean().to_dict()
    )

    # Daily-granularity TME
    maps["dow"]   = df.groupby("dow")["log_rev"].mean().to_dict()
    maps["dom"]   = df.groupby("dom")["log_rev"].mean().to_dict()
    maps["month"] = df.groupby("month")["log_rev"].mean().to_dict()

    # Promotional indicator TME — must mirror features.daily precisely
    from features.daily import _attach_promo_flags
    df["is_odd_year"] = (df["year"] % 2 != 0).astype(int)
    df = _attach_promo_flags(df)
    maps["is_promo"] = df.groupby("is_promo")["log_rev"].mean().to_dict()

    return maps
