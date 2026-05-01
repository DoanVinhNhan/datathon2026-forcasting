"""
COGS (Cost of Goods Sold) feature engineering.

The COGS model predicts the daily COGS-to-Revenue margin rather than an
absolute cost figure.  This formulation is more stable across varying revenue
scales and naturally enforces the constraint ``COGS ≤ Revenue`` at the
post-processing stage.

The predicted margin is then multiplied by the Revenue forecast to recover
absolute COGS:

    COGS_pred = margin_pred × Revenue_pred

Feature design choices
----------------------
* **Lag offsets of 364–366 and 730 days** — these offsets align the lag to
  the same weekday in the prior year while covering leap-year shifts,
  capturing strong annual seasonality in the cost structure.
* **Promotional indicator** — synchronised with the Revenue feature set so
  that the margin model responds to the same promotional schedule.
* **Calendar decomposition** — dow, dom, month, year provide the model with
  the remaining structured variation in margins.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Feature name registry
# ---------------------------------------------------------------------------

#: Ordered list of columns consumed by the COGS LightGBM model.
COGS_FEATS: list[str] = (
    ["dow", "dom", "month", "year", "is_odd_year", "is_promo",
     "promo_urban_blowout"]
    + ["cl" + str(x) for x in [364, 365, 366, 730]]
)


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------

def build_cogs_features(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Construct the COGS margin feature matrix.

    Parameters
    ----------
    sales_df:
        Daily sales DataFrame with columns ``Date``, ``Revenue``, ``COGS``.
        Future scaffold rows with ``Revenue`` and ``COGS`` = NaN are
        permitted and used only for lag-index alignment.

    Returns
    -------
    pd.DataFrame
        Row-aligned with the input, containing all columns in
        :data:`COGS_FEATS` plus ``margin`` (target for the training step).

    Notes
    -----
    The ``margin`` column is computed as ``COGS / Revenue`` and is set to
    ``NaN`` whenever ``Revenue`` is zero to avoid division artefacts.
    """
    df = sales_df.copy().sort_values("Date").reset_index(drop=True)

    # Base calendar decomposition
    df["year"]        = df["Date"].dt.year
    df["month"]       = df["Date"].dt.month
    df["dow"]         = df["Date"].dt.dayofweek
    df["dom"]         = df["Date"].dt.day
    df["is_odd_year"] = (df["year"] % 2 != 0).astype(int)

    # Derived COGS-to-Revenue margin (target variable)
    df["margin"] = df["COGS"] / df["Revenue"].replace(0, np.nan)

    # Promotional calendar — synchronised with features.daily
    m, d, odd = df["month"], df["dom"], df["is_odd_year"]
    df["promo_spring"]        = (((m == 3) & (d >= 18)) | ((m == 4) & (d <= 16))).astype(int)
    df["promo_midyear"]       = (((m == 6) & (d >= 23)) | ((m == 7) & (d <= 21))).astype(int)
    df["promo_fall"]          = (((m == 8) & (d >= 30)) | ((m == 9) & (d <= 30))).astype(int)
    df["promo_yearend"]       = (((m == 11) & (d >= 18)) | (m == 12)).astype(int)
    df["promo_urban_blowout"] = (odd & m.isin([7, 8, 9])).astype(int)

    promo_cols = [
        "promo_spring", "promo_midyear", "promo_fall",
        "promo_yearend", "promo_urban_blowout",
    ]
    df["is_promo"] = df[promo_cols].max(axis=1)

    # Safe annual lags of the margin series (364–366 covers leap-year shifts)
    for lag in [364, 365, 366, 730]:
        df["cl" + str(lag)] = df["margin"].shift(lag)

    return df
