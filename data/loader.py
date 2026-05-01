"""
Data ingestion layer for the forecasting pipeline.

Responsibilities
----------------
* Load all CSV sources from ``DATA_DIR`` with correct date parsing.
* Assert temporal integrity of the sales table (no future leakage).
* Expose a single public function :func:`load_all` that returns a typed
  ``NamedTuple`` consumed by downstream feature-engineering steps.
"""

from __future__ import annotations

from typing import NamedTuple
from pathlib import Path

import pandas as pd

from config import DATA_DIR, TRAIN_END


# ---------------------------------------------------------------------------
# Public data container
# ---------------------------------------------------------------------------

class RawDataset(NamedTuple):
    """Container for all raw input tables loaded from disk."""

    #: Daily revenue and COGS observations, sorted chronologically.
    sales: pd.DataFrame

    #: Revenue aggregated by customer segment and date.
    sales_by_segment: pd.DataFrame

    #: Promotional campaign schedule with start/end dates.
    promotions: pd.DataFrame

    #: Daily web-traffic metrics.
    web_traffic: pd.DataFrame

    #: Monthly inventory levels disaggregated by segment.
    inventory_segment_monthly: pd.DataFrame


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_all(data_dir: Path = DATA_DIR) -> RawDataset:
    """Load and validate all raw input files.

    Parameters
    ----------
    data_dir:
        Directory that contains the expected CSV files.  Defaults to the
        project-level ``DATA_DIR`` constant defined in ``config.settings``.

    Returns
    -------
    RawDataset
        Immutable named-tuple holding all five input DataFrames.

    Raises
    ------
    AssertionError
        When the maximum observed date in ``sales.csv`` does not equal
        ``TRAIN_END``, which would indicate either a data-refresh or an
        accidental inclusion of future observations.
    FileNotFoundError
        When any expected CSV is absent from *data_dir*.
    """
    sales = (
        pd.read_csv(data_dir / "sales.csv", parse_dates=["Date"])
        .sort_values("Date")
        .reset_index(drop=True)
    )

    assert sales["Date"].max() == TRAIN_END, (
        f"Unexpected maximum date in sales.csv: {sales['Date'].max().date()} "
        f"(expected {TRAIN_END.date()}).  "
        "Re-check whether future rows have been included."
    )

    seg = pd.read_csv(data_dir / "sales_by_segment.csv", parse_dates=["Date"])
    promos = pd.read_csv(
        data_dir / "promotions.csv", parse_dates=["start_date", "end_date"]
    )
    web = pd.read_csv(data_dir / "web_traffic.csv", parse_dates=["date"])
    inv_seg = pd.read_csv(data_dir / "inventory_segment_monthly.csv")

    print(
        f"   Sales loaded : {sales['Date'].min().date()} → "
        f"{sales['Date'].max().date()}  ({len(sales):,} rows)"
    )

    return RawDataset(
        sales=sales,
        sales_by_segment=seg,
        promotions=promos,
        web_traffic=web,
        inventory_segment_monthly=inv_seg,
    )
