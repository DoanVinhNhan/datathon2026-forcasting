"""
Centralised configuration for the Two-Phase Hierarchical Revenue Forecasting pipeline.

All path, date, and hyper-parameter constants are defined here so that the rest of
the codebase remains free of hard-coded literals. Modify this file to retarget the
pipeline to a different dataset or forecast horizon.
"""

from pathlib import Path
import pandas as pd

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------

#: Root of the raw input datasets (CSV files).
DATA_DIR: Path = Path("./dataset")

#: Destination directory for the generated submission file.
OUT_DIR: Path = Path("./output")

# ---------------------------------------------------------------------------
# Forecast horizon
# ---------------------------------------------------------------------------

#: First date of the prediction window (inclusive).
PRED_START: pd.Timestamp = pd.Timestamp("2023-01-01")

#: Last date of the prediction window (inclusive).
PRED_END: pd.Timestamp = pd.Timestamp("2024-07-01")

#: Date at which the autoregressive Phase-2 roll-forward begins.
PHASE2_START: pd.Timestamp = pd.Timestamp("2024-01-01")

#: Last observed date in the training set.
TRAIN_END: pd.Timestamp = pd.Timestamp("2022-12-31")

# ---------------------------------------------------------------------------
# LightGBM hyper-parameters — monthly model
# ---------------------------------------------------------------------------

#: Hyper-parameters for the monthly revenue model.
#: Conservative learning rate paired with high ``n_estimators`` to allow
#: early stopping or a well-regularised late convergence.
LGBM_MONTHLY_PARAMS = dict(
    n_estimators=5000,
    learning_rate=0.001009,
    max_depth=8,
    num_leaves=57,
    subsample=0.8547,
    colsample_bytree=0.5171,
    min_child_samples=1,
    reg_alpha=0.0039,
    reg_lambda=0.0754,
    random_state=42,
    verbose=-1,
)

# ---------------------------------------------------------------------------
# LightGBM hyper-parameters — daily model
# ---------------------------------------------------------------------------

#: Hyper-parameters for the daily revenue ratio model.
#: Slightly higher ``min_child_samples`` and ``reg_lambda`` compared with the
#: monthly model to counteract the noisier daily signal.
LGBM_DAILY_PARAMS = dict(
    n_estimators=4000,
    learning_rate=0.001874,
    max_depth=4,
    num_leaves=17,
    subsample=0.5770,
    colsample_bytree=0.6183,
    min_child_samples=73,
    reg_alpha=2.1115,
    reg_lambda=0.0225,
    random_state=42,
    verbose=-1,
)

# ---------------------------------------------------------------------------
# Walk-forward cross-validation schedule
# ---------------------------------------------------------------------------

#: Phase-1 validation years used in walk-forward CV.
#: Each entry defines the start of a 18-month validation window
#: (Phase-1 = full calendar year; Phase-2 = following Jan–Jul).
CV_P1_YEARS: list[int] = [2020, 2021, 2022]
