"""Model training and inference package."""

from .trainer import (
    compute_smear_correction,
    train_monthly_model,
    train_daily_model,
    train_cogs_model,
    predict_revenue,
    predict_margin,
)

__all__ = [
    "compute_smear_correction",
    "train_monthly_model",
    "train_daily_model",
    "train_cogs_model",
    "predict_revenue",
    "predict_margin",
]