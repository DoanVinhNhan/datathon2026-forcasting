"""
Model training, bias correction, and inference utilities.

This module provides stateless functions for fitting LightGBM regressors and
generating predictions with log-normal smearing correction.  All functions
operate on pre-built feature matrices; feature engineering is intentionally
kept in the ``features`` package to maintain a clean separation of concerns.

Log-normal smearing correction
--------------------------------
The pipeline models ``log(Revenue)`` as the regression target.  When
back-transforming via ``exp(ŷ)``, Jensen's inequality introduces a downward
bias because ``E[exp(ŷ)] < exp(E[ŷ])`` under residual variance.  The
Duan (1983) smearing correction removes this bias by adding half the
residual variance before exponentiation:

    Revenue_pred ≈ exp(ŷ + σ²/2)

where σ² is the in-sample residual variance on the training set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


# ---------------------------------------------------------------------------
# Bias correction
# ---------------------------------------------------------------------------

def compute_smear_correction(
    model: LGBMRegressor,
    X_train: pd.DataFrame,
    y_log_train: pd.Series,
) -> float:
    """Compute the Duan log-normal smearing correction factor.

    Parameters
    ----------
    model:
        A fitted ``LGBMRegressor`` whose target was ``log(Revenue)``.
    X_train:
        Feature matrix used to fit *model* (training partition only).
    y_log_train:
        Observed log-revenue values on the training partition.

    Returns
    -------
    float
        Additive correction ``σ²/2`` to be added to log-scale predictions
        before exponentiation.

    References
    ----------
    Duan, N. (1983). Smearing estimate: A nonparametric retransformation
    method. *Journal of the American Statistical Association*, 78(383),
    605–610.
    """
    residuals = y_log_train - model.predict(X_train)
    return float(0.5 * np.var(residuals))


# ---------------------------------------------------------------------------
# Training wrappers
# ---------------------------------------------------------------------------

def train_monthly_model(
    X_train: pd.DataFrame,
    y_log_train: pd.Series,
    params: dict,
) -> tuple[LGBMRegressor, float]:
    """Fit a monthly revenue LightGBM model and compute its smear correction.

    Parameters
    ----------
    X_train:
        Monthly feature matrix restricted to the training partition.
    y_log_train:
        Log-revenue target aligned with *X_train*.
    params:
        LightGBM hyper-parameter dictionary (e.g. ``LGBM_MONTHLY_PARAMS``).

    Returns
    -------
    tuple[LGBMRegressor, float]
        ``(fitted_model, smear_correction)``
    """
    model = LGBMRegressor(**params).fit(X_train, y_log_train)
    smear = compute_smear_correction(model, X_train, y_log_train)
    return model, smear


def train_daily_model(
    X_train: pd.DataFrame,
    y_log_train: pd.Series,
    params: dict,
) -> tuple[LGBMRegressor, float]:
    """Fit a daily revenue LightGBM model and compute its smear correction.

    Parameters
    ----------
    X_train:
        Daily feature matrix restricted to the training partition.
    y_log_train:
        Log-revenue target aligned with *X_train*.
    params:
        LightGBM hyper-parameter dictionary (e.g. ``LGBM_DAILY_PARAMS``).

    Returns
    -------
    tuple[LGBMRegressor, float]
        ``(fitted_model, smear_correction)``
    """
    model = LGBMRegressor(**params).fit(X_train, y_log_train)
    smear = compute_smear_correction(model, X_train, y_log_train)
    return model, smear


def train_cogs_model(
    X_train: pd.DataFrame,
    y_log_margin_train: pd.Series,
    params: dict,
) -> tuple[LGBMRegressor, float]:
    """Fit a daily COGS-margin LightGBM model and compute its smear correction.

    Parameters
    ----------
    X_train:
        COGS feature matrix restricted to the training partition.
    y_log_margin_train:
        Log COGS-margin target aligned with *X_train*.
    params:
        LightGBM hyper-parameter dictionary (typically ``LGBM_MONTHLY_PARAMS``
        with reduced ``n_estimators``).

    Returns
    -------
    tuple[LGBMRegressor, float]
        ``(fitted_model, smear_correction)``
    """
    model = LGBMRegressor(**params).fit(X_train, y_log_margin_train)
    smear = compute_smear_correction(model, X_train, y_log_margin_train)
    return model, smear


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict_revenue(
    model: LGBMRegressor,
    X: pd.DataFrame,
    smear: float,
) -> np.ndarray:
    """Generate revenue predictions in original (non-log) scale.

    Parameters
    ----------
    model:
        Fitted ``LGBMRegressor`` trained on log-revenue.
    X:
        Feature matrix for the prediction rows.
    smear:
        Duan smearing correction from :func:`compute_smear_correction`.

    Returns
    -------
    np.ndarray
        Predicted revenue values in VND.
    """
    return np.exp(model.predict(X) + smear)


def predict_margin(
    model: LGBMRegressor,
    X: pd.DataFrame,
    smear: float,
) -> np.ndarray:
    """Generate COGS-margin predictions in original (non-log) scale.

    Parameters
    ----------
    model:
        Fitted ``LGBMRegressor`` trained on log-COGS-margin.
    X:
        Feature matrix for the prediction rows.
    smear:
        Duan smearing correction from :func:`compute_smear_correction`.

    Returns
    -------
    np.ndarray
        Predicted margin values (dimensionless ratio, typically 0–1).
    """
    return np.exp(model.predict(X) + smear)
