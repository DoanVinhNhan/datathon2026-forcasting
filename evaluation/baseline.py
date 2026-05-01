"""
Baseline forecasting strategies for revenue prediction.

This module provides multiple baseline approaches to establish performance benchmarks:

1. **SeasonalNaiveBaseline:** Repeat values from 2 years ago (t - 730 days)
2. **AnchorYearBaseline:** Average same day-of-year across parity-matched anchor years (excluding 2012, 2019)
3. **FeatureBasedBaseline:** Train a simple linear model using "safe" features
   (lags >= 2 years, no Target Mean Encoding)

All baselines predict Revenue and estimate COGS via margin ratio.
All predictions are evaluated on walk-forward CV folds using compute_metrics().
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import warnings

import numpy as np
import pandas as pd
from datetime import timedelta
from sklearn.linear_model import LinearRegression

from config import TRAIN_END, PRED_START, PRED_END, CV_P1_YEARS, OUT_DIR
from data import load_all
from features import (
    build_daily_features,
    compute_tme_maps,
    DAILY_BASE_FEATS,
)
from evaluation import compute_metrics

warnings.filterwarnings("ignore")


# ────────────────────────────────────────────────────────────────────────────
# Helper Functions
# ────────────────────────────────────────────────────────────────────────────


def _estimate_margin_ratio(sales_df: pd.DataFrame, cutoff_date: pd.Timestamp) -> float:
    """Compute gross margin ratio from sales up to cutoff date.

    Args:
        sales_df: DataFrame with columns Date, Revenue, COGS
        cutoff_date: End date for margin computation (e.g., TRAIN_END)

    Returns:
        float: Gross margin ratio (Profit / Revenue), clipped to [0, 1]
    """
    train_data = sales_df[sales_df["Date"] <= cutoff_date]
    if len(train_data) == 0:
        return 0.127  # Default from historical average (2022)

    total_revenue = train_data["Revenue"].sum()
    total_cogs = train_data["COGS"].sum()

    if total_revenue <= 0:
        return 0.127

    margin = (total_revenue - total_cogs) / total_revenue
    return float(np.clip(margin, 0.0, 1.0))


def _apply_cogs(revenue_df: pd.DataFrame, margin_ratio: float) -> pd.DataFrame:
    """Add COGS column to revenue predictions.

    Args:
        revenue_df: DataFrame with columns Date, Revenue
        margin_ratio: Gross margin ratio for COGS = Revenue * (1 - margin_ratio)

    Returns:
        DataFrame with columns Date, Revenue, COGS
    """
    df = revenue_df.copy()
    df["COGS"] = df["Revenue"] * (1 - margin_ratio)
    return df[["Date", "Revenue", "COGS"]]


def _print_submission_summary(name: str, submission: pd.DataFrame) -> None:
    """Print a formatted summary of the baseline submission."""
    avg_margin = (
        (submission["Revenue"] - submission["COGS"]) / submission["Revenue"].replace(0, 1)
    ).mean()

    print(f"\n      --- {name} Summary ---")
    print(f"      Rows         : {len(submission)}")
    print(f"      Date range   : {submission['Date'].min()} -> {submission['Date'].max()}")
    print(f"      Revenue mean : {submission['Revenue'].mean():14,.0f} VND")
    print(f"      Revenue min  : {submission['Revenue'].min():14,.0f} VND")
    print(f"      Revenue max  : {submission['Revenue'].max():14,.0f} VND")
    print(f"      COGS mean    : {submission['COGS'].mean():14,.0f} VND")
    print(f"      Avg margin   : {avg_margin * 100:.2f}%")


# ────────────────────────────────────────────────────────────────────────────
# Baseline Classes
# ────────────────────────────────────────────────────────────────────────────


class SeasonalNaiveBaseline:
    """Repeat values from 2 years ago (t - 730 days) as forecast.

    This baseline is "safe" for a 1.5-year horizon because it only uses
    observations that are guaranteed to be in the training set.
    Assume Revenue[t] = Revenue[t-730].

    Attributes:
        sales_df: Historical sales data with Date, Revenue, COGS
        margin_ratio: Gross margin for COGS estimation
    """

    def __init__(self, sales_df: pd.DataFrame):
        """Initialize baseline with historical data.

        Args:
            sales_df: DataFrame with columns [Date, Revenue, COGS]
        """
        self.sales_df = sales_df.sort_values("Date").reset_index(drop=True)
        self.sales_df["Date"] = pd.to_datetime(self.sales_df["Date"])
        self.margin_ratio = _estimate_margin_ratio(self.sales_df, TRAIN_END)

    def predict(self, forecast_dates: pd.DatetimeIndex) -> pd.DataFrame:
        """Predict by repeating t-730 values.

        Args:
            forecast_dates: Dates to forecast (e.g., 2023-01-01 to 2024-07-01)

        Returns:
            DataFrame with columns [Date, Revenue, COGS]
        """
        predictions = []

        for date in forecast_dates:
            lag_date = date - timedelta(days=730)

            # Find matching value in historical data
            match = self.sales_df[self.sales_df["Date"] == lag_date]

            if len(match) > 0:
                revenue = float(match.iloc[0]["Revenue"])
            else:
                revenue = 0.0  # No data for this date one year ago

            predictions.append({
                "Date": date.date(),
                "Revenue": revenue,
            })

        result_df = pd.DataFrame(predictions)
        return _apply_cogs(result_df, self.margin_ratio)


class AnchorYearBaseline:
    """Average same day-of-year across parity-matched anchor years.

    For each forecast date, the baseline uses anchor years of the same
    parity (odd or even) to average the observed Revenue values. 
    Years 2012 and 2019 are excluded due to structural breaks.
    
    For example:
    - 2023 (odd) uses 2013, 2015, 2017, 2021.
    - 2024 (even) uses 2014, 2016, 2018, 2020, 2022.

    Attributes:
        sales_df: Historical sales data
        margin_ratio: Gross margin for COGS estimation
    """

    def __init__(self, sales_df: pd.DataFrame):
        """Initialize AnchorYearBaseline.

        Args:
            sales_df: DataFrame with columns [Date, Revenue, COGS]
        """
        self.sales_df = sales_df.sort_values("Date").reset_index(drop=True)
        self.sales_df["Date"] = pd.to_datetime(self.sales_df["Date"])
        self.margin_ratio = _estimate_margin_ratio(self.sales_df, TRAIN_END)

    def predict(self, forecast_dates: pd.DatetimeIndex) -> pd.DataFrame:
        """Predict by averaging same day-of-year across parity-matched anchor years.

        Args:
            forecast_dates: Dates to forecast

        Returns:
            DataFrame with columns [Date, Revenue, COGS]
        """
        predictions = []
        
        # Define available years (excluding 2012 and 2019)
        # Using historical data from 2013 to 2022.
        valid_years = [y for y in range(2013, 2023) if y != 2019]
        odd_anchors = [y for y in valid_years if y % 2 != 0]
        even_anchors = [y for y in valid_years if y % 2 == 0]

        for forecast_date in forecast_dates:
            revenues = []

            # Parity matching: odd forecast year -> odd anchors, even -> even
            if forecast_date.year % 2 != 0:
                anchors = odd_anchors
            else:
                anchors = even_anchors

            # For each anchor year, find same month-day
            for year in anchors:
                try:
                    anchor_date = pd.Timestamp(
                        year=year,
                        month=forecast_date.month,
                        day=forecast_date.day,
                    )
                except ValueError:
                    # Skip if date doesn't exist in this year (e.g., Feb 29 in non-leap)
                    continue

                match = self.sales_df[self.sales_df["Date"] == anchor_date]
                if len(match) > 0:
                    revenues.append(float(match.iloc[0]["Revenue"]))

            # Average across anchors (0 if no matches)
            revenue = np.mean(revenues) if revenues else 0.0

            predictions.append({
                "Date": forecast_date.date(),
                "Revenue": revenue,
            })

        result_df = pd.DataFrame(predictions)
        return _apply_cogs(result_df, self.margin_ratio)


class FeatureBasedBaseline:
    """Train a simple model using "safe" daily features.

    This baseline builds a subset of DAILY_BASE_FEATS on training data,
    filtering for features that are strictly safe for a 1.5-year horizon
    (minimum lag of 2 years) and excluding Target Mean Encoding (TME) to
    ensure maximum robustness and simplicity.

    Attributes:
        sales_df: Historical sales data
        model: Trained LinearRegression model
        feature_cols: List of feature column names used for training
        tme_maps: Target-mean-encoded mappings computed on training data
        margin_ratio: Gross margin for COGS estimation
    """

    def __init__(self, sales_df: pd.DataFrame):
        """Initialize and train feature-based model.

        Args:
            sales_df: DataFrame with columns [Date, Revenue, COGS]
        """
        self.sales_df = sales_df.sort_values("Date").reset_index(drop=True)
        self.sales_df["Date"] = pd.to_datetime(self.sales_df["Date"])
        self.margin_ratio = _estimate_margin_ratio(self.sales_df, TRAIN_END)

        # Compute TME maps on training data only
        train_data = self.sales_df[self.sales_df["Date"] <= TRAIN_END]
        self.tme_maps = compute_tme_maps(train_data)

        # Build features for training period
        train_with_dates = self.sales_df[self.sales_df["Date"] <= TRAIN_END]
        features_df = build_daily_features(
            train_with_dates,
            tme_maps=self.tme_maps,
        )

        # Use safe features only (lags >= 2 years to stay safe for 1.5y horizon)
        # Also exclude TME to keep the baseline simple and robust
        self.feature_cols = [
            c for c in DAILY_BASE_FEATS 
            if "365" not in c and "1y" not in c and "ml12" not in c 
            and "ml13" not in c and "12_36" not in c 
            and not c.endswith("_tme") and c != "is_promo_tme"
        ]

        # Drop rows with NaN features (early rows lacking lags)
        features_df = features_df.dropna(subset=self.feature_cols + ["Revenue"])

        X_train = features_df[self.feature_cols]
        y_train = np.log(features_df["Revenue"].replace(0, 1))  # Log transform

        # Train simple linear model
        self.model = LinearRegression()
        self.model.fit(X_train, y_train)

    def predict(self, forecast_dates: pd.DatetimeIndex) -> pd.DataFrame:
        """Predict using trained feature-based model.

        Args:
            forecast_dates: Dates to forecast

        Returns:
            DataFrame with columns [Date, Revenue, COGS]
        """
        # Extend sales data with forecast dates (for lag computation)
        extended_df = pd.concat(
            [
                self.sales_df,
                pd.DataFrame({"Date": forecast_dates}),
            ],
            ignore_index=True,
        )

        # Build features on extended data
        features_df = build_daily_features(
            extended_df,
            tme_maps=self.tme_maps,
        )

        # Extract forecast rows
        forecast_df = features_df[features_df["Date"].isin(forecast_dates)].copy()
        forecast_df = forecast_df.dropna(subset=self.feature_cols)

        # Predict in log space, then exponentiate
        X_forecast = forecast_df[self.feature_cols]
        y_pred_log = self.model.predict(X_forecast)
        forecast_df["Revenue"] = np.exp(y_pred_log)

        # Format output
        result = forecast_df[["Date", "Revenue"]].copy()
        result["Date"] = result["Date"].dt.date

        return _apply_cogs(result, self.margin_ratio)


# ────────────────────────────────────────────────────────────────────────────
# Evaluation Function
# ────────────────────────────────────────────────────────────────────────────


def evaluate_baselines_on_cv(
    sales_df: pd.DataFrame,
    cv_years: list[int] | None = None,
) -> pd.DataFrame:
    """Evaluate all baselines on walk-forward CV folds.

    For each CV year, this function:
    1. Splits: training uses data before cv_year, validation uses cv_year
    2. Trains each baseline on training data
    3. Predicts on validation year
    4. Computes metrics (MAPE, MAE, RMSE, R²)
    5. Returns aggregated results

    Args:
        sales_df: Full historical sales data
        cv_years: Years to use as validation periods. Defaults to CV_P1_YEARS.

    Returns:
        DataFrame with columns [Baseline, Year, MAPE, MAE, RMSE, R2]
        sorted by MAPE ascending
    """
    cv_years = cv_years or CV_P1_YEARS
    results = []

    for val_year in cv_years:
        # Train/val split
        train_df = sales_df[sales_df["Date"].dt.year < val_year].reset_index(drop=True)
        val_df = sales_df[sales_df["Date"].dt.year == val_year].reset_index(drop=True)

        val_dates = pd.DatetimeIndex(val_df["Date"])
        actual = val_df["Revenue"].values

        # Evaluate each baseline
        for baseline_name, baseline_class in [
            ("SeasonalNaive", SeasonalNaiveBaseline),
            ("AnchorYear", AnchorYearBaseline),
            ("FeatureBased", FeatureBasedBaseline),
        ]:
            try:
                baseline = baseline_class(train_df)
                preds_df = baseline.predict(val_dates)
                predicted = preds_df["Revenue"].values

                # Compute metrics
                metrics = compute_metrics(actual, predicted)
                metrics["Baseline"] = baseline_name
                metrics["Year"] = val_year
                results.append(metrics)

            except Exception as e:
                print(f"  Warning: {baseline_name} failed for {val_year}: {e}")

    # Aggregate results
    result_df = pd.DataFrame(results)
    if len(result_df) > 0:
        result_df = result_df.sort_values("mape")

    return result_df


# ────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ────────────────────────────────────────────────────────────────────────────


def main():
    """Evaluate all baselines and generate separate submission files."""

    print("=" * 70)
    print("  Baseline Forecast Evaluation & Generation")
    print("=" * 70)

    # Load data
    print("\n[1/4] Loading data ...")
    dataset = load_all()
    sales_df = dataset.sales
    print(f"   Sales loaded: {sales_df['Date'].min().date()} to {sales_df['Date'].max().date()}")

    # Evaluate on CV
    print("\n[2/4] Evaluating baselines on cross-validation folds ...")
    cv_results = evaluate_baselines_on_cv(sales_df)
    
    if len(cv_results) > 0:
        print("\nCV Performance Comparison:")
        # Format metrics for clean display
        styled_results = cv_results.copy()
        metric_cols = ["mape", "mae", "rmse", "r2"]
        for col in metric_cols:
            styled_results[col] = styled_results[col].map("{:.4f}".format)
        print(styled_results.to_string(index=False))
        
        # Summary by baseline
        summary = cv_results.groupby("Baseline")[metric_cols].mean()
        print("\nAverage Performance across folds:")
        print(summary.sort_values("mape").round(4).to_string())
    else:
        print("   Warning: No CV results generated.")

    # Generate predictions for all baselines
    print("\n[3/4] Generating final baseline predictions ...")
    forecast_dates = pd.date_range(PRED_START, PRED_END)

    for name, baseline_class in [
        ("SeasonalNaive", SeasonalNaiveBaseline),
        ("AnchorYear", AnchorYearBaseline),
        ("FeatureBased", FeatureBasedBaseline),
    ]:
        print(f"   Building {name} ...")
        try:
            baseline = baseline_class(sales_df)
            submission = baseline.predict(forecast_dates)

            # Save each baseline as a separate submission
            out_path = OUT_DIR / f"submission_baseline_{name.lower()}.csv"
            submission.to_csv(out_path, index=False)
            
            print(f"      ✓ Saved to {out_path}")
            _print_submission_summary(name, submission)
        except Exception as e:
            print(f"      × Failed: {e}")

    print("\n[4/4] Process complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
