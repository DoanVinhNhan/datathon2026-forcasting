"""
Two-Phase Hierarchical Revenue Forecasting
==========================================

Package layout
--------------
config/         — project-level constants (paths, dates, hyper-parameters)
data/           — raw data ingestion and validation
features/       — feature engineering (monthly, daily, COGS, TME)
models/         — LightGBM training and smearing-corrected inference
evaluation/     — walk-forward CV, metrics
pipeline/       — end-to-end orchestrator (entry point: pipeline/run.py)
"""