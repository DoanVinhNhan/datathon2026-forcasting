"""
FULL INTENSITY Hyper-parameter optimization script.
Target: Minimize Weighted MAE (40% Phase 1, 60% Phase 2)
Trials: 500
"""

import optuna
import pandas as pd
import numpy as np
import logging
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import CV_P1_YEARS, LGBM_MONTHLY_PARAMS, LGBM_DAILY_PARAMS
from data import load_all
from evaluation import run_cv_fold

logging.basicConfig(level=logging.ERROR)

def objective(trial, sales_df):
    # Expanded search space for Full Intensity mode
    monthly_params = {
        **LGBM_MONTHLY_PARAMS,
        "n_estimators": 3000, 
        "n_jobs": 1,
        "learning_rate": trial.suggest_float("m_lr", 0.001, 0.1, log=True),
        "num_leaves": trial.suggest_int("m_leaves", 5, 63),
        "max_depth": trial.suggest_int("m_depth", 3, 15),
        "min_child_samples": trial.suggest_int("m_min_child", 1, 15),
        "subsample": trial.suggest_float("m_subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("m_colsample", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("m_alpha", 1e-3, 50.0, log=True),
        "reg_lambda": trial.suggest_float("m_lambda", 1e-3, 50.0, log=True),
    }

    daily_params = {
        **LGBM_DAILY_PARAMS,
        "n_estimators": 3000,
        "n_jobs": 1,
        "learning_rate": trial.suggest_float("d_lr", 0.001, 0.1, log=True),
        "num_leaves": trial.suggest_int("d_leaves", 15, 127),
        "max_depth": trial.suggest_int("d_depth", 4, 18),
        "min_child_samples": trial.suggest_int("d_min_child", 5, 100),
        "subsample": trial.suggest_float("d_subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("d_colsample", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("d_alpha", 1e-3, 50.0, log=True),
        "reg_lambda": trial.suggest_float("d_lambda", 1e-3, 50.0, log=True),
    }

    try:
        results = []
        for year in CV_P1_YEARS:
            res = run_cv_fold(
                year, sales_df, verbose=False,
                monthly_params=monthly_params, daily_params=daily_params
            )
            results.append(res)

        p1_maes = [r["p1_mae"] for r in results]
        p2_maes = [r["p2_mae"] for r in results if not np.isnan(r["p2_mae"])]
        
        p1_score = np.mean(p1_maes)
        p2_score = np.mean(p2_maes) if p2_maes else p1_score
        
        # USER REQUESTED 60/40! (60% Phase 2, 40% Phase 1)
        final_score = (p1_score * 0.4) + (p2_score * 0.6)
        return final_score

    except Exception:
        return float("inf")

def main():
    print("="*60)
    print("  MAX INTENSITY OPTIMIZATION (60/40 WEIGHT)")
    print("="*60)
    print("Loading data...")
    dataset = load_all()
    sales_df = dataset.sales

    # Using Multivariate TPE for better coordination between params
    study = optuna.create_study(
        direction="minimize", 
        sampler=optuna.samplers.TPESampler(multivariate=True)
    )
    
    print("\nStarting 500 trials. This will take time, but the results will be premium.")
    study.optimize(lambda trial: objective(trial, sales_df), n_trials=100, n_jobs=-1)

    print("\n" + "="*60)
    print("  OPTIMIZATION COMPLETE")
    print("="*60)
    print(f"Best Weighted MAE: {study.best_value:,.2f}")
    
    print("\nCOPY THESE TO config/settings.py:")
    print("-" * 30)
    
    # Template output for easy copy-pasting
    print("\nLGBM_MONTHLY_PARAMS = dict(")
    print(f"    n_estimators=5000,")
    print(f"    learning_rate={study.best_params['m_lr']:.6f},")
    print(f"    max_depth={study.best_params['m_depth']},")
    print(f"    num_leaves={study.best_params['m_leaves']},")
    print(f"    subsample={study.best_params['m_subsample']:.4f},")
    print(f"    colsample_bytree={study.best_params['m_colsample']:.4f},")
    print(f"    min_child_samples={study.best_params['m_min_child']},")
    print(f"    reg_alpha={study.best_params['m_alpha']:.4f},")
    print(f"    reg_lambda={study.best_params['m_lambda']:.4f},")
    print(f"    random_state=42,")
    print(f"    verbose=-1,")
    print(")")

    print("\nLGBM_DAILY_PARAMS = dict(")
    print(f"    n_estimators=4000,")
    print(f"    learning_rate={study.best_params['d_lr']:.6f},")
    print(f"    max_depth={study.best_params['d_depth']},")
    print(f"    num_leaves={study.best_params['d_leaves']},")
    print(f"    subsample={study.best_params['d_subsample']:.4f},")
    print(f"    colsample_bytree={study.best_params['d_colsample']:.4f},")
    print(f"    min_child_samples={study.best_params['d_min_child']},")
    print(f"    reg_alpha={study.best_params['d_alpha']:.4f},")
    print(f"    reg_lambda={study.best_params['d_lambda']:.4f},")
    print(f"    random_state=42,")
    print(f"    verbose=-1,")
    print(")")
    print("="*60)

if __name__ == "__main__":
    main()
