
import numpy as np
import pandas as pd

def apply_recovery_scaling(df_preds, sales_history):
    """
    Applies a data-driven recovery scaling factor derived from historical statistics.
    
    The logic is entirely formula-based:
    - Target: Long-term average (Mean) of yearly revenue.
    - Ceiling: Ratio of Historical Max to Historical Mean.
    - Activation: Only if momentum of the last 2 completed years is positive.
    """
    history = sales_history.copy()
    history["year"] = history["Date"].dt.year
    yearly_rev = history.groupby("year")["Revenue"].sum()
    
    # --- 1. Statistical Anchors ---
    target_level = yearly_rev.mean()
    
    max_ceiling_factor = yearly_rev.max() / yearly_rev.mean()
    
    # --- 2. Momentum Detection ---
    recent_years = sorted(history["year"].unique())
    if len(recent_years) < 2:
        return df_preds, 1.0
        
    y_curr, y_prev = recent_years[-1], recent_years[-2]
    rev_curr, rev_prev = yearly_rev[y_curr], yearly_rev[y_prev]
    
    # Recovery is active only if the most recent year outperformed the previous one
    is_recovering = rev_curr > rev_prev
    
    # --- 3. Factor Derivation ---
    if is_recovering:
        recent_performance = (rev_curr + rev_prev) / 2
        calculated_factor = target_level / recent_performance
        scaling_factor = np.clip(calculated_factor, 1.0, max_ceiling_factor)
    else:
        scaling_factor = 1.0
        
    # Apply to Revenue
    df_final = df_preds.copy()
    if "Revenue" in df_final.columns:
        df_final["Revenue"] = df_final["Revenue"] * scaling_factor
        
    return df_final, scaling_factor
