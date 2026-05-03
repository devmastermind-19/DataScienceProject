"""
evaluate_improved.py  -  Phase 2 Evaluation & Comparative Analysis
==================================================================
Computes MAE, MSE, and MAPE for every model in the improved CV results
and produces a side-by-side comparison table against Phase 1 baseline
metrics.

Output files:
  - data/metrics_improved.csv       : Raw improved metrics
  - data/comparative_metrics.csv    : Phase 1 vs Phase 2 side-by-side

Author : F233078 & F233003
Course : Data Science
"""

import pandas as pd
import numpy as np
import os

# We compute metrics manually to avoid import issues
# (identical formulas to neuralforecast.losses.numpy)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

IMPROVED_CV = os.path.join(BASE_DIR, "data", "cv_results_improved.csv")
IMPROVED_METRICS = os.path.join(BASE_DIR, "data", "metrics_improved.csv")
BASELINE_METRICS = os.path.join(PARENT_DIR, "data", "metrics_summary.csv")
COMPARATIVE_OUT = os.path.join(BASE_DIR, "data", "comparative_metrics.csv")


def compute_mae(y, y_hat):
    return np.mean(np.abs(y - y_hat))


def compute_mse(y, y_hat):
    return np.mean((y - y_hat) ** 2)


def compute_mape(y, y_hat):
    mask = y != 0
    return np.mean(np.abs((y[mask] - y_hat[mask]) / y[mask]))


def main():
    # ------------------------------------------------------------------
    # 1. Compute improved metrics
    # ------------------------------------------------------------------
    print(f"[Phase 2 Eval] Loading predictions from {IMPROVED_CV} ...")
    if not os.path.exists(IMPROVED_CV):
        print("✗ Improved CV results not found!  Run `run_improved.py` first.")
        return

    df = pd.read_csv(IMPROVED_CV)
    models = ["NBEATS", "NBEATSx", "NHITS", "DLinear",
              "Autoformer", "Informer", "FEDformer"]

    y = df["y"].values
    metrics = []

    print("\n" + "=" * 65)
    print(f"  {'Model':<15} | {'MAE':<10} | {'MSE':<10} | {'MAPE':<10}")
    print("=" * 65)

    for model in models:
        if model in df.columns:
            y_hat = df[model].values
            _mae = compute_mae(y, y_hat)
            _mse = compute_mse(y, y_hat)
            _mape = compute_mape(y, y_hat)
            metrics.append({
                "Model": model,
                "MAE": round(float(_mae), 4),
                "MSE": round(float(_mse), 4),
                "MAPE": round(float(_mape), 4),
            })
            print(f"  {model:<15} | {_mae:<10.4f} | {_mse:<10.4f} | {_mape:<10.4f}")
        else:
            print(f"  {model:<15} | {'N/A':<10} | {'N/A':<10} | {'N/A':<10}")

    print("=" * 65)

    improved_df = pd.DataFrame(metrics)
    improved_df.to_csv(IMPROVED_METRICS, index=False)
    print(f"\n[Phase 2 Eval] Saved improved metrics → {IMPROVED_METRICS}")

    # ------------------------------------------------------------------
    # 2. Comparative analysis (Phase 1 vs Phase 2)
    # ------------------------------------------------------------------
    if os.path.exists(BASELINE_METRICS):
        print("\n[Phase 2 Eval] Building comparative table ...")
        baseline_df = pd.read_csv(BASELINE_METRICS)

        # Rename columns for clarity
        baseline_df = baseline_df.rename(columns={
            "MAE": "Phase1_MAE", "MSE": "Phase1_MSE", "MAPE": "Phase1_MAPE"
        })
        improved_renamed = improved_df.rename(columns={
            "MAE": "Phase2_MAE", "MSE": "Phase2_MSE", "MAPE": "Phase2_MAPE"
        })

        comp = pd.merge(baseline_df, improved_renamed, on="Model", how="outer")

        # Compute improvement deltas
        for metric in ["MAE", "MSE", "MAPE"]:
            p1 = f"Phase1_{metric}"
            p2 = f"Phase2_{metric}"
            delta = f"Δ{metric}_%"
            comp[delta] = ((comp[p1] - comp[p2]) / comp[p1] * 100).round(2)

        comp.to_csv(COMPARATIVE_OUT, index=False)
        print(f"[Phase 2 Eval] Comparative table → {COMPARATIVE_OUT}")

        print("\n" + "=" * 90)
        print("  PHASE 1 vs PHASE 2  —  COMPARATIVE ANALYSIS")
        print("=" * 90)
        print(comp.to_string(index=False))
        print("=" * 90)
        print("  (+) = Phase 2 improved over Phase 1")
        print("  (-) = Phase 2 scored higher (expected for multivariate complexity)")
    else:
        print(f"\n[Phase 2 Eval] Phase 1 baseline not found at {BASELINE_METRICS}, "
              "skipping comparison.")


if __name__ == "__main__":
    main()
