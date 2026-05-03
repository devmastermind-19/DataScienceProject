"""
ablation_study.py  -  Component Impact Analysis (Ablation)
==========================================================
Systematically evaluates the impact of each improvisation component
by training NBEATSx under progressively enriched configurations:

  Config A  :  Base NBEATSx (univariate, 50 steps)  — replicates Phase 1
  Config B  :  NBEATSx + Compute Scaling (1000 steps, 168 input)
  Config C  :  NBEATSx + Compute + Temporal Encoders
  Config D  :  NBEATSx + Compute + Temporal + Weather Exogenous
  Config E  :  NBEATSx + Compute + Temporal + Weather + Multivariate (Full)

Output: data/ablation_results.csv

Author : F233078 & F233003
Course : Data Science
"""

import pandas as pd
import numpy as np
import os
import gc
import warnings

warnings.filterwarnings("ignore")

from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATSx

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "hourly_electricity_improved.csv")
OUT_PATH = os.path.join(BASE_DIR, "data", "ablation_results.csv")

HORIZON = 24


def compute_metrics(y, y_hat):
    mae = np.mean(np.abs(y - y_hat))
    mse = np.mean((y - y_hat) ** 2)
    mask = y != 0
    mape = np.mean(np.abs((y[mask] - y_hat[mask]) / y[mask]))
    return mae, mse, mape


def run_config(df, config_name, input_size, max_steps, futr_exog, hist_exog):
    """Train NBEATSx with a specific feature/hyperparameter configuration."""
    print(f"\n{'─' * 60}")
    print(f"  Ablation Config: {config_name}")
    print(f"  input_size={input_size}, max_steps={max_steps}")
    print(f"  futr_exog={futr_exog or 'None'}")
    print(f"  hist_exog={hist_exog or 'None'}")
    print(f"{'─' * 60}")

    kwargs = dict(
        h=HORIZON,
        input_size=input_size,
        max_steps=max_steps,
        batch_size=16,
        windows_batch_size=256,
        learning_rate=1e-3,
    )
    if futr_exog:
        kwargs["futr_exog_list"] = futr_exog
    if hist_exog:
        kwargs["hist_exog_list"] = hist_exog

    model = NBEATSx(**kwargs)
    nf = NeuralForecast(models=[model], freq="h")
    cv = nf.cross_validation(df=df, n_windows=1, step_size=24)

    y_true = cv["y"].values
    y_pred = cv["NBEATSx"].values
    mae_val, mse_val, mape_val = compute_metrics(y_true, y_pred)

    print(f"  → MAE={mae_val:.4f}, MSE={mse_val:.4f}, MAPE={mape_val:.4f}")

    del nf, model
    gc.collect()

    return {
        "Configuration": config_name,
        "input_size": input_size,
        "max_steps": max_steps,
        "n_futr_features": len(futr_exog) if futr_exog else 0,
        "n_hist_features": len(hist_exog) if hist_exog else 0,
        "MAE": round(mae_val, 4),
        "MSE": round(mse_val, 4),
        "MAPE": round(mape_val, 4),
    }


def main():
    print("[Ablation] Loading improved dataset ...")
    df = pd.read_csv(DATA_PATH)
    df["ds"] = pd.to_datetime(df["ds"])
    df["unique_id"] = df["unique_id"].astype(str)

    results = []

    # ---- Config A: Base replication (univariate, shallow) ----
    results.append(run_config(
        df, "A: Base NBEATSx (Phase 1 replica)",
        input_size=96, max_steps=50,
        futr_exog=None, hist_exog=None,
    ))

    # ---- Config B: Compute scaling only ----
    results.append(run_config(
        df, "B: + Compute Scaling (1000 steps)",
        input_size=168, max_steps=1000,
        futr_exog=None, hist_exog=None,
    ))

    # ---- Config C: + Temporal encoders ----
    temporal = ["hour_sin", "hour_cos", "dow_sin", "dow_cos",
                "month_sin", "month_cos"]
    results.append(run_config(
        df, "C: + Temporal Encoders",
        input_size=168, max_steps=1000,
        futr_exog=temporal, hist_exog=None,
    ))

    # ---- Config D: + Synthetic weather ----
    weather_temporal = temporal + ["Temperature", "Humidity"]
    results.append(run_config(
        df, "D: + Weather Exogenous",
        input_size=168, max_steps=1000,
        futr_exog=weather_temporal, hist_exog=None,
    ))

    # ---- Config E: Full pipeline (+ multivariate physics) ----
    physics = ["Voltage", "Global_intensity"]
    results.append(run_config(
        df, "E: Full Pipeline (All Improvements)",
        input_size=168, max_steps=1000,
        futr_exog=weather_temporal, hist_exog=physics,
    ))

    # ---- Save ----
    results_df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    results_df.to_csv(OUT_PATH, index=False)

    print("\n" + "=" * 80)
    print("  ABLATION STUDY — COMPLETE")
    print("=" * 80)
    print(results_df.to_string(index=False))
    print("=" * 80)
    print(f"\nSaved → {OUT_PATH}")


if __name__ == "__main__":
    main()
