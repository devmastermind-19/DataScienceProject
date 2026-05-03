"""
tune_improved.py  -  Optuna Bayesian Hyperparameter Optimization for NBEATSx
=============================================================================
This script uses Optuna to systematically search for optimal hyperparameters
for the NBEATSx architecture on the improved (multivariate + exogenous)
dataset.

Search space:
  - learning_rate        : LogUniform [1e-4, 1e-2]
  - n_blocks             : List of 1-5 stacked blocks
  - mlp_units            : Hidden layer widths [128, 256, 512]
  - input_size           : [96, 168, 336]  (4-day, 7-day, 14-day look-back)
  - scaler_type          : ['standard', 'robust', 'minmax']

Objective: Minimize MAE on a 1-window cross-validation split.

Author : F233078 & F233003
Course : Data Science
"""

import pandas as pd
import numpy as np
import os
import gc
import warnings
import optuna

warnings.filterwarnings("ignore")

from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATSx
from neuralforecast.losses.numpy import mae

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "hourly_electricity_improved.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "data")

# ---------------------------------------------------------------------------
# Feature groups (must match data_prep_improved.py)
# ---------------------------------------------------------------------------
FUTR_EXOG = [
    "hour_sin", "hour_cos",
    "dow_sin", "dow_cos",
    "month_sin", "month_cos",
    "Temperature", "Humidity",
]
HIST_EXOG = [
    "Voltage",
    "Global_intensity",
]

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N_TRIALS = 15          # Number of Optuna trials (increase for better search)
HORIZON = 24
MAX_STEPS = 500        # Moderate steps for tuning speed vs. quality trade-off


def objective(trial, df):
    """Optuna objective: train NBEATSx with sampled hyperparameters."""

    # --- Sample hyperparameters ---
    lr = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    n_blocks_count = trial.suggest_int("n_blocks", 1, 5)
    n_blocks = [n_blocks_count] * 3  # stacks: trend, seasonality, generic
    mlp_width = trial.suggest_categorical("mlp_units", [128, 256, 512])
    input_size = trial.suggest_categorical("input_size", [96, 168, 336])
    scaler_type = trial.suggest_categorical(
        "scaler_type", ["standard", "robust", "minmax"]
    )
    batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])

    print(f"\n  Trial {trial.number}: lr={lr:.6f}, n_blocks={n_blocks_count}, "
          f"mlp={mlp_width}, input={input_size}, scaler={scaler_type}, "
          f"batch={batch_size}")

    try:
        model = NBEATSx(
            h=HORIZON,
            input_size=input_size,
            max_steps=MAX_STEPS,
            learning_rate=lr,
            n_blocks=n_blocks,
            mlp_units=[[mlp_width, mlp_width]] * sum(n_blocks),
            batch_size=batch_size,
            windows_batch_size=256,
            scaler_type=scaler_type,
            futr_exog_list=FUTR_EXOG,
            hist_exog_list=HIST_EXOG,
        )

        nf = NeuralForecast(models=[model], freq="h")
        cv = nf.cross_validation(df=df, n_windows=1, step_size=24)

        y_true = cv["y"].values
        y_pred = cv["NBEATSx"].values
        score = mae(y_true, y_pred)

        print(f"  Trial {trial.number} → MAE = {score:.4f}")

        del nf, model
        gc.collect()
        return score

    except Exception as e:
        print(f"  Trial {trial.number} failed: {e}")
        gc.collect()
        return float("inf")


def main():
    print("[Optuna] Loading improved dataset ...")
    df = pd.read_csv(DATA_PATH)
    df["ds"] = pd.to_datetime(df["ds"])
    df["unique_id"] = df["unique_id"].astype(str)

    print(f"[Optuna] Starting Bayesian search  ({N_TRIALS} trials) ...")
    study = optuna.create_study(
        direction="minimize",
        study_name="nbeatsx_tuning",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(lambda trial: objective(trial, df), n_trials=N_TRIALS)

    # ---- Report best ----
    print("\n" + "=" * 60)
    print("  OPTUNA SEARCH COMPLETE")
    print("=" * 60)
    print(f"  Best MAE  : {study.best_value:.4f}")
    print(f"  Best Params: {study.best_params}")
    print("=" * 60)

    # ---- Save results ----
    os.makedirs(RESULTS_DIR, exist_ok=True)

    trials_df = study.trials_dataframe()
    trials_path = os.path.join(RESULTS_DIR, "optuna_trials.csv")
    trials_df.to_csv(trials_path, index=False)
    print(f"[Optuna] Trial history saved → {trials_path}")

    best_path = os.path.join(RESULTS_DIR, "optuna_best_params.csv")
    best_df = pd.DataFrame([study.best_params])
    best_df["best_mae"] = study.best_value
    best_df.to_csv(best_path, index=False)
    print(f"[Optuna] Best params saved  → {best_path}")


if __name__ == "__main__":
    main()
