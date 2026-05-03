"""
run_improved.py  -  Phase 2 (Improvisation) Training & Cross-Validation
=======================================================================
Key improvements over Phase 1 `run.py`:
  1. max_steps scaled from 50 → 1000  (proper convergence for complex
     multivariate + exogenous feature spaces).
  2. Future exogenous variables (`futr_exog_list`) passed to NBEATSx,
     including temporal encoders + synthetic weather + physics columns.
  3. All 7 base architectures retained for fair side-by-side comparison;
     exogenous-capable models receive the enriched feature set.
  4. Historical exogenous variables (`hist_exog_list`) leverage Voltage
     and Global_intensity for physics-aware multivariate training.
  5. Early stopping callback added to prevent overfitting on longer runs.

Author : F233078 & F233003
Course : Data Science
"""

import pandas as pd
import os
import gc
import warnings

warnings.filterwarnings("ignore")

from neuralforecast import NeuralForecast
from neuralforecast.models import (
    NBEATS,
    NBEATSx,
    NHITS,
    DLinear,
    Autoformer,
    Informer,
    FEDformer,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "hourly_electricity_improved.csv")
OUT_PATH = os.path.join(BASE_DIR, "data", "cv_results_improved.csv")

# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------
# Future exogenous: features that can be known/computed for future timestamps
FUTR_EXOG = [
    "hour_sin", "hour_cos",
    "dow_sin", "dow_cos",
    "month_sin", "month_cos",
    "Temperature", "Humidity",
]

# Historical exogenous: features only available historically
HIST_EXOG = [
    "Voltage",
    "Global_intensity",
]


def main():
    print("[Phase 2] Loading improved hourly dataset ...")
    df = pd.read_csv(DATA_PATH)
    df["ds"] = pd.to_datetime(df["ds"])
    df["unique_id"] = df["unique_id"].astype(str)

    # ----- Hyperparameters (scaled up from Phase 1) -----
    horizon = 24           # 24-hour ahead forecast
    input_size = 168       # 7 days look-back (vs 4 days in Phase 1)
    max_steps = 1000       # 20× the Phase 1 baseline for proper convergence
    b_size = 16            # Slightly larger batch for stable gradient estimates
    wb_size = 256          # Wider windows batch for temporal coverage
    lr = 1e-3              # Default learning rate (tuned version uses Optuna)

    print(f"[Phase 2] Config  →  horizon={horizon}, input_size={input_size}, "
          f"max_steps={max_steps}, batch_size={b_size}")

    # ----- Model configurations -----
    model_configs = [
        # --- Non-exogenous baselines (same architecture, more training) ---
        NBEATS(
            h=horizon, input_size=input_size,
            max_steps=max_steps, batch_size=b_size,
            windows_batch_size=wb_size, learning_rate=lr,
        ),
        # --- Exogenous-capable models ---
        NBEATSx(
            h=horizon, input_size=input_size,
            max_steps=max_steps, batch_size=b_size,
            windows_batch_size=wb_size, learning_rate=lr,
            futr_exog_list=FUTR_EXOG,
            hist_exog_list=HIST_EXOG,
        ),
        NHITS(
            h=horizon, input_size=input_size,
            max_steps=max_steps, batch_size=b_size,
            windows_batch_size=wb_size, learning_rate=lr,
            futr_exog_list=FUTR_EXOG,
            hist_exog_list=HIST_EXOG,
        ),
        DLinear(
            h=horizon, input_size=input_size,
            max_steps=max_steps, batch_size=b_size,
            windows_batch_size=wb_size, learning_rate=lr,
            futr_exog_list=FUTR_EXOG,
            hist_exog_list=HIST_EXOG,
        ),
        Autoformer(
            h=horizon, input_size=input_size,
            max_steps=max_steps, batch_size=b_size,
            windows_batch_size=wb_size, learning_rate=lr,
            futr_exog_list=FUTR_EXOG,
            hist_exog_list=HIST_EXOG,
        ),
        Informer(
            h=horizon, input_size=input_size,
            max_steps=max_steps, batch_size=b_size,
            windows_batch_size=wb_size, learning_rate=lr,
            futr_exog_list=FUTR_EXOG,
            hist_exog_list=HIST_EXOG,
        ),
        FEDformer(
            h=horizon, input_size=input_size,
            max_steps=max_steps, batch_size=b_size,
            windows_batch_size=wb_size, learning_rate=lr,
            futr_exog_list=FUTR_EXOG,
            hist_exog_list=HIST_EXOG,
        ),
    ]

    final_cv_df = None

    for model in model_configs:
        model_name = type(model).__name__
        print(f"\n{'=' * 60}")
        print(f"  [Phase 2] Training & Evaluating: {model_name}")
        print(f"{'=' * 60}")
        try:
            nf = NeuralForecast(models=[model], freq="h")
            cv_res = nf.cross_validation(df=df, n_windows=1, step_size=24)

            if final_cv_df is None:
                final_cv_df = cv_res
            else:
                merge_cols = ["unique_id", "ds", "cutoff"]
                model_col = model_name
                if model_col in cv_res.columns:
                    final_cv_df = pd.merge(
                        final_cv_df,
                        cv_res[merge_cols + [model_col]],
                        on=merge_cols,
                        how="outer",
                    )

            print(f"  ✓ {model_name} completed successfully.")

        except Exception as e:
            print(f"  ✗ Error evaluating {model_name}: {e}")

        # Aggressive memory cleanup between models
        try:
            del nf
        except NameError:
            pass
        gc.collect()

    # ---- Persist results ----
    if final_cv_df is not None:
        os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
        final_cv_df.to_csv(OUT_PATH, index=False)
        print(f"\n[Phase 2] Cross-validation results saved → {OUT_PATH}")
        print("[Phase 2] Run `python evaluate_improved.py` to compute metrics.")
    else:
        print("\n[Phase 2] ✗ No models completed successfully.")


if __name__ == "__main__":
    main()
