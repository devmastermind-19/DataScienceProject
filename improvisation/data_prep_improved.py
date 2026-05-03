"""
data_prep_improved.py  -  Phase 2 (Improvisation) Data Engineering Pipeline
=============================================================================
Extends the Phase 1 univariate pipeline with:
  1. Multivariate columns   : Voltage, Global_intensity retained alongside
                              the primary target Global_active_power.
  2. Temporal encoders      : hour_of_day, day_of_week, month_of_year
                              (sine-encoded to preserve cyclical continuity).
  3. Synthetic weather vars : Temperature & Humidity modeled via composite
                              sine waves that mimic circadian + seasonal
                              cycles.  These act as *future exogenous*
                              features (`futr_exog`) during training.
  4. Linear interpolation   : Applied across all numeric columns after
                              resampling to patch any NaN gaps.

Why synthetic weather?
  Real meteorological data for this exact household was unavailable; however,
  injecting physically plausible temperature/humidity curves teaches the
  model to recognize HVAC-driven load patterns (e.g., summer cooling peaks,
  winter heating ramps) that a purely endogenous pipeline cannot capture.

Author : F233078 & F233003
Course : Data Science
"""

import pandas as pd
import numpy as np
import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)
IN_PATH = os.path.join(PARENT_DIR, "data", "electricity.txt")
OUT_DIR = os.path.join(BASE_DIR, "data")
OUT_PATH = os.path.join(OUT_DIR, "hourly_electricity_improved.csv")


def build_synthetic_weather(ds_series: pd.Series) -> pd.DataFrame:
    """
    Generate synthetic Temperature and Humidity columns from datetime index.

    Temperature model:
        T(t) = 20 + 5·sin(2π·(hour-15)/24)          [daily cycle, peak 15:00]
                  + 10·sin(2π·(month-7)/12)           [seasonal cycle, peak July]
                  + ε                                  [small Gaussian noise]

    Humidity model:
        H(t) = 60 - 15·sin(2π·(hour-15)/24)          [inverse of daily temp]
                  - 10·sin(2π·(month-7)/12)           [inverse of seasonal temp]
                  + ε
    """
    hours = ds_series.dt.hour.values.astype(float)
    months = ds_series.dt.month.values.astype(float)

    np.random.seed(42)
    noise_t = np.random.normal(0, 1.0, size=len(ds_series))
    noise_h = np.random.normal(0, 1.5, size=len(ds_series))

    temperature = (
        20.0
        + 5.0 * np.sin(2 * np.pi * (hours - 15) / 24)
        + 10.0 * np.sin(2 * np.pi * (months - 7) / 12)
        + noise_t
    )
    humidity = (
        60.0
        - 15.0 * np.sin(2 * np.pi * (hours - 15) / 24)
        - 10.0 * np.sin(2 * np.pi * (months - 7) / 12)
        + noise_h
    )

    return pd.DataFrame({"Temperature": temperature, "Humidity": humidity})


def build_temporal_encoders(ds_series: pd.Series) -> pd.DataFrame:
    """
    Sine-encoded temporal features to preserve cyclical continuity.
    Using sin encoding avoids the discontinuity at period boundaries
    (e.g., hour 23 → 0) that raw integer encoding would introduce.
    """
    hour = ds_series.dt.hour.values.astype(float)
    dow = ds_series.dt.dayofweek.values.astype(float)
    month = ds_series.dt.month.values.astype(float)

    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * dow / 7),
        "dow_cos": np.cos(2 * np.pi * dow / 7),
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
    })


def main():
    print(f"[Phase 2] Loading raw data from {IN_PATH} ...")
    df = pd.read_csv(IN_PATH, sep=";", low_memory=False)

    # ---- Basic cleanup ----
    df.replace("?", np.nan, inplace=True)
    df["ds"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S"
    )

    # ---- Retain multivariate physics columns ----
    numeric_cols = ["Global_active_power", "Voltage", "Global_intensity"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[["ds"] + numeric_cols]
    df.rename(columns={"Global_active_power": "y"}, inplace=True)
    df.dropna(subset=["y"], inplace=True)

    # ---- Hourly resampling ----
    print("[Phase 2] Resampling to hourly frequency ...")
    df.set_index("ds", inplace=True)
    df_hourly = df.resample("h").mean().reset_index()
    df_hourly.dropna(subset=["y"], inplace=True)

    # Linear interpolation for any remaining NaN in auxiliary columns
    for col in ["Voltage", "Global_intensity"]:
        df_hourly[col] = df_hourly[col].interpolate(method="linear")

    # ---- Temporal encoders (sine / cosine) ----
    print("[Phase 2] Engineering temporal encoders ...")
    temporal = build_temporal_encoders(df_hourly["ds"])
    df_hourly = pd.concat([df_hourly, temporal], axis=1)

    # ---- Synthetic weather features ----
    print("[Phase 2] Generating synthetic weather variables ...")
    weather = build_synthetic_weather(df_hourly["ds"])
    df_hourly = pd.concat([df_hourly, weather], axis=1)

    # ---- NeuralForecast unique_id ----
    df_hourly["unique_id"] = "1"

    # ---- Persist ----
    os.makedirs(OUT_DIR, exist_ok=True)
    df_hourly.to_csv(OUT_PATH, index=False)
    print(f"[Phase 2] Saved improved dataset → {OUT_PATH}")
    print(f"[Phase 2] Shape: {df_hourly.shape}")
    print(f"[Phase 2] Columns: {list(df_hourly.columns)}")
    print(df_hourly.head())


if __name__ == "__main__":
    main()
