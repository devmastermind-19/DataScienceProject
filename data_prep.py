import pandas as pd
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
in_path = os.path.join(BASE_DIR, "data", "electricity.txt")
out_path = os.path.join(BASE_DIR, "data", "hourly_electricity.csv")

def main():
    print(f"Loading data from {in_path}...")
    df = pd.read_csv(in_path, sep=";", low_memory=False)

    print("Preprocessing...")
    # Replace '?' with NaN
    df.replace('?', np.nan, inplace=True)
    
    # Parse date and time to datetime 'ds'
    df['ds'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format="%d/%m/%Y %H:%M:%S")
    
    # Convert target column to float
    df['Global_active_power'] = pd.to_numeric(df['Global_active_power'], errors='coerce')

    df = df[['ds', 'Global_active_power']]
    df.rename(columns={'Global_active_power': 'y'}, inplace=True)
    df.dropna(subset=['y'], inplace=True)

    print("Resampling to hourly...")
    # Resample to hourly to reduce computational load and simulate hourly energy forecasting
    df.set_index('ds', inplace=True)
    df_hourly = df.resample('h').mean()
    df_hourly = df_hourly.reset_index()

    # Drop potential NaNs inserted by resampling empty hours
    df_hourly.dropna(subset=['y'], inplace=True)

    # Add unique_id for neuralforecast
    df_hourly['unique_id'] = "1"

    print(f"Saving to {out_path}...")
    df_hourly.to_csv(out_path, index=False)
    print("Done! Hourly dataset shape:", df_hourly.shape)
    print(df_hourly.head())

if __name__ == "__main__":
    main()
