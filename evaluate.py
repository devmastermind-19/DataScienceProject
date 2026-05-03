import pandas as pd
import os
import numpy as np
from neuralforecast.losses.numpy import mae, mse, mape

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
results_path = os.path.join(BASE_DIR, "data", "cv_results.csv")
out_metrics = os.path.join(BASE_DIR, "data", "metrics_summary.csv")

def main():
    print(f"Loading predictions from {results_path}...")
    if not os.path.exists(results_path):
        print("Predictions file not found! Please run `run.py` first.")
        return

    df = pd.read_csv(results_path)

    # Columns: unique_id, ds, cutoff, y, NBEATS, NBEATSx, NHITS, DLinear, Autoformer, Informer, FEDformer
    models = ['NBEATS', 'NBEATSx', 'NHITS', 'DLinear', 'Autoformer', 'Informer', 'FEDformer']
    
    y = df['y'].values
    
    metrics = []
    
    print("\n" + "="*50)
    print(f"{'Model':<15} | {'MAE':<10} | {'MSE':<10} | {'MAPE':<10}")
    print("="*50)

    for model in models:
        if model in df.columns:
            y_hat = df[model].values
            
            _mae = mae(y, y_hat)
            _mse = mse(y, y_hat)
            _mape = mape(y, y_hat)
            
            metrics.append({
                'Model': model,
                'MAE': round(_mae, 4),
                'MSE': round(_mse, 4),
                'MAPE': round(_mape, 4)
            })
            
            print(f"{model:<15} | {_mae:<10.4f} | {_mse:<10.4f} | {_mape:<10.4f}")
        else:
            print(f"{model:<15} | {'N/A':<10} | {'N/A':<10} | {'N/A':<10}")

    print("="*50)
    
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(out_metrics, index=False)
    print(f"\nSaved metrics summary to {out_metrics}")

if __name__ == "__main__":
    main()
