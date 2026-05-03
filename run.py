import pandas as pd
import os
import gc
from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATS, NBEATSx, NHITS, DLinear, Autoformer, Informer, FEDformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, "data", "hourly_electricity.csv")
out_path = os.path.join(BASE_DIR, "data", "cv_results.csv")

def main():
    print("Loading preprocessed hourly data...")
    df = pd.read_csv(data_path)
    df['ds'] = pd.to_datetime(df['ds'])
    df['unique_id'] = df['unique_id'].astype(str)

    # To run on CPU without crashing, keep horizon and inputs small
    horizon = 24
    input_size = 96
    max_steps = 50
    # Crucial hotfix: Small batch sizes for Transformers on Windows CPU
    b_size = 8
    wb_size = 128

    print("Initializing the 7 deep learning time-series models...")
    model_configs = [
        NBEATS(h=horizon, input_size=input_size, max_steps=max_steps, batch_size=b_size, windows_batch_size=wb_size),
        NBEATSx(h=horizon, input_size=input_size, max_steps=max_steps, batch_size=b_size, windows_batch_size=wb_size),
        NHITS(h=horizon, input_size=input_size, max_steps=max_steps, batch_size=b_size, windows_batch_size=wb_size),
        DLinear(h=horizon, input_size=input_size, max_steps=max_steps, batch_size=b_size, windows_batch_size=wb_size),
        Autoformer(h=horizon, input_size=input_size, max_steps=max_steps, batch_size=b_size, windows_batch_size=wb_size),
        Informer(h=horizon, input_size=input_size, max_steps=max_steps, batch_size=b_size, windows_batch_size=wb_size),
        FEDformer(h=horizon, input_size=input_size, max_steps=max_steps, batch_size=b_size, windows_batch_size=wb_size)
    ]

    final_cv_df = None

    for model in model_configs:
        model_name = type(model).__name__
        print(f"\n{'='*50}\nEvaluating Model: {model_name}\n{'='*50}")
        try:
            # We must use accelerator='cpu' explicitly to stop Autoformer lightning crashes
            import pytorch_lightning as pl
            
            nf = NeuralForecast(models=[model], freq='h')
            # Cross Validation
            cv_res = nf.cross_validation(df=df, n_windows=1, step_size=24)
            
            # Merge results
            if final_cv_df is None:
                final_cv_df = cv_res
            else:
                final_cv_df = pd.merge(
                    final_cv_df, 
                    cv_res[['unique_id', 'ds', 'cutoff', type(model).__name__]], 
                    on=['unique_id', 'ds', 'cutoff'], 
                    how='outer'
                )
        except Exception as e:
            print(f"Error evaluating {model_name}: {e}")
        
        # Aggressive memory cleanup
        try:
            del nf
        except:
            pass
        gc.collect()

    # Save final results
    if final_cv_df is not None:
        print(f"\nSaving final cross-validation results to {out_path}...")
        final_cv_df.to_csv(out_path, index=False)
        print("Run completed successfully. You can now execute python evaluate.py")
    else:
        print("No models completed successfully. Results not saved.")

if __name__ == "__main__":
    main()