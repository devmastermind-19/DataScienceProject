"""
prepare_dashboard_data.py  -  Generate Dashboard-Ready JSON/CSV
================================================================
Reads all Phase 1 & Phase 2 results and produces structured JSON files
that can be consumed by a local HTML dashboard (Chart.js based).

Output files (in data/):
  - dashboard_metrics.json    : Comparative metrics table
  - dashboard_predictions.json: Actual vs Predicted time-series for plotting
  - dashboard_ablation.json   : Ablation study results

Author : F233078 & F233003
Course : Data Science
"""

import pandas as pd
import numpy as np
import os
import json

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")

# Input files
BASELINE_METRICS = os.path.join(PARENT_DIR, "data", "metrics_summary.csv")
IMPROVED_METRICS = os.path.join(DATA_DIR, "metrics_improved.csv")
IMPROVED_CV = os.path.join(DATA_DIR, "cv_results_improved.csv")
BASELINE_CV = os.path.join(PARENT_DIR, "data", "cv_results.csv")
ABLATION_FILE = os.path.join(DATA_DIR, "ablation_results.csv")

# Output files
METRICS_JSON = os.path.join(DATA_DIR, "dashboard_metrics.json")
PREDICTIONS_JSON = os.path.join(DATA_DIR, "dashboard_predictions.json")
ABLATION_JSON = os.path.join(DATA_DIR, "dashboard_ablation.json")


class NumpyEncoder(json.JSONEncoder):
    """Handle numpy types in JSON serialization."""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Comparative Metrics JSON
    # ------------------------------------------------------------------
    metrics_data = {"phase1": [], "phase2": []}

    if os.path.exists(BASELINE_METRICS):
        p1 = pd.read_csv(BASELINE_METRICS)
        metrics_data["phase1"] = p1.to_dict(orient="records")
        print(f"[Dashboard] Loaded Phase 1 metrics ({len(p1)} models)")

    if os.path.exists(IMPROVED_METRICS):
        p2 = pd.read_csv(IMPROVED_METRICS)
        metrics_data["phase2"] = p2.to_dict(orient="records")
        print(f"[Dashboard] Loaded Phase 2 metrics ({len(p2)} models)")

    with open(METRICS_JSON, "w") as f:
        json.dump(metrics_data, f, indent=2, cls=NumpyEncoder)
    print(f"[Dashboard] Metrics  → {METRICS_JSON}")

    # ------------------------------------------------------------------
    # 2. Predictions JSON (for time-series overlay charts)
    # ------------------------------------------------------------------
    predictions_data = {"phase1": {}, "phase2": {}}
    models = ["NBEATS", "NBEATSx", "NHITS", "DLinear",
              "Autoformer", "Informer", "FEDformer"]

    if os.path.exists(BASELINE_CV):
        cv1 = pd.read_csv(BASELINE_CV)
        cv1["ds"] = pd.to_datetime(cv1["ds"])
        predictions_data["phase1"]["timestamps"] = cv1["ds"].dt.strftime(
            "%Y-%m-%d %H:%M").tolist()
        predictions_data["phase1"]["actual"] = cv1["y"].tolist()
        for m in models:
            if m in cv1.columns:
                predictions_data["phase1"][m] = cv1[m].tolist()

    if os.path.exists(IMPROVED_CV):
        cv2 = pd.read_csv(IMPROVED_CV)
        cv2["ds"] = pd.to_datetime(cv2["ds"])
        predictions_data["phase2"]["timestamps"] = cv2["ds"].dt.strftime(
            "%Y-%m-%d %H:%M").tolist()
        predictions_data["phase2"]["actual"] = cv2["y"].tolist()
        for m in models:
            if m in cv2.columns:
                predictions_data["phase2"][m] = cv2[m].tolist()

    with open(PREDICTIONS_JSON, "w") as f:
        json.dump(predictions_data, f, indent=2, cls=NumpyEncoder)
    print(f"[Dashboard] Predictions → {PREDICTIONS_JSON}")

    # ------------------------------------------------------------------
    # 3. Ablation JSON
    # ------------------------------------------------------------------
    if os.path.exists(ABLATION_FILE):
        abl = pd.read_csv(ABLATION_FILE)
        ablation_data = abl.to_dict(orient="records")
        with open(ABLATION_JSON, "w") as f:
            json.dump(ablation_data, f, indent=2, cls=NumpyEncoder)
        print(f"[Dashboard] Ablation  → {ABLATION_JSON}")
    else:
        print("[Dashboard] No ablation data found (run ablation_study.py first)")

    print("\n[Dashboard] All dashboard data files generated successfully.")
    print("[Dashboard] Open dashboard/index.html in a browser to view.")


if __name__ == "__main__":
    main()
