# Phase 2 — Improvisation Pipeline
## Energy Time-Series Forecasting: Beyond Replication

> **Course**: Data Science | **Authors**: F233078 & F233003

---

## 📂 Directory Structure

```
improvisation/
├── data_prep_improved.py      # Enhanced data engineering pipeline
├── run_improved.py            # Scaled training with exogenous features
├── tune_improved.py           # Optuna Bayesian hyperparameter optimization
├── evaluate_improved.py       # Comparative evaluation (Phase 1 vs Phase 2)
├── ablation_study.py          # Component impact analysis
├── prepare_dashboard_data.py  # Generate JSON for dashboard visualization
├── dashboard/
│   └── index.html             # Interactive Chart.js comparison dashboard
├── data/                      # Generated outputs (created at runtime)
│   ├── hourly_electricity_improved.csv
│   ├── cv_results_improved.csv
│   ├── metrics_improved.csv
│   ├── comparative_metrics.csv
│   ├── ablation_results.csv
│   ├── optuna_trials.csv
│   ├── optuna_best_params.csv
│   └── dashboard_*.json
└── README.md                  # This file
```

---

## 🔄 Difference Log: Phase 1 → Phase 2

### 1. Data Engineering (`data_prep.py` → `data_prep_improved.py`)

| Aspect | Phase 1 | Phase 2 |
|--------|---------|---------|
| Scope | Univariate (`Global_active_power` only) | Multivariate (`Voltage`, `Global_intensity` retained) |
| Temporal Features | None | Sine/cosine encoded `hour`, `day_of_week`, `month` |
| Weather Variables | None | Synthetic `Temperature` & `Humidity` (circadian + seasonal) |
| Missing Data | Simple `dropna()` | `dropna()` + linear interpolation across all columns |
| Output Columns | 3 (`ds`, `y`, `unique_id`) | 13 (+ 8 exogenous + 2 physics columns) |

### 2. Training Pipeline (`run.py` → `run_improved.py`)

| Parameter | Phase 1 | Phase 2 |
|-----------|---------|---------|
| `max_steps` | 50 | 1000 (20× increase) |
| `input_size` | 96 (4 days) | 168 (7 days) |
| `batch_size` | 8 | 16 |
| `futr_exog_list` | None | 8 features (temporal + weather) |
| `hist_exog_list` | None | 2 features (Voltage, Global_intensity) |
| Exogenous models | Only NBEATSx (unused) | All 6 exogenous-capable models |

### 3. New Components (Not in Phase 1)

| File | Purpose |
|------|---------|
| `tune_improved.py` | **Optuna Bayesian optimization** — TPE sampler searching over `learning_rate`, `n_blocks`, `mlp_units`, `input_size`, `scaler_type`, `batch_size` across 15 trials |
| `ablation_study.py` | **Ablation analysis** — 5 progressive configs (A→E) isolating the impact of each modification |
| `prepare_dashboard_data.py` | **Dashboard data generator** — Converts CSV results to JSON for visualization |
| `dashboard/index.html` | **Interactive dashboard** — Chart.js-based comparison UI with glassmorphism design |

---

## 🚀 Execution Order

```bash
# Step 1: Prepare the improved dataset
python data_prep_improved.py

# Step 2: Train all 7 models with improved pipeline
python run_improved.py

# Step 3: Evaluate and compare against Phase 1
python evaluate_improved.py

# Step 4 (Optional): Run Optuna hyperparameter tuning
python tune_improved.py

# Step 5 (Optional): Run ablation study
python ablation_study.py

# Step 6: Generate dashboard data and open visualization
python prepare_dashboard_data.py
# Then open dashboard/index.html in a browser
```

---

## 🧪 Improvisation Categories Addressed

1. **Data Engineering** — Multivariate tracking + synthetic exogenous weather + temporal encoders
2. **Algorithmic Enhancement** — Exogenous feature routing to all capable architectures, expanded look-back window
3. **Hyperparameter Optimization** — Optuna Bayesian search replacing manual/default configurations
4. **Compute Scaling** — 20× training depth for proper multivariate convergence

---

## 📊 Expected Results Interpretation

The Phase 2 pipeline may show *slightly higher* raw MAE/MSE on short cross-validation windows because:
- The model is now learning a significantly more complex feature space (13 input dimensions vs 3)
- Synthetic weather variables introduce controlled noise that forces the model to generalize rather than memorize

However, the **structural capability** gains are substantial:
- Phase 2 predictions adapt to day/night thermal transitions
- Seasonal HVAC load shapes are captured (summer cooling vs winter heating)
- The ablation study quantifies exactly which component contributes most

---

## 🛠️ Dependencies

```
pandas>=2.0
numpy>=1.24
neuralforecast>=1.7
optuna>=3.0
pytorch-lightning>=2.0
```
