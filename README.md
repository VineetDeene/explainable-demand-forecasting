# Explainable Hybrid Supply-Chain Demand Forecasting

28-day retail demand forecasting on the Kaggle **M5 Forecasting Accuracy** data with model comparison, explainability and
explanation-reliability tests, hierarchical reconciliation, and assumption-driven inventory recommendations.
**Read `PROJECT_STATUS.md`: it states exactly what was executed and what was not.**

## Models and what has actually been run
| Model | Implementation | Executed? |
|---|---|---|
| naive, seasonal-naive, moving average | numpy | yes (synthetic + real M5, by the author/user) |
| GBM (direct multi-horizon, Poisson) | LightGBM if installed, else scikit-learn HistGB (recorded per run) | yes (both backends; real M5 with sklearn backend) |
| SARIMAX (weekly seasonal, event/SNAP exog) | statsmodels, `max_series` representative series | **no - needs your first run** |
| LSTM (multi-horizon, early stopping, checkpoints) | PyTorch | **no - needs your first run** |
| Temporal Fusion Transformer | **custom** PyTorch implementation after Lim et al. 2021 (not the pytorch-forecasting library), quantiles 0.1/0.5/0.9, variable-selection + attention outputs | **no - needs your first run** |
| Prophet | not implemented (SARIMAX was chosen as the statistical benchmark) | - |

Run `python scripts/smoke_deep_models.py` first: it executes tiny versions of SARIMAX/LSTM/TFT and their tests (~1-3 min). A missing
optional package makes its model **skip with a recorded warning** (never replaced by another model); `configs/full.yaml` instead fails loudly.

## Design in brief
* **Direct, global multi-horizon**: one row per (series, origin, horizon). Features use only information up to the origin
  (future prices are NOT assumed known; calendar/SNAP are scheduled hence known). Table: `features/engineering.py::FEATURE_AVAILABILITY`.
* **Splits**: validation then test windows at the end; a training origin must have all targets observed before the first evaluation origin
  (`evaluation/splits.py`). Deep models additionally purge training origins that overlap their early-stopping targets. All models are scored on identical origins/targets;
  models covering only a series subset (SARIMAX) are also compared with everyone else on the **common subset** (`*_common_subset` phases/tables).
* **Metrics**: MAE, RMSE, WMAPE, MASE, bias, horizon/segment/hierarchy-level errors, **WRMSSE** (M5 formula, `evaluation/wrmsse.py`; on a subset it is *not* comparable
  with the official leaderboard), prediction-interval coverage (TFT), runtime/memory. Zero denominators give NaN, never 0.
* **Demand profiling**: smooth / erratic / intermittent / lumpy (Syntetos-Boylan) from history before the first evaluated origin; errors reported per class.
* **Explainability**: GBM permutation importance + occlusion (always), SHAP (if `shap` installed), TFT variable-selection and attention (if TFT trained).
  Stability (Spearman / top-k Jaccard across origins) and faithfulness (top-k vs random-k perturbation, Spearman of importance vs prediction shift).
  Group-level share comparison (`importance_groups.csv`) puts permutation, SHAP and TFT weights side by side **without treating them as equivalent**.
  None of these is evidence of causality; limitations in `reports/limitations.md`.
* **Hierarchy**: 12 M5 levels (sparse S matrix), bottom-up, OLS / WLS / MinT-shrink reconciliation, numerical coherence checks, WRMSSE per method.
* **Inventory**: documented formulas (`inventory/policies.py`) and periodic-review order-up-to simulation over every test window. Lead time, service level, costs
  and initial stock are **assumptions** in `configs/default.yaml`; results are simulated, not business outcomes.

## Setup
Windows (PowerShell): `python -m venv .venv ; .venv\Scripts\Activate.ps1 ; pip install -r requirements.txt`
Colab: `!pip install -r requirements.txt` (use a GPU runtime for LSTM/TFT; `device: auto` picks CUDA when available)
Linux/macOS: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
(If `torch` has no wheel for your Python version, install a supported Python or skip deep models; everything else still works.)

## Commands
```bash
python -m pytest                                   # or: python scripts/run_tests_fallback.py   (deep tests skip if torch/statsmodels absent)
python scripts/smoke_deep_models.py                # verify SARIMAX / LSTM / TFT on your machine

# synthetic, fast (labelled SYNTHETIC everywhere)
python scripts/run_pipeline.py --config configs/sample.yaml --stages all                 # baselines + GBM
python scripts/run_pipeline.py --config configs/sample_full.yaml --stages all            # all models, tiny sizes

# real M5: put the 3 CSVs in data/raw/, then
python scripts/validate_data.py
python scripts/run_pipeline.py --config configs/m5_rolling.yaml --source m5 --max-series 300 --stages all      # baselines+GBM, 4 test windows
python scripts/run_pipeline.py --config configs/full.yaml --source m5 --max-series 300 --stages all            # ALL models (slow on CPU; use a GPU for LSTM/TFT)

python scripts/generate_report.py --source m5      # -> reports/results_m5.md (rendered from saved files only)
python scripts/diagnose_gbm.py --config configs/sample.yaml   # validation-only GBM backend/objective sweep
streamlit run app/streamlit_app.py
```
Stages: `--stages backtest explain hierarchy inventory` can run independently (later stages read saved artifacts). Other options: `--models ...`, `--max-series N`, `--seed S`.
Real mode never falls back to synthetic data. Results: `results/<source>/`, models: `artifacts/models/<source>/`.

## Deployment
`DEPLOYMENT.md`: Streamlit Community Cloud, Docker and Hugging Face Spaces (read-only results viewer, small `app/requirements.txt`).
`python scripts/check_deploy_imports.py` verifies the dashboard code needs no torch/sklearn. `.github/workflows/ci.yml` runs the tests on GitHub.

## Repository layout
`configs/ src/demand_forecasting/{data,features,models,evaluation,explainability,hierarchy,inventory,utils} app/ scripts/ tests/ notebooks/ results/ artifacts/ reports/`
Notebooks (`01_data_audit`, `02_model_comparison`, `03_explainability`, `04_hierarchy_inventory`) read the saved results; set `SOURCE` in the first cell.

## Limitations
`reports/limitations.md` and `PROJECT_STATUS.md`.
