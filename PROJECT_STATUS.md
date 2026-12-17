# PROJECT_STATUS
Legend: IMPLEMENTED (code exists) | TESTED (tests executed and passed) | EXECUTED (run end to end) | UNEXECUTED (written, never run by the author) | NOT_IMPLEMENTED

Verification environments: (a) author sandbox: Python 3.12, numpy/pandas/scipy/scikit-learn only (no torch, statsmodels, lightgbm, shap, streamlit, plotly, pytest, no network);
(b) the user's Windows machine (Python 3.13): validate_data + full pipeline on real M5 (300-series subset, sklearn backend), LightGBM sweep, fallback test run (34 tests at that time).

| Component | Status | Evidence |
|---|---|---|
| Config, data ingestion/validation, synthetic generator, panel, joins | TESTED | sandbox tests; real M5 validated by user (30,490 series, 1,913 days) |
| Leakage-safe features + chronological splits | TESTED | corrupt-future test, overlap tests |
| Baselines (naive, seasonal-naive, moving average) | TESTED + EXECUTED on real M5 | user run |
| GBM (LightGBM / sklearn backends) | TESTED + EXECUTED | LightGBM sweep (user); sklearn real-M5 run (user). Drops constant/all-NaN columns |
| Metrics MAE/RMSE/WMAPE/MASE/bias | TESTED | hand-calculated |
| WRMSSE (M5 formula) | TESTED (hand-calculated) ; integrated in backtest + hierarchy ; NOT yet run on real M5 | `evaluation/wrmsse.py` |
| Demand profiling (smooth/erratic/intermittent/lumpy) | TESTED | per-class error tables |
| Common-subset comparison, quantile/interval coverage plumbing, model save, loss-curve figure | TESTED with stand-in models | tests/test_plumbing_new_models.py |
| Optional-model registry (skip vs error policy) | TESTED | never substitutes a model |
| SARIMAX (statsmodels) | IMPLEMENTED, **UNEXECUTED** | test skips without statsmodels |
| LSTM (PyTorch) | IMPLEMENTED, **UNEXECUTED** | test skips without torch |
| TFT (custom PyTorch) incl. quantiles, VSN/attention interpretation | IMPLEMENTED, **UNEXECUTED** | test skips without torch |
| Prophet | NOT_IMPLEMENTED | SARIMAX chosen |
| SHAP | EXECUTED by user (file produced; contents not reviewed by author) | explainability/shap_analysis.py |
| Permutation/occlusion, stability, faithfulness, group shares | TESTED + EXECUTED (synthetic + user's real M5) | |
| Hierarchy, reconciliation (OLS/WLS/MinT-shrink), coherence | TESTED + EXECUTED on real M5 (1,033 nodes, MinT ran after memory fix) | user run |
| Inventory formulas + multi-window simulation | TESTED + EXECUTED | simulated only |
| Dashboard service layer | TESTED | |
| Streamlit pages (6) | IMPLEMENTED, **UNEXECUTED** | py_compile only |
| Notebooks (4) | EXECUTED (code cells run in sandbox on synthetic results) | read saved results |

## Test status (sandbox)
`python scripts/run_tests_fallback.py` -> 44 passed, 0 failed, 5 skipped (the 5 skips are torch/statsmodels tests). pytest itself was never available to the author.

## What you must run to complete verification (in this order)
1. `python scripts/run_tests_fallback.py`  (or `pytest`) and `python scripts/smoke_deep_models.py` -> first real execution of SARIMAX/LSTM/TFT. Send any traceback.
2. `python scripts/run_pipeline.py --config configs/sample_full.yaml --stages all` (all models on synthetic).
3. `python scripts/run_pipeline.py --config configs/full.yaml --source m5 --max-series 300 --stages all`, then `python scripts/generate_report.py --source m5`.
4. `streamlit run app/streamlit_app.py` and click through the six pages.

## Findings / history
- Seasonal-naive forecasts are linear -> already coherent; the hierarchy experiment therefore uses independent flat GBM forecasts over all nodes.
- The LightGBM 'discrepancy' (0.60 WMAPE) was a misreading of a tiny test config (25 trees); the real sweep showed 120 trees underfit (default now 600).
- Real M5 (300 series, 1 window): GBM ~ moving average (0.755 vs 0.750 WMAPE). No ranking claim is supported.
- Fixes driven by user runs: constant/all-NaN column crash on aggregate nodes; MinT shrinkage memory (15 GiB -> O(n^2)); inventory now covers all test windows.
- Not claimed anywhere: official M5 scores, causal explanations, real inventory outcomes.

## Update: deployment files added, project re-imported
- The author's sandbox copy was lost (reset); the user's tested folder was re-uploaded and is now the source of truth. Re-run of the suite from it: 44 passed, 5 skipped (deep tests need torch/statsmodels, which only the user's machine has).
- Added: Dockerfile, .dockerignore, app/requirements.txt (dashboard-only deps), .streamlit/config.toml, .github/workflows/ci.yml, DEPLOYMENT.md, scripts/check_deploy_imports.py.
  `check_deploy_imports.py` EXECUTED (author sandbox): the dashboard data layer, inventory module and synthetic panel run with torch/sklearn/lightgbm/shap/statsmodels/matplotlib/joblib blocked => app/requirements.txt (numpy, pandas, scipy, PyYAML, streamlit, plotly) is sufficient for the non-UI code. Docker build and Streamlit Cloud deployment NOT executed (no Docker/Streamlit available to the author).
- Page 2 now shows a clear message instead of crashing when raw M5 files are missing (deployment case). .gitignore now excludes results/m5/ (derived from Kaggle data).
- Fixed the harmless PyTorch warning in deep_common.py (`float(loss.detach())`).

## Update: author-run verification on REAL M5 (sandbox, 100-series seeded subset, 4 test windows, scikit-learn GBM)
Purpose: prove the new code paths (WRMSSE, 4-window inventory/hierarchy, MinT, demand classes) run on real data. NOT the user's official experiment; 100 series is small; SHAP/TFT/LSTM/SARIMAX were not part of this run (no packages in the sandbox).
Test windows (origins 1800/1828/1856/1884), measured:
| model | test WMAPE | test WRMSSE (bottom-up, subset formula) |
|---|---|---|
| naive | 1.008 | 1.466 |
| seasonal_naive | 0.815 | 1.079 |
| moving_average | 0.697 | 0.990 |
| gbm (sklearn) | 0.731 | 0.999 |
- GBM is better than the moving average on validation WRMSSE (0.873 vs 0.973) but not on test WMAPE/WRMSSE: no ranking claim is supported.
- Hierarchy (430 nodes): independent flat GBM forecasts are incoherent (max gap 49.5 units); every reconciliation method (ols, wls_struct, wls_var, mint_shrink) verified coherent. Mean WRMSSE: flat 0.920, ols 0.891, wls_struct 0.836, wls_var/mint_shrink 0.838, bottom-up of node-GBM 0.813 (best). Subset + 4 windows + one seed: descriptive only.
- Inventory (95% service level, pooled over 4 windows, simulated under configured assumptions): baseline cost 11,812; seasonal-naive-driven 10,039; GBM-driven 17,387 (GBM policy places many more orders: 7,388 vs 4,804, and the order cost is an assumption).
- WMAPE by demand class (test): erratic GBM 0.688 / MA 0.699; intermittent GBM 0.716 / MA 0.674; lumpy GBM 0.784 / MA 0.774.
- Stability (mean Spearman across origins) 0.776; Spearman(importance, prediction shift) 0.899 (permutation-based; SHAP not run here).

## Remaining (needs the user's machine)
1. `python scripts/run_pipeline.py --config configs/sample_full.yaml --stages all`  (all models on synthetic).
2. `python scripts/run_pipeline.py --config configs/full.yaml --source m5 --max-series 300 --stages all` then `python scripts/generate_report.py --source m5` (SARIMAX/LSTM/TFT accuracy on real M5; SHAP).
3. Run `streamlit run app/streamlit_app.py`, click all six pages. Build the Docker image / deploy per DEPLOYMENT.md.
4. Write the technical report and viva notes from the measured numbers.
