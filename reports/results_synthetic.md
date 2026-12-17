# Measured results - SYNTHETIC data (not real M5)

Generated from `results/synthetic/` (run 2026-11-19T21:48:31.492491+00:00, seed 42, 48 series x 420 days).

> **SYNTHETIC DATA.** These numbers verify that the software works. They say nothing about real retail forecasting performance or real M5 results.

## Overall metrics - validation
| model          | backend                        |   n_series |   wmape |   mase |   rmse |    mae |    bias |   wrmsse_bottom_up |   train_seconds |   inference_seconds |
|:---------------|:-------------------------------|-----------:|--------:|-------:|-------:|-------:|--------:|-------------------:|----------------:|--------------------:|
| naive          | nan                            |         48 |  0.5255 | 1.0603 | 3.5496 | 2.3021 |  0.494  |             0.803  |          0      |              0.0027 |
| seasonal_naive | nan                            |         48 |  0.4837 | 1.0307 | 3.2585 | 2.119  | -0.4226 |             0.742  |          0      |              0.0023 |
| moving_average | nan                            |         48 |  0.4198 | 0.8584 | 2.9652 | 1.8393 | -0.5119 |             0.7626 |          0      |              0.0023 |
| gbm            | sklearn_hist_gradient_boosting |         48 |  0.3871 | 0.8279 | 2.5828 | 1.6959 | -0.3925 |             0.6342 |          2.8479 |              0.024  |

## Overall metrics - test
| model          | backend                        |   n_series |   wmape |   mase |   rmse |    mae |    bias |   wrmsse_bottom_up |   train_seconds |   inference_seconds |
|:---------------|:-------------------------------|-----------:|--------:|-------:|-------:|-------:|--------:|-------------------:|----------------:|--------------------:|
| naive          | nan                            |         48 |  0.5711 | 1.2341 | 4.0287 | 2.6488 |  0.6116 |             1.0442 |          0      |              0.0026 |
| seasonal_naive | nan                            |         48 |  0.4873 | 1.0901 | 3.4133 | 2.2604 | -0.2366 |             0.9103 |          0      |              0.0023 |
| moving_average | nan                            |         48 |  0.4302 | 0.9534 | 3.1047 | 1.9956 | -0.2574 |             0.835  |          0      |              0.0023 |
| gbm            | sklearn_hist_gradient_boosting |         48 |  0.3648 | 0.8705 | 2.4899 | 1.6921 | -0.0259 |             0.5832 |          2.2264 |              0.0247 |

> wrmsse_bottom_up = M5 WRMSSE formula on this subset/window from bottom-level forecasts aggregated up the hierarchy; NOT comparable with the official leaderboard. NaN = model does not cover all series.

## WMAPE by demand class (test; classes from history before the first evaluated origin)
| demand_class   |   n_rows |    mae |   rmse |   wmape |    bias | model          |
|:---------------|---------:|-------:|-------:|--------:|--------:|:---------------|
| intermittent   |      364 | 0.6648 | 1.0716 |  0.9308 | -0.2527 | naive          |
| smooth         |      980 | 3.3857 | 4.6725 |  0.5554 |  0.9327 | naive          |
| intermittent   |      364 | 0.7527 | 1.1883 |  1.0538 | -0.022  | seasonal_naive |
| smooth         |      980 | 2.8204 | 3.931  |  0.4627 | -0.3163 | seasonal_naive |
| intermittent   |      364 | 0.6778 | 0.9362 |  0.9489 | -0.1401 | moving_average |
| smooth         |      980 | 2.4851 | 3.5908 |  0.4077 | -0.301  | moving_average |
| intermittent   |      364 | 0.6714 | 0.8888 |  0.94   | -0.0612 | gbm            |
| smooth         |      980 | 2.0712 | 2.8651 |  0.3398 | -0.0127 | gbm            |

## Hierarchy WRMSSE (mean over origins)
| method                    |   wrmsse |
|:--------------------------|---------:|
| bottom_up_gbm_bottom_only |   0.5832 |
| bottom_up_gbm_nodes       |   0.632  |
| bottom_up_seasonal_naive  |   0.9103 |
| flat_gbm_nodes            |   0.6459 |
| flat_seasonal_naive       |   0.9103 |
| mint_shrink_gbm_nodes     |   0.6202 |
| ols_gbm_nodes             |   0.6341 |
| wls_struct_gbm_nodes      |   0.6212 |
| wls_var_gbm_nodes         |   0.6202 |

## Group-level importance shares (different quantities; not equivalent)
| source          | group         |   share |
|:----------------|:--------------|--------:|
| gbm_permutation | sales_history |  0.8909 |
| gbm_permutation | price         |  0.017  |
| gbm_permutation | calendar      |  0.0676 |
| gbm_permutation | static_ids    |  0.024  |
| gbm_permutation | horizon_index |  0.0005 |
| gbm_permutation | other         |  0      |

## Hierarchy coherence (max |node - sum of bottom|)
|   origin | method                    |   max_abs_gap | coherent   |
|---------:|:--------------------------|--------------:|:-----------|
|      391 | flat_seasonal_naive       |        0      | True       |
|      391 | bottom_up_seasonal_naive  |        0      | True       |
|      391 | flat_gbm_nodes            |       38.8149 | False      |
|      391 | bottom_up_gbm_nodes       |        0      | True       |
|      391 | ols_gbm_nodes             |        0      | True       |
|      391 | wls_struct_gbm_nodes      |        0      | True       |
|      391 | wls_var_gbm_nodes         |        0      | True       |
|      391 | mint_shrink_gbm_nodes     |        0      | True       |
|      391 | bottom_up_gbm_bottom_only |        0      | True       |

## Hierarchy WMAPE by level (test origin)
| level            |   bottom_up_gbm_bottom_only |   bottom_up_gbm_nodes |   bottom_up_seasonal_naive |   flat_gbm_nodes |   flat_seasonal_naive |   mint_shrink_gbm_nodes |   ols_gbm_nodes |   wls_struct_gbm_nodes |   wls_var_gbm_nodes |
|:-----------------|----------------------------:|----------------------:|---------------------------:|-----------------:|----------------------:|------------------------:|----------------:|-----------------------:|--------------------:|
| category         |                      0.1183 |                0.1338 |                     0.1671 |           0.133  |                0.1671 |                  0.1261 |          0.1284 |                 0.1258 |              0.1261 |
| department       |                      0.1183 |                0.1338 |                     0.1671 |           0.133  |                0.1671 |                  0.1261 |          0.1284 |                 0.1258 |              0.1261 |
| item             |                      0.191  |                0.2148 |                     0.2576 |           0.2113 |                0.2576 |                  0.2093 |          0.2132 |                 0.21   |              0.2093 |
| item_state       |                      0.3078 |                0.3317 |                     0.4164 |           0.3348 |                0.4164 |                  0.3281 |          0.3305 |                 0.329  |              0.3281 |
| item_store       |                      0.3648 |                0.3864 |                     0.4873 |           0.3864 |                0.4873 |                  0.3802 |          0.3829 |                 0.3818 |              0.3802 |
| state            |                      0.1174 |                0.1251 |                     0.1816 |           0.1391 |                0.1816 |                  0.1272 |          0.1307 |                 0.1274 |              0.1272 |
| state_category   |                      0.1836 |                0.2017 |                     0.2714 |           0.1988 |                0.2714 |                  0.1977 |          0.1999 |                 0.1973 |              0.1977 |
| state_department |                      0.1836 |                0.2017 |                     0.2714 |           0.1987 |                0.2714 |                  0.1977 |          0.1999 |                 0.1973 |              0.1977 |
| store            |                      0.1342 |                0.1474 |                     0.2056 |           0.148  |                0.2056 |                  0.1486 |          0.1502 |                 0.1486 |              0.1486 |
| store_category   |                      0.214  |                0.2308 |                     0.3118 |           0.2267 |                0.3118 |                  0.2251 |          0.228  |                 0.2254 |              0.2251 |
| store_department |                      0.214  |                0.2308 |                     0.3118 |           0.2267 |                0.3118 |                  0.2251 |          0.228  |                 0.2254 |              0.2251 |
| total            |                      0.072  |                0.0804 |                     0.1213 |           0.0998 |                0.1213 |                  0.0777 |          0.0825 |                 0.0774 |              0.0777 |

## Inventory simulation (ASSUMPTION-DRIVEN, simulated)
| policy                  |   service_level |   lead_time_days |   origin |   stockout_rate |   fill_rate |   unmet_units |   avg_inventory_units |   avg_excess_units |   n_orders |   total_cost |
|:------------------------|----------------:|-----------------:|---------:|----------------:|------------:|--------------:|----------------------:|-------------------:|-----------:|-------------:|
| baseline_trailing_mean  |            0.9  |                3 |      391 |          0.1094 |      0.9401 |       373.494 |                6.5224 |             0.6814 |       1077 |      2702.82 |
| forecast_seasonal_naive |            0.9  |                3 |      391 |          0.0893 |      0.9415 |       364.77  |                8.4612 |             1.3566 |        896 |      2384.21 |
| forecast_gbm            |            0.9  |                3 |      391 |          0.0967 |      0.9498 |       312.904 |                7.2087 |             0.7523 |       1152 |      2810.67 |
| baseline_trailing_mean  |            0.95 |                3 |      391 |          0.0841 |      0.9582 |       260.749 |                7.7781 |             0.9328 |       1081 |      2631.82 |
| forecast_seasonal_naive |            0.95 |                3 |      391 |          0.0595 |      0.961  |       243.028 |               10.064  |             1.8771 |        899 |      2311.55 |
| forecast_gbm            |            0.95 |                3 |      391 |          0.0699 |      0.9667 |       207.902 |                8.4521 |             1.0291 |       1152 |      2739.1  |
| baseline_trailing_mean  |            0.99 |                3 |      391 |          0.0461 |      0.9797 |       126.784 |               10.3371 |             1.5853 |       1079 |      2562.65 |
| forecast_seasonal_naive |            0.99 |                3 |      391 |          0.026  |      0.9836 |       101.987 |               13.3325 |             3.1348 |        901 |      2262.36 |
| forecast_gbm            |            0.99 |                3 |      391 |          0.0342 |      0.9863 |        85.451 |               10.9911 |             1.7211 |       1154 |      2688.89 |

## Explanation reliability
- Attribution method: permutation importance (MAE increase) / occlusion; NOT SHAP
- Stability: {"n_vectors": 4, "n_features": 27, "n_pairs_used": 6, "n_pairs_skipped": 0, "mean_spearman": 0.8710209752518101, "min_spearman": 0.8100514527245208, "mean_topk_jaccard": 0.7222222222222222, "top_k": 5}
- Spearman(importance, prediction shift): 0.800
- SHAP: {"status": "not_run", "reason": "SHAP explanations need the optional dependency: pip install shap"}

|   k |   shift_top_k |   shift_random_mean |   ratio_top_over_random |   frac_random_beaten |
|----:|--------------:|--------------------:|------------------------:|---------------------:|
|   1 |        3.0014 |              0.1578 |                 19.0182 |                    1 |
|   3 |        3.3379 |              0.757  |                  4.4096 |                    1 |
|   5 |        3.4601 |              0.7659 |                  4.5178 |                    1 |
