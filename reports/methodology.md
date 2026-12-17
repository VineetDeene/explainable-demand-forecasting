# Methodology (implemented parts)
**Data.** M5 wide sales -> dense (series x days) matrix; calendar joined on `d`, prices on (store,item,wm_yr_wk) with `many_to_one` validation. Long-format helpers (`wide_to_long`, `join_calendar_prices`) are used for EDA/tests.
**Forecast origin o** = index of the last observed day. Targets o+1..o+28.
**Features** (direct strategy): lags at origin (0,6,13,27 days back), same-weekday lags relative to the target (y[o+h-7ceil(h/7)] and one week earlier), rolling mean/std (7/14/28), trailing zero-run, last price and price/28-day-mean, target-day calendar/SNAP/event, static codes, horizon.
**Model.** One global Poisson-loss gradient-boosting regressor over all (series, origin, h) rows.
**Evaluation.** WMAPE = Σ|e| / Σ y; MASE_i = MAE_i / mean|y_t - y_{t-7}| (history to origin), averaged over valid series; RMSE, MAE, bias; by horizon / category / store / demand tercile.
**Explanations.** Permutation importance PI_j = MAE(shuffle_j) - MAE(base), mean over repeats; stability = mean pairwise Spearman over origins; faithfulness D(F) = mean|f(x with F perturbed) - f(x)|, compare top-k vs random-k.
**Hierarchy.** y_all = S y_bottom; reconciled = S (S'W^-1 S)^-1 S'W^-1 y_hat.
**Inventory.** See `inventory/policies.py` docstring.
