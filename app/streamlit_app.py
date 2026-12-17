"""Page 1 - Overview. Launch: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import streamlit as st
import ui, services

source = ui.setup("Overview")
meta = services.read_json(source, "run_metadata.json")
split = services.read_json(source, "split.json")
st.markdown("""**Objective.** Forecast 28-day retail demand, compare baselines against gradient boosting, explain the
model, reconcile hierarchical forecasts and turn forecasts into assumption-driven inventory recommendations.""")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Series", meta["n_series"]); c2.metric("Days", meta["n_days"])
c3.metric("Horizon (days)", split["horizon"]); c4.metric("Test origin(s)", ", ".join(map(str, split["test_origins"])))
st.caption(f"Date range {meta['date_range'][0]} to {meta['date_range'][1]} | seed {meta['seed']} | run {meta['created_utc']}")
m = ui.cached_csv(source, "metrics/metrics_overall.csv")
if m is None:
    st.info("Experiments not run yet.")
else:
    st.subheader("Measured test metrics (from saved experiment results)")
    cols = [c for c in ["model", "backend", "n_series", "wmape", "mase", "rmse", "mae", "bias", "wrmsse_bottom_up", "train_seconds"] if c in m.columns]
    t = m[m.phase == "test"][cols]
    st.dataframe(t.round(4), use_container_width=True, hide_index=True)
_m = ui.cached_csv(source, "metrics/metrics_overall.csv")
if _m is not None:
    st.write("**Models in this run:** " + ", ".join(sorted(_m.model.unique())))
for sk in meta.get("skipped_models", []):
    st.warning(f"Model '{sk['model']}' was SKIPPED in this run (missing package: {sk['needs']}). No substitute model was used.")
st.subheader("Verification notes")
for n in meta["notes"]:
    st.write("- " + n)
with st.expander("Environment / package versions"):
    st.json(meta["environment"])
