import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotly.express as px
import streamlit as st
import ui

source = ui.setup("Model Comparison")
m = ui.cached_csv(source, "metrics/metrics_overall.csv")
if m is None:
    st.info("Experiments not run yet."); st.stop()
phase = st.sidebar.radio("Phase", sorted(m.phase.unique(), key=lambda x: (x != "test", x)))
st.caption("'*_common_subset' phases compare ALL models on the same series that subset models (e.g. SARIMAX) cover.")
st.dataframe(m[m.phase == phase].drop(columns=["phase"]).round(4), hide_index=True, use_container_width=True)
st.download_button("Download CSV", m.to_csv(index=False), "metrics_overall.csv")
def _file(key: str) -> str:
    return (f"metrics/{key}_common_subset__{phase.replace('_common_subset', '')}.csv" if phase.endswith("_common_subset")
            else f"metrics/{key}__{phase}.csv")
bh = ui.cached_csv(source, _file("by_horizon"))
if bh is not None:
    st.plotly_chart(px.line(bh, x="horizon", y="wmape", color="model", title="WMAPE by horizon"), use_container_width=True)
for key, col in (("by_category", "cat_id"), ("by_store", "store_id"), ("by_demand_level", "demand_level"), ("by_demand_class", "demand_class")):
    d = ui.cached_csv(source, _file(key))
    if d is not None:
        st.plotly_chart(px.bar(d, x=col, y="wmape", color="model", barmode="group", title=f"WMAPE {key}"), use_container_width=True)
st.plotly_chart(px.bar(m[m.phase == phase], x="model", y="train_seconds", title="Training time (s)"), use_container_width=True)
fig = Path(__file__).resolve().parents[2] / "results" / source / "figures" / "residuals_test.png"
if fig.exists():
    st.image(str(fig))
