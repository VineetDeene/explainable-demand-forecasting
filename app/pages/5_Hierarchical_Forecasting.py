import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotly.express as px
import streamlit as st
import ui

source = ui.setup("Hierarchical Forecasting")
coh = ui.cached_csv(source, "metrics/hierarchy_coherence.csv")
lv = ui.cached_csv(source, "metrics/hierarchy_by_level.csv")
if coh is None:
    st.info("Hierarchy stage not run yet."); st.stop()
st.subheader("Coherence check (numerical, max |node - sum of bottom|)")
st.dataframe(coh.round(6), hide_index=True, use_container_width=True)
methods = st.multiselect("Methods", sorted(lv.method.unique()), default=[m for m in lv.method.unique() if "gbm_nodes" in m])
d = lv[lv.method.isin(methods)]
st.plotly_chart(px.bar(d, x="level", y="wmape", color="method", barmode="group", title="WMAPE by hierarchy level"), use_container_width=True)
st.caption("Residual covariance for wls_var/mint_shrink uses in-sample seasonal-naive one-step residuals as a proxy. Single test origin: differences are not statistically tested.")

wr = ui.cached_csv(source, "metrics/hierarchy_wrmsse.csv")
if wr is not None:
    st.subheader("WRMSSE (M5 formula on this subset - not comparable with the official leaderboard)")
    st.dataframe(wr[["origin", "method", "wrmsse", "n_excluded_nodes"]].round(4), hide_index=True, use_container_width=True)
