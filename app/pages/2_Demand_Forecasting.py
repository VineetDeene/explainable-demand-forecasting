import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui, services

source = ui.setup("Demand Forecasting")
models = services.models_available(source)
if not models:
    st.info("No saved predictions. Run the pipeline first."); st.stop()
meta = ui.cached_csv(source, "series_meta.csv")
store = st.sidebar.selectbox("Store", sorted(meta.store_id.unique()))
item = st.sidebar.selectbox("Product", sorted(meta[meta.store_id == store].item_id.unique()))
sel = st.sidebar.multiselect("Models", models, default=[m for m in ("seasonal_naive", "gbm") if m in models] or models[:1])
sid = meta[(meta.store_id == store) & (meta.item_id == item)].series_id.iloc[0]
try:
    panel = ui.cached_panel(source)
except FileNotFoundError as e:      # e.g. deployed without the raw M5 files
    st.error("The history chart needs the raw data files, which are not available in this deployment. "
             f"Use the synthetic results, or place the M5 CSVs in data/raw/. ({e})")
    st.stop()
idx = list(panel.series_ids).index(sid)
split = services.read_json(source, "split.json")
origin = st.sidebar.selectbox("Forecast origin (evaluated test origins)", split["test_origins"])
H = st.sidebar.slider("Horizon shown (days)", 1, split["horizon"], split["horizon"])
back = st.sidebar.slider("History shown (days)", 28, 180, 90)
fig = go.Figure()
lo = max(0, origin - back)
fig.add_scatter(x=panel.dates[lo:origin + H + 1], y=panel.y[idx, lo:origin + H + 1], name="actual", line=dict(color="black"))
for m in sel:
    p = ui.cached_preds(source, m, "test")
    g = p[(p.series_id == sid) & (p.origin == origin) & (p.horizon <= H)]
    fig.add_scatter(x=pd.to_datetime(g.date), y=g.y_pred, name=m, line=dict(dash="dash"))
    qd = ui.cached_csv(source, f"predictions/{m}__test_quantiles.csv.gz")
    if qd is not None:
        gq = qd[(qd.series_id == sid) & (qd.origin == origin) & (qd.horizon <= H)].sort_values("horizon")
        qx = [panel.dates[int(i)] for i in gq.target_idx]
        fig.add_scatter(x=qx, y=gq.q90, line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=qx, y=gq.q10, fill="tonexty", line=dict(width=0), opacity=0.3, name=f"{m} 10-90% interval")
fig.add_vline(x=panel.dates[origin].timestamp() * 1000, line_dash="dot", annotation_text="forecast origin")
fig.update_layout(title=f"{sid}", xaxis_title="date", yaxis_title="units/day", hovermode="x unified")
st.plotly_chart(fig, use_container_width=True)
st.caption("Shaded 10-90% intervals appear only for models that output quantiles (TFT). Other models are point forecasters. "
           "SARIMAX covers only a subset of series; pick another series if it is missing.")
cov = ui.cached_csv(source, "metrics/interval_coverage.csv")
if cov is not None:
    st.subheader("Interval calibration on evaluated windows")
    st.dataframe(cov.round(3), hide_index=True)
