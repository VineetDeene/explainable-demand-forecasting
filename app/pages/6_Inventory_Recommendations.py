import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
import ui, services
from demand_forecasting.inventory.policies import recommend

source = ui.setup("Inventory Recommendations")
st.warning("Lead time, service level and inventory position are USER ASSUMPTIONS. M5 contains no stock or supplier data.")
models = services.models_available(source)
meta = ui.cached_csv(source, "series_meta.csv")
if not models or meta is None:
    st.info("Run the pipeline first."); st.stop()
model = st.sidebar.selectbox("Forecast model", models, index=models.index("gbm") if "gbm" in models else 0)
sid = st.sidebar.selectbox("Series", list(meta.series_id))
L = st.sidebar.slider("Lead time (days)", 1, 14, 3)
R = st.sidebar.slider("Review period (days)", 1, 7, 1)
sl = st.sidebar.slider("Service level", 0.80, 0.995, 0.95, 0.005)
ip = st.sidebar.number_input("Inventory position (units, assumed)", min_value=0.0, value=20.0)
p = ui.cached_preds(source, model, "test")
g = p[p.series_id == sid].sort_values(["origin", "horizon"]).iloc[:28]
sig = services.series_sigma(source, model, sid)
if sig is None:
    st.error("No validation errors available to estimate sigma."); st.stop()
if L + R > len(g):
    st.error("Lead time + review period exceed the 28-day forecast horizon."); st.stop()
r = recommend(g.y_pred.to_numpy(), L, sl, R, daily_sigma=sig, inventory_position=ip)
a, b, c, d = st.columns(4)
a.metric("Lead-time demand", f"{r.expected_lead_time_demand:.1f}"); b.metric("Safety stock", f"{r.safety_stock:.1f}")
c.metric("Reorder point", f"{r.reorder_point:.1f}"); d.metric("Suggested order", f"{r.suggested_order_qty:.1f}")
st.write(r.explanation)
st.caption(f"Daily sigma = validation-window forecast RMSE ({sig:.2f}); stockout-risk estimate {r.stockout_risk_lead_time:.1%} uses a normal approximation (indicative only).")
sim = ui.cached_csv(source, "metrics/inventory_simulation.csv")
if sim is not None:
    st.subheader("Simulated policy comparison (assumption-driven simulation, not business outcomes)")
    st.dataframe(sim.drop(columns=["simulated"]).round(3), hide_index=True, use_container_width=True)
