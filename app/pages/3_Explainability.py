import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotly.express as px
import streamlit as st
import ui, services

source = ui.setup("Explainability")
summ = services.read_json(source, "explanations/summary.json")
if summ is None:
    st.info("Explanations not generated yet. Run `python scripts/run_pipeline.py --stages explain`."); st.stop()
st.info(f"Method: {summ['attribution_method']}. Model backend: {summ['backend']}. "
        "These are diagnostics of model behaviour, not causal effects.")
gi = ui.cached_csv(source, "explanations/global_importance.csv").set_index("Unnamed: 0").iloc[:, 0].head(15)
st.plotly_chart(px.bar(gi[::-1], orientation="h", labels={"value": "MAE increase when shuffled", "Unnamed: 0": "feature"},
                       title="Global permutation importance (mean over origins)"), use_container_width=True)
c1, c2 = st.columns(2)
s = summ["stability"]
c1.metric("Mean Spearman across origins", f"{s['mean_spearman']:.3f}")
c1.metric("Mean top-5 Jaccard", f"{s['mean_topk_jaccard']:.3f}")
c2.metric("Spearman(importance, prediction shift)", f"{summ['faithfulness_spearman_importance_vs_shift']:.3f}")
st.subheader("Faithfulness: perturbing top-k vs random-k features")
fd = ui.cached_csv(source, "explanations/faithfulness_deletion_curve.csv")
st.dataframe(fd.round(3), hide_index=True)
st.subheader("Local explanation (occlusion)")
le = summ["local_example"]
st.write(f"Series `{le['series_id']}`, origin {le['origin']}, horizon {le['horizon']}: predicted {le['prediction']:.2f}, actual {le['actual']:.0f}.")
loc = ui.cached_csv(source, "explanations/local_occlusion.csv").head(10)
st.plotly_chart(px.bar(loc[::-1], x="contribution", y="feature", orientation="h",
                       title="Prediction change vs replacing feature by background median"), use_container_width=True)
st.write("SHAP status:", summ["shap"])

st.subheader("Group-level comparison (different quantities - NOT equivalent)")
gr = ui.cached_csv(source, "explanations/importance_groups.csv")
if gr is not None:
    st.plotly_chart(px.bar(gr, x="group", y="share", color="source", barmode="group",
                           title="Share of importance by variable group"), use_container_width=True)
    st.caption("Permutation importance, SHAP and TFT variable-selection weights measure different things; "
               "agreement does not imply correctness or causality.")
shap_df = ui.cached_csv(source, "explanations/shap_global_importance.csv")
if shap_df is not None:
    s2 = shap_df.set_index(shap_df.columns[0]).iloc[:, 0].head(15)
    st.plotly_chart(px.bar(s2[::-1], orientation="h", title="Mean |SHAP| (log-space for Poisson objective)"), use_container_width=True)
tv = ui.cached_csv(source, "explanations/tft_variable_selection.csv")
if tv is not None:
    st.subheader("TFT variable-selection weights (diagnostic)")
    st.plotly_chart(px.bar(tv, x="variable", y="mean_weight", color="scope", barmode="group"), use_container_width=True)
ta = ui.cached_csv(source, "explanations/tft_attention.csv")
if ta is not None:
    st.plotly_chart(px.bar(ta, x=ta.columns[0], y=ta.columns[1], title="TFT mean attention from decoder steps to each time position"), use_container_width=True)
    st.caption("Attention weights are diagnostics, not proof of what drives a forecast.")
