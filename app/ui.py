"""Shared Streamlit helpers (sidebar source selector, banners)."""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import services  # noqa: E402


def setup(title: str):
    st.set_page_config(page_title=f"{title} - Explainable Demand Forecasting", layout="wide")
    srcs = services.available_sources()
    st.sidebar.header("Data source")
    if not srcs:
        st.title(title)
        st.warning("Experiments not run yet. Run: `python scripts/run_pipeline.py --config configs/sample.yaml`")
        st.stop()
    source = st.sidebar.selectbox("Results to display", srcs, format_func=lambda s: services.SOURCE_LABEL[s])
    st.title(title)
    (st.warning if source == "synthetic" else st.success)(services.SOURCE_LABEL[source])
    return source


@st.cache_data(show_spinner=False)
def cached_csv(source: str, rel: str):
    return services.read_csv(source, rel)


@st.cache_data(show_spinner=False)
def cached_preds(source: str, model: str, phase: str):
    return services.load_predictions(source, model, phase)


@st.cache_resource(show_spinner="Loading series history...")
def cached_panel(source: str):
    from demand_forecasting.data.preprocessing import load_panel
    from demand_forecasting.utils.config import load_config
    cfg = load_config(*([services.ROOT / "configs" / "sample.yaml"] if source == "synthetic" else []))
    cfg["data"]["source"] = source
    return load_panel(cfg)
