"""Streamlit entry point for the I-94 traffic dashboard."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for search_path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import streamlit as st

st.set_page_config(
    page_title="I-94 traffic forecast",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="auto",
)

from dashboard.theme import apply_theme  # noqa: E402

apply_theme()


def page(name: str, title: str, icon: str, default: bool = False) -> st.Page:
    return st.Page(
        Path("pages") / f"{name}.py",
        title=title,
        icon=f":material/{icon}:",
        default=default,
    )


selected_page = st.navigation(
    {
        "Explore": [
            page("overview", "Overview", "road", default=True),
            page("traffic_analysis", "Traffic patterns", "show_chart"),
        ],
        "Predict": [
            page("traffic_prediction", "Prediction", "online_prediction"),
            page("congestion_detection", "Congestion levels", "traffic"),
            page("real_time_monitoring", "Live stream", "sensors"),
        ],
        "Evaluate": [
            page("model_evaluation", "Model results", "monitoring"),
            page("method", "Data and method", "menu_book"),
        ],
    },
    expanded=True,
)
with st.sidebar:
    st.markdown(
        "Westbound I-94, Minneapolis to Saint Paul. Hourly data from 2012 to "
        "2018, replayed and not live."
    )
selected_page.run()
