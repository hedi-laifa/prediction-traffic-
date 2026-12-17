"""Explain the congestion levels and compare the detection methods."""

import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard.shared import (
    get_artifact,
    get_config,
    get_patterns,
    get_thresholds,
    missing_step,
    page_needs_data,
)
from dashboard.theme import LEVELS, facts_table, page_title, section


results = get_artifact(get_config().classification.results_path)
thresholds = get_thresholds()

page_title(
    "Congestion levels",
    "The predicted volume is compared with two thresholds. The data has no speed, so "
    "a level describes how busy this road is, not a measured jam.",
)

if results is None or thresholds is None:
    missing_step(
        "The congestion results",
        "python scripts\\train_models.py",
        "python scripts\\train_congestion_classifier.py",
    )
elif page_needs_data():
    left, right = st.columns(2, gap="large")
    with left:
        section(
            "Where the thresholds come from",
            "They split the training hours into three equal groups and never change "
            "afterwards.",
        )
        charts.show(
            charts.threshold_histogram(
                results["training_traffic_distribution"]["histogram"],
                thresholds.low_upper,
                thresholds.moderate_upper,
            )
        )
    with right:
        hours = get_patterns()["hours"]
        weekdays_only = st.session_state.get("level_days", "Weekdays") == "Weekdays"
        section(
            "When each level happens",
            "Share of observed hours at each level, for every hour of the day.",
        )
        totals = hours[hours["weekend"] != weekdays_only].groupby("hour")[list(LEVELS)].sum()
        shares = (
            totals.div(totals.sum(axis=1), axis=0)
            .reset_index()
            .melt("hour", var_name="level", value_name="share")
        )
        shares["rank"] = shares["level"].map({name: i for i, name in enumerate(LEVELS)})
        charts.show(charts.level_share(shares))
        st.radio(
            "Days",
            ["Weekdays", "Weekends"],
            horizontal=True,
            key="level_days",
        )

    methods = results["methods"]
    section(
        "Four ways to find the level",
        "All are scored on the same test hours. Compare methods that know the same "
        "things: most of the gain comes from recent traffic.",
    )
    facts_table(
        ["Method", "Knows recent traffic", "Accuracy", "Macro F1", "High hours found"],
        [
            [
                method["method"].replace("Baseline: ", "Rule: "),
                "Yes" if method["uses_recent_traffic"] else "No",
                f"{method['test']['accuracy']:.1%}",
                f"{method['test']['macro_f1']:.3f}",
                f"{method['test']['recall_by_class']['High']:.1%}",
            ]
            for method in methods
        ],
        numeric=(2, 3, 4),
        chosen=[method["method"] for method in methods].index(results["model"]),
    )

    matrix = results["test_metrics"]["confusion_matrix"]
    values = matrix["matrix"]
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        section("Where the chosen method is wrong")
        charts.show(charts.confusion_matrix(matrix["class_order"], values))
    with right:
        section("Reading the table")
        missed = values[2][0] + values[2][1]
        st.markdown(
            f"- **{missed:,} of {sum(values[2]):,} high-traffic hours were missed**; "
            f"{values[2][0]:,} of them were called low.\n"
            f"- {values[1][2]:,} moderate hours were announced as high: a false alarm.\n"
            "- Almost all mistakes are between neighbouring levels, close to a "
            "threshold."
        )
        st.markdown(
            '<p class="note">Macro F1 is the plain average of the F1 score of the '
            "three levels.</p>",
            unsafe_allow_html=True,
        )
