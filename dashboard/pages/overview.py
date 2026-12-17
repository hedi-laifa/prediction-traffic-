"""Project summary: the traffic week, the main results, and how it works."""

import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard.shared import (
    RULE_AVERAGE,
    average_by,
    get_artifact,
    get_config,
    get_patterns,
    missing_step,
    model_name,
    page_needs_data,
    regression_rows,
)
from dashboard.theme import figures, page_title, section


config = get_config()
regression = get_artifact(config.modeling.metrics_path)
congestion = get_artifact(config.classification.results_path)

page_title(
    "Forecasting I-94 traffic one hour ahead",
    "This project uses PySpark to predict how many vehicles will pass in the next "
    "hour, and whether traffic will be low, moderate, or high for this road.",
)

if page_needs_data():
    hours = get_patterns()["hours"]
    week = average_by(hours, "day_of_week", "hour")
    week["weekday"] = [charts.WEEKDAYS[(day + 5) % 7] for day in week["day_of_week"]]
    busiest = week.loc[week["volume"].idxmax()]

    section(
        "An average week on the road",
        f"{busiest['weekday']} at {busiest['hour']}:00 is the busiest hour, with "
        f"{busiest['volume']:,.0f} vehicles on average. Point at any cell for its value.",
    )
    charts.show(charts.week_heatmap(week[["weekday", "hour", "volume", "count"]]))

    if regression is None or congestion is None:
        missing_step(
            "The model results",
            "python scripts\\train_models.py",
            "python scripts\\train_congestion_classifier.py",
        )
    else:
        rows = regression_rows(regression)
        best = regression["best_model_test_metrics"]
        rule = rows[RULE_AVERAGE]
        test = regression["split_summary"]["test"]
        level = congestion["test_metrics"]
        section(
            "What the model achieves",
            f"Measured on {test['row_count']:,} hours it never saw, from "
            f"{test['start'][:10]} to {test['end'][:10]}.",
        )
        gain = (rule["test_mae"] - best["mae"]) / rule["test_mae"]
        figures(
            [
                (
                    "Average error",
                    f"{best['mae']:,.0f}",
                    "vehicles/hour",
                    f"{gain:.0%} lower than the best simple rule",
                ),
                (
                    "Congestion level correct",
                    f"{level['accuracy']:.1%}",
                    "",
                    "Low, moderate, or high",
                ),
                (
                    "High-traffic hours found",
                    f"{level['recall_by_class']['High']:.1%}",
                    "",
                    "The costliest hours to miss",
                ),
                (
                    "Hours analysed",
                    f"{int(hours['count'].sum()):,}",
                    "",
                    "One row per observed hour",
                ),
            ]
        )

        left, right = st.columns([1.25, 1], gap="large")
        with left:
            st.subheader("Average error on the test period", anchor=False)
            errors = pd.DataFrame(
                {
                    "method": [model_name(name) for name in rows],
                    "error": [row["test_mae"] for row in rows.values()],
                }
            )
            charts.show(
                charts.bars(
                    errors,
                    "method",
                    "error",
                    "Average error (vehicles/hour)",
                    sort="x",
                    highlight=model_name(regression["best_model"]),
                )
            )
        with right:
            st.subheader("How it works", anchor=False)
            st.markdown(
                "1. **Clean** the raw file and keep one row per hour.\n"
                "2. **Describe** each hour: calendar, weather, and traffic one and "
                "24 hours earlier.\n"
                "3. **Train** on 2012 to 2017 and compare with simple rules.\n"
                "4. **Predict** the volume, then read the congestion level from it.\n"
                "5. **Stream** new hours through the same model."
            )
            st.markdown(
                '<p class="note">The data has no speed or road capacity, so a level '
                "describes volume on this road, not a measured traffic jam.</p>",
                unsafe_allow_html=True,
            )
