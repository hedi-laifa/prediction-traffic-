"""Regression results, errors by condition, and what the model relies on."""

import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard.shared import (
    RULE_AVERAGE,
    get_artifact,
    get_config,
    get_recorded_stream,
    missing_step,
    model_name,
    regression_rows,
)
from dashboard.theme import facts_table, figures, page_title, section


MIN_HOURS = 30
INPUT_NAMES = {
    "traffic_volume_lag_1h": "Traffic one hour earlier",
    "traffic_volume_lag_24h": "Traffic 24 hours earlier",
    "hour": "Hour of day",
    "weekend": "Weekend",
    "day_of_week": "Day of week",
    "holiday": "Holiday",
    "temp": "Temperature",
    "month": "Month",
}

page_title(
    "Model results",
    "A model is only useful if it beats a rule that needs no learning, so every "
    "model is compared with three simple rules on the same hours.",
)
regression = get_artifact(get_config().modeling.metrics_path)
recorded = get_recorded_stream()

if regression is None:
    missing_step("The model results", "python scripts\\train_models.py")
else:
    rows = regression_rows(regression)
    best_name = regression["best_model"]
    best = regression["best_model_test_metrics"]
    rule = rows[RULE_AVERAGE]
    figures(
        [
            (
                "Average error (MAE)",
                f"{best['mae']:,.0f}",
                "vehicles/hour",
                f"Best rule: {rule['test_mae']:,.0f}",
            ),
            (
                "RMSE",
                f"{best['rmse']:,.0f}",
                "vehicles/hour",
                f"Best rule: {rule['test_rmse']:,.0f}",
            ),
            (
                "R²",
                f"{best['r2']:.3f}",
                "",
                f"Best rule: {rule['test_r2']:.3f}, so R² alone proves little",
            ),
        ]
    )
    section(
        "All models and rules",
        f"{model_name(best_name)} was chosen because it has the lowest RMSE on the "
        "validation period. The test period was not used to choose.",
    )
    names = list(rows)
    facts_table(
        ["Method", "Validation RMSE", "Test MAE", "Test RMSE", "Test R²"],
        [
            [
                model_name(name),
                f"{row['validation_rmse']:,.0f}",
                f"{row['test_mae']:,.0f}",
                f"{row['test_rmse']:,.0f}",
                f"{row['test_r2']:.3f}",
            ]
            for name, row in rows.items()
        ],
        numeric=(1, 2, 3, 4),
        chosen=names.index(best_name),
    )

    if recorded is None:
        missing_step(
            "The streaming evaluation, which holds the errors by condition",
            "python scripts\\evaluate_stream.py",
        )
    else:
        predictions, stream = recorded
        left, right = st.columns(2, gap="large")
        with left:
            section(
                "Predicted against actual",
                "Every test hour. Points on the line are perfect predictions.",
            )
            charts.show(
                charts.scatter(predictions[["time", "actual", "predicted"]])
            )
        with right:
            section(
                "Where errors are largest",
                "Snow and holidays break the routine, and the model reacts late "
                "because it leans on recent traffic.",
            )
            breakdown = stream["error_breakdown"]
            conditions = pd.DataFrame(breakdown["day_type"] + breakdown["weather"])
            conditions = conditions[conditions["hours"] >= MIN_HOURS]
            charts.show(
                charts.bars(
                    conditions, "group", "mae", "Average error (vehicles/hour)"
                )
            )

    importance = regression.get("feature_importance") or {}
    if importance:
        named = [
            (INPUT_NAMES.get(name, name), value)
            for name, value in importance.items()
            if value >= 0.005
        ]
        rest = sum(value for value in importance.values() if value < 0.005)
        left, right = st.columns([1.5, 1], gap="large")
        with left:
            section("What the model relies on")
            charts.show(
                charts.bars(
                    pd.DataFrame(
                        [*named, ("All other inputs, weather included", rest)],
                        columns=["input", "share"],
                    ),
                    "input",
                    "share",
                    "Share of importance",
                    number_format=".1%",
                )
            )
        with right:
            section("How to read this")
            st.markdown(
                "Importance is each input's share of the error reduction inside the "
                "trees. It describes the model and does not prove that an input "
                "causes traffic."
            )
            st.markdown(
                "Because recent traffic matters most, these results only apply to "
                "predictions **one hour ahead**."
            )
