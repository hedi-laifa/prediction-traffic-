"""Predict one hour, place it on the congestion scale, and show its day."""

import logging
from datetime import date, datetime, time

import streamlit as st

from analysis.dashboard_service import (
    AUTOMATIC_HOLIDAY,
    create_user_feature_row,
    resolve_holiday,
    run_congestion_prediction,
)
from dashboard import charts
from dashboard.shared import (
    get_artifact,
    get_cleaned_data,
    get_config,
    get_day,
    get_day_predictions,
    get_form_options,
    get_regression_model,
    get_spark,
    get_thresholds,
    get_usual,
    missing_step,
    page_needs_data,
)
from dashboard.theme import level_badge, page_title, section


LOGGER = logging.getLogger(__name__)
DEFAULT_DAY = date(2018, 9, 28)
DEFAULT_HOUR = 16
RECORDED = "Recorded weather"
CUSTOM = "Set my own"

page_title(
    "Predict an hour",
    "Choose a date and hour. The model uses the calendar, the weather, and the "
    "traffic observed one and 24 hours earlier.",
)


def predict(day: date, hour: int, conditions: dict) -> dict:
    values = {
        "date_time": datetime.combine(day, time(hour)).strftime("%Y-%m-%d %H:%M:%S"),
        **conditions,
    }
    features = create_user_feature_row(
        get_spark(), values, get_config().dataset.timestamp_format
    )
    return run_congestion_prediction(
        get_regression_model(), features, get_cleaned_data(), get_thresholds()
    )


def describe_period(day: date) -> str:
    """Say whether the model already learned from this date."""
    metrics = get_artifact(get_config().modeling.metrics_path)
    if metrics is None:
        return ""
    split = metrics["split_summary"]
    if day.isoformat() <= split["train"]["end"][:10]:
        return (
            "This date is in the training period, so the model has already learned "
            "from it. Choose a date from 20 January 2018 for a fair test."
        )
    if day.isoformat() <= split["validation"]["end"][:10]:
        return "This date was used to choose the model, not to train it."
    return "This date is in the test period: the model never saw it."


if page_needs_data():
    thresholds = get_thresholds()
    options = get_form_options()
    left, right = st.columns([1, 1.5], gap="large")

    with left:
        day = st.date_input(
            "Date",
            value=min(DEFAULT_DAY, options["last_date"]),
            min_value=options["first_date"],
            max_value=options["last_date"],
        )
        hour = st.select_slider(
            "Hour",
            options=list(range(24)),
            value=DEFAULT_HOUR,
            format_func=lambda value: f"{value:02d}:00",
        )
        recorded_day = {row["hour"]: row for row in get_day(day)}
        recorded = recorded_day.get(hour)
        mode = st.radio("Weather", [RECORDED, CUSTOM], horizontal=True)
        if mode == RECORDED and recorded is not None:
            conditions = {
                name: recorded[name]
                for name in (
                    "temp",
                    "rain_1h",
                    "snow_1h",
                    "clouds_all",
                    "weather_main",
                    "holiday",
                )
            }
            holiday = (
                "" if recorded["holiday"] == "None" else f", {recorded['holiday']}"
            )
            st.markdown(
                f'<p class="note">{recorded["weather_main"]}, '
                f"{recorded['temp'] - 273.15:.0f} °C, {recorded['rain_1h']:g} mm of "
                f"rain{holiday}.</p>",
                unsafe_allow_html=True,
            )
        else:
            if mode == RECORDED:
                st.info("Nothing was recorded for this hour, so set the weather.")
            weather_types = options["weather_options"]
            weather = st.selectbox(
                "Type",
                weather_types,
                index=weather_types.index("Clear") if "Clear" in weather_types else 0,
            )
            first, second = st.columns(2)
            celsius = first.number_input("Temperature (°C)", -45.0, 45.0, 15.0, 1.0)
            clouds = second.number_input("Clouds (%)", 0, 100, 20, 5)
            rain = first.number_input("Rain (mm)", 0.0, 60.0, 0.0, 0.5)
            snow = second.number_input("Snow (mm)", 0.0, 5.0, 0.0, 0.1)
            holiday_choice = st.selectbox(
                "Holiday", [AUTOMATIC_HOLIDAY, *options["holiday_options"]]
            )
            conditions = {
                "temp": celsius + 273.15,
                "rain_1h": float(rain),
                "snow_1h": float(snow),
                "clouds_all": int(clouds),
                "weather_main": weather,
                "holiday": resolve_holiday(
                    holiday_choice, day, options["holiday_by_date"]
                ),
            }

    with right:
        result = None
        try:
            if thresholds is None:
                raise FileNotFoundError("Congestion thresholds are missing.")
            with st.spinner("Predicting…"):
                result = predict(day, hour, conditions)
        except FileNotFoundError:
            missing_step(
                "The saved model or its thresholds",
                "python scripts\\train_models.py",
                "python scripts\\train_congestion_classifier.py",
            )
        except Exception as error:
            LOGGER.exception("Prediction failed.")
            st.error(f"The prediction failed: {error}")

        if result is not None:
            volume = result["predicted_traffic_volume"]
            st.markdown(
                f'<div class="result"><div class="volume">{volume:,.0f} '
                f"<span>vehicles expected</span></div>"
                f"{level_badge(result['predicted_congestion_level'])}</div>",
                unsafe_allow_html=True,
            )
            markers = [("Predicted", volume)]
            if recorded is not None and mode == RECORDED:
                markers.append(("Observed", float(recorded["traffic_volume"])))
            usual = get_usual().get((day.isoweekday() % 7 + 1, hour))
            if usual is not None:
                markers.append((f"Usual {day:%A} at {hour}:00", usual))
            charts.show(
                charts.level_scale(
                    markers, thresholds.low_upper, thresholds.moderate_upper, 7500
                )
            )
            earlier = [
                f"{result[key]:,.0f} vehicles {label} earlier"
                for key, label in (
                    ("traffic_volume_lag_1h", "one hour"),
                    ("traffic_volume_lag_24h", "24 hours"),
                )
                if result[key] is not None
            ]
            if len(earlier) == 2:
                st.markdown(f"The model knew of {earlier[0]} and {earlier[1]}.")
            else:
                st.warning(
                    "Traffic is missing for one or 24 hours earlier, so this "
                    "prediction is less reliable."
                )
            st.markdown(
                f'<p class="note">{describe_period(day)}</p>', unsafe_allow_html=True
            )

    if result is not None and recorded_day:
        section(
            f"The whole day: {day:%A %d %B %Y}",
            "Each hour is predicted with its recorded weather. The vertical line marks "
            "the chosen hour.",
        )
        charts.show(
            charts.actual_vs_predicted(get_day_predictions(day), "hour", selected=hour)
        )
