"""Dashboard data services use Spark aggregates and actual saved artifacts."""

def test_traffic_patterns_keep_every_hour_and_level(
    project_data, persisted_models
) -> None:
    from analysis.dashboard_service import get_traffic_patterns
    from pyspark.sql import functions as F

    patterns = get_traffic_patterns(project_data, persisted_models["thresholds"])
    rows = project_data.count()
    total = project_data.agg(F.sum("traffic_volume")).first()[0]

    for name in ("hours", "months", "weather", "rainfall"):
        assert sum(row["count"] for row in patterns[name]) == rows
        assert sum(row["total"] for row in patterns[name]) == total
    assert (
        sum(row[level] for row in patterns["hours"] for level in ("Low", "Moderate", "High"))
        == rows
    )
    assert patterns["weekly"]


def test_day_view_uses_recorded_rows_and_earlier_traffic(
    project_data, persisted_models
) -> None:
    from datetime import date

    from analysis.dashboard_service import (
        get_recorded_day,
        get_usual_volumes,
        predict_recorded_day,
    )
    from pyspark.sql import functions as F

    def rows_where(condition) -> int:
        return project_data.filter(condition).count()

    recorded = get_recorded_day(project_data, date(2024, 1, 1))
    assert len(recorded) == rows_where(F.to_date("date_time") == "2024-01-01")

    predictions = predict_recorded_day(
        persisted_models["loaded_regression"],
        project_data,
        persisted_models["thresholds"],
        date(2024, 1, 2),
    )
    assert len(predictions) == rows_where(F.to_date("date_time") == "2024-01-02") > 0
    assert all(row["predicted"] is not None for row in predictions)

    training_end = "2024-01-01 11:00:00"
    usual = get_usual_volumes(project_data, training_end)
    assert len(usual) == rows_where(F.col("date_time") <= F.to_timestamp(F.lit(training_end)))


def test_averages_combine_sums_and_counts_correctly() -> None:
    import pandas as pd

    from dashboard.shared import average_by

    result = average_by(
        pd.DataFrame({"hour": [1, 1], "total": [100, 900], "count": [1, 3]}), "hour"
    )
    assert result["volume"].tolist() == [250.0]


def test_charts_build_and_keep_missing_weeks_empty() -> None:
    import math

    import pandas as pd

    from analysis.time_gaps import insert_missing_weeks
    from dashboard import charts

    points = insert_missing_weeks(
        [
            {"week_start": "2014-08-04", "average_traffic": 10.0},
            {"week_start": "2014-08-25", "average_traffic": 20.0},
        ]
    )
    assert sum(math.isnan(value) for _, value in points) == 2
    day = pd.DataFrame(
        {"hour": [0, 1], "actual": [1.0, 2.0], "predicted": [1.5, 2.5], "level": ["Low", "High"]}
    )
    for chart in (
        charts.weekly_line(points),
        charts.level_scale([("Predicted", 5.0)], 2, 4, 10),
        charts.actual_vs_predicted(day, "hour", selected=1),
        charts.confusion_matrix(["Low", "High"], [[1, 0], [0, 1]]),
    ):
        assert chart.to_dict()


def test_dashboard_holiday_defaults_to_the_selected_date(spark) -> None:
    from datetime import date, datetime

    from analysis.dashboard_service import (
        AUTOMATIC_HOLIDAY,
        get_input_options,
        resolve_holiday,
    )

    options = get_input_options(
        spark.createDataFrame(
            [
                (datetime(2013, 12, 25, 8), "Clear", "Christmas Day"),
                (datetime(2013, 12, 26, 8), "Clear", "None"),
            ],
            ["date_time", "weather_main", "holiday"],
        )
    )
    calendar = options["holiday_by_date"]

    assert calendar == {"2013-12-25": "Christmas Day"}
    christmas = date(2013, 12, 25)
    assert resolve_holiday(AUTOMATIC_HOLIDAY, christmas, calendar) == "Christmas Day"
    assert resolve_holiday(AUTOMATIC_HOLIDAY, date(2013, 12, 26), calendar) == "None"
    assert resolve_holiday("None", christmas, calendar) == "None"
