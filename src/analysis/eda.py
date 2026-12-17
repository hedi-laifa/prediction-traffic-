"""PySpark aggregations and Matplotlib charts for traffic EDA."""

import json
import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from analysis.time_gaps import insert_missing_weeks, summarize_time_gaps
from utils.report_links import project_path, relative_figures_path


LOGGER = logging.getLogger(__name__)
REQUIRED_COLUMNS = {
    "date_time",
    "traffic_volume",
    "hour",
    "day_of_week",
    "month",
    "weekend",
    "weather_main",
    "temp",
    "rain_1h",
}
WEEKDAY_NAMES = {
    1: "Sunday",
    2: "Monday",
    3: "Tuesday",
    4: "Wednesday",
    5: "Thursday",
    6: "Friday",
    7: "Saturday",
}
MONTH_NAMES = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}
COLOR = "#167D9A"
ACCENT = "#E07A3F"
# Smaller weather groups stay in the chart but are not reported as findings.
MIN_WEATHER_GROUP_SIZE = 100


def _paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def _number(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _collect_grouped(
    dataframe: DataFrame,
    group_column: str,
    output_name: str,
) -> list[dict[str, Any]]:
    rows = (
        dataframe.groupBy(group_column)
        .agg(
            F.avg("traffic_volume").alias("average_traffic"),
            F.count("traffic_volume").alias("record_count"),
        )
        .orderBy(group_column)
        .collect()
    )
    return [
        {
            output_name: row[group_column],
            "average_traffic": float(row["average_traffic"]),
            "record_count": int(row["record_count"]),
        }
        for row in rows
    ]


def _traffic_histogram(
    dataframe: DataFrame, bin_count: int = 20
) -> dict[str, Any]:
    bounds = dataframe.agg(
        F.min("traffic_volume").alias("minimum"),
        F.max("traffic_volume").alias("maximum"),
    ).first()
    minimum = float(bounds["minimum"])
    maximum = float(bounds["maximum"])
    if minimum == maximum:
        return {
            "minimum": minimum,
            "maximum": maximum,
            "bin_width": 1.0,
            "bins": [{"center": minimum, "count": dataframe.count()}],
        }

    width = (maximum - minimum) / bin_count
    bucket = F.least(
        F.lit(bin_count - 1),
        F.greatest(
            F.lit(0),
            F.floor((F.col("traffic_volume") - F.lit(minimum)) / F.lit(width)).cast(
                "int"
            ),
        ),
    )
    rows = (
        dataframe.withColumn("_traffic_bin", bucket)
        .groupBy("_traffic_bin")
        .count()
        .orderBy("_traffic_bin")
        .collect()
    )
    bins = [
        {
            "center": minimum + (int(row["_traffic_bin"]) + 0.5) * width,
            "count": int(row["count"]),
        }
        for row in rows
    ]
    return {
        "minimum": minimum,
        "maximum": maximum,
        "bin_width": width,
        "bins": bins,
    }


def _binned_average(
    dataframe: DataFrame,
    value_column: str,
    bin_count: int = 20,
) -> list[dict[str, float | int]]:
    valid = dataframe.filter(F.col(value_column).isNotNull())
    bounds = valid.agg(
        F.min(value_column).alias("minimum"),
        F.max(value_column).alias("maximum"),
    ).first()
    if bounds["minimum"] is None:
        return []

    minimum = float(bounds["minimum"])
    maximum = float(bounds["maximum"])
    if minimum == maximum:
        row = valid.agg(
            F.avg("traffic_volume").alias("average_traffic"),
            F.count("traffic_volume").alias("record_count"),
        ).first()
        return [
            {
                "center": minimum,
                "average_traffic": float(row["average_traffic"]),
                "record_count": int(row["record_count"]),
            }
        ]

    width = (maximum - minimum) / bin_count
    bucket = F.least(
        F.lit(bin_count - 1),
        F.greatest(
            F.lit(0),
            F.floor((F.col(value_column) - F.lit(minimum)) / F.lit(width)).cast(
                "int"
            ),
        ),
    )
    rows = (
        valid.withColumn("_value_bin", bucket)
        .groupBy("_value_bin")
        .agg(
            F.avg("traffic_volume").alias("average_traffic"),
            F.count("traffic_volume").alias("record_count"),
        )
        .orderBy("_value_bin")
        .collect()
    )
    return [
        {
            "center": minimum + (int(row["_value_bin"]) + 0.5) * width,
            "average_traffic": float(row["average_traffic"]),
            "record_count": int(row["record_count"]),
        }
        for row in rows
    ]


def _rainfall_groups(dataframe: DataFrame) -> list[dict[str, Any]]:
    rain = F.col("rain_1h")
    bucket = (
        F.when(rain == 0, F.lit("0 mm"))
        .when(rain <= 0.1, F.lit("(0, 0.1] mm"))
        .when(rain <= 1, F.lit("(0.1, 1] mm"))
        .when(rain <= 5, F.lit("(1, 5] mm"))
        .otherwise(F.lit(">5 mm"))
    )
    group_order = (
        F.when(rain == 0, 0)
        .when(rain <= 0.1, 1)
        .when(rain <= 1, 2)
        .when(rain <= 5, 3)
        .otherwise(4)
    )
    rows = (
        dataframe.filter(rain.isNotNull())
        .withColumn("_rain_group", bucket)
        .withColumn("_group_order", group_order)
        .groupBy("_rain_group")
        .agg(
            F.avg("traffic_volume").alias("average_traffic"),
            F.count("traffic_volume").alias("record_count"),
            F.min("_group_order").alias("_group_order"),
        )
        .orderBy("_group_order")
        .collect()
    )
    return [
        {
            "rainfall_range": row["_rain_group"],
            "average_traffic": float(row["average_traffic"]),
            "record_count": int(row["record_count"]),
        }
        for row in rows
    ]


def _save_figure(figure: Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    LOGGER.info("Saved chart to %s.", path)


def _format_hour(hour: int) -> str:
    return f"{hour:02d}:00"


def _format_average(value: float) -> str:
    return f"{value:,.1f}"


def _make_charts(
    figures_dir: Path,
    histogram: dict[str, Any],
    by_hour: list[dict[str, Any]],
    by_weekday: list[dict[str, Any]],
    by_month: list[dict[str, Any]],
    weekday_weekend: list[dict[str, Any]],
    by_weather: list[dict[str, Any]],
    temperature_bins: list[dict[str, Any]],
    rainfall_groups: list[dict[str, Any]],
    weekly_series: list[dict[str, Any]],
) -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (10, 5.5),
            "axes.titlesize": 15,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    figure, axis = plt.subplots()
    centers = [item["center"] for item in histogram["bins"]]
    counts = [item["count"] for item in histogram["bins"]]
    axis.bar(centers, counts, width=histogram["bin_width"] * 0.9, color=COLOR)
    axis.set(title="Traffic Volume Distribution", xlabel="Traffic volume (vehicles/hour)", ylabel="Number of observations")
    _save_figure(figure, figures_dir / "traffic_volume_distribution.png")

    figure, axis = plt.subplots()
    axis.plot(
        [_format_hour(int(item["hour"])) for item in by_hour],
        [item["average_traffic"] for item in by_hour],
        marker="o",
        color=COLOR,
    )
    axis.set(title="Average Traffic by Hour", xlabel="Hour of day", ylabel="Average traffic volume (vehicles/hour)")
    axis.tick_params(axis="x", rotation=45)
    _save_figure(figure, figures_dir / "average_traffic_by_hour.png")

    figure, axis = plt.subplots()
    ordered_weekdays = sorted(by_weekday, key=lambda item: int(item["day_of_week"]))
    axis.bar(
        [WEEKDAY_NAMES[int(item["day_of_week"])] for item in ordered_weekdays],
        [item["average_traffic"] for item in ordered_weekdays],
        color=COLOR,
    )
    axis.set(title="Average Traffic by Day of Week", xlabel="Day of week", ylabel="Average traffic volume (vehicles/hour)")
    axis.tick_params(axis="x", rotation=30)
    _save_figure(figure, figures_dir / "traffic_by_day_of_week.png")

    figure, axis = plt.subplots()
    ordered_months = sorted(by_month, key=lambda item: int(item["month"]))
    axis.bar(
        [MONTH_NAMES[int(item["month"])] for item in ordered_months],
        [item["average_traffic"] for item in ordered_months],
        color=COLOR,
    )
    axis.set(title="Average Traffic by Month", xlabel="Month", ylabel="Average traffic volume (vehicles/hour)")
    _save_figure(figure, figures_dir / "traffic_by_month.png")

    figure, axis = plt.subplots()
    ordered_days = sorted(
        weekday_weekend,
        key=lambda item: 0 if item["weekend"] is False else 1,
    )
    labels = ["Weekday" if item["weekend"] is False else "Weekend" for item in ordered_days]
    bars = axis.bar(
        labels,
        [item["average_traffic"] for item in ordered_days],
        color=[COLOR, ACCENT][: len(ordered_days)],
    )
    for bar, item in zip(bars, ordered_days):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"n={item['record_count']:,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axis.set(title="Weekday vs Weekend Traffic", xlabel="Day type", ylabel="Average traffic volume (vehicles/hour)")
    _save_figure(figure, figures_dir / "weekday_vs_weekend.png")

    figure, axis = plt.subplots(figsize=(10, max(5.5, len(by_weather) * 0.35)))
    weather_sorted = sorted(by_weather, key=lambda item: item["average_traffic"])
    axis.barh(
        [f"{item['weather_main']} (n={item['record_count']:,})" for item in weather_sorted],
        [item["average_traffic"] for item in weather_sorted],
        color=COLOR,
    )
    axis.set(title="Average Traffic by Main Weather Condition", xlabel="Average traffic volume (vehicles/hour)", ylabel="Weather condition")
    _save_figure(figure, figures_dir / "traffic_by_weather.png")

    figure, axis = plt.subplots()
    axis.scatter(
        [item["center"] for item in temperature_bins],
        [item["average_traffic"] for item in temperature_bins],
        s=[max(24, min(160, item["record_count"] ** 0.5 * 4)) for item in temperature_bins],
        color=COLOR,
        alpha=0.8,
    )
    axis.set(title="Temperature vs Traffic Volume (Binned Averages)", xlabel="Temperature (K)", ylabel="Average traffic volume (vehicles/hour)")
    _save_figure(figure, figures_dir / "temperature_vs_traffic.png")

    figure, axis = plt.subplots()
    if rainfall_groups:
        axis.bar(
            [item["rainfall_range"] for item in rainfall_groups],
            [item["average_traffic"] for item in rainfall_groups],
            color=ACCENT,
        )
    else:
        axis.text(0.5, 0.5, "No valid rainfall observations", ha="center", va="center")
    axis.set(title="Average Traffic by Hourly Rainfall", xlabel="Rainfall in hour (mm)", ylabel="Average traffic volume (vehicles/hour)")
    axis.tick_params(axis="x", rotation=25)
    _save_figure(figure, figures_dir / "rainfall_vs_traffic.png")

    figure, axis = plt.subplots(figsize=(11, 5.5))
    weekly_points = insert_missing_weeks(weekly_series)
    axis.plot(
        [week for week, _ in weekly_points],
        [average for _, average in weekly_points],
        color=COLOR,
        linewidth=1.6,
    )
    axis.set(title="Weekly Average Traffic Volume Over Time", xlabel="Week", ylabel="Average traffic volume (vehicles/hour)")
    figure.autofmt_xdate()
    _save_figure(figure, figures_dir / "traffic_volume_over_time.png")


def _gap_report_lines(time_gaps: dict[str, Any]) -> list[str]:
    """Describe missing periods in the written report."""
    lines = [
        "## Missing periods",
        "",
        f"The data covers {time_gaps['observed_hours']:,} of "
        f"{time_gaps['expected_hours']:,} hours in its time range; "
        f"{time_gaps['missing_hours']:,} hours are missing.",
        "",
    ]
    if time_gaps["longest_gaps"]:
        lines.extend(
            [
                f"{time_gaps['gap_count']} gap(s) last more than "
                f"{time_gaps['minimum_gap_hours']} hours. The longest are:",
                "",
                "| Last observation | Next observation | Days |",
                "|---|---|---:|",
                *[
                    f"| {gap['last_observation']} | {gap['next_observation']} "
                    f"| {gap['duration_days']} |"
                    for gap in time_gaps["longest_gaps"]
                ],
                "",
                "Averages by month or year therefore rest on uneven coverage. No "
                "traffic values were invented to fill these periods.",
                "",
            ]
        )
    return lines


def run_eda(
    spark: SparkSession,
    input_path: Path,
    figures_dir: Path,
    report_path: Path,
    statistics_path: Path,
) -> dict[str, Any]:
    """Analyze the cleaned Parquet data and write charts and reports."""
    input_path = input_path.resolve()
    figures_dir = figures_dir.resolve()
    report_path = report_path.resolve()
    statistics_path = statistics_path.resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {input_path}")
    if _paths_overlap(input_path, figures_dir):
        raise ValueError("Figure output directory must not overlap the input dataset.")
    if _paths_overlap(input_path, report_path) or _paths_overlap(
        input_path, statistics_path
    ):
        raise ValueError("EDA report paths must not overlap the input dataset.")
    if report_path == statistics_path:
        raise ValueError("EDA report and statistics paths must be different.")
    if _paths_overlap(figures_dir, report_path) or _paths_overlap(
        figures_dir, statistics_path
    ):
        raise ValueError("Figure and report output paths must not overlap.")

    dataframe = spark.read.parquet(str(input_path)).cache()
    try:
        missing_columns = sorted(REQUIRED_COLUMNS - set(dataframe.columns))
        if missing_columns:
            raise ValueError(
                f"Cleaned Parquet is missing required EDA columns: {missing_columns}"
            )

        summary = dataframe.agg(
            F.count("*").alias("record_count"),
            F.avg("traffic_volume").alias("mean_traffic"),
            F.stddev("traffic_volume").alias("stddev_traffic"),
            F.min("traffic_volume").alias("minimum_traffic"),
            F.max("traffic_volume").alias("maximum_traffic"),
            F.date_format(F.min("date_time"), "yyyy-MM-dd HH:mm:ss").alias(
                "first_timestamp"
            ),
            F.date_format(F.max("date_time"), "yyyy-MM-dd HH:mm:ss").alias(
                "last_timestamp"
            ),
            F.corr("temp", "traffic_volume").alias("temperature_traffic_correlation"),
            F.sum(F.when(F.col("temp").isNotNull(), 1).otherwise(0)).alias(
                "temperature_record_count"
            ),
            F.sum(F.when(F.col("rain_1h").isNotNull(), 1).otherwise(0)).alias(
                "rainfall_record_count"
            ),
        ).first()
        if not summary["record_count"]:
            raise ValueError(f"No records found in cleaned dataset: {input_path}")
        if summary["first_timestamp"] is None or summary["last_timestamp"] is None:
            raise ValueError("The cleaned dataset has no valid date_time values.")

        median_values = dataframe.approxQuantile("traffic_volume", [0.5], 0.001)
        median_traffic = float(median_values[0]) if median_values else None
        by_hour = _collect_grouped(dataframe, "hour", "hour")
        by_weekday = _collect_grouped(dataframe, "day_of_week", "day_of_week")
        by_month = _collect_grouped(dataframe, "month", "month")
        weekday_weekend = _collect_grouped(dataframe, "weekend", "weekend")
        by_weather = [
            {
                "weather_main": str(row["_weather"]),
                "average_traffic": float(row["average_traffic"]),
                "record_count": int(row["record_count"]),
            }
            for row in (
                dataframe.withColumn(
                    "_weather", F.coalesce(F.col("weather_main"), F.lit("Unknown"))
                )
                .groupBy("_weather")
                .agg(
                    F.avg("traffic_volume").alias("average_traffic"),
                    F.count("traffic_volume").alias("record_count"),
                )
                .orderBy("_weather")
                .collect()
            )
        ]
        temperature_bins = _binned_average(dataframe, "temp")
        rainfall_groups = _rainfall_groups(dataframe)

        weekly_rows = (
            dataframe.groupBy(F.date_trunc("week", "date_time").alias("week_start"))
            .agg(
                F.avg("traffic_volume").alias("average_traffic"),
                F.count("traffic_volume").alias("record_count"),
            )
            .orderBy("week_start")
            .collect()
        )
        weekly_series = [
            {
                "week_start": row["week_start"].strftime("%Y-%m-%d"),
                "average_traffic": float(row["average_traffic"]),
                "record_count": int(row["record_count"]),
            }
            for row in weekly_rows
        ]

        time_gaps = summarize_time_gaps(dataframe)
        histogram = _traffic_histogram(dataframe)
        if not by_hour:
            raise ValueError("No hourly averages could be calculated.")
        if not weekly_series:
            raise ValueError("No weekly traffic time series could be calculated.")

        figures_dir.mkdir(parents=True, exist_ok=True)
        _make_charts(
            figures_dir,
            histogram,
            by_hour,
            by_weekday,
            by_month,
            weekday_weekend,
            by_weather,
            temperature_bins,
            rainfall_groups,
            weekly_series,
        )

        rush_hours = sorted(
            by_hour, key=lambda item: item["average_traffic"], reverse=True
        )[:3]
        peak_weekday = max(by_weekday, key=lambda item: item["average_traffic"])
        lowest_weekday = min(by_weekday, key=lambda item: item["average_traffic"])
        peak_month = max(by_month, key=lambda item: item["average_traffic"])
        low_month = min(by_month, key=lambda item: item["average_traffic"])
        weekday_average = next(
            (
                item["average_traffic"]
                for item in weekday_weekend
                if item["weekend"] is False
            ),
            None,
        )
        weekend_average = next(
            (
                item["average_traffic"]
                for item in weekday_weekend
                if item["weekend"] is True
            ),
            None,
        )
        weekend_change_percent = None
        if weekday_average not in (None, 0) and weekend_average is not None:
            weekend_change_percent = (
                (weekend_average - weekday_average) / weekday_average * 100
            )

        temperature_correlation = _number(
            summary["temperature_traffic_correlation"]
        )
        ranked_weather = [
            item
            for item in by_weather
            if item["record_count"] >= MIN_WEATHER_GROUP_SIZE
        ] or by_weather
        weather_high = max(ranked_weather, key=lambda item: item["average_traffic"])
        weather_low = min(ranked_weather, key=lambda item: item["average_traffic"])
        rain_high = (
            max(rainfall_groups, key=lambda item: item["average_traffic"])
            if rainfall_groups
            else None
        )
        rain_low = (
            min(rainfall_groups, key=lambda item: item["average_traffic"])
            if rainfall_groups
            else None
        )
        weekly_change_percent = None
        if len(weekly_series) > 1 and weekly_series[0]["average_traffic"] != 0:
            weekly_change_percent = (
                (
                    weekly_series[-1]["average_traffic"]
                    - weekly_series[0]["average_traffic"]
                )
                / weekly_series[0]["average_traffic"]
                * 100
            )

        explanations = [
            (
                "The histogram shows the frequency of hourly traffic-volume values "
                f"from {int(summary['minimum_traffic']):,} to "
                f"{int(summary['maximum_traffic']):,} vehicles. The mean is "
                f"{_format_average(float(summary['mean_traffic']))} and the median is "
                f"{_format_average(median_traffic or 0)}; differences between them "
                "indicate distribution asymmetry."
            ),
            (
                "Hourly averages highlight recurring within-day demand. The three "
                "highest observed hourly averages are "
                + ", ".join(
                    f"{_format_hour(int(item['hour']))} "
                    f"({_format_average(item['average_traffic'])})"
                    for item in rush_hours
                )
                + ". These are dataset-level peak hours, not a forecast."
            ),
            (
                f"{WEEKDAY_NAMES[int(peak_weekday['day_of_week'])]} has the highest "
                f"daily average ({_format_average(peak_weekday['average_traffic'])}); "
                f"{WEEKDAY_NAMES[int(lowest_weekday['day_of_week'])]} has the lowest "
                f"({_format_average(lowest_weekday['average_traffic'])})."
            ),
            (
                f"{MONTH_NAMES[int(peak_month['month'])]} is the highest-average month "
                f"({_format_average(peak_month['average_traffic'])}); "
                f"{MONTH_NAMES[int(low_month['month'])]} is the lowest "
                f"({_format_average(low_month['average_traffic'])}). These are "
                "descriptive averages and do not establish a cause."
            ),
            (
                "This compares average hourly traffic on weekdays and weekends. "
                + (
                    f"Weekend traffic is {abs(weekend_change_percent):.1f}% "
                    f"{'higher' if weekend_change_percent >= 0 else 'lower'} than "
                    "weekday traffic."
                    if weekend_change_percent is not None
                    else "One of the day-type groups is absent, so a comparison "
                    "cannot be calculated."
                )
            ),
            (
                f"Among weather groups with at least {MIN_WEATHER_GROUP_SIZE} hours, "
                f"{weather_high['weather_main']} has the highest mean "
                f"({_format_average(weather_high['average_traffic'])}, "
                f"n={weather_high['record_count']:,}) and "
                f"{weather_low['weather_main']} the lowest "
                f"({_format_average(weather_low['average_traffic'])}, "
                f"n={weather_low['record_count']:,}). Group sizes differ, so treat "
                "this as an association rather than a weather effect."
            ),
            (
                "Each point is a Spark-computed mean traffic volume for a temperature "
                "bin; marker size indicates the number of records. The Pearson "
                "correlation across non-null temperature and traffic records is "
                + (
                    f"{temperature_correlation:.3f} "
                    f"({int(summary['temperature_record_count']):,} temperature "
                    "observations)."
                    if temperature_correlation is not None
                    else "unavailable because there are insufficient valid pairs."
                )
            ),
            (
                (
                    f"Hourly rainfall is grouped into five readable ranges. "
                    f"{rain_high['rainfall_range']} has the highest observed average "
                    f"({_format_average(rain_high['average_traffic'])}, "
                    f"n={rain_high['record_count']:,}); "
                    f"{rain_low['rainfall_range']} has the lowest "
                    f"({_format_average(rain_low['average_traffic'])}, "
                    f"n={rain_low['record_count']:,}). Rain groups may have very "
                    "different sample sizes."
                )
                if rain_high is not None and rain_low is not None
                else "No non-null rainfall measurements are available to compare."
            ),
            (
                f"The time series uses weekly means from "
                f"{weekly_series[0]['week_start']} through "
                f"{weekly_series[-1]['week_start']}. The first-to-last weekly "
                "average change is "
                + (
                    f"{weekly_change_percent:+.1f}%."
                    if weekly_change_percent is not None
                    else "not available."
                )
                + " Weekly averaging makes long-term movement easier to see than "
                "hourly noise."
                + (
                    " The line is broken where a whole week has no data."
                    if len(insert_missing_weeks(weekly_series)) > len(weekly_series)
                    else ""
                )
            ),
        ]

        chart_info = [
            ("Traffic volume distribution", "traffic_volume_distribution.png"),
            ("Average traffic by hour", "average_traffic_by_hour.png"),
            ("Traffic by day of week", "traffic_by_day_of_week.png"),
            ("Traffic by month", "traffic_by_month.png"),
            ("Weekday versus weekend", "weekday_vs_weekend.png"),
            ("Traffic by weather condition", "traffic_by_weather.png"),
            ("Temperature versus traffic", "temperature_vs_traffic.png"),
            ("Rainfall versus traffic", "rainfall_vs_traffic.png"),
            ("Traffic volume over time", "traffic_volume_over_time.png"),
        ]
        visualization_findings = [
            {
                "title": title,
                "figure": filename,
                "explanation": explanation,
            }
            for (title, filename), explanation in zip(chart_info, explanations)
        ]

        statistics: dict[str, Any] = {
            "dataset_path": project_path(input_path),
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "spark_session_timezone": spark.conf.get("spark.sql.session.timeZone"),
            "record_count": int(summary["record_count"]),
            "time_range": {
                "start": summary["first_timestamp"],
                "end": summary["last_timestamp"],
            },
            "time_gaps": time_gaps,
            "traffic_volume": {
                "mean": float(summary["mean_traffic"]),
                "median_approx": median_traffic,
                "stddev": _number(summary["stddev_traffic"]),
                "minimum": int(summary["minimum_traffic"]),
                "maximum": int(summary["maximum_traffic"]),
            },
            "temperature_traffic_pearson_correlation": temperature_correlation,
            "temperature_record_count": int(summary["temperature_record_count"]),
            "rainfall_record_count": int(summary["rainfall_record_count"]),
            "rush_hours_by_average_traffic": [
                {
                    "hour": int(item["hour"]),
                    "average_traffic": item["average_traffic"],
                    "record_count": item["record_count"],
                }
                for item in rush_hours
            ],
            "average_traffic_by_hour": by_hour,
            "average_traffic_by_day_of_week": by_weekday,
            "average_traffic_by_month": by_month,
            "weekday_weekend_comparison": {
                "weekday_average": weekday_average,
                "weekend_average": weekend_average,
                "weekend_percent_change": weekend_change_percent,
            },
            "average_traffic_by_weather_main": by_weather,
            "temperature_binned_averages": temperature_bins,
            "rainfall_binned_averages": rainfall_groups,
            "weekly_traffic_time_series": weekly_series,
            "visualizations": visualization_findings,
        }

        report_path.parent.mkdir(parents=True, exist_ok=True)
        statistics_path.parent.mkdir(parents=True, exist_ok=True)
        with statistics_path.open("w", encoding="utf-8") as file:
            json.dump(statistics, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write("\n")

        report_lines = [
            "# Exploratory Data Analysis Report",
            "",
            f"- **Dataset:** UCI Metro Interstate Traffic Volume (ID 492)",
            f"- **Spark session timezone:** {statistics['spark_session_timezone']}",
            f"- **Records analyzed:** {statistics['record_count']:,}",
            f"- **Time range:** {statistics['time_range']['start']} to {statistics['time_range']['end']}",
            f"- **Overall mean traffic:** {_format_average(statistics['traffic_volume']['mean'])} vehicles/hour",
            f"- **Overall median traffic (approx.):** {_format_average(median_traffic or 0)} vehicles/hour",
            "",
            "All group summaries and binned values were computed with PySpark. "
            "Matplotlib received only aggregated results; the full dataset was not "
            "converted to Pandas or collected for plotting.",
            "",
            "## Main findings",
            "",
            f"- **Rush hours:** {', '.join(_format_hour(int(item['hour'])) for item in rush_hours)} have the highest hourly averages in this dataset.",
            f"- **Day of week:** {WEEKDAY_NAMES[int(peak_weekday['day_of_week'])]} is highest and {WEEKDAY_NAMES[int(lowest_weekday['day_of_week'])]} is lowest by average traffic.",
            f"- **Month:** {MONTH_NAMES[int(peak_month['month'])]} is highest and {MONTH_NAMES[int(low_month['month'])]} is lowest by average traffic.",
            (
                f"- **Weekends:** average volume is {abs(weekend_change_percent):.1f}% "
                f"{'higher' if weekend_change_percent >= 0 else 'lower'} than weekdays."
                if weekend_change_percent is not None
                else "- **Weekends:** a weekday/weekend comparison was unavailable."
            ),
            f"- **Weather groups:** the highest observed group mean is {weather_high['weather_main']} ({_format_average(weather_high['average_traffic'])}); these descriptive group differences do not establish causality.",
            (
                f"- **Temperature:** Pearson correlation with traffic is "
                f"{temperature_correlation:.3f} across valid pairs."
                if temperature_correlation is not None
                else "- **Temperature:** correlation was unavailable for the available valid pairs."
            ),
            (
                f"- **Rainfall groups:** {rain_high['rainfall_range']} has the "
                "highest observed mean; sample counts differ by rainfall range."
                if rain_high is not None
                else "- **Rainfall groups:** no valid rainfall measurements were available."
            ),
            (
                f"- **Long-term trend:** the first-to-last weekly average changed "
                f"{weekly_change_percent:+.1f}%."
                if weekly_change_percent is not None
                else "- **Long-term trend:** there are not enough weekly aggregates to compare endpoints."
            ),
            "",
            *_gap_report_lines(time_gaps),
            "## Visualizations and explanations",
            "",
        ]
        figures_link = relative_figures_path(figures_dir, report_path)
        for item in visualization_findings:
            report_lines.extend(
                [
                    f"### {item['title']}",
                    "",
                    f"![{item['title']}]({figures_link}/{item['figure']})",
                    "",
                    item["explanation"],
                    "",
                ]
            )
        report_lines.extend(
            [
                "## Conclusions",
                "",
                "The charts describe hourly traffic patterns and associations with "
                "calendar and weather conditions in the observed period. Peak-hour "
                "averages can guide later feature engineering, while the temporal "
                "series and weekday/weekend comparison show how demand changes over "
                "time. Weather-group differences should be interpreted with their "
                "sample counts and are not evidence of causation. Before modeling, "
                "use a chronological train/test split and fit any learned "
                "preprocessing only on the training period.",
                "",
                f"Detailed aggregated results are saved in `{statistics_path.name}`.",
                "",
            ]
        )
        report_path.write_text("\n".join(report_lines), encoding="utf-8")
        LOGGER.info("EDA report written to %s.", report_path)
        LOGGER.info("EDA statistics written to %s.", statistics_path)
        return statistics
    finally:
        dataframe.unpersist()
