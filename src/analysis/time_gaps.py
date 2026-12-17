"""Find missing periods and keep line charts from drawing across them."""

import math
from datetime import datetime, timedelta
from typing import Any

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


WEEK_FORMAT = "%Y-%m-%d"


def insert_missing_weeks(
    weekly_series: list[dict[str, Any]],
) -> list[tuple[datetime, float]]:
    """Return (week, average) points with NaN for each week without data.

    Matplotlib breaks a line at NaN, so a gap is shown as a gap.
    """
    averages = {
        datetime.strptime(item["week_start"], WEEK_FORMAT): item["average_traffic"]
        for item in weekly_series
    }
    if not averages:
        return []
    points = []
    week = min(averages)
    while week <= max(averages):
        points.append((week, averages.get(week, math.nan)))
        week += timedelta(days=7)
    return points


def summarize_time_gaps(
    dataframe: DataFrame,
    minimum_gap_hours: int = 24,
    max_gaps: int = 5,
) -> dict[str, Any]:
    """Count missing hours and list the longest gaps between observations."""
    hours = dataframe.select("date_time").distinct()
    gaps = hours.withColumn(
        "_previous", F.lag("date_time").over(Window.orderBy("date_time"))
    ).withColumn(
        "_gap_hours",
        (F.col("date_time").cast("long") - F.col("_previous").cast("long")) / 3600,
    )
    totals = gaps.agg(
        F.count("*").alias("observed"),
        F.sum("_gap_hours").alias("elapsed"),
        F.sum(F.when(F.col("_gap_hours") > minimum_gap_hours, 1).otherwise(0)).alias(
            "long_gaps"
        ),
    ).first()
    # Format in Spark: collecting timestamps would shift them to the computer's
    # own timezone instead of the dataset's session timezone.
    rows = (
        gaps.filter(F.col("_gap_hours") > minimum_gap_hours)
        .orderBy(F.desc("_gap_hours"), "date_time")
        .limit(max_gaps)
        .select(
            F.date_format("_previous", "yyyy-MM-dd HH:mm:ss").alias("last"),
            F.date_format("date_time", "yyyy-MM-dd HH:mm:ss").alias("next"),
            "_gap_hours",
        )
        .collect()
    )
    observed = int(totals["observed"])
    expected = int(round(totals["elapsed"] or 0)) + 1
    return {
        "observed_hours": observed,
        "expected_hours": expected,
        "missing_hours": expected - observed,
        "minimum_gap_hours": minimum_gap_hours,
        "gap_count": int(totals["long_gaps"] or 0),
        "longest_gaps": [
            {
                "last_observation": row["last"],
                "next_observation": row["next"],
                "duration_days": round(float(row["_gap_hours"]) / 24, 1),
            }
            for row in rows
        ],
    }
