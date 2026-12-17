"""Simple rules that trained models must beat to be useful.

Every rule is learned from training rows or from strictly earlier traffic, and
always returns a prediction, so models and rules are scored on the same rows.
"""

from dataclasses import dataclass

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


HOUR_WEEKDAY_AVERAGE = "Baseline: average for hour and weekday"
SAME_HOUR_LAST_WEEK = "Baseline: same hour last week"
PREVIOUS_HOUR = "Baseline: previous hour"
USUAL_LEVEL = "Baseline: usual level for hour and weekday"

BASELINE_EXPLANATIONS = {
    HOUR_WEEKDAY_AVERAGE: (
        "Predicts the average training volume for the same hour and day of week."
    ),
    SAME_HOUR_LAST_WEEK: (
        "Repeats the volume observed exactly seven days earlier. When that hour "
        "is missing, it uses the hour-and-weekday average."
    ),
    PREVIOUS_HOUR: (
        "Repeats the volume observed one hour earlier. When that hour is "
        "missing, it uses the hour-and-weekday average."
    ),
}


@dataclass(frozen=True)
class HourlyProfile:
    """Training averages by hour and weekday, with an overall fallback."""

    averages: DataFrame
    overall_average: float


def fit_hourly_profile(training_data: DataFrame) -> HourlyProfile:
    averages = training_data.groupBy("hour", "day_of_week").agg(
        F.avg("traffic_volume").alias("_profile")
    )
    overall = training_data.agg(F.avg("traffic_volume")).first()[0]
    if overall is None:
        raise ValueError("Cannot build a baseline from empty training data.")
    return HourlyProfile(averages, float(overall))


def predict_volume_baselines(
    dataframe: DataFrame,
    profile: HourlyProfile,
    history: DataFrame,
) -> dict[str, DataFrame]:
    """Score three volume rules; ``history`` supplies last week's traffic."""
    last_week = history.groupBy("date_time").agg(
        F.avg("traffic_volume").alias("_last_week")
    ).withColumnRenamed("date_time", "_last_week_time")
    scored = (
        dataframe.join(
            F.broadcast(profile.averages), ["hour", "day_of_week"], "left"
        )
        .withColumn(
            "_profile", F.coalesce("_profile", F.lit(profile.overall_average))
        )
        .join(
            last_week,
            F.col("date_time") - F.expr("INTERVAL 7 DAYS")
            == F.col("_last_week_time"),
            "left",
        )
    )
    return {
        HOUR_WEEKDAY_AVERAGE: scored.withColumn("prediction", F.col("_profile")),
        SAME_HOUR_LAST_WEEK: scored.withColumn(
            "prediction", F.coalesce("_last_week", "_profile")
        ),
        PREVIOUS_HOUR: scored.withColumn(
            "prediction", F.coalesce("traffic_volume_lag_1h", "_profile")
        ),
    }


def fit_usual_levels(labeled_training_data: DataFrame) -> DataFrame:
    """Return the most frequent training level for each hour and weekday."""
    order = Window.partitionBy("hour", "day_of_week").orderBy(
        F.desc("count"), "label"
    )
    return (
        labeled_training_data.groupBy("hour", "day_of_week", "label")
        .count()
        .withColumn("_rank", F.row_number().over(order))
        .filter(F.col("_rank") == 1)
        .select("hour", "day_of_week", F.col("label").alias("_usual_level"))
    )


def predict_usual_level(
    dataframe: DataFrame,
    usual_levels: DataFrame,
) -> DataFrame:
    """Predict the usual level; an unseen hour and weekday counts as Moderate."""
    return dataframe.join(
        F.broadcast(usual_levels), ["hour", "day_of_week"], "left"
    ).withColumn("prediction", F.coalesce("_usual_level", F.lit(1.0)))
