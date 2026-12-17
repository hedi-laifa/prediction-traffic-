"""Baseline rules use training averages or strictly earlier traffic only."""


def test_volume_baselines_use_past_traffic_with_fallbacks(spark) -> None:
    from models.baselines import (
        HOUR_WEEKDAY_AVERAGE,
        PREVIOUS_HOUR,
        SAME_HOUR_LAST_WEEK,
        fit_hourly_profile,
        predict_volume_baselines,
    )
    from pyspark.sql import functions as F

    def rows(values):
        return spark.createDataFrame(
            values,
            "text string, traffic_volume int, traffic_volume_lag_1h double",
        ).select(
            F.to_timestamp("text").alias("date_time"),
            "traffic_volume",
            "traffic_volume_lag_1h",
            F.hour(F.to_timestamp("text")).alias("hour"),
            F.dayofweek(F.to_timestamp("text")).alias("day_of_week"),
        )

    training = rows(
        [
            ("2024-01-01 08:00:00", 100, None),  # Mondays at 08:00
            ("2024-01-08 08:00:00", 300, None),
        ]
    )
    scoring = rows(
        [
            ("2024-01-15 08:00:00", 900, 50.0),
            ("2024-01-29 08:00:00", 900, None),  # Last week is missing.
            ("2024-01-16 10:00:00", 900, None),  # Unseen hour and weekday.
        ]
    )
    predictions = predict_volume_baselines(
        scoring, fit_hourly_profile(training), training.unionByName(scoring)
    )
    values = {
        name: [
            row["prediction"] for row in scored.orderBy("date_time").collect()
        ]
        for name, scored in predictions.items()
    }

    # Order: 15 January, 16 January, 29 January.
    assert values[HOUR_WEEKDAY_AVERAGE] == [200.0, 200.0, 200.0]
    assert values[SAME_HOUR_LAST_WEEK] == [300.0, 200.0, 200.0]
    assert values[PREVIOUS_HOUR] == [50.0, 200.0, 200.0]


def test_usual_level_is_the_most_frequent_training_level(spark) -> None:
    from models.baselines import fit_usual_levels, predict_usual_level

    training = spark.createDataFrame(
        [(8, 2, 2.0), (8, 2, 2.0), (8, 2, 0.0), (9, 2, 1.0), (9, 2, 0.0)],
        ["hour", "day_of_week", "label"],
    )
    scored = predict_usual_level(
        spark.createDataFrame(
            [(8, 2), (9, 2), (3, 5)], ["hour", "day_of_week"]
        ),
        fit_usual_levels(training),
    )
    values = {row["hour"]: row["prediction"] for row in scored.collect()}

    # A tie takes the lower level; an unseen pair counts as Moderate.
    assert values == {8: 2.0, 9: 0.0, 3: 1.0}
