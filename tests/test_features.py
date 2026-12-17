"""Tests for shared temporal engineering and leakage-safe time partitions."""

from datetime import datetime, timedelta


def test_traffic_lags_never_use_current_or_future_volume(spark) -> None:
    from data.historical_features import add_historical_traffic_features

    start = datetime(2024, 1, 1)
    history = spark.createDataFrame(
        [
            (start, 100),
            (start + timedelta(hours=1), 200),
            (start + timedelta(hours=2), 900),
        ],
        ["date_time", "traffic_volume"],
    )
    rows = {
        row.date_time: row
        for row in add_historical_traffic_features(history).collect()
    }

    assert rows[start + timedelta(hours=2)]["traffic_volume_lag_1h"] == 200.0
    assert rows[start + timedelta(hours=2)]["traffic_volume_lag_24h"] is None


def test_calendar_features_and_categories_use_shared_spark_conventions(spark) -> None:
    from pyspark.sql import functions as F

    from data.feature_engineering import (
        add_calendar_categories,
        add_calendar_features,
    )

    spark.conf.set("spark.sql.session.timeZone", "UTC")
    source = spark.createDataFrame(
        [("2024-01-06 14:00:00",)],
        ["raw_date_time"],
    ).withColumn("date_time", F.to_timestamp("raw_date_time")).drop(
        "raw_date_time"
    )
    row = add_calendar_categories(add_calendar_features(source)).first()

    assert row.hour == 14
    assert row.day == 6
    assert row.month == 1
    assert row.day_of_week == 7
    assert row.weekend is True
    assert row.hour_category == "14"
    assert row.weekend_category == "true"


def test_chronological_split_keeps_timestamps_ordered_and_together(spark) -> None:
    from models.traffic_prediction import chronological_split

    start = datetime(2024, 1, 1)
    observations = [
        (start + timedelta(hours=index), index)
        for index in range(20)
    ]
    observations.extend(
        [
            (start + timedelta(hours=5), 500),
            (start + timedelta(hours=12), 1200),
        ]
    )
    dataframe = spark.createDataFrame(observations, ["date_time", "traffic_volume"])

    splits = chronological_split(
        dataframe,
        train_fraction=0.6,
        validation_fraction=0.2,
    )
    partition_times = [
        {row.date_time for row in split.select("date_time").distinct().collect()}
        for split in (splits.train, splits.validation, splits.test)
    ]

    assert sum(split.count() for split in (splits.train, splits.validation, splits.test)) == len(observations)
    assert not (partition_times[0] & partition_times[1])
    assert not (partition_times[1] & partition_times[2])
    assert max(partition_times[0]) < min(partition_times[1])
    assert max(partition_times[1]) < min(partition_times[2])
    for split in (splits.train, splits.validation, splits.test):
        split.unpersist()


def test_lag_join_keeps_row_count_when_clocks_go_forward(spark) -> None:
    from data.historical_features import add_historical_traffic_features
    from pyspark.sql import functions as F

    previous_timezone = spark.conf.get("spark.sql.session.timeZone")
    spark.conf.set("spark.sql.session.timeZone", "America/Chicago")
    try:
        # 02:00 does not exist on 2013-03-10, but does on the day before.
        history = spark.createDataFrame(
            [
                ("2013-03-09 02:00:00", 200),
                ("2013-03-09 03:00:00", 300),
                ("2013-03-10 01:00:00", 100),
                ("2013-03-10 03:00:00", 387),
            ],
            ["text", "traffic_volume"],
        ).select(F.to_timestamp("text").alias("date_time"), "traffic_volume")
        lagged = add_historical_traffic_features(history)
        rows = {
            row["text"]: row
            for row in lagged.withColumn(
                "text", F.date_format("date_time", "yyyy-MM-dd HH:mm")
            ).collect()
        }

        assert lagged.count() == history.count()
        assert rows["2013-03-10 03:00"]["traffic_volume_lag_24h"] == 300.0
        assert rows["2013-03-10 03:00"]["traffic_volume_lag_1h"] == 100.0
    finally:
        spark.conf.set("spark.sql.session.timeZone", previous_timezone)


def test_split_dates_are_reported_in_the_dataset_timezone(spark) -> None:
    from models.traffic_prediction import chronological_split
    from pyspark.sql import functions as F

    previous_timezone = spark.conf.get("spark.sql.session.timeZone")
    spark.conf.set("spark.sql.session.timeZone", "America/Chicago")
    try:
        dataframe = spark.createDataFrame(
            [(f"2024-01-{day:02d} 23:00:00",) for day in range(1, 11)], ["text"]
        ).select(F.to_timestamp("text").alias("date_time"))
        splits = chronological_split(dataframe, 0.6, 0.2)
        assert splits.summary["train"]["start"] == "2024-01-01 23:00:00"
        assert splits.summary["test"]["end"] == "2024-01-10 23:00:00"
        for split in (splits.train, splits.validation, splits.test):
            split.unpersist()
    finally:
        spark.conf.set("spark.sql.session.timeZone", previous_timezone)
