"""Causal traffic lag features built only from strictly earlier observations."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


LAG_FEATURE_COLUMNS = (
    "traffic_volume_lag_1h",
    "traffic_volume_lag_24h",
)


def add_historical_traffic_features(
    current_data: DataFrame,
    historical_data: DataFrame | None = None,
) -> DataFrame:
    """Join observed traffic from exactly one and 24 hours before each row.

    If no separate history is given, rows in ``current_data`` with known labels
    provide the history. The left joins only match prior timestamps, never the
    current or a future target. Gaps remain null for train-fitted imputation.
    """
    current_columns = set(current_data.columns)
    if "date_time" not in current_columns:
        raise ValueError("Current data must contain the date_time timestamp.")

    history = current_data if historical_data is None else historical_data
    missing_history_columns = sorted(
        {"date_time", "traffic_volume"} - set(history.columns)
    )
    if missing_history_columns:
        raise ValueError(
            "Historical traffic data is missing columns: "
            f"{missing_history_columns}"
        )

    history_by_time = (
        history.filter(
            F.col("date_time").isNotNull()
            & F.col("traffic_volume").isNotNull()
        )
        .groupBy("date_time")
        .agg(F.avg("traffic_volume").alias("_observed_traffic"))
    )

    # Look back from each current row. Shifting history forward instead would map
    # two hours to 03:00 when clocks go forward (02:00 does not exist that day)
    # and duplicate rows. history_by_time has one row per timestamp, so each
    # left join matches at most once.
    lag_1h = history_by_time.select(
        F.col("date_time").alias("_lag_1h_time"),
        F.col("_observed_traffic").alias("traffic_volume_lag_1h"),
    )
    lag_24h = history_by_time.select(
        F.col("date_time").alias("_lag_24h_time"),
        F.col("_observed_traffic").alias("traffic_volume_lag_24h"),
    )

    current = current_data.alias("current")
    lagged = (
        current.join(
            lag_1h.alias("lag_1h"),
            F.col("current.date_time") - F.expr("INTERVAL 1 HOUR")
            == F.col("lag_1h._lag_1h_time"),
            "left",
        )
        .join(
            lag_24h.alias("lag_24h"),
            F.col("current.date_time") - F.expr("INTERVAL 24 HOURS")
            == F.col("lag_24h._lag_24h_time"),
            "left",
        )
    )
    output_columns = [
        F.col(f"current.`{column}`")
        for column in current_data.columns
        if column not in LAG_FEATURE_COLUMNS
    ]
    output_columns.extend(
        [
            F.col("lag_1h.traffic_volume_lag_1h"),
            F.col("lag_24h.traffic_volume_lag_24h"),
        ]
    )
    return lagged.select(*output_columns)
