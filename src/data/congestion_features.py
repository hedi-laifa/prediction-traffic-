"""Training-derived congestion thresholds and target-label helpers."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F


CLASS_NAMES = ("Low", "Moderate", "High")
CLASS_TO_INDEX = {"Low": 0.0, "Moderate": 1.0, "High": 2.0}
NUMERIC_CONGESTION_FEATURES = ("temp", "rain_1h", "snow_1h", "clouds_all")
CATEGORICAL_CONGESTION_FEATURES = (
    "hour_category",
    "day_of_week_category",
    "month_category",
    "weekend_category",
    "weather_main",
    "holiday",
)

@dataclass(frozen=True)
class CongestionThresholds:
    low_upper: float
    moderate_upper: float


def load_congestion_thresholds(*paths: Path) -> CongestionThresholds | None:
    """Read saved training-only thresholds from the first file that has them."""
    for path in paths:
        if not path.is_file():
            continue
        document = json.loads(path.read_text(encoding="utf-8"))
        saved = document.get("thresholds") if isinstance(document, dict) else None
        if not isinstance(saved, dict):
            continue
        values = (saved.get("low_upper"), saved.get("moderate_upper"))
        if (
            any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in values
            )
            or values[0] >= values[1]
        ):
            raise ValueError(f"Invalid congestion thresholds in {path}.")
        return CongestionThresholds(float(values[0]), float(values[1]))
    return None


def congestion_label(volume: Column, thresholds: CongestionThresholds) -> Column:
    """Map an observed or predicted volume to 0 Low, 1 Moderate, or 2 High."""
    return (
        F.when(volume <= thresholds.low_upper, F.lit(0.0))
        .when(volume <= thresholds.moderate_upper, F.lit(1.0))
        .when(volume.isNotNull(), F.lit(2.0))
    )


def derive_training_thresholds(
    training_data: DataFrame,
    relative_error: float = 0.001,
) -> tuple[CongestionThresholds, dict[str, Any]]:
    """Derive low/moderate boundaries from training traffic terciles only."""
    summary = training_data.agg(
        F.count("traffic_volume").alias("row_count"),
        F.min("traffic_volume").alias("minimum"),
        F.max("traffic_volume").alias("maximum"),
        F.avg("traffic_volume").alias("mean"),
        F.stddev("traffic_volume").alias("stddev"),
    ).first()
    if not summary["row_count"]:
        raise ValueError("Cannot derive congestion thresholds from an empty training set.")

    quantiles = training_data.approxQuantile(
        "traffic_volume",
        [1.0 / 3.0, 0.5, 2.0 / 3.0],
        relative_error,
    )
    if len(quantiles) != 3:
        raise ValueError("Spark could not calculate the training traffic quantiles.")
    low_upper, median, moderate_upper = (float(value) for value in quantiles)
    if low_upper >= moderate_upper:
        raise ValueError(
            "Training traffic terciles are not distinct; three reliable congestion "
            "classes cannot be formed from this distribution."
        )

    thresholds = CongestionThresholds(low_upper, moderate_upper)
    minimum = float(summary["minimum"])
    maximum = float(summary["maximum"])
    bin_count = 20
    bin_width = (maximum - minimum) / bin_count
    bin_index = F.least(
        F.lit(bin_count - 1),
        F.greatest(
            F.lit(0),
            F.floor(
                (F.col("traffic_volume") - F.lit(minimum)) / F.lit(bin_width)
            ).cast("int"),
        ),
    )
    histogram_rows = (
        training_data.withColumn("_traffic_bin", bin_index)
        .groupBy("_traffic_bin")
        .count()
        .orderBy("_traffic_bin")
        .collect()
    )
    distribution = {
        "training_row_count": int(summary["row_count"]),
        "minimum": int(summary["minimum"]),
        "maximum": int(summary["maximum"]),
        "mean": float(summary["mean"]),
        "stddev": float(summary["stddev"]) if summary["stddev"] is not None else None,
        "approximate_33rd_percentile": low_upper,
        "approximate_median": median,
        "approximate_67th_percentile": moderate_upper,
        "quantile_relative_error": relative_error,
        "histogram": [
            {
                "lower": minimum + int(row["_traffic_bin"]) * bin_width,
                "upper": minimum + (int(row["_traffic_bin"]) + 1) * bin_width,
                "count": int(row["count"]),
            }
            for row in histogram_rows
        ],
    }
    return thresholds, distribution


def add_congestion_target(
    dataframe: DataFrame,
    thresholds: CongestionThresholds,
) -> DataFrame:
    """Label traffic using training-derived boundaries and ordered class IDs."""
    if "traffic_volume" not in dataframe.columns:
        raise ValueError("Cannot create congestion labels without traffic_volume.")

    label = congestion_label(F.col("traffic_volume"), thresholds)
    return dataframe.withColumn("label", label).withColumn(
        "congestion_level",
        F.when(F.col("label") == 0.0, F.lit("Low"))
        .when(F.col("label") == 1.0, F.lit("Moderate"))
        .when(F.col("label") == 2.0, F.lit("High")),
    )
