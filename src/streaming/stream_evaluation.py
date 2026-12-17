"""Evaluate saved streaming predictions and compare them with batch scoring."""

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from data.congestion_features import (
    CLASS_TO_INDEX,
    CongestionThresholds,
    add_congestion_target,
)
from data.holidays import NO_HOLIDAY_LABELS
from models.classification_evaluation import evaluate_classifier
from models.congestion_detection import predict_congestion
from models.evaluation import evaluate_regression
from utils.report_links import relative_figures_path


LOGGER = logging.getLogger(__name__)
FIGURE_NAME = "stream_actual_vs_predicted.png"
LEVEL_COLORS = {"Low": "#1E8A70", "Moderate": "#E2A53A", "High": "#C84C4C"}
TOLERANCE = 1e-6
MIN_GROUP_HOURS = 30


def load_stream_output(spark: SparkSession, output_path: Path) -> DataFrame:
    """Read every completed batch written by the streaming query."""
    if not output_path.is_dir() or not any(output_path.rglob("*.json")):
        raise FileNotFoundError(
            f"No streaming predictions found in {output_path}. Run the stream first."
        )
    schema = (
        "event_timestamp timestamp, traffic_volume int, "
        "predicted_traffic_volume double, predicted_congestion_level string, "
        "stream_batch_id int"
    )
    return spark.read.schema(schema).json(str(output_path / "batch_id=*"))


def _error_breakdown(errors: DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Mean absolute error by condition, to show where the model is weak."""
    groups = {
        "day_type": F.when(
            ~F.col("holiday").isin(*NO_HOLIDAY_LABELS), F.lit("Holiday")
        )
        .when(F.col("weekend"), F.lit("Weekend"))
        .otherwise(F.lit("Ordinary weekday")),
        "weather": F.col("weather_main"),
        "hour": F.col("hour"),
    }
    return {
        name: [
            {
                "group": row["group"],
                "hours": int(row["hours"]),
                "mae": float(row["mae"]),
            }
            for row in errors.groupBy(column.alias("group"))
            .agg(F.count("*").alias("hours"), F.avg("_error").alias("mae"))
            .orderBy("group")
            .collect()
        ]
        for name, column in groups.items()
    }


def evaluate_stream(
    stream: DataFrame,
    cleaned: DataFrame,
    model: PipelineModel,
    thresholds: CongestionThresholds,
) -> dict[str, Any]:
    """Score the stream and check it against batch predictions row by row."""
    summary = stream.agg(
        F.count("*").alias("rows"),
        F.countDistinct("event_timestamp").alias("hours"),
        F.countDistinct("stream_batch_id").alias("batches"),
        F.date_format(F.min("event_timestamp"), "yyyy-MM-dd HH:mm").alias("start"),
        F.date_format(F.max("event_timestamp"), "yyyy-MM-dd HH:mm").alias("end"),
    ).first()
    batch = predict_congestion(model, cleaned, thresholds).select(
        F.col("date_time").alias("event_timestamp"),
        F.col("predicted_traffic_volume").alias("_batch_volume"),
        F.col("predicted_congestion_level").alias("_batch_level"),
    )
    compared = stream.join(batch, "event_timestamp", "left").agg(
        F.sum(F.when(F.col("_batch_volume").isNull(), 1).otherwise(0)).alias(
            "unmatched"
        ),
        F.max(F.abs(F.col("predicted_traffic_volume") - F.col("_batch_volume"))).alias(
            "difference"
        ),
        F.sum(
            F.when(
                F.col("predicted_congestion_level") != F.col("_batch_level"), 1
            ).otherwise(0)
        ).alias("level_differences"),
    ).first()

    errors = stream.join(
        cleaned.select(
            F.col("date_time").alias("event_timestamp"),
            "hour",
            "weekend",
            "weather_main",
            "holiday",
        ),
        "event_timestamp",
    ).withColumn(
        "_error", F.abs(F.col("traffic_volume") - F.col("predicted_traffic_volume"))
    )
    regression = evaluate_regression(
        stream.withColumn("prediction", F.col("predicted_traffic_volume"))
    )
    predicted_label = F.lit(None).cast("double")
    for name, index in CLASS_TO_INDEX.items():
        predicted_label = F.when(
            F.col("predicted_congestion_level") == name, F.lit(index)
        ).otherwise(predicted_label)
    congestion = evaluate_classifier(
        add_congestion_target(stream, thresholds).withColumn(
            "prediction", predicted_label
        )
    )
    return {
        "traffic_data_mode": "simulated_historical_replay",
        "rows": int(summary["rows"]),
        "distinct_hours": int(summary["hours"]),
        "batches": int(summary["batches"]),
        "start": summary["start"],
        "end": summary["end"],
        "matches_batch_predictions": (
            compared["unmatched"] == 0
            and compared["level_differences"] == 0
            and compared["difference"] is not None
            and compared["difference"] <= TOLERANCE
        ),
        "largest_difference_from_batch": compared["difference"],
        "volume_metrics": regression,
        "congestion_metrics": congestion,
        "error_breakdown": _error_breakdown(errors),
        "largest_errors": [
            row.asDict()
            for row in errors.orderBy(F.desc("_error"), "event_timestamp")
            .limit(5)
            .select(
                F.date_format("event_timestamp", "yyyy-MM-dd HH:mm").alias("hour"),
                "traffic_volume",
                F.round("predicted_traffic_volume", 0).alias("predicted"),
                "weather_main",
            )
            .collect()
        ],
    }


def _write_figure(rows: list[dict[str, Any]], path: Path, days: int = 7) -> None:
    """Plot the first days of the replay; colors show the predicted level."""
    shown = rows[: days * 24]
    times = [
        datetime.strptime(row["event_timestamp"], "%Y-%m-%d %H:%M") for row in shown
    ]
    figure, axis = plt.subplots(figsize=(12, 5.5))
    axis.plot(
        times,
        [row["traffic_volume"] for row in shown],
        color="#9AA5AD",
        linewidth=1.8,
        label="Actual volume",
    )
    for level, color in LEVEL_COLORS.items():
        points = [
            (time, row["predicted_traffic_volume"])
            for time, row in zip(times, shown)
            if row["predicted_congestion_level"] == level
        ]
        if points:
            axis.scatter(*zip(*points), s=20, color=color, label=f"Predicted: {level}")
    axis.set(
        title=f"Streaming Predictions: First {len(shown)} Replayed Hours",
        xlabel="Hour of observation",
        ylabel="Traffic volume (vehicles/hour)",
    )
    axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4)
    axis.grid(alpha=0.25)
    figure.autofmt_xdate(rotation=0, ha="center")
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def write_stream_artifacts(
    stream: DataFrame,
    results: dict[str, Any],
    output_dir: Path,
    figures_dir: Path,
) -> Path:
    """Save predictions as CSV, metrics as JSON, one chart, and a report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    columns = [
        "event_timestamp",
        "traffic_volume",
        "predicted_traffic_volume",
        "predicted_congestion_level",
        "stream_batch_id",
    ]
    rows = [
        row.asDict()
        for row in stream.orderBy("event_timestamp")
        .withColumn(
            "event_timestamp", F.date_format("event_timestamp", "yyyy-MM-dd HH:mm")
        )
        .withColumn(
            "predicted_traffic_volume", F.round("predicted_traffic_volume", 1)
        )
        .select(*columns)
        .collect()
    ]
    with (output_dir / "stream_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "stream_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, allow_nan=False)
        file.write("\n")
    _write_figure(rows, figures_dir / FIGURE_NAME)

    volume = results["volume_metrics"]
    congestion = results["congestion_metrics"]
    report_path = output_dir / "stream_report.md"
    link = relative_figures_path(figures_dir, report_path)
    report_path.write_text(
        "\n".join(
            [
                "# Structured Streaming Results",
                "",
                "Historical hours were replayed as a stream. This is a simulation, "
                "not live traffic.",
                "",
                f"- **Period:** {results['start']} to {results['end']}",
                f"- **Processed:** {results['rows']:,} hours in "
                f"{results['batches']:,} micro-batches",
                f"- **Volume:** MAE {volume['mae']:.2f}, RMSE {volume['rmse']:.2f} "
                f"vehicles/hour, R² {volume['r2']:.4f}",
                f"- **Congestion:** accuracy {congestion['accuracy']:.4f}, macro F1 "
                f"{congestion['macro_f1']:.4f}, recall for High "
                f"{congestion['recall_by_class']['High']:.4f}",
                "- **Same predictions as batch scoring:** "
                + ("yes" if results["matches_batch_predictions"] else "NO"),
                "",
                f"![Streaming predictions]({link}/{FIGURE_NAME})",
                "",
                "## Where errors are largest",
                "",
                "| Condition | Hours | MAE (vehicles/hour) |",
                "|---|---:|---:|",
                *[
                    f"| {item['group']} | {item['hours']:,} | {item['mae']:.1f} |"
                    for name in ("day_type", "weather")
                    for item in results["error_breakdown"][name]
                    if item["hours"] >= MIN_GROUP_HOURS
                ],
                "",
                f"Groups under {MIN_GROUP_HOURS} hours are only in the JSON file.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    LOGGER.info("Streaming results written to %s.", output_dir)
    return report_path
