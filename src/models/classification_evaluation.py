"""Congestion metrics, method comparison, charts, and written report."""

import csv
import json
import logging
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.sql import DataFrame

from data.congestion_features import CLASS_NAMES, CLASS_TO_INDEX
from utils.report_links import relative_figures_path


LOGGER = logging.getLogger(__name__)
METRIC_NAMES = {
    "accuracy": "accuracy",
    "precision": "weightedPrecision",
    "recall": "weightedRecall",
    "f1": "f1",
}


def evaluate_classifier(predictions: DataFrame) -> dict[str, Any]:
    """Calculate weighted classification metrics and a Spark confusion matrix."""
    metrics: dict[str, float] = {}
    for metric, spark_metric in METRIC_NAMES.items():
        value = float(
            MulticlassClassificationEvaluator(
                labelCol="label",
                predictionCol="prediction",
                metricName=spark_metric,
            ).evaluate(predictions)
        )
        if not math.isfinite(value):
            raise ValueError(f"Spark produced a non-finite {metric}: {value}")
        metrics[metric] = value

    confusion_rows = (
        predictions.groupBy("congestion_level", "prediction")
        .count()
        .collect()
    )
    matrix = [[0 for _ in CLASS_NAMES] for _ in CLASS_NAMES]
    for row in confusion_rows:
        actual_index = int(CLASS_TO_INDEX[row["congestion_level"]])
        predicted_index = int(row["prediction"])
        if not 0 <= predicted_index < len(CLASS_NAMES):
            raise ValueError(
                f"Classifier returned an unknown class index: {predicted_index}"
            )
        matrix[actual_index][predicted_index] = int(row["count"])

    recall_by_class, f1_by_class = {}, {}
    for index, name in enumerate(CLASS_NAMES):
        correct = matrix[index][index]
        actual = sum(matrix[index])
        predicted = sum(row[index] for row in matrix)
        recall_by_class[name] = correct / actual if actual else 0.0
        f1_by_class[name] = (
            2 * correct / (actual + predicted) if actual + predicted else 0.0
        )

    return {
        **metrics,
        "macro_f1": sum(f1_by_class.values()) / len(CLASS_NAMES),
        "recall_by_class": recall_by_class,
        "f1_by_class": f1_by_class,
        "confusion_matrix": {
            "class_order": list(CLASS_NAMES),
            "matrix": matrix,
            "actual_support": [sum(row) for row in matrix],
        },
    }


def class_distribution(dataframe: DataFrame) -> dict[str, int]:
    """Count rows in each named congestion class."""
    counts = {
        row["congestion_level"]: int(row["count"])
        for row in dataframe.groupBy("congestion_level").count().collect()
    }
    return {name: counts.get(name, 0) for name in CLASS_NAMES}


def _write_charts(
    methods: list[dict[str, Any]],
    test_metrics: dict[str, Any],
    training_distribution: dict[str, Any],
    thresholds: dict[str, float],
    figures_dir: Path,
) -> None:
    metrics = (
        ("Accuracy", lambda scores: scores["accuracy"]),
        ("Macro F1", lambda scores: scores["macro_f1"]),
        ("Recall for High", lambda scores: scores["recall_by_class"]["High"]),
    )
    colors = ("#9AA5AD", "#E2A53A", "#7B5AA6", "#167D9A")
    figure, axis = plt.subplots(figsize=(11, 6))
    width = 0.8 / len(methods)
    for index, method in enumerate(methods):
        values = [read(method["test"]) for _, read in metrics]
        bars = axis.bar(
            [
                position + (index - (len(methods) - 1) / 2) * width
                for position in range(len(metrics))
            ],
            values,
            width * 0.92,
            label=method["method"],
            color=colors[index % len(colors)],
        )
        axis.bar_label(bars, labels=[f"{value:.1%}" for value in values], fontsize=8)
    axis.set_xticks(range(len(metrics)), labels=[name for name, _ in metrics])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Test score")
    axis.set_title("Congestion Methods on the Same Test Hours")
    axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(
        figures_dir / "congestion_classification_metrics.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)

    matrix = test_metrics["confusion_matrix"]["matrix"]
    labels = test_metrics["confusion_matrix"]["class_order"]
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(labels)), labels=labels)
    axis.set_yticks(range(len(labels)), labels=labels)
    axis.set(
        title="Test Confusion Matrix: Predicted Volume with Thresholds",
        xlabel="Predicted congestion level",
        ylabel="Actual congestion level",
    )
    threshold = max((max(row) for row in matrix), default=0) / 2
    for row_index in range(len(matrix)):
        for column_index in range(len(matrix[row_index])):
            axis.text(
                column_index,
                row_index,
                f"{matrix[row_index][column_index]:,}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[row_index][column_index] > threshold
                    else "black"
                ),
            )
    figure.colorbar(image, ax=axis, label="Number of observations")
    figure.tight_layout()
    figure.savefig(
        figures_dir / "congestion_confusion_matrix.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)

    histogram = training_distribution["histogram"]
    figure, axis = plt.subplots(figsize=(10, 5.5))
    centers = [(item["lower"] + item["upper"]) / 2 for item in histogram]
    widths = [item["upper"] - item["lower"] for item in histogram]
    axis.bar(
        centers,
        [item["count"] for item in histogram],
        width=[width * 0.9 for width in widths],
        color="#167D9A",
    )
    axis.axvline(
        thresholds["low_upper"],
        color="#E07A3F",
        linestyle="--",
        label=f"Low / Moderate: {thresholds['low_upper']:.1f}",
    )
    axis.axvline(
        thresholds["moderate_upper"],
        color="#7B5AA6",
        linestyle="--",
        label=f"Moderate / High: {thresholds['moderate_upper']:.1f}",
    )
    axis.set(
        title="Training Traffic Volume Distribution and Class Thresholds",
        xlabel="Traffic volume (vehicles/hour)",
        ylabel="Training observations",
    )
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(
        figures_dir / "training_traffic_volume_distribution.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)

def write_classification_artifacts(
    thresholds: dict[str, float],
    training_distribution: dict[str, Any],
    split_summary: dict[str, Any],
    class_counts: dict[str, dict[str, int]],
    methods: list[dict[str, Any]],
    results_path: Path,
    results_csv_path: Path,
    report_path: Path,
    figures_dir: Path,
) -> dict[str, Any]:
    """Save the method comparison; the last method is the one the project uses."""
    selected = methods[-1]
    validation_metrics = selected["validation"]
    test_metrics = selected["test"]
    best_on_validation = max(
        methods, key=lambda method: method["validation"]["macro_f1"]
    )["method"]
    figures_dir.mkdir(parents=True, exist_ok=True)
    for path in (results_path, results_csv_path, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    _write_charts(
        methods,
        test_metrics,
        training_distribution,
        thresholds,
        figures_dir,
    )
    document: dict[str, Any] = {
        "model": selected["method"],
        "best_method_on_validation": best_on_validation,
        "methods": methods,
        "thresholds": thresholds,
        "threshold_source": (
            "Approximate one-third and two-thirds quantiles calculated from "
            "chronological training traffic_volume only."
        ),
        "training_traffic_distribution": training_distribution,
        "split_summary": split_summary,
        "class_counts_by_split": class_counts,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "feature_columns": [
            "hour",
            "day_of_week",
            "month",
            "weekend",
            "temp",
            "rain_1h",
            "snow_1h",
            "clouds_all",
            "weather_main",
            "holiday",
            "traffic_volume_lag_1h",
            "traffic_volume_lag_24h",
        ],
        "excluded_from_features": [
            "traffic_volume",
            "date_time",
        ],
        "visualizations": [
            "congestion_classification_metrics.png",
            "congestion_confusion_matrix.png",
            "training_traffic_volume_distribution.png",
        ],
    }
    with results_path.open("w", encoding="utf-8") as file:
        json.dump(document, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")

    with results_csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "method",
                "uses_recent_traffic",
                "split",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "macro_f1",
                *[f"recall_{name.lower()}" for name in CLASS_NAMES],
            ],
        )
        writer.writeheader()
        writer.writerows(
            {
                "method": method["method"],
                "uses_recent_traffic": method["uses_recent_traffic"],
                "split": split,
                **_metric_values(method[split]),
                "macro_f1": method[split]["macro_f1"],
                **{
                    f"recall_{name.lower()}": method[split]["recall_by_class"][name]
                    for name in CLASS_NAMES
                },
            }
            for method in methods
            for split in ("validation", "test")
        )

    matrix = test_metrics["confusion_matrix"]["matrix"]
    labels = test_metrics["confusion_matrix"]["class_order"]
    confusion_table = [
        "| Actual \\ Predicted | " + " | ".join(labels) + " |",
        "|---|" + "---:|" * len(labels),
    ]
    for label, row in zip(labels, matrix):
        confusion_table.append(
            f"| {label} | " + " | ".join(f"{value:,}" for value in row) + " |"
        )

    method_table = [
        "| Method | Uses recent traffic | Validation macro F1 | Test accuracy "
        "| Test macro F1 | Test recall for High |",
        "|---|:---:|---:|---:|---:|---:|",
        *[
            f"| {method['method']} | "
            f"{'Yes' if method['uses_recent_traffic'] else 'No'} | "
            f"{method['validation']['macro_f1']:.4f} | "
            f"{method['test']['accuracy']:.4f} | "
            f"{method['test']['macro_f1']:.4f} | "
            f"{method['test']['recall_by_class']['High']:.4f} |"
            for method in methods
        ],
    ]
    figures_link = relative_figures_path(figures_dir, report_path)
    report_lines = [
        "# Traffic Congestion Report",
        "",
        "## Thresholds and traffic-volume distribution",
        "",
        f"Thresholds were computed from {training_distribution['training_row_count']:,} "
        "chronological training rows only. The approximate 33rd percentile is "
        f"{thresholds['low_upper']:.1f} vehicles/hour; the approximate 67th percentile "
        f"is {thresholds['moderate_upper']:.1f} vehicles/hour.",
        "",
        f"The training distribution ranged from {training_distribution['minimum']:,} "
        f"to {training_distribution['maximum']:,} vehicles/hour, with mean "
        f"{training_distribution['mean']:.1f} and approximate median "
        f"{training_distribution['approximate_median']:.1f}.",
        "",
        f"- **Low:** traffic volume <= {thresholds['low_upper']:.1f}",
        f"- **Moderate:** traffic volume > {thresholds['low_upper']:.1f} and <= "
        f"{thresholds['moderate_upper']:.1f}",
        f"- **High:** traffic volume > {thresholds['moderate_upper']:.1f}",
        "",
        "These cutoffs are data-driven training terciles rather than arbitrary "
        "fixed numbers. They aim to give reasonably represented "
        "classes while avoiding any information from validation/test labels. "
        "They express relative congestion within this dataset, not measured road "
        "capacity; operational deployment should recalibrate them with traffic "
        "engineering standards.",
        "",
        f"![Training traffic volume distribution]({figures_link}/training_traffic_volume_distribution.png)",
        "",
        "The histogram is aggregated by Spark from training rows only. Dashed "
        "lines show the approximate quantile boundaries used for the labels.",
        "",
        "## Chronological splits and class balance",
        "",
        *[
            f"- **{split.title()}:** {details['row_count']:,} rows, "
            f"{details['start']} through {details['end']}; class counts "
            f"{class_counts[split]}"
            for split, details in (
                ("train", split_summary["train"]),
                ("validation", split_summary["validation"]),
                ("test", split_summary["test"]),
            )
        ],
        "",
        "Thresholds are derived on training rows and then kept fixed for all "
        "partitions. Numeric imputers, StringIndexers, OneHotEncoders, and all "
        "models are fitted on training rows only. VectorAssembler combines "
        "the prepared features without learning from validation or test rows.",
        "",
        "## Method comparison",
        "",
        f"**The project uses: {selected['method']}.** The regression model "
        "predicts the volume, then the thresholds above give the level. "
        f"The best macro F1 on validation belongs to: {best_on_validation}.",
        "",
        *method_table,
        "",
        "All methods are scored on identical rows. Compare methods that use the "
        "same information: recent traffic means the volumes observed one and 24 "
        "hours earlier, which are only known for one-hour-ahead prediction. The "
        "classifiers with and without it show how much that information adds.",
        "",
        f"![Method comparison]({figures_link}/congestion_classification_metrics.png)",
        "",
        "## Detailed results of the method used",
        "",
        f"- **Accuracy:** {test_metrics['accuracy']:.4f}",
        f"- **Weighted precision:** {test_metrics['precision']:.4f}",
        f"- **Weighted recall:** {test_metrics['recall']:.4f}",
        f"- **Weighted F1-score:** {test_metrics['f1']:.4f}",
        "",
        "The confusion matrix rows are actual classes and columns are predicted "
        "classes. Off-diagonal counts show which congestion levels are confused.",
        "",
        *confusion_table,
        "",
        f"![Test confusion matrix]({figures_link}/congestion_confusion_matrix.png)",
        "",
        "The heatmap makes correct classifications (the diagonal) and the types "
        "of errors visible by class.",
        "",
        "## Limits",
        "",
        "- The levels are ranges of volume. The dataset has no speed or road "
        "capacity, so a real jam, where few cars pass, can look like low traffic.",
        "- Tercile thresholds make about one third of training hours High. This is "
        "relative to this road, not an official standard.",
        "- `traffic_volume` for the hour being predicted is never an input, because "
        "the level is computed from it.",
        "",
    ]
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    LOGGER.info("Congestion report written to %s.", report_path)
    LOGGER.info("Congestion metrics written to %s.", results_path)
    return document


def _metric_values(metrics: dict[str, Any]) -> dict[str, float]:
    return {name: float(metrics[name]) for name in METRIC_NAMES}
