"""Spark regression metrics, result tables, and model evaluation visuals."""

import csv
import json
import logging
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


from models.baselines import BASELINE_EXPLANATIONS, HOUR_WEEKDAY_AVERAGE
from utils.report_links import relative_figures_path


LOGGER = logging.getLogger(__name__)
METRICS = ("mae", "rmse", "r2")
MODEL_EXPLANATIONS = {
    "LinearRegression": (
        "Fits a weighted straight-line relationship between the assembled "
        "features and traffic volume. It is simple and interpretable."
    ),
    "RandomForestRegressor": (
        "Averages many decision trees trained on different feature/data samples. "
        "It can model non-linear patterns while reducing the instability of a "
        "single tree."
    ),
    "GBTRegressor": (
        "Builds decision trees sequentially, with each new tree focusing on "
        "errors from earlier trees. It can model complex patterns but may take "
        "longer to train."
    ),
    **BASELINE_EXPLANATIONS,
}


def evaluate_regression(predictions: DataFrame) -> dict[str, float]:
    """Calculate MAE, RMSE, and R-squared with Spark MLlib evaluators."""
    metrics: dict[str, float] = {}
    for metric in METRICS:
        value = float(
            RegressionEvaluator(
                labelCol="traffic_volume",
                predictionCol="prediction",
                metricName=metric,
            ).evaluate(predictions)
        )
        if not math.isfinite(value):
            raise ValueError(
                f"Spark produced a non-finite {metric.upper()} metric: {value}"
            )
        metrics[metric] = value
    return metrics


def _write_metric_chart(
    results: list[dict[str, Any]],
    figures_dir: Path,
) -> None:
    metrics = (("mae", "MAE (vehicles/hour)"), ("rmse", "RMSE (vehicles/hour)"), ("r2", "R²"))
    names = [row["model"].replace("Baseline: ", "Baseline:\n") for row in results]
    figure, axes = plt.subplots(1, 3, figsize=(15, 6.5), sharey=True)
    positions = list(range(len(results)))
    height = 0.38
    for axis, (metric, title) in zip(axes, metrics):
        for offset, split, color in (
            (-height / 2, "validation", "#167D9A"),
            (height / 2, "test", "#E07A3F"),
        ):
            values = [row[f"{split}_{metric}"] for row in results]
            bars = axis.barh(
                [position + offset for position in positions],
                values,
                height,
                label=split.title(),
                color=color,
            )
            axis.bar_label(
                bars,
                fmt="%.3f" if metric == "r2" else "%.0f",
                padding=3,
                fontsize=8,
            )
        axis.margins(x=0.14)
        axis.set_title(
            f"{title}\n({'higher' if metric == 'r2' else 'lower'} is better)"
        )
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
    axes[0].set_yticks(positions, labels=names)
    axes[0].invert_yaxis()
    axes[2].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
    figure.suptitle("Regression Models Compared with Simple Baselines", fontsize=16)
    figure.tight_layout()
    figure.savefig(
        figures_dir / "model_metrics_comparison.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)


def _write_prediction_charts(
    test_predictions: DataFrame,
    figures_dir: Path,
    random_seed: int,
    max_scatter_points: int = 2000,
) -> int:
    sample_fraction = min(1.0, max_scatter_points / max(test_predictions.count(), 1))
    sample_rows = (
        test_predictions.select("traffic_volume", "prediction")
        .sample(withReplacement=False, fraction=sample_fraction, seed=random_seed)
        .limit(max_scatter_points)
        .collect()
    )
    if not sample_rows:
        sample_rows = (
            test_predictions.select("traffic_volume", "prediction")
            .limit(max_scatter_points)
            .collect()
        )
    if not sample_rows:
        raise ValueError("No test predictions are available for visualization.")

    actual = [float(row["traffic_volume"]) for row in sample_rows]
    predicted = [float(row["prediction"]) for row in sample_rows]
    minimum = min(min(actual), min(predicted))
    maximum = max(max(actual), max(predicted))

    figure, axis = plt.subplots(figsize=(7.5, 7))
    axis.scatter(actual, predicted, alpha=0.35, s=18, color="#167D9A")
    axis.plot([minimum, maximum], [minimum, maximum], "--", color="#E07A3F")
    axis.set(
        title="Test Set: Actual vs Predicted Traffic",
        xlabel="Actual traffic volume (vehicles/hour)",
        ylabel="Predicted traffic volume (vehicles/hour)",
    )
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        figures_dir / "test_actual_vs_predicted.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)

    weekly_rows = (
        test_predictions.groupBy(
            F.date_trunc("week", "date_time").alias("week_start")
        )
        .agg(
            F.avg("traffic_volume").alias("actual_average"),
            F.avg("prediction").alias("predicted_average"),
        )
        .orderBy("week_start")
        .collect()
    )
    if weekly_rows:
        week_dates = [row["week_start"] for row in weekly_rows]
        actual_weekly = [float(row["actual_average"]) for row in weekly_rows]
        predicted_weekly = [float(row["predicted_average"]) for row in weekly_rows]
        figure, axis = plt.subplots(figsize=(11, 5.5))
        axis.plot(week_dates, actual_weekly, label="Actual", color="#167D9A")
        axis.plot(
            week_dates,
            predicted_weekly,
            label="Predicted",
            color="#E07A3F",
        )
        axis.set(
            title="Test Set: Weekly Actual vs Predicted Traffic",
            xlabel="Week",
            ylabel="Average traffic volume (vehicles/hour)",
        )
        axis.legend(frameon=False)
        axis.grid(alpha=0.25)
        figure.autofmt_xdate()
        figure.tight_layout()
        figure.savefig(
            figures_dir / "test_weekly_actual_vs_predicted.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(figure)
    return len(sample_rows)


def write_evaluation_artifacts(
    results: list[dict[str, Any]],
    best_model_name: str,
    split_summary: dict[str, Any],
    best_test_predictions: DataFrame,
    results_path: Path,
    metrics_path: Path,
    report_path: Path,
    figures_dir: Path,
    random_seed: int,
    feature_importance: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Save model comparison tables, evaluation plots, and a Markdown report."""
    if not results:
        raise ValueError("No model evaluation results were supplied.")
    if best_model_name not in {row["model"] for row in results}:
        raise ValueError(f"Selected model is missing from results: {best_model_name}")
    output_paths = [results_path.resolve(), metrics_path.resolve(), report_path.resolve()]
    if len(set(output_paths)) != len(output_paths):
        raise ValueError("Results CSV, metrics JSON, and report must use distinct paths.")

    figures_dir.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    _write_metric_chart(results, figures_dir)
    prediction_sample_size = _write_prediction_charts(
        best_test_predictions, figures_dir, random_seed
    )

    csv_fields = [
        "model",
        "kind",
        "validation_mae",
        "validation_rmse",
        "validation_r2",
        "test_mae",
        "test_rmse",
        "test_r2",
        "selected",
    ]
    with results_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(results)

    best_result = next(row for row in results if row["model"] == best_model_name)
    baseline = next(
        (row for row in results if row["model"] == HOUR_WEEKDAY_AVERAGE), None
    )
    figures_link = relative_figures_path(figures_dir, report_path)
    metrics_document = {
        "selection_protocol": (
            "Select by lowest chronological validation RMSE; tie-break by validation "
            "MAE. Test metrics are reported after selection and are not used to select."
        ),
        "best_model": best_model_name,
        "best_model_validation_metrics": {
            metric: best_result[f"validation_{metric}"] for metric in METRICS
        },
        "best_model_test_metrics": {
            metric: best_result[f"test_{metric}"] for metric in METRICS
        },
        "split_summary": split_summary,
        "feature_importance": feature_importance or {},
        "results": results,
        "prediction_scatter_sample_size": prediction_sample_size,
        "visualizations": [
            "model_metrics_comparison.png",
            "test_actual_vs_predicted.png",
            "test_weekly_actual_vs_predicted.png",
        ],
    }
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics_document, file, indent=2, allow_nan=False)
        file.write("\n")

    table_lines = [
        "| Model | Validation MAE | Validation RMSE | Validation R² | Test MAE | Test RMSE | Test R² | Selected |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in results:
        selected = "Yes" if row["selected"] else "No"
        table_lines.append(
            f"| {row['model']} | {row['validation_mae']:.2f} | "
            f"{row['validation_rmse']:.2f} | {row['validation_r2']:.4f} | "
            f"{row['test_mae']:.2f} | {row['test_rmse']:.2f} | "
            f"{row['test_r2']:.4f} | {selected} |"
        )

    model_explanations = [
        f"- **{row['model']}:** {MODEL_EXPLANATIONS[row['model']]}"
        for row in results
    ]
    split_lines = [
        f"- **{name.title()}:** {details['row_count']:,} rows, "
        f"{details['start']} through {details['end']}"
        for name, details in (
            ("train", split_summary["train"]),
            ("validation", split_summary["validation"]),
            ("test", split_summary["test"]),
        )
    ]
    report_lines = [
        "# Traffic Volume Model Evaluation",
        "",
        "## Chronological data splits",
        "",
        *split_lines,
        "",
        "Rows sharing a timestamp remain in the same partition. The chronological "
        "test set is held out from model and preprocessing fitting.",
        "",
        "## Baselines, models, and selection",
        "",
        *model_explanations,
        "",
        f"**Selected model: {best_model_name}.** It had the lowest validation RMSE "
        f"of the trained models ({_best_result_value(best_result, 'validation_rmse'):.2f} vehicles/hour)"
        + (
            f"; validation MAE {_best_result_value(best_result, 'validation_mae'):.2f} "
            "was used as the tie-breaker."
        ),
        "",
        "The model is selected on validation RMSE rather than test performance so "
        "the test set remains an unbiased final evaluation. Lower MAE and RMSE mean "
        "smaller prediction errors; higher R² means more observed variation is "
        "explained by the model.",
        "",
        "## Results comparison",
        "",
        *table_lines,
        "",
        f"On the untouched chronological test set, {best_model_name} achieved "
        f"MAE {_best_result_value(best_result, 'test_mae'):.2f}, RMSE "
        f"{_best_result_value(best_result, 'test_rmse'):.2f}, and R² "
        f"{_best_result_value(best_result, 'test_r2'):.4f}.",
        "",
        *_baseline_lines(best_result, baseline),
        *_importance_lines(feature_importance or {}),
        "## Evaluation visualizations",
        "",
        f"![Model metric comparison]({figures_link}/model_metrics_comparison.png)",
        "",
        "Validation and test metrics are displayed side by side for each model.",
        "",
        f"![Actual versus predicted]({figures_link}/test_actual_vs_predicted.png)",
        "",
        f"Actual versus predicted values for a deterministic random sample of "
        f"{prediction_sample_size:,} selected-model test rows. Points nearer the "
        "diagonal indicate more accurate predictions.",
        "",
        f"![Weekly test predictions]({figures_link}/test_weekly_actual_vs_predicted.png)",
        "",
        "Spark-aggregated weekly actual and predicted averages on the test period "
        "show whether the model follows the broad temporal pattern.",
        "",
        "## Leakage controls",
        "",
        "- `traffic_volume` is the label only and is never included in the feature vector.",
        "- The split is chronological; no random split is used.",
        "- Numeric median imputers, categorical StringIndexers, OneHotEncoders, and "
        "regressors are fitted on training rows only inside each Spark ML Pipeline.",
        "- Validation is used for model selection. Test rows are evaluated only after "
        "the winner is selected.",
        "- `date_time` is used for ordering and evaluation charts, not assembled as a "
        "prediction feature.",
        "",
        "Detailed metrics are available in the JSON file and CSV results table.",
        "",
    ]
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    LOGGER.info("Model evaluation report saved to %s.", report_path)
    return metrics_document


def _importance_lines(feature_importance: dict[str, float]) -> list[str]:
    if not feature_importance:
        return []
    return [
        "## What the selected model relies on",
        "",
        "| Input | Importance |",
        "|---|---:|",
        *[
            f"| {name} | {value:.1%} |"
            for name, value in feature_importance.items()
        ],
        "",
        "Importance is the share of error reduction inside the trees. It does not "
        "prove that an input causes traffic.",
        "",
    ]


def _baseline_lines(
    best_result: dict[str, Any],
    baseline: dict[str, Any] | None,
) -> list[str]:
    """State how much the selected model improves on the simplest rule."""
    if baseline is None:
        return []
    model_mae = _best_result_value(best_result, "test_mae")
    baseline_mae = _best_result_value(baseline, "test_mae")
    change = (baseline_mae - model_mae) / baseline_mae * 100
    return [
        f"The hour-and-weekday average has a test MAE of {baseline_mae:.2f}. The "
        f"selected model's error is {abs(change):.1f}% "
        f"{'lower' if change >= 0 else 'higher'}. Models and baselines are scored "
        "on identical rows.",
        "",
        "The model uses traffic observed one hour earlier, so this result applies "
        "to one-hour-ahead prediction only.",
        "",
    ]


def _best_result_value(result: dict[str, Any], key: str) -> float:
    return float(result[key])
