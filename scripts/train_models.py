"""Train, compare, and persist chronological Spark MLlib traffic models."""

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config.settings import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    load_config,
    resolve_dataset_path,
)
from data.feature_engineering import prepare_model_inputs  # noqa: E402
from data.historical_features import (  # noqa: E402
    add_historical_traffic_features,
)
from models.baselines import (  # noqa: E402
    fit_hourly_profile,
    predict_volume_baselines,
)
from models.evaluation import (  # noqa: E402
    evaluate_regression,
    write_evaluation_artifacts,
)
from models.traffic_prediction import (  # noqa: E402
    DataSplits,
    ModelCandidate,
    chronological_split,
    feature_importance_by_source,
    fit_candidates,
    select_best_candidate,
)
from utils.logger import configure_logging  # noqa: E402
from utils.spark_session import create_spark_session  # noqa: E402


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate chronological Spark MLlib regressors."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration (default: config/config.yaml).",
    )
    parser.add_argument(
        "--input",
        help="Optional cleaned Parquet path; overrides the configured input.",
    )
    return parser.parse_args()


def _validate_artifact_paths(
    input_path: Path,
    output_paths: list[Path],
) -> None:
    resolved_paths = [path.resolve() for path in output_paths]
    for output_path in resolved_paths:
        if (
            input_path == output_path
            or input_path in output_path.parents
            or output_path in input_path.parents
        ):
            raise ValueError(
                f"Training output path must not overlap the input: {output_path}"
            )
    for index, first in enumerate(resolved_paths):
        for second in resolved_paths[index + 1 :]:
            if first == second or first in second.parents or second in first.parents:
                raise ValueError(
                    f"Training artifact paths overlap: {first} and {second}"
                )


def _result_rows(
    candidates: list[ModelCandidate],
    test_metrics: dict[str, dict[str, float]],
    selected_name: str,
) -> list[dict[str, Any]]:
    rows = []
    for candidate in candidates:
        row: dict[str, Any] = {"model": candidate.name, "kind": "model"}
        row.update(
            {
                f"validation_{metric}": candidate.validation_metrics[metric]
                for metric in ("mae", "rmse", "r2")
            }
        )
        row.update(
            {
                f"test_{metric}": test_metrics[candidate.name][metric]
                for metric in ("mae", "rmse", "r2")
            }
        )
        row["selected"] = candidate.name == selected_name
        rows.append(row)
    return rows


def _baseline_rows(
    splits: DataSplits,
    history: Any,
) -> list[dict[str, Any]]:
    """Score rules learned from training rows on validation and test rows."""
    profile = fit_hourly_profile(splits.train)
    rows: dict[str, dict[str, Any]] = {}
    for split_name, dataframe in (
        ("validation", splits.validation),
        ("test", splits.test),
    ):
        expected_rows = dataframe.count()
        predictions = predict_volume_baselines(dataframe, profile, history)
        for name, scored in predictions.items():
            if scored.count() != expected_rows:
                raise RuntimeError(f"{name} changed the number of scored rows.")
            row = rows.setdefault(
                name, {"model": name, "kind": "baseline", "selected": False}
            )
            for metric, value in evaluate_regression(scored).items():
                row[f"{split_name}_{metric}"] = value
    return list(rows.values())


def main() -> None:
    configure_logging()
    args = parse_args()
    spark = None
    source_df = None
    lagged_df = None
    model_df = None
    splits: DataSplits | None = None
    best_test_predictions = None

    try:
        config = load_config(args.config)
        input_path = resolve_dataset_path(args.input or config.modeling.input_path)
        model_path = resolve_dataset_path(config.modeling.model_path)
        results_path = resolve_dataset_path(config.modeling.results_path)
        metrics_path = resolve_dataset_path(config.modeling.metrics_path)
        report_path = resolve_dataset_path(config.modeling.report_path)
        figures_path = resolve_dataset_path(config.modeling.figures_path)
        _validate_artifact_paths(
            input_path,
            [model_path, results_path, metrics_path, report_path, figures_path],
        )
        if not input_path.exists():
            raise FileNotFoundError(f"Cleaned dataset not found: {input_path}")

        spark = create_spark_session(config.spark)
        source_df = spark.read.parquet(str(input_path)).cache()
        lagged_df = add_historical_traffic_features(source_df).cache()
        model_df = prepare_model_inputs(lagged_df).cache()
        splits = chronological_split(
            model_df,
            train_fraction=config.modeling.train_fraction,
            validation_fraction=config.modeling.validation_fraction,
        )

        candidates = fit_candidates(
            splits.train,
            splits.validation,
            random_seed=config.modeling.random_seed,
        )
        best_candidate = select_best_candidate(candidates)
        LOGGER.info(
            "Selected %s using validation RMSE %.3f.",
            best_candidate.name,
            best_candidate.validation_metrics["rmse"],
        )

        test_metrics: dict[str, dict[str, float]] = {}
        for candidate in candidates:
            predictions = candidate.model.transform(splits.test).cache()
            test_metrics[candidate.name] = evaluate_regression(predictions)
            if candidate.name == best_candidate.name:
                best_test_predictions = predictions
            else:
                predictions.unpersist()

        result_rows = _baseline_rows(splits, source_df) + _result_rows(
            candidates,
            test_metrics,
            best_candidate.name,
        )
        if best_test_predictions is None:
            raise RuntimeError("Selected model did not produce test predictions.")

        write_evaluation_artifacts(
            results=result_rows,
            best_model_name=best_candidate.name,
            split_summary=splits.summary,
            best_test_predictions=best_test_predictions,
            results_path=results_path,
            metrics_path=metrics_path,
            report_path=report_path,
            figures_dir=figures_path,
            random_seed=config.modeling.random_seed,
            feature_importance=feature_importance_by_source(
                best_candidate.model, splits.train
            ),
        )

        model_path.parent.mkdir(parents=True, exist_ok=True)
        best_candidate.model.write().overwrite().save(str(model_path))
        LOGGER.info("Selected Spark PipelineModel saved to %s.", model_path)

        print("Model comparison:")
        for row in result_rows:
            print(
                f"{row['model']}: "
                f"validation RMSE={row['validation_rmse']:.2f}, "
                f"test RMSE={row['test_rmse']:.2f}, "
                f"test MAE={row['test_mae']:.2f}, "
                f"test R2={row['test_r2']:.4f}"
            )
        print(f"Selected model: {best_candidate.name}")
        print(f"Model saved to: {model_path}")
        print(
            "Evaluation report: "
            f"{resolve_dataset_path(config.modeling.report_path)}"
        )
        LOGGER.info(
            "Evaluation metrics written to %s.",
            resolve_dataset_path(config.modeling.metrics_path),
        )
    except Exception:
        LOGGER.exception("Model training and evaluation failed.")
        raise SystemExit(1)
    finally:
        if best_test_predictions is not None:
            best_test_predictions.unpersist()
        if splits is not None:
            splits.train.unpersist()
            splits.validation.unpersist()
            splits.test.unpersist()
        if model_df is not None:
            model_df.unpersist()
        if lagged_df is not None:
            lagged_df.unpersist()
        if source_df is not None:
            source_df.unpersist()
        if spark is not None:
            LOGGER.info("Stopping Spark session.")
            spark.stop()


if __name__ == "__main__":
    main()
