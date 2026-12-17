"""Compare congestion methods, then save the thresholds and the results."""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models.classification_evaluation import (  # noqa: E402
    class_distribution,
    evaluate_classifier,
    write_classification_artifacts,
)
from models.classification_training import (  # noqa: E402
    fit_congestion_classifier,
)
from config.settings import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    load_config,
    resolve_dataset_path,
)
from data.congestion_features import (  # noqa: E402
    CLASS_NAMES,
    add_congestion_target,
    derive_training_thresholds,
    congestion_label,
)
from data.feature_engineering import (  # noqa: E402
    NUMERIC_FEATURE_COLUMNS,
    prepare_model_inputs,
)
from data.historical_features import (  # noqa: E402
    add_historical_traffic_features,
)
from models.baselines import (  # noqa: E402
    USUAL_LEVEL,
    fit_usual_levels,
    predict_usual_level,
)
from models.prediction import load_saved_model  # noqa: E402
from models.traffic_prediction import chronological_split  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402
from utils.logger import configure_logging  # noqa: E402
from utils.spark_session import create_spark_session  # noqa: E402


LOGGER = logging.getLogger(__name__)
VOLUME_METHOD = "Predicted volume with thresholds"
CLASSIFIER_METHOD = "Random Forest: calendar and weather"
CLASSIFIER_LAGS_METHOD = "Random Forest: with recent traffic"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare congestion methods using the saved regression model."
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


def _validate_artifact_paths(input_path: Path, outputs: list[Path]) -> None:
    resolved = [path.resolve() for path in outputs]
    for output_path in resolved:
        if (
            input_path == output_path
            or input_path in output_path.parents
            or output_path in input_path.parents
        ):
            raise ValueError(f"Classification output overlaps input: {output_path}")
    for index, first in enumerate(resolved):
        for second in resolved[index + 1 :]:
            if first == second or first in second.parents or second in first.parents:
                raise ValueError(f"Classification outputs overlap: {first}, {second}")


def main() -> None:
    configure_logging()
    args = parse_args()
    spark = None
    source_df = None
    feature_df = None
    splits = None
    labeled_splits: dict[str, Any] = {}

    try:
        config = load_config(args.config)
        settings = config.classification
        input_path = resolve_dataset_path(args.input or settings.input_path)
        metadata_path = resolve_dataset_path(settings.metadata_path)
        results_path = resolve_dataset_path(settings.results_path)
        results_csv_path = resolve_dataset_path(settings.results_csv_path)
        report_path = resolve_dataset_path(settings.report_path)
        figures_path = resolve_dataset_path(settings.figures_path)
        regression_path = resolve_dataset_path(config.modeling.model_path)
        if (settings.train_fraction, settings.validation_fraction) != (
            config.modeling.train_fraction,
            config.modeling.validation_fraction,
        ):
            raise ValueError(
                "modeling and classification split fractions must match; otherwise "
                "the regression model could have trained on congestion test rows."
            )
        _validate_artifact_paths(
            input_path,
            [
                metadata_path,
                results_path,
                results_csv_path,
                report_path,
                figures_path,
            ],
        )
        if not input_path.exists():
            raise FileNotFoundError(f"Cleaned dataset not found: {input_path}")

        spark = create_spark_session(config.spark)
        source_df = spark.read.parquet(str(input_path)).cache()
        regression_model = load_saved_model(regression_path)
        feature_df = prepare_model_inputs(
            add_historical_traffic_features(source_df)
        ).cache()
        splits = chronological_split(
            feature_df,
            train_fraction=settings.train_fraction,
            validation_fraction=settings.validation_fraction,
        )

        thresholds, training_distribution = derive_training_thresholds(
            splits.train
        )
        labeled_splits = {
            "train": add_congestion_target(splits.train, thresholds).cache(),
            "validation": add_congestion_target(
                splits.validation, thresholds
            ).cache(),
            "test": add_congestion_target(splits.test, thresholds).cache(),
        }
        train_counts = class_distribution(labeled_splits["train"])
        if any(train_counts[name] == 0 for name in CLASS_NAMES):
            raise ValueError(
                "Training-derived thresholds did not produce all three classes: "
                f"{train_counts}"
            )
        class_counts = {
            split_name: class_distribution(dataframe)
            for split_name, dataframe in labeled_splits.items()
        }
        LOGGER.info(
            "Training-only traffic thresholds: Low <= %.2f, Moderate <= %.2f.",
            thresholds.low_upper,
            thresholds.moderate_upper,
        )

        classifier_model = fit_congestion_classifier(
            labeled_splits["train"],
            random_seed=settings.random_seed,
        )
        classifier_with_lags = fit_congestion_classifier(
            labeled_splits["train"],
            random_seed=settings.random_seed,
            numeric_features=NUMERIC_FEATURE_COLUMNS,
        )
        usual_levels = fit_usual_levels(labeled_splits["train"]).cache()

        def level_from_volume(dataframe: Any) -> Any:
            return regression_model.transform(dataframe).withColumn(
                "prediction", congestion_label(F.col("prediction"), thresholds)
            )

        # The last method is the one used by streaming and the dashboard.
        methods = []
        for name, uses_recent_traffic, predict in (
            (
                USUAL_LEVEL,
                False,
                lambda data: predict_usual_level(data, usual_levels),
            ),
            (CLASSIFIER_METHOD, False, classifier_model.transform),
            (CLASSIFIER_LAGS_METHOD, True, classifier_with_lags.transform),
            (VOLUME_METHOD, True, level_from_volume),
        ):
            methods.append(
                {
                    "method": name,
                    "uses_recent_traffic": uses_recent_traffic,
                    **{
                        split: evaluate_classifier(predict(labeled_splits[split]))
                        for split in ("validation", "test")
                    },
                }
            )

        thresholds_data = {
            "low_upper": thresholds.low_upper,
            "moderate_upper": thresholds.moderate_upper,
        }
        results = write_classification_artifacts(
            thresholds=thresholds_data,
            training_distribution=training_distribution,
            split_summary=splits.summary,
            class_counts=class_counts,
            methods=methods,
            results_path=results_path,
            results_csv_path=results_csv_path,
            report_path=report_path,
            figures_dir=figures_path,
        )

        metadata = {
            "method": VOLUME_METHOD,
            "regression_model_path": config.modeling.model_path,
            "thresholds": thresholds_data,
            "training_traffic_distribution": training_distribution,
            "split_summary": splits.summary,
            "class_to_index": {"Low": 0, "Moderate": 1, "High": 2},
            "threshold_source": "Chronological training partition only",
            "random_seed": settings.random_seed,
            "random_forest": {"num_trees": 100, "max_depth": 10},
            "feature_columns": results["feature_columns"],
            "excluded_from_features": results["excluded_from_features"],
        }
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, ensure_ascii=False)
            file.write("\n")

        print(
            "Training-only thresholds: "
            f"Low <= {thresholds.low_upper:.1f}, "
            f"Moderate <= {thresholds.moderate_upper:.1f}, "
            "High above the moderate threshold"
        )
        for method in methods:
            print(
                f"{method['method']}: "
                f"validation macro F1={method['validation']['macro_f1']:.4f}, "
                f"test accuracy={method['test']['accuracy']:.4f}, "
                f"test macro F1={method['test']['macro_f1']:.4f}, "
                f"High recall={method['test']['recall_by_class']['High']:.4f}"
            )
        print(f"Report saved to: {report_path}")
    except Exception:
        LOGGER.exception("Congestion classification pipeline failed.")
        raise SystemExit(1)
    finally:
        for dataframe in labeled_splits.values():
            dataframe.unpersist()
        if splits is not None:
            splits.train.unpersist()
            splits.validation.unpersist()
            splits.test.unpersist()
        if feature_df is not None:
            feature_df.unpersist()
        if source_df is not None:
            source_df.unpersist()
        if spark is not None:
            LOGGER.info("Stopping Spark session.")
            spark.stop()


if __name__ == "__main__":
    main()
