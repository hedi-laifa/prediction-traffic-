"""Predict congestion levels from predicted volume for Parquet input."""

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config.settings import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    load_config,
    resolve_dataset_path,
)
from data.congestion_features import load_congestion_thresholds  # noqa: E402
from models.congestion_detection import predict_congestion  # noqa: E402
from models.prediction import load_saved_model  # noqa: E402
from utils.logger import configure_logging  # noqa: E402
from utils.spark_session import create_spark_session  # noqa: E402


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify traffic observations as Low, Moderate, or High."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration (default: config/config.yaml).",
    )
    parser.add_argument(
        "--input",
        help="Optional Parquet feature dataset; overrides the configured input.",
    )
    parser.add_argument(
        "--output",
        help="Optional prediction Parquet path; overrides the configured output.",
    )
    parser.add_argument(
        "--model",
        help="Optional regression PipelineModel directory; overrides the config.",
    )
    parser.add_argument(
        "--history",
        help="Optional Parquet with observed traffic, for input without labels.",
    )
    return parser.parse_args()


def _paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def main() -> None:
    configure_logging()
    args = parse_args()
    spark = None
    source_df = None

    try:
        config = load_config(args.config)
        settings = config.classification
        input_path = resolve_dataset_path(args.input or settings.input_path)
        output_path = resolve_dataset_path(
            args.output or settings.predictions_path
        )
        model_path = resolve_dataset_path(args.model or config.modeling.model_path)
        if _paths_overlap(input_path, output_path) or _paths_overlap(
            model_path, output_path
        ):
            raise ValueError(
                "Prediction output path must not overlap input or saved model."
            )
        if not input_path.exists():
            raise FileNotFoundError(f"Prediction input not found: {input_path}")

        spark = create_spark_session(config.spark)
        thresholds_path = resolve_dataset_path(settings.metadata_path)
        thresholds = load_congestion_thresholds(thresholds_path)
        if thresholds is None:
            raise FileNotFoundError(
                f"Saved congestion thresholds not found: {thresholds_path}"
            )
        model = load_saved_model(model_path)
        source_df = spark.read.parquet(str(input_path))
        history_df = (
            spark.read.parquet(str(resolve_dataset_path(args.history)))
            if args.history
            else None
        )
        predictions = predict_congestion(
            model, source_df, thresholds, history_df
        )
        output_columns = [
            column
            for column in (
                "date_time",
                "traffic_volume",
                "predicted_traffic_volume",
                "predicted_congestion_level",
            )
            if column in predictions.columns
        ]
        if "predicted_congestion_level" not in output_columns:
            raise ValueError("No predicted congestion level was produced.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        predictions.select(*output_columns).write.mode("overwrite").parquet(
            str(output_path)
        )
        LOGGER.info("Congestion predictions written to %s.", output_path)
        print(f"Congestion predictions saved to: {output_path}")
    except Exception:
        LOGGER.exception("Congestion prediction failed.")
        raise SystemExit(1)
    finally:
        if source_df is not None:
            source_df.unpersist()
        if spark is not None:
            LOGGER.info("Stopping Spark session.")
            spark.stop()


if __name__ == "__main__":
    main()
