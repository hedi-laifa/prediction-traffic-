"""Run Spark Structured Streaming inference for incoming traffic JSON files."""

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config.settings import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    load_config,
    resolve_dataset_path,
)
from streaming.streaming_processor import (  # noqa: E402
    load_stream_resources,
    start_traffic_stream,
)
from utils.logger import configure_logging  # noqa: E402
from utils.spark_session import create_spark_session  # noqa: E402


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score simulated traffic JSON arrivals with the saved Spark MLlib model."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration (default: config/config.yaml).",
    )
    parser.add_argument(
        "--input",
        help="Optional JSON input directory; overrides the configured path.",
    )
    parser.add_argument(
        "--output",
        help="Optional prediction output directory; overrides the configured path.",
    )
    parser.add_argument(
        "--checkpoint",
        help="Optional checkpoint directory; overrides the configured path.",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    spark = None
    query = None
    try:
        config = load_config(args.config)
        input_path = resolve_dataset_path(args.input or config.streaming.input_path)
        output_path = resolve_dataset_path(args.output or config.streaming.output_path)
        checkpoint_path = resolve_dataset_path(
            args.checkpoint or config.streaming.checkpoint_path
        )
        settings = replace(
            config.streaming,
            input_path=str(input_path),
            output_path=str(output_path),
            checkpoint_path=str(checkpoint_path),
            history_path=str(resolve_dataset_path(config.streaming.history_path)),
        )
        regression_model_path = resolve_dataset_path(config.modeling.model_path)
        thresholds_path = resolve_dataset_path(
            config.classification.metadata_path
        )
        regression_model, thresholds = load_stream_resources(
            regression_model_path,
            thresholds_path,
        )
        spark = create_spark_session(config.spark)
        query = start_traffic_stream(
            spark=spark,
            settings=settings,
            timestamp_format=config.dataset.timestamp_format,
            regression_model=regression_model,
            thresholds=thresholds,
        )
        LOGGER.info(
            "Structured Streaming is running. Stop gracefully with Ctrl+C."
        )
        query.awaitTermination()
    except KeyboardInterrupt:
        LOGGER.info("Shutdown requested; stopping the streaming query.")
    except Exception:
        LOGGER.exception("Structured Streaming application failed.")
        raise SystemExit(1)
    finally:
        try:
            if query is not None and query.isActive:
                query.stop()
        finally:
            if spark is not None:
                LOGGER.info("Stopping Spark session.")
                spark.stop()


if __name__ == "__main__":
    main()
