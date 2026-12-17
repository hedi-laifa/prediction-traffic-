"""Evaluate the streaming output and save the results under reports/streaming."""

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
from streaming.stream_evaluation import (  # noqa: E402
    evaluate_stream,
    load_stream_output,
    write_stream_artifacts,
)
from streaming.streaming_processor import load_stream_resources  # noqa: E402
from utils.logger import configure_logging  # noqa: E402
from utils.spark_session import create_spark_session  # noqa: E402


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration (default: config/config.yaml).",
    )
    parser.add_argument(
        "--stream-output",
        help="Optional prediction directory; overrides the configured path.",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    spark = None
    try:
        config = load_config(args.config)
        spark = create_spark_session(config.spark)
        model, thresholds = load_stream_resources(
            resolve_dataset_path(config.modeling.model_path),
            resolve_dataset_path(config.classification.metadata_path),
        )
        stream = load_stream_output(
            spark,
            resolve_dataset_path(args.stream_output or config.streaming.output_path),
        ).cache()
        cleaned = spark.read.parquet(
            str(resolve_dataset_path(config.streaming.history_path))
        )
        results = evaluate_stream(stream, cleaned, model, thresholds)
        report_path = write_stream_artifacts(
            stream,
            results,
            resolve_dataset_path(config.streaming.report_path),
            resolve_dataset_path(config.modeling.figures_path),
        )
        print(
            f"{results['rows']} hours in {results['batches']} batches; "
            f"MAE={results['volume_metrics']['mae']:.2f}, "
            f"congestion accuracy={results['congestion_metrics']['accuracy']:.4f}, "
            f"same as batch: {results['matches_batch_predictions']}"
        )
        print(f"Report saved to: {report_path}")
    except Exception:
        LOGGER.exception("Streaming evaluation failed.")
        raise SystemExit(1)
    finally:
        if spark is not None:
            spark.stop()


if __name__ == "__main__":
    main()
