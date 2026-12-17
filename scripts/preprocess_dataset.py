"""Run the PySpark cleaning and preprocessing pipeline."""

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
from data.clean_data import preprocess_traffic_data  # noqa: E402
from utils.logger import configure_logging  # noqa: E402
from utils.spark_session import create_spark_session  # noqa: E402


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean the UCI traffic dataset and save it as Parquet."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration (default: config/config.yaml).",
    )
    parser.add_argument(
        "--input",
        help="Optional input CSV/CSV.GZ path; overrides the configured source.",
    )
    parser.add_argument(
        "--output",
        help="Optional cleaned Parquet path; overrides the configured output.",
    )
    parser.add_argument(
        "--report",
        help="Optional JSON report path; overrides the configured report path.",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    spark = None

    try:
        config = load_config(args.config)
        input_path = resolve_dataset_path(args.input or config.dataset.path)
        output_path = resolve_dataset_path(
            args.output or config.preprocessing.output_path
        )
        report_path = resolve_dataset_path(
            args.report or config.preprocessing.report_path
        )

        spark = create_spark_session(config.spark)
        report = preprocess_traffic_data(
            spark=spark,
            input_path=input_path,
            output_path=output_path,
            report_path=report_path,
            header=config.dataset.header,
            timestamp_format=config.dataset.timestamp_format,
        )
        print(f"Source rows: {report['source_row_count']}")
        print(f"Exact duplicates removed: {report['duplicate_records_removed']}")
        print(f"Cleaned rows: {report['output_row_count']}")
        print(f"Parquet output: {report['output_path']}")
        print(f"Preprocessing report: {report_path}")
    except Exception:
        LOGGER.exception("Preprocessing pipeline failed.")
        raise SystemExit(1)
    finally:
        if spark is not None:
            LOGGER.info("Stopping Spark session.")
            spark.stop()


if __name__ == "__main__":
    main()
