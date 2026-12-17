"""Print basic metadata and sample rows from the configured traffic dataset."""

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
from data.load_data import load_traffic_data  # noqa: E402
from utils.logger import configure_logging  # noqa: E402
from utils.spark_session import create_spark_session  # noqa: E402


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load and inspect the UCI Metro Interstate Traffic Volume CSV."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration (default: config/config.yaml).",
    )
    parser.add_argument(
        "--input",
        help="Optional CSV or CSV.GZ path; overrides the dataset path in YAML.",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    spark = None

    try:
        config = load_config(args.config)
        dataset_path = resolve_dataset_path(args.input or config.dataset.path)
        spark = create_spark_session(config.spark)
        traffic_df = load_traffic_data(
            spark,
            dataset_path,
            config.dataset.header,
            config.dataset.timestamp_format,
        )

        LOGGER.info("Displaying the dataset schema.")
        traffic_df.printSchema()

        row_count = traffic_df.count()
        print(f"\nRow count: {row_count}")
        print(f"\nColumns ({len(traffic_df.columns)}): {traffic_df.columns}")
        print("\nFirst 10 records:")
        traffic_df.show(10, truncate=False)
        LOGGER.info("Dataset inspection completed successfully.")
    except Exception:
        LOGGER.exception("Dataset inspection failed.")
        raise SystemExit(1)
    finally:
        if spark is not None:
            LOGGER.info("Stopping Spark session.")
            spark.stop()


if __name__ == "__main__":
    main()
