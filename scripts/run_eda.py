"""Run PySpark EDA and save Matplotlib charts and reports."""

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
from analysis.eda import run_eda  # noqa: E402
from utils.logger import configure_logging  # noqa: E402
from utils.spark_session import create_spark_session  # noqa: E402


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze cleaned traffic data and generate EDA charts/reports."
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
    parser.add_argument(
        "--figures",
        help="Optional figure output directory; overrides the configured path.",
    )
    parser.add_argument(
        "--report",
        help="Optional Markdown report path; overrides the configured path.",
    )
    parser.add_argument(
        "--statistics",
        help="Optional JSON statistics path; overrides the configured path.",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    spark = None

    try:
        config = load_config(args.config)
        input_path = resolve_dataset_path(args.input or config.eda.input_path)
        figures_path = resolve_dataset_path(
            args.figures or config.eda.figures_path
        )
        report_path = resolve_dataset_path(args.report or config.eda.report_path)
        statistics_path = resolve_dataset_path(
            args.statistics or config.eda.statistics_path
        )

        spark = create_spark_session(config.spark)
        statistics = run_eda(
            spark=spark,
            input_path=input_path,
            figures_dir=figures_path,
            report_path=report_path,
            statistics_path=statistics_path,
        )
        print(f"Records analyzed: {statistics['record_count']:,}")
        print(f"Figures: {figures_path}")
        print(f"EDA report: {report_path}")
        print(f"Statistics: {statistics_path}")
    except Exception:
        LOGGER.exception("EDA pipeline failed.")
        raise SystemExit(1)
    finally:
        if spark is not None:
            LOGGER.info("Stopping Spark session.")
            spark.stop()


if __name__ == "__main__":
    main()
