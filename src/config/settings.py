"""Load and validate project settings from YAML."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


@dataclass(frozen=True)
class DatasetConfig:
    path: str
    header: bool
    timestamp_format: str


@dataclass(frozen=True)
class SparkConfig:
    app_name: str
    master: str
    log_level: str
    session_timezone: str


@dataclass(frozen=True)
class PreprocessingConfig:
    output_path: str
    report_path: str


@dataclass(frozen=True)
class EDAConfig:
    input_path: str
    figures_path: str
    report_path: str
    statistics_path: str


@dataclass(frozen=True)
class ModelingConfig:
    input_path: str
    model_path: str
    results_path: str
    metrics_path: str
    report_path: str
    figures_path: str
    train_fraction: float
    validation_fraction: float
    random_seed: int


@dataclass(frozen=True)
class ClassificationConfig:
    input_path: str
    metadata_path: str
    results_path: str
    results_csv_path: str
    report_path: str
    figures_path: str
    predictions_path: str
    train_fraction: float
    validation_fraction: float
    random_seed: int


@dataclass(frozen=True)
class StreamingConfig:
    input_path: str
    output_path: str
    checkpoint_path: str
    history_path: str
    simulation_source_path: str
    simulation_start: str
    report_path: str
    trigger_interval: str
    max_files_per_trigger: int
    records_per_file: int
    interval_seconds: float


@dataclass(frozen=True)
class ProjectConfig:
    dataset: DatasetConfig
    preprocessing: PreprocessingConfig
    eda: EDAConfig
    modeling: ModelingConfig
    classification: ClassificationConfig
    streaming: StreamingConfig
    spark: SparkConfig


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section '{name}' must be a mapping.")
    return value


def _require_string(section: dict[str, Any], key: str, section_name: str) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Configuration value '{section_name}.{key}' must be a non-empty string."
        )
    return value


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> ProjectConfig:
    """Read YAML settings and fail with a clear error for invalid values."""
    config_file = config_path.expanduser().resolve()
    if not config_file.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")

    with config_file.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)

    root = _require_mapping(raw_config, "root")
    dataset = _require_mapping(root.get("dataset"), "dataset")
    preprocessing = _require_mapping(root.get("preprocessing"), "preprocessing")
    eda = _require_mapping(root.get("eda"), "eda")
    modeling = _require_mapping(root.get("modeling"), "modeling")
    classification = _require_mapping(root.get("classification"), "classification")
    streaming = _require_mapping(root.get("streaming"), "streaming")
    spark = _require_mapping(root.get("spark"), "spark")

    header = dataset.get("header")
    if not isinstance(header, bool):
        raise ValueError("Configuration value 'dataset.header' must be true or false.")
    train_fraction = modeling.get("train_fraction")
    validation_fraction = modeling.get("validation_fraction")
    random_seed = modeling.get("random_seed")
    if (
        isinstance(train_fraction, bool)
        or not isinstance(train_fraction, (int, float))
        or not 0 < train_fraction < 1
    ):
        raise ValueError("Configuration value 'modeling.train_fraction' must be between 0 and 1.")
    if (
        isinstance(validation_fraction, bool)
        or not isinstance(validation_fraction, (int, float))
        or not 0 < validation_fraction < 1
        or train_fraction + validation_fraction >= 1
    ):
        raise ValueError(
            "Configuration value 'modeling.validation_fraction' must be positive "
            "and leave a non-empty test fraction."
        )
    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise ValueError("Configuration value 'modeling.random_seed' must be an integer.")
    classification_train_fraction = classification.get("train_fraction")
    classification_validation_fraction = classification.get("validation_fraction")
    classification_seed = classification.get("random_seed")
    if (
        isinstance(classification_train_fraction, bool)
        or not isinstance(classification_train_fraction, (int, float))
        or not 0 < classification_train_fraction < 1
    ):
        raise ValueError(
            "Configuration value 'classification.train_fraction' must be between 0 and 1."
        )
    if (
        isinstance(classification_validation_fraction, bool)
        or not isinstance(classification_validation_fraction, (int, float))
        or not 0 < classification_validation_fraction < 1
        or classification_train_fraction + classification_validation_fraction >= 1
    ):
        raise ValueError(
            "Configuration value 'classification.validation_fraction' must be "
            "positive and leave a non-empty test fraction."
        )
    if isinstance(classification_seed, bool) or not isinstance(classification_seed, int):
        raise ValueError(
            "Configuration value 'classification.random_seed' must be an integer."
        )
    max_files_per_trigger = streaming.get("max_files_per_trigger")
    records_per_file = streaming.get("records_per_file")
    interval_seconds = streaming.get("interval_seconds")
    if (
        isinstance(max_files_per_trigger, bool)
        or not isinstance(max_files_per_trigger, int)
        or max_files_per_trigger < 1
    ):
        raise ValueError(
            "Configuration value 'streaming.max_files_per_trigger' must be a "
            "positive integer."
        )
    if (
        isinstance(records_per_file, bool)
        or not isinstance(records_per_file, int)
        or records_per_file < 1
    ):
        raise ValueError(
            "Configuration value 'streaming.records_per_file' must be a "
            "positive integer."
        )
    if (
        isinstance(interval_seconds, bool)
        or not isinstance(interval_seconds, (int, float))
        or not math.isfinite(interval_seconds)
        or interval_seconds < 0
    ):
        raise ValueError(
            "Configuration value 'streaming.interval_seconds' must be non-negative."
        )

    return ProjectConfig(
        dataset=DatasetConfig(
            path=_require_string(dataset, "path", "dataset"),
            header=header,
            timestamp_format=_require_string(
                dataset, "timestamp_format", "dataset"
            ),
        ),
        preprocessing=PreprocessingConfig(
            output_path=_require_string(
                preprocessing, "output_path", "preprocessing"
            ),
            report_path=_require_string(
                preprocessing, "report_path", "preprocessing"
            ),
        ),
        eda=EDAConfig(
            input_path=_require_string(eda, "input_path", "eda"),
            figures_path=_require_string(eda, "figures_path", "eda"),
            report_path=_require_string(eda, "report_path", "eda"),
            statistics_path=_require_string(eda, "statistics_path", "eda"),
        ),
        modeling=ModelingConfig(
            input_path=_require_string(modeling, "input_path", "modeling"),
            model_path=_require_string(modeling, "model_path", "modeling"),
            results_path=_require_string(modeling, "results_path", "modeling"),
            metrics_path=_require_string(modeling, "metrics_path", "modeling"),
            report_path=_require_string(modeling, "report_path", "modeling"),
            figures_path=_require_string(modeling, "figures_path", "modeling"),
            train_fraction=float(train_fraction),
            validation_fraction=float(validation_fraction),
            random_seed=random_seed,
        ),
        classification=ClassificationConfig(
            input_path=_require_string(
                classification, "input_path", "classification"
            ),
            metadata_path=_require_string(
                classification, "metadata_path", "classification"
            ),
            results_path=_require_string(
                classification, "results_path", "classification"
            ),
            results_csv_path=_require_string(
                classification, "results_csv_path", "classification"
            ),
            report_path=_require_string(
                classification, "report_path", "classification"
            ),
            figures_path=_require_string(
                classification, "figures_path", "classification"
            ),
            predictions_path=_require_string(
                classification, "predictions_path", "classification"
            ),
            train_fraction=float(classification_train_fraction),
            validation_fraction=float(classification_validation_fraction),
            random_seed=classification_seed,
        ),
        streaming=StreamingConfig(
            input_path=_require_string(streaming, "input_path", "streaming"),
            output_path=_require_string(streaming, "output_path", "streaming"),
            checkpoint_path=_require_string(
                streaming, "checkpoint_path", "streaming"
            ),
            history_path=_require_string(streaming, "history_path", "streaming"),
            simulation_source_path=_require_string(
                streaming, "simulation_source_path", "streaming"
            ),
            simulation_start=_require_string(
                streaming, "simulation_start", "streaming"
            ),
            report_path=_require_string(streaming, "report_path", "streaming"),
            trigger_interval=_require_string(
                streaming, "trigger_interval", "streaming"
            ),
            max_files_per_trigger=max_files_per_trigger,
            records_per_file=records_per_file,
            interval_seconds=float(interval_seconds),
        ),
        spark=SparkConfig(
            app_name=_require_string(spark, "app_name", "spark"),
            master=_require_string(spark, "master", "spark"),
            log_level=_require_string(spark, "log_level", "spark").upper(),
            session_timezone=_require_string(
                spark, "session_timezone", "spark"
            ),
        ),
    )


def resolve_dataset_path(dataset_path: str) -> Path:
    """Resolve a project-relative or absolute path."""
    path = Path(dataset_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()
