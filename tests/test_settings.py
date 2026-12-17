"""Tests for required project configuration and safe path resolution."""

from pathlib import Path

import pytest
import yaml

from config.settings import DEFAULT_CONFIG_PATH, load_config, resolve_dataset_path


def test_default_config_contains_project_artifact_paths() -> None:
    config = load_config()

    assert config.modeling.model_path == "models/traffic_regression"
    assert config.eda.report_path == "reports/summaries/eda_report.md"
    assert config.streaming.checkpoint_path == "data/streaming/checkpoints"
    assert config.preprocessing.report_path == "reports/results/preprocessing_report.json"


def test_relative_and_absolute_paths_resolve_from_project_root(tmp_path: Path) -> None:
    assert resolve_dataset_path("data/processed/traffic_cleaned.parquet") == (
        Path(__file__).resolve().parents[1]
        / "data"
        / "processed"
        / "traffic_cleaned.parquet"
    )
    assert resolve_dataset_path(str(tmp_path)) == tmp_path.resolve()


def test_invalid_split_fractions_are_rejected(tmp_path: Path) -> None:
    config_data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    config_data["modeling"]["train_fraction"] = 0.9
    config_data["modeling"]["validation_fraction"] = 0.2
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(yaml.safe_dump(config_data), encoding="utf-8")

    with pytest.raises(ValueError, match="leave a non-empty test fraction"):
        load_config(config_path)
