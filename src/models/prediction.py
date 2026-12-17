"""Reusable loading and prediction helpers for a saved Spark ML pipeline."""

from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame

from data.feature_engineering import prepare_model_inputs
from data.historical_features import add_historical_traffic_features


def load_saved_model(model_path: Path) -> PipelineModel:
    """Load a persisted Spark ML PipelineModel from disk."""
    model_path = model_path.expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    return PipelineModel.load(str(model_path))


def predict_traffic(
    model: PipelineModel,
    dataframe: DataFrame,
    historical_data: DataFrame | None = None,
) -> DataFrame:
    """Predict rows using their strictly earlier observed traffic history.

    For unlabeled future rows, pass ``historical_data`` containing date_time and
    traffic_volume observations. With no separate history, labeled rows in the
    input dataframe are used as available history.
    """
    lagged_data = add_historical_traffic_features(dataframe, historical_data)
    model_inputs = prepare_model_inputs(lagged_data, require_label=False)
    return model.transform(model_inputs)
