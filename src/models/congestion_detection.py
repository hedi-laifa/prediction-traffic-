"""Congestion levels from predicted traffic volume.

The project predicts the volume with the regression model, then applies the
training-only thresholds.
"""

from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from data.congestion_features import (
    CLASS_NAMES,
    CongestionThresholds,
    congestion_label,
)
from models.prediction import predict_traffic


def _level_name(label_column: str):
    name = F.lit("Unknown")
    for index, class_name in enumerate(CLASS_NAMES):
        name = F.when(
            F.col(label_column) == float(index), F.lit(class_name)
        ).otherwise(name)
    return name


def add_predicted_congestion(
    dataframe: DataFrame,
    thresholds: CongestionThresholds,
    volume_column: str = "predicted_traffic_volume",
) -> DataFrame:
    """Turn a predicted volume into Low, Moderate, or High."""
    return (
        dataframe.withColumn(
            "_predicted_label", congestion_label(F.col(volume_column), thresholds)
        )
        .withColumn("predicted_congestion_level", _level_name("_predicted_label"))
        .drop("_predicted_label")
    )


def predict_congestion(
    regression_model: PipelineModel,
    dataframe: DataFrame,
    thresholds: CongestionThresholds,
    historical_data: DataFrame | None = None,
) -> DataFrame:
    """Predict the volume from earlier traffic, then its congestion level."""
    predictions = predict_traffic(
        regression_model, dataframe, historical_data
    ).withColumnRenamed("prediction", "predicted_traffic_volume")
    return add_predicted_congestion(predictions, thresholds)
