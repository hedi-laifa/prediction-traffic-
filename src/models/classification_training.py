"""Spark MLlib Random Forest classifier training pipeline."""

import logging

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.base import Estimator, Transformer
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame

from data.congestion_features import (
    CATEGORICAL_CONGESTION_FEATURES,
    NUMERIC_CONGESTION_FEATURES,
)


LOGGER = logging.getLogger(__name__)


def build_classifier_pipeline(
    random_seed: int = 42,
    numeric_features: tuple[str, ...] = NUMERIC_CONGESTION_FEATURES,
) -> Pipeline:
    """Build a training-only preprocessing pipeline and Random Forest model."""
    indexed_columns = [
        f"{column}_index" for column in CATEGORICAL_CONGESTION_FEATURES
    ]
    encoded_columns = [
        f"{column}_encoded" for column in CATEGORICAL_CONGESTION_FEATURES
    ]
    imputed_columns = [
        f"{column}_imputed" for column in numeric_features
    ]

    classifier = RandomForestClassifier(
        featuresCol="features",
        labelCol="label",
        predictionCol="prediction",
        numTrees=100,
        maxDepth=10,
        seed=random_seed,
    )
    stages: list[Estimator | Transformer] = [
        Imputer(
            inputCols=list(numeric_features),
            outputCols=imputed_columns,
            strategy="median",
            relativeError=0.001,
        ),
        StringIndexer(
            inputCols=list(CATEGORICAL_CONGESTION_FEATURES),
            outputCols=indexed_columns,
            handleInvalid="keep",
        ),
        OneHotEncoder(
            inputCols=indexed_columns,
            outputCols=encoded_columns,
            handleInvalid="keep",
            dropLast=False,
        ),
        VectorAssembler(
            inputCols=imputed_columns + encoded_columns,
            outputCol="features",
            handleInvalid="error",
        ),
        classifier,
    ]
    return Pipeline(stages=stages)


def fit_congestion_classifier(
    training_data: DataFrame,
    random_seed: int = 42,
    numeric_features: tuple[str, ...] = NUMERIC_CONGESTION_FEATURES,
) -> PipelineModel:
    """Fit the entire preprocessing/model pipeline on training rows only."""
    LOGGER.info("Fitting RandomForestClassifier on chronological training rows.")
    return build_classifier_pipeline(random_seed, numeric_features).fit(training_data)
