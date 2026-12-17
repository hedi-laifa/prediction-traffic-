"""Chronological splitting and Spark MLlib model training."""

import logging
from dataclasses import dataclass
from typing import Any

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.base import Estimator
from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import (
    GBTRegressor,
    LinearRegression,
    RandomForestRegressor,
)
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from data.feature_engineering import (
    CATEGORICAL_INPUT_COLUMNS,
    LABEL_COLUMN,
    NUMERIC_FEATURE_COLUMNS,
)
from models.evaluation import evaluate_regression


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DataSplits:
    train: DataFrame
    validation: DataFrame
    test: DataFrame
    summary: dict[str, Any]


@dataclass(frozen=True)
class ModelCandidate:
    name: str
    model: PipelineModel
    validation_metrics: dict[str, float]


def _partition_summary(dataframe: DataFrame) -> dict[str, Any]:
    row = dataframe.agg(
        F.count("*").alias("row_count"),
        # Format in Spark so dates stay in the dataset's timezone, not the
        # computer's. This format also sorts in time order.
        F.date_format(F.min("date_time"), "yyyy-MM-dd HH:mm:ss").alias("start"),
        F.date_format(F.max("date_time"), "yyyy-MM-dd HH:mm:ss").alias("end"),
    ).first()
    return {
        "row_count": int(row["row_count"]),
        "start": row["start"],
        "end": row["end"],
    }


def chronological_split(
    dataframe: DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> DataSplits:
    """Split by timestamp quantiles without dividing identical timestamps."""
    if (
        not 0 < train_fraction < 1
        or not 0 < validation_fraction < 1
        or train_fraction + validation_fraction >= 1
    ):
        raise ValueError(
            "Split fractions must be positive and leave a non-empty test fraction."
        )

    date_epoch_df = dataframe.select(
        F.col("date_time").cast("long").alias("_timestamp_epoch")
    )
    boundaries = date_epoch_df.approxQuantile(
        "_timestamp_epoch",
        [train_fraction, train_fraction + validation_fraction],
        0.0,
    )
    if len(boundaries) != 2:
        raise ValueError("Could not calculate chronological split boundaries.")
    train_boundary, validation_boundary = boundaries
    epoch_column = F.col("date_time").cast("long")

    train_df = dataframe.filter(epoch_column <= F.lit(train_boundary)).cache()
    validation_df = dataframe.filter(
        (epoch_column > F.lit(train_boundary))
        & (epoch_column <= F.lit(validation_boundary))
    ).cache()
    test_df = dataframe.filter(epoch_column > F.lit(validation_boundary)).cache()

    partition_summary = {
        "train": _partition_summary(train_df),
        "validation": _partition_summary(validation_df),
        "test": _partition_summary(test_df),
        "configured_fractions": {
            "train": train_fraction,
            "validation": validation_fraction,
            "test": 1.0 - train_fraction - validation_fraction,
        },
        "timestamp_boundaries": {
            "train_through_epoch_seconds": int(train_boundary),
            "validation_through_epoch_seconds": int(validation_boundary),
        },
    }
    empty_partitions = [
        name
        for name in ("train", "validation", "test")
        if partition_summary[name]["row_count"] == 0
    ]
    if empty_partitions:
        train_df.unpersist()
        validation_df.unpersist()
        test_df.unpersist()
        raise ValueError(
            "Chronological split created empty partitions "
            f"{empty_partitions}; use a larger dataset or adjust split fractions."
        )

    if not (
        partition_summary["train"]["end"]
        < partition_summary["validation"]["start"]
        <= partition_summary["validation"]["end"]
        < partition_summary["test"]["start"]
    ):
        train_df.unpersist()
        validation_df.unpersist()
        test_df.unpersist()
        raise ValueError(
            "Chronological partitions overlap or are out of order by timestamp."
        )

    LOGGER.info(
        "Chronological split rows: train=%d, validation=%d, test=%d.",
        partition_summary["train"]["row_count"],
        partition_summary["validation"]["row_count"],
        partition_summary["test"]["row_count"],
    )
    return DataSplits(train_df, validation_df, test_df, partition_summary)


def _candidate_estimators(random_seed: int) -> list[Estimator]:
    return [
        LinearRegression(
            featuresCol="features",
            labelCol=LABEL_COLUMN,
            predictionCol="prediction",
            maxIter=100,
            regParam=0.1,
            elasticNetParam=0.0,
        ),
        RandomForestRegressor(
            featuresCol="features",
            labelCol=LABEL_COLUMN,
            predictionCol="prediction",
            numTrees=100,
            maxDepth=10,
            seed=random_seed,
        ),
        GBTRegressor(
            featuresCol="features",
            labelCol=LABEL_COLUMN,
            predictionCol="prediction",
            maxIter=50,
            maxDepth=5,
            seed=random_seed,
        ),
    ]


def _build_pipeline(estimator: Estimator) -> Pipeline:
    indexed_columns = [f"{column}_index" for column in CATEGORICAL_INPUT_COLUMNS]
    encoded_columns = [f"{column}_encoded" for column in CATEGORICAL_INPUT_COLUMNS]
    imputed_columns = [f"{column}_imputed" for column in NUMERIC_FEATURE_COLUMNS]
    assembler_columns = imputed_columns + encoded_columns

    return Pipeline(
        stages=[
            Imputer(
                inputCols=list(NUMERIC_FEATURE_COLUMNS),
                outputCols=imputed_columns,
                strategy="median",
                relativeError=0.001,
            ),
            StringIndexer(
                inputCols=list(CATEGORICAL_INPUT_COLUMNS),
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
                inputCols=assembler_columns,
                outputCol="features",
                handleInvalid="error",
            ),
            estimator,
        ]
    )


def fit_candidates(
    training_df: DataFrame,
    validation_df: DataFrame,
    random_seed: int = 42,
) -> list[ModelCandidate]:
    """Fit all preprocessing stages and regressors using training rows only."""
    candidates: list[ModelCandidate] = []
    for estimator in _candidate_estimators(random_seed):
        name = estimator.__class__.__name__
        LOGGER.info("Fitting %s on chronological training rows.", name)
        pipeline_model = _build_pipeline(estimator).fit(training_df)
        validation_predictions = pipeline_model.transform(validation_df).cache()
        try:
            validation_metrics = evaluate_regression(validation_predictions)
        finally:
            validation_predictions.unpersist()
        candidates.append(
            ModelCandidate(name, pipeline_model, validation_metrics)
        )
        LOGGER.info(
            "%s validation RMSE=%.3f MAE=%.3f R2=%.4f.",
            name,
            validation_metrics["rmse"],
            validation_metrics["mae"],
            validation_metrics["r2"],
        )
    return candidates


def feature_importance_by_source(
    model: PipelineModel,
    dataframe: DataFrame,
) -> dict[str, float]:
    """Sum tree importances of encoded columns back to their source column."""
    importances = getattr(model.stages[-1], "featureImportances", None)
    if importances is None:
        return {}
    metadata = model.transform(dataframe.limit(1)).schema["features"].metadata
    inputs = model.stages[-2].getInputCols()
    totals = {column: 0.0 for column in inputs}
    for attributes in metadata["ml_attr"]["attrs"].values():
        for attribute in attributes:
            source = next(
                column for column in inputs if attribute["name"].startswith(column)
            )
            totals[source] += float(importances[attribute["idx"]])
    suffixes = ("_category_encoded", "_encoded", "_imputed")
    named = {}
    for column, value in totals.items():
        for suffix in suffixes:
            if column.endswith(suffix):
                column = column[: -len(suffix)]
                break
        named[column] = value
    return dict(sorted(named.items(), key=lambda item: -item[1]))


def select_best_candidate(candidates: list[ModelCandidate]) -> ModelCandidate:
    """Select by validation RMSE, then MAE; never use test results for selection."""
    if not candidates:
        raise ValueError("No trained model candidates were provided.")
    return min(
        candidates,
        key=lambda candidate: (
            candidate.validation_metrics["rmse"],
            candidate.validation_metrics["mae"],
        ),
    )
