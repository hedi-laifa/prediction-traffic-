"""Whole-day holiday labels shared by preprocessing, streaming, and dashboard.

The UCI file writes a holiday name only on the midnight row of its date. These
helpers copy that name to every hour of the same date. Holiday dates are known
in advance, so using the label for later hours is not target or time leakage.
"""

from itertools import chain

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


NO_HOLIDAY_LABELS = ("None", "Unknown", "")

# Three US federal holidays have observations but no midnight row in the source,
# so their label is absent from the whole file. Names follow the UCI spelling.
MISSING_HOLIDAY_DATES = {
    "2013-01-21": "Martin Luther King Jr Day",
    "2014-07-04": "Independence Day",
    "2016-01-18": "Martin Luther King Jr Day",
}


def build_holiday_calendar(*dataframes: DataFrame) -> DataFrame | None:
    """Return one ``(_holiday_date, _holiday_name)`` row per labelled date."""
    labelled = [
        dataframe.filter(
            F.col("holiday").isNotNull()
            & ~F.trim(F.col("holiday")).isin(*NO_HOLIDAY_LABELS)
        ).select(
            F.to_date("date_time").alias("_holiday_date"),
            F.trim(F.col("holiday")).alias("_holiday_name"),
        )
        for dataframe in dataframes
        if "holiday" in dataframe.columns
    ]
    if not labelled:
        return None
    combined = labelled[0]
    for extra in labelled[1:]:
        combined = combined.unionByName(extra)
    # One row per date, so joining the calendar can never multiply observations.
    return combined.groupBy("_holiday_date").agg(
        F.min("_holiday_name").alias("_holiday_name")
    )


def apply_holiday_labels(
    dataframe: DataFrame,
    calendar: DataFrame | None,
) -> DataFrame:
    """Label all hours of each holiday date; leave every other row unchanged."""
    columns = dataframe.columns
    known_missing = F.create_map(
        *[F.lit(value) for value in chain(*MISSING_HOLIDAY_DATES.items())]
    )
    dated = dataframe.withColumn("_holiday_date", F.to_date("date_time"))
    if calendar is None:
        dated = dated.withColumn("_holiday_name", F.lit(None).cast("string"))
    else:
        dated = dated.join(F.broadcast(calendar), "_holiday_date", "left")
    return dated.withColumn(
        "holiday",
        F.coalesce(
            F.col("_holiday_name"),
            known_missing[F.date_format("_holiday_date", "yyyy-MM-dd")],
            F.col("holiday"),
        ),
    ).select(*columns)
