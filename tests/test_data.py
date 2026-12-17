"""Tests for explicit UCI loading and causal preprocessing behavior."""

import csv
import gzip
from pathlib import Path

import pytest

UCI_COLUMNS = [
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "weather_description",
    "date_time",
    "traffic_volume",
]


def _write_csv(path: Path, rows: list[list[str]], compressed: bool = False) -> None:
    opener = gzip.open if compressed else open
    with opener(path, "wt", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(UCI_COLUMNS)
        writer.writerows(rows)


def test_loader_uses_explicit_schema_and_counts_nan_as_missing(spark, tmp_path) -> None:
    from data.clean_data import inspect_missing_values
    from data.load_data import TRAFFIC_SCHEMA, load_traffic_data

    input_path = tmp_path / "sample.csv.gz"
    _write_csv(
        input_path,
        [
            ["None", "NaN", "", "0", "80", "Clear", "Clear", "2024-01-01 00:00:00", "1"],
            ["None", "280", "0", "0", "80", "Clouds", "Clouds", "2024-01-01 01:00:00", "2"],
        ],
        compressed=True,
    )
    dataframe = load_traffic_data(
        spark,
        input_path,
        header=True,
        timestamp_format="yyyy-MM-dd HH:mm:ss",
    )

    assert dataframe.schema == TRAFFIC_SCHEMA
    assert dataframe.count() == 2
    assert inspect_missing_values(dataframe)["temp"] == 1
    assert inspect_missing_values(dataframe)["rain_1h"] == 1


def test_preprocessing_deduplicates_and_only_forward_fills_from_the_past(
    spark, tmp_path
) -> None:
    from data.clean_data import preprocess_traffic_data

    input_path = tmp_path / "source.csv"
    output_path = tmp_path / "cleaned.parquet"
    report_path = tmp_path / "report.json"
    rows = [
        ["None", "NaN", "0", "0", "80", "Clear", "Clear", "2024-01-01 00:00:00", "0"],
        ["", "290", "-1", "0", "101", "", "", "2024-01-01 01:00:00", "100"],
        ["None", "0", "", "0", "", "Rain", "Light rain", "2024-01-01 02:00:00", "200"],
        ["None", "0", "", "0", "", "Rain", "Light rain", "2024-01-01 02:00:00", "200"],
        ["None", "290", "0", "0", "80", "Clear", "Clear", "not-a-timestamp", "300"],
        ["None", "290", "0", "0", "80", "Clear", "Clear", "2024-01-01 04:00:00", ""],
    ]
    _write_csv(input_path, rows)
    original_bytes = input_path.read_bytes()

    report = preprocess_traffic_data(
        spark=spark,
        input_path=input_path,
        output_path=output_path,
        report_path=report_path,
        header=True,
        timestamp_format="yyyy-MM-dd HH:mm:ss",
    )
    cleaned = spark.read.parquet(str(output_path)).orderBy("date_time").collect()

    assert input_path.read_bytes() == original_bytes
    assert report["source_row_count"] == 6
    assert report["duplicate_records_removed"] == 1
    assert report["missing_values_before_cleaning"]["temp"] == 1
    assert report["invalid_value_counts"]["temp"] == 2
    assert report["timestamp_records_removed"] == 1
    assert report["missing_or_invalid_traffic_volume_records_removed"] == 1
    assert report["output_row_count"] == 3
    assert [row["temp"] for row in cleaned] == [None, 290.0, 290.0]
    assert [row["rain_1h"] for row in cleaned] == [0.0, 0.0, 0.0]
    assert [row["clouds_all"] for row in cleaned] == [80, 80, 80]
    assert cleaned[1]["weather_main"] == "Unknown"
    assert cleaned[0]["hour"] == 0
    assert cleaned[0]["day_of_week"] == 2
    assert cleaned[0]["weekend"] is False


def _preprocess(spark, tmp_path, rows):
    from data.clean_data import preprocess_traffic_data

    _write_csv(tmp_path / "source.csv", rows)
    output_path = tmp_path / "cleaned.parquet"
    report = preprocess_traffic_data(
        spark=spark,
        input_path=tmp_path / "source.csv",
        output_path=output_path,
        report_path=tmp_path / "report.json",
        header=True,
        timestamp_format="yyyy-MM-dd HH:mm:ss",
    )
    return report, spark.read.parquet(str(output_path)).orderBy("date_time").collect()


@pytest.mark.parametrize("reverse", [False, True])
def test_one_row_per_hour_keeps_most_severe_weather_and_holiday(
    spark, tmp_path, reverse
) -> None:
    rows = [
        # The label sits on the mild-weather row, which is not the row kept.
        ["Labor Day", "290", "0", "0", "40", "Clouds", "few clouds", "2024-09-02 00:00:00", "500"],
        ["None", "290", "1.5", "0", "90", "Rain", "light rain", "2024-09-02 00:00:00", "500"],
        ["None", "290", "3.0", "0", "90", "Rain", "heavy rain", "2024-09-02 00:00:00", "500"],
        ["None", "290", "0", "0", "90", "Mist", "mist", "2024-09-02 00:00:00", "500"],
    ]
    report, cleaned = _preprocess(
        spark, tmp_path, rows[::-1] if reverse else rows
    )

    assert len(cleaned) == 1
    assert cleaned[0]["weather_description"] == "heavy rain"
    assert cleaned[0]["holiday"] == "Labor Day"
    assert cleaned[0]["traffic_volume"] == 500
    assert report["repeated_hour_rows_removed"] == 3


def test_conflicting_volumes_within_an_hour_stop_preprocessing(
    spark, tmp_path
) -> None:
    with pytest.raises(ValueError, match="conflicting traffic_volume"):
        _preprocess(
            spark,
            tmp_path,
            [
                ["None", "290", "0", "0", "40", "Clouds", "a", "2024-09-02 00:00:00", "500"],
                ["None", "290", "0", "0", "40", "Rain", "b", "2024-09-02 00:00:00", "501"],
            ],
        )


def test_holiday_label_covers_its_whole_date_only(spark, tmp_path) -> None:
    def row(holiday, timestamp):
        return [holiday, "290", "0", "0", "40", "Clear", "clear", timestamp, "100"]

    _, cleaned = _preprocess(
        spark,
        tmp_path,
        [
            row("None", "2013-12-24 23:00:00"),
            row("Christmas Day", "2013-12-25 00:00:00"),
            row("None", "2013-12-25 08:00:00"),
            row("None", "2013-12-25 23:00:00"),
            row("None", "2013-12-26 00:00:00"),
            # Real holiday with no midnight row, added from the documented list.
            row("None", "2014-07-04 09:00:00"),
        ],
    )

    assert [item["holiday"] for item in cleaned] == [
        "None",
        "Christmas Day",
        "Christmas Day",
        "Christmas Day",
        "None",
        "Independence Day",
    ]


def test_implausible_rain_is_replaced_but_heavy_rain_is_kept(
    spark, tmp_path
) -> None:
    report, cleaned = _preprocess(
        spark,
        tmp_path,
        [
            ["None", "290", "55.63", "0", "40", "Rain", "r", "2024-01-01 00:00:00", "1"],
            ["None", "290", "9831.3", "0", "40", "Rain", "r", "2024-01-01 01:00:00", "2"],
            ["None", "290", "0", "0", "40", "Rain", "r", "2024-01-01 02:00:00", "3"],
        ],
    )

    assert report["invalid_value_counts"]["rain_1h"] == 1
    # The invalid value takes the previous valid hour, like other weather fields.
    assert [item["rain_1h"] for item in cleaned] == [55.63, 55.63, 0.0]
