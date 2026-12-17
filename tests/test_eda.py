"""EDA report and chart-generation integration test."""

import json
import re
from pathlib import Path


def test_eda_generates_statistics_report_and_nine_charts(
    spark, project_data, tmp_path: Path
) -> None:
    from analysis.eda import run_eda

    input_path = tmp_path / "cleaned.parquet"
    figures_path = tmp_path / "figures"
    report_path = tmp_path / "summaries" / "report.md"
    statistics_path = tmp_path / "statistics.json"
    project_data.write.parquet(str(input_path))

    statistics = run_eda(
        spark,
        input_path,
        figures_path,
        report_path,
        statistics_path,
    )

    assert statistics["record_count"] == project_data.count()
    assert len(statistics["visualizations"]) == 9
    assert report_path.is_file()
    assert json.loads(statistics_path.read_text(encoding="utf-8"))["record_count"] == (
        project_data.count()
    )
    assert len(list(figures_path.glob("*.png"))) == 9
    report = report_path.read_text(encoding="utf-8")
    assert "## Missing periods" in report
    links = re.findall(r"!\[[^]]*\]\(([^)]+)\)", report)
    assert len(links) == 9
    assert all((report_path.parent / link).is_file() for link in links)


def test_missing_weeks_break_the_line_and_gaps_are_summarized(spark) -> None:
    import math

    from analysis.time_gaps import insert_missing_weeks, summarize_time_gaps
    from pyspark.sql import functions as F

    points = insert_missing_weeks(
        [
            {"week_start": "2014-08-04", "average_traffic": 10.0},
            {"week_start": "2014-08-25", "average_traffic": 20.0},
        ]
    )
    assert [week.day for week, _ in points] == [4, 11, 18, 25]
    assert [math.isnan(value) for _, value in points] == [False, True, True, False]

    dataframe = spark.createDataFrame(
        [
            ("2014-08-01 00:00:00",),
            ("2014-08-01 01:00:00",),
            ("2014-08-04 01:00:00",),
        ],
        ["text"],
    ).select(F.to_timestamp("text").alias("date_time"))
    gaps = summarize_time_gaps(dataframe)
    assert gaps["gap_count"] == 1
    assert gaps["longest_gaps"][0]["last_observation"] == "2014-08-01 01:00:00"
    assert gaps["longest_gaps"][0]["duration_days"] == 3.0
    assert gaps["expected_hours"] == 74
    assert gaps["missing_hours"] == 71
