"""End-to-end file-source Structured Streaming inference tests."""

import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path


def test_streaming_scores_valid_json_and_dashboard_reads_real_outputs(
    spark, project_data, persisted_models, tmp_path: Path
) -> None:
    from analysis.dashboard_service import read_latest_streaming_results
    from config.settings import load_config
    from streaming.streaming_processor import start_traffic_stream
    from pyspark.sql import functions as F

    input_path = tmp_path / "input"
    output_path = tmp_path / "output"
    checkpoint_path = tmp_path / "checkpoints"
    history_path = tmp_path / "history.parquet"
    input_path.mkdir()
    project_data.select("date_time", "traffic_volume").write.parquet(
        str(history_path)
    )
    latest = project_data.agg(F.max("date_time").alias("latest")).first()["latest"]
    valid_record = {
        "holiday": "None",
        "temp": 280.0,
        "rain_1h": 0.0,
        "snow_1h": 0.0,
        "clouds_all": 60,
        "weather_main": "Clear",
        "weather_description": "clear sky",
        "date_time": (latest + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"),
        "traffic_volume": 360,
    }
    (input_path / "valid.json").write_text(
        json.dumps(valid_record) + "\n",
        encoding="utf-8",
    )
    (input_path / "malformed.json").write_text(
        '{"date_time":\n',
        encoding="utf-8",
    )

    project_config = load_config()
    settings = replace(
        project_config.streaming,
        input_path=str(input_path),
        output_path=str(output_path),
        checkpoint_path=str(checkpoint_path),
        history_path=str(history_path),
        max_files_per_trigger=1,
        trigger_interval="1 second",
    )
    query = start_traffic_stream(
        spark=spark,
        settings=settings,
        timestamp_format=project_config.dataset.timestamp_format,
        regression_model=persisted_models["loaded_regression"],
        thresholds=persisted_models["thresholds"],
    )
    try:
        query.processAllAvailable()
    finally:
        if query.isActive:
            query.stop()

    rows = read_latest_streaming_results(spark, output_path)

    assert checkpoint_path.exists()
    assert len(rows) == 1
    assert rows[0]["event_timestamp"] is not None
    assert rows[0]["processing_timestamp"] is not None
    assert rows[0]["predicted_traffic_volume"] is not None
    thresholds = persisted_models["thresholds"]
    volume = rows[0]["predicted_traffic_volume"]
    expected_level = (
        "Low"
        if volume <= thresholds.low_upper
        else "Moderate" if volume <= thresholds.moderate_upper else "High"
    )
    assert rows[0]["predicted_congestion_level"] == expected_level
    assert rows[0]["traffic_data_mode"] == "simulated_historical_replay"


def test_streaming_labels_whole_holiday_dates_like_preprocessing(spark) -> None:
    from pyspark.sql import functions as F
    from streaming.streaming_processor import _clean_and_engineer

    history = spark.createDataFrame(
        [("2013-12-25 00:00:00", 900, "Christmas Day")],
        ["text", "traffic_volume", "holiday"],
    ).select(F.to_timestamp("text").alias("date_time"), "traffic_volume", "holiday")
    batch = spark.createDataFrame(
        [
            (text, holiday, 280.0, 0.0, 0.0, 10, "Clear", "clear", 100)
            for text, holiday in (
                ("2013-12-25 08:00:00", "None"),  # Midnight is only in history.
                ("2013-12-26 08:00:00", "None"),
                ("2014-01-01 00:00:00", "New Years Day"),  # Midnight is in batch.
                ("2014-01-01 09:00:00", "None"),
            )
        ],
        [
            "date_time",
            "holiday",
            "temp",
            "rain_1h",
            "snow_1h",
            "clouds_all",
            "weather_main",
            "weather_description",
            "traffic_volume",
        ],
    ).withColumn("_parsed_date_time", F.to_timestamp("date_time")).withColumn(
        "_corrupt_record", F.lit(None).cast("string")
    )

    rows = _clean_and_engineer(batch, history).orderBy("date_time").collect()

    assert [row["holiday"] for row in rows] == [
        "Christmas Day",
        "None",
        "New Years Day",
        "New Years Day",
    ]


def test_simulator_replays_only_from_the_requested_start(
    spark, tmp_path, monkeypatch
) -> None:
    import streaming.simulator as simulator
    from config.settings import load_config
    from pyspark.sql import functions as F

    class SharedSession:
        """Keep the shared test session alive when the simulator stops Spark."""

        read = spark.read

        def stop(self) -> None:
            pass

    monkeypatch.setattr(
        simulator, "create_spark_session", lambda _config: SharedSession()
    )
    source = tmp_path / "cleaned.parquet"
    spark.createDataFrame(
        [
            ("None", 280.0, 0.0, 0.0, 1, "Clear", "clear", text, 100)
            for text in (
                "2017-12-31 23:00:00",
                "2018-01-19 15:00:00",
                "2018-01-19 16:00:00",
                "2018-01-19 17:00:00",
            )
        ],
        simulator.TRAFFIC_SCHEMA,
    ).withColumn("date_time", F.to_timestamp("date_time")).write.parquet(str(source))

    config = load_config()
    written = simulator._simulate(
        source_path=source,
        output_dir=tmp_path / "input",
        records_per_file=1,
        interval_seconds=0,
        max_records=None,
        spark_config=config.spark,
        start=config.streaming.simulation_start,
    )

    records = [
        json.loads(path.read_text(encoding="utf-8"))["date_time"]
        for path in sorted((tmp_path / "input").glob("*.json"))
    ]
    assert written == 2
    assert records == ["2018-01-19 16:00:00", "2018-01-19 17:00:00"]


def test_stream_evaluation_detects_agreement_and_differences_with_batch(
    project_data, persisted_models, tmp_path
) -> None:
    from models.congestion_detection import predict_congestion
    from pyspark.sql import functions as F
    from streaming.stream_evaluation import evaluate_stream, write_stream_artifacts

    model = persisted_models["loaded_regression"]
    thresholds = persisted_models["thresholds"]
    stream = predict_congestion(model, project_data, thresholds).select(
        F.col("date_time").alias("event_timestamp"),
        "traffic_volume",
        "predicted_traffic_volume",
        "predicted_congestion_level",
        F.lit(0).alias("stream_batch_id"),
    ).cache()
    results = evaluate_stream(stream, project_data, model, thresholds)
    assert results["matches_batch_predictions"] is True
    assert results["rows"] == project_data.count()
    for groups in results["error_breakdown"].values():
        assert sum(item["hours"] for item in groups) == project_data.count()

    changed = stream.withColumn(
        "predicted_traffic_volume", F.col("predicted_traffic_volume") + 5
    )
    assert (
        evaluate_stream(changed, project_data, model, thresholds)[
            "matches_batch_predictions"
        ]
        is False
    )

    report = write_stream_artifacts(
        stream, results, tmp_path / "streaming", tmp_path / "figures"
    )
    assert report.is_file()
    assert (tmp_path / "figures" / "stream_actual_vs_predicted.png").is_file()
    assert len(
        (tmp_path / "streaming" / "stream_predictions.csv")
        .read_text(encoding="utf-8")
        .splitlines()
    ) == project_data.count() + 1
    stream.unpersist()
