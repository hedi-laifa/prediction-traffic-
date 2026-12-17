# Phase 6: Simulated Structured Streaming

This phase replays the cleaned historical UCI data through a file-based source.
It demonstrates continuous processing, but **the records are historical
simulation, not live traffic**.

## What the pipeline does

- `scripts/simulate_traffic.py` reads the cleaned Parquet dataset with PySpark
  and publishes newline-delimited JSON files gradually. A temporary hidden file
  is renamed only after the batch is complete, so Spark does not read a partial
  file.
- `scripts/run_traffic_stream.py` watches that input directory with Spark
  Structured Streaming and an explicit schema. Each micro-batch is parsed,
  timestamped, and checked for malformed records.
- Calendar features and categorical fields follow the model feature
  preparation used in training. Exact one-hour and 24-hour lags are joined
  from the configured cleaned historical data; only traffic at timestamps
  strictly before the event is used. Missing lags are left null for the
  training-fitted model imputers.
- Holiday names are applied to every hour of their date, using labels from the
  cleaned history and the current batch. This is the same code as preprocessing.
- The saved regression `PipelineModel` predicts the traffic volume. The saved
  training-only thresholds then give `Low`/`Moderate`/`High`. The current
  `traffic_volume` field can be present in replay output for comparison, but is
  not used as a model feature.
- Results are written as JSON under a directory for each micro-batch.
  `event_timestamp` is the observation time, `processing_timestamp` is when
  Spark scored the batch, and `traffic_data_mode` explicitly labels each output
  as `simulated_historical_replay`. Checkpoint state tracks source progress.

The simulator publishes one file containing multiple rows. The Spark
Structured Streaming query—not a Python polling loop—monitors and processes
those files.

## Prerequisites

Prepare each PowerShell window as described in [Windows setup](windows-setup.md):

```powershell
Set-ExecutionPolicy -Scope Process Bypass
. .\scripts\setup_env.ps1
```

The saved regression model, the congestion thresholds, and
`data/processed/traffic_cleaned.parquet` must exist. They are
included in the project, and `python scripts\run_all.py` rebuilds them.

## Run the stream and simulator

Use two prepared PowerShell windows.
Choose fresh input, output, and checkpoint directories for each new replay.

**PowerShell window 1 — start the consumer first:**

```powershell
New-Item -ItemType Directory -Force data\streaming\input
python scripts\run_traffic_stream.py
```

The default settings are in `config/config.yaml`: the stream polls every two
seconds and processes up to one newly arrived file per trigger.

**PowerShell window 2 — emit the replay:**

```powershell
python scripts\simulate_traffic.py --max-records 480
```

By default the replay starts at `simulation_start` (2018-01-19 16:00), the first
hour of the test period, so the demo never scores hours used for training. Each
file holds 24 hours and one file is published per second. Use `--start` for
another first hour, `--records-per-file` for the batch size, and
`--interval-seconds` for the delay. Without `--max-records`, the whole test
period (6,086 hours) is replayed.

**Afterwards — evaluate and save the results:**

```powershell
python scripts\evaluate_stream.py
```

It writes the predictions, metrics, and a short report to `reports/streaming/`
and a chart to `reports/figures/`. It also checks that streaming and batch
scoring give the same predictions.

## Recorded run

On 2026-12-17 the full test period was replayed with `--records-per-file 168`:
6,086 hours in 37 micro-batches, MAE 201.66 vehicles/hour and congestion accuracy
91.9%, identical to batch scoring. See `reports/streaming/stream_report.md`.

To keep a test run separate from the configured default paths, pass matching
overrides to both commands:

```powershell
python scripts\run_traffic_stream.py --input data\streaming\test-input --output data\streaming\test-output --checkpoint data\streaming\test-checkpoint
```

In the simulator window, use `--output data\streaming\test-input` with the same
source and speed options. Create that test input directory before launching the
consumer.

## Stop and inspect

Press Ctrl+C in the simulator window to stop replaying; any complete pending
batch is published. Press Ctrl+C in the consumer window to stop the query and
Spark session gracefully. The simulator is finite; the Structured Streaming
consumer remains active until stopped, even after the replay ends.

Prediction files are written below `data/streaming/output/` (or the selected
output path), in `batch_id=...` directories. Each JSON row contains event and
processing timestamps, the simulated data label, the historical traffic volume
when available, the predicted volume, predicted congestion level, weather
fields, and a batch ID.
Inspect a result with:

```powershell
Get-ChildItem data\streaming\output -Recurse
Get-Content (Get-ChildItem data\streaming\output -Recurse -Filter *.json | Select-Object -First 1).FullName
```

Malformed JSON and missing/unparseable timestamps are logged and skipped.
Unexpected model or output errors are logged and stop the query; they are not
silently converted into successful predictions. The deterministic per-batch
output directory makes a retried batch overwrite its own output rather than
append duplicate results.

## Configuration and reruns

The `streaming` section of `config/config.yaml` controls the input/output paths,
checkpoint, static history and simulator source, processing trigger, maximum
files per trigger, records per emitted file, and delay between files. Command
line options can override the simulator source/output/speed and the stream
input/output/checkpoint paths.

Do not delete or reuse a checkpoint while its query is running. For a fresh
replay, use fresh input, output, and checkpoint directories; this avoids stale
file-source data and preserves prior results. A resumed query should use the
same checkpoint and corresponding output path.
