# Urban traffic prediction and congestion detection

A PySpark project that predicts hourly traffic on the I-94, turns the prediction into
a congestion level, and does the same on a simulated stream. It uses the UCI dataset
[Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume)
(ID 492): 48,204 hourly observations from October 2012 to September 2018.

## Results on the test period (19 January to 30 September 2018)

| Task | This project | Best simple rule |
|---|---:|---:|
| Average error of the volume | 202 vehicles/hour | 261 vehicles/hour |
| Congestion level correct | 91.9% | 90.1% |
| High-traffic hours detected | 95.0% | 91.1% |

Predictions are for one hour ahead. Streaming gives the same predictions as batch.

## Where each task of the assignment is done

| Task | Run | Code | Explanation | Results |
|---|---|---|---|---|
| Understand the dataset | `inspect_dataset.py` | `src/data/load_data.py` | [Raw data](data/raw/README.md) | Printed |
| Prepare the data | `preprocess_dataset.py` | `src/data/` | [Preparation](docs/data-preprocessing.md) | `reports/results/preprocessing_report.json` |
| Explore the data | `run_eda.py` | `src/analysis/eda.py` | [Exploration](docs/exploratory-data-analysis.md) | [EDA report](reports/summaries/eda_report.md) |
| Predict the volume | `train_models.py` | `src/models/` | [Prediction](docs/traffic-prediction.md) | [Model report](reports/summaries/model_evaluation.md) |
| Identify congestion | `train_congestion_classifier.py` | `src/models/congestion_detection.py` | [Congestion](docs/congestion-classification.md) | [Congestion report](reports/summaries/congestion_classification_report.md) |
| Process a stream (optional) | `run_traffic_stream.py`, `simulate_traffic.py` | `src/streaming/` | [Streaming](docs/structured-streaming.md) | [Streaming report](reports/streaming/stream_report.md) |
| Evaluate and discuss | `evaluate_stream.py`, dashboard | `dashboard/` | [Dashboard](docs/streamlit-dashboard.md) | All reports above |

All scripts are in `scripts/`.

## Run it on Windows

Install Python 3.11, JDK 17, and the Hadoop utilities once, as described in
[the setup guide](docs/windows-setup.md). The data, the trained model, and the results
are included, so the dashboard works straight away:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_dashboard.ps1
```

Open http://127.0.0.1:8501. Run the tests with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1
```

For every other command, prepare the PowerShell window first:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
. .\scripts\setup_env.ps1
```

Then rebuild everything from the raw file (a few minutes):

```powershell
python scripts\run_all.py
```

The [streaming guide](docs/structured-streaming.md) shows the live demo, which needs
two windows. On Linux or macOS, activate `.venv` and use the same `python` commands.

## Project structure

```text
config/config.yaml   All paths and settings
data/raw/            Original UCI file
data/processed/      Cleaned data, one row per hour
src/data/            Loading, cleaning, and features
src/analysis/        Exploration and dashboard queries
src/models/          Rules, models, congestion levels, and evaluation
src/streaming/       Simulator, stream processing, and evaluation
src/config, utils/   Settings, Spark session, and helpers
scripts/             Commands to run
dashboard/           Streamlit dashboard
models/              The selected Random Forest pipeline
reports/             Summaries, metrics, figures, and the recorded stream
tests/               Automatic tests
docs/                Choices and explanations for each step
```

## Tools

| Tool | Why |
|---|---|
| PySpark 3.5 | Required: processing, Spark ML, and Structured Streaming |
| Matplotlib | Figures in the reports, from results already aggregated by Spark |
| Streamlit, Altair, pandas | Interactive dashboard; pandas only holds small aggregated tables |
| PyYAML | One settings file |
| pytest | Automatic tests |

## Source

Hogue, J. (2019). *Metro Interstate Traffic Volume* [dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5X60B. Licence CC BY 4.0.
