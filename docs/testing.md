# Tests

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1
```

The expected result is **34 passed**. Tests use small artificial data and temporary
folders, so they never change the project's data or results. Spark tests are skipped,
with the reason shown, when Python 3.11, PySpark, or Java is missing; a skipped test
proves nothing.

| File | What it checks |
|---|---|
| `test_data.py` | Loading, one row per hour, holidays, impossible values |
| `test_features.py` | Calendar features, past-only lags, clock changes, split by date |
| `test_eda.py` | Statistics, figures, missing periods, report links |
| `test_baselines.py` | Simple rules and their fallbacks |
| `test_prediction.py` | Saved model, no target leakage, model report |
| `test_congestion.py` | Thresholds, levels, method comparison, congestion report |
| `test_streaming.py` | Stream scoring, replay period, agreement with batch |
| `test_dashboard.py` | Dashboard queries and charts |
| `test_settings.py` | Configuration and paths |
