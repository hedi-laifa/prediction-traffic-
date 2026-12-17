# Phase 2: Data cleaning and preprocessing

Run this stage after placing the original UCI CSV archive in `data/raw/` and
setting up the Windows Python environment:

```powershell
python scripts\preprocess_dataset.py
```

By default, the script reads `data/raw/Metro_Interstate_Traffic_Volume.csv.gz`,
writes the cleaned Spark DataFrame to `data/processed/traffic_cleaned.parquet`,
and creates `reports/results/preprocessing_report.json`. All three paths are
configured in `config/config.yaml`. They can be overridden per run:

```powershell
python scripts\preprocess_dataset.py `
  --input "C:\data\Metro_Interstate_Traffic_Volume.csv.gz" `
  --output "C:\data\traffic_cleaned.parquet" `
  --report "C:\data\preprocessing_report.json"
```

The program does not modify, move, or delete the original CSV. Output paths
must not overlap the input path.

## Cleaning decisions

1. **Count source nulls for all nine columns.** These counts are recorded in the
   JSON report before cleaning. Blank categorical strings are also counted
   separately because they are not Spark nulls.
2. **Keep one row per hour.** Exact duplicates are removed (17 rows), then the
   7,612 other repeated rows. Repeated hours always have the same
   `traffic_volume` and differ only in weather, so keeping them would count some
   hours several times. The row with the most severe `weather_main` is kept, in
   this order: Thunderstorm/Squall, Snow, Rain, Drizzle, Fog, Mist, Haze, Smoke,
   Clouds, Clear. Ties use most rain, snow and clouds, highest temperature, then
   alphabetical order, so the result never depends on file order. If volumes ever
   disagree within an hour, preprocessing stops with an error. The cost of this
   choice is that secondary weather labels for the same hour are lost.
3. **Parse `date_time` as a Spark timestamp.** The configured format is used.
   Missing or unparseable timestamps are reported and removed because no
   requested calendar features can be derived from them.
4. **Validate numeric ranges.** Non-finite weather measurements, temperatures
   at or below 0 Kelvin, negative rain/snow amounts, hourly rain above 200 mm,
   cloud cover outside 0–100%, and negative traffic volume are counted and
   treated as invalid. The rain limit removes one impossible value (9,831.3 mm);
   the next highest, 55.63 mm, is kept. Valid zero precipitation and zero traffic
   remain valid.
5. **Causally forward-fill weather predictors.** Missing and invalid values in
   `temp`, `rain_1h`, `snow_1h`, and `clouds_all` are filled from the most recent
   valid row at or before the current timestamp. This avoids using future
   observations or full-dataset statistics that could leak information across
   a time-based train/test boundary. Leading missing values with no prior
   observation remain null and their counts are included in the report; they
   are not filled from the future.
6. **Normalize categories without encoding them.** Whitespace is trimmed and
   null/blank `holiday`, `weather_main`, or `weather_description` values become
   `"Unknown"`. Original category wording is retained. Encoders should be fit
   later on training data only, after a time-based split.
7. **Do not impute `traffic_volume`.** Invalid negative values are treated as
   missing; rows without a valid target are counted and removed because
   fabricating observed traffic would undermine later training/evaluation.
8. **Derive calendar fields from the timestamp only.** The output adds `hour`,
   `day` (day of month), `month`, `day_of_week` (Spark convention: Sunday=1,
   Saturday=7), and a Boolean `weekend`. No traffic lags, rolling statistics,
   or future-derived features are created.

9. **Apply holidays to the whole day.** The source writes the holiday name only
   on the midnight row. It is copied to every hour of that date, before one row
   per hour is chosen, so no label is lost. Three federal holidays have no
   midnight row and no label in the source: 2013-01-21 and 2016-01-18 (Martin
   Luther King Jr Day) and 2014-07-04 (Independence Day). They are added from
   `MISSING_HOLIDAY_DATES` in `src/data/holidays.py`. In total, 1,257 hours on 56
   dates are labelled. Holiday dates are known in advance, so this is not
   leakage. Streaming uses the same functions.

The cleaned dataset has 40,575 rows, one for each hour present in the source.

The JSON report records row counts, source null counts, invalid value counts,
forward-fill and residual-null counts, removed-row counts, output columns, and
the rationale above.
All transformations and data writes use Spark DataFrames; the script does not
load the dataset into Pandas.

## Inspect the saved data

Use Spark to read the Parquet output, for example from another project script:

```python
cleaned_df = spark.read.parquet("data/processed/traffic_cleaned.parquet")
cleaned_df.printSchema()
cleaned_df.show(10, truncate=False)
```
