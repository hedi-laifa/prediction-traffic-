# Exploratory Data Analysis Report

- **Dataset:** UCI Metro Interstate Traffic Volume (ID 492)
- **Spark session timezone:** America/Chicago
- **Records analyzed:** 40,575
- **Time range:** 2012-10-02 09:00:00 to 2018-09-30 23:00:00
- **Overall mean traffic:** 3,290.7 vehicles/hour
- **Overall median traffic (approx.):** 3,423.0 vehicles/hour

All group summaries and binned values were computed with PySpark. Matplotlib received only aggregated results; the full dataset was not converted to Pandas or collected for plotting.

## Main findings

- **Rush hours:** 16:00, 17:00, 15:00 have the highest hourly averages in this dataset.
- **Day of week:** Friday is highest and Sunday is lowest by average traffic.
- **Month:** Aug is highest and Dec is lowest by average traffic.
- **Weekends:** average volume is 26.2% lower than weekdays.
- **Weather groups:** the highest observed group mean is Haze (3,668.8); these descriptive group differences do not establish causality.
- **Temperature:** Pearson correlation with traffic is 0.140 across valid pairs.
- **Rainfall groups:** (0.1, 1] mm has the highest observed mean; sample counts differ by rainfall range.
- **Long-term trend:** the first-to-last weekly average changed -6.2%.

## Missing periods

The data covers 40,575 of 52,551 hours in its time range; 11,976 hours are missing.

12 gap(s) last more than 24 hours. The longest are:

| Last observation | Next observation | Days |
|---|---|---:|
| 2014-08-08 01:00:00 | 2015-06-11 20:00:00 | 307.8 |
| 2013-10-27 01:00:00 | 2013-11-06 04:00:00 | 10.2 |
| 2015-06-14 20:00:00 | 2015-06-19 18:00:00 | 4.9 |
| 2014-04-29 08:00:00 | 2014-05-04 05:00:00 | 4.9 |
| 2015-10-23 11:00:00 | 2015-10-27 08:00:00 | 3.9 |

Averages by month or year therefore rest on uneven coverage. No traffic values were invented to fill these periods.

## Visualizations and explanations

### Traffic volume distribution

![Traffic volume distribution](../figures/traffic_volume_distribution.png)

The histogram shows the frequency of hourly traffic-volume values from 0 to 7,280 vehicles. The mean is 3,290.7 and the median is 3,423.0; differences between them indicate distribution asymmetry.

### Average traffic by hour

![Average traffic by hour](../figures/average_traffic_by_hour.png)

Hourly averages highlight recurring within-day demand. The three highest observed hourly averages are 16:00 (5,708.6), 17:00 (5,350.8), 15:00 (5,271.7). These are dataset-level peak hours, not a forecast.

### Traffic by day of week

![Traffic by day of week](../figures/traffic_by_day_of_week.png)

Friday has the highest daily average (3,674.8); Sunday has the lowest (2,426.2).

### Traffic by month

![Traffic by month](../figures/traffic_by_month.png)

Aug is the highest-average month (3,430.3); Dec is the lowest (3,040.2). These are descriptive averages and do not establish a cause.

### Weekday versus weekend

![Weekday versus weekend](../figures/weekday_vs_weekend.png)

This compares average hourly traffic on weekdays and weekends. Weekend traffic is 26.2% lower than weekday traffic.

### Traffic by weather condition

![Traffic by weather condition](../figures/traffic_by_weather.png)

Among weather groups with at least 100 hours, Haze has the highest mean (3,668.8, n=478) and Fog the lowest (2,653.8, n=617). Group sizes differ, so treat this as an association rather than a weather effect.

### Temperature versus traffic

![Temperature versus traffic](../figures/temperature_vs_traffic.png)

Each point is a Spark-computed mean traffic volume for a temperature bin; marker size indicates the number of records. The Pearson correlation across non-null temperature and traffic records is 0.140 (40,575 temperature observations).

### Rainfall versus traffic

![Rainfall versus traffic](../figures/rainfall_vs_traffic.png)

Hourly rainfall is grouped into five readable ranges. (0.1, 1] mm has the highest observed average (3,444.6, n=1,335); >5 mm has the lowest (2,881.0, n=137). Rain groups may have very different sample sizes.

### Traffic volume over time

![Traffic volume over time](../figures/traffic_volume_over_time.png)

The time series uses weekly means from 2012-10-01 through 2018-09-24. The first-to-last weekly average change is -6.2%. Weekly averaging makes long-term movement easier to see than hourly noise. The line is broken where a whole week has no data.

## Conclusions

The charts describe hourly traffic patterns and associations with calendar and weather conditions in the observed period. Peak-hour averages can guide later feature engineering, while the temporal series and weekday/weekend comparison show how demand changes over time. Weather-group differences should be interpreted with their sample counts and are not evidence of causation. Before modeling, use a chronological train/test split and fit any learned preprocessing only on the training period.

Detailed aggregated results are saved in `eda_statistics.json`.
