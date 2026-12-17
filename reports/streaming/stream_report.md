# Structured Streaming Results

Historical hours were replayed as a stream. This is a simulation, not live traffic.

- **Period:** 2018-01-19 16:00 to 2018-09-30 23:00
- **Processed:** 6,086 hours in 37 micro-batches
- **Volume:** MAE 201.66, RMSE 293.66 vehicles/hour, R² 0.9780
- **Congestion:** accuracy 0.9192, macro F1 0.9191, recall for High 0.9500
- **Same predictions as batch scoring:** yes

![Streaming predictions](../figures/stream_actual_vs_predicted.png)

## Where errors are largest

| Condition | Hours | MAE (vehicles/hour) |
|---|---:|---:|
| Holiday | 119 | 321.5 |
| Ordinary weekday | 4,201 | 199.5 |
| Weekend | 1,766 | 198.7 |
| Clear | 2,121 | 185.3 |
| Clouds | 1,877 | 211.1 |
| Drizzle | 37 | 185.4 |
| Fog | 99 | 127.0 |
| Haze | 81 | 183.8 |
| Mist | 387 | 165.8 |
| Rain | 775 | 182.0 |
| Snow | 439 | 319.4 |
| Thunderstorm | 268 | 216.3 |

Groups under 30 hours are only in the JSON file.
