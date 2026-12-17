"""Data quality, preparation choices, evaluation design, and limits."""

import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard.shared import get_artifact, get_config, missing_step
from dashboard.theme import facts_table, figures, page_title, section


config = get_config()
cleaning = get_artifact(config.preprocessing.report_path)
analysis = get_artifact(config.eda.statistics_path)
regression = get_artifact(config.modeling.metrics_path)

page_title(
    "Data and method",
    "What was wrong in the raw file, how it was corrected, and how the models were "
    "tested fairly.",
)

if cleaning is None or analysis is None or regression is None:
    missing_step(
        "Part of the saved results",
        "python scripts\\preprocess_dataset.py",
        "python scripts\\run_eda.py",
        "python scripts\\train_models.py",
    )
else:
    gaps = analysis["time_gaps"]
    split = regression["split_summary"]
    figures(
        [
            ("Rows in the raw file", f"{cleaning['source_row_count']:,}", "", "UCI dataset 492"),
            ("Hours after cleaning", f"{cleaning['output_row_count']:,}", "", "One row per hour"),
            (
                "Hours with no data",
                f"{gaps['missing_hours'] / gaps['expected_hours']:.0%}",
                "",
                f"Longest gap: {int(gaps['longest_gaps'][0]['duration_days'])} days",
            ),
        ]
    )
    section("Problems found and corrected")
    facts_table(
        ["Problem", "Size", "Correction", "Reason"],
        [
            [
                "Several rows for the same hour",
                f"{cleaning['repeated_hour_rows_removed'] + cleaning['duplicate_records_removed']:,} rows",
                "Keep the row with the most severe weather",
                "The volume is identical, so repeats count some hours several times",
            ],
            [
                "Holiday named only at midnight",
                f"{cleaning['holiday_dates_labelled']} dates",
                f"Label the whole day ({cleaning['holiday_hours_labelled']:,} hours)",
                "Holiday dates are known in advance, so this leaks nothing",
            ],
            [
                "Impossible temperature or rain",
                f"{cleaning['invalid_value_counts']['temp'] + cleaning['invalid_value_counts']['rain_1h']} values",
                "Use the last valid value",
                "Only past values are used, never future ones",
            ],
            [
                "Missing hours",
                f"{gaps['missing_hours']:,} hours",
                "Leave them out",
                "Invented traffic would distort training and testing",
            ],
        ],
    )

    section(
        "Tested on the future, not on random hours",
        "Random splitting would put neighbouring, nearly identical hours in both "
        "training and test, and make scores look too good. White areas have no data.",
    )
    periods = pd.DataFrame(
        [
            {
                "row": "split",
                "period": label,
                "start": pd.Timestamp(split[key]["start"]),
                "end": pd.Timestamp(split[key]["end"]),
                "hours": split[key]["row_count"],
            }
            for label, key in (
                ("Training", "train"),
                ("Validation", "validation"),
                ("Test", "test"),
            )
        ]
    )
    missing = pd.DataFrame(
        [
            {
                "row": "split",
                "start": pd.Timestamp(gap["last_observation"]),
                "end": pd.Timestamp(gap["next_observation"]),
            }
            for gap in gaps["longest_gaps"]
            if gap["duration_days"] >= 10
        ],
        columns=["row", "start", "end"],
    )
    charts.show(charts.split_timeline(periods, missing))
    facts_table(
        ["Period", "From", "To", "Hours", "Used to"],
        [
            [
                label,
                split[key]["start"][:10],
                split[key]["end"][:10],
                f"{split[key]['row_count']:,}",
                purpose,
            ]
            for label, key, purpose in (
                ("Training", "train", "Fit models, rules, and thresholds"),
                ("Validation", "validation", "Choose the model"),
                ("Test", "test", "Measure the final result"),
            )
        ],
        numeric=(3,),
    )

    left, right = st.columns(2, gap="large")
    with left:
        section("Limits")
        st.markdown(
            "- **Volume is not congestion.** In a real jam few cars pass, so the "
            "volume can look low.\n"
            "- **One hour ahead only.** The model needs the previous hour's traffic.\n"
            "- **One station, one direction.** The results do not describe a whole "
            "city.\n"
            "- **Observed weather.** Real use would depend on weather forecasts.\n"
            "- **Simulated stream.** Past data is replayed."
        )
    with right:
        section("Tools and source")
        st.markdown(
            "- **PySpark:** cleaning, Spark ML models, Structured Streaming\n"
            "- **Streamlit and Altair:** this dashboard\n"
            "- **Matplotlib:** figures in the written reports\n"
            "- **pytest:** automatic tests"
        )
        st.markdown(
            "Hogue, J. (2019). *Metro Interstate Traffic Volume* [dataset]. UCI "
            "Machine Learning Repository. "
            "[doi.org/10.24432/C5X60B](https://doi.org/10.24432/C5X60B). "
            "Licence CC BY 4.0."
        )
