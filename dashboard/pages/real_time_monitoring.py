"""Follow the running stream, or explore the recorded full-test run."""

import logging
from datetime import date, datetime, time, timedelta, timezone

import pandas as pd
import streamlit as st

from analysis.dashboard_service import read_latest_streaming_results
from config.settings import resolve_dataset_path
from dashboard import charts
from dashboard.shared import (
    get_config,
    get_recorded_stream,
    get_spark,
    missing_step,
)
from dashboard.theme import figures, level_badge, page_title, section


LOGGER = logging.getLogger(__name__)
LIVE = "Running stream"
RECORDED = "Recorded run"
SHOWN_HOURS = 96
ACTIVE_SECONDS = 60

page_title(
    "Live stream",
    "Spark Structured Streaming scores traffic as it arrives. Past hours from the "
    "2018 test period are replayed, so this is a simulation and not live road data.",
)
config = get_config()
output_path = resolve_dataset_path(config.streaming.output_path)
has_output = output_path.is_dir() and any(output_path.rglob("*.json"))
source = st.radio(
    "Show", [LIVE, RECORDED], index=0 if has_output else 1, horizontal=True
)


def to_table(rows: list[dict]) -> pd.DataFrame:
    """Keep local event times as written, without timezone conversion."""
    data = pd.DataFrame(
        {
            "time": pd.to_datetime([row["event_timestamp"][:19] for row in rows]),
            "actual": [row["traffic_volume"] for row in rows],
            "predicted": [row["predicted_traffic_volume"] for row in rows],
            "level": [row["predicted_congestion_level"] for row in rows],
            "batch": [row["stream_batch_id"] for row in rows],
        }
    )
    return data.drop_duplicates("time", keep="first").sort_values("time")


def describe_age(seconds: int) -> str:
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if seconds >= size:
            count = seconds // size
            return f"{count} {unit}{'s' if count > 1 else ''}"
    return f"{seconds} seconds"


def results_table(data: pd.DataFrame) -> None:
    table = data.sort_values("time", ascending=False).assign(
        error=lambda frame: (frame["predicted"] - frame["actual"]).abs()
    )
    with st.expander("See the rows"):
        st.dataframe(
            table,
            hide_index=True,
            use_container_width=True,
            column_order=["time", "actual", "predicted", "error", "level", "batch"],
            column_config={
                "time": st.column_config.DatetimeColumn("Hour", format="DD MMM YYYY, HH:mm"),
                "actual": st.column_config.NumberColumn("Actual", format="%d"),
                "predicted": st.column_config.NumberColumn("Predicted", format="%.0f"),
                "error": st.column_config.NumberColumn("Error", format="%.0f"),
                "level": "Predicted level",
                "batch": st.column_config.NumberColumn("Batch", format="%d"),
            },
        )


@st.fragment(run_every=5.0)
def running_stream() -> None:
    try:
        rows = read_latest_streaming_results(get_spark(), output_path)
    except Exception as error:
        LOGGER.exception("Could not read streaming output.")
        st.error(f"The streaming results could not be read: {error}")
        return
    if not rows:
        st.info("No results yet. Start the stream with these two commands.")
        st.code(
            "# Window 1\n"
            "New-Item -ItemType Directory -Force data\\streaming\\input\n"
            "python scripts\\run_traffic_stream.py\n\n"
            "# Window 2\n"
            "python scripts\\simulate_traffic.py --max-records 480",
            language="powershell",
        )
        return

    data = to_table(rows)
    processed = max(datetime.fromisoformat(row["processing_timestamp"]) for row in rows)
    age = max(0, int((datetime.now(timezone.utc) - processed).total_seconds()))
    latest = data.iloc[-1]
    if age <= ACTIVE_SECONDS:
        st.markdown(
            f'<div class="status live"><b>Receiving</b><span>Last batch '
            f"{age} seconds ago. This page updates every 5 seconds.</span></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status"><b>Stopped</b><span>No new batch for '
            f"{describe_age(age)}. These are the last results.</span></div>",
            unsafe_allow_html=True,
        )
    figures(
        [
            ("Latest hour", f"{latest['time']:%H:%M}", "", f"{latest['time']:%A %d %B %Y}"),
            (
                "Predicted",
                f"{latest['predicted']:,.0f}",
                "vehicles",
                f"Actual: {latest['actual']:,.0f}",
            ),
            (
                "Average error",
                f"{(data['predicted'] - data['actual']).abs().mean():,.0f}",
                "vehicles/hour",
                f"Over the last {len(data):,} hours received",
            ),
            ("Batches", f"{int(data['batch'].max()) + 1:,}", "", "Processed in this run"),
        ]
    )
    st.markdown(level_badge(latest["level"]), unsafe_allow_html=True)
    section(f"Last {min(SHOWN_HOURS, len(data))} hours received")
    charts.show(charts.actual_vs_predicted(data.tail(SHOWN_HOURS)))
    results_table(data)


def recorded_run() -> None:
    recorded = get_recorded_stream()
    if recorded is None:
        missing_step(
            "The recorded run",
            "python scripts\\evaluate_stream.py",
        )
        return
    data, metrics = recorded
    same = metrics["matches_batch_predictions"]
    st.markdown(
        '<div class="status"><b>Recorded</b><span>The whole test period, replayed '
        f"from {metrics['start'][:10]} to {metrics['end'][:10]}. Streaming and batch "
        f"predictions are {'identical' if same else 'different'}.</span></div>",
        unsafe_allow_html=True,
    )
    figures(
        [
            ("Hours streamed", f"{metrics['rows']:,}", "", f"In {metrics['batches']} batches"),
            ("Average error", f"{metrics['volume_metrics']['mae']:,.0f}", "vehicles/hour", ""),
            (
                "Level correct",
                f"{metrics['congestion_metrics']['accuracy']:.1%}",
                "",
                "Low, moderate, or high",
            ),
        ]
    )
    first, last = data["time"].min().date(), data["time"].max().date()
    start = st.date_input(
        "Show seven days from",
        value=first,
        min_value=first,
        max_value=last - timedelta(days=6),
        help="22 January 2018 shows how a snowstorm surprises the model.",
    )
    begin = datetime.combine(start, time())
    week = data[(data["time"] >= begin) & (data["time"] < begin + timedelta(days=7))]
    if week.empty:
        st.info("No hours were recorded in these seven days. Choose another date.")
        return
    error = (week["predicted"] - week["actual"]).abs().mean()
    section(
        f"{start:%d %B} to {start + timedelta(days=6):%d %B %Y}",
        f"Average error this week: {error:,.0f} vehicles per hour.",
    )
    charts.show(charts.actual_vs_predicted(week, height=360))
    results_table(week)


if source == LIVE:
    running_stream()
else:
    recorded_run()
