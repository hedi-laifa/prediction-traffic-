"""Interactive Altair charts. Inputs are small, already aggregated tables."""

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from dashboard.theme import (
    ACTUAL,
    BLUE,
    BLUE_RAMP,
    INK,
    LEVEL_COLORS,
    LEVELS,
    MUTED,
    RULE,
)


VOLUME = "Vehicles per hour"
WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
LEVEL_SCALE = alt.Scale(
    domain=list(LEVELS), range=[LEVEL_COLORS[level] for level in LEVELS]
)
HOUR_AXIS = alt.Axis(
    title="Hour of day", values=list(range(0, 24, 3)), labelExpr="datum.value + ':00'"
)


def show(chart: alt.TopLevelMixin) -> None:
    """Display a chart with the dashboard's own style."""
    font = "Overpass"
    st.altair_chart(
        chart.configure(font=font, background="#ffffff")
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor=RULE,
            domainColor="#b7c0c9",
            tickColor="#b7c0c9",
            labelColor=MUTED,
            titleColor=MUTED,
            titleFontWeight="normal",
            labelFontSize=12,
            titleFontSize=12,
        )
        .configure_legend(
            orient="top",
            title=None,
            labelColor=INK,
            labelFontSize=13,
            symbolStrokeWidth=3,
        ),
        use_container_width=True,
        theme=None,
    )


def week_heatmap(cells: pd.DataFrame) -> alt.Chart:
    """Average volume for each weekday and hour."""
    return (
        alt.Chart(cells)
        .mark_rect(stroke="#ffffff", strokeWidth=2, cornerRadius=2)
        .encode(
            x=alt.X(
                "hour:O",
                axis=alt.Axis(
                    title="Hour of day",
                    labelAngle=0,
                    labelExpr="datum.value % 3 == 0 ? datum.value + ':00' : ''",
                    ticks=False,
                    domain=False,
                ),
            ),
            y=alt.Y(
                "weekday:N",
                sort=list(WEEKDAYS),
                axis=alt.Axis(title=None, ticks=False, domain=False),
            ),
            color=alt.Color(
                "volume:Q",
                scale=alt.Scale(range=list(BLUE_RAMP), domainMin=0),
                legend=alt.Legend(
                    title=VOLUME,
                    orient="bottom",
                    gradientLength=260,
                    gradientThickness=10,
                    format=",.0f",
                    titleFontWeight="normal",
                    titleColor=MUTED,
                ),
            ),
            tooltip=[
                alt.Tooltip("weekday:N", title="Day"),
                alt.Tooltip("hour:O", title="Hour"),
                alt.Tooltip("volume:Q", title=VOLUME, format=",.0f"),
                alt.Tooltip("count:Q", title="Hours observed", format=","),
            ],
        )
        .properties(height=270)
    )


def _hover_rule(
    data: pd.DataFrame, x: alt.X, field: str, tooltip: list[alt.Tooltip]
) -> alt.LayerChart:
    """Vertical rule with every series value at the nearest x position."""
    nearest = alt.selection_point(
        nearest=True, on="pointerover", fields=[field], empty=False, clear="pointerout"
    )
    base = alt.Chart(data).encode(x=x)
    return base.mark_rule(color=INK, strokeWidth=1).encode(
        opacity=alt.condition(nearest, alt.value(0.45), alt.value(0)),
        tooltip=tooltip,
    ).add_params(nearest)


def hourly_profiles(profiles: pd.DataFrame) -> alt.LayerChart:
    """Weekday and weekend averages by hour."""
    x = alt.X("hour:Q", axis=HOUR_AXIS, scale=alt.Scale(domain=[0, 23]))
    lines = (
        alt.Chart(profiles)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=x,
            y=alt.Y("volume:Q", title=VOLUME, axis=alt.Axis(format=",.0f")),
            color=alt.Color(
                "day_type:N",
                scale=alt.Scale(domain=["Weekday", "Weekend"], range=[BLUE, "#f47230"]),
            ),
        )
    )
    wide = profiles.pivot(
        index="hour", columns="day_type", values="volume"
    ).reset_index()
    tooltip = [alt.Tooltip("hour:Q", title="Hour")] + [
        alt.Tooltip(f"{name}:Q", format=",.0f")
        for name in ("Weekday", "Weekend")
        if name in wide
    ]
    return (lines + _hover_rule(wide, x, "hour", tooltip)).properties(height=300)


def weekly_line(points: list[tuple[Any, float]]) -> alt.LayerChart:
    """Weekly averages; missing weeks stay missing."""
    data = pd.DataFrame(points, columns=["week", "volume"])
    x = alt.X("week:T", axis=alt.Axis(title=None, format="%Y", tickCount="year"))
    line = (
        alt.Chart(data)
        .mark_line(strokeWidth=1.8, color=BLUE, invalid="break-paths-show-path-domains")
        .encode(
            x=x,
            y=alt.Y(
                "volume:Q",
                title=VOLUME,
                scale=alt.Scale(zero=False),
                axis=alt.Axis(format=",.0f"),
            ),
        )
    )
    tooltip = [
        alt.Tooltip("week:T", title="Week of", format="%d %b %Y"),
        alt.Tooltip("volume:Q", title=VOLUME, format=",.0f"),
    ]
    return (line + _hover_rule(data.dropna(), x, "week", tooltip)).properties(height=280)


def bars(
    data: pd.DataFrame,
    category: str,
    value: str,
    value_title: str,
    sort: Any = "-x",
    highlight: str | None = None,
    number_format: str = ",.0f",
    tooltip: list[alt.Tooltip] | None = None,
) -> alt.LayerChart:
    """Horizontal bars with the value written at the end of each one."""
    y = alt.Y(
        f"{category}:N",
        sort=sort,
        axis=alt.Axis(title=None, ticks=False, domain=False, labelLimit=330, labelColor=INK),
    )
    top = float(data[value].max()) if len(data) else 1.0
    x = alt.X(
        f"{value}:Q",
        axis=None,
        title=value_title,
        scale=alt.Scale(domain=[0, top * 1.15 or 1]),
    )
    color = (
        alt.value(BLUE)
        if highlight is None
        else alt.condition(
            alt.datum[category] == highlight, alt.value(BLUE), alt.value("#b4bfca")
        )
    )
    base = alt.Chart(data).encode(y=y, x=x)
    marks = base.mark_bar(height=18, cornerRadiusEnd=4).encode(
        color=color,
        tooltip=tooltip
        or [
            alt.Tooltip(f"{category}:N", title=" "),
            alt.Tooltip(f"{value}:Q", title=value_title, format=number_format),
        ],
    )
    labels = base.mark_text(align="left", dx=6, color=INK, fontSize=12).encode(
        text=alt.Text(f"{value}:Q", format=number_format)
    )
    return (marks + labels).properties(height=alt.Step(32))


def columns(data: pd.DataFrame, category: str, value: str, order: list[str]) -> alt.Chart:
    """Vertical bars for ordered categories such as months."""
    return (
        alt.Chart(data)
        .mark_bar(color=BLUE, cornerRadiusEnd=4, size=24)
        .encode(
            x=alt.X(f"{category}:N", sort=order, axis=alt.Axis(title=None, labelAngle=0)),
            y=alt.Y(f"{value}:Q", title=VOLUME, axis=alt.Axis(format=",.0f")),
            tooltip=[
                alt.Tooltip(f"{category}:N", title=" "),
                alt.Tooltip(f"{value}:Q", title=VOLUME, format=",.0f"),
                alt.Tooltip("count:Q", title="Hours observed", format=","),
            ],
        )
        .properties(height=300)
    )


def level_share(shares: pd.DataFrame) -> alt.Chart:
    """Share of Low, Moderate, and High hours at each hour of the day."""
    return (
        alt.Chart(shares)
        .mark_bar(stroke="#ffffff", strokeWidth=1.5)
        .encode(
            x=alt.X(
                "hour:O",
                axis=alt.Axis(
                    title="Hour of day",
                    labelAngle=0,
                    labelExpr="datum.value % 3 == 0 ? datum.value + ':00' : ''",
                ),
            ),
            y=alt.Y("share:Q", title="Share of hours", axis=alt.Axis(format="%")),
            color=alt.Color("level:N", scale=LEVEL_SCALE),
            order=alt.Order("rank:Q"),
            tooltip=[
                alt.Tooltip("hour:O", title="Hour"),
                alt.Tooltip("level:N", title="Level"),
                alt.Tooltip("share:Q", title="Share", format=".1%"),
            ],
        )
        .properties(height=300)
    )


def threshold_histogram(
    histogram: list[dict[str, Any]], low: float, moderate: float
) -> alt.LayerChart:
    """Training volumes colored by level, with both thresholds."""
    data = pd.DataFrame(histogram)
    center = (data["lower"] + data["upper"]) / 2
    data["level"] = [
        "Low" if value <= low else "Moderate" if value <= moderate else "High"
        for value in center
    ]
    marks = (
        alt.Chart(data)
        .mark_bar(stroke="#ffffff", strokeWidth=1.5)
        .encode(
            x=alt.X(
                "lower:Q",
                title=f"{VOLUME} (training period)",
                axis=alt.Axis(format=",.0f"),
            ),
            x2="upper:Q",
            y=alt.Y("count:Q", title="Hours", axis=alt.Axis(format=",.0f")),
            y2=alt.datum(0),
            color=alt.Color("level:N", scale=LEVEL_SCALE),
            tooltip=[
                alt.Tooltip("lower:Q", title="From", format=",.0f"),
                alt.Tooltip("upper:Q", title="To", format=",.0f"),
                alt.Tooltip("count:Q", title="Hours", format=","),
            ],
        )
    )
    limits = alt.Chart(
        pd.DataFrame({"x": [low, moderate], "text": [f"{low:,.0f}", f"{moderate:,.0f}"]})
    ).encode(x="x:Q")
    return (
        marks
        + limits.mark_rule(color=INK, strokeWidth=1.5)
        + limits.mark_text(align="left", dx=5, dy=8, y=0, color=INK, fontSize=12).encode(
            text="text:N"
        )
    ).properties(height=300)


def level_scale(
    markers: list[tuple[str, float]], low: float, moderate: float, maximum: float
) -> alt.LayerChart:
    """Compare a few volumes on a background split into the three levels."""
    bands = pd.DataFrame(
        {
            "start": [0.0, low, moderate],
            "end": [low, moderate, maximum],
            "level": list(LEVELS),
        }
    )
    points = pd.DataFrame(markers, columns=["name", "volume"])
    points["text"] = [f"{value:,.0f}" for value in points["volume"]]
    names = list(points["name"])
    x_scale = alt.Scale(domain=[0, maximum], nice=False)
    background = (
        alt.Chart(bands)
        .mark_rect(opacity=0.2, stroke="#ffffff", strokeWidth=2)
        .encode(
            x=alt.X(
                "start:Q",
                scale=x_scale,
                title=VOLUME,
                axis=alt.Axis(format=",.0f", grid=False, values=list(range(0, 8000, 1000))),
            ),
            x2="end:Q",
            color=alt.Color("level:N", scale=LEVEL_SCALE),
            tooltip=[alt.Tooltip("level:N", title="Level")],
        )
    )
    spots = alt.Chart(points).encode(
        x=alt.X("volume:Q", scale=x_scale),
        y=alt.Y(
            "name:N",
            sort=names,
            axis=alt.Axis(title=None, ticks=False, domain=False, labelColor=INK, labelFontSize=13, labelLimit=240),
        ),
    )
    first = alt.datum.name == names[0]
    return (
        background
        + spots.mark_circle(size=170, opacity=1).encode(
            color=alt.condition(first, alt.value(BLUE), alt.value(MUTED))
        )
        + spots.mark_text(dy=-15, fontSize=13, fontWeight="bold", color=INK).encode(
            text="text:N"
        )
    ).properties(height=60 + 46 * len(points))


def actual_vs_predicted(
    data: pd.DataFrame,
    time_field: str = "time",
    selected: Any = None,
    height: int = 320,
) -> alt.LayerChart:
    """Actual line with predicted points colored by predicted level."""
    by_hour = time_field == "hour"
    x = (
        alt.X("hour:Q", axis=HOUR_AXIS, scale=alt.Scale(domain=[0, 23]))
        if by_hour
        else alt.X("time:T", axis=alt.Axis(title=None, format="%d %b", tickCount="day"))
    )
    y_axis = alt.Axis(format=",.0f")
    line_data = data.assign(series="Actual volume")
    line = (
        alt.Chart(line_data)
        .mark_line(strokeWidth=2.2)
        .encode(
            x=x,
            y=alt.Y("actual:Q", title=VOLUME, axis=y_axis),
            strokeDash=alt.StrokeDash(
                "series:N",
                scale=alt.Scale(domain=["Actual volume"], range=[[1, 0]]),
                legend=alt.Legend(symbolStrokeColor=ACTUAL),
            ),
            color=alt.value(ACTUAL),
        )
    )
    points = (
        alt.Chart(data)
        .mark_circle(size=62, opacity=1, stroke="#ffffff", strokeWidth=1)
        .encode(
            x=x,
            y=alt.Y("predicted:Q", axis=y_axis),
            color=alt.Color(
                "level:N",
                scale=LEVEL_SCALE,
                legend=alt.Legend(labelExpr="'Predicted: ' + datum.label"),
            ),
        )
    )
    tooltip = [
        alt.Tooltip("hour:Q", title="Hour")
        if by_hour
        else alt.Tooltip("time:T", title="Hour", format="%d %b %Y, %H:%M"),
        alt.Tooltip("actual:Q", title="Actual", format=",.0f"),
        alt.Tooltip("predicted:Q", title="Predicted", format=",.0f"),
        alt.Tooltip("level:N", title="Predicted level"),
    ]
    layers = line + points + _hover_rule(data, x, time_field, tooltip)
    if selected is not None:
        layers += (
            alt.Chart(pd.DataFrame({time_field: [selected]}))
            .mark_rule(color=BLUE, strokeWidth=2)
            .encode(x=x)
        )
    return layers.properties(height=height)


def scatter(data: pd.DataFrame) -> alt.LayerChart:
    """Predicted against actual volume, with the line of perfect prediction."""
    top = float(max(data["actual"].max(), data["predicted"].max()))
    scale = alt.Scale(domain=[0, top])
    points = (
        alt.Chart(data)
        .mark_circle(size=22, opacity=0.35, color=BLUE)
        .encode(
            x=alt.X("actual:Q", title="Actual vehicles per hour", scale=scale, axis=alt.Axis(format=",.0f")),
            y=alt.Y("predicted:Q", title="Predicted vehicles per hour", scale=scale, axis=alt.Axis(format=",.0f")),
            tooltip=[
                alt.Tooltip("time:T", title="Hour", format="%d %b %Y, %H:%M"),
                alt.Tooltip("actual:Q", title="Actual", format=",.0f"),
                alt.Tooltip("predicted:Q", title="Predicted", format=",.0f"),
            ],
        )
    )
    perfect = (
        alt.Chart(pd.DataFrame({"v": [0, top]}))
        .mark_line(color=INK, strokeWidth=1.2)
        .encode(x=alt.X("v:Q", scale=scale), y=alt.Y("v:Q", scale=scale))
    )
    return (points + perfect).properties(height=380)


def confusion_matrix(labels: list[str], matrix: list[list[int]]) -> alt.LayerChart:
    """Counts with the share of each actual level."""
    rows = [
        {
            "actual": labels[i],
            "predicted": labels[j],
            "count": count,
            "share": count / max(sum(row), 1),
        }
        for i, row in enumerate(matrix)
        for j, count in enumerate(row)
    ]
    data = pd.DataFrame(rows)
    data["text"] = [f"{c:,} ({s:.0%})" for c, s in zip(data["count"], data["share"])]
    base = alt.Chart(data).encode(
        x=alt.X("predicted:N", sort=labels, title="Predicted level", axis=alt.Axis(orient="top", labelAngle=0, ticks=False, domain=False)),
        y=alt.Y("actual:N", sort=labels, title="Actual level", axis=alt.Axis(ticks=False, domain=False)),
    )
    return (
        base.mark_rect(stroke="#ffffff", strokeWidth=2).encode(
            color=alt.Color("share:Q", scale=alt.Scale(range=list(BLUE_RAMP), domain=[0, 1]), legend=None),
            tooltip=["actual:N", "predicted:N", alt.Tooltip("count:Q", format=","), alt.Tooltip("share:Q", format=".1%")],
        )
        + base.mark_text(fontSize=14).encode(
            text="text:N",
            color=alt.condition(alt.datum.share > 0.45, alt.value("#ffffff"), alt.value(INK)),
        )
    ).properties(height=260)


def split_timeline(periods: pd.DataFrame, gaps: pd.DataFrame) -> alt.LayerChart:
    """Training, validation, and test periods with the long data gaps."""
    x = alt.X("start:T", axis=alt.Axis(title=None, format="%Y", tickCount="year"))
    y = alt.Y("row:N", axis=None)
    bar = (
        alt.Chart(periods)
        .mark_bar(height=34, stroke="#ffffff", strokeWidth=2)
        .encode(
            x=x,
            x2="end:T",
            y=y,
            color=alt.Color(
                "period:N",
                scale=alt.Scale(
                    domain=["Training", "Validation", "Test"],
                    range=["#84b9f3", "#257de0", "#0e3d7e"],
                ),
            ),
            tooltip=[
                alt.Tooltip("period:N", title="Period"),
                alt.Tooltip("start:T", title="From", format="%d %b %Y"),
                alt.Tooltip("end:T", title="To", format="%d %b %Y"),
                alt.Tooltip("hours:Q", title="Hours", format=","),
            ],
        )
    )
    missing = (
        alt.Chart(gaps)
        .mark_bar(height=34, color="#ffffff", stroke=ACTUAL, strokeWidth=1)
        .encode(
            x=x,
            x2="end:T",
            y=y,
            tooltip=[
                alt.Tooltip("start:T", title="No data from", format="%d %b %Y"),
                alt.Tooltip("end:T", title="to", format="%d %b %Y"),
            ],
        )
    )
    return (bar + missing).properties(height=120)
