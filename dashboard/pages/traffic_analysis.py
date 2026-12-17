"""Filterable traffic patterns from Spark aggregates."""

import pandas as pd
import streamlit as st

from analysis.time_gaps import insert_missing_weeks
from dashboard import charts
from dashboard.shared import average_by, get_patterns, page_needs_data
from dashboard.theme import page_title, section


MIN_HOURS = 100
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
RAIN_ORDER = ["No rain", "Up to 1 mm", "1 to 5 mm", "More than 5 mm"]

page_title(
    "Traffic patterns",
    "Traffic follows the clock and the working week far more than the weather.",
)

if page_needs_data():
    patterns = get_patterns()
    available = sorted(int(year) for year in patterns["hours"]["year"].unique())
    year_column, day_column = st.columns([1.6, 1], gap="large")
    first, last = year_column.select_slider(
        "Years", options=available, value=(available[0], available[-1])
    )
    day_type = day_column.radio(
        "Days", ["All days", "Weekdays", "Weekends"], horizontal=True
    )

    def selected(name: str) -> pd.DataFrame:
        data = patterns[name]
        data = data[data["year"].between(first, last)]
        if day_type != "All days":
            data = data[data["weekend"] == (day_type == "Weekends")]
        return data

    hours = selected("hours")
    total_hours = int(hours["count"].sum())
    if not total_hours:
        st.info("No hours match these filters. Widen the years or choose all days.")
    else:
        st.markdown(
            f'<p class="note">{total_hours:,} hours selected, '
            f"{hours['total'].sum() / total_hours:,.0f} vehicles per hour on "
            "average.</p>",
            unsafe_allow_html=True,
        )
        clock_tab, calendar_tab, weather_tab = st.tabs(
            ["Hour of day", "Years and months", "Weather"]
        )
        with clock_tab:
            section(
                "Two commuting peaks on weekdays, one long afternoon on weekends"
                if day_type == "All days"
                else f"{day_type}, hour by hour"
            )
            profile = average_by(hours, "weekend", "hour")
            profile["day_type"] = profile["weekend"].map(
                {False: "Weekday", True: "Weekend"}
            )
            charts.show(charts.hourly_profiles(profile[["hour", "day_type", "volume"]]))
            week = average_by(hours, "day_of_week", "hour")
            week["weekday"] = [
                charts.WEEKDAYS[(day + 5) % 7] for day in week["day_of_week"]
            ]
            section("Every day of the week")
            charts.show(
                charts.week_heatmap(week[["weekday", "hour", "volume", "count"]])
            )
        with calendar_tab:
            section(
                "Weekly average over the whole period",
                "The line stops where whole weeks have no data, mainly from August "
                "2014 to June 2015. The filters above do not apply to this chart.",
            )
            charts.show(
                charts.weekly_line(
                    insert_missing_weeks(patterns["weekly"].to_dict("records"))
                )
            )
            section("Average by month")
            months = average_by(selected("months"), "month")
            months["name"] = [MONTHS[int(month) - 1] for month in months["month"]]
            charts.show(
                charts.columns(months[["name", "volume", "count"]], "name", "volume", MONTHS)
            )
        with weather_tab:
            weather = average_by(selected("weather"), "weather_main")
            shown = weather[weather["count"] >= MIN_HOURS]
            section(
                "Average traffic by weather",
                f"Types seen for fewer than {MIN_HOURS} hours are left out. These are "
                "associations: some weather is more common at quiet times of day.",
            )
            if shown.empty:
                st.info("No weather type has enough hours with these filters.")
            else:
                charts.show(
                    charts.bars(
                        shown[["weather_main", "volume", "count"]],
                        "weather_main",
                        "volume",
                        charts.VOLUME,
                    )
                )
            section("Average traffic by rain in the hour")
            rainfall = average_by(selected("rainfall").dropna(), "rainfall")
            charts.show(
                charts.bars(
                    rainfall[["rainfall", "volume", "count"]],
                    "rainfall",
                    "volume",
                    charts.VOLUME,
                    sort=RAIN_ORDER,
                )
            )
