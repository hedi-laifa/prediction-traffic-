"""Visual identity of the dashboard: colors, styles, and small HTML pieces.

The look comes from the road: an asphalt sidebar with a lane marking, interstate
blue for predictions, and Overpass, a typeface based on US highway signs.
"""

from html import escape

import streamlit as st


INK = "#1c242c"
MUTED = "#5b6773"
RULE = "#dfe5ea"
ASPHALT = "#262d34"
LANE_YELLOW = "#f5c542"
BLUE = "#1b5fb0"
ACTUAL = "#8a94a0"
LEVELS = ("Low", "Moderate", "High")
LEVEL_COLORS = {"Low": "#12876f", "Moderate": "#f0a51c", "High": "#d1393a"}
BLUE_RAMP = ("#e8f1fb", "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e")

_CSS = f"""
<style>
@font-face {{
  font-family: "Overpass";
  src: url("./app/static/overpass.woff2") format("woff2");
  font-weight: 100 900;
  font-display: swap;
}}
.stApp, .stApp :not(code):not(pre):not([data-testid^="stIcon"]):not(svg *):not(code *) {{
  font-family: "Overpass", "Segoe UI", sans-serif;
}}
[data-testid="stDecoration"] {{ display: none; }}
[data-testid="stHeader"] {{ background: rgba(255, 255, 255, .92); }}
[data-testid="stMainBlockContainer"], .stMainBlockContainer {{
  max-width: 1180px;
  padding-top: 3.25rem;
  padding-bottom: 4rem;
}}
.stApp h1 {{
  font-size: 2.35rem; font-weight: 800; line-height: 1.12;
  letter-spacing: -.015em; padding: 0 0 .35rem; max-width: 24ch;
}}
.stApp h2 {{ font-size: 1.4rem; font-weight: 700; padding: 1.6rem 0 .1rem; }}
.stApp h3 {{ font-size: 1.08rem; font-weight: 700; padding: .5rem 0 .1rem; }}
.lead {{
  font-size: 1.12rem; line-height: 1.55; color: {MUTED};
  max-width: 68ch; margin: 0 0 1.1rem;
}}
.note {{ font-size: .92rem; line-height: 1.5; color: {MUTED}; max-width: 75ch; margin: 0 0 .6rem; }}

/* Asphalt sidebar; the dashed edge is a lane marking. */
section[data-testid="stSidebar"] {{
  background-color: {ASPHALT};
  background-image: repeating-linear-gradient(
    to bottom, {LANE_YELLOW} 0 34px, transparent 34px 62px);
  background-size: 4px 100%;
  background-position: right 12px top;
  background-repeat: no-repeat;
}}
section[data-testid="stSidebar"] *, [data-testid="stSidebarNav"] a [data-testid^="stIcon"] {{ color: #e9edf0; }}
[data-testid="stSidebarNavLink"] {{ border-radius: 4px; max-width: calc(100% - 22px); }}
[data-testid="stSidebarNavLink"]:hover {{ background: rgba(255, 255, 255, .09); }}
[data-testid="stSidebarNavSeparator"] {{ border-color: rgba(255, 255, 255, .16); margin-right: 28px; }}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{
  font-size: .88rem; line-height: 1.5; padding-right: 22px;
}}
a:focus-visible, button:focus-visible {{ outline: 3px solid {LANE_YELLOW}; outline-offset: 2px; }}

.figures {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  border-top: 2px solid {INK}; margin: .6rem 0 1.2rem;
}}
.figure {{ padding: .85rem 1.2rem .9rem 0; border-bottom: 1px solid {RULE}; }}
.figure .label {{ font-size: .92rem; color: {MUTED}; }}
.figure .value {{
  font-size: 1.95rem; font-weight: 700; line-height: 1.2; color: {INK};
  font-variant-numeric: tabular-nums;
}}
.figure .unit {{ font-size: 1rem; font-weight: 500; color: {MUTED}; }}
.figure .detail {{ font-size: .88rem; color: {MUTED}; line-height: 1.4; }}

.level {{ display: inline-flex; align-items: center; gap: .5rem; font-weight: 700; }}
.level i {{ width: .8em; height: .8em; border-radius: 50%; display: inline-block; }}
.result {{ border-top: 2px solid {INK}; padding-top: .8rem; }}
.result .volume {{ font-size: 3.1rem; font-weight: 800; line-height: 1.05; font-variant-numeric: tabular-nums; }}
.result .volume span {{ font-size: 1.1rem; font-weight: 500; color: {MUTED}; }}
.result .level {{ font-size: 1.3rem; margin-top: .45rem; }}

.status {{
  display: flex; gap: .7rem; align-items: baseline; padding: .7rem .95rem;
  background: #f1f4f7; border-radius: 4px; margin: .2rem 0 .8rem; line-height: 1.45;
}}
.status b {{ white-space: nowrap; }}
.status.live {{ background: #e3f3ef; }}

table.facts {{ width: 100%; border-collapse: collapse; margin: .4rem 0 1rem; font-size: .97rem; }}
table.facts th, table.facts td {{ border: 0; }}
table.facts th {{ text-align: left; font-weight: 700; border-bottom: 2px solid {INK}; padding: .45rem .9rem .45rem 0; }}
table.facts td {{ border-bottom: 1px solid {RULE}; padding: .5rem .9rem .5rem 0; vertical-align: top; }}
table.facts .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
table.facts tr.chosen td {{ font-weight: 700; background: #eef4fb; }}
.table-scroll {{ overflow-x: auto; }}

@media (max-width: 640px) {{
  .stApp h1 {{ font-size: 1.8rem; }}
  .result .volume {{ font-size: 2.4rem; }}
}}
</style>
"""


def apply_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def page_title(title: str, lead: str) -> None:
    st.title(title, anchor=False)
    st.markdown(f'<p class="lead">{escape(lead)}</p>', unsafe_allow_html=True)


def section(title: str, note: str = "") -> None:
    st.header(title, anchor=False)
    if note:
        st.markdown(f'<p class="note">{escape(note)}</p>', unsafe_allow_html=True)


def figures(items: list[tuple[str, str, str, str]]) -> None:
    """Show key numbers as (label, value, unit, detail); nothing is cut off."""
    cells = "".join(
        f'<div class="figure"><div class="label">{escape(label)}</div>'
        f'<div class="value">{escape(value)} '
        f'<span class="unit">{escape(unit)}</span></div>'
        f'<div class="detail">{escape(detail)}</div></div>'
        for label, value, unit, detail in items
    )
    st.markdown(f'<div class="figures">{cells}</div>', unsafe_allow_html=True)


def level_badge(level: str) -> str:
    color = LEVEL_COLORS.get(level, ACTUAL)
    return (
        f'<span class="level"><i style="background:{color}"></i>'
        f"{escape(level)} traffic level</span>"
    )


def facts_table(
    headers: list[str],
    rows: list[list[str]],
    numeric: tuple[int, ...] = (),
    chosen: int | None = None,
) -> None:
    """Render a readable table; ``chosen`` highlights one row."""

    def cells(values: list[str], tag: str) -> str:
        return "".join(
            f'<{tag}{" class=num" if index in numeric else ""}>{escape(value)}</{tag}>'
            for index, value in enumerate(values)
        )

    body = "".join(
        f'<tr{" class=chosen" if index == chosen else ""}>{cells(row, "td")}</tr>'
        for index, row in enumerate(rows)
    )
    st.markdown(
        f'<div class="table-scroll"><table class="facts"><thead><tr>'
        f'{cells(headers, "th")}</tr></thead><tbody>{body}</tbody></table></div>',
        unsafe_allow_html=True,
    )
