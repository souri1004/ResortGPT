"""Charts shared by the staff pages (Altair; one axis, thin marks, hover tooltips)."""

from __future__ import annotations

import altair as alt
import pandas as pd

from resortgpt.ui.data import BLUE, ORANGE


def portfolio(fc: pd.DataFrame, actual: pd.DataFrame | None = None) -> pd.DataFrame:
    """Capacity-weighted occupancy per night across the resorts in ``fc``."""
    cols = ["occ_p10", "occ_p50", "occ_p90"]
    w = (
        fc[cols]
        .multiply(fc["capacity"], axis=0)
        .assign(date=fc["date"], capacity=fc["capacity"], revenue_p50=fc["revenue_p50"])
    )
    g = w.groupby("date").sum()
    out = g[cols].div(g["capacity"], axis=0).assign(revenue_p50=g["revenue_p50"]).reset_index()
    if actual is not None and not actual.empty:
        a = actual.groupby("date")[["rooms_sold", "rooms_available"]].sum()
        out["actual_occ"] = out["date"].map(a["rooms_sold"] / a["rooms_available"])
    return out


def occupancy_band(d: pd.DataFrame, height: int = 300) -> alt.LayerChart:
    """P10-P90 band + P50 line, and the actual line when ``actual_occ`` is present."""
    x = alt.X("date:T", title=None)
    y_scale = alt.Scale(domain=[0, 1.05])
    band = (
        alt.Chart(d)
        .mark_area(color=BLUE, opacity=0.15)
        .encode(
            x=x,
            y=alt.Y("occ_p10:Q", title="Occupancy", axis=alt.Axis(format=".0%"), scale=y_scale),
            y2="occ_p90:Q",
        )
    )
    series = {"occ_p50": "Forecast (P50)"}
    if "actual_occ" in d and d["actual_occ"].notna().any():
        series["actual_occ"] = "Actual"
    long = d.melt(id_vars=["date"], value_vars=list(series), var_name="series", value_name="occupancy")
    long["series"] = long["series"].map(series)
    lines = (
        alt.Chart(long)
        .mark_line(strokeWidth=2)
        .encode(
            x=x,
            y=alt.Y("occupancy:Q", scale=y_scale),
            color=alt.Color(
                "series:N",
                title=None,
                scale=alt.Scale(domain=list(series.values()), range=[BLUE, ORANGE][: len(series)]),
                legend=alt.Legend(orient="top"),
            ),
        )
    )
    tips = [
        alt.Tooltip("date:T", title="Night", format="%a %d %b %Y"),
        alt.Tooltip("occ_p50:Q", title="Forecast P50", format=".1%"),
        alt.Tooltip("occ_p10:Q", title="P10 (low)", format=".1%"),
        alt.Tooltip("occ_p90:Q", title="P90 (high)", format=".1%"),
    ]
    if "actual_occ" in series:
        tips.append(alt.Tooltip("actual_occ:Q", title="Actual", format=".1%"))
    if "revenue_p50" in d:
        tips.append(alt.Tooltip("revenue_p50:Q", title="Revenue P50", format="$,.0f"))
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False)
    rule = (
        alt.Chart(d)
        .mark_rule(color="#999")
        .encode(x=x, opacity=alt.condition(hover, alt.value(0.6), alt.value(0)), tooltip=tips)
        .add_params(hover)
    )
    return (band + lines + rule).properties(height=height)


def bar_by_category(
    d: pd.DataFrame, cat: str, val: str, title: str, fmt: str = "$,.0f", height: int = 240
) -> alt.Chart:
    """Horizontal bars, sorted, one hue (magnitude only)."""
    return (
        alt.Chart(d)
        .mark_bar(color=BLUE, cornerRadiusEnd=4)
        .encode(
            y=alt.Y(f"{cat}:N", title=None, sort="-x"),
            x=alt.X(f"{val}:Q", title=title, axis=alt.Axis(format=fmt)),
            tooltip=[
                alt.Tooltip(f"{cat}:N", title=cat.replace("_", " ").title()),
                alt.Tooltip(f"{val}:Q", title=title, format=fmt),
            ],
        )
        .properties(height=height)
    )
