"""Streamlit entry point for the ResortGPT forecast dashboard."""

from dataclasses import asdict
from statistics import mean

import altair as alt
import pandas as pd
import streamlit as st

from forecast_demo import (
    FORECAST_DAYS,
    PRICING_THRESHOLD,
    PROMOTION_THRESHOLD,
    RESORTS,
    ForecastDay,
    Resort,
    forecast_for,
    longest_action_window,
)


def occupancy_chart(frame: pd.DataFrame) -> alt.LayerChart:
    """Show the median forecast and the P10–P90 interval over time."""
    base = alt.Chart(frame).encode(
        x=alt.X("date:T", title=None, scale=alt.Scale(type="utc")),
    )
    occupancy_axis = alt.Y(
        "occupancy:Q", title="Occupancy", axis=alt.Axis(format=".0%"),
        scale=alt.Scale(domain=[0, 1]),
    )
    interval = base.mark_area(color="#0F766E", opacity=0.18).encode(
        y=alt.Y("occupancy_p10:Q", title="Occupancy"),
        y2="occupancy_p90:Q",
    )
    forecast = base.mark_line(color="#0F766E", strokeWidth=3).encode(y=occupancy_axis)
    points = base.mark_point(opacity=0).encode(
        y=occupancy_axis,
        tooltip=[
            alt.Tooltip("date:T", title="Stay date", format="%d %b %Y", timeUnit="utcyearmonthdate"),
            alt.Tooltip("occupancy:Q", title="Median", format=".1%"),
            alt.Tooltip("occupancy_p10:Q", title="P10", format=".1%"),
            alt.Tooltip("occupancy_p90:Q", title="P90", format=".1%"),
        ],
    )
    return (interval + forecast + points).properties(height=280)


def show_action(
    days: list[ForecastDay], *, heading: str, action: str, empty_message: str
) -> None:
    """Describe a recommended action for the selected dates."""
    with st.container(border=True):
        st.markdown(f"**{heading}**")
        if days:
            first_date = days[0].date.strftime("%d %b")
            last_date = days[-1].date.strftime("%d %b")
            date_label = first_date if first_date == last_date else f"{first_date}–{last_date}"
            st.write(f"{date_label} · {mean(day.occupancy for day in days):.0%} average occupancy")
            st.caption(action)
        else:
            st.write(empty_message)


def show_forecast(resort: Resort, horizon: int) -> None:
    """Render the selected forecast, action windows and CSV export."""
    days = forecast_for(resort)[:horizon]
    frame = pd.DataFrame(asdict(day) for day in days)
    first_date = days[0].date.strftime("%d %b %Y")
    last_date = days[-1].date.strftime("%d %b %Y")
    st.header(resort.name)
    st.caption(f"{resort.region} · {resort.rooms:,} rooms · {first_date} – {last_date}")

    occupancy, revenue, revpar = st.columns(3)
    total_revenue = sum(day.projected_revenue_usd for day in days)
    occupancy.metric("Average occupancy", f"{mean(day.occupancy for day in days):.1%}", border=True)
    revenue.metric("Projected room revenue", f"${total_revenue:,.0f}", border=True)
    revpar.metric(
        "Revenue per available room", f"${total_revenue / (resort.rooms * horizon):,.0f}", border=True
    )

    st.subheader("Daily occupancy")
    st.caption("The line shows the median forecast. The shaded band shows the P10–P90 interval.")
    st.altair_chart(occupancy_chart(frame), width="stretch")

    st.subheader("Recommended actions")
    prices, promotions = st.columns(2)
    with prices:
        show_action(
            longest_action_window(days, promotion=False),
            heading="Pricing review",
            action="Review room rates and staffing for the longest high-demand window.",
            empty_message=f"No dates exceed {PRICING_THRESHOLD:.0%} forecast occupancy.",
        )
    with promotions:
        show_action(
            longest_action_window(days, promotion=True),
            heading="Promotion window",
            action="Consider a member offer for the longest low-demand window.",
            empty_message=f"No dates fall below {PROMOTION_THRESHOLD:.0%} forecast occupancy.",
        )

    with st.expander("Daily forecast data"):
        st.dataframe(
            frame,
            hide_index=True,
            column_config={
                "date": st.column_config.DateColumn("Stay date", format="DD MMM YYYY"),
                "occupancy": st.column_config.NumberColumn("Forecast occupancy", format="percent"),
                "occupancy_p10": st.column_config.NumberColumn("P10 occupancy", format="percent"),
                "occupancy_p90": st.column_config.NumberColumn("P90 occupancy", format="percent"),
                "projected_revenue_usd": st.column_config.NumberColumn(
                    "Room revenue (USD)", format="dollar"
                ),
            },
        )
        st.download_button(
            "Download forecast CSV",
            frame.to_csv(index=False).encode("utf-8"),
            file_name=f"{resort.name.lower().replace(' ', '-')}-{horizon}-day-forecast.csv",
            mime="text/csv",
        )


def revenue_page() -> None:
    """Render the resort and time-horizon controls."""
    resort_name = st.sidebar.selectbox("Resort", [resort.name for resort in RESORTS])
    horizon = st.sidebar.radio(
        "Forecast horizon", (30, 60, FORECAST_DAYS), index=2,
        format_func=lambda value: f"{value} days",
    )
    st.title("Revenue forecast")
    st.caption("Demo data · Synthetic forecasts for fictional resorts")
    resort = next(resort for resort in RESORTS if resort.name == resort_name)
    show_forecast(resort, horizon)


def main() -> None:
    """Page navigation: revenue forecast and Time Machine."""
    from time_machine_page import time_machine_page

    st.set_page_config(page_title="ResortGPT", layout="wide")
    st.sidebar.header("ResortGPT")
    st.navigation([
        st.Page(revenue_page, title="Revenue forecast", default=True),
        st.Page(time_machine_page, title="Time Machine", url_path="time-machine"),
    ]).run()


if __name__ == "__main__":
    main()
