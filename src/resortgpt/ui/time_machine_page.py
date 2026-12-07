"""Time Machine page: what if GRI had used ResortGPT on a past date?

Reads the replays precomputed by ``python -m resortgpt.forecast.timemachine`` from
``data/forecast/time_machine``. Every replay retrains the models on data cut back to that date.
"""

from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run src/resortgpt/ui/app.py` only puts the ui folder on the path; make the
# resortgpt package importable even when it is not pip-installed in this interpreter.
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
# Overbooking is a forward-only recommendation, so it is not replayed or counted here.
COMPONENTS = {"gain_pricing": "Pricing", "gain_allocation": "Channel allocation"}


def _data_dir() -> Path:
    from resortgpt.common.config import load_forecast_config

    cfg = load_forecast_config()
    return cfg.path(cfg.paths.forecast) / "time_machine"


@st.cache_data(show_spinner=False)
def load(path: str) -> dict[str, pd.DataFrame]:
    p = Path(path)
    out = {n: pd.read_parquet(p / f"{n}.parquet") for n in ["daily", "summary", "opportunities"]}
    from resortgpt.common.config import load_data_config
    from resortgpt.common.io import read_parquet

    out["resorts"] = read_parquet(load_data_config().p.curated, "resorts")
    return out


def _usd(x: float) -> str:
    sign = "-" if x < 0 else ""
    x = abs(x)
    return f"{sign}${x / 1e6:,.2f}M" if x >= 1e6 else f"{sign}${x:,.0f}"


def occupancy_chart(d: pd.DataFrame) -> alt.LayerChart:
    """Forecast made on the origin date (P10-P90 band + P50) against what actually happened."""
    long = d.melt(id_vars=["date", "occ_p10", "occ_p90"], value_vars=["occ_p50", "actual_occ"],
                  var_name="series", value_name="occupancy")
    long["series"] = long["series"].map({"occ_p50": "Forecast (P50)", "actual_occ": "Actual"})
    x = alt.X("date:T", title=None)
    band = alt.Chart(d).mark_area(color=BLUE, opacity=0.15).encode(
        x=x, y=alt.Y("occ_p10:Q", title="Occupancy", axis=alt.Axis(format=".0%"),
                     scale=alt.Scale(domain=[0, 1.05])), y2="occ_p90:Q")
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=x, y="occupancy:Q",
        color=alt.Color("series:N", title=None,
                        scale=alt.Scale(domain=["Forecast (P50)", "Actual"], range=[BLUE, ORANGE]),
                        legend=alt.Legend(orient="top")))
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False)
    rule = alt.Chart(d).mark_rule(color="#999").encode(
        x=x, opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("date:T", title="Night", format="%a %d %b %Y"),
                 alt.Tooltip("occ_p50:Q", title="Forecast P50", format=".1%"),
                 alt.Tooltip("occ_p10:Q", title="P10", format=".1%"),
                 alt.Tooltip("occ_p90:Q", title="P90", format=".1%"),
                 alt.Tooltip("actual_occ:Q", title="Actual", format=".1%")]).add_params(hover)
    return (band + lines + rule).properties(height=300)


def gains_chart(d: pd.DataFrame) -> alt.Chart:
    """Weekly dollars left on the table, stacked by recommendation type."""
    w = d.assign(week=d["date"].dt.to_period("W-FRI").dt.start_time)
    w = w.groupby("week")[list(COMPONENTS)].sum().reset_index().melt(
        id_vars="week", var_name="component", value_name="usd")
    w["component"] = w["component"].map(COMPONENTS)
    return alt.Chart(w).mark_bar(cornerRadiusEnd=2).encode(
        x=alt.X("week:T", title="Week starting (Saturday)"),
        y=alt.Y("usd:Q", title="Net value (USD)", axis=alt.Axis(format="$,.0f")),
        color=alt.Color("component:N", title=None,
                        scale=alt.Scale(domain=list(COMPONENTS.values()), range=[BLUE, ORANGE]),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("week:T", title="Week of", format="%d %b %Y"),
                 alt.Tooltip("component:N", title="Recommendation"),
                 alt.Tooltip("usd:Q", title="Value", format="$,.0f")],
    ).properties(height=260)


def _portfolio(d: pd.DataFrame) -> pd.DataFrame:
    """Capacity-weighted occupancy across resorts per night."""
    cols = ["occ_p10", "occ_p50", "occ_p90", "actual_occ"]
    w = d[cols].multiply(d["capacity"], axis=0).assign(date=d["date"], capacity=d["capacity"])
    g = w.groupby("date").sum()
    return g[cols].div(g["capacity"], axis=0).reset_index()


def headline(opp: pd.DataFrame, origin: pd.Timestamp) -> str | None:
    """The pitch sentence for the strongest underpriced week."""
    o = opp[(opp["nights_raise"] > 0) & opp["actual_cash_adr"].notna()]
    if o.empty:
        return None
    r = o.sort_values("gain_total", ascending=False).iloc[0]
    return (f"On **{origin:%d %b %Y}**, ResortGPT would have flagged **{r['name']}**, week of "
            f"**{pd.Timestamp(r['week']):%d %b}**, as underpriced. GRI sold cash rooms at "
            f"**${r['actual_cash_adr']:,.0f}**; demand supported **${r['recommended_cash_adr']:,.0f}** "
            f"({r['lost_demand']:,.0f} room-nights were turned away). That is "
            f"**{_usd(r['gain_total'])}** left on the table at one resort, in one week "
            f"(pricing {_usd(r['gain_pricing'])}, channel mix {_usd(r['gain_allocation'])}).")


def time_machine_page() -> None:
    st.title("Time Machine")
    st.caption("Instead of asking you to trust the model, go back in time. Each date retrains every "
               "model on only the data GRI had that day, then replays the 90 days that followed.")
    path = _data_dir()
    if not (path / "summary.parquet").exists():
        st.info("No replays yet. Run `python -m resortgpt.forecast.timemachine` "
                "(or `make timemachine`) to precompute them.")
        return
    data = load(str(path))
    summary, daily, opp = data["summary"], data["daily"], data["opportunities"]
    names = data["resorts"].set_index("resort_id")["name"]

    dates = sorted(pd.to_datetime(summary["origin"]))
    default = next((i for i, d in enumerate(dates) if d.month == 11), len(dates) - 1)
    origin = st.sidebar.select_slider("Go back to", options=dates, value=dates[default],
                                      format_func=lambda d: f"{d:%d %b %Y}")
    s = summary[pd.to_datetime(summary["origin"]) == origin].iloc[0]
    d = daily[pd.to_datetime(daily["origin"]) == origin]
    o = opp[pd.to_datetime(opp["origin"]) == origin]
    user = st.session_state.get("user")
    if user is not None and user.scope:                  # resort managers / directors: own resorts
        allowed = set(user.scope_resorts(data["resorts"])["resort_id"])
        d, o = d[d["resort_id"].isin(allowed)], o[o["resort_id"].isin(allowed)]
        st.caption(f"Showing your resorts only ({user.scope_label}).")

    by_resort = d.groupby("resort_id")["gain_total"].sum().sort_values(ascending=False)
    labels = {"ALL": "All resorts"} | {r: names[r] for r in by_resort.index}
    pick = st.sidebar.selectbox("Resort", list(labels), format_func=labels.get)
    view = d if pick == "ALL" else d[d["resort_id"] == pick]

    msg = headline(o if pick == "ALL" else o[o["resort_id"] == pick], origin)
    if msg:
        st.info(msg)

    st.subheader(f"Money left on the table, {origin:%d %b} - {pd.Timestamp(s['window_end']):%d %b %Y}")
    k = st.columns(len(COMPONENTS) + 1)
    k[0].metric("Total (net)", _usd(view["gain_total"].sum()), border=True)
    for col, (c, label) in zip(k[1:], COMPONENTS.items(), strict=True):
        col.metric(label, _usd(view[c].sum()), border=True)

    st.subheader("Forecast made that day vs what happened")
    from resortgpt.forecast.evaluate import score

    checked = view.dropna(subset=["actual_occ"])
    accuracy = score(checked["actual_occ"], checked["occ_p50"], checked["capacity"],
                     checked["occ_p10"], checked["occ_p90"])
    pickup = score(checked["actual_occ"], checked["occ_pickup"], checked["capacity"])
    full_scope = pick == "ALL" and (user is None or not user.scope)
    a = st.columns(3 if full_scope else 2)
    a[0].metric("Forecast error (WAPE)", f"{accuracy['wape']:.1%}",
                f"{(accuracy['wape'] - pickup['wape']) * 100:+.1f} pts vs pickup",
                delta_color="inverse", border=True)
    a[1].metric("Actuals inside P10-P90", f"{accuracy['coverage_p10_p90']:.0%}", border=True)
    if full_scope:
        a[2].metric("Cancellations: predicted vs actual",
                    f"{s['cancel_expected']:,.0f} / {s['cancel_actual']:,.0f}",
                    f"AUC {s['cancel_auc']:.2f}", delta_color="off", border=True)
    chart_data = _portfolio(view) if pick == "ALL" else view.sort_values("date")
    st.altair_chart(occupancy_chart(chart_data), width="stretch")

    st.subheader("Where the money was")
    st.altair_chart(gains_chart(view), width="stretch")
    top = (o if pick == "ALL" else o[o["resort_id"] == pick]).head(10)
    st.dataframe(
        top[["name", "week", "occupancy", "lost_demand", "actual_cash_adr", "recommended_cash_adr",
             *COMPONENTS, "gain_total"]],
        hide_index=True, width="stretch",
        column_config={
            "name": "Resort",
            "week": st.column_config.DateColumn("Week of", format="DD MMM YYYY"),
            "occupancy": st.column_config.NumberColumn("Occupancy", format="percent"),
            "lost_demand": st.column_config.NumberColumn("Turned-away room-nights", format="%.0f"),
            "actual_cash_adr": st.column_config.NumberColumn("Cash ADR sold", format="dollar"),
            "recommended_cash_adr": st.column_config.NumberColumn("Recommended ADR", format="dollar"),
            **{c: st.column_config.NumberColumn(lbl, format="dollar") for c, lbl in COMPONENTS.items()},
            "gain_total": st.column_config.NumberColumn("Total", format="dollar"),
        })

    if full_scope:
        with st.expander("Every replay date"):
            t = summary.assign(origin=pd.to_datetime(summary["origin"]))
            usd_cols = ["gain_total_usd", "gain_pricing_usd", "gain_allocation_usd"]
            st.dataframe(t[["origin", *usd_cols, "wape_lightgbm", "wape_pickup", "coverage_p10_p90"]],
                         hide_index=True, width="stretch",
                         column_config={
                             "origin": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                             **{c: st.column_config.NumberColumn(c.replace("_usd", "").replace("_", " "),
                                                                 format="dollar")
                                for c in usd_cols},
                             "wape_lightgbm": st.column_config.NumberColumn("WAPE model", format="percent"),
                             "wape_pickup": st.column_config.NumberColumn("WAPE pickup", format="percent"),
                             "coverage_p10_p90": st.column_config.NumberColumn("Coverage", format="percent"),
                         })
    with st.expander("How the dollars are counted"):
        st.markdown(
            "- **Channel allocation**: the booking limits from that day are replayed on what was "
            "actually requested (exchange and token guests book first, cash last).\n"
            "- **Pricing / promotion**: the recommended rate change applied to the cash rooms left, "
            "with price elasticity -1.2 (an assumption to validate with A/B tests).\n"
            "- **Overbooking** is not counted: it is a recommendation for future nights only "
            "(see Revenue forecast > Overbooking), never replayed on past dates.\n"
            "- Turned-away demand is our own booking-pace estimate. Check against the generator's "
            f"hidden truth for this window: estimated {s['lost_demand_pace']:,.0f} vs true "
            f"{s['lost_demand_truth']:,.0f} room-nights.")
