"""Overview: the next 90 days in one screen, limited to the resorts the user may see."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from resortgpt.ui import auth
from resortgpt.ui import data as D
from resortgpt.ui.views.charts import bar_by_category, occupancy_band, portfolio

ACTION_LABEL = {"raise_rate": "Raise cash rate", "promote": "Run a promotion"}


def scoped(df: pd.DataFrame, ids: set[str]) -> pd.DataFrame:
    return df[df["resort_id"].isin(ids)]


def top_actions(actions: pd.DataFrame, names: pd.Series, n: int = 5) -> pd.DataFrame:
    """Group nightly recommendations into resort-week actions, ranked by dollar impact."""
    a = actions[actions["action"] != "hold"].copy()
    if a.empty:
        return a
    a["week"] = a["date"].dt.to_period("W-SAT").dt.start_time
    g = (
        a.groupby(["resort_id", "action", "week"])
        .agg(
            nights=("date", "size"),
            first=("date", "min"),
            last=("date", "max"),
            change=("change", "mean"),
            occ=("occ_p50", "mean"),
            gain_usd=("gain_usd", "sum"),
        )
        .reset_index()
    )
    g["resort"] = g["resort_id"].map(names)
    g["what"] = [
        f"{ACTION_LABEL.get(r.action, r.action)} {abs(r.change):.0%} "
        f"({r.first:%d %b}-{r.last:%d %b}, {r.nights} nights, forecast {r.occ:.0%} full)"
        for r in g.itertuples()
    ]
    return g.sort_values("gain_usd", ascending=False).head(n)


def overview_page() -> None:
    user = auth.require("overview")
    st.title("Portfolio overview")
    if not D.d1_ready():
        D.missing_d1()
        return
    res = user.scope_resorts(D.resorts())
    ids, names = set(res["resort_id"]), res.set_index("resort_id")["name"]
    out = D.d1(str(D.forecast_dir()))
    fc = scoped(out["forecast_90d"], ids)
    st.caption(
        f"Next 90 nights, {fc['date'].min():%d %b} - {fc['date'].max():%d %b %Y} · "
        f"{len(ids)} resorts in your scope ({user.scope_label})"
    )

    alloc = scoped(out["channel_allocation"], ids)
    actions = scoped(out["recommended_actions"], ids)
    ob = scoped(out["overbooking_plan"], ids)
    occ = (fc["occ_p50"] * fc["capacity"]).sum() / fc["capacity"].sum()
    k = st.columns(4)
    k[0].metric(
        "Revenue forecast (P50)",
        D.usd(fc["revenue_p50"].sum()),
        f"range {D.usd(fc['revenue_p10'].sum())} - {D.usd(fc['revenue_p90'].sum())}",
        delta_color="off",
        border=True,
    )
    k[1].metric(
        "Average occupancy (P50)",
        f"{occ:.0%}",
        f"{(fc['occ_p50'] >= 0.97).sum():,} resort-nights near sell-out",
        delta_color="off",
        border=True,
    )
    uplift = (alloc["value_protect"] - alloc["value_fcfs"]).sum()
    k[2].metric(
        "Channel allocation uplift",
        D.usd(uplift),
        "vs first-come-first-served",
        delta_color="off",
        border=True,
    )
    k[3].metric(
        "Pricing & promotion upside",
        D.usd(actions["gain_usd"].sum()),
        f"{(actions['action'] != 'hold').sum():,} resort-nights to act on",
        delta_color="off",
        border=True,
    )

    if user.can("tokens"):
        _token_row()

    st.subheader("Top actions this quarter")
    top = top_actions(actions, names)
    if top.empty:
        st.write("No pricing or promotion changes recommended for these resorts.")
    for r in top.itertuples():
        with st.container(border=True):
            c = st.columns([5, 1])
            c[0].markdown(f"**{r.resort}** · {r.what}")
            c[1].markdown(f"**+{D.usd(r.gain_usd)}**")
    if ob["overbook_risk_based"].sum() > 0:
        st.caption(
            f"Also: overbook {ob['overbook_risk_based'].sum():,.0f} rooms on "
            f"{(ob['overbook_risk_based'] > 0).sum()} nights expected to sell out "
            "(cancellation-risk buffer, walk risk under 5%)."
        )

    st.subheader("Occupancy outlook")
    st.altair_chart(occupancy_band(portfolio(fc)), width="stretch")

    by = fc.groupby("resort_id").agg(revenue=("revenue_p50", "sum")).reset_index()
    by["resort"] = by["resort_id"].map(names)
    occ_r = fc.assign(w=fc["occ_p50"] * fc["capacity"]).groupby("resort_id")[["w", "capacity"]].sum()
    by["occupancy"] = by["resort_id"].map(occ_r["w"] / occ_r["capacity"])
    by["upside"] = by["resort_id"].map(actions.groupby("resort_id")["gain_usd"].sum()).fillna(0)
    left, right = st.columns(2)
    with left:
        st.markdown("**Revenue forecast by resort (P50)**")
        st.altair_chart(
            bar_by_category(
                by.nlargest(12, "revenue"),
                "resort",
                "revenue",
                "Revenue",
                height=max(160, 22 * min(len(by), 12)),
            ),
            width="stretch",
        )
    with right:
        st.markdown("**All resorts in scope**")
        st.dataframe(
            by.sort_values("revenue", ascending=False)[["resort", "occupancy", "revenue", "upside"]],
            hide_index=True,
            width="stretch",
            height=max(160, 22 * min(len(by), 12) + 40),
            column_config={
                "resort": "Resort",
                "occupancy": st.column_config.NumberColumn("Occupancy P50", format="percent"),
                "revenue": st.column_config.NumberColumn("Revenue P50", format="dollar"),
                "upside": st.column_config.NumberColumn("Pricing upside", format="dollar"),
            },
        )


def _token_row() -> None:
    """D3 headline numbers next to the forecast KPIs (company-wide roles only)."""
    import json

    from resortgpt.common.config import project_root

    f = project_root() / "reports" / "d3" / "metrics.json"
    if not f.exists():
        return
    m = json.loads(f.read_text(encoding="utf-8"))
    k = st.columns(4)
    k[0].metric("Token liability", D.usd(m["kpi_liability_usd"]), border=True)
    k[1].metric("Token health score", f"{m['health_score']:.0f} / 100", border=True)
    k[2].metric("Breakage (12 months)", f"{m['kpi_breakage_rate_12m']:.1%}", border=True)
    k[3].metric(
        "Open fraud cases",
        f"{m['fraud_cases']:,}",
        f"{D.usd(m['fraud_usd_caught'])} caught",
        delta_color="off",
        border=True,
    )
