"""Revenue forecast: real D1 outputs for one resort (or everything in scope)."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from resortgpt.ui import auth
from resortgpt.ui import data as D
from resortgpt.ui.views.charts import occupancy_band, portfolio
from resortgpt.ui.views.overview import ACTION_LABEL, scoped, top_actions


def _resort_view(fc: pd.DataFrame, act: pd.DataFrame | None) -> pd.DataFrame:
    d = fc.sort_values("date")[["date", "occ_p10", "occ_p50", "occ_p90", "revenue_p50"]].copy()
    if act is not None and not act.empty:
        d["actual_occ"] = d["date"].map(act.set_index("date")["occupancy"])
    return d


def allocation_chart(a: pd.DataFrame) -> alt.Chart:
    """Units to protect for cash against expected cash demand, per night."""
    long = a.melt(
        id_vars="date", value_vars=["protect_cash", "demand_cash_p50"], var_name="series", value_name="units"
    )
    names = {"protect_cash": "Units protected for cash", "demand_cash_p50": "Expected cash demand (P50)"}
    long["series"] = long["series"].map(names)
    return (
        alt.Chart(long)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("units:Q", title="Units per night"),
            color=alt.Color(
                "series:N",
                title=None,
                legend=alt.Legend(orient="top"),
                scale=alt.Scale(domain=list(names.values()), range=[D.BLUE, D.ORANGE]),
            ),
            tooltip=[
                alt.Tooltip("date:T", title="Night", format="%a %d %b"),
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("units:Q", format=".0f"),
            ],
        )
        .properties(height=240)
    )


def forecast_page() -> None:
    user = auth.require("forecast")
    st.title("Revenue forecast")
    if not D.d1_ready():
        D.missing_d1()
        return
    res = user.scope_resorts(D.resorts()).sort_values("name")
    names = res.set_index("resort_id")["name"]
    out = D.d1(str(D.forecast_dir()))

    labels = {"ALL": f"All resorts in scope ({len(res)})"} | names.to_dict()
    pick = st.sidebar.selectbox("Resort", list(labels), format_func=labels.get)
    show_actual = st.sidebar.toggle(
        "Show what actually happened",
        value=False,
        help="The generator kept the real outcome of these 90 days hidden. "
        "Turn on to check the forecast against it.",
    )
    ids = set(res["resort_id"]) if pick == "ALL" else {pick}
    fc = scoped(out["forecast_90d"], ids)
    act = scoped(D.holdout_actuals(), ids) if show_actual else None

    if pick == "ALL":
        st.caption(f"{len(ids)} resorts · {user.scope_label}")
    else:
        r = res.set_index("resort_id").loc[pick]
        st.caption(f"{r['name']} · {r['city']}, {r['region']} · {r['tier']} · {int(r['room_count'])} units")

    k = st.columns(4)
    occ = (fc["occ_p50"] * fc["capacity"]).sum() / fc["capacity"].sum()
    k[0].metric(
        "Revenue, next 90 days (P50)",
        D.usd(fc["revenue_p50"].sum()),
        f"{D.usd(fc['revenue_p10'].sum())} low · {D.usd(fc['revenue_p90'].sum())} high",
        delta_color="off",
        border=True,
    )
    k[1].metric("Occupancy (P50)", f"{occ:.0%}", border=True)
    k[2].metric("Rooms sold (P50)", f"{fc['rooms_p50'].sum():,.0f}", border=True)
    if act is not None and not act.empty:
        real = act["rooms_sold"].sum() / act["rooms_available"].sum()
        k[3].metric(
            "Actual occupancy",
            f"{real:.0%}",
            f"{(real - occ) * 100:+.1f} pts vs P50",
            delta_color="off",
            border=True,
        )
    else:
        k[3].metric("Nights forecast to sell out", f"{(fc['occ_p50'] >= 0.97).sum():,}", border=True)

    st.subheader("Daily occupancy, low / likely / high")
    view = portfolio(fc, act) if pick == "ALL" else _resort_view(fc, act)
    st.altair_chart(occupancy_band(view), width="stretch")
    st.caption("Shaded band: P10-P90 (8 nights in 10 should land inside). Line: P50, the likely value.")

    tabs = st.tabs(["Actions", "Channel allocation", "Overbooking", "Staffing", "Model accuracy"])
    actions = scoped(out["recommended_actions"], ids)
    with tabs[0]:
        top = top_actions(actions, names, n=10)
        if top.empty:
            st.write("No pricing or promotion changes recommended: hold rates.")
        else:
            st.dataframe(
                top[["resort", "what", "gain_usd"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "resort": "Resort",
                    "what": "Recommendation",
                    "gain_usd": st.column_config.NumberColumn("Expected gain", format="dollar"),
                },
            )
        counts = actions["action"].value_counts()
        st.caption(" · ".join(f"{ACTION_LABEL.get(a, 'Hold rate')}: {n} nights" for a, n in counts.items()))

    alloc = scoped(out["channel_allocation"], ids)
    with tabs[1]:
        c = st.columns(3)
        c[0].metric("Value, first come first served", D.usd(alloc["value_fcfs"].sum()), border=True)
        c[1].metric(
            "Value with booking limits",
            D.usd(alloc["value_protect"].sum()),
            D.usd(alloc["value_protect"].sum() - alloc["value_fcfs"].sum()),
            border=True,
        )
        c[2].metric("Perfect hindsight (ceiling)", D.usd(alloc["value_hindsight"].sum()), border=True)
        if pick != "ALL":
            st.altair_chart(allocation_chart(alloc.sort_values("date")), width="stretch")
        best = alloc.assign(gain=alloc["value_protect"] - alloc["value_fcfs"]).nlargest(10, "gain")
        best["resort"] = best["resort_id"].map(names)
        st.markdown("**Nights where the booking limits matter most**")
        st.dataframe(
            best[
                [
                    "resort",
                    "date",
                    "capacity",
                    "owner_hold",
                    "release_exchange",
                    "release_tokens",
                    "protect_cash",
                    "demand_cash_p50",
                    "gain",
                ]
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "resort": "Resort",
                "date": st.column_config.DateColumn("Night", format="ddd DD MMM"),
                "capacity": "Units",
                "owner_hold": "Owners",
                "release_exchange": "Max exchange",
                "release_tokens": "Max exchange + tokens",
                "protect_cash": "Protect for cash",
                "demand_cash_p50": st.column_config.NumberColumn("Cash demand P50", format="%.0f"),
                "gain": st.column_config.NumberColumn("Gain vs FCFS", format="dollar"),
            },
        )
        st.caption(
            "Exchange guests may book up to 'Max exchange' units; exchange and token guests together "
            "up to 'Max exchange + tokens'; the rest is held for cash (Littlewood / EMSR-b)."
        )

    ob = scoped(out["overbooking_plan"], ids)
    with tabs[2]:
        plan = ob[ob["overbook_risk_based"] > 0].copy()
        c = st.columns(3)
        c[0].metric("Rooms to overbook", f"{plan['overbook_risk_based'].sum():,.0f}", border=True)
        c[1].metric("Nights", f"{len(plan):,}", border=True)
        c[2].metric("Expected cancellations on those nights", f"{plan['exp_cancel'].sum():,.0f}", border=True)
        if plan.empty:
            st.write(
                "No overbooking recommended: no night is both expected to sell out and likely to see "
                "enough cancellations."
            )
        else:
            plan["resort"] = plan["resort_id"].map(names)
            st.dataframe(
                plan[
                    ["resort", "date", "capacity", "otb_rooms", "exp_cancel", "overbook_risk_based"]
                ].sort_values("date"),
                hide_index=True,
                width="stretch",
                column_config={
                    "resort": "Resort",
                    "date": st.column_config.DateColumn("Night", format="ddd DD MMM"),
                    "capacity": "Units",
                    "otb_rooms": "On the books",
                    "exp_cancel": st.column_config.NumberColumn("Expected cancels", format="%.1f"),
                    "overbook_risk_based": "Overbook by",
                },
            )
        st.caption(
            "Each booking gets its own cancellation probability; the buffer keeps the chance of "
            "walking a guest under 5%."
        )

    with tabs[3]:
        staff = scoped(out["staffing_weekly"], ids)
        w = staff.groupby("week")[["avg_per_day", "peak_day"]].sum().reset_index()
        st.altair_chart(
            alt.Chart(w)
            .mark_bar(color=D.BLUE, cornerRadiusEnd=4)
            .encode(
                x=alt.X("week:T", title="Week starting"),
                y=alt.Y("avg_per_day:Q", title="Housekeeping staff per day"),
                tooltip=[
                    alt.Tooltip("week:T", format="%d %b"),
                    alt.Tooltip("avg_per_day:Q", format=".1f"),
                    alt.Tooltip("peak_day:Q", title="Peak day", format=".0f"),
                ],
            )
            .properties(height=220),
            width="stretch",
        )
        st.caption("Staff needed from forecast arrivals, departures and stay-overs (P50).")

    with tabs[4]:
        m = D.d1_metrics()
        if m:
            rows = [
                {
                    "model": n,
                    "backtest WAPE": m.get(f"bt_{k}_occ_wape"),
                    "holdout WAPE": m.get(f"holdout_{k}_occ_wape"),
                }
                for k, n in [
                    ("lightgbm", "LightGBM (ResortGPT)"),
                    ("pickup", "Pickup baseline"),
                    ("prophet", "Prophet"),
                    ("seasonal_naive", "Same night last year"),
                ]
            ]
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
                column_config={
                    c: st.column_config.NumberColumn(c, format="percent")
                    for c in ["backtest WAPE", "holdout WAPE"]
                },
            )
            st.caption(
                f"WAPE = occupancy error as a share of rooms sold (lower is better). P10-P90 coverage on "
                f"the holdout: {m.get('holdout_lightgbm_coverage', float('nan')):.0%}."
            )
        shap = D.reports_dir() / "shap_importance.png"
        if shap.exists():
            st.markdown("**What drives the forecast (SHAP)**")
            st.image(str(shap))
