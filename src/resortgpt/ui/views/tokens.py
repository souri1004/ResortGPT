"""D3 pages: Token economy (health, flows, segments, what-if) and Fraud center (case queue)."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from resortgpt.common.config import project_root
from resortgpt.ui import auth
from resortgpt.ui import data as D

FLOW = {"issued": "Issued", "burned": "Burned (redeemed + partner)", "expired": "Expired"}


def _dir() -> Path:
    return project_root() / "data" / "tokens"


@st.cache_data(show_spinner="Loading token analytics...")
def load(path: str) -> dict[str, pd.DataFrame]:
    return {f.stem: pd.read_parquet(f) for f in Path(path).glob("*.parquet")}


def _metrics() -> dict:
    import json

    f = _dir() / "metrics.json"
    if not f.exists():
        f = project_root() / "reports" / "d3" / "metrics.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def _ready() -> bool:
    if (_dir() / "fraud_cases.parquet").exists() and _metrics():
        return True
    st.info("No token analytics yet. Run `.\\scripts\\run.ps1 tokens` (or `make tokens`).")
    return False


def flows_chart(m: pd.DataFrame) -> alt.Chart:
    long = m.melt(id_vars="month", value_vars=list(FLOW), var_name="flow", value_name="rt")
    long["flow"] = long["flow"].map(FLOW)
    return alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("month:T", title=None),
        y=alt.Y("rt:Q", title="Resort Tokens per month", axis=alt.Axis(format="~s")),
        color=alt.Color("flow:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(FLOW.values()), range=[D.BLUE, D.ORANGE, D.GREY])),
        tooltip=[alt.Tooltip("month:T", format="%b %Y"), alt.Tooltip("flow:N"),
                 alt.Tooltip("rt:Q", title="RT", format=",.0f")],
    ).properties(height=260)


def token_page() -> None:
    user = auth.require("tokens")
    st.title("Token economy")
    if not _ready():
        return
    t, m = load(str(_dir())), _metrics()
    k = st.columns(4)
    k[0].metric("Health score", f"{m['health_score']:.0f} / 100", border=True)
    k[1].metric("Outstanding liability", D.usd(m["kpi_liability_usd"]),
                f"{m['kpi_liability_rt'] / 1e6:,.1f}M RT", delta_color="off", border=True)
    k[2].metric("Breakage, last 12 months", f"{m['kpi_breakage_rate_12m']:.1%}",
                f"{m['kpi_expired_12m_rt'] / 1e6:,.1f}M RT expired", delta_color="off", border=True)
    k[3].metric("Burn / earn, last 12 months", f"{m['kpi_burn_to_earn_12m']:.2f}",
                f"{m['kpi_months_of_liability']:.1f} months of liability", delta_color="off", border=True)

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Token flows")
        st.altair_chart(flows_chart(t["monthly_flows"]), width="stretch")
    with right:
        st.subheader("What drives the health score")
        st.dataframe(t["health_components"], hide_index=True, width="stretch",
                     column_config={"score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100,
                                                                             format="%.0f"),
                                    "weight": st.column_config.NumberColumn("Weight", format="%.2f")})
        fc = t["redemption_forecast"]
        st.caption(f"Redemption forecast, next 6 months: {fc['burned_forecast'].sum() / 1e6:,.1f}M RT "
                   "(same month last year x 12-month growth).")

    st.subheader("Member segments")
    seg = t["segments"]
    st.dataframe(seg[["segment", "members", "liability_share", "avg_balance", "redeems_per_yr",
                      "purchases_per_yr", "partner_share", "campaign"]],
                 hide_index=True, width="stretch",
                 column_config={"segment": "Segment", "members": "Members",
                                "liability_share": st.column_config.NumberColumn("Share of liability",
                                                                                 format="percent"),
                                "avg_balance": st.column_config.NumberColumn("Avg balance (RT)", format="%.0f"),
                                "redeems_per_yr": st.column_config.NumberColumn("Redemptions / yr", format="%.1f"),
                                "purchases_per_yr": st.column_config.NumberColumn("Purchases / yr", format="%.1f"),
                                "partner_share": st.column_config.NumberColumn("Partner share", format="percent"),
                                "campaign": "Suggested campaign"})
    st.caption(f"K-means on token behaviour. Check against the hidden personas: {m['segment_purity']:.0%} of "
               "members land in the matching segment.")

    if user.can("tokens:whatif"):
        st.subheader("What-if")
        from resortgpt.tokens.metrics import what_if

        kp = {a.removeprefix("kpi_"): b for a, b in m.items() if a.startswith("kpi_")}
        c = st.columns(2)
        promo = c[0].slider("Earn promotion (extra tokens issued)", 0, 50, 0, 5, format="%d%%") / 100
        expiry = c[1].slider("Change token validity (months)", -12, 12, 0, 3)
        w = what_if(kp, promo, expiry)
        r = st.columns(2)
        r[0].metric("Liability after 12 months", f"{w['liability_rt'] / 1e6:,.1f}M RT",
                    f"{w['liability_change_rt'] / 1e6:+,.1f}M RT", delta_color="inverse", border=True)
        r[1].metric("Breakage rate", f"{w['breakage_rate']:.1%}",
                    f"{(w['breakage_rate'] - kp['breakage_rate_12m']) * 100:+.1f} pts", delta_color="off",
                    border=True)
        st.caption("Rough guide: promo tokens are redeemed at today's burn/earn rate; each extra month of "
                   "validity cuts breakage by 1/24.")


def fraud_page() -> None:
    user = auth.require("fraud")
    st.title("Fraud investigations")
    if not _ready():
        return
    t, m = load(str(_dir())), _metrics()
    k = st.columns(4)
    k[0].metric("Open cases", f"{m['fraud_cases']:,}", border=True)
    k[1].metric("Fraud $ caught (last 12 months)", D.usd(m["fraud_usd_caught"]),
                f"of {D.usd(m['fraud_usd_total'])} labelled", delta_color="off", border=True)
    k[2].metric("Precision", f"{m['fraud_precision']:.0%}", "alerts that are real fraud", delta_color="off",
                border=True)
    k[3].metric("Recall", f"{m['fraud_recall']:.0%}", "fraud transactions caught", delta_color="off", border=True)

    if not user.can("fraud:read") or "fraud:read:summary" in user.permissions:
        st.caption("Totals only for your role. Case detail is restricted to the fraud team.")
        st.dataframe(t["fraud_by_type"], hide_index=True, width="stretch",
                     column_config={"recall": st.column_config.NumberColumn("Recall", format="percent")})
        return

    st.subheader("Case queue (ranked by $ at risk)")
    cases = t["fraud_cases"].copy()
    reasons = sorted({r for x in cases["reasons"] for r in x.split("; ") if r})
    pick = st.multiselect("Reason", reasons)
    if pick:
        cases = cases[cases["reasons"].apply(lambda x: any(p in x for p in pick))]
    view = cases.head(200).copy()
    view.insert(0, "action", "Open")
    edited = st.data_editor(
        view[["action", "member_id", "max_score", "usd_at_risk", "alerts", "reasons", "first_seen", "tier",
              "home_country"]],
        hide_index=True, width="stretch", disabled=[c for c in view.columns if c != "action"],
        column_config={"action": st.column_config.SelectboxColumn(
                           "Action", options=["Open", "Dismiss", "Escalate", "Freeze (needs 2nd approver)"]),
                       "member_id": "Member", "max_score": st.column_config.ProgressColumn(
                           "Risk", min_value=0, max_value=100, format="%d"),
                       "usd_at_risk": st.column_config.NumberColumn("$ at risk", format="dollar"),
                       "first_seen": st.column_config.DatetimeColumn("First alert", format="DD MMM YYYY"),
                       "reasons": "Reason codes"}, key="cases")
    changed = edited[edited["action"] != "Open"]
    if not changed.empty:
        st.success(f"{len(changed)} case decision(s) recorded for this session (demo: not persisted). "
                   "Freezes stay pending until a second analyst approves.")

    member = st.selectbox("Inspect member", cases["member_id"].head(200))
    a = t["fraud_alerts"]
    st.dataframe(a[a["member_id"] == member].sort_values("ts"), hide_index=True, width="stretch",
                 column_config={"ts": st.column_config.DatetimeColumn("When", format="DD MMM YYYY HH:mm"),
                                "usd_value": st.column_config.NumberColumn("USD", format="dollar")})

    with st.expander("How well does it work? (hidden labels, last 12 months)"):
        st.dataframe(t["fraud_eval"], hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(c, format="percent")
                                    for c in ["precision", "recall", "f1", "pr_auc"]})
        st.dataframe(t["fraud_by_type"], hide_index=True, width="stretch",
                     column_config={"recall": st.column_config.NumberColumn("Recall", format="percent")})
