"""Token economy health: liability, breakage, redemption velocity, health score, forecast.

Run: ``python -m resortgpt.tokens.pipeline`` (writes data/tokens and reports/d3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from resortgpt.tokens.data_loader import TokenData

ISSUE = ["earn", "purchase"]
BURN = ["redeem", "partner"]


def monthly_flows(tx: pd.DataFrame) -> pd.DataFrame:
    """Tokens issued, burned, expired and outstanding per month."""
    t = tx.assign(month=tx["ts"].dt.to_period("M").dt.start_time)
    piv = t.pivot_table(index="month", columns="type", values="amount_rt", aggfunc="sum", fill_value=0)
    for c in ["earn", "purchase", "redeem", "partner", "expire", "refund", "transfer_in", "transfer_out"]:
        if c not in piv:
            piv[c] = 0
    m = pd.DataFrame(
        {
            "issued": piv["earn"] + piv["purchase"],
            "redeemed": piv["redeem"] - piv["refund"],  # net of cancelled bookings
            "partner": piv["partner"],
            "expired": piv["expire"],
        }
    )
    m["burned"] = m["redeemed"] + m["partner"]
    m["outstanding"] = t.groupby("month")["signed_rt"].sum().cumsum()
    m["burn_to_earn"] = m["burned"] / m["issued"].replace(0, np.nan)
    return m.reset_index()


def kpis(d: TokenData, monthly: pd.DataFrame, usd_per_token: float) -> dict[str, float]:
    tx, members = d.tx, d.members
    last12 = tx[tx["ts"] > d.as_of - pd.DateOffset(months=12)]
    by = last12.groupby("type")["amount_rt"].sum()
    issued = float(by.reindex(ISSUE).fillna(0).sum())
    burned = float(by.get("redeem", 0) - by.get("refund", 0) + by.get("partner", 0))
    expired = float(by.get("expire", 0))
    outstanding = float(members["balance_rt"].clip(lower=0).sum())
    bal = members["balance_rt"].clip(lower=0).sort_values(ascending=False)
    top10 = bal.head(max(1, len(bal) // 10)).sum() / outstanding if outstanding else 0
    monthly_burn = burned / 12
    own = tx[tx["channel"].astype(str) != "system"].groupby("member_id")["ts"].max()
    last_own = members["member_id"].map(own)
    idle = last_own.isna() | last_own.lt(d.as_of - pd.DateOffset(months=12))
    idle.index = members.index
    return {
        "liability_rt": outstanding,
        "liability_usd": outstanding * usd_per_token,
        "issued_12m_rt": issued,
        "burned_12m_rt": burned,
        "expired_12m_rt": expired,
        "breakage_rate_12m": expired / issued if issued else 0.0,
        "burn_to_earn_12m": burned / issued if issued else 0.0,
        "months_of_liability": outstanding / monthly_burn if monthly_burn else np.inf,
        "top10pct_liability_share": float(top10),
        "idle_12m_liability_share": float(bal[idle.reindex(bal.index).fillna(False)].sum() / outstanding)
        if outstanding
        else 0.0,
        "partner_share_of_burn": float(by.get("partner", 0) / burned) if burned else 0.0,
        "members_with_balance": int((members["balance_rt"] > 0).sum()),
    }


def health_score(k: dict[str, float]) -> tuple[float, pd.DataFrame]:
    """0-100: healthy economies burn about what they issue, break little and spread liability."""
    parts = pd.DataFrame(
        [
            {
                "component": "Burn vs issue (target 0.9-1.1)",
                "score": 100 * max(0.0, 1 - abs(k["burn_to_earn_12m"] - 1.0) / 0.5),
                "weight": 0.35,
            },
            {
                "component": "Breakage (lower is better, 0% -> 100, 20% -> 0)",
                "score": 100 * max(0.0, 1 - k["breakage_rate_12m"] / 0.20),
                "weight": 0.25,
            },
            {
                "component": "Months of liability (6 -> 100, 24 -> 0)",
                "score": 100 * float(np.clip((24 - k["months_of_liability"]) / 18, 0, 1)),
                "weight": 0.20,
            },
            {
                "component": "Concentration: top 10% of members (40% -> 100, 80% -> 0)",
                "score": 100 * float(np.clip((0.8 - k["top10pct_liability_share"]) / 0.4, 0, 1)),
                "weight": 0.20,
            },
        ]
    )
    return float((parts["score"] * parts["weight"]).sum()), parts.round(1)


def redemption_forecast(monthly: pd.DataFrame, months: int = 6) -> pd.DataFrame:
    """Seasonal-naive x trend: same month last year scaled by the last-12-months growth."""
    m = monthly.set_index("month")
    full = m
    last12, prev12 = full["burned"].iloc[-12:].sum(), full["burned"].iloc[-24:-12].sum()
    growth = last12 / prev12 if prev12 else 1.0
    start = full.index[-1]
    rows = []
    for i in range(1, months + 1):
        mo = start + pd.DateOffset(months=i)
        ly = mo - pd.DateOffset(years=1)
        base = full["burned"].get(ly, full["burned"].iloc[-12:].mean())
        rows.append({"month": mo, "burned_forecast": float(base * growth)})
    return pd.DataFrame(rows)


def what_if(
    k: dict[str, float], earn_promo_pct: float = 0.0, expiry_change_months: int = 0
) -> dict[str, float]:
    """Rough 12-month effect of an earn promotion or an expiry change on liability and breakage.

    Assumptions (stated in the UI): promo tokens are redeemed at the current burn-to-earn rate;
    each extra month of validity cuts breakage by 1/24 of its current level.
    """
    extra_issue = k["issued_12m_rt"] * earn_promo_pct
    breakage = k["breakage_rate_12m"] * max(0.0, 1 - expiry_change_months / 24)
    extra_burn = extra_issue * min(k["burn_to_earn_12m"], 1.0)
    liability = (
        k["liability_rt"]
        + extra_issue
        - extra_burn
        + (k["breakage_rate_12m"] - breakage) * k["issued_12m_rt"]
    )
    return {
        "liability_rt": liability,
        "breakage_rate": breakage,
        "liability_change_rt": liability - k["liability_rt"],
    }
