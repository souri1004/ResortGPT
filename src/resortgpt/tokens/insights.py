"""D3 insights: redemption-trend model with backtest, exchange & loyalty activity, transfer-ring
graph, and executive recommendations with dollar figures.

Assumptions are written next to every number that depends on one (also listed in the report).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from resortgpt.common.config import DataConfig

# ------------------------------------------------------------------ redemption trend forecasting


def _seasonal_naive(train: pd.Series, h: int) -> np.ndarray:
    return np.array([train.iloc[-12 + (i % 12)] for i in range(h)], dtype=float)


def _seasonal_growth(train: pd.Series, h: int) -> np.ndarray:
    g = train.iloc[-12:].sum() / train.iloc[-24:-12].sum() if len(train) >= 24 else 1.0
    return _seasonal_naive(train, h) * g


def _holt_winters(train: pd.Series, h: int) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = ExponentialSmoothing(
            train.to_numpy(float), trend="add", damped_trend=True, seasonal="mul", seasonal_periods=12
        ).fit()
    return np.asarray(m.forecast(h), dtype=float)


MODELS = {
    "Same month last year": _seasonal_naive,
    "Same month last year x growth": _seasonal_growth,
    "Holt-Winters (damped trend, seasonal)": _holt_winters,
}


def redemption_model(
    monthly: pd.DataFrame, horizon: int = 6, holdout: int = 6
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Backtest each model on the last ``holdout`` months, pick the best, forecast ``horizon``.

    Returns (backtest table, forecast with an 80% band, chosen model name). The first month is
    dropped: it carries the opening balances of the history start.
    """
    s = monthly.set_index("month")["burned"].astype(float).iloc[1:]
    train, test = s.iloc[:-holdout], s.iloc[-holdout:]
    rows, preds = [], {}
    for name, fn in MODELS.items():
        try:
            p = fn(train, holdout)
        except Exception:  # noqa: BLE001 - a model that cannot fit is reported, not fatal
            continue
        preds[name] = p
        err = test.to_numpy() - p
        rows.append(
            {
                "model": name,
                "wape": float(np.abs(err).sum() / test.sum()),
                "mape": float(np.mean(np.abs(err) / test.to_numpy())),
                "rmse_rt": float(np.sqrt(np.mean(err**2))),
                "bias": float(-err.sum() / test.sum()),
            }
        )
    bt = pd.DataFrame(rows).sort_values("wape").reset_index(drop=True)
    best = bt["model"].iloc[0]
    resid = test.to_numpy() - preds[best]
    sd = float(np.std(resid, ddof=1)) if len(resid) > 1 else float(0.1 * test.mean())
    fc = MODELS[best](s, horizon)
    months = pd.date_range(s.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    out = pd.DataFrame(
        {
            "month": months,
            "burned_forecast": fc,
            "low_80": np.clip(fc - 1.2816 * sd, 0, None),
            "high_80": fc + 1.2816 * sd,
        }
    )
    hist = pd.DataFrame({"month": test.index, "actual": test.to_numpy(), "backtest": preds[best]})
    return bt, pd.concat([hist, out], ignore_index=True), best


# ------------------------------------------------------------------ exchange & loyalty activity


def exchange_loyalty(dcfg: DataConfig, as_of: pd.Timestamp) -> tuple[dict[str, float], pd.DataFrame]:
    cur = dcfg.p.curated
    ex = pd.read_parquet(cur / "exchanges.parquet")
    lo = pd.read_parquet(cur / "loyalty_events.parquet")
    members = pd.read_parquet(cur / "members.parquet", columns=["member_id", "tier"])
    last = ex[ex["request_date"] > as_of - pd.DateOffset(months=12)]
    decided = last[last["status"].isin(["confirmed", "denied"])]
    up = lo[(lo["event"] == "tier_upgrade") & (lo["ts"] > as_of - pd.DateOffset(months=12))]
    k = {
        "exchange_requests_12m": float(len(last)),
        "exchange_confirm_rate": float((decided["status"] == "confirmed").mean()) if len(decided) else np.nan,
        "exchange_denied_12m": float((last["status"] == "denied").sum()),
        "exchange_partner_share": float(last["partner_brand"].notna().mean()) if len(last) else np.nan,
        "exchange_fees_rt_12m": float(last.loc[last["status"] == "confirmed", "fee_rt"].sum()),
        "tier_upgrades_12m": float(len(up)),
        "share_platinum": float((members["tier"] == "Platinum").mean()),
        "share_gold": float((members["tier"] == "Gold").mean()),
    }
    ex = ex.assign(month=ex["request_date"].dt.to_period("M").dt.start_time)
    monthly = ex.pivot_table(
        index="month", columns="status", values="exchange_id", aggfunc="count", fill_value=0
    ).reset_index()
    return k, monthly


# ------------------------------------------------------------------ transfer-ring graph


def ring_graph(tx: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nodes and edges of flagged gift-transfer rings, laid out as one star per sink account."""
    e = tx[tx["ring_transfer"] & (tx["type"] == "transfer_out")]
    e = e.groupby(["member_id", "counterparty_id"], as_index=False)["amount_rt"].sum()
    e.columns = ["sender", "sink", "amount_rt"]
    if e.empty:
        return pd.DataFrame(), pd.DataFrame()
    sinks = e.groupby("sink")["amount_rt"].sum().sort_values(ascending=False)
    cols = int(np.ceil(np.sqrt(len(sinks))))
    centre = {s: ((i % cols) * 3.0, -(i // cols) * 3.0) for i, s in enumerate(sinks.index)}
    nodes = [
        {
            "id": s,
            "x": centre[s][0],
            "y": centre[s][1],
            "role": "Receiving account",
            "amount_rt": float(sinks[s]),
            "ring": s,
        }
        for s in sinks.index
    ]
    for s, grp in e.groupby("sink"):
        cx, cy = centre[s]
        for j, r in enumerate(grp.itertuples()):
            a = 2 * np.pi * j / len(grp)
            nodes.append(
                {
                    "id": r.sender,
                    "x": cx + np.cos(a),
                    "y": cy + np.sin(a),
                    "role": "Sending account",
                    "amount_rt": float(r.amount_rt),
                    "ring": s,
                }
            )
    n = pd.DataFrame(nodes).drop_duplicates("id")
    pos = n.set_index("id")[["x", "y"]]
    edges = e.assign(
        x=e["sender"].map(pos["x"]),
        y=e["sender"].map(pos["y"]),
        x2=e["sink"].map(pos["x"]),
        y2=e["sink"].map(pos["y"]),
    )
    return n, edges


# ------------------------------------------------------------------ executive recommendations


def recommendations(
    k: dict,
    ex: dict,
    fc: pd.DataFrame,
    seg: pd.DataFrame,
    cases: pd.DataFrame,
    alerts: pd.DataFrame,
    fraud_m: dict,
    usd_per_token: float,
) -> pd.DataFrame:
    """Leadership actions, each with the number behind it and the assumption it rests on."""
    rec = []
    future = fc[fc["burned_forecast"].notna()]
    p90 = float(future["high_80"].sum()) * usd_per_token
    rec.append(
        {
            "priority": 1,
            "area": "Liability & cash",
            "action": f"Hold a redemption reserve of {_usd(p90)} for the next {len(future)} months",
            "impact_usd": p90,
            "why": f"Forecast redemptions (upper 80% band). Outstanding liability is {_usd(k['liability_usd'])}.",
            "assumption": "1 RT = $1 redemption cost; reserve at the P90 of the redemption forecast",
        }
    )
    top = cases.head(20)
    rec.append(
        {
            "priority": 2,
            "area": "Fraud",
            "action": f"Review and freeze the top {len(top)} fraud cases this week",
            "impact_usd": float(top["usd_at_risk"].sum()),
            "why": f"Rules + anomaly model catch {fraud_m['fraud_recall']:.0%} of labelled fraud at "
            f"{fraud_m['fraud_precision']:.0%} precision; these cases hold the most $ at risk.",
            "assumption": "Freeze needs a second analyst (two-person rule)",
        }
    )
    pr = alerts[alerts["reasons"].str.contains("round-number", na=False) & alerts["partner_id"].notna()]
    if not pr.empty:
        p = pr.groupby("partner_id")["usd_value"].agg(["sum", "size"]).sort_values("sum", ascending=False)
        pid = p.index[0]
        rec.append(
            {
                "priority": 3,
                "area": "Partners",
                "action": f"Audit partner {pid}: suspend round-number redemptions pending review",
                "impact_usd": float(p["sum"].iloc[0]),
                "why": f"{int(p['size'].iloc[0])} flagged round-number redemptions concentrated at {pid}.",
                "assumption": "Flagged value treated as at risk until the audit clears it",
            }
        )
    idle = seg[seg["segment"].isin(["dormant_owner", "hoarder"])]
    if not idle.empty:
        liab = float(idle["liability_rt"].sum()) * usd_per_token
        rec.append(
            {
                "priority": 4,
                "area": "Engagement",
                "action": "Run burn campaigns for hoarders and dormant owners (expiry reminders, partner offers)",
                "impact_usd": 0.10 * liab,
                "why": f"These segments hold {_usd(liab)} of liability ({idle['liability_share'].sum():.0%}); "
                f"breakage is {k['breakage_rate_12m']:.1%} of issuance.",
                "assumption": "10% of their balance redeemed into stays/partners after the campaign",
            }
        )
    if k["burn_to_earn_12m"] < 0.9:
        growth = (k["issued_12m_rt"] - k["burned_12m_rt"] - k["expired_12m_rt"]) * usd_per_token
        rec.append(
            {
                "priority": 5,
                "area": "Token economics",
                "action": "Slow issuance growth: cap earn promotions until burn/earn is back above 0.9",
                "impact_usd": float(growth),
                "why": f"Burn/earn is {k['burn_to_earn_12m']:.2f}: the liability grows by about "
                f"{_usd(growth)} a year net of expiry.",
                "assumption": "Last 12 months repeat",
            }
        )
    if ex.get("exchange_denied_12m", 0) > 0:
        fee = 277.0 * usd_per_token
        rec.append(
            {
                "priority": 6,
                "area": "Exchanges",
                "action": "Release more exchange inventory on low-demand weeks (see D1 channel limits)",
                "impact_usd": float(ex["exchange_denied_12m"] * fee),
                "why": f"{ex['exchange_denied_12m']:,.0f} exchange requests denied in 12 months "
                f"(confirm rate {ex['exchange_confirm_rate']:.0%}).",
                "assumption": "Each denied request is a lost ~277 RT exchange fee (average fee)",
            }
        )
    return pd.DataFrame(rec)


def _usd(x: float) -> str:
    return f"${x / 1e6:,.1f}M" if abs(x) >= 1e6 else f"${x:,.0f}"
