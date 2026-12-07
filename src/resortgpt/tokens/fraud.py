"""Domain 3 fraud detection: explainable rules + Isolation Forest, ranked into cases.

One rule per pattern a token programme sees (account takeover, dormant drain, structuring under
the review threshold, transfer rings, partner collusion, point farming) plus velocity and a
member-relative amount z-score. An Isolation Forest fitted on earlier activity catches the
unusual rest. Every alert carries plain-English reason codes. The hidden labels are joined only
after scoring, on the last 12 months (``test_start``), to report precision / recall.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from resortgpt.tokens.data_loader import TokenData, txn_fraud_truth

REASONS = {
    "takeover": "Balance drained from a new device",
    "dormant_drain": "Dormant account suddenly drained",
    "structuring": "Repeated redemptions just under the review threshold",
    "ring_transfer": "Gift transfers funnelled into one account",
    "partner_round": "Repeated round-number redemptions at one partner",
    "point_farming": "Points earned on a booking cancelled within a day",
    "velocity": "Many outflows in 24 hours",
    "amount_anomaly": "Amount far above the member's normal",
    "iforest": "Unusual pattern (machine-learning anomaly)",
}


def _rolling_sum(tx: pd.DataFrame, col: str, window: str) -> np.ndarray:
    """Per-member time-window sum; ``tx`` must be sorted by member_id, ts."""
    r = tx[["member_id", "ts", col]].groupby("member_id", sort=True).rolling(window, on="ts")[col].sum()
    return r.to_numpy()


def features(d: TokenData, rules: dict) -> pd.DataFrame:
    tx = d.tx.sort_values(["member_id", "ts", "txn_id"], kind="stable").reset_index(drop=True)
    g = tx.groupby("member_id")
    bal = tx["balance_before"].clip(lower=0)
    tx["drain_pct"] = np.where(tx["is_outflow"] & (bal > 0), tx["amount_rt"] / bal.replace(0, np.nan), 0.0)
    tx["days_since_prev"] = g["ts"].diff().dt.total_seconds().div(86400).fillna(0)
    seen_before = g.cumcount() > 0
    tx["new_device"] = (
        seen_before & tx["device_id"].notna() & (tx.groupby(["member_id", "device_id"]).cumcount() == 0)
    )
    home = d.members.set_index("member_id")["home_country"]
    tx["foreign_ip"] = tx["ip_country"].notna() & (tx["ip_country"] != tx["member_id"].map(home))
    tx["out_n"] = tx["is_outflow"].astype(float)
    tx["outflows_24h"] = _rolling_sum(tx, "out_n", f"{rules['velocity_window_hours']}h")
    thr = rules["structuring_threshold_rt"]
    tx["near_thr"] = (
        (tx["type"] == "redeem")
        & (tx["amount_rt"] >= thr * rules["structuring_band_lower"])
        & (tx["amount_rt"] < thr)
    ).astype(float)
    tx["near_thr_n"] = _rolling_sum(tx, "near_thr", rules["structuring_window"])
    # Bursts: a member's outflows chained less than an hour apart. Each burst gets the share of the
    # balance it drained, whether it used a new device / foreign IP, and how long the member had
    # been silent before it (system entries such as grants and expiries are not activity).
    active = tx["channel"].astype(str) != "system"
    prev_active = tx.assign(_a=tx["ts"].where(active)).groupby("member_id")["_a"].shift()
    prev_active = prev_active.groupby(tx["member_id"]).ffill()
    o = tx[tx["is_outflow"]]
    new = (o["member_id"] != o["member_id"].shift()) | (o["ts"].diff() > pd.Timedelta(hours=1))
    burst = new.cumsum()
    bg = o.groupby(burst)
    start_bal = bg["balance_before"].transform("first").clip(lower=0)
    tx["drain_1h"] = 0.0
    tx.loc[o.index, "drain_1h"] = (bg["amount_rt"].transform("sum") / np.maximum(start_bal, 1)).clip(upper=1)
    tx["new_device_1h"] = False
    tx.loc[o.index, "new_device_1h"] = bg["new_device"].transform("any")
    tx["foreign_ip"] = tx["foreign_ip"].copy()
    tx.loc[o.index, "foreign_ip"] = bg["foreign_ip"].transform("any")
    gap = (o["ts"] - prev_active.loc[o.index]).dt.total_seconds().div(86400).fillna(0)
    tx["idle_days"] = 0.0
    tx.loc[o.index, "idle_days"] = gap.groupby(burst).transform("first")
    # amount vs the member's own previous 90 days of outflows
    out_amt = tx["amount_rt"].where(tx["is_outflow"]).astype(float)
    tx["_oa"] = out_amt
    roll = (
        tx[["member_id", "ts", "_oa"]]
        .groupby("member_id")
        .rolling("90D", on="ts", closed="left", min_periods=5)["_oa"]
    )
    mu, sd = roll.mean().to_numpy(), roll.std().to_numpy()
    tx["amount_z"] = np.where(tx["is_outflow"], (tx["amount_rt"] - mu) / np.where(sd > 0, sd, np.nan), np.nan)
    return tx.drop(columns=["_oa"])


def apply_rules(tx: pd.DataFrame, d: TokenData, rules: dict) -> pd.DataFrame:
    out = tx["is_outflow"]
    tx["takeover"] = (
        out & (tx["drain_1h"] >= rules["takeover_drain_pct"]) & tx["foreign_ip"] & tx["new_device_1h"]
    )
    tx["dormant_drain"] = (
        out & (tx["idle_days"] >= rules["dormant_days"]) & (tx["drain_1h"] >= rules["dormant_drain_pct"])
    )
    tx["structuring"] = (tx["near_thr"] > 0) & (tx["near_thr_n"] >= rules["structuring_min_count"])

    # Transfer rings: an account receiving gifts from several accounts within a month.
    tin = (tx["type"] == "transfer_in").astype(float)
    tx["_tin"] = tin
    tx["gifts_in_window"] = _rolling_sum(tx, "_tin", rules["ring_window"])
    sinks = set(tx.loc[(tin > 0) & (tx["gifts_in_window"] >= rules["ring_min_senders"]), "member_id"])
    senders = set(tx.loc[(tx["type"] == "transfer_out") & tx["counterparty_id"].isin(sinks), "member_id"])
    tx["ring_transfer"] = (
        ((tx["type"] == "transfer_in") & tx["member_id"].isin(sinks))
        | ((tx["type"] == "transfer_out") & tx["counterparty_id"].isin(sinks))
        | ((tx["subtype"] == "signup_bonus") & tx["member_id"].isin(senders))
    )

    # Partner collusion: a member's partner redemptions are mostly round 500s at one partner.
    p = tx[tx["type"] == "partner"].assign(round_=lambda x: x["amount_rt"] % 500 == 0)
    stats = p.groupby("member_id").agg(
        n=("round_", "size"), share=("round_", "mean"), partners=("partner_id", "nunique")
    )
    sus = stats[
        (stats["n"] >= rules["partner_min_txns"]) & (stats["share"] >= rules["partner_round_share"])
    ].index
    tx["partner_round"] = (tx["type"] == "partner") & tx["member_id"].isin(sus) & (tx["amount_rt"] % 500 == 0)

    # Point farming: points earned on a booking that was cancelled within a day of being made.
    b = d.bookings.dropna(subset=["cancel_date"])
    quick = b.loc[
        (b["cancel_date"] - b["booking_date"]).dt.days <= rules["farming_cancel_days"], "booking_id"
    ]
    tx["point_farming"] = (tx["type"] == "earn") & tx["booking_id"].isin(set(quick))

    tx["velocity"] = out & (tx["outflows_24h"] > rules["velocity_max_outflows"])
    tx["amount_anomaly"] = out & (tx["amount_z"] > rules["amount_zscore"])
    return tx.drop(columns=["_tin"])


def isolation_forest(tx: pd.DataFrame, rules: dict, test_start: pd.Timestamp) -> pd.DataFrame:
    num = tx[
        [
            "amount_rt",
            "balance_before",
            "drain_pct",
            "drain_1h",
            "idle_days",
            "days_since_prev",
            "outflows_24h",
            "near_thr_n",
            "gifts_in_window",
        ]
    ].astype(float)
    num = num.assign(
        log_amount=np.log1p(tx["amount_rt"]),
        hour=tx["ts"].dt.hour,
        new_device=tx["new_device"].astype(float),
        foreign_ip=tx["foreign_ip"].astype(float),
        amount_z=tx["amount_z"].clip(-10, 10).fillna(0),
    )
    cat = pd.get_dummies(tx[["type", "channel"]].astype(str), dtype=float)
    X = pd.concat([num.fillna(0), cat], axis=1)
    p = rules["iforest"]
    model = IsolationForest(
        n_estimators=p["n_estimators"],
        contamination=p["contamination"],
        random_state=p["random_state"],
        n_jobs=-1,
    )
    model.fit(X[tx["ts"] < test_start])  # fitted only on earlier activity
    tx["iforest_score"] = -model.decision_function(X)
    tx["iforest"] = model.predict(X) == -1
    return tx


def score(tx: pd.DataFrame, rules: dict) -> pd.DataFrame:
    w = rules["weights"]
    tx["risk_score"] = sum(tx[c].astype(int) * wt for c, wt in w.items()).clip(upper=100)
    flags = tx[list(w)].to_numpy()
    names = np.array([REASONS[c] for c in w])
    tx["reasons"] = ["; ".join(names[f]) for f in flags]
    tx["is_alert"] = tx["risk_score"] >= rules["alert_score"]
    tx["risk_tier"] = pd.cut(
        tx["risk_score"], [-1, 24, 49, 79, 100], labels=["Low", "Medium", "High", "Critical"]
    )
    return tx


def cases(tx: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """One case per member with alerts, ranked by dollars at risk."""
    a = tx[tx["is_alert"]]
    if a.empty:
        return pd.DataFrame()
    c = a.groupby("member_id").agg(
        alerts=("txn_id", "size"),
        max_score=("risk_score", "max"),
        usd_at_risk=("usd_value", "sum"),
        first_seen=("ts", "min"),
        last_seen=("ts", "max"),
        reasons=("reasons", lambda s: "; ".join(sorted({r for x in s for r in x.split("; ") if r}))),
    )
    m = members.set_index("member_id")[["tier", "home_country", "balance_rt"]]
    return c.join(m).sort_values(["usd_at_risk", "max_score"], ascending=False).reset_index()


def evaluate(
    tx: pd.DataFrame, truth: pd.Series, test_start: pd.Timestamp, rules: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Precision / recall on the test window, per method and per fraud type (labels used only here)."""
    m = (tx["ts"] >= test_start).to_numpy()
    y = truth.notna().to_numpy()[m].astype(int)
    usd = tx["usd_value"].to_numpy()[m]
    rule_cols = [c for c in rules["weights"] if c != "iforest"]
    methods = {
        "Rules only": (tx[rule_cols].any(axis=1).to_numpy()[m], tx[rule_cols].sum(axis=1).to_numpy()[m]),
        "Isolation Forest only": (tx["iforest"].to_numpy()[m], tx["iforest_score"].to_numpy()[m]),
        "Combined risk score": (tx["is_alert"].to_numpy()[m], tx["risk_score"].to_numpy()[m]),
    }
    rows = []
    for name, (pred, s) in methods.items():
        pred = pred.astype(int)
        rows.append(
            {
                "method": name,
                "precision": precision_score(y, pred, zero_division=0),
                "recall": recall_score(y, pred, zero_division=0),
                "f1": f1_score(y, pred, zero_division=0),
                "pr_auc": average_precision_score(y, s) if y.any() else np.nan,
                "alerts": int(pred.sum()),
                "fraud_caught": int((pred & y).sum()),
                "usd_fraud_caught": float(usd[(pred == 1) & (y == 1)].sum()),
                "usd_fraud_total": float(usd[y == 1].sum()),
            }
        )
    t = truth[m]
    alert = tx["is_alert"].to_numpy()[m]
    by_type = (
        pd.DataFrame({"fraud_type": t.to_numpy(), "caught": alert})
        .dropna(subset=["fraud_type"])
        .groupby("fraud_type")["caught"]
        .agg(["size", "sum", "mean"])
        .rename(columns={"size": "fraud_txns", "sum": "caught", "mean": "recall"})
        .reset_index()
    )
    return pd.DataFrame(rows), by_type


def run(d: TokenData, cfg: dict, fraud_labels: pd.DataFrame | None = None) -> dict:
    rules, test_start = cfg["fraud_rules"], pd.Timestamp(cfg["test_start"])
    tx = score(isolation_forest(apply_rules(features(d, rules), d, rules), rules, test_start), rules)
    out = {"tx": tx, "cases": cases(tx, d.members)}
    if fraud_labels is not None:
        out["eval"], out["by_type"] = evaluate(tx, txn_fraud_truth(tx, fraud_labels), test_start, rules)
    return out
