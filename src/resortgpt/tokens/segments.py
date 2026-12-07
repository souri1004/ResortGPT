"""Member segments from token behaviour (K-means, k=5), each with a suggested campaign.

Clusters are named from their centres with simple rules (no labels), then the hidden personas
are used only to report how well the segments recover them (purity, adjusted Rand index).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from resortgpt.tokens.data_loader import TokenData

# Balance is taken relative to what the member earns, so large owners are not a segment by size.
FEATURES = [
    "balance_per_earn",
    "purchases_per_yr",
    "redeems_per_yr",
    "partner_share",
    "months_idle",
    "burn_to_earn",
]


def member_features(d: TokenData, years: float = 2.0) -> pd.DataFrame:
    tx = d.tx[d.tx["ts"] > d.as_of - pd.DateOffset(years=int(years))]
    by = tx.pivot_table(index="member_id", columns="type", values="amount_rt", aggfunc="sum", fill_value=0)
    n = tx.pivot_table(index="member_id", columns="type", values="txn_id", aggfunc="count", fill_value=0)
    for c in ["earn", "purchase", "redeem", "partner", "refund"]:
        by[c] = by.get(c, 0)
        n[c] = n.get(c, 0)
    own = d.tx[d.tx["channel"].astype(str) != "system"].groupby("member_id")["ts"].max()
    f = pd.DataFrame(index=d.members["member_id"])
    f["balance_rt"] = d.members.set_index("member_id")["balance_rt"]
    f["earn_per_yr"] = by["earn"].reindex(f.index).fillna(0) / years
    f["purchases_per_yr"] = n["purchase"].reindex(f.index).fillna(0) / years
    f["redeems_per_yr"] = (n["redeem"] + n["partner"]).reindex(f.index).fillna(0) / years
    burn = (by["redeem"] - by["refund"] + by["partner"]).reindex(f.index).fillna(0)
    f["partner_share"] = (
        (by["partner"].reindex(f.index).fillna(0) / burn.replace(0, np.nan)).fillna(0).clip(0, 1)
    )
    f["months_idle"] = ((d.as_of - own.reindex(f.index)).dt.days / 30.4).fillna(60).clip(0, 60)
    issued = (by["earn"] + by["purchase"]).reindex(f.index).fillna(0)
    f["burn_to_earn"] = (burn / issued.replace(0, np.nan)).fillna(0).clip(0, 3)
    f["balance_per_earn"] = f["balance_rt"] / (f["earn_per_yr"] + 1)
    return f


def _name(centres: pd.DataFrame) -> dict[int, str]:
    """Greedy rule-based naming from cluster centres (original units)."""
    left, names = list(centres.index), {}
    for persona, col, pick in [
        ("partner_explorer", "partner_share", "max"),
        ("dormant_owner", "months_idle", "max"),
        ("deal_hunter", "purchases_per_yr", "max"),
        ("hoarder", "burn_to_earn", "min"),
    ]:
        c = centres.loc[left, col]
        k = int(c.idxmax() if pick == "max" else c.idxmin())
        names[k] = persona
        left.remove(k)
    for k in left:
        names[k] = "loyal_redeemer"
    return names


def segment(d: TokenData, cfg: dict, personas: pd.DataFrame | None = None) -> dict:
    sc = cfg["segments"]
    f = member_features(d)
    X = StandardScaler().fit_transform(np.log1p(f[FEATURES].clip(lower=0)))
    km = KMeans(n_clusters=sc["k"], n_init=10, random_state=sc["random_state"]).fit(X)
    f["cluster"] = km.labels_
    names = _name(f.groupby("cluster")[FEATURES].mean())
    f["segment"] = f["cluster"].map(names)
    summary = (
        f.groupby("segment")
        .agg(
            members=("cluster", "size"),
            liability_rt=("balance_rt", "sum"),
            avg_balance=("balance_rt", "mean"),
            redeems_per_yr=("redeems_per_yr", "mean"),
            purchases_per_yr=("purchases_per_yr", "mean"),
            partner_share=("partner_share", "mean"),
            months_idle=("months_idle", "mean"),
        )
        .reset_index()
    )
    summary["liability_share"] = summary["liability_rt"] / summary["liability_rt"].sum()
    summary["campaign"] = summary["segment"].map(sc["campaigns"])
    out = {"members": f.reset_index(), "summary": summary.sort_values("liability_rt", ascending=False)}
    if personas is not None:
        truth = personas.set_index("member_id")["persona"].reindex(f.index)
        ok = truth.notna()
        out["quality"] = {
            "purity": float((f.loc[ok, "segment"] == truth[ok]).mean()),
            "adjusted_rand": float(adjusted_rand_score(truth[ok], f.loc[ok, "segment"])),
        }
        out["crosstab"] = pd.crosstab(f.loc[ok, "segment"], truth[ok])
    return out
