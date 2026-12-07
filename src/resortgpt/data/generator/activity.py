"""Exchange requests and loyalty events."""

from __future__ import annotations

import numpy as np
import pandas as pd

from resortgpt.common.config import DataConfig

TIER_ORDER = ["Silver", "Gold", "Platinum"]


def make_exchanges(
    cfg: DataConfig, members: pd.DataFrame, resorts: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Owners trading their ownership week for another resort or a partner brand."""
    start = pd.Timestamp(cfg.dates.history_start)
    end = pd.Timestamp(cfg.dates.cutoff)
    years = (end - start).days / 365.25
    n_req = rng.poisson(cfg.exchanges.requests_per_member_per_year * years, size=len(members))
    idx = np.repeat(np.arange(len(members)), n_req)
    m = members.iloc[idx].reset_index(drop=True)
    n = len(m)
    lo = np.maximum((m["join_date"] - start).dt.days.clip(lower=0).to_numpy(), 0)
    span = (end - start).days
    req_off = lo + (rng.random(n) * np.maximum(span - lo, 1)).astype(int)
    request_date = start + pd.to_timedelta(req_off, unit="D")
    travel = request_date + pd.to_timedelta(rng.integers(30, 300, size=n), unit="D")
    travel = travel - pd.to_timedelta((travel.day_of_week - 5) % 7, unit="D")  # Saturdays

    is_partner = rng.random(n) < cfg.exchanges.partner_share
    to_resort = rng.choice(resorts["resort_id"].to_numpy(), size=n)
    same = to_resort == m["home_resort_id"].to_numpy()
    to_resort[same] = rng.choice(resorts["resort_id"].to_numpy(), size=int(same.sum()))
    status = rng.choice(["confirmed", "denied", "cancelled"], size=n, p=[0.7, 0.15, 0.15])
    pending = travel > end
    status = np.where(pending & (status == "confirmed"), "pending", status)

    df = pd.DataFrame(
        {
            "exchange_id": [f"X{i:07d}" for i in range(1, n + 1)],
            "member_id": m["member_id"].to_numpy(),
            "request_date": request_date,
            "from_resort_id": m["home_resort_id"].to_numpy(),
            "ownership_week": m["ownership_week"].to_numpy(),
            "to_resort_id": np.where(is_partner, None, to_resort),
            "partner_brand": np.where(is_partner,
                                      rng.choice(cfg.resorts.partner_brands, size=n), None),
            "travel_week_start": travel,
            "status": status,
            "fee_rt": (rng.integers(3, 9, size=n) * 50),
        }
    )
    return df.sort_values(["request_date", "exchange_id"]).reset_index(drop=True)


def make_loyalty_events(
    cfg: DataConfig, members: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Enrollment for every member, plus tier upgrades and manual point adjustments."""
    start = pd.Timestamp(cfg.dates.history_start)
    end = pd.Timestamp(cfg.dates.cutoff)
    upgr = members[(members["tier"] != "Silver") & (rng.random(len(members)) < 0.25)
                   & (members["join_date"] < end)]
    upgraded = set(upgr["member_id"])
    rows = [
        dict(member_id=r.member_id, ts=r.join_date, event="enrollment", points=0,
             from_tier=None,
             to_tier=TIER_ORDER[TIER_ORDER.index(r.tier) - 1] if r.member_id in upgraded
             else r.tier)
        for r in members.itertuples(index=False)
    ]
    for r in upgr.itertuples(index=False):
        lo = max(start, r.join_date)
        ts = lo + pd.Timedelta(days=int(rng.integers(0, (end - lo).days)))
        prev = TIER_ORDER[TIER_ORDER.index(r.tier) - 1]
        rows.append(dict(member_id=r.member_id, ts=ts, event="tier_upgrade",
                         points=int(r.ownership_points), from_tier=prev, to_tier=r.tier))
    adj = members[rng.random(len(members)) < 0.05]
    for r in adj.itertuples(index=False):
        lo = max(start, r.join_date)
        if lo >= end:
            continue
        ts = lo + pd.Timedelta(days=int(rng.integers(0, (end - lo).days)))
        rows.append(dict(member_id=r.member_id, ts=ts, event="points_adjustment",
                         points=int(rng.integers(-5, 11) * 100), from_tier=None, to_tier=None))
    df = pd.DataFrame(rows).sort_values(["ts", "member_id"]).reset_index(drop=True)
    df.insert(0, "event_id", [f"L{i:07d}" for i in range(1, len(df) + 1)])
    return df
