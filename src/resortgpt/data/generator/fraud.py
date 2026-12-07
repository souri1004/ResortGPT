"""Fraud scenario planning.

Six labelled patterns are injected. They are *not* removed by cleaning: they look like valid
records and are left for the D3 detection models. Labels are written to ``data/labels`` only.

1. account_takeover      - new device + foreign IP, 90-100% of balance drained within an hour
2. token_farming_ring    - fresh accounts get sign-up bonuses and funnel them to one sink
3. structuring           - many redemptions just under the manual-review threshold
4. partner_collusion     - one partner receives abnormal, round-number redemptions
5. dormant_reactivation  - 13+ months of silence, then the balance is drained
6. booking_point_farming - bookings made only to earn points, cancelled within a day
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from faker import Faker

from resortgpt.common.config import DataConfig
from resortgpt.data.generator.tokens import DAY, TXN_COLUMNS, TokenPlan, _sec


def plan_token_scenarios(
    cfg: DataConfig, members: pd.DataFrame, rng: np.random.Generator
) -> TokenPlan:
    """Pick disjoint victim/actor sets for in-ledger fraud, plus normal gift transfers."""
    fc = cfg.fraud
    start_s, end_s = _sec(cfg.dates.history_start), _sec(cfg.dates.cutoff)
    hist_start = pd.Timestamp(cfg.dates.history_start)
    ids = members["member_id"].to_numpy()
    veteran = members["join_date"] < hist_start - pd.Timedelta(days=365)
    rich = members["ownership_points"] >= members["ownership_points"].median()
    # Takeover / dormant-drain victims are accounts that sit on large balances.
    holders = members["_persona"].isin(["hoarder", "dormant_owner"])
    target = veteran & rich & holders
    pool = list(rng.permutation(members.loc[target, "member_id"].to_numpy()))
    others = list(rng.permutation(members.loc[~target, "member_id"].to_numpy()))

    def take(n: int, from_pool: list[str]) -> list[str]:
        n = min(n, len(from_pool))
        out = from_pool[:n]
        del from_pool[:n]
        return out

    plan = TokenPlan()

    def add(mid: str, spec: dict) -> None:
        plan.scenarios.setdefault(mid, []).append(spec)

    for mid in take(fc.account_takeover["members"], pool):
        add(mid, dict(kind="ato", ts=int(rng.integers(end_s - 540 * DAY, end_s - 7 * DAY))))
    dm = fc.dormant_reactivation["dormant_months"]
    earliest = start_s + int((dm * 30.5 + 30) * DAY)
    for mid in take(fc.dormant_reactivation["members"], pool):
        ts = int(rng.integers(earliest, end_s - 7 * DAY))
        add(mid, dict(kind="dormant", ts=ts, dormant_from=ts - int(dm * 30.5 * DAY)))
    lo, hi = fc.structuring["txns"]
    for mid in take(fc.structuring["members"], pool + others):
        if mid in pool:
            pool.remove(mid)
        else:
            others.remove(mid)
        add(mid, dict(kind="structuring", ts=int(rng.integers(end_s - 365 * DAY, end_s - 5 * DAY)),
                      n=int(rng.integers(lo, hi + 1))))
    remaining = pool + others
    rng.shuffle(remaining)
    for mid in take(fc.partner_collusion["members"], remaining):
        add(mid, dict(kind="collusion", ts=end_s - 365 * DAY,
                      partner_id=fc.partner_collusion["partner_id"]))

    # Normal family gifting: disjoint sender / receiver sets, untouched by fraud.
    clean = [m for m in ids if m not in plan.scenarios]
    clean = list(rng.permutation(clean))
    n_send = int(len(ids) * cfg.tokens.transfer_senders_share)
    plan.senders = set(clean[:n_send])
    plan.receivers = clean[n_send:n_send * 3]
    plan.farmers = clean[n_send * 3:n_send * 3 + fc.booking_point_farming["members"]]
    return plan


def make_point_farming_bookings(
    cfg: DataConfig,
    plan: TokenPlan,
    resorts: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Bookings created only to collect points, cancelled within a day.

    The loyalty system credits points at booking time for these, and the credit is never
    reversed - the earn rows are added to ``plan.extra_earns``.
    """
    fc = cfg.fraud.booking_point_farming
    end = pd.Timestamp(cfg.dates.cutoff)
    rows = []
    for mid in plan.farmers:
        n = int(rng.integers(fc["bookings"][0], fc["bookings"][1] + 1))
        burst = end - pd.Timedelta(days=int(rng.integers(20, 400)))
        res = resorts.sample(1, random_state=int(rng.integers(1 << 31))).iloc[0]
        for _ in range(n):
            bdate = burst + pd.Timedelta(days=int(rng.integers(0, 21)))
            ci = bdate + pd.Timedelta(days=int(rng.integers(30, 121)))
            nights = int(rng.choice([5, 7, 10, 14]))
            adr = round(cfg.resorts.base_adr[res["tier"]] * rng.uniform(1.2, 1.7), 2)
            rows.append(dict(member_id=mid, resort_id=res["resort_id"], booking_date=bdate,
                             checkin=ci, checkout=ci + pd.Timedelta(days=nights), nights=nights,
                             room_type=str(rng.choice(["2br", "3br"])),
                             guests=int(rng.integers(4, 7)), adr=adr, channel="direct",
                             payment_type="cash", tokens_redeemed=0, rate_plan="flexible",
                             status="cancelled",
                             cancel_date=bdate + pd.Timedelta(days=int(rng.integers(0, 2))),
                             revenue=round(adr * nights, 2), _fraud_type="booking_point_farming"))
    return pd.DataFrame(rows)


def register_farming_earns(cfg: DataConfig, plan: TokenPlan, bookings: pd.DataFrame) -> None:
    """After booking ids exist, attach the (fraudulent) point credits to the token plan."""
    farm = bookings[bookings["_fraud_type"] == "booking_point_farming"]
    for b in farm.itertuples(index=False):
        plan.extra_earns.setdefault(b.member_id, []).append(dict(
            ts=_sec(b.booking_date) + 20 * 3600,
            amt=int(round(b.revenue * cfg.tokens.stay_earn_rate)),
            resort_id=b.resort_id, booking_id=b.booking_id))


def make_farming_rings(
    cfg: DataConfig, members: pd.DataFrame, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """New accounts that funnel sign-up bonuses into a sink account.

    Returns (ring member rows, ring transactions). Feeders in a ring share 1-2 devices,
    which is the graph signal D3 will look for.
    """
    fc = cfg.fraud.token_farming_rings
    end = pd.Timestamp(cfg.dates.cutoff)
    next_id = len(members) + 1
    next_dev = 9_000_001
    m_rows, t_rows = [], []
    home_countries = np.sort(members["home_country"].unique())
    fake = Faker()
    fake.seed_instance(cfg.seed + 1)
    for _ in range(fc["rings"]):
        size = int(rng.integers(fc["ring_size"][0], fc["ring_size"][1] + 1))
        base = end - pd.Timedelta(days=int(rng.integers(60, 540)))
        country = str(rng.choice(home_countries))
        shared = [f"D{next_dev + i:07d}" for i in range(2)]
        next_dev += 2
        sink = f"M{next_id:06d}"
        next_id += 1
        ids = [sink] + [f"M{next_id + i:06d}" for i in range(size)]
        next_id += size
        same_country = members[members["home_country"] == country]
        for i, mid in enumerate(ids):
            join = base + pd.Timedelta(days=int(rng.integers(0, 14)))
            tmpl = same_country.iloc[int(rng.integers(len(same_country)))]
            first, last = fake.first_name(), fake.last_name()
            m_rows.append(dict(member_id=mid, first_name=first, last_name=last,
                               email=f"{first}.{last}{mid[1:]}@example.com".lower()
                               .replace(" ", "").replace("'", ""),
                               join_date=join, tier="Silver", home_region=tmpl["home_region"],
                               home_country=country, home_resort_id=tmpl["home_resort_id"],
                               ownership_points=int(round(rng.lognormal(np.log(4000), 0.35), -2)),
                               ownership_week=int(rng.integers(1, 51)), weeks_owned=1,
                               age_band="25-34",
                               acquisition_channel="online", _persona="ring",
                               _role="sink" if i == 0 else "feeder"))
        received = 0
        last_t = base
        for mid, row in zip(ids[1:], m_rows[-size:], strict=True):
            j = pd.Timestamp(row["join_date"])
            dev = str(rng.choice(shared))
            bonus = 1000
            t_rows.append((mid, j + pd.Timedelta(hours=1), "earn", "signup_bonus", bonus,
                           None, None, None, None, None, None, "system", "token_farming_ring"))
            bal = bonus
            if rng.random() < 0.5:
                buy = int(rng.integers(2, 9)) * 50
                bal += buy
                t_rows.append((mid, j + pd.Timedelta(hours=3), "purchase", "card", buy, None,
                               None, None, None, dev, country, "app", "token_farming_ring"))
            amt = int(bal * rng.uniform(0.9, 1.0))
            tt = j + pd.Timedelta(days=int(rng.integers(1, 11)), hours=int(rng.integers(8, 22)))
            t_rows.append((mid, tt, "transfer_out", "gift", amt, ids[0], None, None, None, dev,
                           country, "app", "token_farming_ring"))
            t_rows.append((ids[0], tt, "transfer_in", "gift", amt, mid, None, None, None, None,
                           None, "system", "token_farming_ring"))
            received += amt
            last_t = max(last_t, tt)
        to_redeem = int(received * 0.95)
        k = int(rng.integers(2, 4))
        parts = (rng.dirichlet(np.ones(k)) * to_redeem).astype(int)
        for i, a in enumerate(parts):
            t = last_t + pd.Timedelta(days=int(rng.integers(1, 6)), hours=i)
            pid = str(rng.choice(cfg.tokens.partner_ids))
            t_rows.append((ids[0], t, "partner", "partner_reward", int(a), None, pid, None, None,
                           str(rng.choice(shared)), country, "web", "token_farming_ring"))
    ring_members = pd.DataFrame(m_rows)
    ring_txn = pd.DataFrame(t_rows, columns=TXN_COLUMNS)
    ring_txn = ring_txn[ring_txn["ts"] <= end + pd.Timedelta(days=1)]
    return ring_members, ring_txn
