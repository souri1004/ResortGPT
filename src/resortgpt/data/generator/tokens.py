"""Resort Token (RT) ledger simulator.

Each member is simulated as a time-ordered event stream with FIFO token *lots*, so every
balance is consistent: tokens are never redeemed that were not issued, and unredeemed lots
expire ``expiry_months`` after they were earned (this is the breakage).

Inflows:  opening balance, annual ownership grant, sign-up bonus, stay earn, purchase, refund,
          transfer in.
Outflows: token-paid booking (``redeem``/booking), on-site spend (``redeem``/onsite), partner (``partner``),
          transfer out, expiry.

Fraud scenarios (planned in ``fraud.py``) are executed inside the same loop so they use the
victim's real balance. Rows created by a scenario carry ``_fraud_type`` (hidden label).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from resortgpt.common.config import DataConfig

DAY = 86_400
FOREIGN_COUNTRIES = ["BR", "RO", "UA", "PH", "VN", "NG", "TR", "CN", "RU", "ID", "MX", "PK"]
TXN_COLUMNS = ["member_id", "ts", "type", "subtype", "amount_rt", "counterparty_id",
               "partner_id", "resort_id", "booking_id", "device_id", "ip_country",
               "channel", "_fraud_type"]


@dataclass
class TokenPlan:
    """Everything the simulator needs beyond config: fraud scenarios and transfer roles."""

    scenarios: dict[str, list[dict]] = field(default_factory=dict)
    senders: set[str] = field(default_factory=set)
    receivers: list[str] = field(default_factory=list)
    farmers: list[str] = field(default_factory=list)  # booking point-farming actors
    extra_earns: dict[str, list[dict]] = field(default_factory=dict)  # point-farming earns


def _sec(ts: pd.Timestamp | date) -> int:
    return int(pd.Timestamp(ts).value // 1_000_000_000)


class _Sim:
    """Per-run state shared by all members (rng, devices, output rows)."""

    def __init__(self, cfg: DataConfig, resorts: pd.DataFrame, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.rows: list[tuple] = []
        self.expiry_s = int(round(cfg.tokens.expiry_months * 30.4375)) * DAY
        self.start_s = _sec(cfg.dates.history_start)
        self.end_s = _sec(cfg.dates.cutoff) + DAY - 1
        self.resort_ids = resorts["resort_id"].to_numpy()
        self.region_resorts = {r: g["resort_id"].to_numpy() for r, g in resorts.groupby("region")}
        self.partners = np.array(cfg.tokens.partner_ids)
        self.next_device = 1
        self.charged: dict[str, int] = {}  # booking_id -> tokens debited
        tok = [c for c in cfg.channels.values() if c.payment_type == "tokens"]
        self.token_price_ratio = tok[0].revenue_share if tok else 1.0
        self.transfers_in: dict[str, list[tuple[int, int, str]]] = {}
        self.promos = [(_sec(p.start), _sec(p.end) + DAY, p.purchase_mult)
                       for p in cfg.tokens.promotions]
        self.max_promo = max([p[2] for p in self.promos], default=1.0)

    def new_device(self) -> str:
        d = f"D{self.next_device:07d}"
        self.next_device += 1
        return d

    def day_time(self, day_s: int, night: bool = False) -> int:
        """Add a realistic time of day (member activity peaks mid-afternoon)."""
        if night:
            secs = int(self.rng.uniform(0.5, 5.0) * 3600)
        else:
            secs = int(np.clip(self.rng.normal(14, 4), 6, 23.9) * 3600)
        return day_s - day_s % DAY + secs

    def promo_mult(self, t: int) -> float:
        for s, e, m in self.promos:
            if s <= t < e:
                return m
        return 1.0


def _poisson_times(sim: _Sim, rate_per_year: float, lo: int, hi: int) -> np.ndarray:
    if hi <= lo or rate_per_year <= 0:
        return np.empty(0, dtype=np.int64)
    n = sim.rng.poisson(rate_per_year * (hi - lo) / (365.25 * DAY))
    return np.sort(sim.rng.integers(lo, hi, size=n))


def _simulate_member(sim: _Sim, m: dict, stays: pd.DataFrame | None, plan: TokenPlan) -> None:
    cfg, rng = sim.cfg, sim.rng
    tk = cfg.tokens
    mid = m["member_id"]
    persona = tk.personas[m["_persona"]]
    join_s = _sec(m["join_date"])
    active_from = max(sim.start_s, join_s)
    grant = int(round(m["ownership_points"] * tk.grant_ratio))
    devices = [sim.new_device() for _ in range(1 + int(rng.random() < 0.4))]
    home = m["home_country"]
    scen = plan.scenarios.get(mid, [])
    suppress_from = min((s["dormant_from"] for s in scen if s["kind"] == "dormant"),
                        default=None)

    # events: (ts, priority, kind, payload). priority 0 = inflow, 1 = outflow.
    ev: list[tuple[int, int, str, dict]] = []

    def member_ok(t: int) -> bool:
        return suppress_from is None or t < suppress_from

    # --- system inflows -------------------------------------------------------------
    lots: list[list[int]] = []  # [earned_s, remaining]
    if join_s < sim.start_s and grant > 0:
        opening = int(round(grant * rng.uniform(0.3, 2.0)))
        parts = rng.dirichlet([1, 1, 1]) * opening
        ages = np.sort(rng.integers(0, 700, size=3))[::-1]
        for amt, age in zip(parts.astype(int), ages, strict=True):
            if amt > 0:
                lots.append([sim.start_s - int(age) * DAY, int(amt)])
        sim.rows.append((mid, sim.start_s, "earn", "opening_balance", sum(lt[1] for lt in lots),
                         None, None, None, None, None, None, "system", None))
    jd = pd.Timestamp(m["join_date"])
    for y in range(pd.Timestamp(cfg.dates.history_start).year, pd.Timestamp(cfg.dates.cutoff).year + 1):
        ann = date(y, jd.month, min(jd.day, 28))
        t = _sec(ann) + 2 * 3600
        if grant > 0 and active_from <= t <= sim.end_s and y > jd.year:
            ev.append((t, 0, "in", dict(type="earn", subtype="ownership_grant", amt=grant)))
    if join_s >= sim.start_s:
        ev.append((join_s + 3600, 0, "in", dict(type="earn", subtype="signup_bonus", amt=1000)))
    if stays is not None:
        for s in stays.itertuples(index=False):
            if s.payment_type == "tokens":
                # Token-paid booking: debit at booking time, refund if cancelled by cutoff.
                t = sim.day_time(_sec(s.booking_date))
                cost = int(round(s.revenue * sim.token_price_ratio / tk.usd_per_token))
                ev.append((t, 1, "book_tokens", dict(amt=cost, resort_id=s.resort_id,
                                                     booking_id=s.booking_id)))
                if s.status == "cancelled" and pd.notna(s.cancel_date):
                    tc = max(sim.day_time(_sec(s.cancel_date)), t + 60)
                    ev.append((tc, 0, "refund", dict(resort_id=s.resort_id,
                                                     booking_id=s.booking_id)))
                continue
            if s.status != "confirmed":
                continue
            t = _sec(s.checkout) + 11 * 3600
            amt = int(round(s.revenue * tk.stay_earn_rate))
            if amt > 0 and t <= sim.end_s:
                ev.append((t, 0, "in", dict(type="earn", subtype="stay", amt=amt,
                                            resort_id=s.resort_id, booking_id=s.booking_id)))
    for e in plan.extra_earns.get(mid, []):
        ev.append((e["ts"], 0, "in", dict(type="earn", subtype="stay", amt=e["amt"],
                                          resort_id=e["resort_id"], booking_id=e["booking_id"],
                                          fraud="booking_point_farming")))
    for t, amt, sender in sim.transfers_in.get(mid, []):
        ev.append((t, 0, "in", dict(type="transfer_in", subtype="gift", amt=amt,
                                    counterparty_id=sender, system_dev=True)))

    # --- member-initiated activity ----------------------------------------------------
    is_deal = m["_persona"] == "deal_hunter"
    for t in _poisson_times(sim, persona.purchase_per_year * sim.max_promo, active_from, sim.end_s):
        mult = sim.promo_mult(int(t))
        eff = mult if is_deal else 1 + (mult - 1) * 0.2
        if rng.random() < eff / sim.max_promo and member_ok(int(t)):
            med = 1500 if is_deal else 1000
            amt = max(100, int(round(rng.lognormal(np.log(med), 0.6) / 50) * 50))
            ev.append((sim.day_time(int(t)), 0, "in", dict(type="purchase", subtype="card", amt=amt)))
    for t in _poisson_times(sim, persona.redeem_per_year, active_from, sim.end_s):
        if member_ok(int(t)):
            ev.append((sim.day_time(int(t)), 1, "redeem_frac",
                       dict(frac=float(min(1.0, rng.beta(2, 3) + 0.1)),
                            partner=rng.random() < persona.partner_share)))
    if mid in plan.senders:
        for t in _poisson_times(sim, 1.0, active_from, sim.end_s):
            if member_ok(int(t)):
                ev.append((sim.day_time(int(t)), 1, "transfer_out",
                           dict(amt=int(rng.integers(2, 21)) * 50,
                                to=str(rng.choice(plan.receivers)))))

    # --- fraud scenarios ----------------------------------------------------------------
    for s in scen:
        k = s["kind"]
        if k in ("ato", "dormant"):
            ev.append((s["ts"], 1, "drain", dict(kind=k)))
        elif k == "structuring":
            amts = [int(tk.review_threshold_rt * rng.uniform(0.92, 0.995)) for _ in range(s["n"])]
            t0 = sim.day_time(s["ts"])
            ev.append((t0, 0, "in", dict(type="purchase", subtype="card", amt=int(sum(amts)),
                                         fraud="structuring")))
            offs = np.sort(rng.integers(600, 3 * DAY, size=len(amts)))
            for a, o in zip(amts, offs, strict=True):
                ev.append((t0 + int(o), 1, "fixed_out",
                           dict(type="redeem", amt=a, fraud="structuring")))
        elif k == "collusion":
            for t in _poisson_times(sim, 6.0, s["ts"], sim.end_s):
                ev.append((sim.day_time(int(t)), 1, "fixed_out",
                           dict(type="partner", partner_id=s["partner_id"],
                                amt=int(rng.choice([500, 1000, 1500, 2000])),
                                fraud="partner_collusion", soft=True)))

    ev.sort(key=lambda x: (x[0], x[1]))

    # --- replay ---------------------------------------------------------------------------
    def expire_until(t: int) -> None:
        while lots and lots[0][0] + sim.expiry_s <= t:
            earned, rem = lots.pop(0)
            if rem > 0:
                sim.rows.append((mid, earned + sim.expiry_s, "expire", "breakage", rem,
                                 None, None, None, None, None, None, "system", None))

    def consume(amount: int) -> int:
        take = min(amount, sum(lt[1] for lt in lots))
        left = take
        while left > 0 and lots:
            used = min(left, lots[0][1])
            lots[0][1] -= used
            left -= used
            if lots[0][1] == 0:
                lots.pop(0)
        return take

    def ip_normal() -> str:
        return home if rng.random() < 0.93 else str(rng.choice(FOREIGN_COUNTRIES))

    def redeem_target(partner: bool) -> tuple[str | None, str | None, str]:
        if partner:
            return None, str(rng.choice(sim.partners)), "partner"
        pool = sim.region_resorts.get(m["home_region"], sim.resort_ids)
        rid = rng.choice(pool) if rng.random() < 0.6 else rng.choice(sim.resort_ids)
        return str(rid), None, "redeem"

    for t, _, kind, p in ev:
        expire_until(t)
        if kind == "in":
            lots.append([t, p["amt"]])
            system = p["type"] in ("earn", "transfer_in")
            sim.rows.append((mid, t, p["type"], p["subtype"], p["amt"], p.get("counterparty_id"),
                             None, p.get("resort_id"), p.get("booking_id"),
                             None if system else str(rng.choice(devices)),
                             None if system else ip_normal(),
                             "system" if system else str(rng.choice(["app", "web"])),
                             p.get("fraud")))
        elif kind == "book_tokens":
            # Pay as much as the balance allows in tokens; the remainder is a cash top-up.
            paid = consume(p["amt"])
            sim.charged[p["booking_id"]] = paid
            if paid > 0:
                sim.rows.append((mid, t, "redeem", "booking", paid, None, None, p["resort_id"],
                                 p["booking_id"], str(rng.choice(devices)), ip_normal(),
                                 str(rng.choice(["app", "web", "call_center"], p=[0.5, 0.4, 0.1])),
                                 None))
        elif kind == "refund":
            amt = sim.charged.get(p["booking_id"], 0)
            if amt > 0:
                lots.append([t, amt])
                sim.rows.append((mid, t, "refund", "booking_cancelled", amt, None, None,
                                 p["resort_id"], p["booking_id"], None, None, "system", None))
        elif kind == "redeem_frac":
            bal = sum(lt[1] for lt in lots)
            if bal < 200:
                continue
            amt = consume(max(100, int(bal * p["frac"] / 50) * 50))
            rid, pid, typ = redeem_target(p["partner"])
            sim.rows.append((mid, t, typ, "onsite" if typ == "redeem" else "partner_reward",
                             amt, None, pid, rid, None, str(rng.choice(devices)), ip_normal(),
                             str(rng.choice(["app", "web", "call_center"], p=[0.5, 0.4, 0.1])),
                             None))
        elif kind == "transfer_out":
            bal = sum(lt[1] for lt in lots)
            if bal < p["amt"]:
                continue
            consume(p["amt"])
            sim.rows.append((mid, t, "transfer_out", "gift", p["amt"], p["to"], None, None, None,
                             str(rng.choice(devices)), ip_normal(), "app", None))
            sim.transfers_in.setdefault(p["to"], []).append((t, p["amt"], mid))
        elif kind == "fixed_out":
            bal = sum(lt[1] for lt in lots)
            if bal < p["amt"]:
                if p.get("soft"):
                    continue
                p["amt"] = bal
            if p["amt"] <= 0:
                continue
            consume(p["amt"])
            rid = None
            if p["type"] == "redeem":
                rid, _, _ = redeem_target(False)
            sim.rows.append((mid, t, p["type"], "partner_reward" if p["type"] == "partner"
                             else "onsite", p["amt"], None, p.get("partner_id"), rid, None,
                             str(rng.choice(devices)), home, "web", p["fraud"]))
        elif kind == "drain":
            bal = sum(lt[1] for lt in lots)
            if bal < 500:
                continue
            total = int(bal * rng.uniform(0.9, 1.0)) if p["kind"] == "ato" else int(
                bal * rng.uniform(0.95, 1.0))
            n = int(rng.integers(1, 4))
            parts = (rng.dirichlet(np.ones(n)) * total).astype(int)
            dev = sim.new_device()
            foreign = p["kind"] == "ato" or rng.random() < 0.5
            ip = str(rng.choice([c for c in FOREIGN_COUNTRIES if c != home])) if foreign else home
            t0 = sim.day_time(t, night=p["kind"] == "ato")
            ftype = "account_takeover" if p["kind"] == "ato" else "dormant_reactivation"
            for i, a in enumerate(parts):
                if a <= 0:
                    continue
                consume(int(a))
                partner = rng.random() < 0.7
                rid, pid, typ = redeem_target(partner)
                sim.rows.append((mid, t0 + i * int(rng.integers(120, 1200)), typ,
                                 "partner_reward" if partner else "onsite", int(a), None, pid,
                                 rid, None, dev, ip, "app", ftype))
    expire_until(sim.end_s)


def simulate_tokens(
    cfg: DataConfig,
    members: pd.DataFrame,
    resorts: pd.DataFrame,
    bookings: pd.DataFrame,
    plan: TokenPlan,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Simulate the ledger for legitimate members (fraud rings are added separately).

    ``bookings`` is the as-of-cutoff snapshot. Returns (ledger, tokens charged per
    token-paid booking_id).
    """
    sim = _Sim(cfg, resorts, rng)
    stays = bookings[bookings["member_id"].notna()]
    stays_by_member = {k: g for k, g in stays.groupby("member_id")}

    records = members.to_dict("records")
    recv = set(plan.receivers)
    ordered = ([r for r in records if r["member_id"] in plan.senders]
               + [r for r in records if r["member_id"] not in plan.senders
                  and r["member_id"] not in recv]
               + [r for r in records if r["member_id"] in recv])
    for m in ordered:
        _simulate_member(sim, m, stays_by_member.get(m["member_id"]), plan)

    df = pd.DataFrame(sim.rows, columns=TXN_COLUMNS)
    df["ts"] = pd.to_datetime(df["ts"], unit="s")
    return df, sim.charged
