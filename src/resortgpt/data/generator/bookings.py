"""Booking generator: per-channel demand -> requests -> attributes -> capacity check.

Seasonal pressure per resort and date::

    S(d) = season(region, doy) * holiday/event uplift

Each non-owner channel c has its own demand curve::

    requests_c(d) ~ Poisson(rooms * base_occ * share_c * S^e_c / mean(S^e_c)
                            * growth * regime * noise * [price_index^elasticity if cash]
                            * dow_mult / mean_LOS / (1 - expected_cancel))

A high exponent ``e_c`` (cash) makes a channel spike at peaks; a low one (exchange) keeps it flat.
Owner stays are not random: they come from each member's owned weeks at their home resort.

Capacity: owner stays are contractual and placed first; every other request is accepted
first-come-first-served by booking date while a unit is free on every night. A booking holds its
units from the booking date until it is cancelled (if ever), so late cancellations at a full
resort can leave units empty (the spoilage that overbooking recovers). Requests that do not fit
are *turned away* - they never appear in the bookings table, but are returned so the true
unconstrained demand can be kept as a hidden label.

Cancellation probability = lead-time curve x channel multiplier x rate plan (non-refundable is
much lower) x a hidden per-member propensity (some members cancel habitually).
"""

from __future__ import annotations

import heapq
from datetime import date, timedelta

import numpy as np
import pandas as pd

from resortgpt.common.config import DataConfig

# Arrival day-of-week multipliers (Mon..Sun); mean = 1. Weekly stays start Fri-Sun.
ARRIVAL_DOW = np.array([0.775, 0.775, 0.775, 0.775, 1.25, 1.50, 1.15])
ADR_DOW = np.array([0.97, 0.97, 0.97, 0.98, 1.05, 1.06, 1.00])
GUESTS = {"studio": (1, 2), "1br": (2, 3), "2br": (3, 5), "3br": (4, 8)}
OWNER_NIGHTS = 7


def expected_cancel_rate(cfg: DataConfig) -> float:
    c = cfg.cancellation
    shares = sum(ch.share for ch in cfg.channels.values())
    return float(sum(
        ch.share * min(c.max_rate, c.base_rate + c.per_lead_day * ch.lead_mean) * ch.cancel_mult
        for ch in cfg.channels.values()
    ) / shares)


def _ar1(n: int, sd: float, phi: float, rng: np.random.Generator) -> np.ndarray:
    eps = rng.normal(0, sd * np.sqrt(1 - phi**2), size=n)
    out = np.empty(n)
    out[0] = rng.normal(0, sd)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def owner_stays(
    cfg: DataConfig, members: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Expand week entitlements into owner stays (member, home resort, Saturday check-in)."""
    m = members.reset_index(drop=True)
    w = m["weeks_owned"].to_numpy(dtype=int)
    idx = np.repeat(np.arange(len(m)), w)
    k = np.arange(len(idx)) - np.repeat(np.cumsum(w) - w, w)  # 0..weeks_owned-1
    years = np.arange(start.year - 1, end.year + 1)
    idx_y = np.repeat(idx, len(years))
    k_y = np.repeat(k, len(years))
    yr = np.tile(years, len(idx))
    first_sat = np.array([date(int(y), 1, 1) + timedelta(days=(5 - date(int(y), 1, 1).weekday()) % 7)
                          for y in years], dtype="datetime64[D]")
    sat = dict(zip(years, first_sat, strict=True))
    week = m["ownership_week"].to_numpy(dtype=int)[idx_y] - 1 + k_y
    checkin = np.array([sat[y] for y in yr]) + (week * 7).astype("timedelta64[D]")
    dormant = (m["_persona"].to_numpy()[idx_y] == "dormant_owner")
    p_use = np.where(dormant, cfg.owners.dormant_usage_rate, cfg.owners.usage_rate)
    used = rng.random(len(idx_y)) < p_use
    out = pd.DataFrame({
        "member_id": m["member_id"].to_numpy()[idx_y],
        "resort_id": m["home_resort_id"].to_numpy()[idx_y],
        "checkin": pd.to_datetime(checkin),
        "join_date": m["join_date"].to_numpy()[idx_y],
    })[used]
    return out[(out["checkin"] >= start) & (out["checkin"] <= end)].reset_index(drop=True)


def _assign_members(
    need: np.ndarray, region: str, booking_date: np.ndarray, members: pd.DataFrame,
    rng: np.random.Generator,
) -> np.ndarray:
    """Pick members for exchange/token bookings (70% from the resort's region).

    Members are drawn proportionally to ``members["_w"]`` (how likely they are to book through
    this channel). A member must have joined before the booking date; violators are
    re-drawn from long-standing members.
    """
    out = np.full(len(need), None, dtype=object)
    idx = np.flatnonzero(need)
    if len(idx) == 0:
        return out

    def draw(pool: pd.DataFrame, k: int) -> np.ndarray:
        w = pool["_w"].to_numpy(dtype=float)
        return rng.choice(pool["member_id"].to_numpy(), size=k, p=w / w.sum())

    regional = members[members["home_region"] == region]
    if regional.empty:
        regional = members
    pick_regional = rng.random(len(idx)) < 0.7
    chosen = np.where(pick_regional, draw(regional, len(idx)), draw(members, len(idx)))
    joined = members.set_index("member_id")["join_date"].reindex(chosen).to_numpy()
    bad = joined > booking_date[idx]
    if bad.any():
        chosen[bad] = draw(members[members["join_date"] < booking_date.min()], int(bad.sum()))
    out[idx] = chosen
    return out


# How strongly each hidden persona books stays with tokens / through exchange.
TOKEN_BOOKING_AFFINITY = {"loyal_redeemer": 1.5, "deal_hunter": 1.2, "partner_explorer": 0.5,
                          "hoarder": 0.15, "dormant_owner": 0.05}
EXCHANGE_AFFINITY = {"dormant_owner": 0.1}


def channel_weights(members: pd.DataFrame, payment_type: str) -> pd.Series:
    """Relative propensity of each member to book via a member channel."""
    persona = members["_persona"]
    if payment_type == "tokens":  # richer, redeeming members pay with tokens more often
        return members["ownership_points"] * persona.map(TOKEN_BOOKING_AFFINITY).fillna(1.0)
    if payment_type == "exchange":  # owners trade the weeks they own
        return members["weeks_owned"] * persona.map(EXCHANGE_AFFINITY).fillna(1.0)
    return pd.Series(1.0, index=members.index)


def _hold_capacity(cap: int, ci_off: np.ndarray, nights: np.ndarray, book_day: np.ndarray,
                   cancel_day: np.ndarray, cancelled: np.ndarray, valid: np.ndarray,
                   is_owner: np.ndarray, tie: np.ndarray, n_slots: int) -> np.ndarray:
    """Time-aware inventory. Returns ``keep`` (request accepted).

    Owner stays are placed first (contractual). Other requests are processed in booking-date
    order; an accepted booking holds its units until it is cancelled (if ever), so a
    cancellation re-opens inventory only from its cancel date onwards.
    """
    keep = np.zeros(len(ci_off), dtype=bool)
    occ = np.zeros(n_slots, dtype=np.int32)
    releases: list[tuple[int, int, int]] = []
    owners = np.flatnonzero(is_owner & valid)
    for k in owners[np.argsort(tie[owners])]:
        s, e = ci_off[k], ci_off[k] + nights[k]
        if occ[s:e].max() < cap:
            occ[s:e] += 1
            keep[k] = True
            if cancelled[k]:
                heapq.heappush(releases, (int(cancel_day[k]), int(s), int(e)))
    others = np.flatnonzero(~is_owner & valid)
    for k in others[np.lexsort((tie[others], book_day[others]))]:
        while releases and releases[0][0] <= book_day[k]:
            _, s, e = heapq.heappop(releases)
            occ[s:e] -= 1
        s, e = ci_off[k], ci_off[k] + nights[k]
        if occ[s:e].max() < cap:
            occ[s:e] += 1
            keep[k] = True
            if cancelled[k]:
                heapq.heappush(releases, (int(cancel_day[k]), int(s), int(e)))
    return keep


def make_bookings(
    cfg: DataConfig,
    resorts: pd.DataFrame,
    uplift: pd.DataFrame,
    members: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate the ground-truth booking ledger and the turned-away requests.

    1. requests per resort and channel (dates, lead, length of stay, room type, price),
    2. members are attached to member-channel requests (so their cancel history is known),
    3. rate plan and cancellation are drawn, then the time-aware capacity check runs.

    Returns (bookings, turned_away). ``turned_away`` holds refused requests that would have
    stayed (not cancelled): the true unconstrained-demand gap.
    """
    d = cfg.demand
    hist_start = pd.Timestamp(cfg.dates.history_start)
    start = hist_start - pd.Timedelta(days=45)  # warm-up so day-1 occupancy is realistic
    end = pd.Timestamp(cfg.dates.holdout_end)
    dates = pd.date_range(start, end, freq="D")
    n_days = len(dates)
    years = ((dates - hist_start).days / 365.25).to_numpy()
    dow = dates.day_of_week.to_numpy()

    los_vals = np.array(cfg.los.values, dtype=int)
    los_p = np.array(cfg.los.probs)
    mean_los = float((los_vals * los_p).sum())
    ch_names = list(cfg.channels)
    chs = [cfg.channels[c] for c in ch_names]
    owner_idx = next(i for i, c in enumerate(chs) if c.payment_type == "owner")
    ch_lead = np.array([c.lead_mean for c in chs])
    ch_cmult = np.array([c.cancel_mult for c in chs])
    ch_member = np.array([c.member for c in chs])
    ch_pay = np.array([c.payment_type for c in chs])
    c = cfg.cancellation
    nr_share = np.array([c.rate_plans.non_refundable_share.get(n, 0.0) for n in ch_names])
    share_total = sum(ch.share for ch in chs)
    rt_vals = np.array(cfg.room_types.values)
    rt_p = np.array(cfg.room_types.probs)
    rt_mult = np.array(cfg.room_types.adr_mult)
    exp_cancel = expected_cancel_rate(cfg)
    rs = d.regime_shift

    owners = owner_stays(cfg, members, start, end, rng)
    owners_by_resort = {k: g for k, g in owners.groupby("resort_id")}

    # --- 1. requests -------------------------------------------------------------------------
    reqs = []
    for res in resorts.to_dict("records"):
        u = uplift[uplift["region"] == res["region"]].set_index("date").reindex(dates)
        pressure = u["season"].to_numpy() * u["uplift"].to_numpy()
        growth = (1 + d.yoy_growth) ** years
        regime = np.where((res["region"] == rs.region) & (dates >= pd.Timestamp(rs.start)),
                          1 + rs.uplift, 1.0)
        noise = np.exp(_ar1(n_days, d.noise_sd, d.noise_ar, rng))
        week = np.arange(n_days) // 7
        price_idx = np.exp(_ar1(week.max() + 1, d.price_index_sd * 2.5, 0.9, rng))[week]
        level = res["room_count"] * res["_base_occupancy"] * growth * regime * noise
        base_rate = level * ARRIVAL_DOW[dow] / mean_los / (1 - exp_cancel)

        ci_parts, ch_parts = [], []
        for j, ch in enumerate(chs):
            if j == owner_idx or ch.share <= 0:
                continue
            shape = pressure ** ch.season_exponent
            shape = shape / shape.mean()
            lam = base_rate * (ch.share / share_total) * shape
            if ch.payment_type == "cash":
                lam = lam * price_idx ** d.price_elasticity
            n_req = rng.poisson(lam)
            ci_parts.append(np.repeat(np.arange(n_days), n_req))
            ch_parts.append(np.full(n_req.sum(), j))
        own = owners_by_resort.get(res["resort_id"])
        n_own = 0 if own is None else len(own)
        if n_own:
            ci_parts.append(((own["checkin"] - start).dt.days).to_numpy())
            ch_parts.append(np.full(n_own, owner_idx))
        ci_off = np.concatenate(ci_parts)
        ch = np.concatenate(ch_parts)
        m = len(ci_off)
        is_owner = ch == owner_idx
        member_ids = np.full(m, None, dtype=object)
        if n_own:
            member_ids[is_owner] = own["member_id"].to_numpy()

        lead = np.round(rng.gamma(2.0, ch_lead[ch] / 2.0)).astype(int)
        nights = np.where(is_owner, OWNER_NIGHTS, rng.choice(los_vals, size=m, p=los_p))
        rt = rng.choice(len(rt_vals), size=m, p=rt_p)
        booking_date = dates[ci_off] - pd.to_timedelta(lead, unit="D")
        valid = np.ones(m, dtype=bool)
        if n_own:  # owners cannot book before they joined
            join = np.full(m, np.datetime64("NaT"), dtype="datetime64[ns]")
            join[is_owner] = own["join_date"].to_numpy()
            valid &= ~(is_owner & (booking_date.to_numpy() < join))

        base_adr = cfg.resorts.base_adr[res["tier"]] * res["_adr_factor"]
        adr = (base_adr * rt_mult[rt]
               * pressure[ci_off] ** d.adr_season_pass_through
               * (1 + d.adr_inflation) ** years[ci_off]
               * price_idx[ci_off] * ADR_DOW[dow[ci_off]]
               * rng.lognormal(0, 0.08, size=m))
        reqs.append(dict(res=res, ci_off=ci_off, ch=ch, is_owner=is_owner, member=member_ids,
                         lead=lead, nights=nights, rt=rt, booking_date=booking_date,
                         valid=valid, adr=adr))

    # --- 2. members for exchange / token requests ---------------------------------------
    flat = pd.DataFrame({
        "r": np.concatenate([np.full(len(q["ch"]), i) for i, q in enumerate(reqs)]),
        "k": np.concatenate([np.arange(len(q["ch"])) for q in reqs]),
        "region": np.concatenate([np.full(len(q["ch"]), q["res"]["region"]) for q in reqs]),
        "pt": np.concatenate([ch_pay[q["ch"]] for q in reqs]),
        "need": np.concatenate([ch_member[q["ch"]] & ~q["is_owner"] for q in reqs]),
        "booking_date": np.concatenate([q["booking_date"].to_numpy() for q in reqs]),
    })
    flat = flat[flat["need"]]
    for (region, pt), grp in flat.groupby(["region", "pt"], sort=True):
        w = members.assign(_w=channel_weights(members, str(pt)))
        picked = _assign_members(np.ones(len(grp), dtype=bool), str(region),
                                 grp["booking_date"].to_numpy(), w, rng)
        for (ri, kk), mid in zip(grp[["r", "k"]].to_numpy(), picked, strict=True):
            reqs[ri]["member"][kk] = mid
    propensity = members.set_index("member_id")["_cancel_propensity"]

    # --- 3. rate plan, cancellation, capacity ---------------------------------------------
    frames, refused = [], []
    for q in reqs:
        res, ch, lead, m = q["res"], q["ch"], q["lead"], len(q["ch"])
        non_ref = rng.random(m) < nr_share[ch]
        adr = np.where(non_ref, q["adr"] * (1 - c.rate_plans.non_refundable_discount), q["adr"])
        prop = pd.Series(q["member"]).map(propensity).fillna(1.0).to_numpy()
        p_cancel = (np.minimum(c.max_rate, c.base_rate + c.per_lead_day * lead) * ch_cmult[ch]
                    * np.where(non_ref, c.rate_plans.non_refundable_cancel_mult, 1.0) * prop)
        cancelled = rng.random(m) < np.minimum(p_cancel, 0.9)
        cancel_off = np.floor(rng.random(m) * np.maximum(lead, 1)).astype(int)
        cancel_date = q["booking_date"] + pd.to_timedelta(cancel_off, unit="D")
        book_day = ((q["booking_date"] - start).days).to_numpy()
        keep = _hold_capacity(res["room_count"], q["ci_off"], q["nights"], book_day,
                              book_day + cancel_off, cancelled, q["valid"], q["is_owner"],
                              rng.random(m), n_days + los_vals.max() + OWNER_NIGHTS + 1)

        rt = q["rt"]
        lo = np.array([GUESTS[v][0] for v in rt_vals])[rt]
        hi = np.array([GUESTS[v][1] for v in rt_vals])[rt]
        ci = dates[q["ci_off"]]
        df = pd.DataFrame({
            "member_id": q["member"],
            "resort_id": res["resort_id"],
            "booking_date": q["booking_date"],
            "checkin": ci,
            "checkout": ci + pd.to_timedelta(q["nights"], unit="D"),
            "nights": q["nights"],
            "room_type": rt_vals[rt],
            "guests": rng.integers(lo, hi + 1),
            "adr": np.round(adr, 2),
            "channel": np.array(ch_names)[ch],
            "payment_type": ch_pay[ch],
            "rate_plan": np.where(non_ref, "non_refundable", "flexible"),
            "status": np.where(cancelled, "cancelled", "confirmed"),
            "cancel_date": pd.Series(cancel_date).where(cancelled),
        })
        frames.append(df[keep])
        refused.append(df.loc[q["valid"] & ~keep & ~cancelled,
                              ["resort_id", "booking_date", "checkin", "nights", "channel",
                               "payment_type"]])

    bookings = pd.concat(frames, ignore_index=True)
    bookings["revenue"] = np.round(bookings["adr"] * bookings["nights"], 2)
    bookings["tokens_redeemed"] = 0
    return bookings, pd.concat(refused, ignore_index=True)


def assign_booking_ids(bookings: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Sort chronologically and assign stable sequential booking ids."""
    out = bookings.assign(_tie=rng.random(len(bookings)))
    out = out.sort_values(["booking_date", "resort_id", "checkin", "_tie"]).drop(columns="_tie")
    out = out.reset_index(drop=True)
    out.insert(0, "booking_id", [f"B{i:08d}" for i in range(1, len(out) + 1)])
    return out
