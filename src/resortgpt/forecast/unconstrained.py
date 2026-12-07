"""Unconstrained (hidden) demand from booking pace.

On a sold-out night the PMS only records the bookings that fit; guests who asked while every
unit was held are invisible. Occupancy is *censored* at capacity, so a model trained on it learns
"100%" and can never say "we could have sold 30% more".

A guest asks for a whole *stay* and is refused if any one night of it is full, so demand is lost
on the nights around a sell-out too. The estimator works at stay level, from curated bookings only:

1. Units held over time. A booking holds its units from its booking date until it is cancelled
   (owner stays are blocked in advance). Replaying these events gives, for every night, the
   first booking day on which all units were held: the close-out day.
2. A requested stay (check-in a, n nights) is closed from the earliest close-out day of its
   nights. Stays booked before that are "pre-close"; stays booked after it are refills of
   cancelled units.
3. Booking-pace curve. From stays that never touched a closed night, measure per region and
   payment type G_p(L) = share of stays booked at least L days before check-in.
4. Total demand for a closed window ~= pre-close stays / G_p(lead at close-out). Turned away =
   that total minus every stay that got in (pre-close + refills), spread over the stay's nights.

Only stays that were not cancelled count, so this is demand that would actually have stayed.
Owner stays are contractual and never turned away. The generator's hidden
``turned_away_demand`` file is used only to *score* this estimate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from resortgpt.common.config import Unconstrained
from resortgpt.forecast.features import NO_CANCEL, Context

MAX_LEAD = 1300
NEVER = 10**7


def close_out_day(ctx: Context, ucfg: Unconstrained) -> np.ndarray:
    """First booking day on which every unit of a history night was held [R, D] (NEVER if not)."""
    ni = ctx.nights
    R, D = ctx.n_resorts, ctx.cutoff_day + 1
    owner = ctx.payment_types.index("owner") if "owner" in ctx.payment_types else -1
    m = (ni.night >= 0) & (ni.night < D)
    cell = ni.resort[m] * D + ni.night[m]
    start = np.where(ni.ptype[m] == owner, -NEVER, ni.booked[m])
    cancel = ni.cancel[m]
    has_cancel = cancel < NO_CANCEL
    ev_cell = np.concatenate([cell, cell[has_cancel]])
    ev_t = np.concatenate([start, cancel[has_cancel]])
    ev_d = np.concatenate([np.ones(len(cell), np.int64), -np.ones(int(has_cancel.sum()), np.int64)])
    order = np.lexsort((ev_d, ev_t, ev_cell))          # releases before bookings on the same day
    ev_cell, ev_t, ev_d = ev_cell[order], ev_t[order], ev_d[order]
    run = np.cumsum(ev_d)
    first = np.r_[0, np.flatnonzero(np.diff(ev_cell)) + 1]    # start of each night's events
    offset = run[first] - ev_d[first]                          # running total before the night
    held = run - np.repeat(offset, np.diff(np.r_[first, len(run)]))
    limit = np.ceil(ctx.cap * ucfg.close_occupancy - 1e-9)[ev_cell // D]
    full = held >= limit
    out = np.full(R * D, NEVER, dtype=np.int64)
    cells, idx = np.unique(ev_cell[full], return_index=True)
    out[cells] = ev_t[full][idx]
    out = out.reshape(R, D)
    out[np.isnan(ctx.occ)] = NEVER                     # outage nights: unknown, not estimated
    return np.maximum(out, -NEVER // 2)


def _stays(ctx: Context, bookings: pd.DataFrame) -> pd.DataFrame:
    """Confirmed non-owner stays fully inside the observed history, as integer arrays."""
    D = ctx.cutoff_day + 1
    b = bookings[(bookings["status"] == "confirmed") & (bookings["payment_type"] != "owner")]
    pos = {r: i for i, r in enumerate(ctx.resorts["resort_id"])}
    ppos = {p: i for i, p in enumerate(ctx.payment_types)}
    s = pd.DataFrame({
        "r": b["resort_id"].map(pos),
        "a": (b["checkin"] - ctx.t0).dt.days,
        "n": b["nights"],
        "tau": (b["booking_date"] - ctx.t0).dt.days,
        "p": b["payment_type"].map(ppos),
    }).dropna().astype(np.int64)
    return s[(s["a"] >= 0) & (s["a"] + s["n"] <= D)].reset_index(drop=True)


def estimate_turned_away(ctx: Context, bookings: pd.DataFrame, ucfg: Unconstrained
                         ) -> tuple[np.ndarray, pd.DataFrame]:
    """Estimated turned-away room-nights [R, D, P] on history nights, plus the pace curves."""
    R, D, P = ctx.n_resorts, ctx.cutoff_day + 1, len(ctx.payment_types)
    closed = close_out_day(ctx, ucfg)
    s = _stays(ctx, bookings)
    r, a, n, tau, p = (s[c].to_numpy() for c in ["r", "a", "n", "tau", "p"])

    # Earliest close-out day over the nights of each stay.
    padded = np.concatenate([closed, np.full((R, int(n.max())), NEVER)], axis=1)
    first_close = np.full(len(s), NEVER)
    for k in range(int(n.max())):
        m = k < n
        first_close[m] = np.minimum(first_close[m], padded[r[m], a[m] + k])
    in_closed = first_close < NEVER
    pre = in_closed & (tau <= first_close)   # the booking that filled the last unit counts

    # Pace curve from stays that never met a closed night: share booked >= L days ahead.
    G_ = int(ctx.region_pos.max()) + 1
    g = ctx.region_pos[r]
    lead = np.clip(a - tau, 0, MAX_LEAD)
    hist = np.zeros((G_, P, MAX_LEAD + 1))
    free = ~in_closed
    np.add.at(hist, (g[free], p[free], lead[free]), 1.0)
    tail = np.cumsum(hist[..., ::-1], axis=-1)[..., ::-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        curve = np.where(tail[..., :1] > 0, tail / tail[..., :1], 1.0)

    close_lead = np.clip(a - first_close, 0, MAX_LEAD)
    share = np.maximum(curve[g, p, close_lead], ucfg.min_curve_share)
    # pre-close stays stand for 1/G requests each; every stay that got in is subtracted once.
    extra = np.where(pre, 1.0 / share, 0.0) - in_closed

    est = np.zeros((R, D, P))
    for k in range(int(n.max())):
        m = (k < n) & in_closed
        np.add.at(est, (r[m], a[m] + k, p[m]), extra[m])
    est = np.clip(est, 0, None)
    est[np.isnan(ctx.occ)] = np.nan

    regions = sorted(ctx.resorts["region"].unique())
    curves = pd.DataFrame([
        {"region": regions[gi], "payment_type": pt, "lead_days": L, "share_booked": curve[gi, i, L]}
        for gi in range(G_) for i, pt in enumerate(ctx.payment_types) if pt != "owner"
        for L in range(0, 366)
    ])
    return est, curves


def truth_grid(ctx: Context, turned_away: pd.DataFrame, period: str = "history") -> np.ndarray:
    """Hidden truth as [R, D, P] (only for scoring)."""
    ta = turned_away[turned_away["period"] == period]
    pos = {r: i for i, r in enumerate(ctx.resorts["resort_id"])}
    ppos = {p: i for i, p in enumerate(ctx.payment_types)}
    ta = ta[ta["resort_id"].isin(pos)]
    day = (pd.to_datetime(ta["date"]) - ctx.t0).dt.days.to_numpy()
    ok = (day >= 0) & (day <= ctx.cutoff_day)
    out = np.zeros_like(ctx.rooms_p)
    np.add.at(out, (ta["resort_id"].map(pos).to_numpy()[ok], day[ok],
                    ta["payment_type"].map(ppos).to_numpy()[ok]), ta["room_nights"].to_numpy()[ok])
    return out


def score_estimate(ctx: Context, est: np.ndarray, truth: np.ndarray
                   ) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compare the estimate with hidden truth on observed (non-outage) nights."""
    ok = ~np.isnan(ctx.occ)
    rows = []
    for i, p in enumerate(ctx.payment_types):
        e, t = est[..., i][ok], truth[..., i][ok]
        rows.append({"payment_type": p, "true_turned_away": int(round(t.sum())),
                     "estimated": int(round(e.sum())),
                     "ratio_est_to_true": round(e.sum() / t.sum(), 3) if t.sum() else None})
    e_tot, t_tot = est.sum(-1)[ok], truth.sum(-1)[ok]
    nz = (t_tot > 0) | (e_tot > 0)
    summary = {
        "true_total": float(t_tot.sum()),
        "estimated_total": float(e_tot.sum()),
        "ratio_est_to_true": float(e_tot.sum() / t_tot.sum()) if t_tot.sum() else np.nan,
        "wape_resort_night": float(np.abs(e_tot - t_tot)[nz].sum() / t_tot.sum())
        if t_tot.sum() else np.nan,
        "corr_resort_night": float(np.corrcoef(e_tot[nz], t_tot[nz])[0, 1]) if nz.sum() > 2 else np.nan,
    }
    return pd.DataFrame(rows), summary
