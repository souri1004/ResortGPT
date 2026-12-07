"""As-of-origin feature frames for the D1 forecast.

A row is (resort, origin T, target night d = T + h) for h = 1..H. Every feature uses only what
the business knew on day T:

* the calendar (holidays and events are published in advance),
* actual occupancy / revenue up to and including T,
* bookings made on or before T that were not cancelled by T ("on the books", OTB).

The same code builds training rows (historical origins), backtest rows and the live forecast
rows at the cutoff, so there is a single feature definition and no train/serve skew.
Days are integers counted from ``history_start`` to keep the arithmetic vectorised.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NO_CANCEL = 10**7  # sentinel "cancel day" for bookings that were never cancelled
YEAR = 364         # 52 weeks: the same weekday one year earlier
RECENT = 28        # trailing window for the "current level" features


@dataclass
class NightIndex:
    """One row per booked room-night, sorted by night (enables fast slicing by date range)."""

    resort: np.ndarray
    night: np.ndarray
    booked: np.ndarray
    cancel: np.ndarray
    ptype: np.ndarray
    adr: np.ndarray

    def otb(self, origin: int, start: int, n: int, n_resorts: int, n_pt: int
            ) -> tuple[np.ndarray, np.ndarray]:
        """Rooms [R, n, P] and revenue [R, n] on the books at ``origin`` for nights start..start+n-1."""
        lo, hi = np.searchsorted(self.night, [start, start + n])
        sl = slice(lo, hi)
        m = (self.booked[sl] <= origin) & (self.cancel[sl] > origin)
        r, d, p = self.resort[sl][m], self.night[sl][m] - start, self.ptype[sl][m]
        cell = r * n + d
        rooms = np.bincount(cell * n_pt + p, minlength=n_resorts * n * n_pt)
        rev = np.bincount(cell, weights=self.adr[sl][m], minlength=n_resorts * n)
        return rooms.reshape(n_resorts, n, n_pt).astype(np.float64), rev.reshape(n_resorts, n)


def _days(s: pd.Series, t0: pd.Timestamp) -> np.ndarray:
    return (pd.to_datetime(s) - t0).dt.days.to_numpy()


def explode_nights(bookings: pd.DataFrame, resort_pos: dict[str, int], payment_types: list[str],
                   t0: pd.Timestamp) -> NightIndex:
    b = bookings[bookings["resort_id"].isin(resort_pos)]
    n = b["nights"].to_numpy()
    rep = np.repeat(np.arange(len(b)), n)
    offset = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
    night = _days(b["checkin"], t0)[rep] + offset
    cancel = (pd.to_datetime(b["cancel_date"]) - t0).dt.days.fillna(NO_CANCEL).to_numpy()
    pt_pos = {p: i for i, p in enumerate(payment_types)}
    order = np.argsort(night, kind="stable")
    return NightIndex(
        resort=b["resort_id"].map(resort_pos).to_numpy()[rep][order].astype(np.int64),
        night=night[order].astype(np.int64),
        booked=_days(b["booking_date"], t0)[rep][order],
        cancel=cancel[rep][order].astype(np.int64),
        ptype=b["payment_type"].map(pt_pos).to_numpy()[rep][order].astype(np.int64),
        adr=b["adr"].to_numpy()[rep][order].astype(np.float64),
    )


@dataclass
class Context:
    """Everything needed to build feature rows, as dense [resort, day] arrays."""

    t0: pd.Timestamp
    cutoff_day: int
    payment_types: list[str]
    resorts: pd.DataFrame                 # sorted by resort_id, positional index = resort position
    cap: np.ndarray                       # [R]
    occ: np.ndarray                       # [R, D] NaN on outage / outage-adjacent days
    revpar: np.ndarray                    # [R, D]
    adr: np.ndarray                       # [R, D]
    rooms_p: np.ndarray                   # [R, D, P] sold rooms by payment type
    nights: NightIndex
    cal_off: int                          # calendar day index = day - cal_off
    cal_holiday: np.ndarray               # [G, Dc] holiday code
    cal_is_holiday: np.ndarray
    cal_school: np.ndarray
    cal_event: np.ndarray
    holidays: list[str]
    region_pos: np.ndarray                # [R] region index into calendar arrays
    unc_p: np.ndarray | None = field(default=None)  # [R, D, P] unconstrained demand (rooms)

    @property
    def n_resorts(self) -> int:
        return len(self.cap)

    def day(self, ts: pd.Timestamp | str) -> int:
        return (pd.Timestamp(ts) - self.t0).days

    def date(self, day: np.ndarray | int) -> pd.DatetimeIndex | pd.Timestamp:
        return self.t0 + pd.to_timedelta(day, unit="D")


def build_context(curated: dict[str, pd.DataFrame], history_start, cutoff,
                  payment_types: list[str]) -> Context:
    t0, cut = pd.Timestamp(history_start), pd.Timestamp(cutoff)
    n_days = (cut - t0).days + 1
    resorts = curated["resorts"].sort_values("resort_id").reset_index(drop=True)
    pos = {r: i for i, r in enumerate(resorts["resort_id"])}
    R = len(resorts)

    d = curated["daily_occupancy"]
    d = d[d["resort_id"].isin(pos)]
    ri, di = d["resort_id"].map(pos).to_numpy(), _days(d["date"], t0)
    excluded = (d["is_outage"] | d["is_outage_adjacent"]).to_numpy()

    def grid(values: np.ndarray) -> np.ndarray:
        g = np.full((R, n_days), np.nan)
        g[ri, di] = np.where(excluded, np.nan, values)
        return g

    rooms_p = np.stack([grid(d[f"rooms_{p}"].to_numpy(float)) for p in payment_types], axis=-1)

    cal = curated["calendar"]
    regions = sorted(cal["region"].unique())
    rpos = {g: i for i, g in enumerate(regions)}
    holidays = ["none", *sorted(cal["holiday_name"].dropna().unique())]
    hpos = {h: i for i, h in enumerate(holidays)}
    cal_start = pd.Timestamp(cal["date"].min())
    cal_days = (pd.Timestamp(cal["date"].max()) - cal_start).days + 1
    gi, ci = cal["region"].map(rpos).to_numpy(), _days(cal["date"], cal_start)

    def cal_grid(values: np.ndarray, dtype) -> np.ndarray:
        g = np.zeros((len(regions), cal_days), dtype=dtype)
        g[gi, ci] = values
        return g

    return Context(
        t0=t0, cutoff_day=n_days - 1, payment_types=list(payment_types), resorts=resorts,
        cap=resorts["room_count"].to_numpy(float),
        occ=grid(d["occupancy"].to_numpy(float)),
        revpar=grid(d["revpar"].to_numpy(float)),
        adr=grid(d["adr"].to_numpy(float)),
        rooms_p=rooms_p,
        nights=explode_nights(curated["bookings"], pos, payment_types, t0),
        cal_off=(cal_start - t0).days,
        cal_holiday=cal_grid(cal["holiday_name"].fillna("none").map(hpos).to_numpy(), np.int64),
        cal_is_holiday=cal_grid(cal["is_holiday"].to_numpy(bool), bool),
        cal_school=cal_grid(cal["school_break"].to_numpy(bool), bool),
        cal_event=cal_grid(cal["local_event"].notna().to_numpy(), bool),
        holidays=holidays,
        region_pos=resorts["region"].map(rpos).to_numpy(),
    )


def _take(arr: np.ndarray, days: np.ndarray) -> np.ndarray:
    """arr[:, days] with NaN where a day is outside the observed history."""
    ok = (days >= 0) & (days < arr.shape[1])
    out = np.full((arr.shape[0], len(days)) + arr.shape[2:], np.nan)
    out[:, ok] = arr[:, days[ok]]
    return out


def _window_mean(arr: np.ndarray, end: int, length: int = RECENT) -> np.ndarray:
    start = max(end - length + 1, 0)
    if end < 0:
        return np.full(arr.shape[0], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(arr[:, start:end + 1], axis=1)


CATEGORICAL = ["resort", "region", "tier", "holiday"]
PT_SHORT = {"owner": "own", "exchange": "exch", "tokens": "tok", "cash": "cash"}


def _origin_block(ctx: Context, origin: int, H: int) -> dict[str, np.ndarray]:
    R, P = ctx.n_resorts, len(ctx.payment_types)
    days = origin + np.arange(1, H + 1)
    ly_days = days - YEAR
    cap = ctx.cap[:, None]
    otb_rooms, otb_rev = ctx.nights.otb(origin, origin + 1, H, R, P)
    ly_rooms, ly_rev = ctx.nights.otb(origin - YEAR, origin + 1 - YEAR, H, R, P)
    ly_ok = (ly_days >= 0)[None, :]
    ly_otb_occ = np.where(ly_ok, ly_rooms.sum(-1) / cap, np.nan)
    ly_otb_revpar = np.where(ly_ok, ly_rev / cap, np.nan)
    ly_occ = _take(ctx.occ, ly_days)
    ly_revpar = _take(ctx.revpar, ly_days)

    otb_occ = otb_rooms.sum(-1) / cap
    with np.errstate(invalid="ignore", divide="ignore"):
        otb_adr = np.where(otb_rooms.sum(-1) > 0, otb_rev / otb_rooms.sum(-1), np.nan)
    recent_occ = _window_mean(ctx.occ, min(origin, ctx.cutoff_day))
    ly_recent_occ = _window_mean(ctx.occ, origin - YEAR)
    recent_adr = _window_mean(ctx.adr, min(origin, ctx.cutoff_day))
    ly_recent_adr = _window_mean(ctx.adr, origin - YEAR)

    cal_idx = np.clip(days - ctx.cal_off, 0, ctx.cal_holiday.shape[1] - 1)
    g = ctx.region_pos[:, None]
    dates = ctx.date(days)
    doy = dates.day_of_year.to_numpy()

    def rep(v: np.ndarray) -> np.ndarray:  # per-day vector -> [R, H]
        return np.broadcast_to(v[None, :], (R, H))

    def per_resort(v: np.ndarray) -> np.ndarray:  # per-resort vector -> [R, H]
        return np.broadcast_to(v[:, None], (R, H))

    block = {
        "resort_pos": per_resort(np.arange(R)),
        "origin_day": np.full((R, H), origin),
        "day": rep(days),
        "h": rep(np.arange(1, H + 1)),
        "dow": rep(dates.day_of_week.to_numpy()),
        "month": rep(dates.month.to_numpy()),
        "doy_sin": rep(np.sin(2 * np.pi * doy / 365.25)),
        "doy_cos": rep(np.cos(2 * np.pi * doy / 365.25)),
        "holiday_code": ctx.cal_holiday[g, cal_idx],
        "is_holiday": ctx.cal_is_holiday[g, cal_idx],
        "school_break": ctx.cal_school[g, cal_idx],
        "local_event": ctx.cal_event[g, cal_idx],
        "room_count": per_resort(ctx.cap),
        "otb_occ": otb_occ,
        "otb_revpar": otb_rev / cap,
        "otb_adr": otb_adr,
        "ly_occ": ly_occ,
        "ly_revpar": ly_revpar,
        "ly_otb_occ": ly_otb_occ,
        "ly_otb_revpar": ly_otb_revpar,
        "ly_pickup_occ": ly_occ - ly_otb_occ,
        "ly_pickup_revpar": ly_revpar - ly_otb_revpar,
        "pickup_occ": np.clip(otb_occ + (ly_occ - ly_otb_occ), 0, 1),
        "recent_occ": per_resort(recent_occ),
        "ly_recent_occ": per_resort(ly_recent_occ),
        "recent_adr": per_resort(recent_adr),
        "ly_recent_adr": per_resort(ly_recent_adr),
        "trend_occ": per_resort(recent_occ / ly_recent_occ),
        "trend_adr": per_resort(recent_adr / ly_recent_adr),
    }
    ly_p = _take(ctx.rooms_p, ly_days)
    for i, p in enumerate(ctx.payment_types):
        s = PT_SHORT.get(p, p)
        block[f"otb_{s}"] = otb_rooms[..., i] / cap
        block[f"ly_{s}"] = ly_p[..., i] / cap
        block[f"ly_otb_{s}"] = np.where(ly_ok, ly_rooms[..., i] / cap, np.nan)
        if ctx.unc_p is not None:
            block[f"ly_unc_{s}"] = _take(ctx.unc_p[..., i], ly_days) / cap

    # Targets: only for nights already observed (day <= cutoff and not an outage day).
    block["y_occ"] = _take(ctx.occ, days)
    block["y_revpar"] = _take(ctx.revpar, days)
    tp = _take(ctx.rooms_p, days)
    for i, p in enumerate(ctx.payment_types):
        block[f"y_{p}"] = tp[..., i] / cap
        if ctx.unc_p is not None:
            block[f"y_unc_{p}"] = _take(ctx.unc_p[..., i], days) / cap
    return block


def build_frame(ctx: Context, origins: list[int], H: int) -> pd.DataFrame:
    """Feature rows for every origin x resort x horizon 1..H."""
    blocks = [_origin_block(ctx, o, H) for o in origins]
    cols = {k: np.concatenate([np.asarray(b[k]).ravel() for b in blocks]) for k in blocks[0]}
    df = pd.DataFrame(cols)
    res = ctx.resorts
    rp = df["resort_pos"].to_numpy()
    df["resort_id"] = res["resort_id"].to_numpy()[rp]
    df["resort"] = pd.Categorical(df["resort_id"], categories=list(res["resort_id"]))
    df["region"] = pd.Categorical(res["region"].to_numpy()[rp],
                                  categories=sorted(res["region"].unique()))
    df["tier"] = pd.Categorical(res["tier"].to_numpy()[rp], categories=sorted(res["tier"].unique()))
    df["holiday"] = pd.Categorical.from_codes(df["holiday_code"].to_numpy(), ctx.holidays)
    df["date"] = ctx.date(df["day"].to_numpy())
    df["origin"] = ctx.date(df["origin_day"].to_numpy())
    for c in ["is_holiday", "school_break", "local_event"]:
        df[c] = df[c].astype(np.int8)
    return df.drop(columns=["holiday_code"])


def feature_columns(df: pd.DataFrame, extra_unc: bool = False) -> list[str]:
    """Model inputs: everything except identifiers, targets and raw day counters."""
    skip = {"resort_pos", "origin_day", "day", "resort_id", "date", "origin"}
    cols = [c for c in df.columns if c not in skip and not c.startswith("y_")]
    if not extra_unc:
        cols = [c for c in cols if not c.startswith("ly_unc_")]
    return cols


def training_origins(ctx: Context, start, step: int, H: int) -> list[int]:
    """Weekly origins from ``start`` until the last origin with at least one observed target.

    Origins in the first history year have no last-year features (NaN); LightGBM handles that.
    """
    first = max(ctx.day(start), RECENT)
    return list(range(first, ctx.cutoff_day, step))
