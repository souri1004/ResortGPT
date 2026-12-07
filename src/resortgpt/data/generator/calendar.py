"""Holiday / event calendar and the hidden demand-uplift curves per region."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
from dateutil.easter import easter

from resortgpt.common.config import DataConfig

# Monthly demand multipliers (Jan..Dec), interpolated smoothly between mid-months.
SEASONALITY: dict[str, list[float]] = {
    "Hawaii":      [1.15, 1.15, 1.10, 0.95, 0.88, 1.00, 1.10, 1.08, 0.85, 0.88, 0.95, 1.12],
    "Caribbean":   [1.20, 1.22, 1.18, 1.05, 0.90, 0.88, 0.95, 0.90, 0.70, 0.75, 0.92, 1.15],
    "Europe":      [0.70, 0.72, 0.82, 0.95, 1.05, 1.20, 1.30, 1.32, 1.10, 0.92, 0.72, 0.85],
    "Asia":        [1.15, 1.10, 1.00, 1.05, 1.00, 0.88, 0.92, 0.95, 0.90, 1.02, 0.98, 1.10],
    "US Mainland": [0.85, 0.88, 1.05, 0.98, 1.02, 1.18, 1.25, 1.15, 0.92, 0.95, 0.95, 1.00],
}

LUNAR_NEW_YEAR = {2023: date(2023, 1, 22), 2024: date(2024, 2, 10), 2025: date(2025, 1, 29),
                  2026: date(2026, 2, 17), 2027: date(2027, 2, 6), 2028: date(2028, 1, 26)}

EVENT_NAMES = ["Music Festival", "Food & Wine Festival", "Sailing Regatta",
               "Marathon Weekend", "Cultural Festival", "Golf Open"]

US_REGIONS = ("Hawaii", "US Mainland", "Caribbean")


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th ``weekday`` (Mon=0) of a month; n=-1 means the last one."""
    if n > 0:
        d = date(year, month, 1)
        d += timedelta(days=(weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    d = date(year, month + 1, 1) - timedelta(days=1) if month < 12 else date(year, 12, 31)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def holiday_windows(year: int) -> list[dict]:
    """Holiday windows for one calendar year.

    Each window: name, start, end (inclusive), the actual holiday day(s), school-break flag
    and per-region demand uplift.
    """
    thanksgiving = _nth_weekday(year, 11, 3, 4)
    memorial = _nth_weekday(year, 5, 0, -1)
    labor = _nth_weekday(year, 9, 0, 1)
    eas = easter(year)
    lny = LUNAR_NEW_YEAR.get(year)
    w = [
        dict(name="Thanksgiving", start=thanksgiving - timedelta(days=5),
             end=thanksgiving + timedelta(days=3), days=[thanksgiving], school=True,
             uplift={"Hawaii": 1.50, "US Mainland": 1.45, "Caribbean": 1.35}),
        dict(name="Christmas & New Year", start=date(year, 12, 18), end=date(year, 12, 31),
             days=[date(year, 12, 25), date(year, 12, 31)], school=True,
             uplift={"Hawaii": 1.45, "US Mainland": 1.40, "Caribbean": 1.45,
                     "Europe": 1.35, "Asia": 1.30}),
        dict(name="Christmas & New Year", start=date(year, 1, 1), end=date(year, 1, 2),
             days=[date(year, 1, 1)], school=True,
             uplift={"Hawaii": 1.45, "US Mainland": 1.40, "Caribbean": 1.45,
                     "Europe": 1.35, "Asia": 1.30}),
        dict(name="Spring Break", start=date(year, 3, 7), end=date(year, 4, 6), days=[],
             school=True, uplift={"Hawaii": 1.15, "US Mainland": 1.20, "Caribbean": 1.15}),
        dict(name="Independence Day", start=date(year, 7, 1), end=date(year, 7, 7),
             days=[date(year, 7, 4)], school=True,
             uplift={"US Mainland": 1.15, "Hawaii": 1.10}),
        dict(name="Memorial Day", start=memorial - timedelta(days=2), end=memorial,
             days=[memorial], school=False, uplift={"US Mainland": 1.15}),
        dict(name="Labor Day", start=labor - timedelta(days=2), end=labor, days=[labor],
             school=False, uplift={"US Mainland": 1.15}),
        dict(name="Easter", start=eas - timedelta(days=2), end=eas + timedelta(days=1),
             days=[eas], school=True, uplift={"Europe": 1.20}),
        dict(name="Golden Week", start=date(year, 4, 29), end=date(year, 5, 5), days=[],
             school=False, uplift={"Asia": 1.20}),
    ]
    if lny:
        w.append(dict(name="Lunar New Year", start=lny - timedelta(days=2),
                      end=lny + timedelta(days=5), days=[lny], school=False,
                      uplift={"Asia": 1.30}))
    return w


def seasonality_curve(region: str, dates: pd.DatetimeIndex) -> np.ndarray:
    """Smooth daily seasonal multiplier from monthly anchors (circular interpolation)."""
    anchors = np.array(SEASONALITY[region])
    mid_doy = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], dtype=float)
    xp = np.concatenate([mid_doy - 365, mid_doy, mid_doy + 365])
    fp = np.tile(anchors, 3)
    return np.interp(dates.day_of_year.to_numpy(dtype=float), xp, fp)


def make_calendar(
    cfg: DataConfig, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (public calendar, hidden uplift table).

    The public calendar is what the business knows in advance (holidays, school breaks,
    local events). The uplift table holds the true demand multipliers used by the
    generator and is never written to raw data.
    """
    start = pd.Timestamp(cfg.dates.history_start) - pd.Timedelta(days=400)
    dates = pd.date_range(start, pd.Timestamp(cfg.dates.calendar_end), freq="D")
    regions = list(cfg.resorts.per_region)
    years = range(dates[0].year, dates[-1].year + 1)
    windows = [w for y in years for w in holiday_windows(y)]

    frames, uplifts = [], []
    for region in regions:
        cal = pd.DataFrame({"date": dates, "region": region})
        holiday_name = pd.Series(pd.NA, index=dates, dtype="string")
        is_holiday = pd.Series(False, index=dates)
        school = pd.Series(False, index=dates)
        mult = pd.Series(1.0, index=dates)
        for w in windows:
            rng_dates = pd.date_range(w["start"], w["end"])
            rng_dates = rng_dates[(rng_dates >= dates[0]) & (rng_dates <= dates[-1])]
            if len(rng_dates) == 0:
                continue
            applies = region in w["uplift"] or (w["school"] and region in US_REGIONS)
            if not applies:
                continue
            holiday_name.loc[rng_dates] = holiday_name.loc[rng_dates].fillna(w["name"])
            for d in w["days"]:
                if pd.Timestamp(d) in is_holiday.index:
                    is_holiday.loc[pd.Timestamp(d)] = True
            if w["school"] and region in US_REGIONS:
                school.loc[rng_dates] = True
            mult.loc[rng_dates] = np.maximum(mult.loc[rng_dates], w["uplift"].get(region, 1.0))
        # US summer school break (flag only; seasonality already lifts demand)
        if region in US_REGIONS:
            summer = (dates.month * 100 + dates.day >= 615) & (dates.month * 100 + dates.day <= 820)
            school.loc[summer] = True

        # Local events: a few random 3-5 day events per year
        local_event = pd.Series(pd.NA, index=dates, dtype="string")
        for y in years:
            for _ in range(cfg.demand.local_events_per_region_per_year):
                s = pd.Timestamp(date(y, 1, 1)) + pd.Timedelta(days=int(rng.integers(0, 360)))
                ev_dates = pd.date_range(s, periods=int(rng.integers(3, 6)))
                ev_dates = ev_dates[(ev_dates >= dates[0]) & (ev_dates <= dates[-1])]
                local_event.loc[ev_dates] = str(rng.choice(EVENT_NAMES))
                mult.loc[ev_dates] = mult.loc[ev_dates] * (1 + cfg.demand.local_event_uplift)

        cal["holiday_name"] = holiday_name.to_numpy()
        cal["is_holiday"] = is_holiday.to_numpy()
        cal["school_break"] = school.to_numpy()
        cal["local_event"] = local_event.to_numpy()
        frames.append(cal)
        uplifts.append(pd.DataFrame({"date": dates, "region": region,
                                     "season": seasonality_curve(region, dates),
                                     "uplift": mult.to_numpy()}))

    calendar = pd.concat(frames, ignore_index=True)
    calendar = calendar[calendar["date"] >= pd.Timestamp(cfg.dates.history_start)
                        - pd.Timedelta(days=365)].reset_index(drop=True)
    return calendar, pd.concat(uplifts, ignore_index=True)
