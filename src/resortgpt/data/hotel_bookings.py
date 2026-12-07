"""Hotel Booking Demand dataset: profile, clean and turn into a seasonal occupancy curve.

Every cleaning rule is explicit and counted, and the counts go into the data-quality report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

MONTH_NUM = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}


@dataclass
class CleaningReport:
    rows_in: int = 0
    rows_out: int = 0
    columns: int = 0
    missing_before: dict[str, int] = field(default_factory=dict)
    actions: list[tuple[str, int]] = field(default_factory=list)

    def add(self, action: str, count: int) -> None:
        self.actions.append((action, int(count)))


def load_raw(path: Path) -> pd.DataFrame:
    # The file writes missing agent/company/country as the string "NULL" and children as "NA".
    return pd.read_csv(path, na_values=["NULL", "NA", ""], keep_default_na=True)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    rep = CleaningReport(rows_in=len(raw), columns=raw.shape[1])
    rep.missing_before = {c: int(n) for c, n in raw.isna().sum().items() if n > 0}
    df = raw.copy()

    dupes = df.duplicated()
    rep.add("Exact duplicate rows kept (the dataset has no booking id, so identical bookings can be real)", dupes.sum())

    df["children"] = df["children"].fillna(0).astype(int)
    rep.add("children missing -> 0", rep.missing_before.get("children", 0))
    for col, fill in (("agent", "none"), ("company", "none"), ("country", "UNK")):
        df[col] = df[col].astype("object").where(df[col].notna(), fill)
        rep.add(f"{col} missing -> '{fill}'", rep.missing_before.get(col, 0))

    guests = df["adults"] + df["children"] + df["babies"]
    rep.add("Dropped: bookings with zero guests", (guests == 0).sum())
    df = df[guests > 0]

    nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    rep.add("Dropped: zero-night stays", (nights == 0).sum())
    df = df[nights > 0]

    rep.add("Dropped: negative ADR", (df["adr"] < 0).sum())
    df = df[df["adr"] >= 0]
    cap = df["adr"].quantile(0.999)
    rep.add(f"ADR capped at 99.9th percentile ({cap:.0f})", (df["adr"] > cap).sum())
    df["adr"] = df["adr"].clip(upper=cap)

    df["arrival_date"] = pd.to_datetime(dict(
        year=df["arrival_date_year"], month=df["arrival_date_month"].map(MONTH_NUM),
        day=df["arrival_date_day_of_month"]))
    df["nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    rep.rows_out = len(df)
    return df.reset_index(drop=True), rep


def daily_occupancy(df: pd.DataFrame, hotel: str = "Resort Hotel") -> pd.DataFrame:
    """Rooms occupied per night (non-cancelled stays) divided by an estimated capacity."""
    stays = df[(df["hotel"] == hotel) & (df["is_canceled"] == 0)]
    idx = np.repeat(stays.index.values, stays["nights"].values)
    offsets = np.concatenate([np.arange(n) for n in stays["nights"].values])
    nights = stays.loc[idx, "arrival_date"].values + offsets.astype("timedelta64[D]")
    counts = pd.Series(1, index=pd.DatetimeIndex(nights)).groupby(level=0).sum()
    # Trim the partial edges of the data period.
    counts = counts[(counts.index >= "2015-07-01") & (counts.index <= "2017-08-31")]
    capacity = counts.quantile(0.99)  # assumption: the busiest 1% of nights = full house
    out = pd.DataFrame({"rooms": counts, "occupancy": (counts / capacity).clip(upper=1.0)})
    out.attrs["capacity_estimate"] = float(capacity)
    return out


def seasonal_curve(occ: pd.DataFrame, window: int = 15) -> pd.Series:
    """Average occupancy by day of year (1..366), smoothed with a circular rolling mean."""
    by_doy = occ["occupancy"].groupby(occ.index.dayofyear).mean().reindex(range(1, 367)).interpolate(limit_direction="both")
    padded = pd.concat([by_doy.iloc[-window:], by_doy, by_doy.iloc[:window]])
    smooth = padded.rolling(window, center=True).mean().iloc[window:-window]
    smooth.index = range(1, 367)
    return smooth


def synthetic_curve() -> pd.Series:
    """Fallback when the dataset is not downloaded: a summer-peak curve with similar shape."""
    doy = np.arange(1, 367)
    return pd.Series(0.62 + 0.22 * np.cos(2 * np.pi * (doy - 215) / 365), index=doy)


def report_markdown(rep: CleaningReport, occ: pd.DataFrame | None, curve: pd.Series) -> str:
    lines = [
        "# Data quality report: Hotel Booking Demand",
        "",
        "Source: Antonio, de Almeida & Nunes (2019), Data in Brief. See data/external/MANIFEST.json for the exact file.",
        "",
        f"- Rows in: {rep.rows_in:,} · columns: {rep.columns}",
        f"- Rows after cleaning: {rep.rows_out:,} ({rep.rows_in - rep.rows_out:,} removed)",
        "",
        "## Missing values before cleaning",
        "",
        "| Column | Missing |",
        "|---|---|",
        *[f"| {c} | {n:,} |" for c, n in rep.missing_before.items()],
        "",
        "## Cleaning actions",
        "",
        "| Action | Rows affected |",
        "|---|---|",
        *[f"| {a} | {n:,} |" for a, n in rep.actions],
        "",
        "## Seasonal curve (resort hotel, used for the availability baseline)",
        "",
    ]
    if occ is not None:
        lines += [f"- Capacity estimate (99th percentile of rooms occupied per night): {occ.attrs['capacity_estimate']:.0f} rooms",
                  f"- Nights covered: {len(occ):,}"]
    monthly = curve.groupby((curve.index - 1) // 30.5).mean()
    lines += ["", "| Month | Avg occupancy |", "|---|---|"]
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    lines += [f"| {names[int(i)]} | {v:.0%} |" for i, v in monthly.items() if int(i) < 12]
    lines += ["", "Assumptions are listed in docs/ASSUMPTIONS_CONCIERGE_DATA.md."]
    return "\n".join(lines) + "\n"
