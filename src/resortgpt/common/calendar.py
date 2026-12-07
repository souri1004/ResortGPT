"""Holiday and peak-period dates.

Single source of truth for the peak periods named in data/docs/holiday_booking_rules.md, the
availability forecast (holiday uplift) and the concierge's date filters ("Thanksgiving" -> dates).
"""

from __future__ import annotations

import re
from datetime import date, timedelta

import holidays
from dateutil.easter import easter

MONTHS = {
    m: i
    for i, m in enumerate(
        ["january", "february", "march", "april", "may", "june", "july", "august",
         "september", "october", "november", "december"], start=1)
}
MONTH_ABBR = {name[:3]: num for name, num in MONTHS.items()}


def thanksgiving(year: int) -> date:
    us = holidays.US(years=year)
    for day, name in us.items():
        if "Thanksgiving" in name:
            return day
    raise ValueError(f"No Thanksgiving found for {year}")


def peak_periods(year: int) -> dict[str, tuple[date, date]]:
    """Peak periods that *start* in `year`. Matches holiday_booking_rules.md section 'Peak periods'."""
    tg = thanksgiving(year)
    return {
        "Spring break": (date(year, 3, 8), date(year, 3, 21)),
        "Thanksgiving week": (tg - timedelta(days=1), tg + timedelta(days=3)),
        "Christmas and New Year": (date(year, 12, 20), date(year + 1, 1, 3)),
    }


def is_peak(day: date) -> str | None:
    for year in (day.year - 1, day.year):
        for name, (start, end) in peak_periods(year).items():
            if start <= day <= end:
                return name
    return None


def _us_holiday(year: int, keyword: str) -> date | None:
    for day, name in holidays.US(years=year).items():
        if keyword in name:
            return day
    return None


def _next_occurrence(make_range, today: date) -> tuple[date, date]:
    """make_range(year) -> (start, end). Return the first range that has not ended yet."""
    for year in (today.year, today.year + 1, today.year + 2):
        start, end = make_range(year)
        if end >= today:
            return start, end
    raise ValueError("no upcoming occurrence")


def resolve_date_phrase(text: str, today: date) -> tuple[date, date, str] | None:
    """Turn phrases like 'Thanksgiving', 'over Christmas', 'in March', 'next week' into a date range.

    Always picks the next upcoming occurrence relative to `today`.
    """
    t = text.lower()

    holiday_rules = [
        (r"thanksgiving", "Thanksgiving week", lambda y: peak_periods(y)["Thanksgiving week"]),
        (r"christmas|xmas|holiday season|new year", "Christmas and New Year",
         lambda y: peak_periods(y)["Christmas and New Year"]),
        (r"spring break", "Spring break", lambda y: peak_periods(y)["Spring break"]),
        (r"easter", "Easter weekend", lambda y: (easter(y) - timedelta(days=2), easter(y) + timedelta(days=1))),
        (r"(4th of july|fourth of july|july 4|independence day)", "Independence Day weekend",
         lambda y: (date(y, 7, 3), date(y, 7, 6))),
        (r"labou?r day", "Labor Day weekend",
         lambda y: ((_us_holiday(y, "Labor") - timedelta(days=3)), _us_holiday(y, "Labor"))),
        (r"memorial day", "Memorial Day weekend",
         lambda y: ((_us_holiday(y, "Memorial") - timedelta(days=3)), _us_holiday(y, "Memorial"))),
    ]
    for pattern, label, make in holiday_rules:
        if re.search(pattern, t):
            start, end = _next_occurrence(make, today)
            return start, end, f"{label} ({_fmt(start)} to {_fmt(end)})"

    if re.search(r"\bthis weekend\b", t):
        friday = today + timedelta(days=(4 - today.weekday()) % 7)
        return friday, friday + timedelta(days=2), "this weekend"
    if re.search(r"\bnext weekend\b", t):
        friday = today + timedelta(days=(4 - today.weekday()) % 7 + 7)
        return friday, friday + timedelta(days=2), "next weekend"
    if re.search(r"\bnext week\b", t):
        monday = today + timedelta(days=7 - today.weekday())
        return monday, monday + timedelta(days=6), "next week"
    m = re.search(r"\bnext (\d{1,2}) (day|week)s?\b", t)
    if m:
        n = int(m.group(1)) * (7 if m.group(2) == "week" else 1)
        return today, today + timedelta(days=n), f"the next {m.group(1)} {m.group(2)}s"

    for name, num in sorted(MONTHS.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{name}\b", t):
            year = today.year if num >= today.month else today.year + 1
            start = date(year, num, 1)
            end = (date(year + (num == 12), (num % 12) + 1, 1) - timedelta(days=1))
            if start < today <= end:
                start = today
            return start, end, f"{name.capitalize()} {year}"
    return None


def _fmt(d: date) -> str:
    return f"{d.strftime('%b')} {d.day}, {d.year}"


def fmt_range(start: date, end: date) -> str:
    return f"{_fmt(start)} to {_fmt(end)}"
