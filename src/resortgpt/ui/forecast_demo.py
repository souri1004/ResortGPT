"""Deterministic example forecast rows for the dashboard."""

from dataclasses import dataclass
from datetime import date, timedelta
from itertools import groupby
from math import cos, pi

FORECAST_START = date(2027, 1, 1)
FORECAST_DAYS = 90
PRICING_THRESHOLD = 0.90
PROMOTION_THRESHOLD = 0.55


@dataclass(frozen=True)
class Resort:
    """Inputs for a fictional property."""

    name: str
    region: str
    rooms: int
    baseline_occupancy: float
    nightly_rate: int
    peak_day: int


RESORTS = (
    Resort("Maui Bay Resort", "Hawaii", 280, 0.74, 325, 16),
    Resort("Algarve Dunes Resort", "Europe", 210, 0.62, 185, 76),
    Resort("Cancún Lagoon Resort", "Caribbean", 340, 0.78, 245, 49),
)


@dataclass(frozen=True)
class ForecastDay:
    """Forecast point and occupancy interval for one resort night."""

    date: date
    occupancy: float
    occupancy_p10: float
    occupancy_p90: float
    projected_revenue_usd: float


def forecast_for(resort: Resort) -> list[ForecastDay]:
    """Simulate weekly and seasonal demand with wider intervals at longer lead times."""
    days = []
    for offset in range(FORECAST_DAYS):
        stay_date = FORECAST_START + timedelta(days=offset)
        seasonal_demand = 0.14 * cos(2 * pi * (offset - resort.peak_day) / FORECAST_DAYS)
        weekend_demand = 0.07 if stay_date.weekday() in (4, 5) else 0.0
        occupancy = round(min(1.0, resort.baseline_occupancy + seasonal_demand + weekend_demand), 4)
        uncertainty = 0.05 + 0.04 * offset / (FORECAST_DAYS - 1)
        days.append(
            ForecastDay(
                date=stay_date,
                occupancy=occupancy,
                occupancy_p10=round(max(0.0, occupancy - uncertainty), 4),
                occupancy_p90=round(min(1.0, occupancy + uncertainty), 4),
                projected_revenue_usd=round(occupancy * resort.rooms * resort.nightly_rate, 2),
            )
        )
    return days


def longest_action_window(days: list[ForecastDay], *, promotion: bool) -> list[ForecastDay]:
    """Find the longest run above the pricing or below the promotion threshold."""
    def qualifies(day: ForecastDay) -> bool:
        if promotion:
            return day.occupancy < PROMOTION_THRESHOLD
        return day.occupancy > PRICING_THRESHOLD

    windows = (list(group) for qualifies_now, group in groupby(days, qualifies) if qualifies_now)
    return max(windows, key=len, default=[])
