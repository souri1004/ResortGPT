"""Build every dataset the concierge needs.

    python -m resortgpt.data.build_concierge_data

Outputs
- data/curated/members.csv               demo members + 2,000 synthetic members
- data/curated/availability_forecast.csv expected occupancy per resort per night, next 365 days
- data/curated/seasonal_curve.csv        seasonal curve learned from Hotel Booking Demand
- data/reports/hotel_bookings_quality.md data-quality report
- data/docs/resorts/*.md                 one knowledge-base page per resort (from resorts.json)

The availability file is a stand-in for the Domain 1 forecast: same columns the forecast service
will publish. Nights within 90 days are labelled `forecast_stub`; later nights `seasonal_baseline`.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from resortgpt.common import calendar
from resortgpt.common.config import load_config, project_root
from resortgpt.common.logging import get_logger
from resortgpt.data import hotel_bookings as hb

log = get_logger(__name__)

FIRST = ["Ava", "Liam", "Mia", "Noah", "Zoe", "Ethan", "Aria", "Lucas", "Isla", "Arjun", "Priya", "Kenji",
         "Yuki", "Mateo", "Lucia", "Omar", "Leila", "Hana", "Diego", "Nora", "Ravi", "Anika", "Sam", "Elena"]
LAST = ["Patel", "Smith", "Garcia", "Chen", "Kim", "Nguyen", "Silva", "Khan", "Rossi", "Mueller", "Sato",
        "Lopez", "Brown", "Singh", "Cohen", "Haddad", "Novak", "Okafor", "Larsen", "Costa"]
PREFS = ["beach", "family", "spa", "ski", "hiking", "golf", "quiet", "city", "theme parks", "wellness"]


def load_resorts(cfg) -> list[dict]:
    return json.loads(cfg.path("resorts").read_text(encoding="utf-8"))["resorts"]


# ---------------------------------------------------------------- members
def build_members(cfg, n: int = 2000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    resorts = [r for r in load_resorts(cfg) if not r["partner"]]
    demo = json.loads(cfg.path("demo_members").read_text(encoding="utf-8"))["members"]

    tiers = rng.choice(["Silver", "Gold", "Platinum"], size=n, p=[0.6, 0.3, 0.1])
    rows = []
    for i, tier in enumerate(tiers):
        tenure_days = int(rng.integers(60, 365 * 9))
        base_pts = {"Silver": (0, 24000), "Gold": (25000, 49000), "Platinum": (50000, 95000)}[tier]
        points = int(rng.integers(*base_pts) // 100 * 100)
        nights = int(max(0, points / 1000 + rng.normal(0, 3)))
        home = resorts[int(rng.integers(len(resorts)))]
        balance = int(rng.gamma(2.0, {"Silver": 700, "Gold": 1800, "Platinum": 4500}[tier]) // 10 * 10)
        rows.append({
            "member_id": f"M{2000 + i}",
            "first_name": FIRST[int(rng.integers(len(FIRST)))],
            "last_name": LAST[int(rng.integers(len(LAST)))],
            "email": f"member{2000 + i}@example.com",
            "tier": tier,
            "join_date": (date(2026, 12, 1) - timedelta(days=tenure_days)).isoformat(),
            "qualifying_points_12m": points,
            "qualifying_nights_12m": nights,
            "token_balance": balance,
            "tokens_expiring_90d": int(balance * rng.choice([0, 0, 0.1, 0.25])) // 10 * 10,
            "home_resort_id": home["resort_id"],
            "ownership_week": int(rng.integers(1, 53)),
            "ownership_season": rng.choice(["Peak", "High", "Value"], p=[0.25, 0.45, 0.30]),
            "preferences": ";".join(rng.choice(PREFS, size=int(rng.integers(1, 4)), replace=False)),
        })
    synthetic = pd.DataFrame(rows)
    demo_df = pd.DataFrame([{k: v for k, v in m.items() if not k.startswith("_")} for m in demo])
    return pd.concat([demo_df, synthetic], ignore_index=True)


# ---------------------------------------------------------------- availability
NETWORK_MEAN_OCC = 0.66   # assumption: GRI network average occupancy
NETWORK_SEASONAL_SD = 0.11  # assumption: how far busy/quiet seasons move from the mean


def rescale_curve(curve: pd.Series) -> pd.Series:
    """Keep the *shape* of the real seasonal curve, set its level to the GRI assumptions."""
    z = (curve - curve.mean()) / curve.std()
    return NETWORK_MEAN_OCC + NETWORK_SEASONAL_SD * z


def build_availability(cfg, curve: pd.Series, start: date, days: int = 365, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    curve = rescale_curve(curve)
    horizon = int(cfg.get_in("availability", "forecast_horizon_days", default=90))
    rows = []
    for r in load_resorts(cfg):
        for d in range(days):
            day = start + timedelta(days=d)
            doy = (day.timetuple().tm_yday - 1 - r["season_shift_days"]) % 366 + 1
            occ = curve.loc[doy] * r["demand_factor"]
            peak = calendar.is_peak(day)
            if peak:
                occ += 0.16 if r["region"] in ("hawaii", "caribbean_mexico", "us_mainland") else 0.08
            occ += rng.normal(0, 0.035)
            occ = float(np.clip(occ, 0.25, 0.99))
            spread = 0.04 + 0.08 * min(d, 365) / 365       # uncertainty grows with distance
            rows.append({
                "resort_id": r["resort_id"],
                "date": day.isoformat(),
                "occ_p50": round(occ, 3),
                "occ_p90": round(min(occ + spread, 1.0), 3),
                "peak_period": peak or "",
                "source": "forecast_stub" if d < horizon else "seasonal_baseline",
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- resort pages
def resort_page(r: dict, region_names: dict[str, str]) -> str:
    kind = f"Partner resort ({r['brand']})" if r["partner"] else f"GRI resort ({r['brand']})"
    amen = "\n".join(f"- {a}" for a in r["amenities"])
    partner_note = ("\nThis is a partner resort. The token price above already includes the partner rate "
                    "of 1.25x. Partner stays earn 500 qualifying points per night.\n") if r["partner"] else (
                    "\nGRI stays earn 1,000 qualifying points per night.\n")
    return f"""---
doc_id: resort_{r['resort_id'].lower().replace('-', '_')}
title: {r['name']}
doc_type: resort
version: "2026.1"
effective_date: 2026-01-01
region: {r['region']}
resort_id: {r['resort_id']}
---
# {r['name']}

## Overview
{r['name']} is a {kind.lower()} in {r['area']}, {r['country']} ({region_names[r['region']]} region). {r['description']}
The resort has {r['units']} units.

## Amenities
{amen}

## Token price
A standard night at {r['name']} costs {r['tokens_per_night']} Resort Tokens (RT). During peak periods a 25% peak surcharge applies, except for Platinum members.
{partner_note}"""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default=None, help="first forecast date (default: today)")
    args = parser.parse_args(argv)
    build_all(start=date.fromisoformat(args.start) if args.start else date.today())


def build_all(cfg=None, start: date | None = None) -> dict[str, Path]:
    cfg = cfg or load_config()
    start = start or date.today()
    root = project_root()
    curated = cfg.path("members").parent
    curated.mkdir(parents=True, exist_ok=True)
    reports = root / "data" / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    raw_path = root / "data" / "external" / "hotel_bookings.csv"
    if raw_path.exists():
        cleaned, rep = hb.clean(hb.load_raw(raw_path))
        occ = hb.daily_occupancy(cleaned)
        curve = hb.seasonal_curve(occ)
        (reports / "hotel_bookings_quality.md").write_text(hb.report_markdown(rep, occ, curve), encoding="utf-8")
        log.info("Seasonal curve learned from %s (%s rows after cleaning)", raw_path.name, f"{rep.rows_out:,}")
    else:
        curve = hb.synthetic_curve()
        log.warning("%s not found: using a synthetic seasonal curve. Run `python -m resortgpt.data.download`.", raw_path)
    curve.rename("occupancy").to_frame().rename_axis("day_of_year").to_csv(curated / "seasonal_curve.csv")

    members = build_members(cfg)
    members.to_csv(cfg.path("members"), index=False)
    avail = build_availability(cfg, curve, start)
    avail.to_csv(cfg.path("availability"), index=False)

    region_names = json.loads(cfg.path("resorts").read_text(encoding="utf-8"))["regions"]
    resort_dir = cfg.path("docs_dir") / "resorts"
    resort_dir.mkdir(parents=True, exist_ok=True)
    for r in load_resorts(cfg):
        (resort_dir / f"{r['resort_id'].lower()}.md").write_text(resort_page(r, region_names), encoding="utf-8")

    log.info("Built %s members, %s availability rows from %s, %s resort pages",
             f"{len(members):,}", f"{len(avail):,}", start, len(load_resorts(cfg)))
    return {"members": cfg.path("members"), "availability": cfg.path("availability"), "resort_pages": resort_dir}


if __name__ == "__main__":
    main()
