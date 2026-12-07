"""Resort portfolio generator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from resortgpt.common.config import DataConfig

# (location, city, country, lat, lon). Real place names, fictional resorts.
LOCATIONS: dict[str, list[tuple[str, str, str, float, float]]] = {
    "Hawaii": [
        ("Maui Kaanapali", "Lahaina", "US", 20.92, -156.69),
        ("Maui Wailea", "Wailea", "US", 20.69, -156.44),
        ("Waikiki", "Honolulu", "US", 21.28, -157.83),
        ("Ko Olina", "Kapolei", "US", 21.34, -158.12),
        ("Kona Coast", "Kailua-Kona", "US", 19.64, -155.99),
        ("Kauai Poipu", "Koloa", "US", 21.88, -159.46),
        ("Kauai Princeville", "Princeville", "US", 22.22, -159.48),
    ],
    "Caribbean": [
        ("Aruba Palm Beach", "Noord", "AW", 12.58, -70.04),
        ("St. Thomas", "Charlotte Amalie", "VI", 18.34, -64.93),
        ("Punta Cana", "Punta Cana", "DO", 18.58, -68.40),
        ("Cancun", "Cancun", "MX", 21.16, -86.85),
        ("Montego Bay", "Montego Bay", "JM", 18.47, -77.92),
        ("Nassau", "Nassau", "BS", 25.05, -77.36),
        ("Grand Cayman", "George Town", "KY", 19.29, -81.37),
        ("St. Lucia", "Castries", "LC", 14.01, -60.99),
    ],
    "Europe": [
        ("Algarve", "Albufeira", "PT", 37.09, -8.25),
        ("Marbella", "Marbella", "ES", 36.51, -4.88),
        ("Mallorca", "Palma", "ES", 39.57, 2.65),
        ("Tenerife", "Adeje", "ES", 28.12, -16.73),
        ("Amalfi Coast", "Sorrento", "IT", 40.63, 14.38),
        ("Crete", "Chania", "GR", 35.51, 24.02),
        ("Cote d'Azur", "Cannes", "FR", 43.55, 7.02),
        ("Scottish Highlands", "Aviemore", "GB", 57.19, -3.83),
        ("Tyrol", "Innsbruck", "AT", 47.27, 11.40),
    ],
    "Asia": [
        ("Phuket", "Patong", "TH", 7.90, 98.30),
        ("Bali", "Nusa Dua", "ID", -8.80, 115.23),
        ("Okinawa", "Onna", "JP", 26.50, 127.85),
        ("Niseko", "Kutchan", "JP", 42.86, 140.70),
        ("Langkawi", "Kuah", "MY", 6.33, 99.73),
        ("Da Nang", "Da Nang", "VN", 16.05, 108.25),
        ("Goa", "Candolim", "IN", 15.52, 73.76),
    ],
    "US Mainland": [
        ("Orlando", "Orlando", "US", 28.54, -81.38),
        ("Las Vegas", "Las Vegas", "US", 36.17, -115.14),
        ("Myrtle Beach", "Myrtle Beach", "US", 33.69, -78.89),
        ("Park City", "Park City", "US", 40.65, -111.50),
        ("Lake Tahoe", "South Lake Tahoe", "US", 38.94, -119.98),
        ("Sedona", "Sedona", "US", 34.87, -111.76),
        ("Branson", "Branson", "US", 36.64, -93.22),
        ("Williamsburg", "Williamsburg", "US", 37.27, -76.71),
        ("Cape Cod", "Hyannis", "US", 41.65, -70.28),
    ],
}

AMENITIES = ["pool", "spa", "kids_club", "golf", "beach_access", "ski_access",
             "fitness", "restaurant", "water_park", "marina"]


def make_resorts(cfg: DataConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Create the resort master table.

    Hidden generation parameters (``base_occupancy``, ``adr_factor``) are returned in
    columns prefixed with ``_`` and must be dropped before anything is written to raw.
    """
    rc = cfg.resorts
    tiers = list(rc.tier_mix)
    tier_p = np.array(list(rc.tier_mix.values()))
    rows = []
    idx = 1
    for region, n in rc.per_region.items():
        locs = LOCATIONS[region]
        for i in range(n):
            loc, city, country, lat, lon = locs[i % len(locs)]
            suffix = "" if i < len(locs) else f" {i // len(locs) + 1}"
            brand = rc.brands[idx % len(rc.brands)]
            tier = str(rng.choice(tiers, p=tier_p))
            n_amen = int(rng.integers(3, 7))
            amen = sorted(rng.choice(AMENITIES, size=n_amen, replace=False).tolist())
            rows.append(
                {
                    "resort_id": f"R{idx:03d}",
                    "name": f"{brand} {loc}{suffix}",
                    "brand": brand,
                    "region": region,
                    "country": country,
                    "city": city,
                    "lat": lat,
                    "lon": lon,
                    "room_count": int(rng.integers(rc.room_count[0], rc.room_count[1] + 1)),
                    "tier": tier,
                    "amenities": "|".join(amen),
                    "_base_occupancy": float(rng.uniform(*rc.base_occupancy)),
                    "_adr_factor": float(rng.uniform(0.85, 1.15)),
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def public_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop hidden ``_``-prefixed generation columns."""
    return df[[c for c in df.columns if not c.startswith("_")]].copy()
