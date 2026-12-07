"""Member (owner) master data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from faker import Faker

from resortgpt.common.config import DataConfig

HOME_REGION_MIX = {"US Mainland": 0.40, "Hawaii": 0.10, "Caribbean": 0.10,
                   "Europe": 0.22, "Asia": 0.18}
HOME_COUNTRIES = {
    "US Mainland": (["US", "CA"], [0.9, 0.1]),
    "Hawaii": (["US", "CA", "JP"], [0.8, 0.1, 0.1]),
    "Caribbean": (["US", "CA", "GB"], [0.6, 0.25, 0.15]),
    "Europe": (["GB", "DE", "FR", "ES", "NL"], [0.3, 0.25, 0.2, 0.15, 0.1]),
    "Asia": (["JP", "SG", "AU", "KR", "IN"], [0.25, 0.2, 0.25, 0.15, 0.15]),
}
AGE_BANDS = (["25-34", "35-44", "45-54", "55-64", "65+"], [0.10, 0.22, 0.28, 0.24, 0.16])
ACQ_CHANNELS = (["sales_center", "online", "referral", "partner"], [0.45, 0.25, 0.20, 0.10])


def make_members(cfg: DataConfig, resorts: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Create the member table. Hidden column ``_persona`` drives token behaviour."""
    mc = cfg.members
    n = mc.count
    regions = [r for r in HOME_REGION_MIX if r in cfg.resorts.per_region]
    rp = np.array([HOME_REGION_MIX[r] for r in regions])
    home_region = rng.choice(regions, size=n, p=rp / rp.sum())

    tiers = list(mc.tier_mix)
    tier = rng.choice(tiers, size=n, p=list(mc.tier_mix.values()))
    med = np.array([mc.ownership_points_median[t] for t in tier])
    points = np.round(med * rng.lognormal(0, 0.35, size=n), -2).astype(int)

    join_lo = pd.Timestamp(mc.join_start)
    join_hi = pd.Timestamp(cfg.dates.cutoff) - pd.Timedelta(days=30)
    join_date = join_lo + pd.to_timedelta(
        rng.integers(0, (join_hi - join_lo).days, size=n), unit="D")

    home_country = np.empty(n, dtype=object)
    for r in regions:
        mask = home_region == r
        countries, cp = HOME_COUNTRIES[r]
        home_country[mask] = rng.choice(countries, size=mask.sum(), p=cp)
    # Owned (home) resort: weighted by unit count so owner load is proportional to capacity.
    # Half of members own in their residence region, the rest anywhere.
    rooms = resorts["room_count"].to_numpy(dtype=float)
    home_resort = rng.choice(resorts["resort_id"].to_numpy(), size=n, p=rooms / rooms.sum())
    local = rng.random(n) < 0.5
    for r in regions:
        mask = local & (home_region == r)
        sub = resorts[resorts["region"] == r]
        w = sub["room_count"].to_numpy(dtype=float)
        home_resort[mask] = rng.choice(sub["resort_id"].to_numpy(), size=mask.sum(), p=w / w.sum())
    wk = cfg.owners.weeks_owned
    lo = np.array([wk[t][0] for t in tier])
    hi = np.array([wk[t][1] for t in tier])
    weeks_owned = rng.integers(lo, hi + 1)  # consecutive weeks starting at ownership_week

    personas = list(cfg.tokens.personas)
    pp = np.array([cfg.tokens.personas[p].share for p in personas])
    persona = rng.choice(personas, size=n, p=pp / pp.sum())

    fake = Faker()
    fake.seed_instance(cfg.seed)
    first = [fake.first_name() for _ in range(n)]
    last = [fake.last_name() for _ in range(n)]
    member_id = [f"M{i:06d}" for i in range(1, n + 1)]
    email = [f"{fn}.{ln}{i}@example.com".lower().replace(" ", "").replace("'", "")
             for fn, ln, i in zip(first, last, range(1, n + 1), strict=True)]

    return pd.DataFrame(
        {
            "member_id": member_id,
            "first_name": first,
            "last_name": last,
            "email": email,
            "join_date": join_date,
            "tier": tier,
            "home_region": home_region,
            "home_country": home_country,
            "home_resort_id": home_resort,
            "ownership_points": points,
            "ownership_week": rng.integers(1, 51, size=n),
            "weeks_owned": weeks_owned,
            "age_band": rng.choice(AGE_BANDS[0], size=n, p=AGE_BANDS[1]),
            "acquisition_channel": rng.choice(ACQ_CHANNELS[0], size=n, p=ACQ_CHANNELS[1]),
            "_persona": persona,
            # hidden: multiplies this member's cancellation probability (mean 1)
            "_cancel_propensity": rng.lognormal(-cfg.cancellation.member_propensity_sigma ** 2 / 2,
                                                cfg.cancellation.member_propensity_sigma, size=n),
        }
    )
