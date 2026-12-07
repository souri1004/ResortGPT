# Concierge data: what is real, what is synthetic, and why

The problem statement gives no GRI data, so the concierge runs on a mix of one real public dataset
and synthetic GRI data generated from written-down assumptions. Everything is reproducible:

```powershell
python -m resortgpt.data.download                 # real data -> data/external/ (+ MANIFEST.json with sha256)
python -m resortgpt.data.build_concierge_data     # synthetic GRI data -> data/curated/, data/docs/resorts/
python -m resortgpt.concierge.ingest.indexer      # search index -> data/index/
```

## Real data

| Data | Source | Used for |
|---|---|---|
| Hotel Booking Demand (119,390 bookings, 2015-2017) | Antonio, de Almeida & Nunes (2019), *Data in Brief*; via TidyTuesday | Shape of the seasonal occupancy curve (which months are busy) |
| US public holidays | `holidays` Python package | Thanksgiving and other date phrases, peak periods |

Cleaning steps and counts are in `data/reports/hotel_bookings_quality.md` (826 rows removed,
ADR capped at the 99.9th percentile, duplicates kept because the dataset has no booking id).

## Synthetic data and its assumptions

| Item | Assumption | Why |
|---|---|---|
| Knowledge base (`data/docs/*.md`) | Fictional GRI policies written for this project; v1 of the token terms kept in `archive/` | Lets us test version supersession and citations on realistic policy text |
| 15 resorts (`data/reference/resorts.json`) | Fictional; 12 GRI + 3 partner resorts across the 5 regions in the PS | Resort pages are generated from this file, so documents and tools never disagree |
| Members (`data/curated/members.csv`) | 2,000 generated (seed 7) + 5 hand-made demo members; tiers 60/30/10% Silver/Gold/Platinum | Demo members each show one behaviour (close to Platinum, blocked by tenure, ...) |
| Network occupancy level | Mean 66%, seasonal SD 11% (`NETWORK_MEAN_OCC`, `NETWORK_SEASONAL_SD`) | The real hotel runs at ~80-98% in summer; a resort network averages lower. We keep the real *shape* and set the *level* |
| Holiday uplift | +16 points in Hawaii, Caribbean/Mexico, US Mainland; +8 elsewhere during peak periods | US holidays drive demand most in US-facing regions |
| Resort differences | `season_shift_days` (southern/ski seasons), `demand_factor` per resort | Maui is busy in winter, the Alps in ski season, Europe's beaches in summer |
| Forecast vs baseline | Days within 90 days are labelled `forecast_stub`; later days `seasonal_baseline`; p90 band widens with distance | Mirrors the real plan: D1's forecast feeds the concierge for the near term |
| "Has space" | Expected occupancy below 85% | Above that, a 3-night peak stay is unlikely to be bookable |

## What would change with real GRI data

- Replace `data/docs/` with the real policy PDFs (the loader already reads PDFs with a `.meta.yaml` sidecar).
- Replace `availability_forecast.csv` with the D1 model's output; the tool reads the same columns.
- Replace `members.csv` with a read-only member API; the RBAC check in `tools.py` stays the same.
