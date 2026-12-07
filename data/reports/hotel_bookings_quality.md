# Data quality report: Hotel Booking Demand

Source: Antonio, de Almeida & Nunes (2019), Data in Brief. See data/external/MANIFEST.json for the exact file.

- Rows in: 119,390 · columns: 32
- Rows after cleaning: 118,564 (826 removed)

## Missing values before cleaning

| Column | Missing |
|---|---|
| children | 4 |
| country | 488 |
| agent | 16,340 |
| company | 112,593 |

## Cleaning actions

| Action | Rows affected |
|---|---|
| Exact duplicate rows kept (the dataset has no booking id, so identical bookings can be real) | 31,994 |
| children missing -> 0 | 4 |
| agent missing -> 'none' | 16,340 |
| company missing -> 'none' | 112,593 |
| country missing -> 'UNK' | 488 |
| Dropped: bookings with zero guests | 180 |
| Dropped: zero-night stays | 645 |
| Dropped: negative ADR | 1 |
| ADR capped at 99.9th percentile (326) | 119 |

## Seasonal curve (resort hotel, used for the availability baseline)

- Capacity estimate (99th percentile of rooms occupied per night): 184 rooms
- Nights covered: 793

| Month | Avg occupancy |
|---|---|
| Jan | 47% |
| Feb | 64% |
| Mar | 82% |
| Apr | 87% |
| May | 94% |
| Jun | 95% |
| Jul | 95% |
| Aug | 98% |
| Sep | 98% |
| Oct | 89% |
| Nov | 67% |
| Dec | 50% |

Assumptions are listed in docs/ASSUMPTIONS_CONCIERGE_DATA.md.
