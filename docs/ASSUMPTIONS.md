# ResortGPT — Data & Business Assumptions

No dataset was provided with the brief, so ResortGPT runs on a **seeded synthetic dataset**.
Every number below is configurable in [`configs/data.yaml`](../configs/data.yaml); the
generator code lives in [`src/resortgpt/data/generator/`](../src/resortgpt/data/generator/).
The schemas and cleaning rules do not depend on the generator, so real extracts can be dropped
into `data/raw/` and run through `pipeline clean` unchanged.

## 1. Time frame
| Item | Value | Why |
|---|---|---|
| Observed history | 2023-09-01 → 2026-08-31 (3 years) | Two full seasonal cycles plus the warm-up needed for 364-day lags |
| Cutoff ("today") | 2026-08-31 | The 90-day forecast window then covers Sep 1 – Nov 29, 2026, which includes Thanksgiving |
| Holdout | 2026-09-01 → 2026-11-29 | The true outcomes are generated and hidden in `data/labels/`, so the real forward forecast can be scored and not only the backtest |
| Snapshot rule | Bookings made after the cutoff are excluded, and cancellations dated after the cutoff are hidden (shown as `confirmed`) | This mirrors what the business actually knows on the cutoff date |

## 2. Portfolio
- 40 resorts in 5 regions: Hawaii 7, Caribbean 8, Europe 9, Asia 7, US Mainland 9. The locations are real places; the resorts are fictional.
- 3 GRI brands plus 5 partner brands, which are used only for exchanges.
- Tier mix: Luxury 25%, Upscale 45%, Standard 30%. Base ADR (1BR, mid-season) is $520, $330 and $190 respectively, with a ±15% resort-level factor on top.
- Each resort has 25–120 units. Capacity is fixed over the period: no renovations or new units.

## 3. Demand model (what the forecast must learn)
Demand for each resort and check-in date:

```
S(d)        = seasonality(region, day-of-year) × holiday/event uplift          (seasonal pressure)
requests_c  = rooms × base_occ(0.58–0.80) × share_c × S^e_c / mean(S^e_c)
              × 1.03^years × regime_shift × exp(AR(1) noise) × [price_index^-1.2 if cash]
owner stays = week entitlements (see §4a), placed before any other request
```

Each booking channel c has its own seasonality exponent `e_c`, so channel mix shifts between peak and off-peak dates (see §4a).

| Driver | Assumption |
|---|---|
| Seasonality | Monthly curves per region, interpolated smoothly. Caribbean peaks in Dec–Apr and dips in Sep–Oct (hurricane season); Europe peaks in Jun–Sep; Hawaii is bimodal (winter and summer) |
| Holidays | Thanksgiving: Saturday before through Sunday after, ×1.5 Hawaii, ×1.45 US Mainland, ×1.35 Caribbean. Christmas/New Year (Dec 18 – Jan 2): ×1.45 Hawaii and Caribbean, ×1.4 US Mainland, ×1.35 Europe, ×1.3 Asia. Spring break ×1.15–1.2. Easter ×1.2 (Europe). Lunar New Year ×1.3 and Golden Week ×1.2 (Asia). July 4, Memorial Day and Labor Day (US) |
| Local events | 3 random 3–5 day events per region per year, ×1.15. They appear in the public calendar |
| Growth | +3% demand per year |
| Regime shift | Europe +15% from 2025-06-01 (new direct flights). This is a structural break the model has to adapt to |
| Noise | AR(1) daily noise on the log scale, σ = 0.06, φ = 0.7 |
| Price elasticity | −1.2. Each resort has a weekly random-walk price index that moves ADR and demand in opposite directions |
| Arrival day | Fri, Sat and Sun arrivals are 1.25×, 1.5× and 1.15× more common than other days, because weekly stays dominate |
| Capacity | Owner stays are placed first because they are contractual. All other requests are accepted first-come-first-served by booking date while a unit is free on every night. Peak dates genuinely sell out (about 8% of resort-days are 100% full and 15% are at 95% or more), so observed occupancy is **censored at capacity** |

## 3a. Hidden (unconstrained) demand
- Requests refused because the resort was full are **never written to the bookings table**. The system only sees the bookings that fit, exactly as a real PMS would.
- The true refused room-nights per resort × date × payment type are saved as hidden truth in `data/labels/turned_away_demand.parquet`, tagged `history` or `holdout`. This file is used **only** to score the D1 unconstrained-demand estimate and is never a model input.
- About 93% of refused demand is cash, because cash guests book last.

## 4. Bookings
| Item | Assumption |
|---|---|
| Length of stay | 2–14 nights; 7 nights is the most common (30%). Owner stays are always 7 nights |
| Member link | Owner, points and exchange bookings carry a `member_id`. Direct and OTA rentals have no `member_id`; this missing value is intentional and explicit |
| Cancellations | p = min(0.45, 0.08 + 0.0007 × lead_days) × channel multiplier (OTA 1.6×, owner 0.6×) × rate plan (non-refundable 0.15×) × a hidden per-member propensity (lognormal, mean 1, σ 0.8: some members cancel habitually). The overall rate is about 12% (flexible cash 13%, non-refundable 2%). The cancel date is uniform between the booking date and check-in |
| Rate plans | Cash guests choose flexible or non-refundable (10% cheaper): 30% of direct and 40% of OTA bookings are non-refundable. Member channels are always flexible |
| ADR | base × room type (studio 0.8 … 3BR 1.7) × (season × uplift)^0.6 × 1.04^years × price index × weekend +5% × lognormal noise (σ = 0.08) |
| Daily occupancy | Derived **only** from curated bookings (single source of truth): occupancy = rooms_sold / rooms_available, RevPAR = revenue / rooms_available. Also split into `rooms_owner/exchange/tokens/cash`, with `net_revenue` and `cash_adr` |

## 4a. Channels, payment types and economics (inventory allocation)
`revenue` = room value (ADR × nights) for every booking. `net_revenue` = what the booking is actually worth to GRI; it is derived in cleaning from the config, never stored raw.

| Channel → payment type | Demand shape (`e_c`) | Mean lead | Value to GRI (`net_revenue`) |
|---|---|---|---|
| owner → **owner** | Entitlements: each member owns 1 (Silver), 1–2 (Gold) or 2–3 (Platinum) consecutive weeks at their home resort and uses each week with probability 0.75 (0.25 for dormant owners). Saturday check-in | 150 d | $0, because the stay is contractual and paid through maintenance fees. Owners are never refused |
| exchange → **exchange** | Almost flat across the year (0.3), 18% of non-owner demand | 150 d | Flat $199 exchange fee |
| points → **tokens** | Moderate (0.9), 27% | 90 d | Room value × 0.70. The room is priced at 70% of rack in tokens, and the tokens burnt reduce the token liability |
| direct → **cash** | Very peak-sensitive (1.8), 25% | 40 d | Full room revenue |
| ota → **cash** | Most peak-sensitive (2.0), 30% | 18 d | Room revenue × 0.82 (18% OTA commission) |

- **Why misallocation happens:** exchange and token guests book months ahead and fill peak dates before the higher-value cash guests arrive. Those cash guests are then turned away (§3a). This is the problem the D1 channel-allocation recommendation solves.
- **Owned resort:** chosen in proportion to resort size, so owner load is about 12–13% of capacity everywhere. Half of members own in their region of residence.
- **Who books with tokens or through exchange:** member draws are weighted by propensity. Tokens are weighted by ownership points × persona affinity (loyal redeemers 1.5, deal hunters 1.2, partner explorers 0.5, hoarders 0.15, dormant owners 0.05). Exchange is weighted by weeks owned (dormant owners ×0.1).
- **Token payment:** the cost in tokens is debited from the member's ledger on the booking date, using the FIFO lots. If the balance is short, the member pays the remainder in cash. `tokens_redeemed` on the booking equals the ledger `redeem` row carrying that `booking_id`. If the booking is cancelled, the tokens come back as a `refund` transaction. Token-paid stays do not earn stay tokens.

## 5. Members & tokens
| Item | Assumption |
|---|---|
| Members | 20,000 legitimate members. Tiers: Silver 55%, Gold 32%, Platinum 13%. Median ownership points by tier: 4k, 10k and 25k |
| Token value | 1 Resort Token (RT) = $1.00 of redemption value |
| Issuance | Annual ownership grant = 25% of ownership points (paid on the join anniversary); stay earn = 0.10 RT per $ of stay revenue; 1,000 RT sign-up bonus for members who join during the history window; plus purchases |
| Opening balance | Members who joined before the history window start with 0.3–2× their annual grant, split into lots aged 0–23 months |
| Expiry | Lots expire 24 months after they are earned, consumed FIFO (oldest first). Expired tokens are the breakage |
| Behaviour | Hidden personas: loyal redeemer 35%, hoarder 20%, deal hunter 15%, dormant owner 15%, partner explorer 15%. These are used later to check the D3 segmentation |
| Promotions | Purchase campaigns in Mar 2024, Jun–Jul 2025 and Mar 2026. Deal hunters respond fully to them; other members respond at 20% |
| Manual review | Any single redemption ≥ 5,000 RT is reviewed by hand. Structuring fraud stays just under this threshold |

## 6. Injected data-quality issues (cleaned)
Rates are shares of raw rows. Every injected record is logged in `data/labels/dq_manifest.parquet`. The cleaner never reads this file; it is used only to score the cleaning afterwards.

| Table | Issue | Rate | Cleaning rule |
|---|---|---|---|
| bookings | exact duplicate | 1.0% | drop identical rows |
| bookings | near duplicate (double submit) | 0.5% | same member, resort, dates and room type → keep the earliest `booking_id` |
| bookings | missing ADR | 1.0% | impute the median for resort × room type × month |
| bookings | ADR ×100 typo | 0.1% | ADR above 10× the resort/room median → set to null, then impute |
| bookings | negative ADR (sign error) | 0.2% | absolute value |
| bookings | check-out before check-in | 0.2% | swap the two dates |
| bookings | DD/MM/YYYY dates (legacy export) | 0.5% | parse as ISO, falling back to day-first |
| bookings | casing and whitespace in categories | 1.0% | strip and lowercase |
| bookings | unknown `resort_id` | 0.1% | drop the row (referential integrity) |
| bookings | PMS feed outage, one resort, 14 days (from 2025-02-03) | — | flag runs of ≥3 zero-sale days at a normally busy resort as `is_outage`, and flag ±14 days around them as `is_outage_adjacent`. Both are excluded from training and never silently imputed |
| token_txn | exact duplicate | 0.3% | drop |
| token_txn | missing `ip_country` | 1.0% | fill with `UNKNOWN`. Kept as a value because it can be a fraud signal |
| token_txn | casing in `type` | 0.5% | strip and lowercase |
| members | missing `age_band` | 2% | fill with `unknown` |

## 7. Injected fraud (NOT cleaned — left for D3 detection)
Fraudulent records look like valid data, so removing them in cleaning would require already knowing the answer. They stay in the curated tables. Labels are stored only in `data/labels/fraud_labels.parquet` (at member, transaction and booking level) and are never used as model features.

| Pattern | Volume | Signature |
|---|---|---|
| Account takeover | 40 members | New device, foreign IP and a night-time drain of 90–100% of the balance within about an hour |
| Token farming rings | 8 rings of 5–12 new accounts | Sign-up bonuses funnelled to a sink account; feeders share 1–2 devices; the sink redeems at partners |
| Structuring | 30 members | Large purchase, then 6–15 redemptions at 92–99.5% of the 5,000 RT review threshold within 3 days |
| Partner collusion | 250 members at partner P07 | About 6 extra round-number redemptions per year at P07 in the last 12 months |
| Dormant reactivation | 40 members | No member activity for 13+ months, then 95–100% of the balance drained from a new device |
| Booking point farming | 15 members | Bursts of 8–20 large bookings cancelled within a day; points credited at booking are never reversed |

## 8. Known simplifications
- A booking holds its unit from the booking date until it is cancelled, so a full night can re-open and be refilled. If a cancellation comes too late to resell, the unit stays empty (spoilage); this is what overbooking recovers.
- Room types do not have separate inventories; capacity is counted in total units.
- Demand that could not be served (sell-outs) is not wait-listed. It is dropped from the visible data and kept only as hidden truth (§3a).
- Refused guests do not try a nearby resort or a different date (no demand recapture).
- Cancelled token bookings are refunded as a new lot, which resets their expiry clock.
- Exchange requests do not consume inventory.
- Seasonality patterns are illustrative; they are not calibrated to GRI's real data.

## 9. D1 forecast, hidden demand and allocation (modelling assumptions)
Configured in [`configs/forecast.yaml`](../configs/forecast.yaml); code in [`src/resortgpt/forecast/`](../src/resortgpt/forecast/).

| Item | Assumption |
|---|---|
| Forecast origin | The cutoff (2026-08-31). The forecast covers 1–90 days ahead, and the hidden holdout is used only for scoring |
| As-of features | Every feature row is built "as of" an origin date: calendar, bookings on the books by channel (booked by then and not yet cancelled), last year's actuals and pickup at the same lead time, the trailing 28-day level and the year-on-year trend. A test rebuilds the data as it looked on an origin date and checks the features are identical |
| Training | Weekly origins from 2024-03-01, each with 1–90 day horizons. One global LightGBM model per quantile (P10/P50/P90) for occupancy and RevPAR. Outage and outage-adjacent nights are excluded |
| Backtest | Rolling origins 2025-08-31, 2025-11-30 and 2026-05-31. Each fold trains only on nights observed before its origin. Baselines: seasonal naive (same weekday last year), pickup (on the books + last year's pickup) and Prophet per resort |
| Hidden demand | Stay-level booking-pace estimator. Replaying bookings and cancellations gives, for each night, the first day every unit was held (close-out); owner stays are blocked in advance. Total demand of a closed stay window = stays booked up to close-out ÷ the share of that channel's stays normally booked that early (pace curves from stays that never met a closed night). Turned away = that total minus every stay that got in, refills included. No threshold is tuned on the truth |
| Cancellation risk | LightGBM classifier on snapshots of the books, taken every 14 days. A row is a booking on the books at the snapshot; the label is whether it cancelled before check-in. Features: lead time, days held, days to check-in, channel, payment type, rate plan, room type, resort, price vs resort norm, stay length and party size, and the member's bookings and cancellations up to the snapshot. When trained as of a date, only snapshots with check-in on or before that date are used |
| Overbooking | Only on nights whose forecast demand (all channels, P50) reaches capacity. Buffer = floor(E[cancelled room-nights] − 1.645 × sd), so P(walk) ≤ 5%, capped at 10% of units. A forward recommendation only: it is planned for the next 90 nights from the bookings on the books today and is never replayed on past dates (not in the holdout report, not in the Time Machine) |
| Time Machine | For each past date, the curated data is cut back to what was known at the end of that day (`engine.as_of`), and every model is retrained on it: monthly dates Jan 2025 – Jun 2026, 150 trees, training origins every 14 days. The next 90 days are replayed with the same allocation and pricing rules (overbooking is forward-only and not replayed); the cancellation model is still scored as a check. "What happened" at sold-out nights is our own pace estimate on the full history; the hidden truth is shown only as a check |
| Channel demand | Per-channel quantile models are trained on unconstrained demand (sold + estimated turned away). Owner stays are forecast as observed, because they are contractual |
| Channel value | Net value per room-night by resort × month × payment type over the last 365 days of stays (from `net_revenue`) |
| Allocation | Littlewood's rule protects cash against tokens; EMSR-b sets the nested exchange limit. Demand is taken as normal, with σ = (P90 − P10) / 2.56. Policies are replayed per night against the true holdout demand: exchange and token guests book first, cash last. Displaced exchange and token demand is not re-accommodated on other dates (a conservative assumption) |
| Pricing / promotion | Constant price elasticity −1.2 on cash demand (an assumption to replace with an A/B-test estimate). Rate rises from 5% to 25% are tested on nights forecast at 95% or more; a 15% cash discount is tested on nights under 60% and kept only if net positive |
| Staffing | One housekeeper turns 14 occupied units per shift, at $240 per fully loaded shift. The roster is sized on P90 occupancy and compared with a flat roster sized for each resort's busiest day |
