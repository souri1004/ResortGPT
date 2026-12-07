# ResortGPT — Data Requirements & Free Sources

This file lists the data each domain in [DESIGN.md](DESIGN.md) needs, where to get it for free, and what we generate ourselves.

> **Key fact:** no public dataset exists for timeshare ownership, resort exchanges or a resort token currency (that data is private to companies like GRI). The approach is **hybrid**:
> 1. **Real public datasets** wherever one fits (hotel bookings, holidays, weather, tourism statistics, fraud patterns), so the models and EDA work on real-world behavior.
> 2. A **synthetic generator calibrated to those datasets** for the GRI-specific tables (members, tokens, exchanges), with fraud injected on purpose so we can measure detection.
> 3. **Our own written policy documents** for the RAG concierge. We don't copy real companies' terms and conditions (copyright, and the concierge must answer for fictional GRI).
>
> Every assumption goes into `docs/ASSUMPTIONS.md`. Judges reward this.

**Licenses:** most sources below are free for **non-commercial / research use**, which a hackathon is. Check each license before any commercial reuse, and credit sources in the README.

---

## 1. Data needed per domain (checklist)

| Domain | Data needed | Source type |
|---|---|---|
| D1 Forecast | Historical bookings (lead time, cancellations, ADR, channel) | 🟢 Real: Hotel Booking Demand |
| D1 | Daily occupancy & revenue per resort | 🟡 Derived from bookings + synthetic resorts |
| D1 | Holidays & events by country/region | 🟢 Real: `holidays` library |
| D1 | Seasonality / market demand trends | 🟢 Real: Hawaii tourism & hotel performance stats |
| D1 (bonus) | Weather as a demand driver | 🟢 Real: Open-Meteo historical API |
| D1 | Room inventory, resort location | 🟡 Synthetic resort master (real city coordinates) |
| D2 Concierge | Resort policies, loyalty guide, token terms, exchange rules, ownership FAQ | 🔵 Written by us (fictional GRI) |
| D2 | Resort amenities & descriptions | 🟢 Real: hotel reviews/listings datasets → 🔵 rewritten for GRI resorts |
| D2 | Member profiles (for personalization) | 🟡 Synthetic |
| D2 | Golden Q&A eval set | 🔵 Hand-written + 🟡 generated with RAGAS |
| D3 Tokens | Token purchases / redemptions / transfers / expiry | 🟡 Synthetic, patterned on PaySim |
| D3 | Fraud patterns + labels | 🟢 Real reference: PaySim, IBM AML, Elliptic → 🟡 injected into our ledger |
| D3 | Customer behavior for segmentation | 🟢 Real practice set: Online Retail II (RFM) + 🟡 synthetic members |
| D3 | Partner & exchange transactions | 🟡 Synthetic |
| D4 Platform | None (architecture). The local demo reuses D1–D3 data | — |

🟢 real public data · 🟡 synthetic (our generator) · 🔵 written by the team

---

## 2. Real datasets (free)

### 2.1 Hotel Booking Demand (Antonio, de Almeida & Nunes, 2019) ⭐ main D1 source
- **What:** 119,390 real bookings from two Portuguese hotels. **H1 is a resort hotel** (Algarve, 40,060 rows) and H2 is a city hotel (Lisbon, 79,330 rows). 31 columns: arrival date, **lead time**, stay length, ADR, **is_canceled**, deposit type, market segment, distribution channel, room type, special requests, and more. Covers 2015–2017.
- **Why it fits:** it's real resort booking behavior with exactly the features the rubric names (lead time, cancellations, seasonality).
- **Where:** Kaggle dataset *"Hotel booking demand"* (search for it on kaggle.com), or the original article and files on the [ISCTE repository](https://repositorio.iscte-iul.pt/handle/10071/16929) ([PDF](https://repositorio.iscte-iul.pt/bitstream/10071/16929/1/Hotelbookingdemanddatasets.pdf)). Also bundled in the R package `bayesrules` as [`hotel_bookings`](https://search.r-project.org/CRAN/refmans/bayesrules/html/hotel_bookings.html).
- **How we use it:**
  - Train and validate the booking-pace and cancellation features on real data.
  - **Re-skin** it into GRI resorts: map H1 → a template for beach resorts and H2 → urban resorts, shift dates to recent years, and scale volume per resort using `room_count`. This gives ~40 resorts with realistic behavior.
  - Daily occupancy = rooms occupied each night ÷ assumed capacity (documented assumption).
- **Contains real data-quality issues** (nulls in `agent`/`company`/`children`, zero-guest bookings, ADR outliers), which earns cleaning credit in D1.

### 2.2 Hotel Reservations Classification Dataset (INN Hotels) — secondary D1
- **What:** 36,275 bookings × 19 columns, with cancellation status, lead time, price, special requests.
- **Where:** [kaggle.com/datasets/ahsan81/hotel-reservations-classification-dataset](https://www.kaggle.com/datasets/ahsan81/hotel-reservations-classification-dataset) (link cited in a [course proposal](https://course.ccs.neu.edu/ds2500sp23/proposals/168.html))
- **Use:** a second hotel to check that the cancellation model generalizes, or extra resort templates.

### 2.3 Public holidays — `holidays` Python library
- **What:** government holidays for 150+ countries, with subdivisions (e.g. US states), plus some school and bank holiday categories.
- **Where:** `pip install holidays` · [PyPI](https://pypi.org/project/holidays/)
- **Use:** D1 calendar features (`is_holiday`, days to/from holiday) per resort country, and the D2 "Thanksgiving" date resolution. Add US school spring/summer breaks with a hand-written table.

### 2.4 Hawaii tourism & hotel performance (State of Hawaii) — D1 market trends
- **What:** monthly visitor arrivals by market, and **hotel occupancy, ADR and RevPAR by island**.
- **Where:**
  - [UHERO Tourism Data Warehouse](https://data.uhero.hawaii.edu/dvw): customizable downloads, including a Hotel Performance section
  - [DBEDT Monthly Visitor Statistics](https://dbedt.hawaii.gov/visitor/dims/): monthly Excel files
  - [DBEDT Data Book, section 7 (tourism)](https://files.hawaii.gov/dbedt/economic/databook/db2024/section07.pdf)
- **Use:** an external **demand-index feature** for Hawaii resorts, calibration of seasonality in the generator, and a sanity check that forecast occupancy levels are realistic. It also answers the PDF example question, "Where can I use my tokens in Hawaii?"

### 2.5 Open-Meteo historical weather — D1 bonus feature
- **What:** hourly and daily weather back to 1940 for any coordinate. **No API key.** Free for non-commercial use, CC BY 4.0 (attribution required).
- **Where:** [open-meteo.com](https://open-meteo.com/) · [Historical Weather API docs](https://open-meteo.com/en/docs/historical-weather-api)
- **Use:** rain and temperature anomalies per resort as forecast features, and a "hurricane season" risk flag. Cache the responses to Parquet once; don't call the API during the demo.

### 2.6 Inside Airbnb — optional D1/D2 enrichment
- **What:** scraped listings, calendar availability, prices and reviews per city, including Hawaii. Free for **non-commercial** use (CC BY 4.0, per secondary sources; check on the site).
- **Where:** insideairbnb.com → *Get the Data* → Hawaii (`listings.csv.gz`, `calendar.csv.gz`). Background: [UCLA Aloha Airbnb project](https://alohaairbnb.humspace.ucla.edu/?p=199). A Hugging Face mirror exists: [airbnb-usa-hi](https://huggingface.co/datasets/michaelmallari/airbnb-usa-hi).
- **Use:** competitor price index for Hawaii (a pricing recommendation input) and realistic amenity lists to base our resort descriptions on.

### 2.7 Hotel reviews (amenities and descriptions) — D2 knowledge-base raw material
- **Datafiniti hotel reviews** (1,000 hotels with reviews): a Kaggle mirror is listed on [Baselight](https://baselight.app/u/kaggle/dataset/meetnagadia_hotel_reviews)
- **TripAdvisor reviews:** [jniimi/tripadvisor_dataset (GitHub)](https://github.com/jniimi/tripadvisor_dataset) / [Hugging Face](https://huggingface.co/datasets/jniimi/tripadvisor-review-rating)
- **Hotel datasets from a past AI hackathon:** [traversaal-ai-hackathon/hotel_datasets](https://huggingface.co/datasets/traversaal-ai-hackathon/hotel_datasets/tree/main)
- **Use:** extract common amenities and guest themes, then **write original GRI resort pages** (don't paste real hotel names or reviews into the knowledge base). Optional bonus: a "guest sentiment" summary per resort.

### 2.8 Fraud reference datasets — D3 pattern design and model validation

| Dataset | Size / labels | Fraud patterns it teaches | Where |
|---|---|---|---|
| **PaySim** (Lopez-Rojas et al., 2016) | ~6.3M mobile-money transactions over 30 days (hourly steps), ~0.13% fraud | Account takeover → transfer → cash-out; amount distributions; class imbalance | Kaggle `ealaxi/paysim1` (older links: `ntnu-testimon/paysim1`); [GitHub copy](https://github.com/BBQtime/Synthetic-Financial-Datasets-For-Fraud-Detection) · [Mendeley](https://data.mendeley.com/datasets/zhj366m53p) |
| **IBM AML (Altman et al., 2023)** | HI-Small: ~5.08M transactions, ~0.10% laundering, labeled by pattern | **Rings / cycles, fan-in, fan-out, scatter-gather** (maps to our token farming rings) | [github.com/IBM/AML-Data](https://github.com/IBM/AML-Data) → Kaggle `ealtman2019`; [paper](https://arxiv.org/abs/2306.16424) |
| **Elliptic** (Bitcoin graph) | 204k transactions, 234k edges, 4,545 illicit / 42,019 licit / rest unknown | Graph-based illicit detection, unknown labels | Kaggle "Elliptic Data Set"; see [Elliptic2 paper](https://arxiv.org/abs/2404.19109) |

- **Warning (PaySim):** balance columns leak the label because fraudulent transactions get cancelled. Don't use them as features.
- **How we use them:**
  1. **Benchmark:** run our rules + Isolation Forest + graph pipeline on PaySim / IBM AML and report precision and recall on real labels. This proves the method works beyond our own synthetic data, which judges value.
  2. **Calibrate:** copy their amount distributions, fraud rates and ring shapes into our token-ledger generator.

### 2.9 Online Retail II (UCI) — D3 segmentation practice set
- **What:** ~1.07M real transactions from a UK online retailer, 2009–2011, with customer IDs. Has missing values and cancellations (invoice codes starting with "C"). CC BY 4.0.
- **Where:** [UCI ML Repository #502](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
- **Use:** validate the RFM + K-Means segmentation code on real customers, then apply the same functions to GRI token holders. ([RFM tutorial](https://towardsdatascience.com/rfm-segmentation-unleashing-customer-insights-da58deae4eb9/))

### 2.10 RAG evaluation tooling — D2
- **RAGAS test-set generation:** builds a synthetic Q&A golden set from our own documents. [docs](https://docs.ragas.io/en/stable/getstarted/testset_generation.html)
- **DeepEval Synthesizer / Langfuse datasets:** alternatives. [Langfuse guide](https://langfuse.com/docs/evaluation/features/synthetic-datasets)
- A human must review generated questions before using them. Add ~15 hand-written adversarial and unanswerable questions.

---

## 3. Synthetic data we generate (`src/resortgpt/data/generator.py`)

| Table | Rows (default) | Calibrated from | Notes |
|---|---|---|---|
| `resorts` | 40 | Real city coordinates (Maui, Kauai, Cancún, Orlando, Algarve, Bali, …); amenities from 2.6/2.7 | 3 GRI brands + 2 partner brands; tier, room_count 80–600 |
| `bookings` | ~500k | **2.1 Hotel Booking Demand** (resampled + re-skinned per resort) | Dates shifted to 2022–2025; regional seasonality from 2.4 |
| `daily_occupancy` | 40 × ~1,400 days | Aggregated from bookings | Inject a 2-week outage + duplicate days for DQ checks |
| `calendar` | ~1,400 days × regions | 2.3 holidays + school breaks + 2.5 weather | |
| `members` | 50k | Tier mix assumption (60/30/10) | Ownership week, home region, points, join date |
| `token_txn` | ~2M | **PaySim** amount/timing distributions | Types: purchase, earn, redeem, transfer, expire, partner |
| ↳ injected fraud | ~0.3% of members | **IBM AML** ring shapes + PaySim takeover flow | 5 patterns (see DESIGN.md §3.2); `is_fraud` + `fraud_type` labels kept in a separate file |
| `exchanges` | ~60k | Assumption: 10% of owners exchange per year | Partner brands, blackout weeks |
| `loyalty_events` | ~300k | Tier rules from our loyalty guide | Upgrades must match the RAG documents |

**Rules:**
- A fixed random seed and `configs/data.yaml` mean anyone can reproduce the data with `make data`.
- Generated policy rules (e.g. "Gold needs 50,000 points") and the generator use **the same config values**, so the concierge's answers match the data.
- Raw downloads go to `data/external/` (git-ignored) with a `download.py` script that records the source URL, date and license.

---

## 4. Documents we write (D2 knowledge base, `data/docs/`)

Written by the team (an LLM can draft them, and we review). All describe fictional GRI. ~15–25 pages in total:

| Document | Must contain (so the example questions are answerable) |
|---|---|
| `resort_token_terms.md` | Earning, buying, redemption rates, **where tokens can be used (by region, incl. Hawaii)**, expiry, transfers, partner redemption |
| `loyalty_program_guide.md` | Tiers, **upgrade criteria** (points, nights, tenure), benefits per tier |
| `exchange_program_rules.md` | Exchanging an ownership week, **partner brands**, fees, blackout dates, trading power |
| `resort_directory/*.md` | One page per resort: location, amenities, room types, nearby attractions |
| `ownership_faq.md` | Maintenance fees, booking windows, points vs weeks |
| `cancellation_policy.md` | Refund rules by lead time (matches the cancellation features in D1) |
| `holiday_booking_rules.md` | Peak-season windows (**Thanksgiving**, Christmas), priority booking by tier |

Add deliberate edge cases (an old policy version vs a new one, a rule that applies only to one region) to show grounding and version handling.

---

## 5. Download & build order

1. `python -m resortgpt.data.download`: fetches 2.1, 2.3 (pip), 2.4 (Excel), 2.5 (API, cached), 2.9 into `data/external/`. Kaggle files need a free Kaggle account + API token, which **each team member sets up themselves** (never commit `kaggle.json`).
2. `make data`: profile → clean → re-skin → generate synthetic tables → inject fraud → validate (pandera) → `data/curated/*.parquet`
3. `make docs-index`: chunk + embed `data/docs/` → ChromaDB
4. `make benchmark-fraud`: run the D3 fraud pipeline on PaySim / IBM AML samples (use a 5–10% sample to stay fast)

**Minimum viable set if time is short:** Hotel Booking Demand + `holidays` + synthetic tokens + our policy documents. Everything else is enrichment.

---

## Sources
- Hotel Booking Demand: [ISCTE repository](https://repositorio.iscte-iul.pt/handle/10071/16929) · [paper PDF](https://repositorio.iscte-iul.pt/bitstream/10071/16929/1/Hotelbookingdemanddatasets.pdf) · [bayesrules docs](https://search.r-project.org/CRAN/refmans/bayesrules/html/hotel_bookings.html)
- INN Hotels reservations: [Kaggle](https://www.kaggle.com/datasets/ahsan81/hotel-reservations-classification-dataset)
- Holidays: [PyPI `holidays`](https://pypi.org/project/holidays/)
- Hawaii tourism: [UHERO DVW](https://data.uhero.hawaii.edu/dvw) · [DBEDT visitor stats](https://dbedt.hawaii.gov/visitor/dims/)
- Weather: [Open-Meteo](https://open-meteo.com/) · [historical API](https://open-meteo.com/en/docs/historical-weather-api)
- Airbnb Hawaii: [UCLA Aloha Airbnb](https://alohaairbnb.humspace.ucla.edu/?p=199) · [HF mirror](https://huggingface.co/datasets/michaelmallari/airbnb-usa-hi)
- Hotel reviews: [Datafiniti (Baselight)](https://baselight.app/u/kaggle/dataset/meetnagadia_hotel_reviews) · [TripAdvisor dataset](https://github.com/jniimi/tripadvisor_dataset) · [traversaal hotel datasets](https://huggingface.co/datasets/traversaal-ai-hackathon/hotel_datasets/tree/main)
- Fraud: [PaySim copy](https://github.com/BBQtime/Synthetic-Financial-Datasets-For-Fraud-Detection) · [PaySim on Mendeley](https://data.mendeley.com/datasets/zhj366m53p) · [IBM AML-Data](https://github.com/IBM/AML-Data) · [IBM AML paper](https://arxiv.org/abs/2306.16424) · [Elliptic2 paper](https://arxiv.org/abs/2404.19109)
- Segmentation: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
- RAG eval: [RAGAS test-set generation](https://docs.ragas.io/en/stable/getstarted/testset_generation.html) · [Langfuse synthetic datasets](https://langfuse.com/docs/evaluation/features/synthetic-datasets)
