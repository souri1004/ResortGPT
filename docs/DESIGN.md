# ResortGPT — Full System Design

**Hackathon:** AI/ML Engineering Assessment for Global Resorts International (GRI)
**Scope:** All 4 domains, built as **one platform** on a shared data layer, with every bonus item included.

| Domain | Module | Weight | Deliverable |
|---|---|---|---|
| 1. Classical ML & Analytics | `forecast` | High | 90-day occupancy and revenue forecast + recommendations |
| 2. GenAI / RAG / Agents | `concierge` | Medium-High | Grounded, multi-agent AI Vacation Concierge with memory |
| 3. Commerce & Token Intelligence | `tokens` | High | Token health dashboard, liability forecast, fraud detection, segments |
| 4. Enterprise MLOps & Platform | `platform` | Low | Azure reference architecture, plus a working local mini-version (MLflow, CI, monitoring) |

**Why one platform:** judges score architecture, reuse and business thinking. A single product ("ResortGPT") shows all three: one data layer feeds three models, and the concierge **calls** the forecast and token models as tools. Domain 4 then describes how this platform runs in production at enterprise scale.

---

## 1. High-level architecture

```mermaid
flowchart LR
    subgraph Data["Shared data layer (data/)"]
        GEN[Synthetic data generator<br/>seeded, documented assumptions]
        RAW[(raw CSV/Parquet)]
        DQ[Data quality checks<br/>pandera schemas]
        CUR[(curated Parquet / DuckDB)]
        DOCS[(Policy & guide docs<br/>Markdown/PDF)]
        GEN --> RAW --> DQ --> CUR
        GEN --> DOCS
    end

    subgraph ML["Models (src/)"]
        F[forecast<br/>LightGBM + Prophet baseline]
        T[tokens<br/>liability forecast · fraud · segments]
        R[concierge<br/>RAG + agents]
    end

    CUR --> F
    CUR --> T
    DOCS --> R
    F -- tool --> R
    T -- tool --> R
    CUR -- member lookup tool --> R

    subgraph Serve["Serving"]
        API[FastAPI<br/>/forecast /tokens /chat]
        UI[Streamlit app<br/>Exec dashboard · Concierge chat]
    end
    F --> API
    T --> API
    R --> API
    API --> UI

    subgraph Ops["MLOps (local mini-platform)"]
        MLF[MLflow tracking + registry]
        MON[Drift & quality monitoring<br/>Evidently]
        CI[GitHub Actions<br/>lint · tests · eval gates]
    end
    F -.-> MLF
    T -.-> MLF
    R -.-> MON
    F -.-> MON
```

### Tech stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11 | Standard for ML |
| Data | pandas, DuckDB, Parquet, pandera | Fast, local, schema-validated |
| Classical ML | LightGBM, scikit-learn, Prophet (baseline), SHAP | Strong tabular performance + explainability |
| Fraud | Rules engine + Isolation Forest + graph features (networkx) | Explainable rules + unsupervised ML |
| GenAI | Claude (Anthropic API) or Azure OpenAI behind one `LLMClient` interface | Swappable provider, matches the Azure narrative |
| Embeddings / vector DB | `bge-small-en` (local) or Azure embeddings; ChromaDB locally, Azure AI Search in prod | Runs offline for the demo |
| Retrieval | Hybrid BM25 + vector, then cross-encoder rerank | Higher retrieval quality, easy to show in evals |
| Agents | LangGraph (or a hand-written router) | Explicit, debuggable agent graph |
| Serving | FastAPI + Streamlit | Fast to build, clean demo |
| MLOps | MLflow, Evidently, GitHub Actions, Docker | Shows the Domain 4 practices in code |
| Config | YAML + pydantic-settings | Configurable prompts and parameters (explicitly rewarded) |

---

## 2. Repository structure

```
ResortGPT/
├── README.md                    # Quickstart, demo script, results summary
├── docs/
│   ├── DESIGN.md                # This file
│   ├── ASSUMPTIONS.md           # Every data/business assumption (rewarded in D3)
│   ├── EXEC_READOUT.md          # One-page executive summary per domain
│   └── architecture/            # Domain 4 diagrams (Mermaid + PNG exports)
├── configs/
│   ├── data.yaml                # Generator sizes, date ranges, seeds
│   ├── forecast.yaml            # Horizon, features, model params
│   ├── tokens.yaml              # Fraud thresholds, segment count
│   └── prompts/                 # Versioned prompt templates (*.yaml)
├── data/
│   ├── raw/  curated/  docs/    # Generated, git-ignored except docs/
├── src/resortgpt/
│   ├── common/                  # config, logging, io, metrics, validation
│   ├── data/                    # generator.py, schemas.py, quality.py, pipeline.py
│   ├── forecast/                # features.py, models.py, evaluate.py, recommend.py
│   ├── tokens/                  # metrics.py, liability.py, fraud.py, segments.py, recommend.py
│   ├── concierge/
│   │   ├── ingest/              # loaders.py, chunking.py, indexer.py
│   │   ├── retrieve/            # hybrid.py, rerank.py, filters.py
│   │   ├── generate/            # prompts.py, answer.py, guardrails.py, citations.py
│   │   ├── agents/              # router.py, policy_agent.py, availability_agent.py,
│   │   │                        # token_agent.py, upgrade_agent.py, graph.py
│   │   └── memory/              # session.py, profile.py
│   ├── api/                     # FastAPI app
│   └── ui/                      # Streamlit pages
├── tests/                       # unit + integration tests per module
├── evals/
│   ├── forecast_backtest.py
│   ├── fraud_eval.py            # precision/recall on injected fraud
│   └── rag/                     # golden Q&A set + RAG eval harness
├── mlops/
│   ├── Dockerfile  docker-compose.yml
│   ├── monitoring/              # Evidently drift reports
│   └── .github/workflows/ci.yml
├── Makefile                     # make data | train | eval | app | all
└── pyproject.toml
```

**Coding rules that the rubric rewards:** functions and modules only (notebooks just call `src/`), type hints, docstrings, every module has tests, business logic kept apart from UI, explicit missing-data handling, one `make all` that rebuilds everything from scratch.

---

## 3. Shared data layer

The PDF supplies no dataset, so we **generate realistic synthetic data** with patterns built in on purpose, so the models have real signal to find. Every assumption is logged in `docs/ASSUMPTIONS.md`. If the organizers give us data, it goes through the same `schemas.py` and `quality.py`, and only the generator is skipped.

### 3.1 Entities

| Table | Key columns | Built-in signal |
|---|---|---|
| `resorts` | resort_id, name, brand, region, country, city, lat/lon, room_count, tier, amenities[] | ~40 resorts, 5 regions (Hawaii, Caribbean, Europe, Asia, US Mainland), 3 brands + partner brands |
| `calendar` | date, holiday_name, is_holiday, school_break, local_event, region | US/regional holidays, Thanksgiving, Christmas, spring break |
| `members` | member_id, join_date, tier (Silver/Gold/Platinum), home_region, ownership_points, ownership_week, age_band, channel | Tier mix and tenure |
| `bookings` | booking_id, member_id, resort_id, booking_date, checkin, checkout, nights, room_type, adr, channel, status, cancel_date | Seasonality, lead time, ~15% cancellations, price elasticity |
| `daily_occupancy` | resort_id, date, rooms_available, rooms_sold, revenue, adr | Aggregated from bookings (single source of truth) |
| `token_txn` | txn_id, member_id, ts, type (purchase/earn/redeem/transfer/expire/partner), amount_rt, usd_value, counterparty_id, partner_id, device_id, ip_country, resort_id | Normal behavior + **labeled injected fraud** |
| `exchanges` | exchange_id, member_id, from_resort, to_resort, week, partner_brand, status | Cross-brand exchanges |
| `loyalty_events` | member_id, ts, event, points | Upgrades, tier changes |

### 3.2 Injected anomalies and fraud (needed for evaluation)
- **Data-quality issues** (for D1 cleaning credit): missing ADR, duplicate bookings, checkout before checkin, negative revenue, a resort with a 2-week data outage.
- **Fraud patterns** (labeled `is_fraud`, kept hidden from the model):
  1. *Account takeover*: new device + foreign IP + full balance redeemed within an hour
  2. *Token farming*: rings of accounts that transfer tokens to one sink account (graph pattern)
  3. *Velocity abuse*: many small redemptions just under the review threshold (structuring)
  4. *Partner collusion*: one partner with an abnormal redemption share or refund rate
  5. *Dormant reactivation*: account inactive for 12+ months that suddenly drains its balance

### 3.3 Pipeline
`generate → validate (pandera) → clean → curate (Parquet/DuckDB) → data-quality report (HTML)`
Every step is a pure function `df -> df` with logging, so it can be reused by all modules and the API.

---

## 4. Domain 1 — Occupancy & Revenue Forecast

**Goal:** a daily forecast of occupancy % and revenue per resort for the next **90 days**, with prediction intervals and recommended actions.

### 4.1 Business framing (20% of the score)
- **Occupancy** = rooms_sold / rooms_available; **Revenue** = rooms_sold × ADR; **RevPAR** = revenue / rooms_available.
- Decisions the forecast supports: **pricing** (raise ADR when demand is high), **staffing** (housekeeping hours ∝ occupied rooms), **inventory** (shift rooms between rental, owner and exchange pools), **marketing** (promote low weeks).
- Cost of errors is asymmetric: under-forecasting means lost revenue and understaffing; over-forecasting means idle staff. We report it in **$ terms** as well as %.

### 4.2 Data exploration (EDA)
Data profile, missing-value map, seasonality decomposition (STL) per region, holiday uplift, booking-pace curves (on-the-books by lead time), cancellation rate by lead time and channel, and outlier detection (the outage period is flagged and excluded).

### 4.3 Features
| Group | Features |
|---|---|
| Calendar | day of week, week of year, month, holiday flag, days to/from holiday, school break, local events |
| Lags | occupancy lags at 91/98/182/364 days (≥ horizon, so nothing leaks) and rolling means |
| **Booking pace** (key driver) | rooms on the books at T-90/60/30/14/7, pickup rate, same-time-last-year pace |
| Cancellations | historical cancel rate by lead time and segment; expected net on-the-books |
| Price | ADR lags, ADR vs regional average |
| Resort | region, tier, room count, brand (categorical) |

### 4.4 Models
1. **Baselines:** seasonal naive (same day last year) and Prophet with holidays. These are the bar to beat.
2. **Main model:** a **global LightGBM** across all resorts, one model per target (occupancy, ADR), with revenue = occ × rooms × ADR so the outputs stay consistent. Quantile objectives at P10/P50/P90 give the prediction intervals.
3. **Explainability:** SHAP global importance + per-resort waterfall ("why is Maui at 94% on Nov 27?").

### 4.5 Evaluation
- **Rolling-origin backtest** (3 folds, 90-day horizon each). No random split.
- Metrics: **WAPE** (headline, robust at low occupancy), MAPE, RMSE, bias, P10–P90 coverage. Reported overall, per region and per horizon bucket (0–30 / 31–60 / 61–90 days).
- Output validation: occupancy clipped to [0, 1], revenue ≥ 0, sanity checks against capacity, alert when a forecast moves >X% from last week's run.

### 4.6 Recommendations engine (`recommend.py`)
Rules applied to the forecast, each with a $ estimate:
- Occupancy P50 > 90% → **raise ADR** by 5–15% (uplift computed with the elasticity assumption)
- Occupancy < 55% → **promote** (member flash sale, exchange inventory release)
- Staffing plan = forecast occupied rooms × labor standard, shown as a weekly FTE table
- Wide intervals → **monitor** flag (data or demand uncertainty)

**Output:** dashboard page + `EXEC_READOUT.md` ("Top 5 revenue opportunities in the next 90 days: +$X").

---

## 5. Domain 2 — AI Vacation Concierge (RAG + Agents)

**Goal:** answer member questions accurately, personally and with citations, and refuse instead of guessing.

### 5.1 Knowledge base (`data/docs/`)
Generated, realistic policy documents: Resort Token Terms, Loyalty Program Guide (tiers, upgrade criteria), Exchange Program Rules (partner brands, blackout weeks), Resort Directory (amenities per resort), Ownership FAQ, Cancellation Policy. Each document has a version and an effective date.

### 5.2 Layers (kept separate, as the rubric asks)

```mermaid
flowchart TB
    Q[User message] --> G1[Input guardrails<br/>PII redaction · injection check · scope]
    G1 --> MEM[Memory<br/>session history + member profile]
    MEM --> RT{Router agent}
    RT -->|policy / how-to| PA[Policy agent<br/>RAG]
    RT -->|availability| AA[Availability agent<br/>tool: occupancy forecast + inventory]
    RT -->|tokens / balance| TA[Token agent<br/>tool: member wallet, token rules RAG]
    RT -->|upgrade eligibility| UA[Upgrade agent<br/>tool: member profile + loyalty rules RAG]
    PA & AA & TA & UA --> SYN[Synthesizer<br/>merge, cite, personalize]
    SYN --> G2[Output guardrails<br/>citation check · groundedness score · fallback]
    G2 --> A[Answer + sources + follow-up suggestions]
```

**Ingestion**
- Loaders for Markdown/PDF/HTML → normalized text + metadata (doc, section, version, region, resort_id).
- **Chunking:** structure-aware. Split on headings, then ~400 tokens with 15% overlap. Tables stay whole. Each chunk is prefixed with its section path ("Loyalty Guide > Upgrades > Platinum"). We compare against fixed-size chunking in evals and report the result.

**Retrieval**
- **Hybrid** BM25 + dense vectors, merged with reciprocal rank fusion, then a **cross-encoder reranker** picks the top 5.
- **Metadata filters** taken from the query ("Hawaii" → region=Hawaii; "Thanksgiving" → date range).
- Query rewriting for follow-up questions, using conversation memory.

**Generation**
- Prompts live in `configs/prompts/*.yaml` (versioned, configurable).
- The system prompt requires: answer only from the context, cite as `[doc §section]`, and say "I don't have that information" when unsure.
- Structured output (JSON: answer, citations[], confidence) is parsed and then rendered.

### 5.3 Hallucination controls
1. Retrieval score threshold → if nothing relevant is found, return an **"I don't know" plus a handoff to a human agent**.
2. **Citation verification:** every claim's citation must point to a retrieved chunk ID; unsupported sentences are dropped.
3. **Groundedness check:** an LLM-as-judge or NLI scores the answer against the context; below the threshold → regenerate or fall back.
4. Numbers and dates (token prices, balances) come **only from tools**, never from the LLM's own knowledge.
5. Prompt-injection filter on both user input and retrieved text.

### 5.4 Bonus features (all included)
- **Multi-agent workflow:** router + 4 specialist agents (LangGraph), with the agent trace shown in the UI.
- **Personalization:** the member profile (tier, balance, home resort, ownership week) is injected into the prompt. Recommendations rank resorts by fit with the member's preferences and the forecast availability (from D1).
- **Memory:** short-term session buffer + summarized long-term profile notes ("prefers beach resorts").
- **Tool use across domains:** the concierge calls the D1 forecast ("Thanksgiving availability") and the D3 wallet/fraud service, so the whole platform works together.
- Extras: streaming answers, suggested follow-up questions, thumbs up/down feedback logged for evals.

### 5.5 Example question → route
| Question | Route | Data used |
|---|---|---|
| "Where can I use my tokens in Hawaii?" | Token agent | Token terms RAG + resort directory (filter region=Hawaii) + member balance |
| "Do I qualify for a membership upgrade?" | Upgrade agent | Loyalty rules RAG + member profile tool → yes/no with the gap ("you need 1,200 more points") |
| "What resorts are available during Thanksgiving?" | Availability agent | D1 forecast tool (Nov 26–29) → resorts with forecast occupancy < 85% |
| "Can I exchange my ownership week with a partner brand?" | Policy agent | Exchange rules RAG + the member's ownership week |

### 5.6 Evaluation & testing (15%)
- **Golden set** of 40–60 Q&A pairs with expected sources, including unanswerable and adversarial questions.
- Metrics: retrieval **Recall@5 / MRR**, answer **faithfulness**, **answer relevance**, **citation accuracy**, **refusal accuracy** on unanswerable questions, latency, cost per query. (RAGAS-style, run in CI as a quality gate.)
- Ablation table: fixed vs structure-aware chunking; vector-only vs hybrid vs hybrid + rerank.

---

## 6. Domain 3 — Resort Token Health & Fraud Intelligence

**Goal:** an executive dashboard + intelligence engine that protects the token economy. Judges call this the "strongest domain for practical scripting", so it gets the most polish.

### 6.1 Business framing (25%)
Resort Tokens are a **liability on the balance sheet**: every unredeemed token is a future obligation. Leadership needs to know how big that obligation is, when it will be redeemed, where the leakage is (fraud, breakage), and which levers to pull.

### 6.2 Token economy KPIs (`metrics.py`)
| KPI | Definition |
|---|---|
| Tokens issued / redeemed / expired | Sums per period by type |
| **Outstanding liability (RT & $)** | Σ issued − redeemed − expired, × redemption value |
| **Breakage rate** | Expired ÷ issued (affects revenue recognition) |
| **Redemption velocity** | Median days from earn to redeem |
| Token velocity | Redeemed ÷ average outstanding |
| Partner share | % redeemed at partner brands (cost leakage) |
| Concentration | Share of liability held by the top 1% / 10% of holders (Gini) |
| Health score | Weighted composite 0–100 with a traffic light |

### 6.3 Redemption & liability forecast
- Monthly redemption forecast (LightGBM / Prophet) by region and partner, giving the **90-day and 12-month liability runway**.
- Scenarios: "what if we run a 2× earn promotion?", "what if expiry moves from 24 to 36 months?" — a what-if slider in the dashboard.

### 6.4 Fraud & risk detection (3 layers, explainable)
1. **Rules engine** (configurable thresholds in `tokens.yaml`): velocity, new device + foreign IP + large redemption, structuring just under thresholds, dormant reactivation.
2. **Unsupervised anomaly model:** Isolation Forest on per-member behavior features (txn frequency, amount z-score, hour of day, device and IP diversity, counterparty count).
3. **Graph analytics:** a transfer network (networkx) → connected components, in-degree of sink accounts, ring detection → **token farming rings**.
- **Risk score** = weighted blend, then a risk tier (Low/Med/High/Critical) **with reason codes** ("3 new devices in 24h; drained 98% of balance").
- Evaluation on the injected labels: precision@k, recall, PR-AUC, and **$ exposure caught**.
- An analyst **case queue** in the UI: sorted by $ at risk, with a mini transfer graph for each case.

### 6.5 Customer segmentation
- RFM-style features (recency, frequency, token value) + behavior (partner use, exchange activity, tier).
- K-Means (k picked by silhouette score) → **named personas**: *Loyal Redeemers*, *Token Hoarders* (liability risk), *Deal Hunters*, *Dormant Owners* (breakage + fraud risk), *Partner Explorers*.
- A playbook for each segment (e.g. Hoarders → targeted redemption offers to burn down liability).

### 6.6 Executive recommendations (output, not just scores)
Auto-generated actions with $ impact: "Liability grew 12% QoQ, driven by the Hoarders segment → launch a redemption campaign, estimated −$1.2M liability"; "Partner X redemption is 3σ above peers → audit"; "Fraud rings caught: $340K exposure blocked".

### 6.7 Innovation (bonus)
- **"Ask the token economy"**: a natural-language question box over the KPIs (the concierge in an internal analyst mode, using text-to-SQL on DuckDB with guardrails).
- Sankey diagram of token flows (issue → hold → redeem/expire/partner).
- Interactive fraud-ring network graph.
- Monthly PDF/Markdown exec report generated automatically.

---

## 7. Domain 4 — Enterprise AI Platform (architecture + working mini-version)

No coding is required, but we **also** show the concepts working locally (the MLflow registry, CI eval gates and drift reports from this repo), which earns the "Automation Concepts" and "Script Quality" points.

### 7.1 Target Azure architecture

```mermaid
flowchart TB
    subgraph Sources
        PMS[Property Mgmt System] & CRM[CRM / Loyalty] & LEDGER[Token Ledger] & DOCSRC[SharePoint Docs] & PART[Partner APIs]
    end
    subgraph Ingest["Data platform — Databricks (Lakehouse)"]
        ADF[Azure Data Factory / Event Hubs<br/>batch + streaming]
        BRONZE[(Bronze)] --> SILVER[(Silver<br/>DQ: Great Expectations)] --> GOLD[(Gold)]
        FS[Feature Store<br/>Unity Catalog]
        ADF --> BRONZE
        GOLD --> FS
    end
    subgraph Dev["Model development"]
        NB[Databricks / AI Foundry projects]
        MLFLOW[MLflow tracking + Model Registry]
        PF[Prompt Flow / prompt registry<br/>LLM eval sets]
    end
    subgraph GenAI["GenAI services"]
        AOAI[Azure OpenAI / model catalog]
        AIS[Azure AI Search<br/>vector + hybrid]
        CS[Azure AI Content Safety]
    end
    subgraph Serve["Serving — AKS + Azure ML endpoints"]
        APIM[API Management<br/>auth, rate-limit, token quotas]
        EP1[Forecast service] & EP2[Fraud scoring - real time] & EP3[Concierge agent service]
    end
    subgraph Ops["Observability & governance"]
        MON[Azure Monitor / App Insights<br/>latency, cost, drift]
        PURV[Microsoft Purview<br/>lineage, data catalog]
        RAI[Responsible AI dashboard<br/>model cards, fairness]
        KV[Key Vault · Entra ID · Private Link]
    end
    Sources --> ADF
    FS --> NB --> MLFLOW
    PF --> MLFLOW
    MLFLOW -->|CI/CD: GitHub Actions / Azure DevOps| Serve
    DOCSRC --> AIS
    EP3 --> AOAI & AIS & CS
    APIM --> EP1 & EP2 & EP3
    Serve --> MON
    MON -->|drift → retrain trigger| NB
```

### 7.2 Topic-by-topic design
| Topic | Design |
|---|---|
| **Data acquisition & pipelines** | ADF batch + Event Hubs streaming (token transactions in real time) → Databricks medallion (bronze/silver/gold), DQ gates, Unity Catalog feature store shared by every team |
| **Model lifecycle** | Template repos per workload type (ML / GenAI / agent); experiment → MLflow registry with stages (Dev → Staging → Prod); champion/challenger; model cards required before promotion |
| **LLMOps** | Prompt registry with versions; offline eval suite (faithfulness, refusal, toxicity) as a CI gate; online eval sampling; LLM gateway for routing, caching, fallback models |
| **Deployment** | Batch scoring (forecast, nightly) on Databricks Jobs; real-time scoring (fraud, <100 ms) on AKS; agents on AKS behind APIM; blue/green + canary releases; IaC with Terraform/Bicep |
| **Monitoring** | Data drift (PSI), prediction drift, performance against delayed labels, LLM latency/cost/tokens, groundedness score, user feedback; alerts → automatic retrain pipeline with human approval |
| **Governance (Responsible AI)** | AI use-case intake & risk tiering, model cards, Purview lineage, fairness checks on segmentation/upgrades, human-in-the-loop for fraud account blocks, audit logs of every agent tool call |
| **Security** | Entra ID + RBAC, managed identities, Key Vault, Private Endpoints/VNet, PII masking before LLM calls, Content Safety + prompt-injection shields, data residency per region (GDPR), agent tool allow-lists with least privilege |
| **Scalability** | Multi-region active/passive, AKS autoscale, APIM multi-region gateway, workspace-per-team with shared central services (hub-and-spoke) |
| **Cost (FinOps)** | Tagging per team/use case, chargeback dashboards, semantic cache for LLM calls, model routing (small model first), spot clusters for training, auto-shutdown of dev compute, token quotas in APIM |
| **Operating model** | Central AI platform team (paved road) + federated domain teams; an AI Center of Excellence owns standards |

### 7.3 Local mapping (what we actually run)
| Enterprise component | Local stand-in in this repo |
|---|---|
| Databricks lakehouse | DuckDB + Parquet bronze/curated |
| MLflow registry | MLflow (local) — the forecast and fraud models are registered |
| Azure AI Search | ChromaDB + BM25 |
| APIM + AKS | FastAPI in Docker Compose |
| Azure Monitor / drift | Evidently HTML reports |
| Azure DevOps / CI | GitHub Actions: lint → tests → model eval gate → RAG eval gate |

---

## 8. Unified app (demo surface)

Streamlit, with pages for each persona:
1. **Executive Overview** — headline KPIs from all domains + top 5 actions with $ impact
2. **Revenue Forecast** — resort/region picker, 90-day chart with intervals, SHAP drivers, pricing & staffing recommendations
3. **Token Economy** — KPI tiles, liability forecast, what-if sliders, Sankey diagram
4. **Fraud Center** — case queue, reason codes, ring network graph
5. **Segments** — persona cards and playbooks
6. **AI Concierge** — member chat (pick a demo member), citations panel, agent trace view
7. **Platform & Quality** — MLflow runs, eval scores, drift report, architecture diagram

---

## 9. Evaluation summary (what we will show judges)

| Domain | Evidence |
|---|---|
| D1 | Backtest table: WAPE of LightGBM vs seasonal naive vs Prophet; per-horizon error; interval coverage; SHAP plot; $ value of recommendations |
| D2 | RAG eval table (Recall@5, faithfulness, citation accuracy, refusal accuracy) + chunking/retrieval ablations; red-team examples that were refused correctly |
| D3 | Fraud precision/recall/PR-AUC on injected labels; $ exposure caught; segment silhouette score; KPI dashboard |
| D4 | Architecture diagrams + the working local MLOps loop (CI badge, MLflow screenshots, drift report) |

---

## 10. Build plan

### Team split (4 people — adjust to team size)
| Person | Owns |
|---|---|
| A | Data generator + pipeline + D1 forecast |
| B | D3 tokens: KPIs, fraud, segments |
| C | D2 concierge: ingestion, retrieval, agents, evals |
| D | App/API integration, D4 architecture, MLOps (MLflow, CI, Docker), slides |

### Timeline (assumes a ~24–36h hackathon; scale as needed)
| Phase | Hours | Output |
|---|---|---|
| 0. Setup | 0–2 | Repo skeleton, configs, `make` targets, CI stub |
| 1. Data | 2–6 | Generator + schemas + DQ report; policy documents |
| 2. Core models | 6–16 | Forecast + backtest; KPIs + fraud + segments; RAG v1 with citations |
| 3. Bonuses | 16–24 | Agents + memory + cross-domain tools; what-if; ring graph; eval harnesses |
| 4. Integration | 24–30 | Streamlit app, FastAPI, MLflow, drift, Docker |
| 5. Polish | 30–end | Exec readouts, README, demo rehearsal, slides |

**Must-have before bonuses:** each domain's core outputs + an exec readout. Bonuses are layered on top, so a time crunch never leaves a domain empty.

### Demo script (5–7 minutes)
1. The business problem in one slide → the platform architecture (D4)
2. Exec Overview → "Maui is forecast at 96% over Thanksgiving" → pricing recommendation (D1)
3. Token page → liability is rising → Hoarders segment → what-if campaign (D3)
4. Fraud Center → open the farming ring → reason codes → $ caught (D3)
5. Concierge as a Gold member: "What resorts are available during Thanksgiving?" → the agent calls the forecast → cited answer; then an off-topic or trick question → a correct refusal (D2)
6. Quality page: eval scores + CI gate + drift → close with the trade-offs slide

---

## 11. Key trade-offs (for the "communicate trade-offs" criterion)
| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Forecast model | Global LightGBM + quantiles | Per-resort ARIMA/Prophet | One model learns across resorts, handles new resorts, faster; Prophet kept as a baseline |
| Fraud approach | Rules + Isolation Forest + graph | Supervised classifier | Real fraud labels are rare and delayed; reason codes make it explainable to analysts |
| Retrieval | Hybrid + rerank | Vector only | Better on exact terms (tier names, resort names); measured in the ablation |
| Agents | Router + specialists | One big agent | Easier to debug, test and govern; each tool has least-privilege access |
| Data | Synthetic with injected signal | Wait for real data | Unblocks the work; same schemas accept real data later |
| LLM provider | Abstracted `LLMClient` | Hard-coded SDK | Swap between Azure OpenAI and Claude without code changes |

---

## 12. Risks & mitigations
| Risk | Mitigation |
|---|---|
| Synthetic data looks "too easy" | Add noise, outages and regime shifts; report honest metrics |
| LLM API limits or cost during the demo | Response cache + local embeddings + recorded fallback video |
| Scope creep | Must-have list first; bonuses only after the core is green in CI |
| Integration breaks late | API contracts (pydantic models) fixed in phase 0 |
