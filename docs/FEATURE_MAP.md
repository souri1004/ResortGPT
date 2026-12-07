# ResortGPT: which file belongs to which feature

Paths are relative to the repo root. **Code** is what implements a feature, **Config** is where
its numbers live, **Output** is what a run produces (all of it is git-ignored and rebuilt by the
commands at the bottom), and **Tests** are the checks that cover it.

## 0. Shared data layer (synthetic data → cleaning → curated tables)
| | Files |
|---|---|
| Code: generator | `src/resortgpt/data/generator/__init__.py` (orchestration + hidden labels), `resorts.py`, `calendar.py`, `members.py`, `bookings.py` (demand, rate plans, cancellations, time-aware capacity), `tokens.py`, `fraud.py`, `activity.py`, `inject_dq.py` |
| Code: cleaning | `src/resortgpt/data/quality.py`, `schemas.py` (pandera), `occupancy.py` (daily occupancy, net revenue), `pipeline.py`, `report.py` |
| Code: common | `src/resortgpt/common/config.py`, `io.py`, `logging.py` |
| Config | `configs/data.yaml` |
| Output | `data/raw/*.csv`, `data/curated/*.parquet` + `resortgpt.duckdb`, `data/labels/*` (hidden truth: fraud, DQ manifest, holdout, turned-away demand, holdout cancellations), `reports/data_quality.{md,html}` |
| Tests | `tests/data/test_generator.py`, `tests/data/test_quality.py`, `tests/conftest.py` |
| Docs | `docs/ASSUMPTIONS.md` sections 1-8 |

## 1. D1 core: 90-day occupancy and revenue forecast
| | Files |
|---|---|
| Code | `src/resortgpt/forecast/features.py` (as-of-origin features, booking pace), `models.py` (LightGBM quantiles P10/P50/P90; seasonal-naive, pickup and Prophet baselines), `evaluate.py` (WAPE, MAPE, bias, coverage), `engine.py` (shared forecast-and-plan steps, `as_of`), `pipeline.py` (backtest, live forecast, report), `plots.py` |
| Config | `configs/forecast.yaml`: `horizon_days`, `backtest_origins`, `quantiles`, `lightgbm`, `baselines` |
| Output | `data/forecast/forecast_90d.parquet`, `backtest_predictions.parquet`, `models/lgbm_p*.txt`, `reports/d1/d1_forecast.{md,html}`, `fan_charts.png`, `backtest_horizon.png`, `shap_importance.png` |
| Tests | `tests/forecast/test_forecast.py`: `test_on_the_books_matches_bookings`, `test_features_use_only_information_known_at_origin`, `test_score_metrics`, `test_d1_pipeline_end_to_end` |

## 2. Hidden (unconstrained) demand: "100% full does not mean demand ran out"
| | Files |
|---|---|
| Code | `src/resortgpt/forecast/unconstrained.py` (close-out replay + stay-level pace estimator, scored against hidden truth); its results feed the per-channel models in `engine.py` (`forecast_live`) |
| Data generation | `src/resortgpt/data/generator/bookings.py` (refused requests kept as truth), `generator/__init__.py` → `data/labels/turned_away_demand.parquet` (scoring only, never a model input) |
| Config | `configs/forecast.yaml` → `unconstrained` |
| Output | `data/forecast/unconstrained_history.parquet`, `pace_curves.parquet`, `reports/d1/pace_curves.png`, `unconstrained_demand.png`; report sections "Hidden demand" and "Per-channel unconstrained demand" |
| Tests | `test_unconstrained_estimate_tracks_hidden_truth`, `tests/data/test_generator.py::test_turned_away_demand_is_mostly_cash` |

## 3. Channel allocation: how many units to release to owners / exchange / tokens / cash
| | Files |
|---|---|
| Code | `src/resortgpt/forecast/allocation.py` (net value per channel, Littlewood / EMSR-b protection levels, policy replay), called from `engine.py` (`plan`) |
| Data generation | `configs/data.yaml` → `channels` (economics, lead times, peak sensitivity), `generator/bookings.py` (owner weeks, channel mix) |
| Config | `configs/forecast.yaml` → `allocation` |
| Output | `data/forecast/channel_allocation.parquet`; report sections "Channel allocation" and "Allocation decisions on the highest-value nights" |
| Tests | `test_littlewood_protects_cash_only_when_it_pays`, `test_hindsight_is_an_upper_bound`, `tests/data/test_generator.py::test_cash_is_worth_more_than_exchange` |

## 4. Booking-level cancellation risk and smart overbooking (future nights only)
| | Files |
|---|---|
| Code | `src/resortgpt/forecast/cancellation.py` (snapshots of the books, LightGBM classifier, calibration, overbooking buffer for the next 90 nights; never replayed on past dates), `pipeline.py` (`cancellation_step`) |
| Data generation | `configs/data.yaml` → `cancellation` (rate plans, member propensity), `generator/members.py` (hidden `_cancel_propensity`), `generator/bookings.py` (`rate_plan`, holds until cancel date), `generator/__init__.py` → `data/labels/holdout_cancellations.parquet` |
| Config | `configs/forecast.yaml` → `cancellation` |
| Output | `data/forecast/overbooking_plan.parquet`; report sections "Booking-level cancellation risk", "Calibration", "Overbooking plan for the next 90 nights"; UI: Revenue forecast > Overbooking tab |
| Tests | `test_cancellation_model_beats_flat_rate_out_of_time`, `test_overbooking_plan_is_forward_only_and_safe`, `tests/data/test_generator.py::test_rate_plans_and_cancellation_signals`, `test_cancelled_bookings_held_inventory` |

## 5. Time Machine: "what if GRI had used our system last year?"
| | Files |
|---|---|
| Code | `src/resortgpt/forecast/timemachine.py` (cut the data back to a past date, retrain everything, replay the next 90 days in dollars: pricing + channel allocation; overbooking is not replayed), reusing `engine.py`, `unconstrained.py`, `allocation.py`, `cancellation.py` (model check only), `recommend.py` |
| UI | `src/resortgpt/ui/time_machine_page.py` (date slider, forecast vs actual, $ left on the table, top opportunities; filtered to the user's resorts) |
| Config | `configs/forecast.yaml` → `time_machine` |
| Output | `data/forecast/time_machine/daily.parquet`, `summary.parquet`, `opportunities.parquet` |
| Tests | `test_time_machine_replay` |

## 6. Recommendations: pricing, promotion, staffing
| | Files |
|---|---|
| Code | `src/resortgpt/forecast/recommend.py` |
| Config | `configs/forecast.yaml` → `recommendations` |
| Output | `data/forecast/recommended_actions.parquet`, `staffing_weekly.parquet`; report sections "Recommended actions" and "Staffing" |

## 7. MLOps (tracking)
| | Files |
|---|---|
| Code | `src/resortgpt/forecast/tracking.py` (MLflow, local SQLite store) |
| Config | `configs/forecast.yaml` → `mlflow` |
| Output | `mlruns/mlflow.db`, `mlruns/artifacts/` |

## 8. AI Vacation Concierge (D2, RAG + agents; written by another developer)
| | Files |
|---|---|
| Code | `src/resortgpt/concierge/` (`service.py` entry point, `tools.py` member/resort tools, `ingest/indexer.py`, `retrieve/`, agents, guardrails), `src/resortgpt/data/build_concierge_data.py` |
| Config / content | `configs/concierge.yaml`, `configs/loyalty.yaml`, `configs/prompts/`, `data/docs/`, `data/reference/` |
| Output | `data/curated/members.csv`, `availability_forecast.csv`, `data/index/` |
| UI | standalone `app/concierge_ui.py`; inside the main app: `src/resortgpt/ui/views/concierge.py` |
| Tests / evals | `tests/concierge/`, `evals/rag/run_eval.py` → `evals/rag/results.json` |

## 9. The app: one sign-in, role-based pages (RBAC)
| | Files |
|---|---|
| Entry point | `src/resortgpt/ui/app.py` (demo sign-in / role switcher, builds the page menu from the role's permissions) |
| Access control | `configs/rbac.yaml` (roles, permissions, demo users, PII masking), `src/resortgpt/ui/auth.py` (`User.can`, `scope_resorts`, `require`, `mask`) |
| Data loading | `src/resortgpt/ui/data.py` (cached readers for D1 outputs, holdout check, metrics, RAG evals, MLflow runs) |
| Pages | `ui/views/overview.py` (KPIs + top actions with $), `views/forecast.py` (real D1 forecast, allocation, overbooking, staffing, accuracy, SHAP), `views/concierge.py` (My vacation + staff concierge), `views/platform.py` (models, RAG evals, cost, MLflow, data quality), `ui/time_machine_page.py`, `views/charts.py` |
| Design | `docs/UI_RBAC_DESIGN.md` |

## 10. Teammate's demo dashboard (kept, not in the menu)
`src/resortgpt/ui/demo_revenue_page.py` (original revenue page, runs on its own), `src/resortgpt/ui/forecast_demo.py`, `tests/test_forecast_demo.py`

## 11. D3 Resort Token health, fraud and segments (started by another member, adapted to the shared data)
| | Files |
|---|---|
| Code | `src/resortgpt/tokens/data_loader.py` (ledger + balances from curated `token_txn`, `members`, `bookings`), `metrics.py` (liability, breakage, burn/earn, health score, redemption forecast, what-if), `fraud.py` (one rule per fraud pattern + Isolation Forest, reason codes, cases ranked by $), `segments.py` (K-means personas + campaigns), `insights.py` (redemption-trend model with backtest: Holt-Winters vs seasonal baselines, WAPE/MAPE/RMSE; exchange & loyalty KPIs; transfer-ring graph; executive recommendations with $ and assumptions), `pipeline.py` |
| Config | `configs/tokens.yaml` |
| Output | `data/tokens/*.parquet`, `reports/d3/metrics.json`, `reports/d3/d3_tokens.md` |
| UI | `src/resortgpt/ui/views/tokens.py` (Token economy, Fraud center); token KPIs on Overview |
| Tests | `tests/tokens/test_tokens.py` |

## Commands
| Task | Windows (`scripts/run.ps1`) | make |
|---|---|---|
| Data: generate + clean + report | `.\scripts\run.ps1 data` | `make data` |
| D1: forecast, hidden demand, allocation, cancellation, report, MLflow | `.\scripts\run.ps1 forecast` | `make forecast` |
| Time Machine replays | `.\scripts\run.ps1 timemachine` | `make timemachine` |
| D3 tokens, fraud, segments | `.\scriptsun.ps1 tokens` | `make tokens` |
| Concierge data + search index | `.\scripts\run.ps1 concierge` | `make concierge` |
| App (all roles) | `.\scripts\run.ps1 ui` | `make ui` |
| MLflow UI | `.\scripts\run.ps1 mlflow-ui` | `make mlflow-ui` |
| Tests / lint | `.\scripts\run.ps1 test`, `lint` | `make test`, `make lint` |
