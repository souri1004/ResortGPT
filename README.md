# ResortGPT

ResortGPT is a resort operations and vacation concierge project.

## Quick start (Windows PowerShell, Python 3.11)

```powershell
.\scripts\run.ps1 setup        # .venv + pip install -e ".[dev,neural]"
.\scripts\run.ps1 data         # synthetic GRI data -> cleaning -> curated tables + DQ report
.\scripts\run.ps1 forecast     # D1: 90-day forecast, hidden demand, channel allocation, cancellations
.\scripts\run.ps1 timemachine  # replays at past dates (about 30 min on a laptop)
.\scripts\run.ps1 tokens       # D3: token metrics, segments and fraud cases
.\scripts\run.ps1 concierge    # D2: concierge member data + search index
.\scripts\run.ps1 ui           # the app: http://localhost:8501
```

`.\scripts\run.ps1 all` runs data -> forecast -> timemachine -> tokens -> concierge -> tests in one go.
With `make` the same targets exist (`make setup data forecast timemachine tokens concierge ui`).
Always start Streamlit from the venv (`.venv\Scripts\streamlit.exe`), not a global install.

For a shorter rehearsal after the data build, run
`python -m resortgpt.forecast.pipeline --demo` in the activated environment.
This trains on the same 40 resorts with fewer boosting rounds, runs the three backtests,
and builds two historical replays. It skips Prophet and MLflow. Then run the tokens,
concierge and UI commands above. The complete architecture submission is in
[Domain 4 platform design](docs/architecture/D4_PLATFORM_ARCHITECTURE.md).

### The app: one sign-in, different views per role

The sign-in page is a role switcher (demo users in `configs/rbac.yaml`; design in
`docs/UI_RBAC_DESIGN.md`). Each role gets only its pages and only its rows:

| Role | Pages | Scope |
|---|---|---|
| Member | My vacation (token balance, tier, upgrade progress + concierge chat) | own account |
| Support agent | Concierge on behalf of any member, with the answer trace | any member, e-mail masked |
| Resort manager | Overview, Revenue forecast, Time Machine, Concierge (policy questions) | 3 assigned resorts |
| Regional director | same as resort manager | all resorts in Europe |
| Fraud analyst | Token economy, Fraud center | member risk and case queue |
| Finance executive | Overview, Revenue forecast, Time Machine, Token economy, Fraud summary, Platform (cost only) | company-wide |
| ML admin | Concierge test mode with trace, Platform & quality (models, RAG evals, MLflow, data quality) | no business data |

Access is checked in the UI/service layer for the demo; a FastAPI + JWT layer is the production path.
The teammate's original demo page is kept in `src/resortgpt/ui/demo_revenue_page.py`
(`python -m unittest discover -s tests` still covers `forecast_demo.py`).

## AI Vacation Concierge (Domain 2)

A RAG chatbot that answers questions on resort amenities, token usage, exchanges, loyalty
benefits, availability and membership upgrades, with a citation on every fact.
Full details: `src/resortgpt/concierge/README.md`; design: `docs/CONCIERGE_DESIGN.md`.

```powershell
pip install -e ".[neural,dev]"
python -m resortgpt.data.download                  # real hotel booking data (seasonality)
python -m resortgpt.data.build_concierge_data      # concierge members, resorts, availability
python -m resortgpt.concierge.ingest.indexer       # search index
streamlit run app/concierge_ui.py                  # chat UI
pytest tests/concierge                             # concierge tests
```

Optional LLM keys go in a git-ignored `.env` (`GOOGLE_API_KEY`, `GROQ_API_KEY` or
`ANTHROPIC_API_KEY`); without them the concierge still answers offline with citations.

