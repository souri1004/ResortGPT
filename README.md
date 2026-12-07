# ResortGPT

ResortGPT is a resort operations and vacation concierge project.

## Run the revenue forecast demo

From the repository root with Python 3.11 or later:

```sh
python -m pip install -r requirements-ui.txt
python -m streamlit run src/resortgpt/ui/app.py
```

Choose a fictional resort and a 30-, 60-, or 90-day horizon to explore occupancy,
projected room revenue, and pricing or promotion opportunities. Open the
**Daily forecast data** panel to inspect the selected dates and export them as a CSV
file. The demo uses synthetic data and runs without a backend or credentials.

Run the forecast fixture tests with `python -m unittest discover -s tests`.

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

