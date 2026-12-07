# ResortGPT: GRI AI Vacation Concierge (Domain 2)

A RAG chatbot for GRI members. It answers questions about resort amenities, token usage,
exchanges, loyalty benefits, availability and membership upgrades, using GRI documents and the
member's own data. Every fact is cited, and it says "I don't know" instead of guessing.
Design: `docs/CONCIERGE_DESIGN.md`.

## Run it

```powershell
pip install -e ".[neural,dev]"                     # neural = local BGE embedder + cross-encoder reranker
python -m resortgpt.data.download                  # real public data (hotel bookings)
python -m resortgpt.data.build_concierge_data      # synthetic GRI data + resort pages
python -m resortgpt.concierge.ingest.indexer       # build the search index
```

Put API keys in a `.env` file at the project root (git-ignored). Any of these works; with
several, they are tried in this order, and with none the concierge runs offline:

```
ANTHROPIC_API_KEY=...      # Claude (claude-opus-5-5)
GOOGLE_API_KEY=...         # Gemini (gemini-3.5-flash)
GROQ_API_KEY=...           # Groq (openai/gpt-oss-120b)
```

```powershell
streamlit run app/concierge_ui.py                  # chat UI
```

```powershell
python -m resortgpt.concierge.cli --member M1002 --trace --ask "Where can I use my tokens in Hawaii?"
```

```powershell
pytest                                             # 36 tests (offline, deterministic)
```

```powershell
python evals/rag/run_eval.py                       # golden set + retrieval ablation -> evals/rag/report.md
```

## What the problem statement asks, and where it is

| PS requirement | Implementation |
|---|---|
| Document ingestion | `concierge/ingest/`: markdown/PDF loaders, structure-aware chunking (tables and lists kept whole, section path on every chunk), old policy versions marked superseded |
| Retrieval strategy | `concierge/retrieve/`: filters from the question (region, resort, "Thanksgiving" to dates), BM25 + BGE embeddings fused with RRF, cross-encoder rerank |
| Prompt design | `configs/prompts/router.yaml`, `synthesizer.yaml`: versioned YAML, not in code (configurable prompts) |
| Answer generation | `concierge/generate/`: one LLM call writes the answer from numbered sources as validated JSON; offline fact-based composer when no LLM |
| Source grounding | Every sentence cites `[n]`; the UI shows each source's text and a step-by-step trace |
| Hallucination mitigation | I-don't-know gate on retrieval relevance; output guard checks citations, that every number exists in a source, and groundedness; regenerate once, then safe fallback |
| Bonus: multi-agent workflow | `concierge/agents.py`: router + Policy, Availability, Tokens, Upgrade, Recommendation agents run in parallel |
| Bonus: personalized recommendations | Upgrade check and token balance use the member's own record; recommendations use their preferences, balance and availability |
| Bonus: memory and conversation | `concierge/memory.py`: follow-ups ("what about Christmas?") keep place and topic; stated likes are remembered |
| Evaluation and testing | `tests/` (36 tests) and `evals/rag/` (47-question golden set, retrieval ablation) |

## How one question flows

```
question -> memory -> router -> filters -> agents (parallel) -> LLM writes cited answer -> output guard -> answer
            last turn  which     region,    Policy (RAG)          from numbered sources     citations ok?
            likes      agents?   resort,    Availability          (Gemini / Groq / Claude,  numbers in sources?
                                 dates      Tokens / Upgrade       or offline composer)     grounded? else retry
                                            Recommendation                                  once, then fallback
```

## Results (evals/rag/report.md)

Retrieval on 37 questions with a known evidence sentence:

| Chunking | Retrieval | Hit@1 | Recall@5 |
|---|---|---|---|
| fixed windows | BM25 | 0.51 | 0.95 |
| structure-aware | BM25 + BGE + rerank | **0.84** | **1.00** |

End to end on 47 questions (42 answerable, 5 unanswerable), offline mode: 98% answer accuracy,
100% abstention on unanswerable questions, 0% false refusals, 100% of answers cited.
With an LLM, see `evals/rag/report_llm.md`.

## Design choices and trade-offs

- **Agents gather evidence, one LLM call writes.** Cheaper and faster than one LLM per agent, and
  every number comes from a document or a tool, so the guard can check it.
- **Two-opinion I-don't-know gate.** The reranker catches off-topic questions; embedding
  similarity rescues paraphrases ("my daughter" vs "family members"). Words the documents never
  use ("llamas", "casino") make it decline unless the match is strong.
- **Number check.** In this domain a wrong fee or date is the most harmful hallucination.
- **Provider fallback.** Gemini, then Groq: if one is over quota or down, the next answers; with
  no LLM the offline composer still gives a cited answer.
- **Data.** Real hotel demand data gives the seasonal shape; GRI members, resorts and policies are
  synthetic, with written assumptions in `docs/ASSUMPTIONS_CONCIERGE_DATA.md`.
