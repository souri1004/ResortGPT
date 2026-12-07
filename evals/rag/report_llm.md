# Concierge evaluation report

Golden set: 47 questions (evals/rag/golden_set.jsonl). Date fixed to 2026-12-07. Embedder: bge. LLM: gemini:gemini-3.5-flash > groq:openai/gpt-oss-120b.

## B. End-to-end pipeline

| Metric | Value |
|---|---|
| Answer accuracy (answerable) | 95% |
| Abstention on unanswerable / unsafe | 100% |
| False refusals | 0% |
| Answers passing guardrails | 98% |
| Answers with citations | 100% |
| Latency p50 / p95 | 1255 ms / 9549 ms |
| Answers written by the LLM | 14/42 |

By category: amenities 3/3, availability 2/2, cancellation 3/3, exchange 4/5, holiday 3/3, loyalty 6/6, ownership 3/3, ps_example 4/4, recommendation 2/2, tokens 10/11, unanswerable 5/5

### Failures

- **tok-09** (tokens): missing ['900'], answered=True
- **exc-04** (exchange): missing ['not available'], answered=True
