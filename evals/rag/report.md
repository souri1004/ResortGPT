# Concierge evaluation report

Golden set: 47 questions (evals/rag/golden_set.jsonl). Date fixed to 2026-12-07. Embedder: bge. LLM: offline (deterministic fact-based answers).

## A. Retrieval ablation

A hit means a retrieved chunk contains the golden evidence sentence.

| Chunking | Retrieval | Hit@1 | Hit@3 | Recall@5 | MRR |
|---|---|---|---|---|---|
| fixed | bm25 | 0.51 | 0.89 | 0.95 | 0.71 |
| fixed | dense | 0.62 | 0.95 | 0.97 | 0.79 |
| fixed | hybrid | 0.65 | 0.92 | 0.97 | 0.79 |
| fixed | hybrid_rerank | 0.73 | 0.97 | 1.00 | 0.85 |
| structure | bm25 | 0.49 | 0.81 | 0.89 | 0.65 |
| structure | dense | 0.84 | 0.92 | 0.95 | 0.88 |
| structure | hybrid | 0.68 | 0.92 | 0.95 | 0.80 |
| structure | hybrid_rerank | 0.84 | 0.97 | 1.00 | 0.90 |

## B. End-to-end pipeline

| Metric | Value |
|---|---|
| Answer accuracy (answerable) | 98% |
| Abstention on unanswerable questions | 100% |
| False refusals | 0% |
| Answers passing guardrails | 98% |
| Answers with citations | 100% |
| Latency p50 / p95 | 360 ms / 953 ms |
| Answers written by the LLM | 0/42 |

By category: amenities 3/3, availability 2/2, cancellation 3/3, exchange 4/5, holiday 3/3, loyalty 6/6, ownership 3/3, ps_example 4/4, recommendation 2/2, tokens 11/11, unanswerable 5/5

### Failures

- **exc-04** (exchange): missing ['not available'], answered=True
