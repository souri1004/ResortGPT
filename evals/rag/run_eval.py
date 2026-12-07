"""Evaluate the concierge on the golden set.

    python evals/rag/run_eval.py              # full: retrieval ablation + end-to-end pipeline
    python evals/rag/run_eval.py --quick      # pipeline only
    python evals/rag/run_eval.py --quick --llm   # pipeline with the configured LLM (Gemini/Groq/Claude)

Part A, retrieval ablation: 2 chunking strategies x 4 retrieval modes. A question is a hit when a
retrieved chunk contains the golden evidence sentence (works for any chunking).
    Hit@1, Hit@3, Recall@5 and MRR over the questions that have evidence.
Part B, end-to-end pipeline (fixed date 2026-12-07; LLM off by default so results are reproducible):
    answer accuracy    answerable questions whose answer contains every must_contain phrase
    abstention         unanswerable / unsafe questions that were declined
    false refusals     answerable questions that were declined
    grounded, cited    share of answers that passed the guardrails / carry citations
    latency            p50 / p95 per turn
Writes evals/rag/report.md (or report_llm.md) and results.json (or results_llm.json).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from resortgpt.common.config import load_config  # noqa: E402
from resortgpt.concierge.generate.llm import OfflineLLM  # noqa: E402
from resortgpt.concierge.ingest.indexer import build_index, load_index  # noqa: E402
from resortgpt.concierge.memory import Memory  # noqa: E402
from resortgpt.concierge.retrieve.embedders import make_reranker  # noqa: E402
from resortgpt.concierge.retrieve.query import extract_filters  # noqa: E402
from resortgpt.concierge.retrieve.retriever import MODES, HybridRetriever  # noqa: E402
from resortgpt.concierge.schemas import ChatRequest  # noqa: E402
from resortgpt.concierge.service import ConciergeService  # noqa: E402

TODAY = date(2026, 12, 7)
HERE = Path(__file__).parent


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("|", " ")).strip().lower()


def load_golden() -> list[dict]:
    return [json.loads(line) for line in (HERE / "golden_set.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------- Part A
def retrieval_ablation(cfg, golden: list[dict]) -> list[dict]:
    items = [g for g in golden if g.get("evidence")]
    resorts = json.loads(cfg.path("resorts").read_text(encoding="utf-8"))["resorts"]
    reranker = make_reranker(cfg.get_in("retrieval", "reranker"), cfg.get_in("retrieval", "rerank_model"))
    rows = []
    for strategy in ("fixed", "structure"):
        index = build_index(cfg, strategy) if strategy == "fixed" else load_index(cfg, strategy)
        for mode in MODES:
            ret = HybridRetriever(index, cfg, reranker if mode == "hybrid_rerank" else None, mode=mode)
            hits1 = hits3 = hits5 = 0
            rr = []
            for g in items:
                f = extract_filters(g["question"], resorts, TODAY)
                texts = [norm(r.chunk.text) for r in ret.search(g["question"], f, top_k=5)]
                ranks = [i for i, t in enumerate(texts, start=1) if norm(g["evidence"]) in t]
                first = ranks[0] if ranks else None
                hits1 += first == 1
                hits3 += bool(first and first <= 3)
                hits5 += bool(first)
                rr.append(1 / first if first else 0.0)
            n = len(items)
            rows.append({"chunking": strategy, "mode": mode, "n": n, "hit@1": hits1 / n, "hit@3": hits3 / n,
                         "recall@5": hits5 / n, "mrr": sum(rr) / n})
            print(f"  {strategy:<9} {mode:<14} hit@1={hits1 / n:.2f} hit@3={hits3 / n:.2f} recall@5={hits5 / n:.2f}")
    return rows


# ---------------------------------------------------------------- Part B
def pipeline_eval(cfg, golden: list[dict], use_llm: bool = False) -> dict:
    service = ConciergeService(cfg, llm=None if use_llm else OfflineLLM(), today=TODAY, memory=Memory(":memory:"))
    per_item, latencies = [], []
    for g in golden:
        t = time.perf_counter()
        r = service.run_turn(ChatRequest(message=g["question"], member_id=g["member_id"], session_id=g["id"]))
        latencies.append((time.perf_counter() - t) * 1000)
        missing = [p for p in g["must_contain"] if p.lower() not in r.answer.lower()]
        if g["answerable"]:
            ok = r.answered and not missing
        else:
            ok = not r.answered
        per_item.append({"id": g["id"], "category": g["category"], "answerable": g["answerable"], "ok": ok,
                         "answered": r.answered, "grounded": r.grounded, "cited": bool(r.citations),
                         "missing": missing, "intents": r.intents, "answer": r.answer, "llm": r.llm})
    ans = [p for p in per_item if p["answerable"]]
    neg = [p for p in per_item if not p["answerable"]]
    answered = [p for p in per_item if p["answered"]]
    by_cat = defaultdict(list)
    for p in per_item:
        by_cat[p["category"]].append(p["ok"])
    return {
        "n": len(per_item),
        "answer_accuracy": sum(p["ok"] for p in ans) / len(ans),
        "abstention": sum(p["ok"] for p in neg) / len(neg),
        "false_refusals": sum(not p["answered"] for p in ans) / len(ans),
        "grounded_rate": sum(p["grounded"] for p in answered) / max(1, len(answered)),
        "cited_rate": sum(p["cited"] for p in answered) / max(1, len(answered)),
        "latency_p50_ms": statistics.median(latencies),
        "latency_p95_ms": sorted(latencies)[int(0.95 * (len(latencies) - 1))],
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat.items())},
        "failures": [p for p in per_item if not p["ok"]],
        "llm": service.llm.name if use_llm else "offline (deterministic fact-based answers)",
        "written_by_llm": f"{sum(p['llm'] != 'offline' for p in answered)}/{len(answered)}",
        "relevance": service.retriever.relevance_kind,
        "embedder": service.retriever.index.meta["embedder"],
    }


def write_report(ablation: list[dict], pipe: dict, name: str = "report.md") -> None:
    lines = ["# Concierge evaluation report", "",
             f"Golden set: {pipe['n']} questions (evals/rag/golden_set.jsonl). Date fixed to {TODAY}. "
             f"Embedder: {pipe['embedder']}. LLM: {pipe['llm']}.", ""]
    if ablation:
        lines += ["## A. Retrieval ablation", "",
                  "A hit means a retrieved chunk contains the golden evidence sentence.", "",
                  "| Chunking | Retrieval | Hit@1 | Hit@3 | Recall@5 | MRR |", "|---|---|---|---|---|---|"]
        for r in ablation:
            lines.append(f"| {r['chunking']} | {r['mode']} | {r['hit@1']:.2f} | {r['hit@3']:.2f} | "
                         f"{r['recall@5']:.2f} | {r['mrr']:.2f} |")
        lines.append("")
    lines += ["## B. End-to-end pipeline", "",
              "| Metric | Value |", "|---|---|",
              f"| Answer accuracy (answerable) | {pipe['answer_accuracy']:.0%} |",
              f"| Abstention on unanswerable questions | {pipe['abstention']:.0%} |",
              f"| False refusals | {pipe['false_refusals']:.0%} |",
              f"| Answers passing guardrails | {pipe['grounded_rate']:.0%} |",
              f"| Answers with citations | {pipe['cited_rate']:.0%} |",
              f"| Latency p50 / p95 | {pipe['latency_p50_ms']:.0f} ms / {pipe['latency_p95_ms']:.0f} ms |",
              f"| Answers written by the LLM | {pipe['written_by_llm']} |", "",
              "By category: " + ", ".join(f"{k} {v}" for k, v in pipe["by_category"].items()), ""]
    if pipe["failures"]:
        lines += ["### Failures", ""]
        for f in pipe["failures"]:
            lines.append(f"- **{f['id']}** ({f['category']}): missing {f['missing']}, answered={f['answered']}")
    (HERE / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="skip the retrieval ablation")
    parser.add_argument("--llm", action="store_true", help="use the configured LLM instead of offline answers")
    args = parser.parse_args()
    cfg = load_config()
    golden = load_golden()
    ablation = [] if args.quick else retrieval_ablation(cfg, golden)
    pipe = pipeline_eval(cfg, golden, args.llm)
    print(json.dumps({k: v for k, v in pipe.items() if k not in ("failures",)}, indent=2))
    for f in pipe["failures"]:
        print("FAIL", f["id"], f["missing"], "|", f["answer"][:200].replace("\n", " "))
    suffix = "_llm" if args.llm else ""
    (HERE / f"results{suffix}.json").write_text(json.dumps({"ablation": ablation, "pipeline": pipe}, indent=2), encoding="utf-8")
    write_report(ablation, pipe, f"report{suffix}.md")


if __name__ == "__main__":
    main()
