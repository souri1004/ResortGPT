"""Quick manual check: run the PS example questions through query understanding + retrieval."""
import json
import sys
from datetime import date

from resortgpt.common.config import load_config
from resortgpt.concierge.ingest.indexer import load_index
from resortgpt.concierge.retrieve.embedders import make_reranker
from resortgpt.concierge.retrieve.query import extract_filters
from resortgpt.concierge.retrieve.retriever import HybridRetriever

QUESTIONS = sys.argv[1:] or [
    "Can I use my tokens in Hawaii?", "How do I upgrade my membership to Platinum?",
    "Is there availability over Thanksgiving in Maui?", "Can I exchange my ownership week with a partner brand?",
    "When do my tokens expire?", "What is the capital of France?",
]
cfg = load_config()
ret = HybridRetriever(load_index(cfg), cfg, make_reranker(cfg.get_in("retrieval", "reranker"), cfg.get_in("retrieval", "rerank_model")))
resorts = json.loads(cfg.path("resorts").read_text(encoding="utf-8"))["resorts"]
print("relevance:", ret.relevance_kind, "threshold", ret.min_relevance)
for q in QUESTIONS:
    f = extract_filters(q, resorts, date(2026, 12, 7))
    res = ret.search(q, f)
    print(f"\n## {q} | region={f.region} resorts={f.resort_ids} dates={f.date_label} | answerable={ret.is_answerable(res)}")
    for r in res[:3]:
        print(f"   {r.relevance:.3f}  {r.chunk.chunk_id}")
