"""Hybrid retrieval: BM25 (keywords) + dense vectors (meaning), fused with RRF, then reranked.

Why each step:
- BM25 finds exact terms members type ("Platinum", "exchange fee", "Maui").
- Dense vectors find paraphrases ("can I move my week to another brand" -> exchange rules).
- Reciprocal Rank Fusion combines the two ranked lists without tuning score scales.
- A cross-encoder reads (question, passage) pairs together and reorders the top few; its score
  is also our "how sure are we" signal for the I-don't-know threshold.

Filters run before scoring: superseded document versions are never returned, and resort pages
from other regions are dropped when the member named a region.
"""

from __future__ import annotations

import numpy as np

from resortgpt.common.config import Config
from resortgpt.concierge.ingest.indexer import KnowledgeIndex
from resortgpt.concierge.retrieve.embedders import Reranker, tokenize
from resortgpt.concierge.schemas import Chunk, Filters, RetrievedChunk

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


class HybridRetriever:
    def __init__(self, index: KnowledgeIndex, cfg: Config, reranker: Reranker | None = None, mode: str | None = None):
        self.index = index
        self.reranker = reranker
        r = cfg.get_in("retrieval", default={})
        self.mode = mode or r.get("mode", "hybrid_rerank")
        if self.mode not in MODES:
            raise ValueError(f"unknown retrieval mode {self.mode}")
        self.candidates = r.get("candidates", 20)
        self.top_k = r.get("top_k", 5)
        self.rrf_k = r.get("rrf_k", 60)
        self.thresholds = r.get("min_relevance", {})
        self.strong = r.get("strong_relevance", {})

    # ------------------------------------------------------------ filters
    @staticmethod
    def _allowed(c: Chunk, f: Filters) -> bool:
        if c.superseded:
            return False
        if f.doc_types and c.doc_type not in f.doc_types:
            return False
        if c.doc_type == "resort":
            if f.resort_ids:
                return c.resort_id in f.resort_ids
            if f.region:
                return c.region == f.region
        return True

    # ------------------------------------------------------------ scoring
    def _bm25_ranking(self, query: str, allowed: np.ndarray) -> list[int]:
        scores = np.asarray(self.index.bm25.get_scores(tokenize(query)))
        order = [i for i in np.argsort(-scores) if allowed[i] and scores[i] > 0]
        return order[: self.candidates]

    def _dense_scores(self, query: str) -> np.ndarray:
        return self.index.embeddings @ self.index.embedder.embed_query(query)

    def _dense_ranking(self, cosine: np.ndarray, allowed: np.ndarray) -> list[int]:
        return [i for i in np.argsort(-cosine) if allowed[i]][: self.candidates]

    def _rrf(self, *rankings: list[int]) -> dict[int, float]:
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking, start=1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank)
        return fused

    @property
    def relevance_kind(self) -> str:
        if self.mode == "hybrid_rerank" and self.reranker is not None:
            return "cross_encoder"
        return "tfidf" if self.index.embedder.name == "tfidf" else "dense"

    @property
    def min_relevance(self) -> float:
        return float(self.thresholds.get(self.relevance_kind, 0.0))

    @property
    def strong_relevance(self) -> float:
        """A match this good is trusted even when the question uses words the documents don't."""
        return float(self.strong.get(self.relevance_kind, 1.0))

    # ------------------------------------------------------------ public
    def search(self, query: str, filters: Filters | None = None, top_k: int | None = None) -> list[RetrievedChunk]:
        filters = filters or Filters()
        top_k = top_k or self.top_k
        chunks = self.index.chunks
        allowed = np.array([self._allowed(c, filters) for c in chunks])
        if not allowed.any():
            return []

        cosine = self._dense_scores(query)
        bm25 = self._bm25_ranking(query, allowed) if self.mode != "dense" else []
        dense = self._dense_ranking(cosine, allowed) if self.mode != "bm25" else []

        if self.mode == "bm25":
            fused = {i: 1.0 / (self.rrf_k + r) for r, i in enumerate(bm25, start=1)}
        elif self.mode == "dense":
            fused = {i: 1.0 / (self.rrf_k + r) for r, i in enumerate(dense, start=1)}
        else:
            fused = self._rrf(bm25, dense)

        ranked = sorted(fused, key=fused.get, reverse=True)[: self.candidates]
        bm25_rank = {i: r for r, i in enumerate(bm25, start=1)}
        dense_rank = {i: r for r, i in enumerate(dense, start=1)}

        rerank: dict[int, float] = {}
        if self.mode == "hybrid_rerank" and self.reranker is not None and ranked:
            scores = self.reranker.score(query, [chunks[i].embed_text for i in ranked])
            rerank = dict(zip(ranked, scores))
            ranked = sorted(ranked, key=rerank.get, reverse=True)

        results = []
        for i in ranked[:top_k]:
            relevance = rerank[i] if rerank else max(0.0, float(cosine[i]))
            results.append(RetrievedChunk(chunk=chunks[i], relevance=round(relevance, 4),
                                          fused_score=round(fused.get(i, 0.0), 5),
                                          bm25_rank=bm25_rank.get(i), dense_rank=dense_rank.get(i),
                                          rerank_score=round(rerank[i], 4) if rerank else None,
                                          dense_score=round(float(cosine[i]), 4)))
        return results

    def _dense_strong(self, results: list[RetrievedChunk]) -> bool:
        kind = "tfidf" if self.index.embedder.name == "tfidf" else "dense"
        best = max((r.dense_score or 0.0 for r in results), default=0.0)
        return best >= float(self.strong.get(kind, 1.0))

    def is_answerable(self, results: list[RetrievedChunk]) -> bool:
        """The I-don't-know gate. Two opinions: the reranker finds a relevant passage, OR the
        embedding similarity is strong (catches paraphrases the reranker under-scores)."""
        if not results:
            return False
        return max(r.relevance for r in results) >= self.min_relevance or self._dense_strong(results)

    def is_strong(self, results: list[RetrievedChunk]) -> bool:
        """A confident match by either opinion; used when the question has words the documents never use."""
        if not results:
            return False
        return max(r.relevance for r in results) >= self.strong_relevance or self._dense_strong(results)
