"""Build and load the search index.

    python -m resortgpt.concierge.ingest.indexer            # structure-aware chunks (default)
    python -m resortgpt.concierge.ingest.indexer --strategy fixed

Index folder (data/index/<strategy>/):
    chunks.json      every chunk with metadata
    embeddings.npy   one normalized vector per chunk
    meta.json        which embedder built it, when, how many chunks
    tfidf.pkl        only for the TF-IDF embedder
BM25 is rebuilt from chunks.json at load time (it takes milliseconds).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from resortgpt.common.config import Config, load_config
from resortgpt.common.logging import get_logger
from resortgpt.concierge.ingest.chunking import chunk_documents
from resortgpt.concierge.ingest.loaders import load_documents
from resortgpt.concierge.retrieve.embedders import Embedder, TfidfEmbedder, make_embedder, tokenize
from resortgpt.concierge.schemas import Chunk

log = get_logger(__name__)


@dataclass
class KnowledgeIndex:
    chunks: list[Chunk]
    embeddings: np.ndarray
    embedder: Embedder
    bm25: BM25Okapi
    meta: dict


def build_index(cfg: Config, strategy: str | None = None, embedder: Embedder | None = None) -> KnowledgeIndex:
    strategy = strategy or cfg.get_in("ingest", "strategy", default="structure")
    docs = load_documents(cfg.path("docs_dir"))
    chunks = chunk_documents(docs, strategy, cfg.get_in("ingest", "max_tokens", default=320),
                             cfg.get_in("ingest", "overlap_ratio", default=0.15))
    embedder = embedder or make_embedder(cfg.get_in("retrieval", "embedder", default="auto"),
                                         cfg.get_in("retrieval", "embed_model"))
    texts = [c.embed_text for c in chunks]
    embedder.fit(texts)
    vectors = embedder.embed_documents(texts)

    folder = cfg.path("index_dir") / strategy
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "chunks.json").write_text(json.dumps([c.model_dump(mode="json") for c in chunks], indent=1), encoding="utf-8")
    np.save(folder / "embeddings.npy", vectors)
    embedder.save(folder)
    meta = {"strategy": strategy, "embedder": embedder.name, "chunks": len(chunks), "documents": len(docs),
            "superseded_chunks": sum(c.superseded for c in chunks),
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Indexed %d documents into %d chunks (%s, %s embedder) -> %s",
             len(docs), len(chunks), strategy, embedder.name, folder)
    return KnowledgeIndex(chunks, vectors, embedder, BM25Okapi([tokenize(t) for t in texts]), meta)


def load_index(cfg: Config, strategy: str | None = None) -> KnowledgeIndex:
    strategy = strategy or cfg.get_in("ingest", "strategy", default="structure")
    folder: Path = cfg.path("index_dir") / strategy
    if not (folder / "meta.json").exists():
        log.info("No index at %s yet; building it now.", folder)
        return build_index(cfg, strategy)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    chunks = [Chunk(**c) for c in json.loads((folder / "chunks.json").read_text(encoding="utf-8"))]
    if meta["embedder"] == "tfidf":
        embedder = TfidfEmbedder.load(folder)
    else:
        embedder = make_embedder("bge", cfg.get_in("retrieval", "embed_model"))
    vectors = np.load(folder / "embeddings.npy")
    return KnowledgeIndex(chunks, vectors, embedder, BM25Okapi([tokenize(c.embed_text) for c in chunks]), meta)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strategy", choices=["structure", "fixed"], default=None)
    args = parser.parse_args(argv)
    build_index(load_config(), args.strategy)


if __name__ == "__main__":
    main()
