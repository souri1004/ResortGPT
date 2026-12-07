"""Shared fixtures.

Tests use the production retrieval stack (BGE + cross-encoder, cached locally after the first
download) with the LLM switched off and a fixed date, so results are deterministic and free.
Set RESORTGPT_EMBEDDER=tfidf RESORTGPT_RERANKER=none to run without the neural models.
"""

import os
from datetime import date

import pytest

os.environ["RESORTGPT_LLM"] = "offline"

from resortgpt.common.config import load_config  # noqa: E402
from resortgpt.concierge.ingest.indexer import build_index  # noqa: E402
from resortgpt.concierge.memory import Memory  # noqa: E402
from resortgpt.concierge.retrieve.embedders import make_reranker  # noqa: E402
from resortgpt.concierge.retrieve.retriever import HybridRetriever  # noqa: E402
from resortgpt.concierge.service import ConciergeService  # noqa: E402

TODAY = date(2026, 12, 7)


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("concierge")
    return load_config(overrides={"paths": {"index_dir": str(tmp / "index"), "runtime_dir": str(tmp / "runtime")}})


@pytest.fixture(scope="session")
def index(cfg):
    return build_index(cfg)


@pytest.fixture(scope="session")
def retriever(index, cfg):
    return HybridRetriever(index, cfg, make_reranker(cfg.get_in("retrieval", "reranker"),
                                                     cfg.get_in("retrieval", "rerank_model")))


@pytest.fixture(scope="session")
def service(cfg, index):
    return ConciergeService(cfg, today=TODAY, memory=Memory(":memory:"))
