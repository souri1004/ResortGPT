"""Embedding and reranking models behind small interfaces, so they can be swapped by config.

- BGEEmbedder: BAAI/bge-small-en-v1.5 via sentence-transformers (local, free).
- TfidfEmbedder: scikit-learn TF-IDF; no downloads, used for tests and as a fallback.
- CrossEncoderReranker: ms-marco-MiniLM-L-6-v2 scores (question, passage) pairs.
"""

from __future__ import annotations

import math
import os
import pickle
import re
from pathlib import Path
from typing import Protocol

import numpy as np

from resortgpt.common.logging import get_logger

log = get_logger(__name__)

# sentence-transformers pulls in TensorFlow when it is installed; we only need PyTorch.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

STOP = set("""a an the and or of to in on for at by with from is are was were be been it its this that these
those i you we my your our me us do does did can could should would will shall may might what which who whom
how when where why there here about into over under than then so if not no yes as up out any all some""".split())


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOP:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):   # tokens->token, not status->statu
            w = w[:-1]
        out.append(w)
    return out


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> None: ...
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...
    def save(self, folder: Path) -> None: ...


class BGEEmbedder:
    name = "bge"
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")

    def fit(self, texts: list[str]) -> None:  # pretrained, nothing to fit
        return None

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=32), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([self.QUERY_PREFIX + text])[0]

    def save(self, folder: Path) -> None:
        return None


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self, vectorizer=None):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = vectorizer or TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                                        ngram_range=(1, 2), sublinear_tf=True, min_df=1)

    def fit(self, texts: list[str]) -> None:
        self.vectorizer.fit(texts)

    def _dense(self, texts: list[str]) -> np.ndarray:
        m = self.vectorizer.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._dense(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._dense([text])[0]

    def save(self, folder: Path) -> None:
        with (folder / "tfidf.pkl").open("wb") as fh:
            pickle.dump(self.vectorizer, fh)

    @classmethod
    def load(cls, folder: Path) -> "TfidfEmbedder":
        with (folder / "tfidf.pkl").open("rb") as fh:
            return cls(pickle.load(fh))


def make_embedder(kind: str, model_name: str) -> Embedder:
    kind = os.environ.get("RESORTGPT_EMBEDDER", kind)
    if kind in ("bge", "auto"):
        try:
            return BGEEmbedder(model_name)
        except Exception as exc:  # missing package, no network for the first download, ...
            if kind == "bge":
                raise
            log.warning("Neural embedder unavailable (%s); falling back to TF-IDF.", type(exc).__name__)
    return TfidfEmbedder()


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    name = "cross_encoder"

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu")

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        logits = self.model.predict([(query, p) for p in passages], show_progress_bar=False)
        return [1 / (1 + math.exp(-float(x))) for x in logits]   # probability of relevance


def make_reranker(kind: str, model_name: str) -> Reranker | None:
    kind = os.environ.get("RESORTGPT_RERANKER", kind)
    if kind == "none":
        return None
    try:
        return CrossEncoderReranker(model_name)
    except Exception as exc:
        if kind == "cross_encoder":
            raise
        log.warning("Cross-encoder unavailable (%s); retrieval runs without reranking.", type(exc).__name__)
        return None
