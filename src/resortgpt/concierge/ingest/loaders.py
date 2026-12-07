"""Load knowledge-base files into (metadata, body) documents.

Markdown files carry YAML front matter (doc_id, title, doc_type, version, effective_date, ...).
PDFs are supported through `pypdf` when it is installed; their metadata comes from a sidecar
`<name>.meta.yaml` file.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

REQUIRED = ("doc_id", "title", "doc_type", "version")


@dataclass
class Document:
    meta: dict
    body: str
    path: Path


def _parse_front_matter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    _, fm, body = text.split("---", 2)
    return yaml.safe_load(fm) or {}, body.lstrip("\n")


def _clean(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    out, blank = [], 0
    for line in lines:
        blank = blank + 1 if not line.strip() else 0
        if blank <= 1:
            out.append(line)
    return "\n".join(out).strip() + "\n"


def load_markdown(path: Path) -> Document:
    meta, body = _parse_front_matter(path.read_text(encoding="utf-8"))
    return Document(meta=meta, body=_clean(body), path=path)


def load_pdf(path: Path) -> Document:
    from pypdf import PdfReader  # optional dependency

    reader = PdfReader(str(path))
    body = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    sidecar = path.with_suffix(".meta.yaml")
    meta = yaml.safe_load(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
    meta.setdefault("doc_id", path.stem)
    meta.setdefault("title", path.stem.replace("_", " ").title())
    meta.setdefault("doc_type", "policy")
    meta.setdefault("version", "1")
    return Document(meta=meta, body=_clean(body), path=path)


def load_documents(docs_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(docs_dir.rglob("*")):
        if path.suffix.lower() == ".md":
            doc = load_markdown(path)
        elif path.suffix.lower() == ".pdf":
            doc = load_pdf(path)
        else:
            continue
        missing = [k for k in REQUIRED if k not in doc.meta]
        if missing:
            raise ValueError(f"{path}: front matter is missing {missing}")
        doc.meta.setdefault("doc_family", doc.meta["doc_id"])
        eff = doc.meta.get("effective_date")
        if isinstance(eff, str):
            doc.meta["effective_date"] = date.fromisoformat(eff)
        docs.append(doc)
    return docs
