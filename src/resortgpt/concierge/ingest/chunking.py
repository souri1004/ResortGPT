"""Chunking strategies.

`structure` (default): split on headings, keep tables and lists whole, split only long sections
into overlapping windows of paragraphs, and prefix each chunk with its section path.
`fixed`: plain word windows with overlap. Kept only so the ablation can show the difference.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from resortgpt.concierge.ingest.loaders import Document
from resortgpt.concierge.schemas import Chunk

HEADING = re.compile(r"^(#{1,3})\s+(.*)$")


def approx_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3) + 1


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "section"


@dataclass
class Section:
    path: list[str]
    text: str


def split_sections(doc: Document) -> list[Section]:
    sections: list[Section] = []
    stack: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(path=list(stack) or [doc.meta["title"]], text=body))
        buf.clear()

    for line in doc.body.split("\n"):
        m = HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            stack[:] = stack[: level - 1] + [m.group(2).strip()]
        else:
            buf.append(line)
    flush()
    return sections


def _blocks(text: str) -> list[str]:
    """Paragraph blocks; a table or a list is one block so it is never cut in half."""
    blocks, cur, kind = [], [], None
    for line in text.split("\n"):
        k = "table" if line.lstrip().startswith("|") else "list" if re.match(r"\s*([-*]|\d+\.)\s", line) else "text"
        if not line.strip():
            if cur:
                blocks.append("\n".join(cur))
                cur, kind = [], None
            continue
        if cur and k != kind and not (kind == "text" and k == "list"):
            blocks.append("\n".join(cur))
            cur = []
        cur.append(line)
        kind = k
    if cur:
        blocks.append("\n".join(cur))
    return blocks


def _windows(blocks: list[str], max_tokens: int, overlap_ratio: float) -> list[str]:
    out, cur = [], []
    for block in blocks:
        if cur and approx_tokens("\n".join(cur + [block])) > max_tokens:
            out.append("\n\n".join(cur))
            keep, size = [], 0
            for prev in reversed(cur):   # carry the tail of the previous window as overlap
                size += approx_tokens(prev)
                if size > max_tokens * overlap_ratio:
                    break
                keep.insert(0, prev)
            cur = keep
        cur.append(block)
    if cur:
        out.append("\n\n".join(cur))
    return out


def _chunk(doc: Document, path: list[str], text: str, n: int | None) -> Chunk:
    m = doc.meta
    sid = slugify(path[-1]) if len(path) > 1 else "intro"
    return Chunk(
        chunk_id=f"{m['doc_id']}#{sid}" + (f"-{n}" if n else ""),
        doc_id=m["doc_id"],
        doc_family=m["doc_family"],
        title=m["title"],
        section_path=" > ".join([m["title"]] + [p for p in path[1:]][-2:]),
        text=text.strip(),
        doc_type=m["doc_type"],
        version=str(m["version"]),
        effective_date=m.get("effective_date"),
        region=m.get("region"),
        resort_id=m.get("resort_id"),
    )


def chunk_structure(doc: Document, max_tokens: int = 320, overlap_ratio: float = 0.15) -> list[Chunk]:
    chunks: list[Chunk] = []
    for sec in split_sections(doc):
        pieces = _windows(_blocks(sec.text), max_tokens, overlap_ratio)
        for i, piece in enumerate(pieces):
            chunks.append(_chunk(doc, sec.path, piece, i + 1 if len(pieces) > 1 else None))
    return chunks


def chunk_fixed(doc: Document, max_tokens: int = 320, overlap_ratio: float = 0.15) -> list[Chunk]:
    words = re.sub(r"^#+\s.*$", "", doc.body, flags=re.M).split()
    size = max(20, int(max_tokens / 1.3))
    step = max(1, int(size * (1 - overlap_ratio)))
    chunks = []
    for i, start in enumerate(range(0, max(len(words), 1), step)):
        piece = " ".join(words[start:start + size])
        if piece:
            c = _chunk(doc, [doc.meta["title"]], piece, None)
            chunks.append(c.model_copy(update={"chunk_id": f"{doc.meta['doc_id']}#w{i}"}))
        if start + size >= len(words):
            break
    return chunks


def chunk_documents(docs: list[Document], strategy: str = "structure", max_tokens: int = 320,
                    overlap_ratio: float = 0.15) -> list[Chunk]:
    fn = chunk_structure if strategy == "structure" else chunk_fixed
    chunks = [c for d in docs for c in fn(d, max_tokens, overlap_ratio)]
    return mark_superseded(chunks)


def _version_key(c: Chunk) -> tuple[str, str]:
    return (c.effective_date.isoformat() if c.effective_date else "", c.version)


def mark_superseded(chunks: list[Chunk]) -> list[Chunk]:
    """Within a doc family only the newest effective version is live; older ones stay for audit."""
    latest: dict[str, tuple[str, str]] = {}
    for c in chunks:
        if c.doc_family not in latest or _version_key(c) > latest[c.doc_family]:
            latest[c.doc_family] = _version_key(c)
    return [c.model_copy(update={"superseded": _version_key(c) != latest[c.doc_family]}) for c in chunks]
