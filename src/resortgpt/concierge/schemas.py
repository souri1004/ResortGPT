"""Data contracts shared by every concierge layer."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

Intent = Literal["policy", "availability", "tokens", "upgrade", "recommendation", "smalltalk", "out_of_scope"]


# ---------------------------------------------------------------- knowledge base
class Chunk(BaseModel):
    chunk_id: str                      # "resort_token_terms#where-tokens-can-be-used"
    doc_id: str
    doc_family: str
    title: str
    section_path: str                  # "Resort Token Terms > Where tokens can be used"
    text: str
    doc_type: str
    version: str
    effective_date: date | None = None
    region: str | None = None
    resort_id: str | None = None
    superseded: bool = False

    @property
    def embed_text(self) -> str:
        return f"{self.section_path}\n{self.text}"


class RetrievedChunk(BaseModel):
    chunk: Chunk
    relevance: float                   # 0..1, used for the "I don't know" threshold
    fused_score: float = 0.0
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None
    dense_score: float | None = None   # cosine similarity, a second opinion on relevance


class Filters(BaseModel):
    region: str | None = None
    resort_ids: list[str] = Field(default_factory=list)
    start: date | None = None
    end: date | None = None
    date_label: str | None = None
    doc_types: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- evidence
class Source(BaseModel):
    """One piece of evidence an answer may cite: a document chunk or a tool result."""

    key: str                           # chunk_id or "tool:<name>:<arg>"
    kind: Literal["doc", "tool"]
    label: str                         # shown to the user: "Resort Token Terms > Expiry"
    text: str                          # what the LLM sees and what quotes are checked against
    chunk_id: str | None = None
    tool: str | None = None


class Fact(BaseModel):
    """A sentence an agent can stand behind, with the sources that support it."""

    text: str
    source_keys: list[str]


class AgentResult(BaseModel):
    agent: str
    sources: list[Source] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)
    clarification: str | None = None   # question back to the member when we can't proceed
    data: dict[str, Any] = Field(default_factory=dict)
    max_relevance: float | None = None


# ---------------------------------------------------------------- API contract
class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    member_id: str | None = None      # the signed-in member (personalization)


class Citation(BaseModel):
    ref: int
    label: str
    kind: Literal["doc", "tool"]
    chunk_id: str | None = None
    tool: str | None = None
    text: str = ""


class TraceStep(BaseModel):
    step: str
    detail: str
    ms: float = 0.0


class ChatResponse(BaseModel):
    turn_id: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    follow_ups: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"
    intents: list[str] = Field(default_factory=list)
    grounded: bool = True
    groundedness: float | None = None
    answered: bool = True              # False when the concierge declined or asked to clarify
    fallback_used: bool = False
    llm: str = "offline"
    trace: list[TraceStep] = Field(default_factory=list)
