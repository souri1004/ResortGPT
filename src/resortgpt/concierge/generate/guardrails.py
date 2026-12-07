"""Hallucination controls: checks every answer before the member sees it.

1. Citations: every [n] must point to a real source, and most factual sentences must carry one.
2. Numbers: every number in the answer must appear in a source (or in the question).
   This catches the most damaging hallucination in this domain: a wrong fee, date or balance.
3. Groundedness: share of each sentence's words found in the sources it cites.
If a check fails, the service regenerates once with the issues listed, then falls back to the
fact-based answer, which is built only from source sentences.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from resortgpt.concierge.retrieve.embedders import tokenize
from resortgpt.concierge.schemas import Source

CITE = re.compile(r"\[(\d+)\]")
NUMBER = re.compile(r"(?<![\w-])\$?\d[\d,]*(?:\.\d+)?%?")


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _is_factual(sentence: str) -> bool:
    s = sentence.lower()
    if sentence.endswith("?"):
        return False
    return not re.match(r"^(hi|hello|thanks|thank you|happy to help|let me know|you're welcome|sure)\b", s)


def _norm_number(raw: str) -> str:
    return raw.replace("$", "").replace(",", "").rstrip("%").rstrip(".")


def numbers_in(text: str) -> set[str]:
    return {_norm_number(n) for n in NUMBER.findall(text) if _norm_number(n)}


@dataclass
class GuardReport:
    ok: bool
    citation_coverage: float
    groundedness: float
    invalid_refs: list[int] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


def verify_answer(answer: str, sources: list[Source], question: str = "", *,
                  min_coverage: float = 0.7, min_groundedness: float = 0.7) -> GuardReport:
    sentences = [s for s in split_sentences(answer) if _is_factual(s)]
    refs_in_answer = [int(n) for n in CITE.findall(answer)]
    invalid = sorted({n for n in refs_in_answer if n < 1 or n > len(sources)})

    cited = [s for s in sentences if CITE.search(s)]
    coverage = len(cited) / len(sentences) if sentences else 1.0

    # Numbers: allowed if they appear in any source, in the question, or are citation markers.
    allowed = numbers_in(" ".join(s.text for s in sources) + " " + question)
    answer_wo_refs = CITE.sub("", answer)
    unsupported = sorted(n for n in numbers_in(answer_wo_refs) if n not in allowed)

    # Lexical groundedness: how many of each sentence's content words appear in its cited sources.
    scores = []
    for s in sentences:
        refs = [int(n) for n in CITE.findall(s) if 1 <= int(n) <= len(sources)]
        pool = " ".join(sources[r - 1].text + " " + sources[r - 1].label for r in refs) if refs else ""
        words = set(tokenize(CITE.sub("", s)))
        if not words:
            continue
        pool_words = set(tokenize(pool))
        scores.append(len(words & pool_words) / len(words))
    groundedness = sum(scores) / len(scores) if scores else 1.0

    issues = []
    if invalid:
        issues.append(f"citations {invalid} do not match any source")
    if coverage < min_coverage:
        issues.append(f"only {coverage:.0%} of factual sentences have a citation")
    if unsupported:
        issues.append(f"numbers {unsupported} do not appear in the sources")
    if groundedness < min_groundedness:
        issues.append(f"groundedness {groundedness:.2f} is below {min_groundedness}")
    return GuardReport(ok=not issues, citation_coverage=round(coverage, 3), groundedness=round(groundedness, 3),
                       invalid_refs=invalid, unsupported_numbers=unsupported, issues=issues)
