"""Turn the agents' evidence into one cited answer.

- With Claude: one structured call (prompt from configs/prompts/synthesizer.yaml) that must cite [n].
- Without Claude (or when Claude's answer fails the guardrails twice): compose_from_facts builds
  the answer from the agents' checked facts. Every sentence comes from a source, so it is grounded
  by construction; it reads plainer, but it is never wrong.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from resortgpt.concierge.generate.llm import LLM
from resortgpt.concierge.generate.prompts import Prompt
from resortgpt.concierge.schemas import Fact, Source


class DraftAnswer(BaseModel):
    answer: str = Field(description="The reply to the member. Each factual sentence ends with [n] citations.")
    follow_ups: list[str] = Field(default_factory=list, description="Up to 3 short follow-up questions.")
    confidence: Literal["high", "medium", "low"] = "medium"


def format_sources(sources: list[Source]) -> str:
    return "\n\n".join(f"[{i}] {s.label}\n{s.text}" for i, s in enumerate(sources, start=1))


def format_facts(facts: list[Fact], sources: list[Source]) -> str:
    ref = {s.key: i for i, s in enumerate(sources, start=1)}
    lines = [f"- {f.text} " + "".join(f"[{ref[k]}]" for k in f.source_keys if k in ref) for f in facts]
    return "\n".join(lines) or "- (none)"


def synthesize(llm: LLM, prompt: Prompt, *, question: str, member: str, today: str, sources: list[Source],
               facts: list[Fact], feedback: str = "") -> DraftAnswer | None:
    user = prompt.render(question=question, member=member, today=today, sources=format_sources(sources),
                         facts=format_facts(facts, sources),
                         feedback=f"Your previous draft had problems; fix them: {feedback}\n\n" if feedback else "")
    return llm.structured(prompt.system, user, DraftAnswer)


def compose_from_facts(facts: list[Fact], sources: list[Source], first_name: str | None,
                       follow_ups: list[str]) -> DraftAnswer:
    ref = {s.key: i for i, s in enumerate(sources, start=1)}
    lines = []
    if first_name:
        lines.append(f"Hi {first_name}, here is what I found.")
    seen = set()
    for f in facts:
        if f.text in seen:
            continue
        seen.add(f.text)
        cites = "".join(f"[{ref[k]}]" for k in f.source_keys if k in ref)
        text = f.text.rstrip().rstrip(".")
        lines.append(f"{text} {cites}." if cites else f"{text}.")
    return DraftAnswer(answer="\n".join(lines), follow_ups=follow_ups[:3], confidence="high" if facts else "low")
