"""Multi-agent workflow: a router plus specialist agents.

    message -> Router -> [PolicyAgent, AvailabilityAgent, TokensAgent, UpgradeAgent, RecommendationAgent]
                         (run in parallel)  -> evidence (sources + facts) -> one synthesizer call

Design choice: specialists GATHER EVIDENCE with plain code and tools; only the synthesizer writes
prose. That keeps one LLM call per turn (cheap, fast), makes each agent unit-testable, and means
every number in an answer comes from a tool or a document, never from the model's memory.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from resortgpt.common.calendar import is_peak
from resortgpt.concierge.generate.guardrails import split_sentences
from resortgpt.concierge.generate.llm import LLM
from resortgpt.concierge.generate.prompts import Prompt
from resortgpt.concierge.retrieve.embedders import Reranker, tokenize
from resortgpt.concierge.schemas import AgentResult, Chunk, Fact, Filters, Intent, RetrievedChunk, Source
from resortgpt.concierge.tools import AccessDenied, Toolbox, UserContext, pct

SPECIALISTS: tuple[Intent, ...] = ("availability", "tokens", "upgrade", "recommendation")


# ======================================================================== router
class RouteDecision(BaseModel):
    intents: list[Intent] = Field(description="Every intent the message needs.")
    standalone_question: str = Field(description="The message rewritten so it makes sense on its own.")


RULES: list[tuple[Intent, re.Pattern]] = [
    ("smalltalk", re.compile(r"^\s*(hi|hello|hey|thanks|thank you|good (morning|evening)|what can you do|who are you)\b", re.I)),
    ("availability", re.compile(r"availab|any (space|rooms?)|open(ings)?\b|sold out|vacanc|can i (get|book) (a )?(room|stay)|is there (space|room)", re.I)),
    ("tokens", re.compile(r"(my|our) (token|rt)s? (balance|account)|how many tokens|token balance|my balance|(my|our) tokens? .*expir|expir.* my tokens", re.I)),
    ("upgrade", re.compile(r"upgrad|next tier|eligib|(do|can|will) i (qualify|reach)|move up|close to (gold|platinum)", re.I)),
    ("recommendation", re.compile(r"recommend|suggest|where should|which resort|best (resort|place)|ideas for|plan (a|my) (trip|vacation)|good for", re.I)),
]
DOMAIN = re.compile(r"token|\brt\b|resort|exchang|cancel|refund|fee|ownership|owner|week|booking|book\b|member|tier|"
                    r"points|partner|transfer|maintenance|stay|night|holiday|peak|vacation|gri|deposit|loyalty|"
                    r"silver|gold|platinum|status|spa\b|ski|beach|"
                    r"thanksgiving|christmas|spring break|hawaii|maui|europe|asia|caribbean|mexico|check.?in|surcharge", re.I)


def route_rules(message: str) -> list[Intent]:
    intents: list[Intent] = [name for name, pattern in RULES if pattern.search(message)]
    if "smalltalk" in intents and DOMAIN.search(message):
        intents.remove("smalltalk")
    if not intents:
        intents = ["policy"] if DOMAIN.search(message) else ["out_of_scope"]
    return intents


def route(message: str, history: str, llm: LLM, prompt: Prompt) -> tuple[list[Intent], str, str]:
    """Returns (intents, standalone question, which router decided)."""
    decision = llm.structured(prompt.system, prompt.render(message=message, history=history or "(none)"),
                              RouteDecision, max_tokens=800)
    if decision and decision.intents:
        return list(dict.fromkeys(decision.intents)), decision.standalone_question or message, "llm"
    return route_rules(message), message, "rules"


# ======================================================================== shared helpers
@dataclass
class TurnContext:
    question: str                       # standalone question used for search
    filters: Filters
    user: UserContext
    preferences: list[str] = field(default_factory=list)


def doc_source(r: RetrievedChunk) -> Source:
    return Source(key=r.chunk.chunk_id, kind="doc", label=r.chunk.section_path, text=r.chunk.text,
                  chunk_id=r.chunk.chunk_id)


def _units(text: str) -> list[str]:
    """Sentences, list items and table rows ("Gold: 25,000 qualifying points ...") of a chunk."""
    units, header = [], None
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            if header is None:
                header = cells
                continue
            pairs = [f"{h.lower()} {c}" for h, c in zip(header[1:], cells[1:])]
            units.append(f"{cells[0]}: " + "; ".join(pairs))
            continue
        header = None
        s = re.sub(r"^([-*]|\d+\.)\s+", "", s)
        units.extend(split_sentences(s))
    return [u for u in units if len(u.split()) >= 3]


def best_sentences(question: str, chunks: list[Chunk], reranker: Reranker | None, n: int = 4) -> list[tuple[str, str]]:
    """Pick the n sentences (across the top chunks) that best answer the question.

    With the cross-encoder we score each sentence against the question (sentence-level rerank);
    without it we fall back to counting shared words. Returns (sentence, chunk_id), in reading order.
    """
    units = [(u, c.chunk_id, ci, ui) for ci, c in enumerate(chunks) for ui, u in enumerate(_units(c.text))]
    if not units:
        return []
    if reranker is not None:
        scores = reranker.score(question, [u[0] for u in units])
    else:
        q = set(tokenize(question))
        scores = [len(q & set(tokenize(u[0]))) for u in units]
    top = sorted(range(len(units)), key=lambda i: -scores[i])[:n]
    top = [i for i in top if scores[i] >= 0.3 * scores[top[0]]] or top[:1]   # drop weak extras
    return [(units[i][0], units[i][1]) for i in sorted(top, key=lambda i: (units[i][2], units[i][3]))]


def _denied(agent: str, exc: AccessDenied) -> AgentResult:
    return AgentResult(agent=agent, clarification=str(exc))


# ======================================================================== specialists
class PolicyAgent:
    """Answers rule questions from the knowledge base (hybrid search + rerank + I-don't-know gate)."""

    name = "policy"

    def __init__(self, tools: Toolbox, max_chunks: int = 3):
        self.tools, self.max_chunks = tools, max_chunks

    def run(self, ctx: TurnContext) -> AgentResult:
        retriever = self.tools.retriever
        results = self.tools.search_policies(ctx.user, ctx.question, ctx.filters)
        top = max((r.relevance for r in results), default=0.0)

        # Gate 1: the best passage must pass the relevance threshold.
        if not retriever.is_answerable(results):
            return AgentResult(agent=self.name, max_relevance=top, data={"no_answer": True})

        # Gate 2: a key word the knowledge base has never seen ("llamas", "casino") is a warning sign.
        # Paraphrases ("daughter" for family member) still match strongly, so we only decline when the
        # question, with resort names removed, no longer matches anything strongly.
        vocab = retriever.index.bm25.idf
        unknown = [w for w in tokenize(ctx.question) if w.isalpha() and len(w) > 3 and w not in vocab]
        if unknown:
            probe = self.tools.search_policies(ctx.user, self._without_names(ctx.question), Filters())
            if not retriever.is_strong(probe):
                return AgentResult(agent=self.name, max_relevance=top, data={"no_answer": True, "unknown_terms": unknown})

        keep = [r for r in results if r.relevance >= retriever.min_relevance][: self.max_chunks] or results[:1]
        facts = [Fact(text=sentence, source_keys=[chunk_id])
                 for sentence, chunk_id in best_sentences(ctx.question, [r.chunk for r in keep], retriever.reranker)]
        return AgentResult(agent=self.name, sources=[doc_source(r) for r in keep], facts=facts, max_relevance=top,
                           data={"retrieved": [r.model_dump(include={"relevance", "bm25_rank", "dense_rank", "rerank_score"})
                                               | {"chunk_id": r.chunk.chunk_id} for r in results]})

    def _without_names(self, question: str) -> str:
        out = question
        for r in self.tools.resorts.values():
            for name in (r["name"], r["name"].replace(" Resort", "").replace(" Lodge", ""), r["area"]):
                out = re.sub(r"\b" + re.escape(name) + r"\b", " ", out, flags=re.I)
        return out


class AvailabilityAgent:
    """Forecast-based availability for the resorts and dates in the question (D1 forecast stub)."""

    name = "availability"

    def __init__(self, tools: Toolbox):
        self.tools = tools

    def run(self, ctx: TurnContext) -> AgentResult:
        f = ctx.filters
        try:
            resorts = self.tools.list_resorts(ctx.user, f.region, f.resort_ids)
            ids = [r["resort_id"] for r in resorts]
            out = self.tools.get_availability(ctx.user, ids, f.start, f.end, f.date_label)
        except AccessDenied as exc:
            return _denied(self.name, exc)
        rows, key = out.data["rows"], out.source.key
        if not rows:
            return AgentResult(agent=self.name, clarification="I don't have a forecast for those dates yet.")
        named = rows if (f.resort_ids or f.region) else rows[:3]
        facts = [Fact(text=f"Expected occupancy for {out.data['label']}", source_keys=[key])]
        for r in named[:5]:
            state = "likely has space" if r["has_space"] else "likely full or nearly full"
            facts.append(Fact(text=f"{r['name']}: about {pct(r['occ_p50'])} full, {state}", source_keys=[key]))
        open_ones = [r["name"] for r in rows if r["has_space"]]
        if f.resort_ids and not any(r["has_space"] for r in named):
            alt = self.tools.get_availability(ctx.user, [r["resort_id"] for r in self.tools.list_resorts(ctx.user, f.region)],
                                              f.start, f.end, f.date_label)
            alt.source.label += ", other resorts in the region"
            alt_open = [r["name"] for r in alt.data["rows"] if r["has_space"] and r["resort_id"] not in f.resort_ids]
            if alt_open:
                facts.append(Fact(text=f"Nearby options that likely have space: {', '.join(alt_open[:3])}",
                                  source_keys=[alt.source.key]))
                return AgentResult(agent=self.name, sources=[out.source, alt.source], facts=facts + [self._disclaimer(key)],
                                   data=out.data | {"alternatives": alt_open})
        if not f.resort_ids and not open_ones:
            facts.append(Fact(text="None of these resorts is forecast to have much space for those dates", source_keys=[key]))
        return AgentResult(agent=self.name, sources=[out.source], facts=facts + [self._disclaimer(key)], data=out.data)

    @staticmethod
    def _disclaimer(key: str) -> Fact:
        return Fact(text="These are forecasts, not a booking guarantee", source_keys=[key])


class TokensAgent:
    name = "tokens"

    def __init__(self, tools: Toolbox):
        self.tools = tools

    def run(self, ctx: TurnContext) -> AgentResult:
        try:
            out = self.tools.get_token_balance(ctx.user)
        except AccessDenied as exc:
            return _denied(self.name, exc)
        d, key = out.data, out.source.key
        facts = [Fact(text=f"Your Resort Token balance is {d['balance']:,} RT", source_keys=[key])]
        if d["expiring_90d"]:
            facts.append(Fact(text=f"{d['expiring_90d']:,} RT expire in the next 90 days, so plan to use those first",
                              source_keys=[key]))
        return AgentResult(agent=self.name, sources=[out.source], facts=facts, data=d)


class UpgradeAgent:
    name = "upgrade"

    def __init__(self, tools: Toolbox):
        self.tools = tools

    def run(self, ctx: TurnContext) -> AgentResult:
        try:
            out = self.tools.check_upgrade_eligibility(ctx.user)
        except AccessDenied as exc:
            return _denied(self.name, exc)
        d, key = out.data, out.source.key
        if d.get("top_tier"):
            facts = [Fact(text=f"You are already {d['current']}, the highest tier", source_keys=[key])]
        elif d["eligible"]:
            facts = [Fact(text=f"You already meet the {d['next']} requirements, so the upgrade happens automatically",
                          source_keys=[key])]
        else:
            facts = [Fact(text=f"You are {d['current']} today; {d['next']} needs {d['points_needed']:,} qualifying points "
                               f"or {d['nights_needed']} qualifying nights in 12 months", source_keys=[key])]
            if not d["activity_ok"]:
                facts.append(Fact(text=f"You have {d['points']:,} points and {d['nights']} nights, so you are "
                                       f"{d['points_gap']:,} points or {d['nights_gap']} nights short", source_keys=[key]))
            if not d["tenure_ok"]:
                facts.append(Fact(text=f"{d['next']} also needs 2 years of membership, which you reach on {d['tenure_date']}",
                                  source_keys=[key]))
        return AgentResult(agent=self.name, sources=[out.source], facts=facts, data=d)


class RecommendationAgent:
    """Personalized picks: member preferences + remembered preferences + words in the question,
    then availability for the dates and what the member can afford in tokens."""

    name = "recommendation"

    def __init__(self, tools: Toolbox):
        self.tools = tools

    def run(self, ctx: TurnContext) -> AgentResult:
        f, user = ctx.filters, ctx.user
        prefs, balance, sources = set(ctx.preferences), None, []
        try:
            profile = self.tools.get_member_profile(user)
            prefs |= set(profile.data["preferences"])
            balance = int(profile.data["token_balance"])
            sources.append(profile.source)
        except AccessDenied:
            pass                                    # not signed in: recommend without personal data
        all_tags = {t for r in self.tools.resorts.values() for t in r["tags"]}
        prefs |= {t for t in all_tags if re.search(rf"\b{re.escape(t)}", ctx.question, re.I)}
        try:
            candidates = self.tools.list_resorts(user, f.region, f.resort_ids)
            avail = self.tools.get_availability(user, [r["resort_id"] for r in candidates], f.start, f.end, f.date_label)
        except AccessDenied as exc:
            return _denied(self.name, exc)
        sources.append(avail.source)
        occ = {r["resort_id"]: r for r in avail.data["rows"]}
        nights = 3 if f.start and is_peak(f.start) else 2

        def score(r: dict) -> float:
            s = 2.0 * len(prefs & set(r["tags"]))
            s += 1.5 if occ.get(r["resort_id"], {}).get("has_space") else -2.0
            if balance is not None and r["tokens_per_night"] * nights > balance:
                s -= 1.0
            return s

        picks = sorted(candidates, key=score, reverse=True)[:3]
        resort_sources = {}
        for r in picks:
            hits = self.tools.search_policies(user, f"{r['name']} overview amenities", Filters(resort_ids=[r["resort_id"]]))
            if hits:
                resort_sources[r["resort_id"]] = doc_source(hits[0])
        sources += list(resort_sources.values())
        facts = []
        for r in picks:
            keys = ([sources[0].key] if balance is not None else []) + [avail.source.key] \
                + ([resort_sources[r["resort_id"]].key] if r["resort_id"] in resort_sources else [])
            match = sorted(prefs & set(r["tags"]))
            o = occ.get(r["resort_id"])
            text = f"{r['name']} in {r['area']}" + (f" matches what you like ({', '.join(match)})" if match else "")
            if o:
                text += f" and is expected to be about {pct(o['occ_p50'])} full for {avail.data['label']}"
            facts.append(Fact(text=text, source_keys=keys))
        if balance is not None:
            facts.append(Fact(text=f"Your balance of {balance:,} RT is what these suggestions were checked against",
                              source_keys=[sources[0].key]))
        return AgentResult(agent=self.name, sources=sources, facts=facts,
                           data={"preferences": sorted(prefs), "picks": [r["resort_id"] for r in picks]})


def build_agents(tools: Toolbox) -> dict[str, object]:
    return {"policy": PolicyAgent(tools), "availability": AvailabilityAgent(tools), "tokens": TokensAgent(tools),
            "upgrade": UpgradeAgent(tools), "recommendation": RecommendationAgent(tools)}
