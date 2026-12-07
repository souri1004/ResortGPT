"""ConciergeService.run_turn: the whole pipeline for one chat message, step by step.

    1. Memory           previous turn (for follow-ups) and stated preferences
    2. Router           which specialist agents are needed (Claude, or keyword rules offline)
    3. Query filters    region / resort / dates ("Thanksgiving" -> Nov 24-28, 2027)
    4. Specialists      run in parallel; each returns sources + checked facts
    5. Decide           answer, or "I don't know" when nothing relevant was found
    6. Synthesize       one Claude call with numbered sources, or the fact-based composer
    7. Output guard     citations, numbers, groundedness; regenerate once; else safe fallback
    8. Save             the turn, for the next follow-up

Every step adds a TraceStep, so the UI can show why an answer was given (traceability).
"""

from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from resortgpt.common.config import Config, load_config
from resortgpt.common.logging import get_logger
from resortgpt.concierge.agents import SPECIALISTS, TurnContext, build_agents, route
from resortgpt.concierge.generate.guardrails import CITE, verify_answer
from resortgpt.concierge.generate.llm import LLM, OfflineLLM, make_llm
from resortgpt.concierge.generate.prompts import load_prompt
from resortgpt.concierge.generate.synthesizer import compose_from_facts, synthesize
from resortgpt.concierge.ingest.indexer import load_index
from resortgpt.concierge.memory import Memory, extract_preferences
from resortgpt.concierge.retrieve.embedders import make_reranker
from resortgpt.concierge.retrieve.query import extract_filters, looks_like_follow_up, merge_with_previous
from resortgpt.concierge.retrieve.retriever import HybridRetriever
from resortgpt.concierge.schemas import AgentResult, ChatRequest, ChatResponse, Citation, Filters, Source, TraceStep
from resortgpt.concierge.tools import Toolbox, UserContext

log = get_logger(__name__)

FOLLOW_UPS = {
    "policy": ["What are the cancellation rules?", "How do exchange fees work?"],
    "availability": ["Which resorts have space over Christmas?", "What is the minimum stay in peak periods?"],
    "tokens": ["How long do my tokens last?", "Can I transfer tokens to family?"],
    "upgrade": ["What do I get as Platinum?", "How do I earn qualifying points?"],
    "recommendation": ["Is there space over Thanksgiving?", "How many tokens would 3 nights cost?"],
}
SMALLTALK = ("Hello! I'm the GRI Vacation Concierge. I can explain Resort Tokens, exchanges, cancellations and tiers, "
             "check your token balance and upgrade progress, look up resort availability, and suggest resorts you'd like.")
OUT_OF_SCOPE = ("I can only help with GRI vacations: Resort Tokens, ownership weeks, exchanges, bookings, tiers and "
                "resorts. For anything else, please use another service.")
I_DONT_KNOW = ("I couldn't find that in GRI's policies, so I won't guess. Member Services can help 24/7 "
               "through the member portal or by phone.")


class Timer:
    def __init__(self):
        self.trace: list[TraceStep] = []
        self._t = time.perf_counter()

    def step(self, name: str, detail: str) -> None:
        t = time.perf_counter()
        self.trace.append(TraceStep(step=name, detail=detail, ms=round((t - self._t) * 1000, 1)))
        self._t = t


class ConciergeService:
    def __init__(self, cfg: Config | None = None, llm: LLM | None = None, today: date | None = None,
                 memory: Memory | None = None, strategy: str | None = None):
        self.cfg = cfg or load_config()
        self.today = today or date.today()
        r = self.cfg.get_in("retrieval", default={})
        reranker = make_reranker(r.get("reranker", "auto"), r.get("rerank_model")) if r.get("mode") == "hybrid_rerank" else None
        self.retriever = HybridRetriever(load_index(self.cfg, strategy), self.cfg, reranker)
        self.tools = Toolbox(self.cfg, self.retriever, self.today)
        self.agents = build_agents(self.tools)
        self.llm = llm or make_llm(self.cfg)
        self.memory = memory or Memory(self.cfg.path("runtime_dir") / "concierge.db")
        prompts = self.cfg.path("prompts_dir")
        self.prompts = {n: load_prompt(prompts, n) for n in ("router", "synthesizer")}
        g = self.cfg.get_in("guardrails", default={})
        self.min_coverage = g.get("min_citation_coverage", 0.7)
        self.min_grounded = g.get("groundedness_threshold", 0.7)
        self.max_regen = g.get("max_regenerations", 1)

    # ================================================================ main entry
    def run_turn(self, req: ChatRequest) -> ChatResponse:
        timer, turn_id = Timer(), uuid.uuid4().hex[:12]
        user = UserContext(member_id=req.member_id)
        message = req.message.strip()

        # 1. memory
        history = self.memory.recent_turns(req.session_id, limit=self.cfg.get_in("memory", "max_turns", default=6))
        previous = history[-1] if history else None
        new_prefs = extract_preferences(message) if req.member_id else []
        if new_prefs:
            self.memory.add_preferences(req.member_id, new_prefs)
        prefs = self.memory.preferences(req.member_id) if req.member_id else []
        timer.step("memory", f"{len(history)} earlier turns, preferences={prefs}")

        # 2. router
        history_text = f"Member: {previous['message']}\nConcierge: {previous['answer'][:400]}" if previous else ""
        intents, question, router = route(message, history_text, self.llm, self.prompts["router"])
        follow_up = previous is not None and looks_like_follow_up(message)
        if follow_up and router == "rules":
            question = f"{previous['question']} {message}"
            if intents in (["policy"], ["out_of_scope"]):
                intents = [i for i in previous["intents"] if i not in ("smalltalk", "out_of_scope")] or intents
        timer.step("router", f"{router}: {intents}" + (" (follow-up)" if follow_up else ""))
        if intents == ["smalltalk"]:
            return self._finish(req, turn_id, timer, SMALLTALK, intents=intents, answered=True,
                                follow_ups=["Can I use my tokens in Hawaii?", "Am I close to the next tier?"])
        if "out_of_scope" in intents and len(intents) == 1:
            return self._finish(req, turn_id, timer, OUT_OF_SCOPE, intents=intents, answered=False)
        intents = [i for i in intents if i not in ("smalltalk", "out_of_scope")]

        # 3. filters
        resorts = list(self.tools.resorts.values())
        if follow_up and previous.get("filters"):     # new words win, the rest is carried over
            filters = merge_with_previous(extract_filters(message, resorts, self.today), Filters(**previous["filters"]))
        else:
            filters = extract_filters(question, resorts, self.today)
        timer.step("filters", filters.model_dump_json(exclude_defaults=True))

        # 4. specialists in parallel (policy always runs: rules ground every answer)
        ctx = TurnContext(question=question, filters=filters, user=user, preferences=prefs)
        names = ["policy"] + [i for i in intents if i in SPECIALISTS]
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            results: list[AgentResult] = list(pool.map(lambda n: self.agents[n].run(ctx), names))
        for res in results:
            timer.step(f"agent:{res.agent}", f"{len(res.sources)} sources, {len(res.facts)} facts"
                       + (f", relevance {res.max_relevance:.2f}" if res.max_relevance is not None else "")
                       + (f", note: {res.clarification}" if res.clarification else ""))

        # 5. decide
        specialist_facts = [f for r in results[1:] for f in r.facts]
        policy_facts = results[0].facts
        if "policy" not in intents and specialist_facts:   # personal question: add one rule only if clearly relevant
            policy_facts = policy_facts[:1] if (results[0].max_relevance or 0) >= 0.5 else []
        facts = specialist_facts + policy_facts
        sources = self._unique_sources(results)
        notes = [r.clarification for r in results if r.clarification]
        if not facts:
            unknown = results[0].data.get("unknown_terms")
            text = (" ".join(notes) if notes else
                    f"I couldn't find anything about \"{', '.join(unknown)}\" in GRI's policies. " + I_DONT_KNOW.split(". ", 1)[1]
                    if unknown else I_DONT_KNOW)
            return self._finish(req, turn_id, timer, text, intents=intents, answered=False, filters=filters,
                                question=question, confidence="low")

        # 6 + 7. synthesize and verify
        first_name = None
        if req.member_id and req.member_id in self.tools.members.index:
            first_name = str(self.tools.members.loc[req.member_id, "first_name"])
        follow_ups = [q for i in intents for q in FOLLOW_UPS.get(i, [])]
        draft, report, used_llm, fallback = self._write_answer(question, first_name, sources, facts, follow_ups, notes, timer)

        answer = draft.answer
        if notes:
            answer += "\n\nNote: " + " ".join(notes)
        cited = {int(n) for n in CITE.findall(answer)}
        citations = [Citation(ref=i, label=s.label, kind=s.kind, chunk_id=s.chunk_id, tool=s.tool, text=s.text)
                     for i, s in enumerate(sources, start=1) if i in cited]
        return self._finish(req, turn_id, timer, answer, intents=intents, answered=True, citations=citations,
                            follow_ups=draft.follow_ups or follow_ups[:3], confidence=draft.confidence,
                            grounded=report.ok, groundedness=report.groundedness, fallback=fallback,
                            llm=self.llm.name if used_llm else "offline", filters=filters, question=question)

    # ================================================================ helpers
    def _write_answer(self, question, first_name, sources, facts, follow_ups, notes, timer):
        member = first_name or "(guest, not signed in)"
        feedback, used_llm = "", False
        if not isinstance(self.llm, OfflineLLM):
            for attempt in range(1 + self.max_regen):
                draft = synthesize(self.llm, self.prompts["synthesizer"], question=question, member=member,
                                   today=self.today.isoformat(), sources=sources, facts=facts, feedback=feedback)
                if draft is None:
                    timer.step("synthesize", "Claude unavailable or declined")
                    break
                used_llm = True
                report = verify_answer(draft.answer, sources, question,
                                       min_coverage=self.min_coverage, min_groundedness=self.min_grounded)
                timer.step(f"guard:attempt{attempt + 1}", "pass" if report.ok else "; ".join(report.issues))
                if report.ok:
                    return draft, report, True, False
                feedback = "; ".join(report.issues)
        draft = compose_from_facts(facts, sources, first_name, follow_ups)
        report = verify_answer(draft.answer, sources, question, min_coverage=self.min_coverage,
                               min_groundedness=self.min_grounded)
        timer.step("synthesize", f"fact-based answer; guard {'pass' if report.ok else '; '.join(report.issues)}")
        return draft, report, False, used_llm

    @staticmethod
    def _unique_sources(results: list[AgentResult]) -> list[Source]:
        seen, out = set(), []
        for r in results[1:] + results[:1]:      # tool evidence first, then policy documents
            for s in r.sources:
                if s.key not in seen:
                    seen.add(s.key)
                    out.append(s)
        return out

    def _finish(self, req: ChatRequest, turn_id: str, timer: Timer, answer: str, *, intents: list[str],
                answered: bool, citations: list[Citation] | None = None, follow_ups: list[str] | None = None,
                confidence: str = "medium", grounded: bool = True, groundedness: float | None = None,
                fallback: bool = False, llm: str = "offline", filters: Filters | None = None,
                question: str | None = None) -> ChatResponse:
        timer.step("done", f"answered={answered}")
        resp = ChatResponse(turn_id=turn_id, answer=answer, citations=citations or [], follow_ups=follow_ups or [],
                            confidence=confidence, intents=intents, grounded=grounded, groundedness=groundedness,
                            answered=answered, fallback_used=fallback, llm=llm, trace=timer.trace)
        self.memory.save_turn(turn_id=turn_id, session_id=req.session_id, member_id=req.member_id,
                              message=req.message, question=question or req.message, answer=answer, intents=intents,
                              filters=json.loads(filters.model_dump_json()) if filters else None)
        log.info("turn %s intents=%s answered=%s grounded=%s", turn_id, intents, answered, grounded)
        return resp
