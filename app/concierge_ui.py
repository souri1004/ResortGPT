"""Streamlit chat UI for the concierge.

    streamlit run app/concierge_ui.py

The sidebar is a pretend sign-in: pick a demo member so answers can be personalized.
Each answer shows its sources (grounding) and, on demand, the pipeline trace (traceability).
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # works without `pip install -e .`

from resortgpt.concierge.schemas import ChatRequest  # noqa: E402
from resortgpt.concierge.service import ConciergeService  # noqa: E402

st.set_page_config(page_title="GRI Vacation Concierge", page_icon="🌴", layout="wide")

DEMO_MEMBERS = {
    "M1001": "Ava Patel (Silver, new member)",
    "M1002": "Rahul Mehta (Gold, close to Platinum)",
    "M1003": "Sofia Garcia (Platinum)",
    "M1004": "Liam Chen (Gold, blocked by tenure rule)",
    "M1005": "Noah Kim (Silver, already qualifies for Gold)",
}
# The four example questions from the problem statement.
STARTERS = ["Where can I use my tokens in Hawaii?", "Do I qualify for a membership upgrade?",
            "What resorts are available during Thanksgiving?", "Can I exchange my ownership week with a partner brand?"]


@st.cache_resource(show_spinner="Loading the knowledge index...")
def get_service() -> ConciergeService:
    return ConciergeService()


service = get_service()

with st.sidebar:
    st.header("Signed in as (demo)")
    member_id = st.selectbox("Member", list(DEMO_MEMBERS), format_func=lambda m: f"{m} - {DEMO_MEMBERS[m]}")
    if st.session_state.get("member") != member_id:          # switching member starts a fresh conversation
        st.session_state.update(member=member_id, session_id=uuid.uuid4().hex[:10], messages=[])
    if st.button("New conversation"):
        st.session_state.update(session_id=uuid.uuid4().hex[:10], messages=[])
    st.divider()
    st.caption(f"LLM: {service.llm.name}  \nRetrieval: {service.retriever.mode}")

st.title("GRI Vacation Concierge")
st.caption("Answers come only from GRI documents and your account data. Every fact is cited.")


def render(resp: dict) -> None:
    st.markdown(resp["answer"])
    if resp["citations"]:
        with st.expander(f"Sources ({len(resp['citations'])})"):
            for c in resp["citations"]:
                icon = "📄" if c["kind"] == "doc" else "🔧"
                st.markdown(f"**[{c['ref']}] {icon} {c['label']}**")
                st.caption(c["text"][:600])
    st.caption(f"confidence: {resp['confidence']} · grounded: {'yes' if resp['grounded'] else 'no'} · {resp['llm']}")
    if resp.get("trace"):
        with st.expander("How this answer was made"):
            st.table([{"step": t["step"], "ms": t["ms"], "detail": t["detail"]} for t in resp["trace"]])


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render(m["content"])

# suggestion chips: the PS questions on an empty chat, follow-ups after an answer
last = st.session_state.messages[-1]["content"] if st.session_state.messages else None
chips = last["follow_ups"] if isinstance(last, dict) else STARTERS
clicked = None
if chips:
    for col, q in zip(st.columns(len(chips)), chips):
        if col.button(q, key=f"chip-{len(st.session_state.messages)}-{q}"):
            clicked = q

typed = st.chat_input("Ask about tokens, exchanges, availability, your tier...")
if clicked or typed:
    text = clicked or typed
    with st.spinner("Checking GRI documents and your account..."):
        resp = service.run_turn(ChatRequest(message=text, session_id=st.session_state.session_id, member_id=member_id))
    st.session_state.messages += [{"role": "user", "content": text},
                                  {"role": "assistant", "content": resp.model_dump(mode="json")}]
    st.rerun()
