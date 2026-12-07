"""AI Vacation Concierge pages (D2): the member's "My vacation" and the staff concierge.

Reuses the RAG + multi-agent ``ConciergeService`` as is. The member id passed to it always comes
from the signed-in user (or the member a support agent picked), never from the chat text.
"""

from __future__ import annotations

import uuid

import pandas as pd
import streamlit as st

from resortgpt.ui import auth

DEMO_MEMBERS = {
    "M1001": "Ava Patel (Silver, new member)",
    "M1002": "Rahul Mehta (Gold, close to Platinum)",
    "M1003": "Sofia Garcia (Platinum)",
    "M1004": "Liam Chen (Gold, blocked by tenure rule)",
    "M1005": "Noah Kim (Silver, already qualifies for Gold)",
}
MEMBER_STARTERS = [
    "Where can I use my tokens in Hawaii?",
    "Do I qualify for a membership upgrade?",
    "What resorts are available during Thanksgiving?",
    "Can I exchange my ownership week with a partner brand?",
]
POLICY_STARTERS = [
    "When do Resort Tokens expire?",
    "What is the cancellation policy for exchanges?",
    "Which resorts have a kids club?",
    "What resorts are available during Thanksgiving?",
]


@st.cache_resource(show_spinner="Loading the concierge knowledge index...")
def get_service():
    from resortgpt.concierge.service import ConciergeService

    return ConciergeService()


def _service_or_help():
    try:
        return get_service()
    except FileNotFoundError as e:
        st.error(
            "The concierge index is not built yet. Run `.\\scripts\\run.ps1 concierge` "
            f"(or `make concierge`). Details: {e}"
        )
        st.stop()


def _render(resp: dict, show_trace: bool) -> None:
    st.markdown(resp["answer"])
    if resp["citations"]:
        with st.expander(f"Sources ({len(resp['citations'])})"):
            for c in resp["citations"]:
                icon = "📄" if c["kind"] == "doc" else "🔧"
                st.markdown(f"**[{c['ref']}] {icon} {c['label']}**")
                st.caption(c["text"][:600])
    st.caption(f"confidence: {resp['confidence']} · grounded: {'yes' if resp['grounded'] else 'no'}")
    if show_trace and resp.get("trace"):
        with st.expander("How this answer was made (trace)"):
            st.dataframe(
                pd.DataFrame(resp["trace"])[["step", "ms", "detail"]], hide_index=True, width="stretch"
            )


def chat(
    member_id: str | None,
    *,
    key: str,
    show_trace: bool,
    starters: list[str],
    placeholder: str = "Ask about tokens, exchanges, availability, your tier...",
) -> None:
    """A chat box bound to one member (or none, for policy-only questions)."""
    service = _service_or_help()
    state = f"chat:{key}"
    if st.session_state.get(f"{state}:member") != member_id or state not in st.session_state:
        st.session_state[state] = {"session_id": uuid.uuid4().hex[:10], "messages": []}
        st.session_state[f"{state}:member"] = member_id
    conv = st.session_state[state]

    top = st.columns([4, 1])
    top[0].caption(
        f"Answers come only from GRI documents{' and the account data' if member_id else ''}; "
        f"every fact is cited. LLM: {service.llm.name} · retrieval: {service.retriever.mode}"
    )
    if top[1].button("New conversation", key=f"{state}:new", width="stretch"):
        st.session_state[state] = {"session_id": uuid.uuid4().hex[:10], "messages": []}
        st.rerun()

    for m in conv["messages"]:
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m["content"])
            else:
                _render(m["content"], show_trace)

    last = conv["messages"][-1]["content"] if conv["messages"] else None
    chips = (last.get("follow_ups") if isinstance(last, dict) else starters) or []
    clicked = None
    if chips:
        for col, q in zip(st.columns(len(chips)), chips, strict=False):
            if col.button(q, key=f"{state}:chip:{len(conv['messages'])}:{q}", width="stretch"):
                clicked = q

    typed = st.chat_input(placeholder, key=f"{state}:input")
    text = clicked or typed
    if text:
        from resortgpt.concierge.schemas import ChatRequest

        with st.spinner("Checking GRI documents" + (" and the account..." if member_id else "...")):
            resp = service.run_turn(
                ChatRequest(message=text, session_id=conv["session_id"], member_id=member_id)
            )
        conv["messages"] += [
            {"role": "user", "content": text},
            {"role": "assistant", "content": resp.model_dump(mode="json")},
        ]
        st.rerun()


def wallet(member_id: str, masked: bool = False) -> None:
    """Balance, tier and upgrade progress, read through the concierge's own member tools."""
    from resortgpt.concierge.tools import AccessDenied, UserContext

    tools = _service_or_help().tools
    ctx = UserContext(member_id=member_id)
    try:
        prof = tools.get_member_profile(ctx).data
        bal = tools.get_token_balance(ctx).data
        up = tools.check_upgrade_eligibility(ctx).data
    except AccessDenied as e:
        st.warning(str(e))
        return
    home = tools.resorts.get(prof["home_resort_id"], {}).get("name", prof["home_resort_id"])
    who = f"{prof['first_name']} {prof['last_name']}"
    email = auth.mask(prof["email"], 11) if masked else prof["email"]
    st.caption(
        f"{who} · {member_id} · {email} · member since {prof['join_date']} · home resort {home}, "
        f"week {prof['ownership_week']} ({prof['ownership_season']} season)"
    )

    k = st.columns(3)
    k[0].metric(
        "Resort Tokens",
        f"{bal['balance']:,} RT",
        f"{bal['expiring_90d']:,} RT expire within 90 days" if bal["expiring_90d"] else "none expiring soon",
        delta_color="inverse" if bal["expiring_90d"] else "off",
        border=True,
    )
    k[1].metric("Tier", up["current"], border=True)
    with k[2].container(border=True):
        if up.get("top_tier"):
            st.markdown("**Top tier reached**")
            st.caption("Platinum is the highest tier.")
        else:
            share = min(up["points"] / up["points_needed"], 1.0) if up["points_needed"] else 1.0
            st.markdown(f"**Progress to {up['next']}**")
            st.progress(
                share,
                text=f"{up['points']:,} / {up['points_needed']:,} points "
                f"(or {up['nights']}/{up['nights_needed']} nights)",
            )
            if up["eligible"]:
                st.caption("Eligible for an upgrade now.")
            elif up["activity_ok"] and not up["tenure_ok"]:
                st.caption(f"Activity met; tenure rule met on {up['tenure_date']}.")
            else:
                st.caption(f"{up['points_gap']:,} points or {up['nights_gap']} nights to go.")


def my_vacation_page() -> None:
    user = auth.require("concierge:chat:self")
    st.title("My membership")
    st.caption(f"{user.name} / Member {user.member_id}")
    account, concierge = st.tabs(["Wallet and tier", "Vacation concierge"])
    with account:
        wallet(user.member_id)
    with concierge:
        chat(user.member_id, key="member", show_trace=False, starters=MEMBER_STARTERS)


def concierge_page() -> None:
    user = auth.require("concierge")
    st.title("Vacation Concierge")
    trace = user.can("concierge:trace")
    if user.can("concierge:chat:any"):
        member = st.sidebar.selectbox(
            "Helping member", list(DEMO_MEMBERS), format_func=lambda m: f"{m} - {DEMO_MEMBERS[m]}"
        )
        st.caption(
            "Answering on behalf of a member. Their account is used for personal answers; "
            "contact details are masked."
        )
        with st.expander("Member account", expanded=True):
            wallet(member, masked=user.masked)
        chat(member, key="support", show_trace=trace, starters=MEMBER_STARTERS)
    elif user.can("concierge:chat:test"):
        opts = ["(none: policy questions only)"] + list(DEMO_MEMBERS)
        member = st.sidebar.selectbox(
            "Test as member",
            opts,
            format_func=lambda m: m if m not in DEMO_MEMBERS else f"{m} - {DEMO_MEMBERS[m]}",
        )
        member = member if member in DEMO_MEMBERS else None
        st.caption("Test mode: try questions as any demo member and inspect every pipeline step.")
        chat(member, key="test", show_trace=trace, starters=MEMBER_STARTERS if member else POLICY_STARTERS)
    else:
        st.caption(
            "Policy questions only (resorts, tokens, exchanges, cancellations). Staff accounts are "
            "not members, so personal balances and tiers are not available here."
        )
        chat(
            None,
            key="policy",
            show_trace=trace,
            starters=POLICY_STARTERS,
            placeholder="Ask about a GRI policy or resort...",
        )
