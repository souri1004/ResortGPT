"""ResortGPT: one app for every role.

    streamlit run src/resortgpt/ui/app.py        (or .\\scripts\\run.ps1 ui / make ui)

Sign in as a demo user (one per role). The role decides which pages appear (configs/rbac.yaml);
the scope decides which resorts or which member account each page shows.
"""

from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run` only puts this folder on the path; make the resortgpt package importable even
# when it is not pip-installed in the interpreter running Streamlit.
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import streamlit as st  # noqa: E402

from resortgpt.ui import auth  # noqa: E402
from resortgpt.ui.views.concierge import DEMO_MEMBERS  # noqa: E402

ROLE_BLURB = {
    "member": "Owner / loyalty member: own balance, tier and the vacation concierge.",
    "support_agent": "Member services: chats on behalf of any member, sees the answer trace.",
    "resort_manager": "Runs 3 Hawaii resorts: forecast, actions and Time Machine for those only.",
    "regional_director": "Oversees Europe: every resort in the region.",
    "fraud_analyst": "Risk team: token economy and the fraud case queue with reason codes.",
    "finance_exec": "Company-wide revenue, token liability with what-if, fraud totals, platform cost.",
    "ml_admin": "AI platform: model accuracy, RAG evaluation, MLflow, concierge test mode.",
}


def login_page() -> None:
    st.html("""
    <header class="resort-cover">
      <p>Global Resorts International</p>
      <h1>ResortGPT</h1>
      <div>Resort operations &amp; vacation concierge</div>
    </header>
    """)
    users = auth.demo_users()
    with st.container(border=True):
        st.subheader("Open your workspace")
        left, right = st.columns([3, 2])
        spec = left.selectbox("Demo role", users,
                              format_func=lambda row: auth.make_user(row).role_label)
        user = auth.make_user(spec)
        if user.role == "member":
            mid = right.selectbox("Member", list(DEMO_MEMBERS),
                                  index=list(DEMO_MEMBERS).index(user.member_id),
                                  format_func=DEMO_MEMBERS.get)
            spec = spec | {"member_id": mid, "name": DEMO_MEMBERS[mid].split(" (")[0]}
        else:
            right.text_input("Demo account", value=user.name, disabled=True)
        st.caption(ROLE_BLURB[user.role])
        if st.button("Enter workspace", icon=":material/arrow_forward:", type="primary"):
            auth.sign_in(auth.make_user(spec))
            st.rerun()


def pages_for(user: auth.User) -> list:
    from resortgpt.ui.time_machine_page import time_machine_page
    from resortgpt.ui.views.concierge import concierge_page, my_vacation_page
    from resortgpt.ui.views.forecast import forecast_page
    from resortgpt.ui.views.overview import overview_page
    from resortgpt.ui.views.platform import platform_page
    from resortgpt.ui.views.tokens import fraud_page, token_page

    candidates = [
        ("concierge:chat:self", my_vacation_page, "My vacation", "my-vacation", ":material/beach_access:"),
        ("overview", overview_page, "Overview", "overview", ":material/dashboard:"),
        ("forecast", forecast_page, "Revenue forecast", "forecast", ":material/trending_up:"),
        ("timemachine", time_machine_page, "Time Machine", "time-machine", ":material/history:"),
        ("tokens", token_page, "Token economy", "tokens", ":material/toll:"),
        ("fraud", fraud_page, "Fraud center", "fraud", ":material/gpp_maybe:"),
        ("concierge:chat:any", concierge_page, "Concierge", "concierge", ":material/support_agent:"),
        ("concierge:chat:policy", concierge_page, "Concierge", "concierge", ":material/chat:"),
        ("concierge:chat:test", concierge_page, "Concierge", "concierge", ":material/chat:"),
        ("platform", platform_page, "Platform & quality", "platform", ":material/monitoring:"),
    ]
    pages, seen = [], set()
    for perm, fn, title, url, icon in candidates:
        if user.can(perm) and url not in seen:
            seen.add(url)
            pages.append(st.Page(fn, title=title, url_path=url, icon=icon, default=not pages))
    return pages


def main() -> None:
    st.set_page_config(page_title="ResortGPT", page_icon="🌴", layout="wide")
    st.html("""
    <style>
    .resort-cover {background:linear-gradient(108deg,#103e43 0%,#145658 65%,#307875);
      color:#fff;padding:clamp(24px,5vw,66px);border-radius:20px;margin:0 0 1rem;}
    .resort-cover p {margin:0 0 16px;letter-spacing:.14em;text-transform:uppercase;
      font-size:.76rem;font-weight:650;color:#bfe6dd;}
    .resort-cover h1 {color:white;font-family:Georgia,serif;font-weight:500;
      font-size:clamp(2.6rem,6vw,5rem);letter-spacing:-.055em;line-height:1.05;padding:0;}
    .resort-cover div {color:#dbefeb;margin-top:12px;font-size:1.08rem;}
    [data-testid="stMetric"] {border-top:3px solid #278477;background:#fff;}
    [data-testid="stSidebar"] {border-right:1px solid #d0dfdc;}
    </style>
    """)
    user = auth.current_user()
    if user is None:
        st.navigation([st.Page(login_page, title="Sign in", url_path="login")], position="hidden").run()
        return

    with st.sidebar:
        st.title("ResortGPT")
        st.markdown(f"**{user.name}**  \n{user.role_label} · {user.scope_label}")
        if st.button("Switch role / sign out", width="stretch"):
            auth.sign_out()
            st.rerun()
        st.divider()
    st.navigation(pages_for(user)).run()


if __name__ == "__main__":
    main()
