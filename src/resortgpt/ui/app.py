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


HERO = """
<div style="padding:28px 32px;border-radius:14px;margin-bottom:18px;
background:linear-gradient(120deg,#0b3d91 0%,#257de0 60%,#00b894 100%);color:white">
  <div style="font-size:34px;font-weight:700;letter-spacing:-0.5px">ResortGPT</div>
  <div style="font-size:17px;opacity:.92;margin-top:4px">
    One AI platform for GRI: revenue forecasting, a cited vacation concierge,
    token health &amp; fraud, and governed MLOps, on one shared data layer.</div>
  <div style="margin-top:14px;font-size:14px;opacity:.9">
    D1 Forecast &amp; Time Machine &nbsp;·&nbsp; D2 RAG Concierge &nbsp;·&nbsp;
    D3 Tokens &amp; Fraud &nbsp;·&nbsp; D4 Platform &amp; quality</div>
</div>
"""


def login_page() -> None:
    st.markdown(HERO, unsafe_allow_html=True)
    st.markdown("#### Sign in as")
    st.caption("Demo sign-in: each role sees different pages and only its own data (configs/rbac.yaml).")
    users = auth.demo_users()
    for row in range(0, len(users), 3):
        cols = st.columns(3)
        for col, spec in zip(cols, users[row : row + 3], strict=False):
            user = auth.make_user(spec)
            with col.container(border=True):
                st.markdown(f"**{user.role_label}**")
                st.caption(ROLE_BLURB.get(user.role, ""))
                if user.role == "member":
                    mid = st.selectbox(
                        "Member",
                        list(DEMO_MEMBERS),
                        index=list(DEMO_MEMBERS).index(user.member_id),
                        format_func=lambda m: DEMO_MEMBERS[m],
                        key="login-member",
                        label_visibility="collapsed",
                    )
                    spec = spec | {"member_id": mid, "name": DEMO_MEMBERS[mid].split(" (")[0]}
                else:
                    st.markdown(f"{spec['name']}")
                if st.button("Sign in", key=f"login-{spec['user_id']}", type="primary", width="stretch"):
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
    user = auth.current_user()
    if user is None:
        st.navigation([st.Page(login_page, title="Sign in", url_path="login")], position="hidden").run()
        return

    with st.sidebar:
        st.markdown("### 🌴 ResortGPT")
        st.markdown(f"**{user.name}**  \n{user.role_label} · {user.scope_label}")
        if st.button("Switch role / sign out", width="stretch"):
            auth.sign_out()
            st.rerun()
        st.divider()
    st.navigation(pages_for(user)).run()


if __name__ == "__main__":
    main()
