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

def login_page() -> None:
    st.html("""
    <div class="gri-mast"><b>GRI</b><span>Global Resorts International</span></div>
    """)
    with st.container(key="access_panel", border=True):
        st.title("Account access")
        area = st.segmented_control("Workspace", ["Member services", "Staff operations"],
                                    default="Member services", label_visibility="collapsed")
        accounts = auth.demo_users()
        if area != "Staff operations":
            st.subheader("Member portal")
            st.write("View your token wallet, track your tier and ask about your next stay.")
            spec = next(row for row in accounts if row["role"] == "member")
            member = st.selectbox("Member account", list(DEMO_MEMBERS), index=list(DEMO_MEMBERS).index(spec["member_id"]),
                                  format_func=lambda mid: DEMO_MEMBERS[mid].split(" (")[0])
            spec = spec | {"member_id": member, "name": DEMO_MEMBERS[member].split(" (")[0]}
        else:
            st.subheader("Operations workspace")
            st.write("Open the portfolio, member services or risk tools assigned to your role.")
            spec = st.selectbox("Staff account", [row for row in accounts if row["role"] != "member"],
                                format_func=lambda row: f"{row['name']}  /  {auth.make_user(row).role_label}")
        if st.button("Open workspace", icon=":material/arrow_forward:", type="primary"):
            auth.sign_in(auth.make_user(spec))
            st.rerun()
        st.caption("Demo accounts use simulated resort and member data.")


def page_specs() -> list:
    from resortgpt.ui.time_machine_page import time_machine_page
    from resortgpt.ui.views.concierge import concierge_page, my_vacation_page
    from resortgpt.ui.views.forecast import forecast_page
    from resortgpt.ui.views.overview import overview_page
    from resortgpt.ui.views.architecture import architecture_page
    from resortgpt.ui.views.platform import platform_page
    from resortgpt.ui.views.tokens import fraud_page, token_page

    return [
        ("concierge:chat:self", my_vacation_page, "My membership", "my-vacation", ":material/beach_access:"),
        ("overview", overview_page, "Portfolio overview", "overview", ":material/dashboard:"),
        ("forecast", forecast_page, "Revenue forecast", "forecast", ":material/trending_up:"),
        ("timemachine", time_machine_page, "Historical planning", "time-machine", ":material/history:"),
        ("tokens", token_page, "Token economy", "tokens", ":material/toll:"),
        ("fraud", fraud_page, "Fraud investigations", "fraud", ":material/gpp_maybe:"),
        ("concierge:chat:any", concierge_page, "Concierge", "concierge", ":material/support_agent:"),
        ("concierge:chat:policy", concierge_page, "Concierge", "concierge", ":material/chat:"),
        ("concierge:chat:test", concierge_page, "Concierge", "concierge", ":material/chat:"),
        ("platform:read", architecture_page, "Platform architecture", "architecture", ":material/account_tree:"),
        ("platform", platform_page, "Platform & quality", "platform", ":material/monitoring:"),
    ]


def pages_for(user: auth.User) -> dict:
    sections = {
        "my-vacation": "Membership", "concierge": "Member services",
        "overview": "Resort operations", "forecast": "Resort operations",
        "time-machine": "Resort operations", "tokens": "Finance and risk",
        "fraud": "Finance and risk", "architecture": "Platform", "platform": "Platform",
    }
    groups, seen = {}, set()
    # Start each role on the screen it uses most.
    landing = {"fraud_analyst": "fraud", "ml_admin": "platform"}.get(user.role)
    specs = sorted(page_specs(), key=lambda row: row[3] != landing)
    for perm, fn, title, url, icon in specs:
        allowed = perm in user.permissions if url == "architecture" else user.can(perm)
        if allowed and url not in seen:
            page = st.Page(fn, title=title, url_path=url, icon=icon, default=not seen)
            groups.setdefault(sections[url], []).append(page)
            seen.add(url)
    return groups


def main() -> None:
    st.set_page_config(page_title="GRI | Resort services", page_icon=":material/apartment:", layout="wide")
    st.html("""
    <style>
    :root {--gri-ink:#153f3a;--gri-line:#d8e2dd;}
    .gri-mast {display:flex;align-items:center;gap:1.2rem;color:var(--gri-ink);
      padding:.75rem 0 1.5rem;border-bottom:1px solid var(--gri-line);margin-bottom:1.2rem;}
    .gri-mast b,.gri-side b {font:600 2.6rem Georgia,serif;letter-spacing:-.08em;}
    .gri-mast span {font-size:.92rem;letter-spacing:.06em;border-left:1px solid #a9beb5;padding-left:1.2rem;}
    .gri-side {display:flex;align-items:center;gap:.9rem;border-bottom:1px solid var(--gri-line);
      padding:0 0 1rem;margin-bottom:.5rem;color:var(--gri-ink);}
    .gri-side span {max-width:10rem;font-size:.85rem;font-weight:600;line-height:1.35;}
    .st-key-access_panel {max-width:44rem;background:white;margin:auto;padding:clamp(1.1rem,3vw,2.2rem);
      border-top:4px solid #246958!important;box-shadow:0 14px 50px #173e3010;}
    [data-testid="stMainBlockContainer"] {max-width:1510px;padding-top:3.6rem;}
    [data-testid="stMetric"] {background:white;border-top:3px solid #287767;border-radius:10px;}
    [data-testid="stSidebar"] {border-right:1px solid var(--gri-line);}
    h1 {letter-spacing:-.035em;} [data-testid="stDataFrame"] {background:white;}
    </style>
    """)
    user = auth.current_user()
    if user is None:
        st.navigation([st.Page(login_page, title="Account access", default=True)], position="hidden").run()
        return
    groups = pages_for(user)
    nav = st.navigation(groups, position="hidden")
    with st.sidebar:
        st.html('<div class="gri-side"><b>GRI</b><span>Global Resorts International</span></div>')
        for section, entries in groups.items():
            st.caption(section.upper())
            for page in entries:
                st.page_link(page, label=page.title, icon=page.icon)
        st.divider()
        st.markdown(f"**{user.name}**")
        st.caption(f"{user.role_label} / {user.scope_label}")
        st.button("Sign out", on_click=auth.sign_out, icon=":material/logout:")
    nav.run()


if __name__ == "__main__":
    main()
