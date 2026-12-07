"""Demo sign-in and role-based access for the Streamlit app.

The role (from ``configs/rbac.yaml``) decides which pages and features a user gets; the scope
decides which rows: a resort manager sees only their resorts, a regional director only their
region, a member only their own account. Checks live here so every page uses the same rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import streamlit as st

from resortgpt.common.config import load_yaml, project_root


@dataclass(frozen=True)
class User:
    user_id: str
    name: str
    role: str
    role_label: str
    permissions: frozenset[str]
    resorts: tuple[str, ...] = ()
    regions: tuple[str, ...] = ()
    member_id: str | None = None
    masked: bool = False
    scope: str | None = None
    extra: dict = field(default_factory=dict, compare=False, hash=False)

    def can(self, permission: str) -> bool:
        """True if the user holds the permission or a narrower form of it (``a:b`` covers ``a:b:c``)."""
        return any(p == permission or p.startswith(permission + ":") for p in self.permissions)

    def scope_resorts(self, resorts: pd.DataFrame) -> pd.DataFrame:
        """The resort rows (resort_id, region, ...) this user may see."""
        if self.scope == "resorts":
            return resorts[resorts["resort_id"].isin(self.resorts)]
        if self.scope == "regions":
            return resorts[resorts["region"].isin(self.regions)]
        return resorts

    @property
    def scope_label(self) -> str:
        if self.scope == "resorts":
            return f"{len(self.resorts)} assigned resorts"
        if self.scope == "regions":
            return ", ".join(self.regions)
        if self.member_id:
            return f"member {self.member_id}"
        return "company-wide"


@st.cache_data(show_spinner=False)
def load_rbac() -> dict:
    return load_yaml(project_root() / "configs" / "rbac.yaml")


def make_user(spec: dict, rbac: dict | None = None) -> User:
    rbac = rbac or load_rbac()
    role = rbac["roles"][spec["role"]]
    return User(
        user_id=spec["user_id"],
        name=spec["name"],
        role=spec["role"],
        role_label=role.get("label", spec["role"]),
        permissions=frozenset(role.get("permissions", [])),
        resorts=tuple(spec.get("resorts", [])),
        regions=tuple(spec.get("regions", [])),
        member_id=spec.get("member_id"),
        scope=role.get("scope"),
        masked=spec["role"] in rbac.get("pii", {}).get("masked_for", []),
    )


def demo_users() -> list[dict]:
    return load_rbac()["demo_users"]


def current_user() -> User | None:
    return st.session_state.get("user")


def sign_in(user: User) -> None:
    st.session_state["user"] = user


def sign_out() -> None:
    for k in list(st.session_state):
        del st.session_state[k]


def require(permission: str) -> User:
    """Stop the page unless the signed-in user holds the permission."""
    user = current_user()
    if user is None or not user.can(permission):
        st.error("You do not have access to this page.")
        st.stop()
    return user


def mask(text: str, keep: int = 4) -> str:
    """PII masking for staff roles: keep only the last characters."""
    s = str(text)
    return "•" * max(len(s) - keep, 0) + s[-keep:]
