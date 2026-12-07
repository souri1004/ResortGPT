"""Tools: the only way the concierge reads member and resort data.

Every tool returns plain data for code AND a `Source` (readable text) that the answer can cite.
Member tools read the signed-in member's own record. The member id comes from the session,
never from the chat text, so a question cannot reach another member's record.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd

from resortgpt.common.calendar import fmt_range
from resortgpt.common.config import Config, load_yaml
from resortgpt.concierge.retrieve.retriever import HybridRetriever
from resortgpt.concierge.schemas import Filters, RetrievedChunk, Source

MEMBER_TOOLS = {"get_member_profile", "get_token_balance", "check_upgrade_eligibility"}


class AccessDenied(Exception):
    pass


@dataclass(frozen=True)
class UserContext:
    member_id: str | None = None       # the signed-in member


def authorize(ctx: UserContext, tool: str) -> None:
    if tool in MEMBER_TOOLS and not ctx.member_id:
        raise AccessDenied("Please sign in as a member so I can check your account.")


@dataclass
class ToolOutput:
    data: Any
    source: Source


def pct(x: float) -> str:
    return f"{round(x * 100)}%"


class Toolbox:
    def __init__(self, cfg: Config, retriever: HybridRetriever, today: date):
        self.cfg = cfg
        self.retriever = retriever
        self.today = today
        ref = json.loads(cfg.path("resorts").read_text(encoding="utf-8"))
        self.regions: dict[str, str] = ref["regions"]
        self.resorts: dict[str, dict] = {r["resort_id"]: r for r in ref["resorts"]}
        self.members = pd.read_csv(cfg.path("members"), dtype={"member_id": str}).set_index("member_id")
        self.availability = pd.read_csv(cfg.path("availability"), parse_dates=["date"])
        self.loyalty = load_yaml(cfg.path("loyalty"))
        self.available_below = cfg.get_in("availability", "available_below", default=0.85)
        self.default_window = cfg.get_in("availability", "default_window_days", default=30)

    # ------------------------------------------------------------ member tools
    def _member(self, ctx: UserContext) -> dict:
        if ctx.member_id not in self.members.index:
            raise AccessDenied(f"Member {ctx.member_id} was not found.")
        row = self.members.loc[ctx.member_id].to_dict()
        row["member_id"] = ctx.member_id
        row["preferences"] = [p for p in str(row.get("preferences") or "").split(";") if p and p != "nan"]
        return row

    def get_member_profile(self, ctx: UserContext) -> ToolOutput:
        authorize(ctx, "get_member_profile")
        m = self._member(ctx)
        home = self.resorts.get(m["home_resort_id"], {}).get("name", m["home_resort_id"])
        text = (f"Member {m['first_name']} {m['last_name']} ({m['member_id']}) is a {m['tier']} member since "
                f"{m['join_date']}. Home resort: {home}, ownership week {m['ownership_week']} "
                f"({m['ownership_season']} season). Token balance: {int(m['token_balance']):,} RT. "
                f"Stated preferences (what the member likes): {', '.join(m['preferences']) or 'none'}.")
        return ToolOutput(m, Source(key=f"tool:profile:{m['member_id']}", kind="tool", tool="get_member_profile",
                                    label="Your member profile", text=text))

    def get_token_balance(self, ctx: UserContext) -> ToolOutput:
        authorize(ctx, "get_token_balance")
        m = self._member(ctx)
        data = {"balance": int(m["token_balance"]), "expiring_90d": int(m["tokens_expiring_90d"])}
        text = f"Resort Token balance: {data['balance']:,} RT. Tokens expiring in the next 90 days: {data['expiring_90d']:,} RT."
        return ToolOutput(data, Source(key=f"tool:tokens:{m['member_id']}", kind="tool", tool="get_token_balance",
                                       label="Your token account", text=text))

    def check_upgrade_eligibility(self, ctx: UserContext) -> ToolOutput:
        authorize(ctx, "check_upgrade_eligibility")
        m = self._member(ctx)
        tiers = self.loyalty["tiers"]
        current = next(t for t in tiers if t["name"] == m["tier"])
        nxt = next((t for t in tiers if t["rank"] == current["rank"] + 1), None)
        points, nights = int(m["qualifying_points_12m"]), int(m["qualifying_nights_12m"])
        if nxt is None:
            data = {"current": m["tier"], "next": None, "eligible": False, "top_tier": True}
            text = f"{m['tier']} is the highest tier. Qualifying points in the last 12 months: {points:,}."
        else:
            req = nxt["requirements"]
            joined = date.fromisoformat(str(m["join_date"]))
            tenure_date = joined.replace(year=joined.year + req.get("min_tenure_years", 0))
            activity_ok = points >= req["qualifying_points_12m"] or nights >= req["qualifying_nights_12m"]
            tenure_ok = tenure_date <= self.today
            data = {"current": m["tier"], "next": nxt["name"], "eligible": activity_ok and tenure_ok,
                    "points": points, "points_needed": req["qualifying_points_12m"],
                    "points_gap": max(0, req["qualifying_points_12m"] - points),
                    "nights": nights, "nights_needed": req["qualifying_nights_12m"],
                    "nights_gap": max(0, req["qualifying_nights_12m"] - nights),
                    "activity_ok": activity_ok, "tenure_ok": tenure_ok,
                    "tenure_date": tenure_date.isoformat(), "top_tier": False}
            text = (f"Current tier: {m['tier']}. Next tier: {nxt['name']} needs {req['qualifying_points_12m']:,} "
                    f"qualifying points or {req['qualifying_nights_12m']} qualifying nights in 12 months"
                    + (f", and at least {req['min_tenure_years']} years of membership" if req.get("min_tenure_years") else "")
                    + f". Member has {points:,} points and {nights} nights in the last 12 months"
                    + (f" ({data['points_gap']:,} points or {data['nights_gap']} nights short)" if not activity_ok else "")
                    + (f". Tenure requirement met on {tenure_date.isoformat()}" if req.get("min_tenure_years") else "")
                    + f". Eligible now: {'yes' if data['eligible'] else 'no'}.")
        return ToolOutput(data, Source(key=f"tool:upgrade:{m['member_id']}", kind="tool", tool="check_upgrade_eligibility",
                                       label="Your upgrade check", text=text))

    # ------------------------------------------------------------ public tools
    def list_resorts(self, ctx: UserContext, region: str | None = None, resort_ids: list[str] | None = None) -> list[dict]:
        authorize(ctx, "list_resorts")
        out = list(self.resorts.values())
        if resort_ids:
            out = [r for r in out if r["resort_id"] in resort_ids]
        elif region:
            out = [r for r in out if r["region"] == region]
        return out

    def get_availability(self, ctx: UserContext, resort_ids: list[str], start: date | None, end: date | None,
                         label: str | None = None) -> ToolOutput:
        authorize(ctx, "get_availability")
        if start is None:
            start, end = self.today, self.today + timedelta(days=self.default_window)
            label = f"the next {self.default_window} days"
        end = end or start
        start = max(start, self.today)
        df = self.availability
        window = df[(df["resort_id"].isin(resort_ids)) & (df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]
        rows = []
        for rid, g in window.groupby("resort_id"):
            p50 = float(g["occ_p50"].mean())
            rows.append({"resort_id": rid, "name": self.resorts[rid]["name"], "occ_p50": round(p50, 2),
                         "occ_p90": round(float(g["occ_p90"].mean()), 2), "has_space": p50 < self.available_below,
                         "method": "forecast" if (g["source"] == "forecast_stub").all() else "seasonal baseline",
                         "tokens_per_night": self.resorts[rid]["tokens_per_night"]})
        rows.sort(key=lambda r: r["occ_p50"])
        period = label or fmt_range(start, end)
        lines = [f"Expected occupancy for {period} ({fmt_range(start, end)}):"]
        for r in rows:
            lines.append(f"- {r['name']}: about {pct(r['occ_p50'])} full, "
                         + ("likely has space" if r["has_space"] else "likely full or nearly full")
                         + f" ({r['method']}).")
        lines.append(f"A resort counts as likely to have space below {pct(self.available_below)} expected occupancy. "
                     "These are forecasts, not a booking guarantee.")
        data = {"rows": rows, "start": start.isoformat(), "end": end.isoformat(), "label": period}
        key = f"tool:availability:{','.join(sorted(resort_ids))[:40]}:{start.isoformat()}"
        return ToolOutput(data, Source(key=key, kind="tool", tool="get_availability",
                                       label=f"Availability forecast, {period}", text="\n".join(lines)))

    def search_policies(self, ctx: UserContext, query: str, filters: Filters | None = None) -> list[RetrievedChunk]:
        authorize(ctx, "search_policies")
        return self.retriever.search(query, filters)
