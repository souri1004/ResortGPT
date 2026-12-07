"""Query understanding: turn a member's message into search filters.

Kept rule-based on purpose: it is instant, free, easy to test, and easy to explain.
- region:      "Hawaii", "Maui", "Cancun" ...  -> region key used in resort metadata
- resort_ids:  a resort named in the text ("Maui Bay") -> its id
- dates:       "Thanksgiving", "over Christmas", "in March" -> a concrete date range
"""

from __future__ import annotations

import re
from datetime import date

from resortgpt.common.calendar import resolve_date_phrase
from resortgpt.concierge.schemas import Filters

# Words a member might use for each region (resort areas are added from resorts.json).
REGION_WORDS: dict[str, list[str]] = {
    "hawaii": ["hawaii", "hawaiian", "honolulu"],
    "caribbean_mexico": ["caribbean", "mexico", "cabo", "cabos"],
    "europe": ["europe", "european", "portugal", "switzerland", "swiss", "alps"],
    "asia": ["asia", "indonesia"],
    "us_mainland": ["mainland", "florida", "california", "arizona", "nevada"],
}

# "what about Christmas?", "and in Europe?", "is it cheaper there?"  (but not "Is there space in Maui?")
FOLLOW_UP = re.compile(r"^(and|what about|how about|also|same|ok|okay)\b|\b(there|that one|it|those|them)\s*[?.!]*$", re.I)


def _contains(text: str, phrase: str) -> bool:
    return re.search(rf"\b{re.escape(phrase.lower())}\b", text) is not None


def extract_filters(message: str, resorts: list[dict], today: date) -> Filters:
    text = message.lower()
    filters = Filters()

    # 1. A specific resort named in the message ("Maui Bay Resort", "MAU-BAY").
    for r in resorts:
        short = r["name"].lower().replace(" resort", "").replace(" lodge", "")
        if _contains(text, r["name"]) or _contains(text, short) or _contains(text, r["resort_id"]):
            filters.resort_ids.append(r["resort_id"])

    # 2. An area ("Maui") narrows to the resorts there; the region comes from region words or the area.
    if not filters.resort_ids:
        filters.resort_ids = [r["resort_id"] for r in resorts if _contains(text, r["area"])]
    words = {k: list(v) for k, v in REGION_WORDS.items()}
    for r in resorts:
        words[r["region"]].append(r["area"].lower())
    for region, vocab in words.items():
        if any(_contains(text, w) for w in vocab):
            filters.region = region
            break
    if filters.resort_ids and not filters.region:
        filters.region = next(r["region"] for r in resorts if r["resort_id"] == filters.resort_ids[0])

    # 3. Dates ("Thanksgiving" -> next Thanksgiving week).
    resolved = resolve_date_phrase(message, today)
    if resolved:
        filters.start, filters.end, filters.date_label = resolved
    return filters


def looks_like_follow_up(message: str) -> bool:
    """Short messages that lean on the previous turn ("what about Christmas?", "is it cheaper there?")."""
    return len(message.split()) <= 8 and FOLLOW_UP.search(message.strip()) is not None


def merge_with_previous(current: Filters, previous: Filters | None) -> Filters:
    """Fill what the follow-up left out from the previous turn's filters."""
    if previous is None:
        return current
    merged = current.model_copy()
    if not merged.region and not merged.resort_ids:
        merged.region, merged.resort_ids = previous.region, list(previous.resort_ids)
    if not merged.start:
        merged.start, merged.end, merged.date_label = previous.start, previous.end, previous.date_label
    return merged
