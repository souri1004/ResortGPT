import json
from datetime import date

import pytest

from resortgpt.concierge.retrieve.query import extract_filters, looks_like_follow_up
from resortgpt.concierge.schemas import Filters

TODAY = date(2026, 12, 7)


@pytest.fixture(scope="module")
def resorts(cfg):
    return json.loads(cfg.path("resorts").read_text(encoding="utf-8"))["resorts"]


def test_thanksgiving_resolves_to_next_year_after_it_passed(resorts):
    f = extract_filters("Is there availability over Thanksgiving in Maui?", resorts, TODAY)
    assert (f.start, f.end) == (date(2027, 11, 24), date(2027, 11, 28))
    assert f.region == "hawaii" and set(f.resort_ids) == {"MAU-BAY", "MAU-KAA"}


def test_christmas_this_year_is_still_upcoming(resorts):
    f = extract_filters("anything over Christmas?", resorts, TODAY)
    assert f.start == date(2026, 12, 20)


def test_follow_up_detection():
    assert looks_like_follow_up("what about Christmas?")
    assert looks_like_follow_up("is it cheaper there?")
    assert not looks_like_follow_up("Is there availability over Thanksgiving in Maui?")


@pytest.mark.parametrize("question, expected", [
    ("Can I use my tokens in Hawaii?", "resort_token_terms#where-tokens-can-be-used"),
    ("How do I upgrade my membership to Platinum?", "loyalty_program_guide#upgrade-criteria-and-timing"),
    ("Can I exchange my ownership week with a partner brand?", "exchange_program_rules#exchanging-with-partner-brands"),
    ("When do my tokens expire?", "resort_token_terms#expiry"),
    ("What is the refund if I cancel 10 days before arrival?", "cancellation_policy"),
])
def test_right_section_is_in_top_3(retriever, question, expected):
    ids = [r.chunk.chunk_id for r in retriever.search(question, top_k=3)]
    assert any(i.startswith(expected) for i in ids), ids


def test_superseded_version_is_never_returned(retriever):
    results = retriever.search("token expiry 18 months", top_k=10)
    assert all(not r.chunk.superseded for r in results)


def test_region_filter_drops_other_regions_resort_pages(retriever):
    results = retriever.search("beach resort with spa", Filters(region="hawaii"), top_k=10)
    regions = {r.chunk.region for r in results if r.chunk.doc_type == "resort"}
    assert regions <= {"hawaii"}


def test_off_topic_question_is_not_answerable(retriever):
    assert not retriever.is_answerable(retriever.search("What is the capital of France?"))
