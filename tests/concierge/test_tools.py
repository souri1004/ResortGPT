from datetime import date

import pytest

from resortgpt.concierge.tools import AccessDenied, Toolbox, UserContext

from .conftest import TODAY


@pytest.fixture(scope="module")
def tools(cfg, retriever):
    return Toolbox(cfg, retriever, TODAY)


def test_member_sees_own_balance(tools):
    out = tools.get_token_balance(UserContext("M1002"))
    assert out.data == {"balance": 4200, "expiring_90d": 300}
    assert "4,200 RT" in out.source.text


def test_member_tools_need_a_signed_in_member(tools):
    with pytest.raises(AccessDenied):
        tools.check_upgrade_eligibility(UserContext(None))


def test_gold_member_close_to_platinum(tools):
    d = tools.check_upgrade_eligibility(UserContext("M1002")).data
    assert d["next"] == "Platinum" and not d["eligible"] and d["points_gap"] == 1200


def test_tenure_rule_blocks_platinum(tools):
    d = tools.check_upgrade_eligibility(UserContext("M1004")).data
    assert d["activity_ok"] and not d["tenure_ok"] and not d["eligible"]
    assert d["tenure_date"] == "2028-01-15"


def test_silver_with_enough_nights_qualifies_for_gold(tools):
    d = tools.check_upgrade_eligibility(UserContext("M1005")).data
    assert d["next"] == "Gold" and d["eligible"]


def test_availability_marks_full_resorts(tools):
    out = tools.get_availability(UserContext(), ["MAU-BAY", "BAL-SER"], date(2026, 12, 20), date(2027, 1, 3))
    by_id = {r["resort_id"]: r for r in out.data["rows"]}
    assert not by_id["MAU-BAY"]["has_space"] and by_id["BAL-SER"]["has_space"]
    assert "not a booking guarantee" in out.source.text
