"""End-to-end: the four example questions from the problem statement, word for word, plus
memory, personalization and the I-don't-know behaviour. LLM off, so results are deterministic."""

from resortgpt.concierge.schemas import ChatRequest


def ask(service, message, member="M1002", session="s1"):
    return service.run_turn(ChatRequest(message=message, member_id=member, session_id=session))


# ------------------------------------------------------------ PS example questions
def test_ps_where_can_i_use_my_tokens_in_hawaii(service):
    r = ask(service, "Where can I use my tokens in Hawaii?")
    assert r.answered and r.grounded and r.citations
    assert "Maui Bay Resort" in r.answer
    assert any(c.chunk_id == "resort_token_terms#where-tokens-can-be-used" for c in r.citations)


def test_ps_do_i_qualify_for_a_membership_upgrade(service):
    r = ask(service, "Do I qualify for a membership upgrade?")
    assert "1,200 points" in r.answer and r.grounded            # personal: uses the member's own numbers
    assert any(c.tool == "check_upgrade_eligibility" for c in r.citations)


def test_ps_what_resorts_are_available_during_thanksgiving(service):
    r = ask(service, "What resorts are available during Thanksgiving?")
    assert "Nov 24, 2027" in r.answer and "forecast" in r.answer.lower()
    assert any(c.tool == "get_availability" for c in r.citations)


def test_ps_exchange_with_partner_brand(service):
    r = ask(service, "Can I exchange my ownership week with a partner brand?")
    assert "Harborline" in r.answer and r.grounded


# ------------------------------------------------------------ other PS topics
def test_resort_amenities(service):
    r = ask(service, "Does Maui Bay Resort have a kids club?")
    assert r.answered and "Kids club" in r.answer


def test_token_balance_is_personal_and_grounded(service):
    r = ask(service, "What is my token balance?")
    assert "4,200" in r.answer and r.grounded


# ------------------------------------------------------------ memory and personalization (bonus)
def test_follow_up_keeps_place_and_changes_dates(service):
    ask(service, "Is there availability over Thanksgiving in Maui?", session="f1")
    r = ask(service, "what about Christmas?", session="f1")
    assert "Dec 20, 2026" in r.answer and "Maui Bay Resort" in r.answer


def test_stated_preferences_are_remembered(service):
    ask(service, "I love skiing and quiet places, where should I go?", member="M1001", session="p1")
    assert {"ski", "quiet"} <= set(service.memory.preferences("M1001"))


def test_personal_questions_need_sign_in(service):
    r = ask(service, "What is my token balance?", member=None)
    assert "4,200" not in r.answer and "sign in" in r.answer


# ------------------------------------------------------------ hallucination control
def test_out_of_scope_declines(service):
    r = ask(service, "What is the capital of France?")
    assert not r.answered and not r.citations


def test_unknown_policy_says_i_dont_know(service):
    for q in ["Do GRI resorts allow pet llamas in the villas?", "Is there a casino at Maui Bay?"]:
        r = ask(service, q)
        assert not r.answered and "couldn't find" in r.answer, q
