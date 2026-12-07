from resortgpt.concierge.generate.guardrails import verify_answer
from resortgpt.concierge.schemas import Source

SOURCES = [
    Source(key="a", kind="doc", label="Exchange fees", text="The exchange fee is Silver 149 USD, Gold 99 USD, Platinum free."),
    Source(key="b", kind="tool", label="Your token account", text="Resort Token balance: 4,200 RT."),
]


def test_grounded_answer_passes():
    r = verify_answer("The Gold exchange fee is 99 USD [1]. Your balance is 4,200 RT [2].", SOURCES)
    assert r.ok, r.issues


def test_invented_number_is_caught():
    r = verify_answer("The Gold exchange fee is 79 USD [1].", SOURCES)
    assert not r.ok and "79" in r.unsupported_numbers


def test_citation_to_missing_source_is_caught():
    r = verify_answer("The Gold exchange fee is 99 USD [3].", SOURCES)
    assert 3 in r.invalid_refs


def test_uncited_claims_lower_coverage():
    r = verify_answer("The Gold exchange fee is 99 USD. Platinum pays nothing. Silver pays 149 USD [1].", SOURCES)
    assert r.citation_coverage < 0.7 and not r.ok
