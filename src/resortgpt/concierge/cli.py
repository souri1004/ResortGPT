"""Chat with the concierge in a terminal.

    python -m resortgpt.concierge.cli --member M1002
    python -m resortgpt.concierge.cli --member M1002 --ask "Can I use my tokens in Hawaii?"
"""

from __future__ import annotations

import argparse
import sys
import uuid

from resortgpt.concierge.schemas import ChatRequest
from resortgpt.concierge.service import ConciergeService


def show(resp, trace: bool) -> None:
    print(f"\nConcierge ({resp.llm}, confidence {resp.confidence}, grounded {resp.grounded}):\n{resp.answer}\n")
    for c in resp.citations:
        print(f"  [{c.ref}] {c.label}")
    if resp.follow_ups:
        print("  You could ask: " + " | ".join(resp.follow_ups))
    if trace:
        for t in resp.trace:
            print(f"    {t.ms:7.1f} ms  {t.step:<22} {t.detail}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--member", default=None)
    p.add_argument("--ask", action="append", help="ask one or more questions and exit")
    p.add_argument("--trace", action="store_true")
    a = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")     # Windows consoles default to cp1252
    service, session = ConciergeService(), uuid.uuid4().hex[:8]
    questions = a.ask or iter(lambda: input("\nYou: ").strip(), "quit")
    for q in questions:
        if q:
            show(service.run_turn(ChatRequest(message=q, session_id=session, member_id=a.member)), a.trace)


if __name__ == "__main__":
    main()
