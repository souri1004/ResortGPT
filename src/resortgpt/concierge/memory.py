"""Memory and conversation management, in one SQLite file (data/runtime/concierge.db).

- Conversation: the turns of a session, so a follow-up like "what about Christmas?" keeps the
  place and topic of the previous question.
- Preferences: likes a member states in chat ("I love quiet places"), used by the recommender.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

PREF_WORDS = ["beach", "ski", "spa", "quiet", "family", "golf", "hiking", "city", "nightlife", "culture",
              "snorkeling", "wellness", "mountain", "lake", "pool", "nature", "theme parks", "all-inclusive"]
LIKE = re.compile(r"\bi (really )?(love|like|prefer|enjoy|want)\b(?P<what>[^.?!]*)", re.I)

SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    turn_id TEXT PRIMARY KEY, session_id TEXT, member_id TEXT, ts TEXT,
    message TEXT, question TEXT, answer TEXT, intents TEXT, filters TEXT);
CREATE TABLE IF NOT EXISTS preferences (
    member_id TEXT, value TEXT, ts TEXT, PRIMARY KEY (member_id, value));
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def extract_preferences(message: str) -> list[str]:
    """'I love quiet spa places' -> ['spa', 'quiet']"""
    m = LIKE.search(message)
    if not m:
        return []
    what = m.group("what").lower()
    return [w for w in PREF_WORDS if re.search(r"\b" + re.escape(w), what)]


class Memory:
    def __init__(self, db_path: Path | str):
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.conn.executescript(SCHEMA)

    def save_turn(self, *, turn_id: str, session_id: str, member_id: str | None, message: str, question: str,
                  answer: str, intents: list[str], filters: dict | None) -> None:
        with self.lock:
            self.conn.execute("INSERT INTO turns VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                              (turn_id, session_id, member_id, now(), message, question, answer,
                               json.dumps(intents), json.dumps(filters) if filters else None))
            self.conn.commit()

    def recent_turns(self, session_id: str, limit: int = 6) -> list[dict]:
        with self.lock:
            rows = self.conn.execute("SELECT * FROM turns WHERE session_id = ? ORDER BY rowid DESC LIMIT ?",
                                     (session_id, limit)).fetchall()
        out = []
        for r in reversed(rows):
            d = dict(r)
            d["intents"] = json.loads(d["intents"])
            d["filters"] = json.loads(d["filters"]) if d["filters"] else None
            out.append(d)
        return out

    def add_preferences(self, member_id: str, values: list[str]) -> None:
        with self.lock:
            self.conn.executemany("INSERT OR IGNORE INTO preferences VALUES (?, ?, ?)",
                                  [(member_id, v, now()) for v in values])
            self.conn.commit()

    def preferences(self, member_id: str) -> list[str]:
        with self.lock:
            rows = self.conn.execute("SELECT value FROM preferences WHERE member_id = ? ORDER BY ts", (member_id,)).fetchall()
        return [r["value"] for r in rows]
