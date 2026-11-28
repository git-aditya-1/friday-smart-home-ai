"""Local transition audit with bounded SQLite waits."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4


class SecurityEvents:
    def __init__(self, path: Path):
        self.path = path

    def record(self, event, previous, current, reason, session) -> None:
        with closing(sqlite3.connect(self.path, timeout=0.15)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY, utc TEXT, event TEXT, previous TEXT, current TEXT,
                reason TEXT, session_id TEXT, member_id TEXT, model_version TEXT
            )""")
            db.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                uuid4().hex, datetime.now(UTC).isoformat(), event, previous, current, reason,
                sha256(session.token.encode()).hexdigest() if session else None, session.member_id if session else None,
                session.version if session else None,
            ))

    def recent(self) -> list[dict]:
        if not self.path.is_file():
            return []
        with closing(sqlite3.connect(self.path, timeout=0.15)) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(
                "SELECT utc, event, previous, current, reason FROM events ORDER BY rowid DESC LIMIT 30"
            )]

    def recovery_verified(self) -> bool:
        if not self.path.is_file():
            return False
        with closing(sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'events'").fetchone():
                return False
            return db.execute(
                "SELECT 1 FROM events WHERE event = ? AND current = ? LIMIT 1",
                ("recovery-granted", "granted"),
            ).fetchone() is not None

    def face_verified(self, version: str) -> bool:
        if not self.path.is_file():
            return False
        with closing(sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'events'").fetchone():
                return False
            return db.execute(
                "SELECT 1 FROM events WHERE event = ? AND current = ? AND model_version = ? LIMIT 1",
                ("access-granted", "granted", version),
            ).fetchone() is not None
