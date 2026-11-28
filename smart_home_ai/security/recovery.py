"""Local owner credential storage and persistent, serialized attempt limits."""

import argparse
import sqlite3
import sys
from contextlib import closing
from getpass import GetPassWarning, getpass
from hashlib import scrypt
from hmac import compare_digest
from pathlib import Path
from secrets import token_bytes
from time import time
from warnings import catch_warnings, simplefilter

from smart_home_ai.config import PROJECT_ROOT, load_settings
from smart_home_ai.storage.dataset import DatasetError, DatasetStore

MIN_PASSWORD = 14
MAX_BYTES = 256
SCHEMA = """CREATE TABLE IF NOT EXISTS recovery (
    owner INTEGER PRIMARY KEY CHECK (owner = 1),
    member_id TEXT NOT NULL,
    salt BLOB NOT NULL,
    digest BLOB NOT NULL,
    failures INTEGER NOT NULL DEFAULT 0,
    retry_at REAL NOT NULL DEFAULT 0
)"""


def _derive(password: bytes, salt: bytes) -> bytes:
    return scrypt(password, salt=salt, n=2**17, r=8, p=1, dklen=32, maxmem=192 * 1024**2)


class RecoveryStore:
    def __init__(self, path: Path, clock=time):
        self.path = path
        self.clock = clock

    def _connect(self, *, create=False):
        mode = "rwc" if create else "rw"
        return sqlite3.connect(f"{self.path.resolve().as_uri()}?mode={mode}", uri=True, timeout=0.2)

    def configured(self) -> bool:
        if not self.path.is_file():
            return False
        with closing(self._connect()) as db:
            return db.execute("SELECT 1 FROM recovery WHERE owner = 1").fetchone() is not None

    def provision(self, member_id: str, password: str, *, rotate=False):
        raw = password.encode("utf-8")
        if len(password) < MIN_PASSWORD or not 0 < len(raw) <= MAX_BYTES or not password.strip():
            raise ValueError("Use at least 14 characters and at most 256 UTF-8 bytes.")
        salt = token_bytes(16)
        digest = _derive(raw, salt)
        with closing(self._connect(create=True)) as db, db:
            db.execute(SCHEMA)
            if rotate:
                changed = db.execute(
                    "UPDATE recovery SET member_id=?, salt=?, digest=?, failures=0, retry_at=0 WHERE owner=1",
                    (member_id, salt, digest),
                ).rowcount
                if not changed:
                    raise ValueError("No credential exists to rotate.")
            else:
                try:
                    db.execute("INSERT INTO recovery(owner,member_id,salt,digest) VALUES (1,?,?,?)",
                               (member_id, salt, digest))
                except sqlite3.IntegrityError:
                    raise ValueError("Already provisioned. Use the trusted local CLI with --rotate.") from None

    def verify(self, password: str) -> tuple[str | None, str]:
        if not self.path.is_file():
            return None, "not-configured"
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT member_id,salt,digest,failures,retry_at FROM recovery WHERE owner=1").fetchone()
            if not row:
                return None, "not-configured"
            member, salt, digest, failures, retry_at = row
            if self.clock() < retry_at:
                return None, "rate-limited"
            raw = password.encode("utf-8")
            if 0 < len(raw) <= MAX_BYTES and compare_digest(_derive(raw, salt), digest):
                db.execute("UPDATE recovery SET failures=0,retry_at=0 WHERE owner=1")
                return member, "verified"
            failures = min(10, failures + 1)
            pause = 0 if failures < 3 else min(300, 5 * 2 ** (failures - 3))
            db.execute("UPDATE recovery SET failures=?,retry_at=? WHERE owner=1", (failures, self.clock() + pause))
            return None, "invalid-credential"


def main() -> int:
    parser = argparse.ArgumentParser(description="Provision local recovery from a trusted Windows terminal.")
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--member-id", help="Required when more than one registered member exists.")
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error("Use an interactive terminal. Password input is never taken from command arguments.")
    try:
        settings = load_settings()
        members = DatasetStore(PROJECT_ROOT / "dataset", settings.face_image_size).members()
        known = [member for member in members if member.unknown_split is None]
        selected = args.member_id or (known[0].id if len(known) == 1 else None)
        if not any(member.id == selected for member in known):
            parser.error("Select an existing registered identity with --member-id.")
        with catch_warnings():
            simplefilter("error", GetPassWarning)
            password = getpass("New owner recovery password: ")
            if password != getpass("Confirm owner recovery password: "):
                parser.error("Passwords did not match.")
        RecoveryStore(PROJECT_ROOT / "recovery.sqlite3").provision(selected, password, rotate=args.rotate)
    except (OSError, sqlite3.Error, GetPassWarning, EOFError, DatasetError, ValueError) as error:
        print(str(error) if type(error) is ValueError else "Recovery provisioning failed.", file=sys.stderr)
        return 1
    print("Local recovery credential provisioned.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
