"""Private SQLite registry, capture sessions, and verified crop persistence."""

import os
import re
import sqlite3
import unicodedata
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, Literal
from uuid import uuid4

import cv2
import numpy as np

from smart_home_ai.vision.faces import Image

Split = Literal["train", "validation", "test"]
SPLITS: tuple[Split, ...] = ("train", "validation", "test")
ID_PATTERN = re.compile(r"[0-9a-f]{32}")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SCHEMA = """
CREATE TABLE IF NOT EXISTS dataset_config (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    image_size INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS members (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    name_key TEXT UNIQUE NOT NULL,
    unknown_split TEXT CHECK (unknown_split IN ('validation', 'test')),
    registered_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    member_id TEXT NOT NULL REFERENCES members(id),
    split TEXT NOT NULL CHECK (split IN ('train', 'validation', 'test')),
    started_at TEXT NOT NULL,
    ended_at TEXT,
    outcome TEXT
);
CREATE TABLE IF NOT EXISTS samples (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    captured_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_by_member_split ON sessions(member_id, split);
CREATE INDEX IF NOT EXISTS samples_by_session ON samples(session_id);
"""


class DatasetError(ValueError):
    """A dataset operation was rejected with a user-safe message."""


@dataclass(frozen=True, slots=True)
class Member:
    id: str
    name: str
    unknown_split: Split | None = None


@dataclass(frozen=True, slots=True)
class DatasetStats:
    valid: int = 0
    invalid: int = 0
    unindexed: int = 0
    latest_png: bytes | None = None


@dataclass(frozen=True, slots=True)
class CaptureSession:
    id: str
    member_id: str
    split: Split
    started_at: str
    ended_at: str | None


@dataclass(frozen=True, slots=True)
class IndexedCrop:
    id: str
    session_id: str
    captured_at: str
    image: Image


@dataclass(frozen=True, slots=True)
class DatasetScan:
    members: tuple[Member, ...] = ()
    sessions: tuple[CaptureSession, ...] = ()
    crops: tuple[IndexedCrop, ...] = ()
    missing: int = 0
    unreadable: int = 0
    unindexed: int = 0
    metadata_errors: int = 0


def _name(raw: str) -> str:
    normalized = unicodedata.normalize("NFKC", raw)
    if not all(
        unicodedata.category(char)[0] in ("L", "M") or char in " -.'’"
        for char in normalized
    ):
        raise DatasetError("Use letters, spaces, apostrophes, periods, or hyphens in the name.")
    name = " ".join(normalized.split())
    if not 2 <= len(name) <= 80 or not any(char.isalpha() for char in name):
        raise DatasetError("Enter a member name with 2–80 characters and at least one letter.")
    return name


def _id(value: str) -> str:
    if not ID_PATTERN.fullmatch(value):
        raise DatasetError("Invalid dataset identifier.")
    return value


def _timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _write_image(stream: BinaryIO, data: bytes) -> None:
    if stream.write(data) != len(data):
        raise OSError("Incomplete image write.")
    stream.flush()
    os.fsync(stream.fileno())


class DatasetStore:
    def __init__(self, root: Path, image_size: int):
        self.root = root.parent.resolve() / root.name
        self.image_size = image_size

    def _path(self, *parts: str) -> Path:
        path = self.root.joinpath(*parts)
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError):
            raise DatasetError("Could not resolve the private dataset location.") from None
        if not resolved.is_relative_to(self.root) or resolved != path:
            raise DatasetError("Dataset paths must not redirect through links or junctions.")
        return path

    @property
    def database(self) -> Path:
        return self._path("members.sqlite3")

    def _connect(self, *, create: bool = False, read_only: bool = False) -> sqlite3.Connection:
        mode = "ro" if read_only else ("rwc" if create else "rw")
        db = sqlite3.connect(f"{self.database.as_uri()}?mode={mode}", uri=True, timeout=3)
        try:
            db.execute("PRAGMA foreign_keys=ON")
        except sqlite3.Error:
            db.close()
            raise
        return db

    def register(self, raw_name: str, *, unknown_split: Split | None = None) -> Member:
        name = _name(raw_name)
        if unknown_split not in (None, "validation", "test"):
            raise DatasetError("Unknown participants can only use validation or testing.")
        member = Member(uuid4().hex, name, unknown_split)
        self._path().mkdir(exist_ok=True)
        with closing(self._connect(create=True)) as db, db:
            db.executescript(SCHEMA)
            db.execute(
                "INSERT OR IGNORE INTO dataset_config VALUES (1, ?)", (self.image_size,)
            )
            self._check_size(db)
            try:
                db.execute(
                    "INSERT INTO members VALUES (?, ?, ?, ?, ?)",
                    (member.id, name, name.casefold(), unknown_split, _timestamp()),
                )
            except sqlite3.IntegrityError:
                raise DatasetError("That name is already registered. Select the existing member.") from None
        return member

    def _check_size(self, db: sqlite3.Connection) -> None:
        row = db.execute("SELECT image_size FROM dataset_config WHERE singleton = 1").fetchone()
        if row != (self.image_size,):
            raise DatasetError("FACE_IMAGE_SIZE must match the existing dataset.")

    def members(self) -> list[Member]:
        if not self.database.exists():
            return []
        with closing(self._connect()) as db:
            self._check_size(db)
            return [
                Member(*row)
                for row in db.execute("SELECT id, name, unknown_split FROM members ORDER BY name_key")
            ]

    def _member(self, db: sqlite3.Connection, member_id: str) -> Member:
        row = db.execute(
            "SELECT id, name, unknown_split FROM members WHERE id = ?", (_id(member_id),)
        ).fetchone()
        if row is None:
            raise DatasetError("Select a registered member.")
        return Member(*row)

    def _folder(self, member: Member, split: Split) -> Path:
        if split not in SPLITS or (member.unknown_split is not None and split != member.unknown_split):
            raise DatasetError("This split is not available for the selected member.")
        if member.unknown_split is not None:
            return self._path("unknown", split, _id(member.id))
        return self._path(split, _id(member.id))

    def start_session(self, member_id: str, split: Split) -> str:
        session_id = uuid4().hex
        if not self.database.is_file():
            raise DatasetError("Register a member before starting collection.")
        with closing(self._connect()) as db, db:
            self._check_size(db)
            self._folder(self._member(db, member_id), split)
            db.execute(
                "INSERT INTO sessions (id, member_id, split, started_at) VALUES (?, ?, ?, ?)",
                (session_id, member_id, split, _timestamp()),
            )
        return session_id

    def finish_session(self, session_id: str, outcome: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "UPDATE sessions SET ended_at = ?, outcome = ? WHERE id = ? AND ended_at IS NULL",
                (_timestamp(), outcome, _id(session_id)),
            )

    def _decode(self, png: bytes) -> Image | None:
        if not png.startswith(PNG_SIGNATURE):
            return None
        try:
            image = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        except cv2.error:
            return None
        shape = (self.image_size, self.image_size)
        return image if image is not None and image.shape == shape and image.dtype == np.uint8 else None

    def scan(self) -> DatasetScan:
        """Read verified crops and registry metadata without changing dataset files."""
        if not self.database.is_file():
            return DatasetScan(unindexed=self._unindexed(set()))
        with closing(self._connect(read_only=True)) as db:
            db.execute("BEGIN")
            self._check_size(db)
            members = {
                row[0]: Member(*row)
                for row in db.execute("SELECT id, name, unknown_split FROM members ORDER BY id")
            }
            sessions = {
                row[0]: CaptureSession(*row) for row in db.execute(
                    "SELECT id, member_id, split, started_at, ended_at FROM sessions ORDER BY id"
                )
            }
            indexed: set[Path] = set()
            crops = []
            missing = unreadable = errors = 0
            folders = {}
            for member in members.values():
                try:
                    _id(member.id)
                    if member.unknown_split not in (None, "validation", "test"):
                        raise DatasetError("Invalid unknown-participant split.")
                except (TypeError, DatasetError):
                    errors += 1
            for session in sessions.values():
                try:
                    _id(session.id)
                    folders[session.id] = self._folder(members[session.member_id], session.split)
                except (KeyError, TypeError, DatasetError):
                    errors += 1
            for sample, session, captured_at in db.execute(
                "SELECT id, session_id, captured_at FROM samples ORDER BY id"
            ):
                try:
                    relative = folders[session].relative_to(self.root)
                    path = self._path(*relative.parts, f"{_id(sample)}.png")
                except (KeyError, TypeError, DatasetError):
                    errors += 1
                    continue
                indexed.add(path)
                try:
                    image = self._decode(path.read_bytes())
                except FileNotFoundError:
                    missing += 1
                    continue
                except OSError:
                    image = None
                if image is None:
                    unreadable += 1
                else:
                    crops.append(IndexedCrop(sample, session, captured_at, image))
            return DatasetScan(
                tuple(members.values()), tuple(sessions.values()), tuple(crops), missing, unreadable,
                self._unindexed(indexed), errors,
            )

    def _unindexed(self, indexed: set[Path]) -> int:
        root = self._path()
        if not root.exists():
            return 0

        def raise_walk_error(error: OSError) -> None:
            raise error

        count = 0
        for folder, directories, files in os.walk(root, onerror=raise_walk_error):
            base = Path(folder)
            for child in directories[:]:
                try:
                    self._path(*(base / child).relative_to(self.root).parts)
                except DatasetError:
                    directories.remove(child)
                    count += 1
            count += sum(
                (base / filename) not in indexed and Path(filename).suffix.lower() == ".png"
                for filename in files
            )
        return count

    def stats(self, member_id: str, split: Split) -> DatasetStats:
        if not self.database.is_file():
            raise DatasetError("Register a member before inspecting dataset progress.")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._check_size(db)
            folder = self._folder(self._member(db, member_id), split)
            rows = db.execute(
                """SELECT samples.id FROM samples JOIN sessions ON samples.session_id = sessions.id
                   WHERE sessions.member_id = ? AND sessions.split = ?
                   ORDER BY samples.captured_at DESC, samples.rowid DESC""",
                (member_id, split),
            ).fetchall()
            return self._inspect(folder, rows)

    def _inspect(self, folder: Path, rows: list[tuple[str]]) -> DatasetStats:
        valid = 0
        latest = None
        indexed = set()
        for (sample_id,) in rows:
            filename = f"{_id(sample_id)}.png"
            indexed.add(filename)
            try:
                path = self._path(*folder.relative_to(self.root).parts, filename)
                if not path.is_file():
                    continue
                png = path.read_bytes()
                if self._decode(png) is None:
                    continue
                valid += 1
                if latest is None:
                    latest = png
            except (OSError, DatasetError):
                continue
        unindexed = sum(
            item.suffix.lower() == ".png" and item.name not in indexed for item in folder.iterdir()
        ) if folder.exists() else 0
        return DatasetStats(valid, len(rows) - valid, unindexed, latest)

    def save_sample(self, session_id: str, image: Image) -> bytes:
        if image.shape != (self.image_size, self.image_size) or image.dtype != np.uint8:
            raise DatasetError("Sample must be a fixed-size uint8 grayscale crop.")
        ok, buffer = cv2.imencode(".png", image)
        if not ok:
            raise DatasetError("Could not encode the face crop.")
        png = buffer.tobytes()
        sample_id = uuid4().hex
        created = None
        try:
            with closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                self._check_size(db)
                row = db.execute(
                    "SELECT member_id, split FROM sessions WHERE id = ? AND ended_at IS NULL",
                    (_id(session_id),),
                ).fetchone()
                if row is None:
                    raise DatasetError("This capture session is no longer active.")
                member_id, split = row
                folder = self._folder(self._member(db, member_id), split)
                folder.mkdir(parents=True, exist_ok=True)
                path = self._path(*folder.relative_to(self.root).parts, f"{sample_id}.png")
                with path.open("xb") as stream:
                    created = path
                    _write_image(stream, png)
                if self._decode(path.read_bytes()) is None:
                    raise DatasetError("Saved crop failed validation.")
                db.execute(
                    "INSERT INTO samples VALUES (?, ?, ?)", (sample_id, session_id, _timestamp())
                )
        except (OSError, sqlite3.Error, DatasetError) as error:
            if created is not None:
                try:
                    created.unlink(missing_ok=True)
                except OSError:
                    raise DatasetError("Save failed and left an unindexed file for local review.") from None
            if isinstance(error, DatasetError):
                raise
            raise DatasetError("Could not save the sample. Check free space and dataset permissions.") from None
        return png
