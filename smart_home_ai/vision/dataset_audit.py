"""Audit local split integrity without training or changing the dataset."""

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from itertools import combinations

import cv2

from smart_home_ai.storage.dataset import (
    SPLITS,
    DatasetStore,
    IndexedCrop,
    Member,
    Split,
)
from smart_home_ai.vision.faces import Image, face_signature

NEAR_PAIR_LIMIT = 200_000
NEAR_MEAN_DIFFERENCE = 3.0


@dataclass(frozen=True, slots=True)
class AuditedCrop:
    member_id: str
    split: Split
    crop: IndexedCrop
    digest: str

    @property
    def image(self) -> Image:
        return self.crop.image


@dataclass(frozen=True, slots=True)
class DatasetAudit:
    members: tuple[Member, ...]
    samples: tuple[AuditedCrop, ...]
    counts: dict[str, int]
    session_counts: dict[str, int]
    unknown_count: int
    missing: int
    unreadable: int
    unindexed: int
    metadata_errors: int
    overlapping_sessions: int
    exact_cross_split: int
    near_pairs: dict[str, int]
    near_scan_truncated: bool
    fingerprint: str

    def split(self, split: Split) -> tuple[AuditedCrop, ...]:
        return tuple(sample for sample in self.samples if sample.split == split)

    @property
    def blocked(self) -> bool:
        return bool(
            self.missing or self.unreadable or self.unindexed or self.metadata_errors
            or self.overlapping_sessions or self.exact_cross_split
        )

    def summary(self) -> dict:
        return {
            "counts": self.counts, "sessions": self.session_counts, "unknown_count": self.unknown_count,
            "missing": self.missing, "unreadable": self.unreadable, "unindexed": self.unindexed,
            "metadata_errors": self.metadata_errors, "overlapping_sessions": self.overlapping_sessions,
            "exact_cross_split": self.exact_cross_split, "near_pairs": self.near_pairs,
            "near_scan_truncated": self.near_scan_truncated, "fingerprint": self.fingerprint,
        }


def _utc_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError("Timestamp has no time zone.")
    return parsed


def _near_pairs(samples: tuple[AuditedCrop, ...]) -> tuple[dict[str, int], bool]:
    groups: dict[Split, list[tuple[AuditedCrop, Image]]] = {split: [] for split in SPLITS}
    for sample in samples:
        groups[sample.split].append((sample, face_signature(sample.image)))
    counts = {f"{left}/{right}": 0 for left, right in combinations(SPLITS, 2)}
    checked = 0
    for left, right in combinations(SPLITS, 2):
        pair_name = f"{left}/{right}"
        for first, first_signature in groups[left]:
            for second, second_signature in groups[right]:
                if first.digest == second.digest:
                    continue
                if checked == NEAR_PAIR_LIMIT:
                    return counts, True
                checked += 1
                if cv2.absdiff(first_signature, second_signature).mean() <= NEAR_MEAN_DIFFERENCE:
                    counts[pair_name] += 1
    return counts, False


def audit_dataset(store: DatasetStore) -> DatasetAudit:
    scan = store.scan()
    members = tuple(member for member in scan.members if member.unknown_split is None)
    known_ids = {member.id for member in members}
    sessions = {session.id: session for session in scan.sessions}
    session_counts = dict.fromkeys(SPLITS, 0)
    counts = dict.fromkeys(SPLITS, 0)
    ranges: dict[str, tuple[datetime, datetime | None]] = {}
    latest: dict[str, datetime] = {}
    errors = scan.metadata_errors
    for session in scan.sessions:
        if session.member_id in known_ids and session.split in SPLITS:
            session_counts[session.split] += 1
        try:
            start = _utc_time(session.started_at)
            end = _utc_time(session.ended_at) if session.ended_at is not None else None
            if end is not None and end < start:
                raise ValueError
            ranges[session.id] = (start, end)
        except (TypeError, ValueError):
            errors += 1

    known: list[AuditedCrop] = []
    hashed_splits: dict[str, set[Split]] = {}
    fingerprint = sha256()
    for crop in scan.crops:
        session = sessions[crop.session_id]
        try:
            timestamp = _utc_time(crop.captured_at)
            start, end = ranges[session.id]
            if timestamp < start or (end is not None and timestamp > end):
                raise ValueError
            latest[session.id] = max(timestamp, latest.get(session.id, timestamp))
        except (KeyError, TypeError, ValueError):
            errors += 1
        digest = sha256(crop.image.tobytes()).hexdigest()
        hashed_splits.setdefault(digest, set()).add(session.split)
        if session.member_id in known_ids:
            counts[session.split] += 1
            known.append(AuditedCrop(session.member_id, session.split, crop, digest))
            fingerprint.update(f"{session.member_id}/{session.split}/{session.id}/{digest}\n".encode())

    intervals = [
        (sessions[key].split, started, ended or latest[key])
        for key, (started, ended) in ranges.items() if key in latest
    ]
    overlaps = sum(
        left_split != right_split and max(left_start, right_start) < min(left_end, right_end)
        for (left_split, left_start, left_end), (right_split, right_start, right_end)
        in combinations(intervals, 2)
    )
    near, truncated = _near_pairs(tuple(known))
    return DatasetAudit(
        members, tuple(known), counts, session_counts, len(scan.crops) - len(known), scan.missing,
        scan.unreadable, scan.unindexed, errors, overlaps,
        sum(len(splits) > 1 for splits in hashed_splits.values()), near, truncated,
        fingerprint.hexdigest(),
    )
