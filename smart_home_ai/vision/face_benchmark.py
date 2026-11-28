"""Offline one-owner comparison on newly consented, session-separated frames."""

import argparse
import json
import os
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time
from uuid import uuid4

import cv2
import numpy as np

from smart_home_ai.config import PROJECT_ROOT, load_settings
from smart_home_ai.storage.dataset import DatasetStore
from smart_home_ai.storage.model_bundle import ModelStore
from smart_home_ai.vision.faces import (
    assess_sample,
    detect_faces,
    grayscale,
    load_detector,
)
from smart_home_ai.vision.lbph import ModelError
from smart_home_ai.vision.sface import WEIGHTS, SFace, unit

SPLITS = ("train", "validation", "test")


def resolve_local(root, value):
    relative = Path(value)
    if relative.anchor or ".." in relative.parts:
        raise ValueError("Benchmark paths must be relative to the private benchmark directory.")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Benchmark paths must refer to local files inside the private benchmark directory.")
    return path


def load_manifest(root):
    records = json.loads(resolve_local(root, "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty array of labeled frames.")
    sessions, identities, paths = {}, {}, set()
    groups = set()
    for record in records:
        split, session, subject = (record.get(key) for key in ("split", "session", "subject"))
        owner = record.get("genuine")
        if (split not in SPLITS or not isinstance(session, str) or not session or not isinstance(subject, str)
                or not subject or type(owner) is not bool or (split == "train" and not owner)):
            raise ValueError("Invalid split, subject, or session annotation.")
        if sessions.setdefault(session, (split, subject)) != (split, subject):
            raise ValueError("A capture session cannot be shared between splits or subjects.")
        label = owner, None if owner else split
        if identities.setdefault(subject, label) != label:
            raise ValueError("Unknown people must be separate between validation and testing.")
        path = resolve_local(root, record["image"])
        if path in paths:
            raise ValueError("A frame was listed more than once.")
        paths.add(path)
        groups.add((split, owner))
        yield split, owner, str(record.get("condition", "unspecified"))[:60], path
    if sum(owner for owner, _ in identities.values()) != 1 or groups != {
        ("train", True), ("validation", True), ("validation", False), ("test", True), ("test", False),
    }:
        raise ValueError("Supply one owner and genuine plus unknown frames for validation and testing.")


def calibrate(validation):
    positive = [score for genuine, score in validation if genuine and score is not None]
    negative = [score for genuine, score in validation if not genuine and score is not None]
    if not positive or not negative:
        raise ValueError("Validation must yield usable owner and impostor embeddings.")
    cutoff = float(np.nextafter(max(negative), np.inf))
    if not any(score >= cutoff for score in positive):
        raise ValueError("Validation cannot separate any owner scores from the closest impostor.")
    return cutoff


def summarize(outcomes):
    groups = defaultdict(list)
    for genuine, accepted, condition, elapsed, scored in outcomes:
        groups["all"].append((genuine, accepted, elapsed, scored))
        groups[f"condition: {condition}"].append((genuine, accepted, elapsed, scored))
    results = {}
    for label, rows in groups.items():
        positive = sum(genuine for genuine, *_ in rows)
        negative = len(rows) - positive
        accepted_owner = sum(genuine and accepted for genuine, accepted, *_ in rows)
        accepted_unknown = sum(not genuine and accepted for genuine, accepted, *_ in rows)
        results[label] = {
            "genuine": positive, "unknown": negative,
            "genuine_acceptance": accepted_owner / positive if positive else None,
            "false_rejection": (positive - accepted_owner) / positive if positive else None,
            "false_acceptance": accepted_unknown / negative if negative else None,
            "unscored": sum(not row[3] for row in rows),
            "scored_genuine": sum(genuine and scored for genuine, _, _, scored in rows),
            "scored_unknown": sum(not genuine and scored for genuine, _, _, scored in rows),
            "median_pipeline_ms": float(np.median([row[2] for row in rows])) * 1000,
        }
    return results


def working_set():
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD), ("faults", wintypes.DWORD),
            ("peak", ctypes.c_size_t), ("current", ctypes.c_size_t),
            *((name, ctypes.c_size_t) for name in (
                "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile",
            )),
        ]

    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = wintypes.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    query.restype = wintypes.BOOL
    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    if query(handle(), ctypes.byref(counters), counters.size):
        return {"current_mib": counters.current / 1024**2, "process_peak_mib": counters.peak / 1024**2}
    return None


def evaluate(records, sface, baseline, settings, *, candidate=None):
    detector = load_detector()
    seen = set()
    training = []
    validation = []
    candidates, lbph = [], []
    cutoff = None
    centroid = None
    cpu_start = process_time()
    for split, genuine, condition, path in sorted(records, key=lambda row: SPLITS.index(row[0])):
        if split != "train" and centroid is None:
            if not training:
                raise ValueError("Owner training yielded no single-face embeddings.")
            centroid = unit(np.mean(training, axis=0))
        if split == "test" and cutoff is None:
            cutoff = calibrate(validation)
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unreadable benchmark image.")
        digest = sha256(np.asarray(image.shape).tobytes() + image.tobytes()).digest()
        if digest in seen:
            raise ValueError("Benchmark contains duplicate decoded frames.")
        seen.add(digest)
        started = perf_counter()
        embedding = sface.embed(image, settings.enrollment.min_face_pixels)
        if split == "train":
            if embedding is not None:
                training.append(embedding)
            continue
        score = None if embedding is None else float(centroid @ embedding)
        if split == "validation":
            validation.append((genuine, score))
            continue
        candidates.append((genuine, score is not None and score >= cutoff, condition,
                           perf_counter() - started, score is not None))
        started = perf_counter()
        gray = grayscale(image)
        crop = assess_sample(gray, detect_faces(gray, detector), settings.face_image_size,
                             settings.enrollment, now=0)
        predicted = baseline.predict(crop.image) if crop.image is not None else None
        lbph.append((genuine, bool(predicted and predicted.accepted), condition,
                     perf_counter() - started, bool(predicted and not predicted.error)))
    report = {"sface_cosine_cutoff": cutoff, "validation_count": len(validation),
            "sface": summarize(candidates), "saved_lbph": summarize(lbph),
            "lbph_cutoff": baseline.threshold, "total_cpu_seconds": process_time() - cpu_start,
            "windows_working_set": working_set()}
    if candidate is not None:
        candidate.update(
            centroid=centroid.tolist(), cutoff=cutoff, comparison=report,
            usable_training=len(training),
            usable_genuine_validation=sum(genuine and score is not None for genuine, score in validation),
            usable_unknown_validation=sum(not genuine and score is not None for genuine, score in validation),
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-trial", action="store_true", help="Save a passing candidate for explicit trial login.")
    args = parser.parse_args()
    try:
        root = (PROJECT_ROOT / "dataset" / "recovery-benchmark").resolve(strict=True)
        settings = load_settings()
        members = DatasetStore(PROJECT_ROOT / "dataset", settings.face_image_size).members()
        known = {member.id: member.name for member in members if member.unknown_split is None}
        model = ModelStore(PROJECT_ROOT / "models").load(known, settings.face_image_size)
        if len(known) != 1 or len(model.member_ids) != 1:
            raise ValueError("This benchmark supports the single enrolled owner only.")
        records = list(load_manifest(root))
        extractor = SFace(PROJECT_ROOT / "models" / "opencv-zoo")
        candidate = {"schema": 1, "version": uuid4().hex, "member_id": next(iter(known)), "weights": WEIGHTS}
        report = evaluate(records, extractor, model.predictor, settings, candidate=candidate)
        print(json.dumps(report, indent=2))
        if args.publish_trial:
            test = report["sface"]["all"]
            counts = [candidate[key] for key in ("usable_training", "usable_genuine_validation",
                                                 "usable_unknown_validation")]
            if (min([*counts, test["scored_genuine"], test["scored_unknown"]]) < 10 or
                    test["false_acceptance"] != 0 or not test["genuine_acceptance"]):
                parser.exit(1, "Trial withheld. Need ten usable samples per calibration group, "
                            "ten scored attempts per test group, zero test false accepts and genuine access.\n")
            destination = PROJECT_ROOT / "models" / "sface-candidate.json"
            staging = destination.with_suffix(f".{candidate['version']}.tmp")
            staging.write_text(json.dumps(candidate, allow_nan=False), encoding="utf-8")
            os.replace(staging, destination)
            print("Published the calibrated candidate for explicit SFace trial login.")
    except (OSError, ModelError, cv2.error, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Benchmark unavailable ({type(error).__name__}). Check private inputs, annotations and models.\n")


if __name__ == "__main__":
    main()
