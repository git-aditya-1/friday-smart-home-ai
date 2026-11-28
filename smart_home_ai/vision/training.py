"""Audit, fit on training crops, calibrate on validation, and freeze before testing."""

import os
import sqlite3
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

import cv2
import numpy as np

from smart_home_ai.config import LBPHSettings
from smart_home_ai.storage.dataset import SPLITS, DatasetError, DatasetStore
from smart_home_ai.storage.model_bundle import (
    CALIBRATION_STATUS,
    LoadedModel,
    ModelStore,
    preprocessing,
    reload_recognizer,
)
from smart_home_ai.vision.dataset_audit import AuditedCrop, audit_dataset
from smart_home_ai.vision.lbph import ModelError, fit, nearest, stable_labels

UNAVAILABLE = {
    "False acceptance rate": "No consented impostor test set has been evaluated.",
    "Unknown-person and true rejection rates": "No consented impostor test set has been evaluated.",
    "Overall authentication accuracy": "Requires representative genuine and impostor attempts.",
    "Multiclass precision, recall and F1": "Nearest labels on owner-only crops do not measure security.",
    "ROC, AUC and equal error rate": "Require both genuine and impostor score distributions.",
}
LIMITATIONS = [
    "Threshold selection used genuine validation crops only and is provisional.",
    "Per-crop scores do not measure webcam, detection, or session authentication latency.",
    "LBPH does not establish liveness and is vulnerable to presentation attacks.",
]


@dataclass(frozen=True, slots=True)
class Score:
    expected: int
    label: int | None = None
    distance: float | None = None
    latency_ms: float | None = None
    error: str | None = None

    def accepted(self, threshold: float) -> bool:
        return self.label == self.expected and self.distance is not None and self.distance <= threshold


def _score(recognizer, samples: tuple[AuditedCrop, ...], labels: dict[int, str]) -> list[Score]:
    reverse = {member_id: label for label, member_id in labels.items()}
    results = []
    for sample in samples:
        expected = reverse[sample.member_id]
        try:
            result = nearest(recognizer, sample.image)
            if result.label not in labels:
                raise ModelError("OpenCV returned an unmapped label.")
            results.append(Score(expected, result.label, result.distance, result.latency_ms))
        except ModelError as error:
            results.append(Score(expected, error=str(error)))
    return results


def _statistics(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "min": min(values), "max": max(values), "mean": float(np.mean(values)),
        "median": float(np.median(values)), "std": float(np.std(values)),
        "p90": float(np.percentile(values, 90)), "p95": float(np.percentile(values, 95)),
    }


def summarize_scores(scores: list[Score], threshold: float) -> dict:
    total = len(scores)
    accepted = sum(score.accepted(threshold) for score in scores)
    rejected = total - accepted
    return {
        "status": "evaluated" if total else "unavailable", "total": total,
        "accepted": accepted, "rejected": rejected,
        "genuine_acceptance_rate": accepted / total if total else None,
        "false_rejection_rate": rejected / total if total else None,
        "errors": sum(score.error is not None for score in scores),
        "distance": _statistics([score.distance for score in scores if score.distance is not None]),
        "latency_ms": _statistics([score.latency_ms for score in scores if score.latency_ms is not None]),
        "samples": [dict(asdict(score), accepted=score.accepted(threshold)) for score in scores],
    }


def select_threshold(scores: list[Score], configured: float, parameters: LBPHSettings) -> tuple[dict, list[dict]]:
    distances = [
        score.distance for score in scores
        if score.distance is not None and score.label == score.expected
    ]
    if not distances or any(score.error for score in scores):
        raise ModelError("Validation could not provide error-free scores and a correct genuine match.")
    percentile = float(np.percentile(distances, parameters.percentile))
    selected = min(configured, percentile + parameters.margin)
    policy = {
        "configured": configured, "selected": selected, "status": CALIBRATION_STATUS,
        "method": "min(configured ceiling, percentile of correctly matched validation scores + margin)",
        "percentile": parameters.percentile, "percentile_distance": percentile,
        "margin": parameters.margin, "matched_validation_samples": len(distances),
    }
    candidates = []
    for label, value in (
        ("Median genuine match", float(np.median(distances))),
        ("P90 genuine match", float(np.percentile(distances, 90))),
        ("P95 genuine match", float(np.percentile(distances, 95))),
        ("Configured ceiling", configured),
        ("Selected provisional threshold", selected),
    ):
        accepted = sum(score.accepted(value) for score in scores)
        candidates.append({
            "candidate": label, "threshold": value, "accepted": accepted, "total": len(scores),
            "acceptance_rate": accepted / len(scores),
        })
    return policy, candidates


@dataclass(frozen=True, slots=True)
class TrainingResult:
    model: LoadedModel
    reused: bool = False


def train_model(
    dataset: DatasetStore, models: ModelStore, parameters: LBPHSettings, configured: float,
    *, notify: Callable[[int, str], None] | None = None,
) -> TrainingResult:
    def update(percent: int, message: str) -> None:
        if notify is not None:
            notify(percent, message)

    parameters.validate(dataset.image_size)
    if not 0 < configured <= 10000:
        raise ModelError("The configured threshold ceiling is invalid.")
    with models.training_lock():
        try:
            update(10, "Verifying split and capture-session integrity")
            audit = audit_dataset(dataset)
            if audit.blocked:
                raise ModelError("Resolve dataset integrity or cross-split leakage before training.")
            members = {member.id: member.name for member in audit.members}
            if not members or any(
                {sample.member_id for sample in audit.split(split)} != set(members) for split in SPLITS
            ):
                raise ModelError("Each registered member needs verified training, validation, and test crops.")
            hyperparameters = asdict(parameters)
            if models.has_active():
                try:
                    current = models.load(members, dataset.image_size)
                except ModelError:
                    current = None
                if current is not None and all((
                    current.metadata["dataset"]["fingerprint"] == audit.fingerprint,
                    current.metadata["hyperparameters"] == hyperparameters,
                    current.metadata["threshold"]["configured"] == configured,
                    current.metadata["opencv_version"] == cv2.__version__,
                )):
                    update(100, "Reused the saved result for unchanged inputs")
                    return TrainingResult(current, reused=True)

            used_test_hashes = models.tested_hashes()
            labels = stable_labels(set(members))
            train = audit.split("train")
            with models.stage() as (version, directory):
                update(30, "Fitting OpenCV LBPH on training crops only")
                recognizer, elapsed = fit(train, labels, parameters, dataset.image_size)
                artifact = directory / "trainer.yml"
                recognizer.write(str(artifact))
                with artifact.open("r+b") as stream:
                    os.fsync(stream.fileno())
                reloaded = reload_recognizer(artifact, labels, len(train), parameters)

                update(55, "Scoring validation crops and freezing a provisional threshold")
                validation = _score(reloaded, audit.split("validation"), labels)
                policy, candidates = select_threshold(validation, configured, parameters)
                selected = policy["selected"]
                validation_metrics = dict(summarize_scores(validation, selected), candidates=candidates)

                update(75, "Checking whether the independent test split is fresh")
                test = audit.split("test")
                used_sessions = {sample.crop.session_id for sample in test if sample.digest in used_test_hashes}
                fresh = tuple(sample for sample in test if sample.crop.session_id not in used_sessions)
                if {sample.member_id for sample in fresh} != set(members):
                    test_metrics = dict(
                        summarize_scores([], selected), status="fresh-holdout-required",
                        reason="Collect a fresh test session for each member whose holdout was already scored.",
                    )
                    hashes = set()
                else:
                    test_metrics = summarize_scores(_score(reloaded, fresh, labels), selected)
                    hashes = {sample.digest for sample in fresh}
                test_metrics["excluded_previously_used"] = len(test) - len(fresh)
                metrics = {
                    "validation": validation_metrics, "test": test_metrics,
                    "unavailable": UNAVAILABLE, "limitations": LIMITATIONS,
                }
                metadata = {
                    "schema_version": 1, "version": version, "algorithm": "LBPH",
                    "trained_at": datetime.now(UTC).isoformat(),
                    "opencv_version": cv2.__version__, "training_seconds": elapsed,
                    "training_images": len(train), "registered_members": len(members),
                    "hyperparameters": hyperparameters, "preprocessing": preprocessing(dataset.image_size),
                    "threshold": policy, "dataset": audit.summary(), "tested_hashes": sorted(hashes),
                }
                update(90, "Verifying and publishing the versioned private model bundle")
                saved = models.publish(directory, version, labels, metadata, metrics, members, dataset.image_size)
                update(100, "Published and verified the model")
                return TrainingResult(saved)
        except (OSError, sqlite3.Error, DatasetError, cv2.error):
            raise ModelError("Could not complete local training. Check dataset access and disk permissions.") from None
