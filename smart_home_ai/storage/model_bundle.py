"""Versioned private LBPH artifacts with an atomic active-model pointer."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2

from smart_home_ai.config import LBPHSettings
from smart_home_ai.runtime.file_lock import lock_file
from smart_home_ai.vision.faces import PREPROCESSING_VERSION
from smart_home_ai.vision.lbph import (
    RAW_THRESHOLD,
    ModelError,
    Predictor,
    stable_labels,
)

MODEL_ID = re.compile(r"[a-f0-9]{32}")
DIGEST = re.compile(r"[a-f0-9]{64}")
ARTIFACTS = ("trainer.yml", "labels.json", "metrics.json")
CALIBRATION_STATUS = "provisional-genuine-only"


def preprocessing(size: int) -> dict:
    return {"version": PREPROCESSING_VERSION, "size": size, "dtype": "uint8", "color": "grayscale"}


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def _read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ModelError("A model artifact is not a JSON object.")
    return data


def reload_recognizer(
    path: Path, labels: dict[int, str], sample_count: int, parameters: LBPHSettings,
) -> cv2.face.LBPHFaceRecognizer:
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(str(path))
        actual = (recognizer.getRadius(), recognizer.getNeighbors(),
                  recognizer.getGridX(), recognizer.getGridY())
        expected = (parameters.radius, parameters.neighbors, parameters.grid_x, parameters.grid_y)
        model_labels = recognizer.getLabels().ravel()
        if (
            recognizer.empty() or actual != expected or recognizer.getThreshold() != RAW_THRESHOLD
            or len(model_labels) != sample_count or set(model_labels) != set(labels)
            or len(recognizer.getHistograms()) != sample_count
        ):
            raise ModelError("The saved recognizer does not match its configuration or labels.")
        return recognizer
    except (cv2.error, AttributeError):
        raise ModelError("OpenCV could not reload the saved recognizer.") from None


@dataclass(frozen=True, slots=True)
class LoadedModel:
    predictor: Predictor
    metadata: dict
    metrics: dict
    directory: Path
    member_ids: tuple[str, ...]


class ModelStore:
    def __init__(self, root: Path):
        self.root = root.parent.resolve() / root.name

    def _safe(self, path: Path) -> Path:
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError):
            raise ModelError("Could not resolve the private model directory.") from None
        if not path.is_relative_to(self.root) or resolved != path:
            raise ModelError("Private model paths must not use links, junctions, or external locations.")
        return path

    @contextmanager
    def training_lock(self) -> Iterator[None]:
        try:
            self._safe(self.root).mkdir(exist_ok=True)
            permit = self._safe(self.root / ".training.lock").open("a+b")
        except OSError:
            raise ModelError("Could not open the private model directory for training.") from None
        with permit:
            try:
                lock_file(permit)
            except OSError:
                raise ModelError("Another training run is already in progress.") from None
            yield

    def has_active(self) -> bool:
        return self._safe(self.root / "current.json").is_file()

    @contextmanager
    def stage(self) -> Iterator[tuple[str, Path]]:
        with TemporaryDirectory(dir=self._safe(self.root), prefix=".staging-") as folder:
            directory = Path(folder) / "bundle"
            directory.mkdir()
            yield uuid4().hex, directory

    def _manifest(self, directory: Path) -> dict:
        meta = _read_json(self._safe(directory / "model_metadata.json"))
        hashes = meta.get("artifacts")
        if not isinstance(hashes, dict) or set(hashes) != set(ARTIFACTS):
            raise ModelError("Model metadata is missing artifact hashes.")
        for name, expected in hashes.items():
            if _digest(self._safe(directory / name)) != expected:
                raise ModelError("A model artifact is missing, altered, or corrupt.")
        return meta

    def _load(
        self, directory: Path, version: str, members: Mapping[str, str], image_size: int,
        *, live_override: bool = False,
    ) -> LoadedModel:
        meta = self._manifest(directory)
        if (
            meta["schema_version"] != 1 or meta["version"] != version or meta["algorithm"] != "LBPH"
            or meta["preprocessing"] != preprocessing(image_size)
            or not isinstance(meta["dataset"]["fingerprint"], str)
            or not DIGEST.fullmatch(meta["dataset"]["fingerprint"])
            or type(meta["training_seconds"]) not in (int, float)
            or not isfinite(meta["training_seconds"]) or meta["training_seconds"] < 0
            or not isinstance(meta["trained_at"], str) or not isinstance(meta["opencv_version"], str)
        ):
            raise ModelError("The model bundle is incompatible with the current preprocessing.")
        params = LBPHSettings(**meta["hyperparameters"])
        params.validate(image_size)
        threshold = meta["threshold"]["selected"]
        cap = meta["threshold"]["configured"]
        status = meta["threshold"]["status"]
        percentile_distance = meta["threshold"]["percentile_distance"]
        if (
            type(threshold) not in (int, float) or type(cap) not in (int, float)
            or not isfinite(cap) or not 0 < cap <= 10000
            or type(percentile_distance) not in (int, float)
            or not isfinite(percentile_distance) or percentile_distance < 0
            or threshold != min(cap, percentile_distance + params.margin)
            or meta["threshold"]["margin"] != params.margin
            or meta["threshold"]["percentile"] != params.percentile
            or status != CALIBRATION_STATUS
        ):
            raise ModelError("The saved recognition threshold is invalid.")
        raw_labels = _read_json(self._safe(directory / "labels.json"))
        labels = {int(label): member_id for label, member_id in raw_labels.items()}
        member_ids = set(labels.values())
        if (
            not labels or len(raw_labels) != len(labels) or len(labels) != len(member_ids)
            or not all(isinstance(item, str) and MODEL_ID.fullmatch(item) for item in member_ids)
            or not member_ids.issubset(members) or labels != stable_labels(member_ids)
            or type(meta["registered_members"]) is not int or len(labels) != meta["registered_members"]
            or type(meta["training_images"]) is not int or meta["training_images"] < len(labels)
        ):
            raise ModelError("The saved labels do not match the local registered member mapping.")
        metrics = _read_json(self._safe(directory / "metrics.json"))
        if not all(isinstance(metrics.get(key), dict) for key in ("validation", "test", "unavailable")):
            raise ModelError("The evaluation artifact is incomplete.")
        recognizer = reload_recognizer(
            self._safe(directory / "trainer.yml"), labels, meta["training_images"], params
        )
        if live_override:
            override = self._safe(self.root / f"{version}.live-threshold.json")
            if override.exists():
                value = _read_json(override).get("threshold")
                if type(value) not in (int, float) or not 0 < value <= 10000:
                    raise ModelError("Invalid temporary live threshold.")
                threshold, status = value, "temporary uncalibrated override"
        predictor = Predictor(recognizer, labels, dict(members), image_size, threshold, version, status)
        return LoadedModel(predictor, meta, metrics, directory, tuple(sorted(member_ids)))

    def load(self, members: Mapping[str, str], image_size: int, *, live_override: bool = False) -> LoadedModel:
        try:
            pointer = self._safe(self.root / "current.json")
            if not pointer.is_file():
                raise ModelError("No published facial model is available.")
            active = _read_json(pointer)
            version = active["version"]
            if not isinstance(version, str) or not MODEL_ID.fullmatch(version):
                raise ModelError("The active model version is invalid.")
            directory = self._safe(self.root / version)
            if _digest(self._safe(directory / "model_metadata.json")) != active["metadata_sha256"]:
                raise ModelError("The active model metadata is missing or corrupt.")
            return self._load(directory, version, members, image_size, live_override=live_override)
        except (OSError, KeyError, TypeError, ValueError, OverflowError):
            raise ModelError("Could not load a consistent private model bundle.") from None

    def tested_hashes(self) -> set[str]:
        used: set[str] = set()
        for directory in self.root.iterdir():
            if not MODEL_ID.fullmatch(directory.name):
                continue
            try:
                meta = _read_json(self._safe(directory / "model_metadata.json"))
                hashes = meta["tested_hashes"]
                if not isinstance(hashes, list) or not all(
                    isinstance(item, str) and DIGEST.fullmatch(item) for item in hashes
                ):
                    raise ValueError
                used.update(hashes)
            except (OSError, ValueError, TypeError, KeyError):
                raise ModelError("Could not verify prior holdout usage. Review local model history.") from None
        return used

    def publish(
        self, directory: Path, version: str, labels: dict[int, str], metadata: dict,
        metrics: dict, members: Mapping[str, str], image_size: int,
    ) -> LoadedModel:
        try:
            _write_json(directory / "labels.json", {str(key): value for key, value in labels.items()})
            _write_json(directory / "metrics.json", metrics)
            metadata = dict(metadata, artifacts={name: _digest(directory / name) for name in ARTIFACTS})
            _write_json(directory / "model_metadata.json", metadata)
            verified = self._load(directory, version, members, image_size)
            destination = self._safe(self.root / version)
            os.rename(directory, destination)
            pointer = directory.parent / "current.json"
            _write_json(pointer, {
                "version": version, "metadata_sha256": _digest(destination / "model_metadata.json"),
            })
            os.replace(pointer, self._safe(self.root / "current.json"))
            return LoadedModel(
                verified.predictor, verified.metadata, verified.metrics, destination, verified.member_ids,
            )
        except (OSError, KeyError, TypeError, ValueError, OverflowError):
            raise ModelError("Publishing failed. The previous active model pointer was preserved.") from None
