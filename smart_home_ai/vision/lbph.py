"""Texture-histogram training and fail-closed crop prediction."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from sys import float_info
from threading import Lock
from time import perf_counter

import cv2
import numpy as np

from smart_home_ai.config import LBPHSettings
from smart_home_ai.vision.dataset_audit import AuditedCrop
from smart_home_ai.vision.faces import Image

RAW_THRESHOLD = float_info.max


class ModelError(RuntimeError):
    """A model or training operation could not safely complete."""


def stable_labels(member_ids: set[str]) -> dict[int, str]:
    labels = {}
    for member_id in sorted(member_ids):
        digest = sha256(member_id.encode("ascii")).digest()
        label = int.from_bytes(digest[:4], "big") & 0x7FFF_FFFF
        if label in labels:
            raise ModelError("Two member IDs map to the same LBPH label. Resolve this before training.")
        labels[label] = member_id
    return labels


def valid_crop(image: object, size: int) -> bool:
    return (
        isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.shape == (size, size)
    )


def fit(
    samples: tuple[AuditedCrop, ...], labels: dict[int, str],
    parameters: LBPHSettings, image_size: int,
) -> tuple[cv2.face.LBPHFaceRecognizer, float]:
    parameters.validate(image_size)
    member_labels = {member_id: label for label, member_id in labels.items()}
    if not samples or any(
        sample.split != "train" or sample.member_id not in member_labels
        or not valid_crop(sample.image, image_size) for sample in samples
    ):
        raise ModelError("LBPH requires verified grayscale training crops and matching labels.")
    images = [sample.image for sample in samples]
    targets = np.array([member_labels[sample.member_id] for sample in samples], dtype=np.int32)
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create(
            parameters.radius, parameters.neighbors, parameters.grid_x, parameters.grid_y,
            RAW_THRESHOLD,
        )
        started = perf_counter()
        recognizer.train(images, targets)
        return recognizer, perf_counter() - started
    except cv2.error:
        raise ModelError("OpenCV could not train LBPH with the verified inputs.") from None


@dataclass(frozen=True, slots=True)
class RawMatch:
    label: int
    distance: float
    latency_ms: float


def nearest(recognizer: cv2.face.LBPHFaceRecognizer, image: Image) -> RawMatch:
    try:
        started = perf_counter()
        label, distance = recognizer.predict(image)
        duration = (perf_counter() - started) * 1000
    except cv2.error:
        raise ModelError("OpenCV could not score the crop.") from None
    if label < 0 or distance < 0 or not isfinite(distance) or distance >= RAW_THRESHOLD:
        raise ModelError("LBPH did not return a valid nearest match.")
    return RawMatch(label, distance, duration)


@dataclass(frozen=True, slots=True)
class Prediction:
    label: int | None
    member_id: str | None
    member_name: str | None
    distance: float | None
    threshold: float
    accepted: bool
    version: str
    calibration_status: str
    error: str | None = None
    latency_ms: float | None = None


class Predictor:
    def __init__(
        self, recognizer: cv2.face.LBPHFaceRecognizer, labels: dict[int, str],
        names: dict[str, str], size: int, threshold: float, version: str, calibration_status: str,
    ):
        self._recognizer = recognizer
        self._labels = dict(labels)
        self._names = dict(names)
        self._size = size
        self._threshold = threshold
        self._version = version
        self._status = calibration_status
        self._lock = Lock()

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def calibration_status(self) -> str:
        return self._status

    def predict(self, crop: Image) -> Prediction:
        try:
            if not valid_crop(crop, self._size):
                raise ModelError("Expected a preprocessed uint8 grayscale crop of the model size.")
            with self._lock:
                match = nearest(self._recognizer, crop)
            member_id = self._labels.get(match.label)
            if member_id is None or member_id not in self._names:
                raise ModelError("The predicted label is not in the local registered member mapping.")
            return Prediction(
                match.label, member_id, self._names[member_id], match.distance,
                self._threshold, match.distance <= self._threshold, self._version, self._status,
                latency_ms=match.latency_ms,
            )
        except ModelError as error:
            return Prediction(
                None, None, None, None, self._threshold, False, self._version,
                self._status, str(error),
            )
