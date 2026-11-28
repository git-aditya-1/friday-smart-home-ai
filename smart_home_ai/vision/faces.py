"""Shared Haar detection and grayscale face cropping for LBPH."""

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

from smart_home_ai.config import EnrollmentSettings

Image: TypeAlias = NDArray[np.uint8]
FaceBox: TypeAlias = tuple[int, int, int, int]
PREPROCESSING_VERSION = "haar-gray-resize-v1"


class FaceError(ValueError):
    """A frame or crop is unsuitable for processing."""


def load_detector() -> cv2.CascadeClassifier:
    path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(path))
    if detector.empty():
        raise FaceError("Could not load the bundled Haar Cascade.")
    return detector


def grayscale(image: Image) -> Image:
    if image.dtype != np.uint8 or image.size == 0:
        raise FaceError("Invalid image dimensions or pixel format.")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise FaceError("Expected a grayscale or BGR image.")


def detect_faces(gray: Image, detector: cv2.CascadeClassifier) -> list[FaceBox]:
    boxes = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    return [(int(left), int(top), int(width), int(height)) for left, top, width, height in boxes]


def _crop(gray: Image, box: FaceBox, margin: int = 0) -> Image:
    left, top, width, height = box
    rows, columns = gray.shape
    if width <= 0 or height <= 0:
        raise FaceError("Invalid face dimensions.")
    if left < margin or top < margin or left + width > columns - margin or top + height > rows - margin:
        raise FaceError("Move your face away from the edge of the frame.")
    return gray[top:top + height, left:left + width]


def _resize(crop: Image, size: int) -> Image:
    if size <= 0:
        raise FaceError("Invalid target image size.")
    interpolation = cv2.INTER_AREA if min(crop.shape) > size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interpolation)


def preprocess_face(image: Image, box: FaceBox, size: int) -> Image:
    """Return a fixed-size uint8 grayscale crop without per-image equalization."""
    return _resize(_crop(grayscale(image), box), size)


def face_signature(image: Image) -> Image:
    return cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)


@dataclass(frozen=True, slots=True)
class SampleDecision:
    reason: str
    image: Image | None = None
    brightness: float | None = None
    clipped_fraction: float | None = None
    blur_variance: float | None = None


def assess_sample(
    gray: Image,
    boxes: list[FaceBox],
    size: int,
    settings: EnrollmentSettings,
    *,
    now: float,
    last_saved: float | None = None,
    previous_signature: Image | None = None,
) -> SampleDecision:
    if not boxes:
        return SampleDecision("No face detected.")
    if len(boxes) != 1:
        return SampleDecision("Multiple faces detected. Only the selected member should be in frame.")
    box = boxes[0]
    if min(box[2:]) < settings.min_face_pixels:
        return SampleDecision("Face is too small. Move closer.")
    try:
        crop = _crop(grayscale(gray), box, settings.edge_margin)
    except FaceError as error:
        return SampleDecision(str(error))
    brightness = float(crop.mean())
    clipped = float(np.mean((crop <= 8) | (crop >= 247)))
    blur = float(cv2.Laplacian(crop, cv2.CV_64F).var())
    measurements = {"brightness": brightness, "clipped_fraction": clipped, "blur_variance": blur}
    if brightness < settings.min_brightness:
        return SampleDecision("Face is too dark. Add soft light from the front.", **measurements)
    if brightness > settings.max_brightness:
        return SampleDecision("Face is overexposed. Reduce direct light.", **measurements)
    if clipped > settings.max_clipped_fraction:
        return SampleDecision("Too much of the face is in shadow or clipped highlights.", **measurements)
    if blur < settings.min_blur_variance:
        return SampleDecision("Face is blurry. Hold still and check camera focus.", **measurements)
    if last_saved is not None and now - last_saved < settings.min_sample_interval:
        return SampleDecision("Waiting for the minimum capture interval.")
    image = preprocess_face(gray, box, size)
    if previous_signature is not None:
        difference = cv2.absdiff(face_signature(image), previous_signature).mean()
        if difference < settings.min_sample_difference:
            return SampleDecision("Too similar to the last sample. Change angle, distance, or expression.")
    return SampleDecision("Sample meets the quality checks.", image, **measurements)
