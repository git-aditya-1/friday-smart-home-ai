"""Cooperative exclusive webcam ownership for local capture tools."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import gettempdir

import cv2

from smart_home_ai.config import Settings
from smart_home_ai.runtime.file_lock import lock_file


class CameraError(RuntimeError):
    """The webcam is busy, unavailable, or disconnected."""


@contextmanager
def open_camera(settings: Settings) -> Iterator[cv2.VideoCapture]:
    try:
        permit = (Path(gettempdir()) / "smart-home-ai-webcam.lock").open("a+b")
    except OSError:
        raise CameraError("Could not create the local webcam ownership lock.") from None
    with permit:
        try:
            lock_file(permit)
        except OSError:
            raise CameraError("The webcam is already in use by another SmartHome AI process.") from None
        camera = cv2.VideoCapture()
        try:
            if not camera.open(settings.camera_index):
                raise CameraError(
                    "Could not open the webcam. Check its index, Windows privacy settings, and other apps."
                )
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, settings.camera_width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.camera_height)
            yield camera
        finally:
            camera.release()
