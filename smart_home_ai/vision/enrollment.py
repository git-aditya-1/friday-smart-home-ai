"""One camera worker and a browser-session lease for local dataset capture."""

import sqlite3
from dataclasses import dataclass, replace
from threading import Event, Lock, Thread
from time import monotonic
from typing import Literal

import cv2
import numpy as np

from smart_home_ai.config import MAX_ENROLLMENT_TARGET, Settings
from smart_home_ai.storage.dataset import (
    DatasetError,
    DatasetStats,
    DatasetStore,
    Split,
)
from smart_home_ai.vision.camera import CameraError, open_camera
from smart_home_ai.vision.faces import (
    FaceError,
    Image,
    assess_sample,
    detect_faces,
    face_signature,
    grayscale,
    load_detector,
)

Status = Literal["opening", "collecting", "stopping", "complete", "stopped", "expired", "error"]


@dataclass(frozen=True, slots=True)
class CaptureSnapshot:
    member_id: str
    split: Split
    target: int
    status: Status = "opening"
    message: str = "Checking dataset and opening the webcam…"
    saved: int = 0
    accepted: int = 0
    rejected: int = 0
    faces: int = 0
    frame: bytes | None = None
    latest_png: bytes | None = None
    session_id: str | None = None

    @property
    def active(self) -> bool:
        return self.status in ("opening", "collecting", "stopping")


class EnrollmentWorker:
    def __init__(self, store: DatasetStore, settings: Settings):
        self.store = store
        self.settings = settings
        self._lock = Lock()
        self._stop = Event()
        self._thread: Thread | None = None
        self._owner: str | None = None
        self._snapshot: CaptureSnapshot | None = None
        self._heartbeat = 0.0
        self._deadline = 0.0

    def start(
        self, owner: str, member_id: str, split: Split, target: int, *, consent: bool
    ) -> None:
        if not consent:
            raise DatasetError("Confirm the participant's consent before starting collection.")
        if not 1 <= target <= MAX_ENROLLMENT_TARGET:
            raise DatasetError("The collection target is outside the supported range.")
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise CameraError("A camera session is already active or releasing the webcam.")
            self._owner = owner
            self._snapshot = CaptureSnapshot(member_id, split, target)
            self._heartbeat = monotonic()
            self._deadline = self._heartbeat + 600
            self._stop.clear()
            self._thread = Thread(
                target=self._collect, args=(member_id, split, target),
                name="smarthome-enrollment", daemon=True,
            )
            try:
                self._thread.start()
            except RuntimeError:
                self._snapshot = replace(
                    self._snapshot, status="error", message="Could not start the webcam worker."
                )
                raise CameraError("Could not start the webcam worker.") from None

    def snapshot(self, owner: str, *, heartbeat: bool = False) -> CaptureSnapshot | None:
        with self._lock:
            if owner != self._owner:
                return None
            if heartbeat and self._snapshot and self._snapshot.active:
                now = monotonic()
                if now - self._heartbeat < 10:
                    self._heartbeat = now
            return self._snapshot

    def stop(self, owner: str) -> None:
        with self._lock:
            if owner == self._owner and self._snapshot and self._snapshot.active:
                self._stop.set()
                self._update(status="stopping", message="Stopping and releasing the webcam…")

    def close(self) -> None:
        with self._lock:
            self._stop.set()
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2)

    def _update(self, **changes: object) -> None:
        if self._snapshot is not None:
            self._snapshot = replace(self._snapshot, **changes)

    def _stop_reason(self) -> tuple[Status, str] | None:
        now = monotonic()
        if self._stop.is_set():
            return "stopped", "Collection stopped. Saved samples are preserved."
        if now - self._heartbeat >= 10:
            return "expired", "Browser connection expired. Start again to resume from saved samples."
        if now >= self._deadline:
            return "expired", "The ten-minute capture limit was reached. Start again to continue."
        return None

    def _collect(self, member_id: str, split: Split, target: int) -> None:
        session_id = None
        status: Status = "error"
        message = "Collection stopped unexpectedly."
        try:
            stats = self.store.stats(member_id, split)
            with self._lock:
                self._update(saved=stats.valid, latest_png=stats.latest_png)
                cancelled = self._stop_reason()
            if cancelled:
                status, message = cancelled
            elif stats.valid >= target:
                status, message = "complete", "This split already meets the selected target."
            else:
                detector = load_detector()
                with self._lock:
                    cancelled = self._stop_reason()
                if cancelled:
                    status, message = cancelled
                    return
                with open_camera(self.settings) as camera:
                    with self._lock:
                        cancelled = self._stop_reason()
                        if cancelled:
                            status, message = cancelled
                            return
                        session_id = self.store.start_session(member_id, split)
                        self._update(status="collecting", session_id=session_id)
                    status, message = self._capture(camera, detector, session_id, stats, target)
        except (CameraError, DatasetError, FaceError) as error:
            message = str(error)
            status = "error"
        except (OSError, sqlite3.Error, cv2.error):
            message = "Camera or dataset access failed. Check Windows permissions and disk space."
            status = "error"
        finally:
            if session_id:
                try:
                    self.store.finish_session(session_id, status)
                except (DatasetError, OSError, sqlite3.Error):
                    status = "error"
                    message = "Could not close capture metadata. Committed samples are preserved."
            with self._lock:
                if status == "expired":
                    self._update(latest_png=None)
                self._update(status=status, message=message, frame=None, faces=0)

    def _capture(
        self, camera: cv2.VideoCapture, detector: cv2.CascadeClassifier,
        session_id: str, stats: DatasetStats, target: int,
    ) -> tuple[Status, str]:
        saved, accepted, rejected = stats.valid, 0, 0
        last_saved = None
        signature = None
        if stats.latest_png is not None:
            previous = cv2.imdecode(np.frombuffer(stats.latest_png, np.uint8), cv2.IMREAD_GRAYSCALE)
            signature = face_signature(previous)
        while saved < target:
            with self._lock:
                cancelled = self._stop_reason()
            if cancelled:
                return cancelled
            ok, frame = camera.read()
            if not ok or frame is None:
                raise CameraError("The webcam stopped delivering frames. Check the connection and resume.")
            gray = grayscale(frame)
            boxes = detect_faces(gray, detector)
            decision = assess_sample(
                gray, boxes, self.settings.face_image_size, self.settings.enrollment,
                now=monotonic(), last_saved=last_saved, previous_signature=signature,
            )
            preview = self._preview(frame, boxes, decision.image is not None)
            with self._lock:
                cancelled = self._stop_reason()
                if cancelled:
                    return cancelled
                if decision.image is None:
                    rejected += 1
                else:
                    latest = self.store.save_sample(session_id, decision.image)
                    last_saved = monotonic()
                    signature = face_signature(decision.image)
                    saved += 1
                    accepted += 1
                    self._update(latest_png=latest)
                self._update(
                    message=decision.reason, saved=saved, accepted=accepted, rejected=rejected,
                    faces=len(boxes), frame=preview,
                )
        return "complete", "Collection target reached. The webcam has been released."

    @staticmethod
    def _preview(frame: Image, boxes: list[tuple[int, int, int, int]], accepted: bool) -> bytes | None:
        overlay = frame.copy()
        color = (50, 210, 60) if accepted else (50, 170, 245)
        for left, top, width, height in boxes:
            cv2.rectangle(overlay, (left, top), (left + width, top + height), color, 2)
        if overlay.shape[1] > 800:
            height = max(1, round(overlay.shape[0] * 800 / overlay.shape[1]))
            overlay = cv2.resize(overlay, (800, height), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return jpeg.tobytes() if ok else None
