"""Explicitly started camera monitoring with a browser lease."""

from dataclasses import dataclass
from threading import Event, Lock, Thread
from time import monotonic, perf_counter

import cv2

from smart_home_ai.config import Settings
from smart_home_ai.security.authentication import AuthorizationGate
from smart_home_ai.vision.camera import CameraError, open_camera
from smart_home_ai.vision.faces import (
    SampleDecision,
    assess_sample,
    detect_faces,
    grayscale,
    load_detector,
)
from smart_home_ai.vision.lbph import Predictor
from smart_home_ai.vision.sface import SFacePredictor


@dataclass(frozen=True, slots=True)
class LiveFrame:
    jpg: bytes
    faces: int
    status: str
    detail: str
    member: str | None
    distance: float | None
    capture_fps: float
    recognition_fps: float
    inference_ms: float | None
    processing_ms: float
    quality: SampleDecision
    threshold: float | None
    score_label: str = "Raw LBPH distance"


class LiveMonitor:
    def __init__(self, settings: Settings, gate: AuthorizationGate):
        self.settings, self.gate = settings, gate
        self._lock = Lock()
        self._stop = Event()
        self._thread: Thread | None = None
        self._owner = None
        self._heartbeat = 0.0
        self._frame: LiveFrame | None = None

    def start(self, owner: str, predictor: Predictor | SFacePredictor) -> None:
        with self._lock:
            if self.gate.token() or (self._thread and self._thread.is_alive()):
                raise CameraError("A monitoring session still owns or is releasing the camera.")
            self._owner, self._heartbeat, self._frame = owner, monotonic(), None
            self._stop.clear()
            run = self.gate.start(owner)
            self._thread = Thread(target=self._capture, args=(run, predictor), daemon=True)
            try:
                self._thread.start()
            except RuntimeError:
                self.gate.revoke("camera-error", run=run)
                raise CameraError("Could not start the camera worker.") from None

    def snapshot(self, owner: str):
        with self._lock:
            if owner != self._owner:
                return False, None, None
            state = self.gate.snapshot()
            active = state.authorized or bool(
                self._thread and self._thread.is_alive() and not self._stop.is_set()
            )
            if active and monotonic() - self._heartbeat < 8:
                self._heartbeat = monotonic()
                self.gate.heartbeat(owner)
            return active, self._frame, self.gate.snapshot()

    def recover(self, owner, password, store, members, events):
        with self._lock:
            if self.gate.token() or (self._thread and self._thread.is_alive()):
                return "busy"
        member_id, reason = store.verify(password)
        if member_id not in members:
            events.record("recovery-blocked", "locked", "locked",
                          "identity-unavailable" if member_id else reason, None)
            return "rate-limited" if reason == "rate-limited" else "denied"
        with self._lock:
            if self._thread and self._thread.is_alive():
                return "busy"
            if not self.gate.recover(owner, member_id, members[member_id]):
                return "denied"
            self._owner, self._heartbeat, self._frame = owner, monotonic(), None
            self._stop.clear()
            return "granted"

    def stop(self, owner: str, reason: str = "stopped") -> None:
        with self._lock:
            if owner == self._owner:
                self._stop.set()
                self._frame = None
                self.gate.revoke(reason)

    def close(self) -> None:
        self.stop(self._owner)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)

    def _capture(self, run: str, predictor: Predictor | SFacePredictor) -> None:
        outcome = "camera-error"
        try:
            embedding = isinstance(predictor, SFacePredictor)
            detector = None if embedding else load_detector()
            with open_camera(self.settings) as camera:
                started = perf_counter()
                sequence = predictions = 0
                inference_total = 0.0
                while not self._stop.is_set():
                    if monotonic() - self._heartbeat >= 8:
                        outcome = "lease-expired"
                        break
                    tick = perf_counter()
                    ok, frame = camera.read()
                    captured = monotonic()
                    if captured - self._heartbeat >= 8:
                        outcome = "lease-expired"
                        self.gate.revoke(outcome, run=run)
                        break
                    if not ok or frame is None:
                        outcome = "camera-error"
                        self.gate.revoke(outcome, run=run)
                        break
                    sequence += 1
                    if embedding:
                        boxes, decision, prediction = predictor.observe_frame(
                            frame, self.settings.enrollment.min_face_pixels,
                        )
                    else:
                        gray = grayscale(frame)
                        boxes = detect_faces(gray, detector)
                        decision = assess_sample(
                            gray, boxes, self.settings.face_image_size, self.settings.enrollment, now=captured,
                        )
                        prediction = predictor.predict(decision.image) if decision.image is not None else None
                    if prediction is not None:
                        inference_total += prediction.latency_ms or 0
                        predictions += 1
                    if prediction and prediction.error:
                        outcome = "model-error"
                        self.gate.revoke(outcome, run=run)
                        break
                    accepted = bool(prediction and prediction.accepted)
                    status = ("accepted" if accepted else "no-face" if not boxes else
                              "multiple-faces" if len(boxes) > 1 else "face-rejected")
                    detail = f"Recognition skipped. {decision.reason}"
                    if prediction is not None:
                        detail = (
                            "Distance is within the saved threshold. Stable verification is required."
                            if accepted else "LBPH distance exceeds the saved threshold."
                        )
                        if embedding:
                            detail = ("Similarity meets the calibrated cutoff." if accepted
                                      else "Similarity is below the calibrated cutoff.")
                    self.gate.observe(run, sequence, captured, status, prediction)
                    if self.gate.mode == "session" and self.gate.snapshot().authorized:
                        outcome = "verified"
                        break
                    for left, top, width, height in boxes:
                        color = (40, 200, 50) if accepted else (40, 40, 220)
                        cv2.rectangle(frame, (left, top), (left + width, top + height), color, 2)
                    encoded, jpeg = cv2.imencode(".jpg", frame)
                    elapsed = perf_counter() - started
                    with self._lock:
                        if self._stop.is_set():
                            break
                        if encoded:
                            self._frame = LiveFrame(
                                jpeg.tobytes(), len(boxes), status, detail,
                                prediction.member_name if accepted else None,
                                prediction.distance if prediction else None,
                                sequence / elapsed, predictions / elapsed,
                                inference_total / predictions if predictions else None,
                                1000 * (perf_counter() - tick),
                                SampleDecision(
                                    decision.reason, brightness=decision.brightness,
                                    clipped_fraction=decision.clipped_fraction,
                                    blur_variance=decision.blur_variance,
                                ),
                                prediction.threshold if prediction is not None else None,
                                "SFace cosine similarity" if embedding else "Raw LBPH distance",
                            )
                    self._stop.wait(0.06)
                if self._stop.is_set():
                    outcome = "stopped"
            if outcome == "verified":
                with self._lock:
                    self._frame = None
                while not self._stop.wait(0.1) and self.gate.snapshot().authorized:
                    pass
                outcome = "stopped"
        except CameraError:
            outcome = "camera-unavailable"
        except (cv2.error, RuntimeError, ValueError, OSError, TypeError, AttributeError):
            outcome = "camera-error"
        finally:
            self.gate.revoke(outcome, run=run)
            with self._lock:
                self._frame = None
