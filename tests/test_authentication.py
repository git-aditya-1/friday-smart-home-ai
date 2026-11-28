from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from smart_home_ai.config import ConfigurationError, load_settings
from smart_home_ai.security.authentication import AuthorizationGate
from smart_home_ai.storage.security_events import SecurityEvents
from smart_home_ai.vision import live_authentication
from smart_home_ai.vision.camera import CameraError
from smart_home_ai.vision.faces import SampleDecision
from smart_home_ai.vision.lbph import Prediction

MATCH = Prediction(1, "member", "Synthetic Member", 12.0, 37.04, True, "version", "provisional")


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def grant(gate, clock, run, first=0):
    for sequence in range(first, first + 5):
        clock.now += 0.125
        gate.observe(run, sequence, clock.now, "accepted", MATCH)
    return gate.token()


def test_distinct_fresh_observations_and_minimum_duration():
    clock = Clock()
    gate = AuthorizationGate(clock=clock, mode="continuous")
    assert gate.token() is None
    run = gate.start()
    for sequence in range(5):
        clock.now += 0.0625
        gate.observe(run, sequence, clock.now, "accepted", MATCH)
        gate.observe(run, sequence, clock.now, "accepted", MATCH)
    assert gate.snapshot().streak == 5
    assert gate.token() is None
    clock.now += 0.25
    gate.observe(run, 5, clock.now, "accepted", MATCH)
    assert gate.token()
    clock.now += 1
    gate.observe(run, 6, clock.now - 1, "accepted", MATCH)
    assert gate.token() is None


@pytest.mark.parametrize("status", ["multiple-faces", "face-rejected", "camera-error", "model-error", "stopped"])
def test_revocation_and_old_token(status):
    clock = Clock()
    gate = AuthorizationGate(clock=clock, mode="continuous")
    run = gate.start()
    token = grant(gate, clock, run)
    assert gate.validates(token)
    clock.now += 0.125
    gate.observe(run, 5, clock.now, "accepted", MATCH)
    assert gate.token() == token
    clock.now += 0.125
    if status == "stopped":
        gate.revoke()
        gate.observe(run, 6, clock.now, "accepted", MATCH)
        run = gate.start()
    else:
        gate.observe(run, 6, clock.now, status)
    assert not gate.validates(token)
    assert not gate.test_action(token)
    if status in ("camera-error", "model-error"):
        assert grant(gate, clock, run, 7) is None
        run = gate.start()
    assert grant(gate, clock, run, 7) != token


def test_missing_face_blocks_immediately_and_expires():
    clock = Clock()
    gate = AuthorizationGate(clock=clock, mode="continuous")
    run = gate.start()
    token = grant(gate, clock, run)
    clock.now += 0.125
    gate.observe(run, 5, clock.now, "no-face")
    assert gate.snapshot().session is not None
    assert not gate.validates(token)
    for sequence in range(6, 13):
        clock.now += 0.5
        gate.observe(run, sequence, clock.now, "no-face")
    assert gate.snapshot().status == "expired"
    assert gate.snapshot().session is None


def test_identity_change_and_thread_safe_snapshot():
    clock = Clock()
    gate = AuthorizationGate(clock=clock, mode="continuous")
    run = gate.start()
    token = grant(gate, clock, run)
    with ThreadPoolExecutor(4) as pool:
        assert all(pool.map(gate.validates, [token] * 20))
    clock.now += 0.125
    gate.observe(run, 5, clock.now, "accepted", replace(MATCH, member_id="different"))
    assert gate.snapshot().streak == 1
    assert not gate.validates(token)


def test_session_survives_facial_changes_but_expires_with_browser():
    clock = Clock()
    gate = AuthorizationGate(clock=clock)
    run = gate.start("browser")
    token = grant(gate, clock, run)
    assert token
    for frame, status in enumerate(("no-face", "multiple-faces", "face-rejected"), 10):
        clock.now += 5
        gate.heartbeat("browser")
        gate.observe(run, frame, clock.now, status)
        assert gate.validates_for("browser", token)
        assert not gate.validates_for("other", token)
    clock.now += 9
    gate.heartbeat("browser")
    assert not gate.test_action(token)
    assert gate.snapshot().status == "lease-expired"


def test_authentication_mode_configuration(tmp_path):
    assert load_settings(tmp_path, {}).auth_mode == "session"
    assert load_settings(tmp_path, {"AUTH_MODE": "continuous"}).auth_mode == "continuous"
    with pytest.raises(ConfigurationError, match="AUTH_MODE"):
        load_settings(tmp_path, {"AUTH_MODE": "unknown"})


def test_camera_released_after_login_and_logout_requires_new_verification(tmp_path, monkeypatch):
    released = Event()

    class Camera:
        def read(self):
            return True, np.zeros((120, 120, 3), dtype=np.uint8)

    @contextmanager
    def fake_camera(settings):
        try:
            yield Camera()
        finally:
            released.set()

    class Predictor:
        def predict(self, image):
            return MATCH

    monkeypatch.setattr(live_authentication, "open_camera", fake_camera)
    monkeypatch.setattr(live_authentication, "load_detector", object)
    monkeypatch.setattr(live_authentication, "detect_faces", lambda *args: [(0, 0, 100, 100)])
    decision = SampleDecision("Synthetic crop", np.zeros((200, 200), dtype=np.uint8))
    monkeypatch.setattr(live_authentication, "assess_sample", lambda *args, **kwargs: decision)
    gate = AuthorizationGate(frames=2, duration=0.05)
    monitor = live_authentication.LiveMonitor(load_settings(tmp_path, {}), gate)
    assert monitor.settings.auth_mode == "session" and not gate.token()
    try:
        monitor.start("owner", Predictor())
        assert released.wait(2)
        token = gate.token()
        assert token and gate.test_action(token)
        assert monitor.snapshot("other") == (False, None, None)
        for _ in range(3):
            assert monitor.snapshot("owner")[2].session.token == token
        monitor.stop("other", "logged-out")
        assert gate.validates(token)
        monitor.stop("owner", "logged-out")
        assert gate.snapshot().status == "logged-out"
        assert not gate.test_action(token)
        monitor._thread.join(2)
        released.clear()
        monitor.start("owner", Predictor())
        assert released.wait(2)
        assert gate.token() and gate.token() != token
    finally:
        monitor.close()
    assert not gate.token()


@pytest.mark.parametrize("above_threshold", [False, True])
def test_live_monitor_distinguishes_quality_from_distance(tmp_path, monkeypatch, above_threshold):
    monitor = None
    prediction_calls = []
    frame_rendered = Event()

    class Camera:
        def read(self):
            if frame_rendered.is_set():
                monitor._stop.wait(2)
            return True, np.zeros((120, 120, 3), dtype=np.uint8)

    @contextmanager
    def fake_camera(settings):
        yield Camera()

    class Predictor:
        def predict(self, image):
            prediction_calls.append(image.shape)
            return replace(MATCH, accepted=False, distance=48)

    decision = (
        SampleDecision("Sample meets the quality checks.", np.zeros((200, 200), dtype=np.uint8), 100, 0, 80)
        if above_threshold else SampleDecision("Face is too dark.", brightness=25,
                                               clipped_fraction=0.5, blur_variance=20)
    )
    gate = AuthorizationGate()
    monitor = live_authentication.LiveMonitor(load_settings(tmp_path, {}), gate)
    monkeypatch.setattr(live_authentication, "open_camera", fake_camera)
    monkeypatch.setattr(live_authentication, "load_detector", object)
    monkeypatch.setattr(live_authentication, "detect_faces", lambda *args: [(10, 10, 100, 100)])
    monkeypatch.setattr(live_authentication, "assess_sample", lambda *args, **kwargs: decision)

    def signal_wait(seconds):
        frame_rendered.set()
        return monitor._stop.is_set()

    original_wait = monitor._stop.wait
    monkeypatch.setattr(monitor._stop, "wait", signal_wait)
    try:
        monitor.start("owner", Predictor())
        assert frame_rendered.wait(2)
        _, frame, state = monitor.snapshot("owner")
        assert state.status == "face-rejected" and state.streak == 0 and not state.authorized
        assert frame.member is None and frame.quality.image is None
        assert frame.quality.brightness == decision.brightness
        if above_threshold:
            assert prediction_calls and frame.distance == 48 and frame.threshold == MATCH.threshold
            assert "exceeds" in frame.detail
        else:
            assert not prediction_calls and frame.distance is None
            assert "too dark" in frame.detail
    finally:
        monkeypatch.setattr(monitor._stop, "wait", original_wait)
        monitor.close()


def test_sqlite_events_deduplicate_and_fail_closed(tmp_path):
    events = SecurityEvents(tmp_path / "security.sqlite3")
    clock = Clock()
    gate = AuthorizationGate(clock=clock, audit=events.record)
    token = grant(gate, clock, gate.start())
    assert gate.test_action(token)
    rows = events.recent()
    assert sum(row["event"] == "verifying" for row in rows) == 1
    assert rows[0]["event"] == "mock-allowed"
    broken = SecurityEvents(tmp_path / "missing" / "security.sqlite3")
    gate = AuthorizationGate(clock=clock, audit=broken.record)
    assert grant(gate, clock, gate.start()) is None


def test_worker_conflict_cleanup_and_unexpected_failure(tmp_path, monkeypatch):
    reading, resume, released = Event(), Event(), Event()

    class Camera:
        def read(self):
            reading.set()
            resume.wait(2)
            raise RuntimeError("Synthetic worker error")

    @contextmanager
    def fake_camera(settings):
        try:
            yield Camera()
        finally:
            released.set()

    monkeypatch.setattr(live_authentication, "open_camera", fake_camera)
    monkeypatch.setattr(live_authentication, "load_detector", object)
    gate = AuthorizationGate()
    monitor = live_authentication.LiveMonitor(load_settings(tmp_path, {}), gate)
    monitor.start("owner", None)
    try:
        assert reading.wait(2)
        assert monitor.snapshot("other") == (False, None, None)
        with pytest.raises(CameraError):
            monitor.start("other", None)
    finally:
        resume.set()
        assert released.wait(2)
        monitor._thread.join(2)
    assert gate.snapshot().status == "camera-error"
    assert gate.token() is None
