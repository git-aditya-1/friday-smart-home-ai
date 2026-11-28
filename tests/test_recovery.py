import hashlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from smart_home_ai.config import load_settings
from smart_home_ai.security import recovery
from smart_home_ai.security.authentication import AuthorizationGate
from smart_home_ai.security.recovery import RecoveryStore
from smart_home_ai.storage.security_events import SecurityEvents
from smart_home_ai.vision.live_authentication import LiveMonitor


@pytest.fixture
def credential(tmp_path, monkeypatch):
    monkeypatch.setattr(recovery, "_derive", lambda secret, salt: hashlib.sha256(salt + secret).digest())
    current = [100.0]
    store = RecoveryStore(tmp_path / "recovery.sqlite3", lambda: current[0])
    return store, current


def test_scrypt_real_round_trip():
    salt = b"0123456789abcdef"
    output = recovery._derive(b"test only", salt)
    assert len(output) == 32
    assert output != recovery._derive(b"test only", salt[::-1])


def test_recovery_provision_and_persistent_throttle(credential):
    store, current = credential
    assert store.verify("anything") == (None, "not-configured")
    password = "a test password longer than fourteen characters"
    store.provision("owner", password)
    assert password.encode() not in store.path.read_bytes()
    with pytest.raises(ValueError, match="Already provisioned"):
        store.provision("intruder", password)
    for _ in range(3):
        assert store.verify("wrong") == (None, "invalid-credential")
    reopened = RecoveryStore(store.path, lambda: current[0])
    assert reopened.verify(password) == (None, "rate-limited")
    current[0] += 5
    assert reopened.verify(password) == ("owner", "verified")


def test_recovery_uses_existing_gate_without_camera(tmp_path, credential, monkeypatch):
    store, current = credential
    password = "a test password longer than fourteen characters"
    store.provision("owner", password)
    events = SecurityEvents(tmp_path / "security.sqlite3")
    gate = AuthorizationGate(clock=lambda: current[0], audit=events.record)
    monitor = LiveMonitor(load_settings(tmp_path, {}), gate)
    camera = MagicMock()
    monkeypatch.setattr("smart_home_ai.vision.live_authentication.open_camera", camera)
    assert monitor.recover("browser", "wrong", store, {"owner": "Owner"}, events) == "denied"
    assert monitor.recover("browser", password, store, {"owner": "Owner"}, events) == "granted"
    token = gate.token()
    assert gate.validates_for("browser", token)
    assert monitor.snapshot("browser")[2].session.method == "recovery"
    assert monitor.snapshot("other") == (False, None, None)
    assert monitor.recover("other", password, store, {"owner": "Owner"}, events) == "busy"
    monitor.stop("browser", "logged-out")
    assert not gate.test_action(token)
    camera.assert_not_called()
    labels = {row["event"] for row in events.recent()}
    assert {"recovery-granted", "recovery-blocked", "logged-out"} <= labels


def test_recovery_fails_closed_without_current_member(tmp_path):
    store = SimpleNamespace(verify=lambda _: ("removed", "verified"))
    gate = AuthorizationGate()
    monitor = LiveMonitor(load_settings(tmp_path, {}), gate)
    assert monitor.recover("browser", "test", store, {}, MagicMock()) == "denied"
    assert gate.token() is None
