import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from smart_home_ai.assistant import edge_speech
from smart_home_ai.assistant.runtime import Controls, Friday
from smart_home_ai.config import load_settings
from smart_home_ai.dashboard import authentication
from smart_home_ai.storage.security_events import SecurityEvents
from smart_home_ai.vision.sface import SFace, SFacePredictor


def test_mixed_sentences_use_language_appropriate_voices():
    found = edge_speech.segments(
        "The audio is ready. अब आप सुन सकते हैं। Volume kam karo.",
        "hinglish", "en-IN-NeerjaNeural", "hi-IN-SwaraNeural",
    )
    assert [voice for _, voice in found] == ["en-IN-NeerjaNeural", "hi-IN-SwaraNeural"]
    assert "Volume kam karo." in found[1][0]


def test_live_sface_rejects_below_calibrated_cutoff():
    encoder = MagicMock()
    encoder.detect.return_value = [np.array([20, 20, 100, 100, *([0] * 11)], dtype=np.float32)]
    encoder.usable = SFace.usable
    encoder.feature.return_value = np.array([0.6, 0.8])
    predictor = SFacePredictor(encoder, np.array([1.0, 0.0]), 0.7, "version", "owner", "Owner")
    _, _, rejected = predictor.observe_frame(np.zeros((150, 150, 3), np.uint8), 80)
    assert rejected.distance == pytest.approx(0.6) and not rejected.accepted
    encoder.feature.return_value = np.array([0.8, 0.6])
    _, _, accepted = predictor.observe_frame(np.zeros((150, 150, 3), np.uint8), 80)
    assert accepted.accepted and accepted.member_id == "owner"
    encoder.detect.return_value *= 2
    _, _, result = predictor.observe_frame(np.zeros((150, 150, 3), np.uint8), 80)
    assert result is None


def test_override_retires_only_after_verified_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(authentication, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(authentication, "_members", lambda monitor: {})
    store = MagicMock()
    monkeypatch.setattr(authentication, "ModelStore", lambda path: store)
    monitor = SimpleNamespace(settings=load_settings(tmp_path, {}))
    authentication._load(monitor)
    assert store.load.call_args.kwargs["live_override"] is True
    events = SecurityEvents(tmp_path / "security.sqlite3")
    events.record("recovery-blocked", "locked", "locked", "invalid-credential", None)
    authentication._load(monitor)
    assert store.load.call_args.kwargs["live_override"] is True
    events.record("recovery-granted", "locked", "granted", "authenticated", None)
    authentication._load(monitor)
    assert store.load.call_args.kwargs["live_override"] is False


def test_sface_default_waits_for_successful_login_of_same_version(tmp_path, monkeypatch):
    monkeypatch.setattr(authentication, "PROJECT_ROOT", tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    path = models / "sface-candidate.json"
    path.write_text(json.dumps({"version": "one"}), encoding="utf-8")
    settings = load_settings(tmp_path, {"FACE_BACKEND": "sface"})
    events = SecurityEvents(tmp_path / "security.sqlite3")
    assert authentication._preferred_backend(settings, events) == "lbph"
    session = SimpleNamespace(token="login", member_id="owner", version="one")
    events.record("access-granted", "locked", "granted", "authenticated", session)
    assert authentication._preferred_backend(settings, events) == "sface"
    path.write_text(json.dumps({"version": "two"}), encoding="utf-8")
    assert authentication._preferred_backend(settings, events) == "lbph"


def test_edge_playback_uses_shared_player_and_valid_session(tmp_path, monkeypatch):
    settings = load_settings(tmp_path, {})
    runtime = Friday(SimpleNamespace(settings=settings, gate=MagicMock()), MagicMock())
    runtime.owner, runtime.token = "browser", "login"
    runtime.player = MagicMock()
    synthesis = MagicMock(return_value=b"synthetic")
    monkeypatch.setattr(edge_speech, "synthesize", synthesis)
    monkeypatch.setattr("smart_home_ai.assistant.runtime.sleep", lambda seconds: None)
    runtime._turn("voice", "", 0, "login", Controls(neural_tts=True))
    assert synthesis.call_args.args[1] == "en-IN-NeerjaNeural"
    assert runtime.player.speak_mp3.call_args.args[:2] == (b"synthetic", settings.assistant.volume)
    assert runtime.diagnostics["TTS provider"] == "Edge (online)"
