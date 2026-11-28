import wave
from dataclasses import replace
from io import BytesIO
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from smart_home_ai.assistant import agent, audio
from smart_home_ai.assistant.runtime import Controls, Friday
from smart_home_ai.config import ConfigurationError, load_settings
from smart_home_ai.dashboard import authentication, friday
from smart_home_ai.diagnostics.microphone import _wav
from smart_home_ai.security.authentication import AuthorizationGate
from smart_home_ai.storage.security_events import SecurityEvents
from smart_home_ai.vision.lbph import Prediction
from smart_home_ai.vision.live_authentication import LiveMonitor


@pytest.fixture
def settings(tmp_path):
    return load_settings(tmp_path, {})


def test_identity_and_config(settings, tmp_path):
    assert settings.assistant.name == "FRIDAY"
    assert settings.assistant.voice == "Microsoft Zira"
    with pytest.raises(ConfigurationError):
        load_settings(tmp_path, {"ASSISTANT_AUTO_GREET": "sometimes"})
    with pytest.raises(ConfigurationError):
        load_settings(tmp_path, {"ASSISTANT_VOLUME": "2"})


def test_voice_selection_and_wake_phrases(settings):
    voices = [SimpleNamespace(name="Microsoft David", gender="male", id="male"),
              SimpleNamespace(name="Microsoft Zira Desktop", gender="female", id="female")]
    assert audio.select_voice(voices, "Microsoft Zira") == "female"
    with pytest.raises(ValueError):
        audio.select_voice(voices[:1], "Microsoft Zira")
    for prefix in ["Hey Friday", "FRIDAY", "Okay Friday"]:
        assert agent.wake_text(prefix + ", play music", settings.assistant) == "play music"
    assert agent.wake_text("Fridayish", settings.assistant) is None


def test_tools_and_offline_multiple(settings):
    gate = MagicMock()
    gate.dispatch.side_effect = lambda token, action: action()

    def execute(name, args):
        return agent.dispatch(gate, "session", name, args, "simulation", lambda: True)

    answer = agent.converse(settings, [], "Friday, turn on the light and play music", lambda: True, execute)
    assert "Fallback mode" in answer.text and answer.text.count("Mock request") == 2
    for name, args in (("unknown", {}), ("play_music", {"file": "path"}),
                       ("set_music_volume", {"percent": True}), ("set_music_volume", {"percent": 101})):
        assert execute(name, args)["status"] == "invalid"
    assert gate.dispatch.call_count == 2
    gate.dispatch.return_value = None
    gate.dispatch.side_effect = None
    with pytest.raises(agent.Cancelled):
        execute("play_music", {})


def test_whisper_result_and_revocation(settings, monkeypatch):
    settings = replace(settings, groq_api_key="synthetic")
    context = MagicMock()
    create = context.__enter__.return_value.audio.transcriptions.create
    create.return_value.text = "synthetic request"
    monkeypatch.setattr(agent, "_client", lambda settings: context)
    wav = _wav(np.ones((1600, 1), np.int16), 16000)
    assert agent.transcribe(settings, wav, lambda: True).text == "synthetic request"
    with pytest.raises(agent.Cancelled):
        agent.transcribe(settings, wav, lambda: False)
    assert create.call_count == 1
    with pytest.raises(agent.Cancelled):
        agent.transcribe(settings, wav, iter([True, True, False]).__next__)


def test_llm_revocation_drops_tool_calls(settings, monkeypatch):
    settings = replace(settings, groq_api_key="synthetic")
    client = MagicMock()
    monkeypatch.setattr(agent, "_client", lambda settings: client)
    execute = MagicMock()
    with pytest.raises(agent.Cancelled):
        agent.converse(settings, [], "play music", iter([True, True, False]).__next__, execute)
    execute.assert_not_called()


def test_logout_discards_inflight_response_after_new_login(settings, monkeypatch):
    settings = replace(settings, groq_api_key="synthetic")
    times = [0.0]
    gate = AuthorizationGate(frames=2, duration=0.125, clock=lambda: times[0])
    match = Prediction(0, "stable-member", "Synthetic", 12.0, 37.0, True, "model", "provisional")

    def login():
        run = gate.start("owner")
        for sequence in range(2):
            times[0] += 0.125
            gate.observe(run, sequence, times[0], "accepted", match)
        return gate.token()

    original = login()
    assert original
    context = MagicMock()
    create = context.__enter__.return_value.chat.completions.create

    def logout_during_request(**_):
        gate.revoke("logged-out")
        assert login() != original
        call = SimpleNamespace(function=SimpleNamespace(name="play_music", arguments="{}"))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))])

    create.side_effect = logout_during_request
    monkeypatch.setattr(agent, "_client", lambda settings: context)
    execute = MagicMock()
    with pytest.raises(agent.Cancelled):
        agent.converse(settings, [], "play music", lambda: gate.validates(original), execute)
    execute.assert_not_called()
    assert not gate.test_action(original)


def test_worker_session_and_microphone_isolation(settings, monkeypatch):
    gate = MagicMock()
    gate.validates.side_effect = lambda token: token == "first"
    runtime = Friday(SimpleNamespace(settings=settings, gate=gate), MagicMock())
    spoken = Event()
    monkeypatch.setattr(audio, "speak", lambda *args: spoken.set())
    capture = MagicMock()
    monkeypatch.setattr(audio, "capture", capture)
    session = SimpleNamespace(token="first", member_id="member", name="Synthetic")
    state = SimpleNamespace(session=session, authorized=True)
    try:
        runtime.heartbeat("owner", state, Controls())
        thread = runtime.thread
        assert spoken.wait(2)
        runtime.heartbeat("owner", state, Controls())
        assert runtime.thread is thread
        assert len(runtime.snapshot("owner", "first")[1]) == 1
        spoken.clear()
        runtime.heartbeat("owner", state, Controls(mode="wake"))
        assert len(runtime.snapshot("owner", "first")[1]) == 1
        assert runtime.submit("owner", "first", "clear")
        assert runtime.snapshot("owner", "first")[1] == ()
        assert not spoken.wait(0.2)
        assert runtime.snapshot("other", "first")[1] == ()
        assert not runtime.submit("owner", "first", "listen")
        gate.validates.side_effect = lambda token: token == "second"
        session.token = "second"
        runtime.heartbeat("owner", state, Controls())
        assert spoken.wait(2)
        assert len(runtime.snapshot("owner", "second")[1]) == 1
        assert not runtime.submit("owner", "first", "typed", "stale")
        capture.assert_not_called()
    finally:
        runtime.close()
    assert not runtime.thread.is_alive()


@pytest.mark.parametrize("signal", ["silence", "continuous", "ends"])
def test_bounded_capture_with_fake_stream(settings, monkeypatch, signal):
    settings = replace(settings, assistant=replace(settings.assistant, max_recording_seconds=1,
                                                   silence_seconds=0.2))
    stream = MagicMock()
    stream.read_available = 800
    calls = []

    def read(size):
        calls.append(size)
        voiced = signal == "continuous" or (signal == "ends" and len(calls) <= 5)
        samples = np.zeros((size, 1), dtype=np.int16)
        if voiced:
            samples[::2] = 4000
        return samples, False

    stream.read.side_effect = read
    device = MagicMock()
    device.default.device = (0, 0)
    device.query_devices.return_value = {"default_samplerate": 16000}
    device.InputStream.return_value.__enter__.return_value = stream
    monkeypatch.setattr(audio, "_supported", lambda *args: True)
    wav = audio._capture(device, settings, lambda: True, lambda *args: None)
    device.InputStream.return_value.__exit__.assert_called_once()
    if signal == "silence":
        assert wav is None
    else:
        with wave.open(BytesIO(wav), "rb") as recording:
            assert recording.getnframes() == (16000 if signal == "continuous" else 7200)


def test_llm_multiple_tools_recheck_between_calls(settings, monkeypatch):
    settings = replace(settings, groq_api_key="synthetic")
    client = MagicMock()
    create = client.__enter__.return_value.chat.completions.create
    calls = [SimpleNamespace(function=SimpleNamespace(name=name, arguments="{}"))
             for name in ("turn_light_on", "play_music")]
    create.return_value.choices = [SimpleNamespace(message=SimpleNamespace(tool_calls=calls))]
    monkeypatch.setattr(agent, "_client", lambda settings: client)
    completed = []

    def execute(name, args):
        completed.append(name)
        return {"message": "mock"}

    with pytest.raises(agent.Cancelled):
        agent.converse(settings, [], "two tools", lambda: not completed, execute)
    assert completed == ["turn_light_on"]


def test_microphone_revoked_during_read_releases_stream(settings, monkeypatch):
    device = MagicMock()
    device.default.device = (0, 0)
    device.query_devices.return_value = {"default_samplerate": 16000}
    stream = device.InputStream.return_value.__enter__.return_value
    stream.read_available = 800
    stream.read.return_value = (np.ones((800, 1), np.int16), False)
    monkeypatch.setattr(audio, "_supported", lambda *args: True)
    with pytest.raises(agent.Cancelled):
        audio._capture(device, settings, lambda: stream.read.call_count == 0, lambda *args: None)
    device.InputStream.return_value.__exit__.assert_called_once()


def test_invalid_wav_rejected_before_cloud(settings, monkeypatch):
    factory = MagicMock()
    monkeypatch.setattr(agent, "_client", factory)
    with pytest.raises(ValueError, match="WAV"):
        agent.transcribe(settings, b"invalid", lambda: True)
    factory.assert_not_called()


def test_recording_keeps_pre_roll_and_honors_manual_stop(settings, monkeypatch):
    device = MagicMock()
    device.default.device = (0, 0)
    device.query_devices.return_value = {"name": "Test mic", "default_samplerate": 16000}
    stream = device.InputStream.return_value.__enter__.return_value
    stream.read_available = 800
    quiet = np.full((800, 1), 30, np.int16)
    voice = np.zeros((800, 1), np.int16)
    voice[::2] = 5000
    settings = replace(settings, assistant=replace(settings.assistant, silence_seconds=0.2))
    monkeypatch.setattr(audio, "_supported", lambda *args: True)
    stream.read.side_effect = [(chunk, False) for chunk in [quiet] * 3 + [voice] * 5 + [quiet] * 4]
    report = MagicMock()
    wav = audio._capture(device, settings, lambda: True, lambda *args: None, report=report)
    with wave.open(BytesIO(wav), "rb") as source:
        assert source.getnframes() == 9600
        assert np.frombuffer(source.readframes(800), dtype="<i2")[0] == 30
    assert report.call_args.args[0]["End condition"] == "end-of-speech silence"
    stop = Event()
    count = 0

    def read(size):
        nonlocal count
        count += 1
        if count == 6:
            stop.set()
        return voice, False

    stream.read.side_effect = read
    wav = audio._capture(device, settings, lambda: True, lambda *args: None, stop=stop, report=report)
    assert wav and report.call_args.args[0]["End condition"] == "manual stop"


def test_exact_voice_music_uses_controller_even_with_groq_configured(settings, monkeypatch):
    settings = replace(settings, groq_api_key="synthetic")
    gate = MagicMock()
    gate.dispatch.side_effect = lambda token, operation: operation()
    runtime = Friday(SimpleNamespace(settings=settings, gate=gate), MagicMock())
    runtime.owner, runtime.token = "owner", "active"
    runtime.player = MagicMock()
    runtime.player.execute.return_value = {"status": "error", "message": "Audio output unavailable."}
    monkeypatch.setattr(audio, "capture", lambda *args, **kwargs: b"synthetic")
    monkeypatch.setattr(agent, "transcribe", lambda *args: agent.Reply("music play karo", 0.5))
    converse = MagicMock()
    monkeypatch.setattr(agent, "converse", converse)
    runtime._turn("listen", "", runtime.epoch, "active", Controls(True, True, mute=True))
    runtime.player.execute.assert_called_once_with("play_music", {})
    converse.assert_not_called()
    assert runtime.history[-1][1] == "Audio output unavailable."
    assert runtime.diagnostics["Tools"][0]["authorization"] == "passed"


@pytest.mark.parametrize("text", ["maybe play music", "do not play music", "play music and explain relativity"])
def test_ambiguous_utterance_has_no_deterministic_side_effect(text, settings):
    assert not agent.local_music_intents(text, settings.assistant)


def test_spoken_number_and_hindi_pause_have_exact_routes(settings):
    options = settings.assistant
    assert agent.local_music_intents("Play music and set the volume to forty percent.", options) == [
        ("play_music", {}), ("set_music_volume", {"percent": 40}),
    ]
    assert agent.local_music_intents("गाना रोक दो।", options) == [("pause_music", {})]


def test_ambiguous_voice_tool_proposal_requires_confirmation(settings, monkeypatch):
    gate = MagicMock()
    runtime = Friday(SimpleNamespace(settings=settings, gate=gate), MagicMock())
    runtime.owner, runtime.token = "owner", "active"
    monkeypatch.setattr(audio, "capture", lambda *args, **kwargs: b"synthetic")
    monkeypatch.setattr(agent, "transcribe", lambda *args: agent.Reply("maybe play music", 0.5))

    def propose(settings, history, text, valid, execute, language, detected):
        result = execute("play_music", {})
        assert result["status"] == "confirmation-required"
        return agent.Reply(result["message"], 0.1)

    monkeypatch.setattr(agent, "converse", propose)
    runtime._turn("listen", "", runtime.epoch, "active", Controls(True, True, mute=True))
    gate.dispatch.assert_not_called()
    assert "confirmation required" in runtime.diagnostics["Tools"][0]["authorization"]


def test_dashboard_initially_locked_without_workers(settings, tmp_path, monkeypatch):
    monitor = LiveMonitor(settings, AuthorizationGate())
    events = SecurityEvents(tmp_path / "events.sqlite3")
    runtime = Friday(monitor, events)
    monkeypatch.setattr(friday, "_runtime", lambda: (monitor, events))
    monkeypatch.setattr(friday, "_assistant", lambda: runtime)
    monkeypatch.setattr(authentication, "_load", lambda monitor: None)
    app = AppTest.from_string("from smart_home_ai.dashboard.friday import main\nmain()").run()
    assert not app.exception
    assert not app.checkbox(key="friday_mic").value
    assert runtime.thread is None and monitor._thread is None
    assert next(button for button in app.button if button.label == "Push to talk").proto.disabled
