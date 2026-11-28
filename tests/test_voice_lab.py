from dataclasses import replace
from io import BytesIO
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock
from wave import open as open_wave

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from smart_home_ai.assistant import audio
from smart_home_ai.assistant.tts import Voice, WindowsSpeech
from smart_home_ai.config import load_settings
from smart_home_ai.diagnostics.microphone import pcm_wav
from smart_home_ai.diagnostics.voice_corpus import CORPUS, word_error_rate
from smart_home_ai.diagnostics.voice_workbench import direct_chat, whisper_wav
from smart_home_ai.vision.face_benchmark import calibrate, summarize, unit


def test_voice_lab_initially_requires_consent_and_no_devices_open(monkeypatch):
    capture = MagicMock()
    monkeypatch.setattr(audio, "capture", capture)
    monkeypatch.setattr("sounddevice.query_devices", list)
    app = AppTest.from_string("from smart_home_ai.dashboard.voice_lab import main\nmain()").run()
    assert not app.exception
    for label in ("Start recording", "Compare GPT-OSS models", "Send the same recording to both Whisper models"):
        assert next(button for button in app.button if button.label == label).proto.disabled
    capture.assert_not_called()


def test_raw_manual_capture_keeps_quiet_start_and_end(tmp_path, monkeypatch):
    device = MagicMock()
    device.default.device = (0, 0)
    device.query_devices.return_value = {"name": "Test", "default_samplerate": 16000}
    stream = device.InputStream.return_value.__enter__.return_value
    stream.read_available = 800
    quiet = np.full((800, 1), 20, np.int16)
    stop = Event()
    counter = 0

    def read(size):
        nonlocal counter
        counter += 1
        if counter == 10:
            stop.set()
        return quiet, False

    stream.read.side_effect = read
    monkeypatch.setattr(audio, "_supported", lambda *args: True)
    wav = audio._capture(device, load_settings(tmp_path, {}), lambda: True,
                         lambda *args: None, stop=stop, raw=True)
    with open_wave(BytesIO(wav), "rb") as source:
        assert source.getnframes() == 8000
        assert all(np.frombuffer(source.readframes(8000), dtype="<i2") == 20)


def test_direct_chat_uses_no_tool_schema_and_keeps_unicode(tmp_path, monkeypatch):
    context = MagicMock()
    create = context.__enter__.return_value.chat.completions.create
    create.return_value = SimpleNamespace(choices=[
        SimpleNamespace(message=SimpleNamespace(content="नमस्ते"), finish_reason="stop"),
    ])
    monkeypatch.setattr("smart_home_ai.diagnostics.voice_workbench._client", lambda settings: context)
    settings = replace(load_settings(tmp_path, {}), groq_api_key="test")
    assert direct_chat(settings, "openai/gpt-oss-120b", [], lambda: True).content == "नमस्ते"
    assert "tools" not in create.call_args.kwargs


def test_native_stereo_conversion_checks_downmixed_signal():
    clear = (np.sin(np.arange(4410) * 0.17) * 6000).astype(np.int16)
    native = pcm_wav(np.column_stack((clear, clear)), 44100)
    with open_wave(BytesIO(native), "rb") as source:
        assert (source.getframerate(), source.getnchannels()) == (44100, 2)
    with open_wave(BytesIO(whisper_wav(native)), "rb") as source:
        assert (source.getframerate(), source.getnchannels(), source.getnframes()) == (16000, 1, 1600)
    with pytest.raises(ValueError, match="too quiet"):
        whisper_wav(pcm_wav(np.column_stack((clear, -clear)), 44100))


def test_local_voice_resolves_compatible_male_only_when_enabled(tmp_path, monkeypatch):
    engine = WindowsSpeech()
    voice = Voice("Hemant", ("hi-IN",), "Male", "x")
    monkeypatch.setattr(engine, "voices", lambda: (voice,))
    settings = load_settings(tmp_path, {}).assistant
    assert engine.resolve(settings, "hi") is None
    assert engine.resolve(replace(settings, require_female_voice=False), "hi") == voice
    assert engine.resolve(replace(settings, require_female_voice=False), "en") is None


def test_corpus_and_embedding_metrics():
    assert sum(map(len, CORPUS.values())) == 30
    assert word_error_rate("गाना चला दो।", "गाना चला दो") == 0
    assert word_error_rate("play the music", "play music") == pytest.approx(1 / 3)
    assert np.linalg.norm(unit([3, 4])) == pytest.approx(1)
    assert 0.4 < calibrate([(True, 0.7), (False, 0.4)]) < 0.7
    with pytest.raises(ValueError):
        calibrate([(True, 0.2), (False, 0.4)])
    report = summarize([(True, False, "low light", 0.1, False), (False, True, "daylight", 0.01, True)])
    assert report["all"]["false_rejection"] == report["all"]["false_acceptance"] == 1
