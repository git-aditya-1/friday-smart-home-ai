import io
import sys
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock

import groq
import httpx
import numpy as np

from smart_home_ai.config import load_settings
from smart_home_ai.diagnostics import groq_api, microphone, music, serial_ports, webcam


def test_local_mp3_discovery(tmp_path):
    for name in ("b.MP3", "A.mp3", "clip.wav"):
        (tmp_path / name).touch()
    (tmp_path / "folder.mp3").mkdir()
    assert [path.name for path in music.discover_mp3s(tmp_path)] == ["A.mp3", "b.MP3"]


def test_missing_key_never_creates_client(tmp_path, monkeypatch, capsys):
    client = MagicMock()
    monkeypatch.setattr(groq_api, "_client", client)
    assert groq_api.run(load_settings(tmp_path, {})) == 1
    client.assert_not_called()
    assert "GROQ_API_KEY is missing" in capsys.readouterr().out


def test_groq_configured_models_and_client_cleanup(tmp_path, monkeypatch):
    settings = load_settings(tmp_path, {"GROQ_API_KEY": "fake-test-secret"})
    context = MagicMock()
    client = context.__enter__.return_value
    models = client.models.with_raw_response.list.return_value
    models.parse.return_value.data = [
        SimpleNamespace(id=settings.llm_model), SimpleNamespace(id=settings.stt_model),
    ]
    completion = client.chat.completions.with_raw_response.create
    completion.return_value.parse.return_value.choices = [
        SimpleNamespace(message=SimpleNamespace(content="OK")),
    ]
    monkeypatch.setattr(groq_api, "_client", lambda settings: context)
    assert groq_api.run(settings) == 0
    assert completion.call_args.kwargs["model"] == settings.llm_model
    context.__exit__.assert_called_once()


def test_groq_error_never_prints_provider_exception(tmp_path, monkeypatch, capsys):
    secret = "fake-test-secret"
    context = MagicMock()
    request = httpx.Request("GET", "https://api.groq.com")
    response = httpx.Response(401, request=request)
    context.__enter__.return_value.models.with_raw_response.list.side_effect = (
        groq.AuthenticationError(secret, response=response, body=secret)
    )
    monkeypatch.setattr(groq_api, "_client", lambda settings: context)
    assert groq_api.run(load_settings(tmp_path, {"GROQ_API_KEY": secret})) == 1
    output = capsys.readouterr().out
    assert "HTTP 401" in output
    assert secret not in output


def test_webcam_releases_after_failed_read(tmp_path, monkeypatch):
    camera = MagicMock()
    camera.read.return_value = (False, None)
    monkeypatch.setattr(webcam.cv2, "VideoCapture", lambda: camera)
    assert webcam.run(load_settings(tmp_path, {})) == 1
    camera.release.assert_called_once()


def test_serial_enumerates_without_opening(tmp_path, monkeypatch):
    connect = MagicMock()
    monkeypatch.setattr(serial_ports.serial, "Serial", connect)
    monkeypatch.setattr(serial_ports.list_ports, "comports", list)
    assert serial_ports.run(load_settings(tmp_path, {})) == 0
    connect.assert_not_called()


def test_recording_encoded_as_in_memory_mono_wav():
    stereo = np.full((48000, 2), 1000, dtype=np.int16)
    with wave.open(io.BytesIO(microphone._wav(stereo, 48000)), "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 16000)
        assert audio.getnframes() == 16000


def test_music_releases_mixer_without_playing(tmp_path, monkeypatch):
    folder = tmp_path / "music"
    folder.mkdir()
    (folder / "music1.mp3").touch()
    mixer = MagicMock()
    monkeypatch.setitem(sys.modules, "pygame", SimpleNamespace(mixer=mixer))
    assert music.run(load_settings(tmp_path, {})) == 0
    mixer.music.play.assert_not_called()
    mixer.quit.assert_called_once()
