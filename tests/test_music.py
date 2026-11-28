from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from smart_home_ai.assistant import agent, audio
from smart_home_ai.assistant.language import preference, response_language
from smart_home_ai.assistant.runtime import Controls, Friday
from smart_home_ai.config import ConfigurationError, load_settings
from smart_home_ai.media.player import MusicPlayer


@pytest.fixture
def setup(tmp_path):
    folder = tmp_path / "music"
    folder.mkdir()
    (folder / "music1.mp3").touch()
    (folder / "second.MP3").touch()
    (folder / "invalid.wav").touch()
    settings = load_settings(tmp_path, {})
    mixer = MagicMock()
    mixer.music.get_busy.return_value = True
    mixer.music.get_pos.return_value = -1
    return settings, MusicPlayer(settings, SimpleNamespace(mixer=mixer, error=RuntimeError)), mixer


def test_playback_navigation_pause_and_natural_completion(setup):
    _, player, mixer = setup
    assert player.snapshot()["tracks"] == ["music1.mp3", "second.MP3"]
    assert player.execute("play_music", {"track": "second"})["playback"]["track"] == "second.MP3"
    assert player.execute("next_track", {})["playback"]["track"] == "music1.mp3"
    assert player.execute("previous_track", {})["playback"]["track"] == "second.MP3"
    assert player.execute("pause_music", {})["playback"]["status"] == "PAUSED"
    mixer.music.get_busy.return_value = False
    assert player.snapshot()["status"] == "PAUSED"
    mixer.music.get_busy.return_value = True
    assert player.execute("resume_music", {})["playback"]["status"] == "PLAYING"
    mixer.music.get_busy.return_value = False
    assert player.snapshot()["last_result"] == "Track finished."
    mixer.init.assert_called_once()
    player.close()
    mixer.quit.assert_called_once()


def test_volume_duck_and_never_restart_stopped_music(setup):
    settings, player, mixer = setup
    (settings.music_directory / "second.MP3").unlink()
    assert player.execute("play_music", {})["status"] == "ok"
    assert "Only one track" in player.execute("previous_track", {})["message"]
    with player.attenuate(10):
        mixer.music.set_volume.assert_called_with(0.1)
        player.execute("increase_music_volume", {})
        assert player.snapshot()["volume"] == 60
        with player.attenuate(0):
            mixer.music.set_volume.assert_called_with(0)
            player.execute("stop_music", {})
    mixer.music.set_volume.assert_called_with(0.6)
    assert player.snapshot()["status"] == "STOPPED"
    mixer.music.play.assert_called_once()
    mixer.music.unpause.assert_not_called()


@pytest.mark.parametrize("stage", ["init", "load"])
def test_mixer_errors(setup, stage):
    _, player, mixer = setup
    (mixer.init if stage == "init" else mixer.music.load).side_effect = RuntimeError()
    report = player.execute("play_music", {})
    assert report["status"] == "error"
    assert player.snapshot()["status"] == "ERROR"
    mixer.music.play.assert_not_called()


def test_track_and_token_validation(setup):
    _, player, mixer = setup
    gate = MagicMock()
    gate.dispatch.side_effect = lambda token, command: command() if token == "current" else None

    def invoke(token, tool, args):
        return agent.dispatch(gate, token, tool, args, "simulation", lambda: True, player)

    assert invoke("current", "play_music", {"track": "../track.mp3"})["status"] == "invalid"
    assert invoke("current", "play_music", {"track": "unknown"})["status"] == "error"
    assert invoke("current", "set_music_volume", {"percent": 101})["status"] == "invalid"
    with pytest.raises(agent.Cancelled):
        invoke("revoked", "play_music", {})
    mixer.init.assert_not_called()
    assert invoke("current", "play_music", {"track": "music1"})["status"] == "ok"


def test_multilingual_fallback_and_wake(setup):
    settings, player, _ = setup
    gate = MagicMock()
    gate.dispatch.side_effect = lambda token, command: command()
    calls = []

    def execute(name, args):
        calls.append(name)
        return agent.dispatch(gate, "session", name, args, "simulation", lambda: True, player)

    answer = agent.converse(
        settings, [], "हे फ्राइडे। music play karo aur volume 40 percent kar do", lambda: True, execute,
        "hinglish",
    )
    assert calls == ["play_music", "set_music_volume"]
    assert "40%" in answer.text
    assert agent.wake_text("फ़्राइडे। गाना चला दो।", settings.assistant) == "गाना चला दो।"
    assert response_language("What can you do?") == "english"
    assert response_language("mujhe machine learning samjhao") == "hinglish"
    assert response_language("गाना चला दो") == "hindi"
    assert preference("ab se Hindi mein baat karo") == "hindi"


def test_logout_stops_music_and_discards_session_language(setup):
    settings, player, _ = setup
    settings = replace(settings, assistant=replace(settings.assistant, auto_greet=False))
    gate = MagicMock()
    runtime = Friday(SimpleNamespace(settings=settings, gate=gate), MagicMock())
    runtime.player = player
    gate.dispatch.side_effect = lambda token, command: command()
    session = SimpleNamespace(token="first", member_id="member", name="Test")
    state = SimpleNamespace(session=session, authorized=True)
    try:
        runtime.heartbeat("owner", state, Controls(language="hindi"))
        assert runtime.music_command("owner", "first", "play_music", {})["status"] == "ok"
        assert runtime.languages("owner", "first")[0] == "hindi"
        assert runtime.music_command("different", "first", "stop_music", {})["status"] == "error"
        gate.validates.return_value = False
        runtime.heartbeat("owner", None, Controls())
        assert player.snapshot()["status"] == "STOPPED"
        assert runtime.languages("owner", "first")[0] is None
    finally:
        runtime.close()


def test_invalid_multilingual_settings(tmp_path):
    with pytest.raises(ConfigurationError):
        load_settings(tmp_path, {"ASSISTANT_LANGUAGE": "unknown"})
    with pytest.raises(ConfigurationError):
        load_settings(tmp_path, {"MUSIC_DUCK_VOLUME": "200"})


def test_player_suspends_automatic_listening_until_paused(setup, monkeypatch):
    settings, player, _ = setup
    settings = replace(settings, assistant=replace(settings.assistant, auto_greet=False))
    runtime = Friday(SimpleNamespace(settings=settings, gate=MagicMock()), MagicMock())
    runtime.player = player
    captured = Event()

    def capture(*args, **kwargs):
        captured.set()

    monkeypatch.setattr(audio, "capture", capture)
    state = SimpleNamespace(
        session=SimpleNamespace(token="session", member_id="member", name="Test"), authorized=True,
    )
    try:
        player.execute("play_music", {})
        runtime.heartbeat("owner", state, Controls(True, True, "automatic"))
        assert not captured.wait(0.2)
        player.execute("pause_music", {})
        assert captured.wait(2)
    finally:
        runtime.close()


def test_detected_hindi_preserves_unicode_and_transcription_hint(setup, monkeypatch):
    from numpy import zeros

    from smart_home_ai.diagnostics.microphone import _wav

    settings, _, _ = setup
    settings = replace(settings, groq_api_key="synthetic")
    context = MagicMock()
    create = context.__enter__.return_value.audio.transcriptions.create
    create.return_value = SimpleNamespace(text="गाना चला दो।", language="hindi")
    monkeypatch.setattr(agent, "_client", lambda settings: context)
    wav = _wav(zeros((800, 1), dtype="int16"), 16000)
    automatic = agent.transcribe(settings, wav, lambda: True)
    assert (automatic.text, automatic.language) == ("गाना चला दो।", "hindi")
    assert "language" not in create.call_args.kwargs
    agent.transcribe(settings, wav, lambda: True, "hindi")
    assert create.call_args.kwargs["language"] == "hi"


def test_hindi_voice_selection():
    candidate = SimpleNamespace(name="Microsoft Kalpana Desktop", gender=None, id="kalpana")
    assert audio.select_voice([candidate], "Microsoft Kalpana", "hi") == "kalpana"
    with pytest.raises(ValueError, match="female"):
        audio.select_voice([SimpleNamespace(name="Zira", gender="female")], "Zira", "hi")
    with pytest.raises(ValueError, match="female"):
        audio.select_voice([SimpleNamespace(name="Microsoft Hemant", gender="male")], "Hemant")


def test_conversation_keeps_hindi_unicode_and_history(setup, monkeypatch):
    settings, _, _ = setup
    settings = replace(settings, groq_api_key="synthetic")
    context = MagicMock()
    create = context.__enter__.return_value.chat.completions.create
    answer = "मैं मशीन लर्निंग समझा सकती हूँ।"
    message = SimpleNamespace(content=answer, tool_calls=None)
    create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    monkeypatch.setattr(agent, "_client", lambda settings: context)
    history = [{"role": "user", "content": "We are discussing learning."}]
    result = agent.converse(settings, history, "समझाओ।", lambda: True, MagicMock(), "hindi")
    assert (result.text, result.language) == (answer, "hindi")
    request = create.call_args.kwargs["messages"]
    assert request[1] == history[0] and request[2]["content"] == "समझाओ।"
    assert "Reply in hindi" in request[0]["content"]
