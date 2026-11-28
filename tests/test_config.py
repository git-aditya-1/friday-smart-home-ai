import pytest

from smart_home_ai.config import ConfigurationError, load_settings


def test_defaults(tmp_path):
    settings = load_settings(tmp_path, {})
    assert settings.groq_api_key is None
    assert (settings.llm_model, settings.stt_model) == (
        "openai/gpt-oss-20b", "whisper-large-v3-turbo",
    )
    assert (settings.camera_index, settings.camera_width, settings.camera_height) == (0, 640, 480)
    assert (settings.face_image_size, settings.face_threshold, settings.auth_timeout_seconds) == (
        200, 65, 3,
    )
    assert (settings.hardware_mode, settings.esp_port, settings.esp_baud_rate, settings.esp_led_pin) == (
        "simulation", "auto", 115200, 23,
    )
    assert (settings.audio_sample_rate, settings.audio_channels) == (16000, 1)
    assert settings.music_directory == (tmp_path / "music").resolve()


def test_dotenv_and_environment_override(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        "GROQ_API_KEY=fake-test-secret\nHARDWARE_MODE=serial\nCAMERA_INDEX=2\n"
        "MUSIC_DIRECTORY=local/songs\n",
        encoding="utf-8-sig",
    )
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)
    settings = load_settings(tmp_path, {"CAMERA_INDEX": "4"})
    assert settings.hardware_mode == "serial"
    assert settings.camera_index == 4
    assert settings.music_directory == (tmp_path / "local" / "songs").resolve()
    assert settings.groq_api_key == "fake-test-secret"
    assert "fake-test-secret" not in repr(settings)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("HARDWARE_MODE", "invalid-mode"),
        ("CAMERA_INDEX", "-1"),
        ("CAMERA_WIDTH", "0"),
        ("FACE_THRESHOLD", "nan"),
        ("AUTH_TIMEOUT_SECONDS", "inf"),
        ("ESP_BAUD_RATE", "0"),
        ("ESP_LED_PIN", "-4"),
        ("AUDIO_SAMPLE_RATE", "text-that-must-not-leak"),
        ("AUDIO_CHANNELS", "3"),
    ],
)
def test_invalid_configuration_is_redacted(tmp_path, name, value):
    with pytest.raises(ConfigurationError, match=name) as error:
        load_settings(tmp_path, {name: value, "GROQ_API_KEY": "fake-test-secret"})
    assert "fake-test-secret" not in str(error.value)
    assert "text-that-must-not-leak" not in str(error.value)
