"""Load local settings explicitly without opening devices or calling providers."""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeVar

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HardwareMode = Literal["simulation", "serial"]
Number = TypeVar("Number", int, float)
MAX_ENROLLMENT_TARGET = 2000


class ConfigurationError(ValueError):
    """Configuration is unusable. Messages contain setting names only."""


@dataclass(frozen=True, slots=True)
class EnrollmentSettings:
    train_target: int = 100
    validation_target: int = 20
    test_target: int = 30
    min_face_pixels: int = 80
    edge_margin: int = 12
    min_blur_variance: float = 75.0
    min_brightness: float = 45.0
    max_brightness: float = 215.0
    max_clipped_fraction: float = 0.60
    min_sample_interval: float = 0.8
    min_sample_difference: float = 7.0


@dataclass(frozen=True, slots=True)
class LBPHSettings:
    radius: int = 1
    neighbors: int = 8
    grid_x: int = 8
    grid_y: int = 8
    percentile: float = 95.0
    margin: float = 2.0

    def validate(self, image_size: int) -> None:
        integers = ((self.radius, 1, 8), (self.neighbors, 4, 10),
                    (self.grid_x, 1, 16), (self.grid_y, 1, 16))
        if any(type(value) is not int or not low <= value <= high for value, low, high in integers):
            raise ConfigurationError("LBPH radius, neighbors, and grid sizes are out of range.")
        if image_size - 2 * self.radius < max(self.grid_x, self.grid_y):
            raise ConfigurationError("LBPH cells must fit within the configured face crop.")
        if not 90 <= self.percentile <= 95 or not 0 <= self.margin <= 10:
            raise ConfigurationError("Use a calibration percentile of 90–95 and a margin of 0–10.")


@dataclass(frozen=True, slots=True)
class AssistantSettings:
    require_female_voice: bool = True
    microphone_device: str = "default"
    noise_multiplier: float = 2.5
    preroll_seconds: float = 0.4
    written_tokens: int = 2048
    language: str = "auto"
    transcription_language: str = "auto"
    hindi_voice: str = "Microsoft Kalpana"
    name: str = "FRIDAY"
    wake_word: str = "Hey Friday"
    voice: str = "Microsoft Zira"
    address_style: str = "sir"
    speech_rate: int = 175
    volume: float = 1
    listen_timeout_seconds: int = 8
    max_recording_seconds: int = 25
    silence_seconds: float = 1.9
    conversation_max_turns: int = 10
    settling_seconds: float = 0.4
    energy_threshold: float = 0.012
    auto_greet: bool = True
    auto_listen: bool = True
    mode: str = "automatic"


@dataclass(frozen=True, slots=True)
class Settings:
    groq_api_key: str | None = field(repr=False)
    llm_model: str
    stt_model: str
    camera_index: int
    camera_width: int
    camera_height: int
    face_image_size: int
    face_threshold: float
    auth_timeout_seconds: float
    hardware_mode: HardwareMode
    esp_port: str
    esp_baud_rate: int
    esp_led_pin: int
    music_directory: Path
    audio_sample_rate: int
    audio_channels: int
    enrollment: EnrollmentSettings = field(default_factory=EnrollmentSettings)
    lbph: LBPHSettings = field(default_factory=LBPHSettings)
    auth_frames: int = 5
    auth_duration: float = 0.5
    auth_freshness: float = 0.75
    auth_mode: str = "session"
    face_backend: str = "lbph"
    music_default_volume: int = 50
    music_duck_volume: int = 10
    music_stop_on_logout: bool = True
    music_auto_listen_while_playing: bool = False
    assistant: AssistantSettings = field(default_factory=AssistantSettings)


def _number(
    values: Mapping[str, str | None],
    name: str,
    default: Number,
    convert: Callable[[str], Number],
    minimum: Number,
    maximum: Number,
) -> Number:
    try:
        result = convert(values.get(name) or str(default))
    except ValueError:
        result = None
    if result is None or not minimum <= result <= maximum:
        raise ConfigurationError(
            f"{name} must be a {convert.__name__} between {minimum} and {maximum}."
        )
    return result


def _enrollment_settings(values: Mapping[str, str | None]) -> EnrollmentSettings:
    minimum = _number(values, "FACE_MIN_BRIGHTNESS", 45.0, float, 0.0, 255.0)
    maximum = _number(values, "FACE_MAX_BRIGHTNESS", 215.0, float, 0.0, 255.0)
    if minimum >= maximum:
        raise ConfigurationError("FACE_MIN_BRIGHTNESS must be below FACE_MAX_BRIGHTNESS.")
    return EnrollmentSettings(
        train_target=_number(values, "FACE_TRAIN_TARGET", 100, int, 1, MAX_ENROLLMENT_TARGET),
        validation_target=_number(
            values, "FACE_VALIDATION_TARGET", 20, int, 1, MAX_ENROLLMENT_TARGET
        ),
        test_target=_number(values, "FACE_TEST_TARGET", 30, int, 1, MAX_ENROLLMENT_TARGET),
        min_face_pixels=_number(values, "FACE_MIN_PIXELS", 80, int, 8, 4096),
        edge_margin=_number(values, "FACE_EDGE_MARGIN", 12, int, 0, 512),
        min_blur_variance=_number(values, "FACE_MIN_BLUR_VARIANCE", 75.0, float, 0.0, 100000.0),
        min_brightness=minimum,
        max_brightness=maximum,
        max_clipped_fraction=_number(values, "FACE_MAX_CLIPPED_FRACTION", 0.60, float, 0.01, 1.0),
        min_sample_interval=_number(values, "FACE_MIN_SAMPLE_INTERVAL", 0.8, float, 0.1, 60.0),
        min_sample_difference=_number(values, "FACE_MIN_SAMPLE_DIFFERENCE", 7.0, float, 0.0, 255.0),
    )


def load_settings(
    project_root: Path = PROJECT_ROOT, environ: Mapping[str, str] | None = None
) -> Settings:
    dotenv_path = project_root / ".env"
    try:
        if dotenv_path.is_file():
            with dotenv_path.open(encoding="utf-8-sig") as stream:
                values = dotenv_values(stream=stream, interpolate=False)
        else:
            values = {}
    except (OSError, UnicodeError):
        raise ConfigurationError("Unable to read the project .env file as UTF-8.") from None
    values.update(os.environ if environ is None else environ)

    mode = (values.get("HARDWARE_MODE") or "simulation").strip().lower()
    if mode not in ("simulation", "serial"):
        raise ConfigurationError("HARDWARE_MODE must be simulation or serial.")
    try:
        music = (project_root / ((values.get("MUSIC_DIRECTORY") or "").strip() or "music")).resolve()
    except (OSError, ValueError, RuntimeError):
        raise ConfigurationError("MUSIC_DIRECTORY is not a usable path.") from None
    def option(name: str, default: str) -> str:
        result = (values.get(name) or default).strip()
        if not result or len(result) > 80 or not result.isprintable():
            raise ConfigurationError(f"Invalid {name}.")
        return result

    def flag(name: str, default: str = "true") -> bool:
        value = option(name, default).lower()
        if value not in ("true", "false"):
            raise ConfigurationError(f"{name} must be true or false.")
        return value == "true"

    assistant = AssistantSettings(
        require_female_voice=flag("ASSISTANT_REQUIRE_FEMALE_VOICE"),
        microphone_device=option("ASSISTANT_MICROPHONE_DEVICE", "default"),
        noise_multiplier=_number(values, "ASSISTANT_NOISE_MULTIPLIER", 2.5, float, 1.1, 8.0),
        preroll_seconds=_number(values, "ASSISTANT_PREROLL_SECONDS", 0.4, float, 0.1, 2.0),
        written_tokens=_number(values, "ASSISTANT_WRITTEN_TOKENS", 2048, int, 512, 4096),
        language=option("ASSISTANT_LANGUAGE", "auto").lower(),
        transcription_language=option("ASSISTANT_TRANSCRIPTION_LANGUAGE", "auto").lower(),
        hindi_voice=option("ASSISTANT_HINDI_VOICE", "Microsoft Kalpana"),
        name=option("ASSISTANT_NAME", "FRIDAY"),
        wake_word=option("ASSISTANT_WAKE_WORD", "Hey Friday"),
        voice=option("ASSISTANT_ENGLISH_VOICE", option("ASSISTANT_VOICE", "Microsoft Zira")),
        address_style=option("ASSISTANT_ADDRESS_STYLE", "sir"),
        speech_rate=_number(values, "ASSISTANT_SPEECH_RATE", 175, int, 80, 400),
        volume=_number(values, "ASSISTANT_VOLUME", 1, float, 0, 1),
        listen_timeout_seconds=_number(values, "ASSISTANT_LISTEN_TIMEOUT_SECONDS", 8, int, 1, 60),
        max_recording_seconds=_number(values, "ASSISTANT_MAX_RECORDING_SECONDS", 25, int, 1, 60),
        silence_seconds=_number(values, "ASSISTANT_SILENCE_SECONDS", 1.9, float, 0.2, 5),
        conversation_max_turns=_number(values, "ASSISTANT_CONVERSATION_MAX_TURNS", 10, int, 1, 30),
        settling_seconds=_number(values, "ASSISTANT_SETTLING_SECONDS", 0.4, float, 0.1, 3),
        energy_threshold=_number(values, "ASSISTANT_ENERGY_THRESHOLD", 0.012, float, 0.001, 0.3),
        auto_greet=flag("ASSISTANT_AUTO_GREET"),
        auto_listen=flag("ASSISTANT_AUTO_LISTEN"),
        mode=option("ASSISTANT_MODE", "automatic"),
    )
    if assistant.mode not in ("automatic", "wake", "manual"):
        raise ConfigurationError("ASSISTANT_MODE must be automatic, wake or manual.")
    auth_mode = option("AUTH_MODE", "session").lower()
    if auth_mode not in ("session", "continuous"):
        raise ConfigurationError("AUTH_MODE must be session or continuous.")
    if assistant.language not in ("auto", "english", "hindi", "hinglish"):
        raise ConfigurationError("ASSISTANT_LANGUAGE must be auto, english, hindi or hinglish.")
    if assistant.transcription_language not in ("auto", "english", "hindi"):
        raise ConfigurationError("ASSISTANT_TRANSCRIPTION_LANGUAGE must be auto, english or hindi.")
    backend = option("FACE_BACKEND", "lbph").lower()
    if backend not in ("lbph", "sface"):
        raise ConfigurationError("FACE_BACKEND must be lbph or sface.")
    return Settings(
        face_backend=backend,
        music_default_volume=_number(values, "MUSIC_DEFAULT_VOLUME", 50, int, 0, 100),
        music_duck_volume=_number(values, "MUSIC_DUCK_VOLUME", 10, int, 0, 100),
        music_stop_on_logout=flag("MUSIC_STOP_ON_LOGOUT"),
        music_auto_listen_while_playing=flag("MUSIC_AUTO_LISTEN_WHILE_PLAYING", "false"),
        auth_mode=auth_mode,
        assistant=assistant,
        groq_api_key=(values.get("GROQ_API_KEY") or "").strip() or None,
        llm_model=(values.get("LLM_MODEL") or "").strip() or "openai/gpt-oss-20b",
        stt_model=(values.get("STT_MODEL") or "").strip() or "whisper-large-v3-turbo",
        camera_index=_number(values, "CAMERA_INDEX", 0, int, 0, 99),
        camera_width=_number(values, "CAMERA_WIDTH", 640, int, 1, 7680),
        camera_height=_number(values, "CAMERA_HEIGHT", 480, int, 1, 4320),
        face_image_size=_number(values, "FACE_IMAGE_SIZE", 200, int, 1, 4096),
        face_threshold=_number(values, "FACE_THRESHOLD", 65.0, float, 0.01, 10000.0),
        auth_timeout_seconds=_number(values, "AUTH_TIMEOUT_SECONDS", 3.0, float, 0.01, 3600.0),
        hardware_mode=mode,
        esp_port=(values.get("ESP_PORT") or "").strip() or "auto",
        esp_baud_rate=_number(values, "ESP_BAUD_RATE", 115200, int, 1, 4000000),
        esp_led_pin=_number(values, "ESP_LED_PIN", 23, int, 0, 48),
        music_directory=music,
        audio_sample_rate=_number(values, "AUDIO_SAMPLE_RATE", 16000, int, 8000, 192000),
        audio_channels=_number(values, "AUDIO_CHANNELS", 1, int, 1, 2),
        enrollment=_enrollment_settings(values),
        auth_frames=_number(values, "AUTH_REQUIRED_FRAMES", 5, int, 2, 60),
        auth_duration=_number(values, "AUTH_MIN_DURATION_SECONDS", 0.5, float, 0.1, 10.0),
        auth_freshness=_number(values, "AUTH_FRESHNESS_SECONDS", 0.75, float, 0.2, 3.0),
        lbph=LBPHSettings(
            radius=_number(values, "LBPH_RADIUS", 1, int, 1, 8),
            neighbors=_number(values, "LBPH_NEIGHBORS", 8, int, 4, 10),
            grid_x=_number(values, "LBPH_GRID_X", 8, int, 1, 16),
            grid_y=_number(values, "LBPH_GRID_Y", 8, int, 1, 16),
            percentile=_number(values, "LBPH_VALIDATION_PERCENTILE", 95.0, float, 90.0, 95.0),
            margin=_number(values, "LBPH_VALIDATION_MARGIN", 2.0, float, 0.0, 10.0),
        ),
    )
