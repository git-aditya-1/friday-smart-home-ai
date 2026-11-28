"""Speech output interface and local Windows provider."""

from dataclasses import dataclass, replace
from typing import Protocol

from smart_home_ai.assistant import audio


@dataclass(frozen=True)
class Voice:
    name: str
    languages: tuple[str, ...]
    gender: str
    id: str


class SpeechProvider(Protocol):
    def voices(self) -> tuple[Voice, ...]: ...

    def speak(self, text, settings, voice: Voice, valid) -> None: ...


class WindowsSpeech:
    def voices(self) -> tuple[Voice, ...]:
        import pythoncom
        import pyttsx3

        pythoncom.CoInitialize()
        try:
            return tuple(
                Voice(voice.name, tuple(voice.languages or ()), voice.gender or "unspecified", voice.id)
                for voice in pyttsx3.init("sapi5").getProperty("voices")
            )
        finally:
            pythoncom.CoUninitialize()

    def speak(self, text, settings, voice: Voice, valid) -> None:
        audio.speak(text, replace(settings, voice=voice.name), valid, voice_id=voice.id)

    def resolve(self, settings, locale: str) -> Voice | None:
        preferred = settings.hindi_voice if locale == "hi" else settings.voice
        matching = [voice for voice in self.voices()
                    if any(tag.lower().replace("_", "-").split("-")[0] == locale for tag in voice.languages)]
        if settings.require_female_voice:
            matching = [voice for voice in matching if voice.gender.casefold() == "female"]
        return next((voice for voice in matching if preferred.casefold() in voice.name.casefold()),
                    matching[0] if matching else None)
