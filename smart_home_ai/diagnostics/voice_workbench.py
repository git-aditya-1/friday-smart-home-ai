"""In-memory recording and direct provider probes with no automation tools."""

from dataclasses import dataclass
from io import BytesIO
from time import perf_counter
from wave import open as open_wave

import numpy as np

from smart_home_ai.assistant import agent
from smart_home_ai.diagnostics.groq_api import _client
from smart_home_ai.diagnostics.microphone import _wav

WHISPER_MODELS = ("whisper-large-v3-turbo", "whisper-large-v3")
CHAT_MODELS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")


def whisper_wav(recording: bytes) -> bytes:
    """Convert native captured PCM to the same payload for both providers."""
    with open_wave(BytesIO(recording), "rb") as source:
        count, channels = source.getnframes(), source.getnchannels()
        if source.getsampwidth() != 2 or not count or channels not in (1, 2):
            raise ValueError("Expected nonempty 16-bit microphone PCM.")
        frames = np.frombuffer(source.readframes(count), dtype="<i2").reshape(-1, channels)
        mono = frames.astype(float).mean(axis=1)
        if len(mono) != count or np.std(mono / 32768) < 0.002:
            raise ValueError("Downmixed recording is too quiet to transcribe.")
        return _wav(frames, source.getframerate())


@dataclass(frozen=True)
class RawChat:
    content: str
    finish_reason: str
    seconds: float


def direct_chat(settings, model, messages, valid):
    if model not in CHAT_MODELS:
        raise ValueError("Unknown diagnostic chat model.")
    if not settings.groq_api_key:
        raise ValueError("Groq credential is unavailable.")
    started = perf_counter()
    with _client(settings) as client:
        agent.require(valid)
        result = client.chat.completions.create(
            model=model, messages=messages, max_completion_tokens=settings.assistant.written_tokens,
        )
    agent.require(valid)
    choice = result.choices[0]
    return RawChat(choice.message.content or "", choice.finish_reason, perf_counter() - started)
