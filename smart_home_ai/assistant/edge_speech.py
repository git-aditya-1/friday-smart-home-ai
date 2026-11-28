"""Opt-in Edge synthesis with cancellable, in-memory MP3 output."""

import asyncio
import re
from time import monotonic

from smart_home_ai.assistant.agent import Cancelled, require

VOICES = {
    "en-IN-NeerjaNeural": "Indian English · Neerja (female)",
    "en-IN-PrabhatNeural": "Indian English · Prabhat (male)",
    "hi-IN-SwaraNeural": "Hindi · Swara (female)",
    "hi-IN-MadhurNeural": "Hindi · Madhur (male)",
}


class NeuralSpeechError(RuntimeError):
    """The optional online speech provider could not produce audio."""


def segments(text, language, english_voice, hindi_voice):
    parts = [part.strip() for part in re.split(r"(?<=[.!?।])\s+|\n+", text) if part.strip()]
    if language != "hinglish":
        return [(text, hindi_voice if language == "hindi" else english_voice)]
    grouped = []
    for part in parts:
        hindi = re.search(r"[\u0900-\u097f]|\b(mujhe|karo|hai|hain|samjhao|mein|se|ka|ki|aur|nahi)\b",
                          part, flags=re.IGNORECASE)
        voice = hindi_voice if hindi else english_voice
        if grouped and grouped[-1][1] == voice:
            grouped[-1] = (grouped[-1][0] + " " + part, voice)
        else:
            grouped.append((part, voice))
    return grouped


def catalog():
    try:
        import edge_tts
        from aiohttp import ClientError
        from edge_tts.exceptions import EdgeTTSException

        async def fetch():
            return await asyncio.wait_for(edge_tts.list_voices(), timeout=10)

        try:
            return tuple(voice["ShortName"] for voice in asyncio.run(fetch()) if voice["ShortName"] in VOICES)
        except (ClientError, EdgeTTSException) as error:
            raise NeuralSpeechError(f"Edge voice catalog unavailable ({type(error).__name__}).") from None
    except (ImportError, OSError, RuntimeError, TimeoutError, ValueError, KeyError) as error:
        raise NeuralSpeechError(f"Edge voice catalog unavailable ({type(error).__name__}).") from None


def synthesize(text, voice, valid):
    require(valid)
    if voice not in VOICES or not text.strip() or len(text) > 1200:
        raise ValueError("Choose a supported voice and a short preview.")
    try:
        import edge_tts
        from aiohttp import ClientError
        from edge_tts.exceptions import EdgeTTSException
    except ImportError:
        raise NeuralSpeechError("Install the optional neural-tts extra.") from None

    async def read():
        chunks = bytearray()
        async for part in edge_tts.Communicate(text, voice, connect_timeout=5, receive_timeout=8).stream():
            require(valid)
            if part["type"] == "audio":
                chunks.extend(part["data"])
                if len(chunks) > 2_000_000:
                    raise NeuralSpeechError("Edge returned more audio than allowed.")
        if not chunks:
            raise NeuralSpeechError("Edge returned no playable audio.")
        return bytes(chunks)

    async def run():
        task = asyncio.create_task(read())
        deadline = monotonic() + 22
        try:
            while not task.done():
                require(valid)
                if monotonic() >= deadline:
                    raise TimeoutError
                await asyncio.wait({task}, timeout=0.05)
            require(valid)
            return task.result()
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    try:
        return asyncio.run(run())
    except (Cancelled, NeuralSpeechError):
        raise
    except (ClientError, EdgeTTSException, OSError, RuntimeError, TimeoutError, ValueError) as error:
        raise NeuralSpeechError(f"Edge synthesis failed ({type(error).__name__}).") from None
