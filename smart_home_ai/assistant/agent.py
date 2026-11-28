"""Session-bound Groq requests and local allowlisted command interpretation."""

import json
import re
import wave
from dataclasses import dataclass
from io import BytesIO
from time import perf_counter

import groq

from smart_home_ai.assistant.language import response_language, tool_message, wake_text
from smart_home_ai.diagnostics.groq_api import _client
from smart_home_ai.media.player import MUSIC_TOOLS

PHRASES = {
    "turn on the light": "turn_light_on", "turn off the light": "turn_light_off",
    "light status": "get_light_status", "play music": "play_music", "pause music": "pause_music",
    "resume music": "resume_music", "stop music": "stop_music", "next track": "next_track",
    "music status": "get_music_status", "system status": "get_system_status",
    "increase volume": "set_music_volume", "decrease volume": "set_music_volume",
    "play my downloaded song": "play_music", "play some music": "play_music", "pause the music": "pause_music",
    "continue playing": "resume_music", "stop the song": "stop_music",
    "which song is playing": "get_music_status", "play the next song": "next_track",
    "play the previous song": "previous_track", "increase the volume": "increase_music_volume",
    "decrease the volume": "decrease_music_volume", "music play karo": "play_music",
    "gana chala do": "play_music", "gaana chala do": "play_music", "गाना चला दो": "play_music",
    "music band kar do": "stop_music", "गाना बंद कर दो": "stop_music",
    "volume kam karo": "decrease_music_volume", "आवाज़ बढ़ा दो": "increase_music_volume",
    "music pause kar do": "pause_music", "gana dobara chalao": "resume_music",
    "kaunsa gana chal raha hai": "get_music_status", "लाइट चालू करो": "turn_light_on",
    "लाइट बंद करो": "turn_light_off", "light on karo": "turn_light_on",
    "light off karo": "turn_light_off", "system status batao": "get_system_status",
    "गाना चलाओ": "play_music", "संगीत चलाओ": "play_music",
    "music chala do": "play_music", "play the music": "play_music",
    "mute music": "mute_music", "unmute music": "unmute_music", "list tracks": "list_available_tracks",
    "गाना रोक दो": "pause_music", "गाना फिर से चलाओ": "resume_music",
    "आवाज़ कम कर दो": "decrease_music_volume", "अगला गाना चलाओ": "next_track",
}

_SMALL = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen",
)
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _percent(text):
    if re.fullmatch(r"\d{1,3}", text):
        value = int(text)
        return value if value <= 100 else None
    parts = text.replace("-", " ").split()
    if len(parts) == 1 and parts[0] in _SMALL:
        return _SMALL.index(parts[0])
    if parts == ["one", "hundred"]:
        return 100
    if parts and parts[0] in _TENS:
        base = 20 + 10 * _TENS.index(parts[0])
        if len(parts) == 1:
            return base
        if len(parts) == 2 and parts[1] in _SMALL[1:10]:
            return base + _SMALL.index(parts[1])
    return None


class Cancelled(RuntimeError):
    pass


def require(valid):
    if not valid():
        raise Cancelled("Session or permission expired.")


def schema(name):
    properties = {}
    if name == "set_music_volume":
        properties["percent"] = {"type": "integer", "minimum": 0, "maximum": 100}
        properties["direction"] = {"type": "string", "enum": ["increase", "decrease"]}
    if name == "play_music":
        properties["track"] = {"type": "string", "maxLength": 255,
                               "description": "Existing local track filename or stem. Omit for the first track."}
    return {"type": "function", "function": {
        "name": name, "description": name.replace("_", " ") + (
            " in the local MP3 library" if name in MUSIC_TOOLS else " (prototype status or LED mock)"),
        "parameters": {"type": "object", "properties": properties, "required": [],
                       "additionalProperties": False},
    }}


TOOLS = {name: schema(name) for name in sorted(set(PHRASES.values()) | MUSIC_TOOLS)}


def dispatch(gate, token, name, args, mode, valid, player=None):
    require(valid)
    allowed = ({"percent"}, {"direction"}) if name == "set_music_volume" else (set(),)
    if name == "play_music":
        allowed = (set(), {"track"})
    if name not in TOOLS or not isinstance(args, dict) or set(args) not in allowed:
        return {"status": "invalid", "message": "Unrecognized tool or arguments."}
    if "percent" in args and (type(args["percent"]) is not int or not 0 <= args["percent"] <= 100):
        return {"status": "invalid", "message": "Volume must be an integer from 0 to 100."}
    if "direction" in args and args["direction"] not in ("increase", "decrease"):
        return {"status": "invalid", "message": "Unknown volume direction."}
    if "track" in args:
        track = args["track"]
        if (not isinstance(track, str) or not 0 < len(track) <= 255 or not track.isprintable()
                or any(character in track for character in "/\\:") or track in (".", "..")):
            return {"status": "invalid", "message": "Select a track by its local library name."}
    message = (
        f"Hardware mode is {mode}. LED controls are mocks. Local MP3 playback uses Pygame."
        if name == "get_system_status" else
        f"Mock request recognized: {name.replace('_', ' ')}. Controller integration is pending."
    )
    def operate():
        if player is not None and name in MUSIC_TOOLS:
            return player.execute(name, args)
        return {"status": "status" if name == "get_system_status" else "mock", "message": message}

    result = gate.dispatch(token, operate)
    if not isinstance(result, dict):
        raise Cancelled
    return result


def local_music_intents(text, options):
    """Return a complete, exact music command sequence or no match."""
    text = wake_text(text, options) or text
    commands = []
    for part in re.split(r"\s+(?:and|aur|और)\s+|[,;।]", text.casefold().strip(" .!?।")):
        phrase = part.strip(" .!?").removeprefix("please ").removesuffix(" please")
        name = PHRASES.get(phrase)
        if name in MUSIC_TOOLS:
            args = {"direction": phrase.split()[0]} if name == "set_music_volume" else {}
            commands.append((name, args))
            continue
        volume = re.fullmatch(r"(?:set (?:the )?)?volume (?:to )?(.+?)\s*(?:percent|%)?(?: kar do)?", phrase)
        percent = _percent(volume[1]) if volume else None
        track = re.fullmatch(r"play (music\d+)(?:\.mp3)?", phrase)
        if percent is not None:
            commands.append(("set_music_volume", {"percent": percent}))
        elif track:
            commands.append(("play_music", {"track": track[1]}))
        else:
            return []
    return commands if len(commands) <= 6 else []


def fallback(text, options, execute, language="english"):
    text = wake_text(text, options) or text
    results = []
    for phrase in re.split(r"\s+(?:and|aur|और)\s+|[,;।]", text.casefold()):
        phrase = phrase.strip(" .!?").removeprefix("please ")
        if phrase in PHRASES:
            args = {"direction": phrase.split()[0]} if PHRASES[phrase] == "set_music_volume" else {}
            name = PHRASES[phrase]
            results.append(tool_message(name, execute(name, args), language))
        else:
            volume = re.fullmatch(r"(?:set (?:the )?)?volume (?:to )?(\d{1,3})\s*(?:percent|%)?(?: kar do)?", phrase)
            track = re.fullmatch(r"play (.+)", phrase)
            if volume:
                name = "set_music_volume"
                results.append(tool_message(name, execute(name, {"percent": int(volume[1])}), language))
            elif track:
                name = "play_music"
                results.append(tool_message(name, execute(name, {"track": track[1]}), language))
    return "Fallback mode. " + (" ".join(results) or "Conversation requires Groq connectivity.")


@dataclass(frozen=True)
class Reply:
    text: str
    seconds: float
    api_seconds: float | None = None
    language: str | None = None


def transcribe(settings, wav, valid, preference=None, *, model=None):
    try:
        with wave.open(BytesIO(wav), "rb") as source:
            frames = source.getnframes()
            if ((source.getnchannels(), source.getframerate(), source.getsampwidth()) != (1, 16000, 2)
                    or not 0 < frames <= 16000 * settings.assistant.max_recording_seconds
                    or len(source.readframes(frames)) != frames * 2):
                raise ValueError("Invalid microphone WAV format.")
    except (EOFError, wave.Error):
        raise ValueError("Invalid microphone WAV format.") from None
    require(valid)
    if not settings.groq_api_key:
        raise ValueError("Whisper requires a configured Groq credential.")
    with _client(settings) as client:
        require(valid)
        started = perf_counter()
        hint = {"english": "en", "hindi": "hi"}.get(preference or settings.assistant.transcription_language)
        result = client.audio.transcriptions.create(
            model=model or settings.stt_model, file=("request.wav", wav, "audio/wav"),
            response_format="verbose_json", **({"language": hint} if hint else {}),
        )
        elapsed = perf_counter() - started
    require(valid)
    if not result.text.strip():
        raise ValueError("Whisper returned empty text.")
    detected = getattr(result, "language", None)
    return Reply(result.text.strip()[:4000], elapsed, language=detected if isinstance(detected, str) else None)


def converse(settings, history, text, valid, execute, language="auto", detected=None):
    options = settings.assistant
    language = response_language(text, language, detected)
    prompt = (
        f"You are {options.name}, a calm, helpful, slightly witty technical assistant. "
        "Answer the actual question directly. Give useful detail, examples or reasoning where appropriate. "
        f"Address the user as {options.address_style}. Answer conversational questions naturally. "
        f"Reply in {language}. Preserve Hindi Unicode, use feminine Hindi grammar, and use natural "
        "code-switching for Hinglish. Understand Romanized Hindi and Devanagari requests. "
        "Use the listed functions for automation, in the requested order. LED operations are mocks. "
        "Music tools control local MP3s. Use only a known filename or stem for a requested track. "
        "Never invent completed operations, reveal secrets, execute code, or bypass authorization."
    )
    messages = [{"role": "system", "content": prompt}, *history, {"role": "user", "content": text}]
    require(valid)
    started = perf_counter()
    if not settings.groq_api_key:
        answer = fallback(text, options, execute, language)
        return Reply(answer, perf_counter() - started, language=language)
    api_seconds = None
    try:
        with _client(settings) as client:
            require(valid)
            response = client.chat.completions.create(
                model=settings.llm_model, messages=messages, tools=list(TOOLS.values()),
                max_completion_tokens=options.written_tokens,
            )
            api_seconds = perf_counter() - started
        require(valid)
        message = response.choices[0].message
        if message.tool_calls:
            if len(message.tool_calls) > 6:
                raise ValueError("Too many proposed tools.")
            results = []
            for call in message.tool_calls:
                require(valid)
                try:
                    args = json.loads(call.function.arguments)
                except (TypeError, ValueError):
                    args = None
                name = call.function.name
                results.append(tool_message(name, execute(name, args), language))
            answer = " ".join(results)
        else:
            answer = message.content or "I could not generate a spoken response."
    except groq.GroqError as error:
        require(valid)
        answer = type(error).__name__ + ". " + fallback(text, options, execute, language)
    require(valid)
    return Reply(answer[:10000], perf_counter() - started, api_seconds, language)


def english_speech(settings, text, valid):
    require(valid)
    if not settings.groq_api_key:
        return "The response is displayed in the conversation."
    with _client(settings) as client:
        require(valid)
        response = client.chat.completions.create(
            model=settings.llm_model, max_completion_tokens=320,
            messages=[{"role": "system", "content": "Translate the provided text into concise spoken English. "
                       "Preserve reported outcomes and never add claims."},
                      {"role": "user", "content": text}],
        )
    require(valid)
    return response.choices[0].message.content or "The response is displayed in the conversation."
