"""Short in-memory utterances and interruptible Windows SAPI speech."""

from collections import deque
from time import monotonic, sleep

import numpy as np

from smart_home_ai.assistant.agent import require
from smart_home_ai.diagnostics.microphone import (
    _supported,
    _wav,
    microphone_lease,
    pcm_wav,
)


def capture(settings, valid, meter, **options):
    import sounddevice as sd

    try:
        with microphone_lease():
            return _capture(sd, settings, valid, meter, **options)
    except sd.PortAudioError:
        raise OSError("Microphone unavailable.") from None


def _capture(sd, settings, valid, meter, *, require_silence=False, report=None, stop=None, raw=False):
    options = settings.assistant
    if raw and stop is None:
        raise ValueError("Raw diagnostic recording requires manual stop controls.")
    require(valid)
    selection = options.microphone_device
    device = int(sd.default.device[0]) if selection == "default" else (
        int(selection) if selection.isascii() and selection.isdigit() else selection
    )
    info = sd.query_devices(device, "input")
    native = round(info["default_samplerate"])
    formats = [(settings.audio_sample_rate, settings.audio_channels), (native, 1), (native, 2)]
    chosen = next((fmt for fmt in formats if _supported(device, *fmt)), None)
    if chosen is None:
        raise ValueError("No supported microphone format.")
    rate, channels = chosen
    block = max(1, rate // 20)
    chunks = []
    history = deque(maxlen=max(1, round(options.preroll_seconds * rate / block)))
    noise = deque(maxlen=20)
    silent = voiced = 0
    frames = 0
    onset = None
    floor = peak = 0.0
    clipped = 0
    end = "recording limit"
    start = monotonic()
    require(valid)
    with sd.InputStream(device=device, samplerate=rate, channels=channels, dtype="int16") as stream:
        while monotonic() - start < options.max_recording_seconds:
            require(valid)
            if stop is not None and stop.is_set():
                end = "manual stop"
                break
            if frames >= rate * options.max_recording_seconds:
                break
            if stop is None and not voiced and monotonic() - start >= options.listen_timeout_seconds:
                end = "speech onset timeout"
                break
            if stream.read_available < block:
                sleep(0.015)
                continue
            samples, overflow = stream.read(block)
            if samples.ndim != 2 or samples.shape[1] != channels or samples.dtype != np.int16:
                raise ValueError("Unexpected microphone PCM format.")
            frames += len(samples)
            require(valid)
            if overflow:
                raise ValueError("Microphone input overflow.")
            centered = samples.astype(float) - samples.mean(axis=0)
            level = float(np.sqrt(np.mean((centered / 32768) ** 2)))
            peak = max(peak, float(np.max(np.abs(samples.astype(float)))) / 32768)
            clipped += int(np.count_nonzero((samples >= 32767) | (samples <= -32768)))
            threshold = max(options.energy_threshold, min(0.12, floor * options.noise_multiplier))
            if level >= threshold:
                if onset is None:
                    onset = (frames - block) / rate
                    if stop is None:
                        chunks.extend(history)
                voiced += block
                silent = 0
            else:
                silent += block
                if onset is None:
                    noise.append(level)
                    floor = float(np.median(noise))
            meter(level, bool(voiced))
            if voiced or stop is not None:
                chunks.append(samples.copy())
                if stop is None and silent / rate >= options.silence_seconds:
                    end = "end-of-speech silence"
                    break
            else:
                history.append(samples.copy())
    require(valid)
    if report is not None:
        report({
            "Microphone": info.get("name", str(device)), "Native Hz": native, "Capture Hz": rate,
            "Channels": channels, "Noise floor RMS": floor, "Peak": peak,
            "Clipped samples": clipped, "Captured seconds": frames / rate,
            "Speech onset seconds": onset, "End condition": end, "Speech seconds": voiced / rate,
        })
    if raw:
        return pcm_wav(np.concatenate(chunks), rate) if chunks else None
    if require_silence and silent / rate < options.silence_seconds:
        return None
    return _wav(np.concatenate(chunks), rate) if voiced / rate >= 0.2 else None


def select_voice(voices, configured, locale=None):
    known = {"zira": "en", "kalpana": "hi"}
    for voice in voices:
        name = voice.name.casefold()
        known_locale = next((code for label, code in known.items() if label in name), None)
        languages = {str(code).lower().replace("_", "-").split("-")[0]
                     for code in getattr(voice, "languages", ()) or ()}
        if known_locale:
            languages.add(known_locale)
        gender = str(voice.gender).casefold()
        female = gender == "female" or (gender != "male" and known_locale is not None)
        if configured.casefold() in name and female and (locale is None or locale in languages):
            return voice.id
    raise ValueError(f"Configured female Windows voice unavailable: {configured}.")


def voice_available(options):
    import pythoncom
    import pyttsx3
    from comtypes import COMError
    from pywintypes import com_error

    pythoncom.CoInitialize()
    try:
        engine = pyttsx3.init("sapi5")
        select_voice(engine.getProperty("voices"), options.hindi_voice, "hi")
        return True
    except (ValueError, COMError, com_error):
        return False
    finally:
        pythoncom.CoUninitialize()


def speak(text, options, valid, *, voice_id=None):
    import pythoncom
    from comtypes import COMError
    from pywintypes import com_error

    pythoncom.CoInitialize()
    try:
        with microphone_lease():
            _speak(text, options, valid, voice_id=voice_id)
    except (COMError, com_error):
        raise OSError("Windows SAPI speech failed.") from None
    finally:
        pythoncom.CoUninitialize()


def _speak(text, options, valid, *, voice_id=None):
    import pyttsx3

    require(valid)
    engine = pyttsx3.init("sapi5")
    loop = False
    try:
        locale = "hi" if options.language in ("hindi", "hinglish") else "en"
        voices = engine.getProperty("voices")
        if voice_id is not None and not any(voice.id == voice_id for voice in voices):
            raise ValueError("Selected Windows voice is unavailable.")
        engine.setProperty("voice", voice_id or select_voice(voices, options.voice, locale))
        engine.setProperty("rate", options.speech_rate)
        engine.setProperty("volume", options.volume)
        require(valid)
        engine.say(text)
        engine.startLoop(False)
        loop = True
        deadline = monotonic() + 45
        while monotonic() < deadline:
            require(valid)
            engine.iterate()
            if not engine.isBusy():
                break
            sleep(0.025)
        else:
            raise ValueError("Windows speech timed out.")
    finally:
        try:
            engine.stop()
        finally:
            if loop:
                engine.endLoop()
    sleep(options.settling_seconds)
