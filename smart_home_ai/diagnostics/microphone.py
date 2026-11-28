"""Probe audio formats and optionally record and transcribe a short sample."""

import io
import wave
from contextlib import contextmanager
from math import gcd
from pathlib import Path
from tempfile import gettempdir
from threading import Event

import numpy as np
from scipy.signal import resample_poly

from smart_home_ai.config import Settings
from smart_home_ai.diagnostics.console import confirm
from smart_home_ai.runtime.file_lock import lock_file

RECORD_SECONDS = 5


@contextmanager
def microphone_lease():
    with (Path(gettempdir()) / "smart-home-ai-microphone.lock").open("a+b") as permit:
        try:
            lock_file(permit)
        except OSError:
            raise OSError("Another SmartHome AI recording owns the microphone.") from None
        yield


def _supported(device: int, rate: int, channels: int) -> bool:
    import sounddevice as sd

    try:
        sd.check_input_settings(device=device, channels=channels, samplerate=rate, dtype="int16")
    except (sd.PortAudioError, ValueError):
        return False
    return True


def _record(device: int, rate: int, channels: int) -> np.ndarray:
    import sounddevice as sd

    target = rate * RECORD_SECONDS
    samples = np.empty((target, channels), dtype=np.int16)
    finished = Event()
    offset = 0
    had_overflow = False

    def receive(indata: np.ndarray, frames: int, timing: object, status: sd.CallbackFlags) -> None:
        nonlocal offset, had_overflow
        had_overflow |= status.input_overflow
        count = min(frames, target - offset)
        samples[offset:offset + count] = indata[:count]
        offset += count
        if offset == target:
            finished.set()
            raise sd.CallbackStop

    with microphone_lease(), sd.InputStream(
        device=device, samplerate=rate, channels=channels, dtype="int16", callback=receive
    ):
        if not finished.wait(RECORD_SECONDS + 3):
            raise TimeoutError
    if had_overflow:
        print("Input overflow occurred. Repeat the test if the recording sounds incomplete.")
    return samples


def _wav(samples: np.ndarray, rate: int) -> bytes:
    mono = samples.astype(np.float64).mean(axis=1)
    if rate != 16000:
        divisor = gcd(rate, 16000)
        mono = resample_poly(mono, 16000 // divisor, rate // divisor)
    pcm = np.clip(np.rint(mono), -32768, 32767).astype("<i2")
    return pcm_wav(pcm.reshape(-1, 1), 16000)


def pcm_wav(samples: np.ndarray, rate: int) -> bytes:
    pcm = samples.astype("<i2", copy=False)
    stream = io.BytesIO()
    with wave.open(stream, "wb") as output:
        output.setparams((samples.shape[1], 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(pcm.tobytes())
    return stream.getvalue()


def run(settings: Settings, record: bool = False, upload: bool = False) -> int:
    import sounddevice as sd

    try:
        for index, info in enumerate(sd.query_devices()):
            print(
                f"{index}: {info['name']} | input {info['max_input_channels']} ch | "
                f"output {info['max_output_channels']} ch | native {info['default_samplerate']:g} Hz"
            )
        device = int(sd.default.device[0])
        if device < 0:
            print("FAILED microphone: Windows has no default input device.")
            return 1
        info = sd.query_devices(device, "input")
        native = round(info["default_samplerate"])
        print(f"Default microphone: {device}: {info['name']}")
        standard = _supported(device, 16000, 1)
        print(f"16000 Hz mono supported: {'yes' if standard else 'no'}")
        formats = [(settings.audio_sample_rate, settings.audio_channels), (native, 1)]
        if info["max_input_channels"] >= 2:
            formats.append((native, 2))
        chosen = next(
            ((rate, channels) for rate, channels in formats if _supported(device, rate, channels)),
            None,
        )
        if chosen is None:
            print("FAILED microphone: neither the configured format nor a native format is usable.")
            return 1
        rate, channels = chosen
        print(f"PASSED microphone format probe: {rate} Hz, {channels} channel(s).")
        if not record:
            return 0
        if not confirm("Record five seconds from the default microphone?"):
            print("MANUAL CONFIRMATION PENDING: recording skipped.")
            return 2
        print("Recording for five seconds now. Speak the test sentence.", flush=True)
        samples = _record(device, rate, channels)
    except TimeoutError:
        print("FAILED microphone capture timed out.")
        return 1
    except (sd.PortAudioError, ValueError, OSError):
        print("FAILED audio device access. Check Windows microphone privacy and default devices.")
        return 1

    rms = float(np.sqrt(np.mean((samples.astype(np.float64) / 32768) ** 2)))
    peak = float(np.max(np.abs(samples.astype(np.float64))) / 32768)
    print(f"Recording level: RMS {rms:.4f}, peak {peak:.4f} (0–1 full scale).")
    if rms < 0.001 or peak < 0.005:
        print("FAILED recording is silent or too quiet. Check input gain and repeat.")
        return 1
    print("PASSED microphone captured a measurable signal.")
    if not upload:
        return 0
    if not settings.groq_api_key:
        print("FAILED Whisper transcription: GROQ_API_KEY is missing.")
        return 1
    if not confirm("Send this recording to Groq for Whisper transcription?"):
        print("MANUAL CONFIRMATION PENDING: audio upload skipped.")
        return 2
    from smart_home_ai.diagnostics.groq_api import transcribe

    return transcribe(settings, _wav(samples, rate))
