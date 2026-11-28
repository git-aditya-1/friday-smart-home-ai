"""Probe Windows SAPI voices and optionally speak a test sentence."""

from time import monotonic, sleep

import pyttsx3

from smart_home_ai.diagnostics.console import confirm

TEST_SENTENCE = "SmartHome AI voice assistant is working successfully."


def run(speak: bool = False, rate: int = 175, volume: float = 0.8) -> int:
    if not 80 <= rate <= 400 or not 0 <= volume <= 1:
        print("FAILED speech settings: use rate 80–400 and volume 0–1.")
        return 1
    try:
        from comtypes import COMError
        from pywintypes import com_error
    except ImportError:
        print("FAILED Windows SAPI dependencies are unavailable.")
        return 1
    engine = None
    loop_started = False
    subscriptions = []
    completed = None

    def finished(name: str, success: bool) -> None:
        nonlocal completed
        completed = success

    def failed(name: str, exception: Exception) -> None:
        nonlocal completed
        completed = False

    try:
        engine = pyttsx3.init("sapi5")
        voices = engine.getProperty("voices")
        default = engine.getProperty("voice")
        if not voices:
            print("FAILED Windows SAPI returned no voices.")
            return 1
        for voice in voices:
            print(f"Voice: {voice.name}")
        default_name = next((voice.name for voice in voices if voice.id == default), None)
        print(f"PASSED Windows SAPI initialized. Default voice: {default_name or default}.")
        if not speak:
            return 0
        if not confirm("Speak the test sentence through the Windows default audio output?"):
            print("MANUAL CONFIRMATION PENDING: speech skipped.")
            return 2
        engine.setProperty("rate", rate)
        engine.setProperty("volume", volume)
        subscriptions.append(engine.connect("finished-utterance", finished))
        subscriptions.append(engine.connect("error", failed))
        engine.say(TEST_SENTENCE, "diagnostic")
        engine.startLoop(False)
        loop_started = True
        deadline = monotonic() + 15
        while completed is None and monotonic() < deadline:
            engine.iterate()
            sleep(0.02)
        if completed is not True:
            print("FAILED Windows speech playback timed out or reported an error.")
            return 1
    except (COMError, com_error, ImportError, OSError, RuntimeError, ValueError):
        print("FAILED Windows SAPI initialization or playback.")
        return 1
    finally:
        if engine is not None:
            for subscription in subscriptions:
                if subscription is not None:
                    engine.disconnect(subscription)
            try:
                engine.stop()
            finally:
                if loop_started:
                    engine.endLoop()
    if confirm("Was the spoken test sentence audible?"):
        print("PASSED speech audibility confirmed by the listener.")
        return 0
    print("MANUAL CONFIRMATION PENDING: speech audibility was not confirmed.")
    return 2
