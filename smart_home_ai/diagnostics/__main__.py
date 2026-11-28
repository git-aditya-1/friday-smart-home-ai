"""Run one probe at a time; interactive actions are opt-in."""

import argparse
from collections.abc import Sequence

from smart_home_ai.config import ConfigurationError, load_settings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="check", required=True)
    commands.add_parser("config")
    commands.add_parser("groq")
    commands.add_parser("serial")
    webcam = commands.add_parser("webcam")
    webcam.add_argument("--preview", action="store_true")
    mic = commands.add_parser("microphone")
    mic.add_argument("--record", action="store_true")
    mic.add_argument("--transcribe", action="store_true")
    speech = commands.add_parser("speech")
    speech.add_argument("--speak", action="store_true")
    speech.add_argument("--rate", type=int, default=175)
    speech.add_argument("--volume", type=float, default=0.8)
    music = commands.add_parser("music")
    music.add_argument("--play", action="store_true")
    args = parser.parse_args(argv)
    if args.check == "microphone" and args.transcribe and not args.record:
        parser.error("--transcribe requires --record")

    try:
        settings = load_settings()
    except ConfigurationError as error:
        print(f"FAILED configuration: {error}")
        return 1

    if args.check == "config":
        print("PASSED configuration validated.")
        print(f"Groq credential: {'configured' if settings.groq_api_key else 'missing'}.")
        print(f"Hardware mode: {settings.hardware_mode}; threshold awaits calibration.")
        return 0
    if args.check == "groq":
        from smart_home_ai.diagnostics import groq_api

        return groq_api.run(settings)
    if args.check == "webcam":
        from smart_home_ai.diagnostics import webcam

        return webcam.run(settings, preview=args.preview)
    if args.check == "microphone":
        from smart_home_ai.diagnostics import microphone

        return microphone.run(settings, record=args.record, upload=args.transcribe)
    if args.check == "speech":
        from smart_home_ai.diagnostics import speech

        return speech.run(speak=args.speak, rate=args.rate, volume=args.volume)
    if args.check == "music":
        from smart_home_ai.diagnostics import music

        return music.run(settings, play=args.play)
    from smart_home_ai.diagnostics import serial_ports

    return serial_ports.run(settings)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nMANUAL CONFIRMATION PENDING: diagnostic cancelled.")
        raise SystemExit(2) from None
