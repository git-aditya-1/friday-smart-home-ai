"""Discover local MP3s and test the mixer without modifying the library."""

from pathlib import Path
from time import monotonic, sleep

from smart_home_ai.config import Settings
from smart_home_ai.diagnostics.console import confirm


def discover_mp3s(directory: Path) -> list[Path]:
    root = directory.resolve(strict=True)
    paths = []
    for candidate in root.iterdir():
        if (
            candidate.suffix.lower() == ".mp3"
            and candidate.is_file()
            and candidate.resolve().is_relative_to(root)
        ):
            paths.append(candidate)
    return sorted(paths, key=lambda path: (path.name.casefold(), path.name))


def run(settings: Settings, play: bool = False) -> int:
    import os

    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    try:
        tracks = discover_mp3s(settings.music_directory)
    except (OSError, RuntimeError):
        print("FAILED music directory is missing or inaccessible.")
        return 1
    for track in tracks:
        print(f"Local MP3: {track.name}")
    target = next((track for track in tracks if track.name.casefold() == "music1.mp3"), None)
    if target is None:
        print("FAILED music1.mp3 is missing from the local MP3 library.")
        return 1
    try:
        pygame.mixer.init()
    except pygame.error:
        print("FAILED Pygame mixer initialization. Check the default Windows audio output.")
        return 1
    try:
        pygame.mixer.music.load(str(target))
        print("PASSED Pygame mixer initialized and loaded music1.mp3.")
        if not play:
            return 0
        if not confirm("Play up to five seconds of music1.mp3?"):
            print("MANUAL CONFIRMATION PENDING: music playback skipped.")
            return 2
        pygame.mixer.music.set_volume(0.4)
        pygame.mixer.music.play()
        deadline = monotonic() + 5
        while pygame.mixer.music.get_busy() and monotonic() < deadline:
            sleep(0.05)
    except (pygame.error, OSError):
        print("FAILED MP3 decoding or playback. Check the file and audio device.")
        return 1
    finally:
        try:
            pygame.mixer.music.stop()
        finally:
            pygame.mixer.quit()
    if confirm("Was the music audible?"):
        print("PASSED MP3 audibility confirmed by the listener.")
        return 0
    print("MANUAL CONFIRMATION PENDING: music audibility was not confirmed.")
    return 2
