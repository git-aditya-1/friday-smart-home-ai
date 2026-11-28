"""Serialized playback of MP3s from the configured local library."""

from contextlib import contextmanager
from io import BytesIO
from threading import RLock
from time import monotonic, sleep

from smart_home_ai.diagnostics.music import discover_mp3s

MUSIC_TOOLS = frozenset({
    "play_music", "pause_music", "resume_music", "stop_music", "next_track", "previous_track",
    "set_music_volume", "increase_music_volume", "decrease_music_volume", "get_music_status",
    "list_available_tracks", "mute_music", "unmute_music",
})


class MusicPlayer:
    def __init__(self, settings, pygame=None):
        self.settings = settings
        self._pygame = pygame
        self._mixer = None
        self._lock = RLock()
        self._levels = []
        self.track = None
        self.status = "IDLE"
        self.volume = settings.music_default_volume
        self.muted = False
        self.last_result = self.error = ""

    def _library(self):
        return discover_mp3s(self.settings.music_directory)

    def _apply_volume(self):
        if self._mixer:
            self._mixer.music.set_volume(0 if self.muted else min([self.volume, *self._levels]) / 100)

    def _device(self):
        if self._mixer is None:
            if self._pygame is None:
                import pygame

                self._pygame = pygame
            try:
                self._pygame.mixer.init()
            except self._pygame.error:
                raise OSError("Audio output is unavailable. Check the Windows playback device.") from None
            self._mixer = self._pygame.mixer
        return self._mixer.music

    def _refresh(self):
        if self.status == "PLAYING" and self._mixer and not self._mixer.music.get_busy():
            self.status = "STOPPED"
            self.last_result = "Track finished."

    def snapshot(self):
        with self._lock:
            try:
                tracks = [path.name for path in self._library()]
            except (OSError, RuntimeError):
                tracks = []
            self._refresh()
            position = self._mixer.music.get_pos() if self.status == "PLAYING" else -1
            return {"status": self.status, "track": self.track, "tracks": tracks,
                    "volume": self.volume, "muted": self.muted, "error": self.error,
                    "last_result": self.last_result,
                    "position_seconds": position / 1000 if position >= 0 else None}

    def playing(self):
        with self._lock:
            self._refresh()
            return self.status == "PLAYING"

    def speak_mp3(self, data, volume, valid):
        from smart_home_ai.diagnostics.microphone import microphone_lease

        channel = None
        with microphone_lease():
            try:
                if not valid():
                    return
                with self._lock:
                    self._device()
                    sound = self._mixer.Sound(file=BytesIO(data))
                    sound.set_volume(volume)
                    channel = sound.play()
                    if channel is None:
                        raise OSError("No audio playback channel is available.")
                deadline = monotonic() + 45
                while channel.get_busy() and valid():
                    if monotonic() >= deadline:
                        raise OSError("Neural speech playback timed out.")
                    sleep(0.025)
            except (RuntimeError, ValueError):
                raise OSError("Could not play the synthesized speech.") from None
            finally:
                if channel is not None:
                    with self._lock:
                        if self._mixer:
                            channel.stop()

    @contextmanager
    def attenuate(self, level):
        with self._lock:
            self._levels.append(level)
        try:
            with self._lock:
                self._apply_volume()
            yield
        finally:
            with self._lock:
                self._levels.remove(level)
                self._apply_volume()

    def execute(self, tool, args):
        with self._lock:
            try:
                self._refresh()
                message = self._execute(tool, args)
            except ValueError as error:
                self.error = str(error)
                return {"status": "error", "message": self.error}
            except (OSError, RuntimeError) as error:
                if self._mixer:
                    self._mixer.music.stop()
                self.status = "ERROR"
                self.error = str(error)
                return {"status": "error", "message": self.error}
            self.last_result, self.error = message, ""
            return {"status": "ok", "message": message, "playback": self.snapshot()}

    def _execute(self, tool, args):
        if tool in ("play_music", "next_track", "previous_track", "list_available_tracks"):
            try:
                tracks = self._library()
            except (OSError, RuntimeError):
                raise ValueError("Music directory is unavailable.") from None
            names = [path.name for path in tracks]
            if tool == "list_available_tracks":
                return ", ".join(names) if names else "No local MP3 tracks found."
            if not tracks:
                raise ValueError("No local MP3 tracks found.")
            if tool != "play_music":
                if len(tracks) == 1:
                    return "Only one track is available. Playback state is unchanged."
                current = names.index(self.track) if self.track in names else None
                offset = 1 if tool == "next_track" else -1
                index = (current + offset) % len(tracks) if current is not None else (0 if offset > 0 else -1)
                path = tracks[index]
            else:
                label = args.get("track")
                matches = [path for path in tracks if label is None or label.casefold()
                           in (path.name.casefold(), path.stem.casefold())]
                if not matches or (label is not None and len(matches) != 1):
                    raise ValueError("Choose an unambiguous track from the local library.")
                path = matches[0]
            music = self._device()
            try:
                root = self.settings.music_directory.resolve(strict=True)
                resolved = path.resolve(strict=True)
                if not resolved.is_relative_to(root):
                    raise ValueError("Track is outside the local music library.")
                music.load(str(resolved))
                self._apply_volume()
                music.play()
            except self._pygame.error:
                raise OSError("Pygame could not load or start the selected MP3.") from None
            self.track, self.status = path.name, "PLAYING"
            return f"Playback started for {self.track}."
        if tool == "pause_music" and self.status == "PLAYING":
            self._mixer.music.pause()
            self.status = "PAUSED"
            return "Music paused."
        if tool == "resume_music" and self.status == "PAUSED":
            self._mixer.music.unpause()
            self.status = "PLAYING"
            return "Music resumed."
        if tool == "stop_music":
            if self._mixer:
                self._mixer.music.stop()
            self.status = "STOPPED"
            return "Music stopped."
        if tool == "get_music_status":
            return f"{self.track or 'No track selected'} · {self.status} · volume {self.volume}%."
        if tool in ("mute_music", "unmute_music"):
            self.muted = tool == "mute_music"
            self._apply_volume()
            return "Music muted." if self.muted else "Music unmuted."
        if tool in ("set_music_volume", "increase_music_volume", "decrease_music_volume"):
            if "percent" in args:
                if type(args["percent"]) is not int or not 0 <= args["percent"] <= 100:
                    raise ValueError("Volume must be an integer from 0 to 100.")
                self.volume = args["percent"]
            else:
                increase = tool == "increase_music_volume" or args.get("direction") == "increase"
                self.volume = min(100, max(0, self.volume + (10 if increase else -10)))
            self._apply_volume()
            return f"Music volume set to {self.volume}%."
        raise ValueError("Operation is unavailable in the current playback state.")

    def close(self):
        with self._lock:
            if self._mixer:
                try:
                    self._mixer.music.stop()
                finally:
                    self._mixer.quit()
                    self._mixer = None
            self.status = "STOPPED"
