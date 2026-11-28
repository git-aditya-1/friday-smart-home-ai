"""A single serial audio/agent worker driven by authenticated browser heartbeats."""

import sqlite3
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Event, RLock, Thread
from time import monotonic, perf_counter, sleep

import groq

from smart_home_ai.assistant import agent, audio, edge_speech
from smart_home_ai.assistant.language import preference, response_language, tool_message
from smart_home_ai.assistant.tts import WindowsSpeech
from smart_home_ai.media.player import MUSIC_TOOLS, MusicPlayer


@dataclass(frozen=True)
class Controls:
    microphone: bool = False
    upload: bool = False
    mode: str = "manual"
    mute: bool = False
    language: str | None = None
    english_fallback: bool = False
    neural_tts: bool = False
    neural_english: str = "en-IN-NeerjaNeural"
    neural_hindi: str = "hi-IN-SwaraNeural"


class Friday:
    def __init__(self, monitor, events):
        self.settings = monitor.settings
        self.gate = monitor.gate
        self.events = events
        self.lock = RLock()
        self.closed = Event()
        self.thread = None
        self.owner = self.token = None
        self.epoch = 0
        self.controls = Controls()
        self.next_listen = 0
        self.armed_until = 0
        self.history = []
        self.jobs = deque(maxlen=4)
        self.greeted_token = None
        self.member_name = ""
        self.state = "LOCKED"
        self.level = 0
        self.error = ""
        self.timings = {}
        self.tools = deque(maxlen=6)
        self.player = MusicPlayer(self.settings)
        self.speech = WindowsSpeech()
        self.language = self.settings.assistant.language
        self.detected = self.active_voice = self.hindi_available = None
        self.diagnostics = {}
        self.manual_stop = None

    def _event(self, reason):
        self.events.record(reason, "assistant", "assistant", reason, None)

    def _reset(self):
        self.epoch += 1
        self.armed_until = 0
        self.history.clear()
        self.jobs.clear()
        self.tools.clear()
        self.timings.clear()
        self.diagnostics.clear()
        self.manual_stop = None
        self.error = ""
        self.level = 0
        self.state = "LOCKED"

    def _finish_login(self, *, force_stop=False):
        if force_stop or (self.token and self.settings.music_stop_on_logout):
            self.player.execute("stop_music", {})
        self._reset()
        self.token = self.greeted_token = None
        self.member_name = ""
        self.language = self.settings.assistant.language
        self.detected = self.active_voice = None

    def heartbeat(self, owner, state, controls):
        with self.lock:
            token = state.session.token if state and state.authorized else None
            if not token or not self.gate.validates(token) or not self.gate.validates_for(owner, token):
                if self.owner == owner and self.token:
                    self._finish_login()
                    self._event("assistant-locked")
                return
            if self.closed.is_set():
                return
            if token != self.token or owner != self.owner:
                self._finish_login()
                self.owner, self.token = owner, token
                self.state = "READY"
                self.controls = controls
                self.language = controls.language or self.settings.assistant.language
                self.next_listen = 0
                self._event("assistant-enabled")
                self.member_name = state.session.name
            elif controls != self.controls:
                if controls.language != self.controls.language and controls.language:
                    self.language = controls.language
                self.epoch += 1
                self.jobs.clear()
                self.controls = controls
                self.state, self.error, self.level = "READY", "", 0
                self.armed_until = 0
                self.next_listen = 0
            if self.thread is None:
                self.thread = Thread(target=self._run, daemon=True, name="friday")
                self.thread.start()

    def logout(self, owner):
        with self.lock:
            if self.owner == owner:
                self._finish_login(force_stop=True)
                try:
                    self._event("assistant-locked")
                except (OSError, sqlite3.Error):
                    return

    def submit(self, owner, token, job, payload=""):
        with self.lock:
            if (owner != self.owner or token != self.token or not self._valid(self.epoch, token)
                    or job not in ("typed", "listen", "manual", "compare", "voice", "clear", "voices")):
                return False
            if job == "clear":
                self._reset()
                self.state = "READY"
                return True
            if job in ("listen", "manual", "compare") and not (self.controls.microphone and self.controls.upload):
                return False
            if job in ("manual", "compare") and (
                self.manual_stop is not None or any(action in ("manual", "compare") for action, _ in self.jobs)
            ):
                return False
            if len(self.jobs) >= self.jobs.maxlen:
                return False
            self.jobs.append((job, payload[:4000]))
            return True

    def stop_recording(self, owner, token):
        with self.lock:
            if owner == self.owner and self._valid(self.epoch, token) and self.manual_stop is not None:
                self.manual_stop.set()

    def debug_snapshot(self, owner, token):
        with self.lock:
            if owner == self.owner and self._valid(self.epoch, token):
                return dict(self.diagnostics), self.manual_stop is not None
            return {}, False

    def music_command(self, owner, token, name, args):
        with self.lock:
            if owner != self.owner or not self._valid(self.epoch, token) or name not in MUSIC_TOOLS:
                return {"status": "error", "message": "Music controls require the active login."}
            try:
                return agent.dispatch(
                    self.gate, token, name, args, self.settings.hardware_mode,
                    lambda: self._valid(self.epoch, token), self.player,
                )
            except agent.Cancelled:
                return {"status": "error", "message": "Login expired before music dispatch."}

    def languages(self, owner, token):
        with self.lock:
            if owner != self.owner or not self._valid(self.epoch, token):
                return None, None, None, None
            return self.language, self.detected, self.active_voice, self.hindi_available

    @contextmanager
    def _quiet_music(self, level, token):
        with self.player.attenuate(level):
            try:
                yield
            finally:
                with self.lock:
                    if (self.token == token and self.settings.music_stop_on_logout
                            and not self.gate.validates(token)):
                        self.player.execute("stop_music", {})

    def _valid(self, epoch, token):
        with self.lock:
            return (not self.closed.is_set() and epoch == self.epoch and token == self.token
                    and self.gate.validates(token) and self.gate.validates_for(self.owner, token))

    def snapshot(self, owner, token):
        with self.lock:
            if owner != self.owner or not self._valid(self.epoch, token):
                return "LOCKED", (), (), {}, 0, ""
            return (self.state, tuple(self.history), tuple(self.tools), dict(self.timings),
                    self.level, self.error)

    def _turn(self, job, payload, epoch, token, controls):
        options = self.settings.assistant

        def valid():
            return self._valid(epoch, token)

        def report(values):
            with self.lock:
                agent.require(valid)
                self.diagnostics.update(values)

        def redacted(text):
            for secret in (token, self.settings.groq_api_key):
                if secret:
                    text = text.replace(secret, "[redacted]")
            return text

        def update(state):
            with self.lock:
                agent.require(valid)
                self.state = state
                self._event("assistant-" + state.lower())

        def meter(level, voiced):
            with self.lock:
                agent.require(valid)
                self.level = level
                if voiced:
                    self.state = "RECORDING"

        def execute(name, args):
            update("EXECUTING")
            with self.lock:
                agent.require(valid)
                started = perf_counter()
                authorization = "passed"
                try:
                    result = agent.dispatch(
                        self.gate, token, name, args, self.settings.hardware_mode, valid, self.player,
                    )
                except agent.Cancelled:
                    self.diagnostics["Authorization"] = "blocked"
                    raise
                if result["status"] == "invalid":
                    authorization = "not dispatched (invalid arguments)"
                trace = {"tool": redacted(str(name)), "arguments": redacted(str(args)[:500]),
                         "authorization": authorization, "controller result": redacted(result["message"]),
                         "dispatch seconds": round(perf_counter() - started, 4)}
                self.diagnostics["Tools"] = [*self.diagnostics.get("Tools", [])[-5:], trace]
                self.tools.append(result["message"])
                self._event("assistant-tool-" + result["status"])
                return result

        user = None
        detected = None
        speech_language = "english"
        if job == "voices":
            available = (audio.voice_available(options) if options.require_female_voice
                         else self.speech.resolve(options, "hi") is not None)
            with self.lock:
                agent.require(valid)
                self.hindi_available = available
            return
        if job == "greet":
            name = payload
            answer = f"Welcome back, {name}. This is {options.name}. How may I assist you, {options.address_style}?"
            update("GREETING")
        elif job == "voice":
            answer = f"This is {options.name}, using {options.voice}."
        else:
            user = payload
            if job in ("listen", "auto", "manual", "compare"):
                if not controls.microphone or not controls.upload:
                    return
                update("LISTENING")
                def capture_valid():
                    return valid() and (job != "auto" or self.settings.music_auto_listen_while_playing
                                        or not self.player.playing())

                with self.lock:
                    agent.require(valid)
                    self.diagnostics.clear()
                    stop = Event() if job in ("manual", "compare") else None
                    self.manual_stop = stop
                started = perf_counter()
                try:
                    with self._quiet_music(0, token):
                        sleep(options.settling_seconds)
                        wav = audio.capture(
                            self.settings, capture_valid, meter, require_silence=job == "auto",
                            report=report, stop=stop,
                        )
                finally:
                    with self.lock:
                        if self.manual_stop is stop:
                            self.manual_stop = None
                report({"Capture stage seconds": round(perf_counter() - started, 3)})
                agent.require(valid)
                self._event("assistant-capture-finished")
                if wav is None:
                    report({"Capture result": "No usable complete utterance. Nothing uploaded."})
                    return
                update("TRANSCRIBING")
                if job == "compare":
                    for model in ("whisper-large-v3-turbo", "whisper-large-v3"):
                        try:
                            trial = agent.transcribe(self.settings, wav, valid, model=model)
                            report({model: {"text": redacted(trial.text), "language": trial.language,
                                            "seconds": round(trial.seconds, 3)}})
                        except groq.GroqError as error:
                            report({model: type(error).__name__})
                        except ValueError as error:
                            report({model: str(error)})
                    return
                transcription = agent.transcribe(self.settings, wav, valid)
                del wav
                with self.lock:
                    agent.require(valid)
                    self.timings["Whisper seconds"] = transcription.seconds
                    detected = self.detected = transcription.language
                    self._event("assistant-transcribed")
                user = transcription.text
                report({"Exact transcript": redacted(user), "Whisper model": self.settings.stt_model,
                        "Detected language": detected})
                if controls.mode == "wake" and job == "auto":
                    command = agent.wake_text(user, options)
                    if command == "":
                        self.armed_until = monotonic() + options.max_recording_seconds + 4
                        return
                    user = user if command is None and monotonic() < self.armed_until else command
                    self.armed_until = 0
                    if not user:
                        report({"Routing": "Wake phrase not found. No command dispatched."})
                        return
            update("THINKING")
            with self.lock:
                agent.require(valid)
                requested = preference(user)
                if requested:
                    self.language = requested
                language = self.language
                history = [{"role": role, "content": text} for role, text in self.history
                           if role in ("user", "assistant")]
            intents = agent.local_music_intents(user, options)
            speech_request = job in ("listen", "auto", "manual")
            if intents:
                report({"Routing": "Deterministic music command"})
                started = perf_counter()
                language = response_language(user, language, detected)
                answer = " ".join(tool_message(name, execute(name, args), language) for name, args in intents)
                reply = agent.Reply(answer, perf_counter() - started, language=language)
            else:
                report({"Routing": "Conversation", "LLM model": self.settings.llm_model})

                def conversational_tool(name, args):
                    if not speech_request:
                        return execute(name, args)
                    trace = {"tool": redacted(str(name)), "arguments": redacted(str(args)[:500]),
                             "authorization": "not dispatched (confirmation required)"}
                    with self.lock:
                        report({"Tools": [*self.diagnostics.get("Tools", [])[-5:], trace]})
                    return {"status": "confirmation-required", "message":
                            "Please enter the intended command in the typed box or use the music controls."}

                reply = agent.converse(self.settings, history, user, valid, conversational_tool, language, detected)
                if "Fallback mode." in reply.text:
                    report({"Routing": "Provider unavailable or unconfigured. Deterministic fallback."})
            speech_language = reply.language or "english"
            with self.lock:
                agent.require(valid)
                self.timings["Agent seconds"] = reply.seconds
                if reply.api_seconds is not None:
                    self.timings["Groq LLM seconds"] = reply.api_seconds
                else:
                    self.timings.pop("Groq LLM seconds", None)
                self._event("assistant-response-ready")
            answer = reply.text
        with self.lock:
            agent.require(valid)
            if user:
                self.history.append(("user", user))
            self.history.append(("assistant" if user else "local", answer))
            if job == "greet":
                self.greeted_token = token
            self.history = self.history[-2 * options.conversation_max_turns:]
        if not controls.mute and controls.neural_tts and job != "greet":
            spoken = answer if len(answer) <= 700 else answer[:700].rsplit(" ", 1)[0] + "…"
            update("SPEAKING")
            started = perf_counter()
            voice_ids = []
            played = False
            try:
                for phrase, voice_id in edge_speech.segments(
                    spoken, speech_language, controls.neural_english, controls.neural_hindi,
                ):
                    with self._quiet_music(self.settings.music_duck_volume, token):
                        mp3 = edge_speech.synthesize(redacted(phrase), voice_id, valid)
                        self.player.speak_mp3(mp3, options.volume, valid)
                    agent.require(valid)
                    played = True
                    voice_ids.append(voice_id)
            except (edge_speech.NeuralSpeechError, OSError) as error:
                report({"TTS provider": "Edge (unavailable)", "Speech error": str(error)})
                if played:
                    return
            else:
                sleep(options.settling_seconds)
                report({"TTS provider": "Edge (online)", "Last spoken voice": ", ".join(dict.fromkeys(voice_ids)),
                        "Speech and settling seconds": round(perf_counter() - started, 3)})
                with self.lock:
                    agent.require(valid)
                    self.active_voice = ", ".join(dict.fromkeys(voice_ids))
                return
        if not controls.mute:
            spoken, voice, voice_language = answer, options.voice, "english"
            selected_voice = None
            if speech_language in ("hindi", "hinglish"):
                if options.require_female_voice:
                    available = audio.voice_available(options)
                else:
                    selected_voice = self.speech.resolve(options, "hi")
                    available = selected_voice is not None
                with self.lock:
                    agent.require(valid)
                    self.hindi_available = available
                if available:
                    voice = selected_voice.name if selected_voice else options.hindi_voice
                    voice_language = speech_language
                elif controls.english_fallback:
                    spoken = agent.english_speech(self.settings, answer, valid)
                else:
                    with self.lock:
                        agent.require(valid)
                        self.active_voice = None
                    return
            with self._quiet_music(self.settings.music_duck_volume, token):
                update("SPEAKING")
                started = perf_counter()
                if len(spoken) > 700:
                    spoken = spoken[:700].rsplit(" ", 1)[0]
                    spoken += "। पूरा जवाब स्क्रीन पर है।" if voice_language != "english" else ". The rest is on screen."
                if not options.require_female_voice and selected_voice is None:
                    selected_voice = self.speech.resolve(options, "en")
                    if selected_voice is None:
                        raise ValueError("No compatible English SAPI voice is installed.")
                    voice = selected_voice.name
                speech_options = replace(options, voice=voice, language=voice_language)
                if selected_voice:
                    self.speech.speak(spoken, speech_options, selected_voice, valid)
                else:
                    audio.speak(spoken, speech_options, valid)
                report({"TTS provider": "Windows SAPI", "Last spoken voice": voice,
                        "Speech and settling seconds": round(perf_counter() - started, 3)})
            with self.lock:
                agent.require(valid)
                self.active_voice = voice
        if job == "greet":
            with self.lock:
                agent.require(valid)
                self._event("assistant-greeted")

    def _run(self):
        while not self.closed.wait(0.08):
            with self.lock:
                epoch, token, controls = self.epoch, self.token, self.controls
                if not self._valid(epoch, token):
                    if token:
                        self._finish_login()
                    continue
                if self.settings.assistant.auto_greet and self.greeted_token != token:
                    job, payload = "greet", self.member_name
                elif self.jobs:
                    job, payload = self.jobs.popleft()
                elif (controls.mode != "manual" and controls.microphone and controls.upload
                      and (self.settings.music_auto_listen_while_playing or not self.player.playing())
                      and monotonic() >= self.next_listen):
                    job, payload = "auto", ""
                else:
                    continue
            try:
                self._turn(job, payload, epoch, token, controls)
            except agent.Cancelled:
                pass
            except (OSError, RuntimeError, ValueError, TypeError, IndexError, AttributeError,
                    ImportError, sqlite3.Error, groq.GroqError) as error:
                with self.lock:
                    if self._valid(epoch, token):
                        self.error = str(error) if type(error) is ValueError and str(error).startswith(
                            ("Configured female", "Whisper returned", "Whisper requires", "Windows speech")
                        ) else f"Assistant operation failed ({type(error).__name__})."
                        self.diagnostics["Error stage"] = self.state
                        self.diagnostics["Error"] = self.error
                        self.state = "ERROR"
                        self.next_listen = float("inf")
            finally:
                with self.lock:
                    if self._valid(epoch, token) and self.state != "ERROR":
                        self.state = "WAITING"
                        self.next_listen = monotonic() + 0.5
                    self.level = 0

    def close(self):
        self.closed.set()
        with self.lock:
            self._reset()
            self.player.close()
            self.state = "STOPPED"
        if self.thread:
            self.thread.join(timeout=2)
            try:
                self._event("assistant-stopped")
            except (OSError, sqlite3.Error):
                return
