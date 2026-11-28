"""Loopback-only voice laboratory with no authentication or automation dependency."""

from dataclasses import replace
from threading import Event, Lock, Thread
from time import monotonic, perf_counter

import groq
import numpy as np
import streamlit as st

from smart_home_ai.assistant import agent, audio, edge_speech
from smart_home_ai.assistant.tts import WindowsSpeech
from smart_home_ai.config import load_settings
from smart_home_ai.diagnostics.voice_corpus import CORPUS, word_error_rate
from smart_home_ai.diagnostics.voice_workbench import (
    CHAT_MODELS,
    WHISPER_MODELS,
    direct_chat,
    whisper_wav,
)
from smart_home_ai.media.player import MusicPlayer

PREVIEWS = {
    "en": "Hello. This is FRIDAY. Can you hear the entire sentence clearly?",
    "hi": "नमस्ते। मैं फ्राइडे हूँ। क्या आप पूरा वाक्य साफ़ सुन पा रहे हैं?",
}


class LabAudio:
    def __init__(self):
        self.lock = Lock()
        self.stop = Event()
        self.thread = None
        self.until = 0.0
        self.output = None
        self.metrics = {}
        self.level = 0.0
        self.error = ""
        self.listed_voices = ()

    def heartbeat(self):
        with self.lock:
            now = monotonic()
            busy = self.thread is not None and self.thread.is_alive()
            if busy and self.until and now >= self.until:
                self.output = None
                self.metrics = {}
            if not busy or now < self.until:
                self.until = now + 8

    def valid(self):
        with self.lock:
            return monotonic() < self.until

    def start(self, operation, *, record=False):
        with self.lock:
            if self.thread and self.thread.is_alive():
                return
            self.stop.clear()
            self.error = ""
            if record:
                self.output, self.metrics = None, {}
            self.thread = Thread(target=self._work, args=(operation, record), daemon=True)
            self.thread.start()

    def _work(self, operation, record):
        try:
            result = operation()
            with self.lock:
                if record and monotonic() < self.until:
                    self.output = result
        except agent.Cancelled:
            pass
        except edge_speech.NeuralSpeechError as error:
            with self.lock:
                self.error = str(error)
        except (OSError, RuntimeError, ValueError, ImportError) as error:
            with self.lock:
                self.error = f"Local audio operation failed ({type(error).__name__})."

    def record(self, settings):
        def meter(level, _):
            with self.lock:
                self.level = level

        def report(values):
            with self.lock:
                self.metrics = values

        started = perf_counter()
        result = audio.capture(settings, self.valid, meter, stop=self.stop, report=report, raw=True)
        with self.lock:
            self.metrics["Capture stage seconds"] = round(perf_counter() - started, 3)
        return result

    def snapshot(self):
        with self.lock:
            return (bool(self.thread and self.thread.is_alive()), self.output,
                    dict(self.metrics), self.level, self.error, self.listed_voices)


def _waveform(wav):
    from io import BytesIO
    from wave import open as open_wave

    with open_wave(BytesIO(wav)) as source:
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(float)
    bins = np.array_split(samples, min(600, len(samples)))
    return {"minimum": [chunk.min() / 32768 for chunk in bins],
            "maximum": [chunk.max() / 32768 for chunk in bins]}


def _transcription(settings, wav, metrics, consent):
    st.subheader("Transcription comparison")
    group = st.selectbox("Reference language", tuple(CORPUS))
    references = [text for text, _ in CORPUS[group]]
    selected = st.selectbox("Reference utterance", references)
    reference = st.text_input("Expected words", selected, key=f"reference-{selected}")
    hint = st.selectbox("Whisper language hint", ("auto", "english", "hindi"))
    usable = bool(wav and metrics.get("Speech seconds", 0) >= 0.2)
    if st.button("Send the same recording to both Whisper models", disabled=not (consent and usable)):
        try:
            payload = whisper_wav(wav)
        except ValueError as error:
            st.warning(str(error))
            return
        reports = {}
        scores = st.session_state.setdefault("lab_scores", {})
        expected = dict(CORPUS[group])[selected]
        for model in WHISPER_MODELS:
            try:
                reply = agent.transcribe(settings, payload, lambda: consent, hint, model=model)
                score = word_error_rate(reference, reply.text)
                if reference == selected:
                    intents = ",".join(name for name, _ in agent.local_music_intents(reply.text, settings.assistant))
                    scores[(group, selected, model)] = (score, intents == expected)
                reports[model] = (reply.text, reply.language, reply.seconds, score)
            except (ValueError, groq.GroqError) as error:
                reports[model] = (None, None, None, type(error).__name__)
        st.session_state.lab_transcripts = reports
    for model, (text, language, seconds, score) in st.session_state.get("lab_transcripts", {}).items():
        if text is None:
            st.warning(f"{model} · {score}")
        else:
            st.caption(f"{model} · detected {language} · {seconds:.2f} s · WER {score:.1%}"
                       if score is not None else f"{model} · detected {language} · {seconds:.2f} s")
            st.text(text)
    if wav and not usable:
        st.info("The capture contained insufficient detected speech. Listen locally and record again before uploading.")
    scores = st.session_state.get("lab_scores", {})
    summaries = []
    for language in CORPUS:
        for model in WHISPER_MODELS:
            rows = [value for key, value in scores.items() if key[0] == language and key[2] == model]
            if rows:
                summaries.append({"Language": language, "Model": model, "Utterances": len(rows),
                                  "Mean WER": f"{sum(row[0] for row in rows) / len(rows):.1%}",
                                  "Exact local routing": f"{sum(row[1] for row in rows) / len(rows):.1%}"})
    if summaries:
        st.caption("Session-only scores. Routing uses the exact parser. Review code-switched spelling and intent by ear.")
        st.dataframe(summaries, hide_index=True)


def _chat(settings, consent):
    st.subheader("Direct model comparison")
    with st.form("direct-chat"):
        text = st.text_area("Prompt sent to both models", max_chars=5000)
        follow = st.checkbox("Include each model’s previous answer for a follow-up")
        send = st.form_submit_button("Compare GPT-OSS models", disabled=not consent)
    if send and text.strip():
        histories = st.session_state.setdefault("lab_chat_history", {})
        reports = {}
        for model in CHAT_MODELS:
            messages = [*(histories.get(model, []) if follow else []), {"role": "user", "content": text}]
            try:
                result = direct_chat(settings, model, messages, lambda: consent)
                histories[model] = [*messages, {"role": "assistant", "content": result.content}][-8:]
                reports[model] = result
            except (ValueError, IndexError, groq.GroqError) as error:
                reports[model] = type(error).__name__
        st.session_state.lab_chat_reports = reports
    for model, result in st.session_state.get("lab_chat_reports", {}).items():
        st.write(model)
        if isinstance(result, str):
            st.warning(result)
        else:
            st.caption(f"{result.seconds:.2f} s · finish reason {result.finish_reason}")
            st.text(result.content or "(Empty response)")


def main():
    st.set_page_config(page_title="FRIDAY Voice Lab")
    st.title("FRIDAY Voice Lab")
    st.caption("Local audio diagnostics. Use with FRIDAY stopped. Audio stays in memory unless you choose cloud comparison.")
    settings = load_settings()
    if "voice_lab" not in st.session_state:
        st.session_state.voice_lab = LabAudio()
    lab = st.session_state.voice_lab
    if st.button("Clear recording, transcripts and model history"):
        if lab.snapshot()[0]:
            st.warning("Stop recording or wait for the current audio operation.")
        else:
            for key in ("voice_lab", "lab_transcripts", "lab_chat_history", "lab_chat_reports", "lab_scores"):
                st.session_state.pop(key, None)
            st.rerun()

    @st.fragment(run_every=0.4)
    def recording_panel():
        lab.heartbeat()
        busy, wav, metrics, level, error, voices = lab.snapshot()
        mic_ok = st.checkbox("Allow this lab to record microphone input", disabled=busy)
        upload_ok = st.checkbox("Allow sending the recorded audio to Groq")
        text_ok = st.checkbox("Allow sending typed prompts and follow-up history to Groq")
        try:
            import sounddevice as sd

            devices = sd.query_devices()
            inputs = {index: f"{info['name']} ({info['default_samplerate']:g} Hz)"
                      for index, info in enumerate(devices) if info["max_input_channels"] > 0}
        except (ImportError, OSError, RuntimeError):
            inputs = {}
        device = st.selectbox("Microphone", [None, *inputs], format_func=lambda index: inputs.get(index, "System default"),
                              disabled=busy)
        selected = replace(settings, assistant=replace(settings.assistant,
                           microphone_device="default" if device is None else str(device)))
        left, right = st.columns(2)
        if left.button("Start recording", disabled=busy or not mic_ok):
            st.session_state.lab_transcripts = {}
            lab.start(lambda: lab.record(selected), record=True)
        if right.button("Stop recording or speech", disabled=not busy):
            lab.stop.set()
        if busy:
            st.info(f"Audio operation active · current input RMS {level:.4f}")
        elif wav:
            st.caption("Native capture as recorded. Whisper comparison converts it to 16 kHz mono.")
            st.audio(wav, format="audio/wav")
            st.line_chart(_waveform(wav))
        if metrics:
            st.json(metrics)
        if error:
            st.warning(error)
        if not busy:
            _transcription(settings, wav, metrics, upload_ok)
            _chat(settings, text_ok)
        st.subheader("Local TTS preview")
        provider = WindowsSpeech()
        if st.button("List SAPI voices", disabled=busy):
            try:
                lab.listed_voices = voices = provider.voices()
            except (OSError, RuntimeError, ValueError, ImportError):
                st.warning("Windows SAPI could not list voices.")
        locale = st.selectbox("Preview language", list(PREVIEWS))
        matching = [voice for voice in voices if any(tag.lower().startswith(locale) for tag in voice.languages)]
        if voices and not matching:
            st.warning("No installed SAPI voice reports support for that language.")
        if matching:
            voice = st.selectbox("Windows voice", matching, format_func=lambda item: f"{item.name} · {item.gender}")
            if st.button("Speak the reference sentence", disabled=busy):
                def preview():
                    started = perf_counter()
                    provider.speak(PREVIEWS[locale], settings.assistant, voice,
                                   lambda: lab.valid() and not lab.stop.is_set())
                    with lab.lock:
                        lab.metrics["TTS and settling seconds"] = round(perf_counter() - started, 3)

                lab.start(preview)
        st.subheader("Edge neural voice preview")
        edge_consent = st.checkbox("Allow sending the fixed preview text to Edge online speech")
        choice = st.selectbox("Neural preview voice", tuple(edge_speech.VOICES),
                              format_func=edge_speech.VOICES.__getitem__)
        mixed = st.checkbox("Use the mixed-language sample")
        if st.button("Play neural voice preview", disabled=busy or not edge_consent):
            def neural_preview():
                def permitted():
                    return lab.valid() and not lab.stop.is_set()

                player = MusicPlayer(settings)
                try:
                    started = perf_counter()
                    script = ("The audio is ready. अब आप प्लेबैक सुन सकते हैं।" if mixed else
                              PREVIEWS["hi" if choice.startswith("hi-") else "en"])
                    payload = edge_speech.synthesize(script, choice, permitted)
                    network = perf_counter() - started
                    player.speak_mp3(payload, settings.assistant.volume, permitted)
                    with lab.lock:
                        lab.metrics["Neural synthesis seconds"] = round(network, 3)
                        lab.metrics["Neural preview voice"] = choice
                finally:
                    player.close()

            lab.start(neural_preview)

    recording_panel()


if __name__ == "__main__":
    main()
