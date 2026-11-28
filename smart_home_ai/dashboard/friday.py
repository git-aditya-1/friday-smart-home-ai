"""Integrated FRIDAY dashboard on the shared local authentication runtime."""

import atexit

import streamlit as st

from smart_home_ai.assistant.edge_speech import VOICES
from smart_home_ai.assistant.runtime import Controls, Friday
from smart_home_ai.dashboard.authentication import _render, _runtime

LANGUAGES = {"auto": "Automatic", "english": "English", "hindi": "Hindi", "hinglish": "Hinglish"}


def _music_panel(assistant, owner, token):
    if not token:
        return
    state = assistant.player.snapshot()
    with st.expander("Local music", expanded=True):
        st.caption(f"{state['status']} · {state['track'] or 'No track selected'} · {state['volume']}%")
        if state["position_seconds"] is not None:
            st.caption(f"Playback elapsed {state['position_seconds']:.1f} s")
        tracks = state["tracks"]
        track = st.selectbox("Local MP3", tracks) if tracks else None
        requests = (
            ("Play", "play_music", {"track": track}, track is None),
            ("Pause", "pause_music", {}, state["status"] != "PLAYING"),
            ("Resume", "resume_music", {}, state["status"] != "PAUSED"),
            ("Stop", "stop_music", {}, False),
            ("Previous", "previous_track", {}, False),
            ("Next", "next_track", {}, False),
        )
        for column, (label, tool, args, disabled) in zip(st.columns(3) * 2, requests, strict=True):
            if column.button(label, disabled=disabled):
                assistant.music_command(owner, token, tool, args)
        with st.form("music-volume"):
            volume = st.slider("Music volume", 0, 100, state["volume"])
            if st.form_submit_button("Apply volume"):
                assistant.music_command(owner, token, "set_music_volume", {"percent": volume})
        label, operation = ("Unmute music", "unmute_music") if state["muted"] else ("Mute music", "mute_music")
        if st.button(label):
            assistant.music_command(owner, token, operation, {})
        state = assistant.player.snapshot()
        if state["error"]:
            st.error(state["error"])
        elif state["last_result"]:
            st.caption(state["last_result"])


@st.cache_resource
def _assistant():
    assistant = Friday(*_runtime())
    atexit.register(assistant.close)
    return assistant


def main():
    st.set_page_config(page_title="SmartHome AI · FRIDAY", layout="wide")
    monitor, events = _runtime()
    assistant = _assistant()
    options = monitor.settings.assistant
    st.title(f"SmartHome AI · {options.name}")
    st.caption("Verify your face to unlock FRIDAY. Log out before leaving the application unattended.")

    def panel(owner, state, logout=False):
        if logout:
            assistant.logout(owner)
            st.session_state.friday_mic = False
            st.session_state.friday_cloud = False
            st.session_state.friday_edge = False
            return
        st.subheader(options.name)
        st.caption(f"{options.voice} · hardware {monitor.settings.hardware_mode} · LED tools are mocks")
        mic = st.checkbox("Enable microphone", key="friday_mic")
        cloud = st.checkbox("Allow sending speech audio to Groq Whisper", key="friday_cloud")
        modes = ["automatic", "wake", "manual"]
        mode = st.selectbox("Listening mode", modes, index=modes.index(options.mode) if options.auto_listen else 2)
        mute = st.checkbox("Mute speech")
        token = state.session.token if state and state.authorized else None
        language_options = [None, *LANGUAGES]
        language = st.selectbox(
            "Response language", language_options,
            format_func=lambda value: LANGUAGES.get(value, "Follow conversation preference"),
            key=f"friday-language-{state.session.started if token else 'locked'}",
        )
        english_fallback = st.checkbox("Speak an English translation if Hindi voice is unavailable")
        edge = st.checkbox("Allow sending spoken response text to Edge online speech",
                           key="friday_edge", disabled=not token)
        english_voice = "en-IN-NeerjaNeural"
        hindi_voice = "hi-IN-SwaraNeural"
        if edge:
            english_voice = st.selectbox("Neural English voice", [key for key in VOICES if key.startswith("en-")],
                                         format_func=VOICES.__getitem__)
            hindi_voice = st.selectbox("Neural Hindi voice", [key for key in VOICES if key.startswith("hi-")],
                                       format_func=VOICES.__getitem__)
        assistant.heartbeat(owner, state, Controls(
            mic, cloud, mode, mute, language, english_fallback, edge, english_voice, hindi_voice,
        ))
        current, detected, voice, hindi = assistant.languages(owner, token)
        if current:
            st.caption(f"Conversation language · {LANGUAGES[current]}")
        if detected:
            st.caption(f"Whisper detected · {detected}")
        if voice:
            st.caption(f"Last voice used · {voice}")
        voice_label = "Hindi female voice" if options.require_female_voice else "Compatible Hindi voice"
        st.caption(voice_label + " · " + ("available" if hindi else "unavailable" if hindi is False else "unchecked"))
        if st.button("Check Hindi voice", disabled=not token):
            assistant.submit(owner, token, "voices")
        _music_panel(assistant, owner, token)
        if st.button("Push to talk", disabled=not (token and mic and cloud)):
            assistant.submit(owner, token, "listen")
        st.button("Stop listening", disabled=not mic,
                  on_click=lambda: st.session_state.update(friday_mic=False))
        st.caption("Disable microphone to stop listening. Wake mode checks phrases after cloud transcription.")
        diagnostics, recording = assistant.debug_snapshot(owner, token)
        suffix = state.session.started if token else "locked"
        draft_key = f"friday-draft-{suffix}"
        transcript = diagnostics.get("Exact transcript")
        if token and transcript:
            st.button("Copy last transcript for correction",
                      on_click=lambda: st.session_state.update({draft_key: transcript[:4000]}))
        with st.form(f"typed-{suffix}", clear_on_submit=True):
            text = st.text_input("Typed request to FRIDAY", max_chars=4000, key=draft_key)
            if st.form_submit_button("Send to FRIDAY", disabled=not token) and text.strip():
                assistant.submit(owner, token, "typed", text.strip())
        if st.button("Test configured voice", disabled=not token or mute):
            assistant.submit(owner, token, "voice")
        if st.button("Clear conversation", disabled=not token):
            assistant.submit(owner, token, "clear")
        status, history, tools, timings, level, error = assistant.snapshot(owner, token)
        st.metric("Assistant activity", status)
        st.progress(min(1.0, level * 8), text="Microphone activity")
        if error:
            st.error(error)
        for role, content in history:
            st.chat_message("user" if role == "user" else "assistant").text(content)
        for result in tools:
            st.caption(result)
        if timings:
            st.write(timings)
        if token:
            with st.expander("Developer diagnostics"):
                st.caption("Private session data. Comparison sends one recording to both Whisper models and runs no commands.")
                can_record = mic and cloud and mode == "manual" and not recording
                start, stop = st.columns(2)
                if start.button("Start manual recording", disabled=not can_record) and not assistant.submit(
                    owner, token, "manual",
                ):
                    st.warning("Recording is already queued or the login expired.")
                if stop.button("Stop recording", disabled=not recording):
                    assistant.stop_recording(owner, token)
                if st.button("Record for Whisper comparison", disabled=not can_record) and not assistant.submit(
                    owner, token, "compare",
                ):
                    st.warning("Comparison is already queued or the login expired.")
                st.caption("Select manual listening mode and enable both microphone and upload consent.")
                st.write(f"Configured Whisper: {monitor.settings.stt_model} · GPT: {monitor.settings.llm_model}")
                st.write(f"TTS: {'Edge online with local fallback' if edge else 'Windows SAPI'} "
                         f"· voice: {voice or 'none spoken yet'}")
                st.write(f"Current input RMS: {level:.4f}")
                if diagnostics:
                    st.json(diagnostics)

    _render(monitor, events, panel)


if __name__ == "__main__":
    main()
