"""Standalone local authentication monitor."""

import atexit
import json
import sqlite3
from types import SimpleNamespace
from uuid import uuid4

import streamlit as st

from smart_home_ai.config import PROJECT_ROOT, ConfigurationError, load_settings
from smart_home_ai.security.authentication import AuthorizationGate
from smart_home_ai.security.recovery import RecoveryStore
from smart_home_ai.storage.dataset import DatasetError, DatasetStore
from smart_home_ai.storage.model_bundle import ModelStore
from smart_home_ai.storage.security_events import SecurityEvents
from smart_home_ai.vision.camera import CameraError
from smart_home_ai.vision.lbph import ModelError
from smart_home_ai.vision.live_authentication import LiveMonitor
from smart_home_ai.vision.sface import load_candidate


@st.cache_resource
def _runtime():
    settings = load_settings()
    events = SecurityEvents(PROJECT_ROOT / "security.sqlite3")
    gate = AuthorizationGate(settings.auth_frames, settings.auth_duration, settings.auth_freshness,
                             settings.auth_timeout_seconds, audit=events.record, mode=settings.auth_mode)
    monitor = LiveMonitor(settings, gate)
    atexit.register(monitor.close)
    return monitor, events


def _members(monitor):
    size = monitor.settings.face_image_size
    dataset = DatasetStore(PROJECT_ROOT / "dataset", size)
    return {member.id: member.name for member in dataset.members() if member.unknown_split is None}


def _load(monitor):
    events = SecurityEvents(PROJECT_ROOT / "security.sqlite3")
    return ModelStore(PROJECT_ROOT / "models").load(
        _members(monitor), monitor.settings.face_image_size, live_override=not events.recovery_verified(),
    )


def _load_sface(monitor):
    predictor = load_candidate(PROJECT_ROOT / "models", _members(monitor))
    return SimpleNamespace(
        predictor=predictor, metadata={"version": predictor.version,
                                       "preprocessing": {"version": "YuNet aligned SFace"}},
    )


def _preferred_backend(settings, events):
    if settings.face_backend == "sface":
        try:
            candidate = PROJECT_ROOT / "models" / "sface-candidate.json"
            version = json.loads(candidate.read_text(encoding="utf-8"))["version"]
            if events.face_verified(version):
                return "sface"
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            return "lbph"
    return "lbph"


def _recovery_login(monitor, events, owner):
    try:
        store = RecoveryStore(PROJECT_ROOT / "recovery.sqlite3")
        if not store.configured():
            return
        with st.expander("Owner recovery login"), st.form("owner-recovery", clear_on_submit=True):
            password = st.text_input("Local recovery password", type="password", max_chars=256)
            submitted = st.form_submit_button("Unlock using recovery")
        if submitted:
            result = monitor.recover(owner, password, store, _members(monitor), events)
            if result == "granted":
                st.session_state.pop("loaded_backend", None)
                st.rerun()
            elif result == "rate-limited":
                st.error("Recovery is temporarily rate limited. Wait before trying again.")
            elif result == "busy":
                st.error("Another verification or login is active.")
            else:
                st.error("Recovery credentials were not accepted.")
    except (DatasetError, OSError, sqlite3.Error, ValueError):
        st.error("Recovery is unavailable. Check local configuration and storage.")


def _render(monitor, events, assistant_panel=None):
    if "monitor_owner" not in st.session_state:
        st.session_state.monitor_owner = uuid4().hex
    owner = st.session_state.monitor_owner
    active, _, _ = monitor.snapshot(owner)
    controls = st.columns(3)
    backends = ["lbph", "sface"]
    backend = st.selectbox("Face backend", backends, index=backends.index(_preferred_backend(monitor.settings, events)),
                           format_func=lambda value: "LBPH baseline" if value == "lbph" else "SFace",
                           disabled=active, key="auth-backend")
    refresh = controls[0].button("Refresh model", disabled=active)
    session_mode = monitor.settings.auth_mode == "session"
    st.caption(f"Authentication mode: {monitor.settings.auth_mode}")
    start = controls[1].button("Verify face to log in" if session_mode else "Start monitoring",
                               disabled=active, type="primary")
    if controls[2].button("Logout" if session_mode else "Stop monitoring", disabled=not active):
        monitor.stop(owner, "logged-out" if session_mode else "stopped")
        if assistant_panel:
            assistant_panel(owner, None, logout=True)
        st.rerun()
    if refresh or start or st.session_state.get("loaded_backend") != backend:
        st.session_state.loaded_backend = backend
        try:
            loaded = _load(monitor) if backend == "lbph" else _load_sface(monitor)
        except (DatasetError, ModelError, sqlite3.Error, OSError):
            st.session_state.auth_model = None
        else:
            st.session_state.auth_model = loaded
    model = st.session_state.auth_model
    if model is None:
        st.error("Facial verification is unavailable. A provisioned owner can use recovery login.")
    else:
        st.caption(
            f"Model {model.metadata['version']} · effective threshold {model.predictor.threshold} "
            f"· {model.predictor.calibration_status} · {model.metadata['preprocessing']['version']}"
        )
    if start and model is not None:
        try:
            monitor.start(owner, model.predictor)
        except CameraError as error:
            st.error(str(error))
        else:
            st.rerun()
    if session_mode and not active:
        _recovery_login(monitor, events, owner)

    @st.fragment(run_every=0.3 if active else None)
    def live():
        running, frame, state = monitor.snapshot(owner)
        if active and not running:
            st.rerun()
        camera, security = st.columns([3, 2])
        with camera:
            st.subheader("Live camera")
            if state and state.authorized and state.session.method == "recovery":
                st.success("Owner recovery login active. Camera off.")
            elif session_mode and state and state.authorized and not frame:
                st.success("Facial verification complete. Camera released.")
            elif frame:
                st.image(frame.jpg, width="stretch")
                st.caption(f"Connected · {frame.faces} face(s) · {frame.detail}")
                if frame.member:
                    st.write(frame.member)
                st.metric(frame.score_label, str(frame.distance) if frame.distance is not None else "Not scored")
                st.caption(f"Face quality · {frame.quality.reason}")
                if frame.threshold is not None:
                    st.caption(f"Effective threshold · {frame.threshold}")
                quality = frame.quality
                if quality.brightness is not None:
                    limits = monitor.settings.enrollment
                    st.caption(
                        f"Brightness {quality.brightness:.1f}/255 (range {limits.min_brightness:g}–"
                        f"{limits.max_brightness:g}) · clipped {quality.clipped_fraction:.1%} "
                        f"(max {limits.max_clipped_fraction:.0%}) · sharpness {quality.blur_variance:.1f} "
                        f"(min {limits.min_blur_variance:g})"
                    )
                st.caption(f"Capture {frame.capture_fps:.1f} FPS · recognition {frame.recognition_fps:.1f} FPS")
                st.caption(f"Last frame processing {frame.processing_ms:.1f} ms, including capture")
                if frame.inference_ms is not None:
                    st.caption(f"Mean model-only inference {frame.inference_ms:.2f} ms")
            else:
                st.info("Waiting for camera frames." if running else "Camera off.")
        with security:
            st.subheader("Authentication")
            labels = {
                "authenticated": "ACCESS GRANTED", "verifying": "VERIFYING IDENTITY",
                "expired": "AUTHENTICATION EXPIRED", "face-rejected": "ACCESS DENIED",
                "multiple-faces": "ACCESS DENIED · MULTIPLE FACES", "no-face": "LOCKED · NO FACE",
            }
            status = state.status if state else "locked"
            st.metric("Authorization", labels.get(status, status.upper().replace("-", " ")))
            if state:
                st.progress(min(state.streak / monitor.gate.frames, 1.0))
                st.caption(
                    f"Verification · {state.streak}/{monitor.gate.frames} frames · "
                    f"{state.verification:.2f}/{monitor.gate.duration:.2f} s"
                )
                if state.status == "stale":
                    st.warning("The latest usable observation expired. Verifying must start again.")
                if state.status == "audit-error":
                    st.error("Security event logging failed. Authorization remains locked.")
                if state.age is not None and not (session_mode and state.authorized):
                    st.caption(f"Observation age: {state.age:.2f} s")
                if state.authorized:
                    st.write(state.session.name)
                    st.caption(f"Session duration: {state.duration:.1f} s")
                    st.info("Future assistant and device controls may be enabled for this session.")
                else:
                    st.info("Protected operations are locked.")
            if st.button("Test Protected Action"):
                token = state.session.token if state and state.authorized else None
                passed = monitor.gate.test_action(token)
                st.session_state.auth_demo = "Allowed" if passed else "Blocked"
            if "auth_demo" in st.session_state:
                st.caption(f"Last mock action: {st.session_state.auth_demo}")
            if assistant_panel is not None:
                assistant_panel(owner, state if running else None)
        with st.expander("Recent security events"):
            try:
                st.dataframe(events.recent(), hide_index=True)
            except (OSError, sqlite3.Error):
                st.warning("Security events are temporarily unavailable.")

    live()


def main():
    st.set_page_config(page_title="SmartHome AI · Live authentication", layout="wide")
    st.title("SmartHome AI · Live authentication")
    st.caption("Start monitoring when ready. Keep only one face in view. Frames are not saved.")
    try:
        _render(*_runtime())
    except ConfigurationError as error:
        st.error(str(error))


if __name__ == "__main__":
    main()
