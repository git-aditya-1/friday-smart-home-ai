"""Standalone local member registration and facial dataset collection."""

import atexit
import sqlite3
from uuid import uuid4

import streamlit as st

from smart_home_ai.config import (
    MAX_ENROLLMENT_TARGET,
    PROJECT_ROOT,
    ConfigurationError,
    load_settings,
)
from smart_home_ai.storage.dataset import (
    SPLITS,
    DatasetError,
    DatasetStore,
    Member,
    Split,
)
from smart_home_ai.vision.camera import CameraError
from smart_home_ai.vision.enrollment import EnrollmentWorker

LABELS: dict[Split, str] = {"train": "Training", "validation": "Validation", "test": "Testing"}


@st.cache_resource
def _worker() -> EnrollmentWorker:
    settings = load_settings()
    worker = EnrollmentWorker(DatasetStore(PROJECT_ROOT / "dataset", settings.face_image_size), settings)
    atexit.register(worker.close)
    return worker


def _register(store: DatasetStore, active: bool) -> None:
    with st.form("registration", clear_on_submit=False):
        name = st.text_input("Member name", max_chars=80, disabled=active)
        if st.form_submit_button("Register member", disabled=active):
            try:
                member = store.register(name)
            except DatasetError as error:
                st.error(str(error))
            else:
                st.session_state["selected_member"] = member.id
                st.success("Member registered. Select a split to begin collection.")


def _progress(
    store: DatasetStore, members: list[Member], defaults: dict[Split, int], selected: str,
    current_split: Split, target: int,
) -> None:
    rows = []
    invalid = unindexed = 0
    for member in members:
        row = {"Member": member.name}
        for split in SPLITS:
            stats = store.stats(member.id, split)
            goal = target if member.id == selected and split == current_split else defaults[split]
            row[LABELS[split]] = f"{stats.valid}/{goal}" + (" · Complete" if stats.valid >= goal else "")
            invalid += stats.invalid
            unindexed += stats.unindexed
        rows.append(row)
    st.dataframe(rows, hide_index=True, width="stretch")
    if invalid or unindexed:
        st.warning(
            f"Integrity check: {invalid} indexed sample(s) are missing or unreadable and "
            f"{unindexed} PNG(s) are unindexed. These files do not count toward progress."
        )


def _live(worker: EnrollmentWorker, owner: str, member_id: str, split: Split, active: bool) -> None:
    @st.fragment(run_every=0.3 if active else None)
    def watch() -> None:
        snapshot = worker.snapshot(owner, heartbeat=True)
        if not snapshot or snapshot.member_id != member_id or snapshot.split != split:
            st.info("Camera off. Start collection when the participant is ready.")
            return
        if active and not snapshot.active:
            st.rerun()
        if snapshot.status == "error":
            st.error(snapshot.message)
        elif snapshot.status == "complete":
            st.success(snapshot.message)
        else:
            st.info(snapshot.message)
        camera, progress = st.columns([2, 1])
        with camera:
            connection = {
                "collecting": "Connected", "opening": "Opening", "stopping": "Releasing",
            }.get(snapshot.status, "Off")
            st.caption(f"Camera: {connection} · Faces detected: {snapshot.faces}")
            if snapshot.frame is not None:
                st.image(snapshot.frame, width="stretch")
        with progress:
            st.progress(
                min(snapshot.saved / snapshot.target, 1.0),
                text=f"{snapshot.saved} / {snapshot.target} verified crops in {LABELS[split].lower()}",
            )
            st.write(f"Accepted this session: {snapshot.accepted} · Rejected: {snapshot.rejected}")
            if snapshot.latest_png is not None:
                st.image(snapshot.latest_png, caption="Latest verified grayscale crop", width=160)

    watch()


def _render(worker: EnrollmentWorker) -> None:
    if "enrollment_owner" not in st.session_state:
        st.session_state["enrollment_owner"] = uuid4().hex
    owner = st.session_state["enrollment_owner"]
    snapshot = worker.snapshot(owner, heartbeat=True)
    active = snapshot is not None and snapshot.active
    st.subheader("Register a member")
    _register(worker.store, active)
    members = [member for member in worker.store.members() if member.unknown_split is None]
    if not members:
        st.info("Register a consenting participant to see the collection controls.")
        return

    st.subheader("Collect a dataset split")
    names = {member.id: member.name for member in members}
    member_id = st.selectbox(
        "Existing member", options=list(names), format_func=names.__getitem__,
        key="selected_member", disabled=active,
    )
    split = st.selectbox(
        "Dataset split", options=SPLITS, format_func=LABELS.__getitem__,
        disabled=active,
    )
    options = worker.settings.enrollment
    defaults: dict[Split, int] = {
        "train": options.train_target, "validation": options.validation_target, "test": options.test_target,
    }
    target = st.number_input(
        "Target image count", min_value=1, max_value=MAX_ENROLLMENT_TARGET,
        value=defaults[split], step=1, key=f"target_{member_id}_{split}", disabled=active,
    )
    st.caption(
        "Use a separate sitting for each split. Vary angle, distance, expression, and lighting, "
        "and keep other faces out of frame."
    )
    consent = st.checkbox(
        "The selected participant is present and explicitly consents to local facial capture.",
        key=f"consent_{member_id}_{split}", disabled=active,
    )
    start, stop = st.columns(2)
    if start.button("Start collection", type="primary", disabled=active or not consent):
        try:
            worker.start(owner, member_id, split, target, consent=consent)
        except (CameraError, DatasetError) as error:
            st.error(str(error))
        else:
            st.rerun()
    if stop.button("Stop collection", disabled=not active):
        worker.stop(owner)
    _live(worker, owner, member_id, split, active)
    st.subheader("Registered members and verified samples")
    _progress(worker.store, members, defaults, member_id, split, target)
    if not active:
        st.button("Recheck dataset files")


def main() -> None:
    st.set_page_config(page_title="SmartHome AI · Local enrollment", layout="wide")
    st.title("SmartHome AI · Local enrollment")
    st.caption(
        "Private facial enrollment for an academic prototype. The live preview stays in this local "
        "app and only accepted face crops are saved. Quality checks do not establish liveness."
    )
    try:
        _render(_worker())
    except (ConfigurationError, DatasetError) as error:
        st.error(str(error))
    except (OSError, sqlite3.Error):
        st.error("Could not read or update the local dataset. Check disk space and permissions.")


if __name__ == "__main__":
    main()
