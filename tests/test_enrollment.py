import sqlite3
from contextlib import contextmanager
from dataclasses import replace
from threading import Event
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from smart_home_ai.config import ConfigurationError, EnrollmentSettings, load_settings
from smart_home_ai.dashboard import enrollment as enrollment_page
from smart_home_ai.storage import dataset
from smart_home_ai.storage.dataset import DatasetError, DatasetStore
from smart_home_ai.vision import camera, enrollment
from smart_home_ai.vision.faces import assess_sample, face_signature, preprocess_face

BOX = (20, 20, 100, 100)


def texture(size=140):
    rows, columns = np.indices((size, size))
    return np.where((rows // 5 + columns // 5) % 2 == 0, 80, 170).astype(np.uint8)


@pytest.fixture
def store(tmp_path):
    return DatasetStore(tmp_path / "dataset", 32)


def test_registration_stable_ids_and_no_writes_on_inspection(store):
    assert store.members() == []
    assert not store.root.exists()
    member = store.register("   Test   Participant ")
    assert member.name == "Test Participant"
    assert len(member.id) == 32
    assert DatasetStore(store.root, 32).members() == [member]
    with pytest.raises(DatasetError, match="already registered"):
        store.register("test participant")
    assert store.register("Second Participant").id != member.id


@pytest.mark.parametrize("name", ["", "123", "A", "../someone", "Bad\\Name", "Bad\nName", "x" * 81])
def test_invalid_registration_names(store, name):
    with pytest.raises(DatasetError):
        store.register(name)
    assert not store.root.exists()


def test_path_safety_and_split_separation(store):
    member = store.register("Synthetic Person")
    with pytest.raises(DatasetError):
        store.start_session("../outside", "train")
    with pytest.raises(DatasetError):
        store.start_session(member.id, "../train")
    session_ids = set()
    for split in ("train", "validation", "test"):
        session_id = store.start_session(member.id, split)
        session_ids.add(session_id)
        store.save_sample(session_id, texture(32))
        store.finish_session(session_id, "complete")
        assert len(list((store.root / split / member.id).glob("*.png"))) == 1
    assert len(session_ids) == 3
    with sqlite3.connect(store.database) as db:
        rows = db.execute("SELECT split, started_at, ended_at FROM sessions").fetchall()
    assert {row[0] for row in rows} == {"train", "validation", "test"}
    assert all(started <= ended for _, started, ended in rows)


def test_unknown_participant_is_scoped_and_training_is_excluded(store):
    unknown = store.register("Unknown Volunteer", unknown_split="validation")
    with pytest.raises(DatasetError):
        store.start_session(unknown.id, "train")
    with pytest.raises(DatasetError):
        store.start_session(unknown.id, "test")
    store.save_sample(store.start_session(unknown.id, "validation"), texture(32))
    assert (store.root / "unknown" / "validation" / unknown.id).is_dir()
    assert not (store.root / "train").exists()


def test_redirected_split_is_refused(store, tmp_path):
    member = store.register("Synthetic Person")
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (store.root / "train").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Local OS restricts directory symlinks")
    with pytest.raises(DatasetError, match="redirect"):
        store.start_session(member.id, "train")
    assert list(outside.iterdir()) == []


def test_preprocess_grayscale_and_dimensions():
    image = np.zeros((140, 140, 3), dtype=np.uint8)
    image[:, :, 2] = 220
    processed = preprocess_face(image, BOX, 200)
    assert processed.shape == (200, 200)
    assert processed.dtype == np.uint8
    assert np.all(processed == cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[0, 0])


@pytest.mark.parametrize(
    ("image", "boxes", "reason"),
    [
        (texture(), [], "No face"),
        (texture(), [BOX, BOX], "Multiple faces"),
        (texture(), [(20, 20, 20, 20)], "too small"),
        (texture(), [(0, 0, 100, 100)], "away from the edge"),
        (np.full((140, 140), 125, np.uint8), [BOX], "blurry"),
        (np.zeros((140, 140), np.uint8), [BOX], "too dark"),
        (np.full((140, 140), 255, np.uint8), [BOX], "overexposed"),
    ],
)
def test_frame_quality_rejections(image, boxes, reason):
    result = assess_sample(image, boxes, 32, EnrollmentSettings(), now=5)
    assert result.image is None
    assert reason in result.reason


def test_capture_interval_and_near_duplicate():
    image = texture()
    settings = EnrollmentSettings()
    baseline = assess_sample(image, [BOX], 32, settings, now=5)
    assert baseline.image is not None
    assert np.array_equal(baseline.image, preprocess_face(image, BOX, 32))
    waiting = assess_sample(image, [BOX], 32, settings, now=5.1, last_saved=5)
    assert "interval" in waiting.reason
    softer_change = image + np.uint8(2)
    duplicate = assess_sample(
        softer_change, [BOX], 32, settings, now=6, last_saved=5,
        previous_signature=face_signature(baseline.image),
    )
    assert duplicate.image is None
    assert "similar" in duplicate.reason


def test_saved_samples_resume_and_integrity_scan(store):
    member = store.register("Synthetic Person")
    session = store.start_session(member.id, "train")
    store.save_sample(session, texture(32))
    store.finish_session(session, "stopped")
    resumed = DatasetStore(store.root, 32)
    assert resumed.stats(member.id, "train").valid == 1
    new_session = resumed.start_session(member.id, "train")
    assert new_session != session
    for _ in range(2):
        resumed.save_sample(new_session, texture(32))
    folder = store.root / "train" / member.id
    files = list(folder.glob("*.png"))
    assert len({path.name for path in files}) == 3
    assert resumed.stats(member.id, "train").valid == 3
    files[0].unlink()
    files[1].write_bytes(b"not a png")
    (folder / "unindexed.png").write_bytes(files[2].read_bytes())
    stats = resumed.stats(member.id, "train")
    assert (stats.valid, stats.invalid, stats.unindexed) == (1, 2, 1)
    assert stats.latest_png


def test_failed_disk_write_rolls_back_without_losing_committed_crops(store, monkeypatch):
    member = store.register("Synthetic Person")
    session = store.start_session(member.id, "train")
    store.save_sample(session, texture(32))

    def fail(stream, data):
        stream.write(data[:10])
        raise OSError("synthetic disk failure")

    monkeypatch.setattr(dataset, "_write_image", fail)
    with pytest.raises(DatasetError, match="Could not save"):
        store.save_sample(session, texture(32))
    stats = store.stats(member.id, "train")
    assert (stats.valid, stats.invalid, stats.unindexed) == (1, 0, 0)


def test_camera_lock_and_cleanup(tmp_path, monkeypatch):
    mock_camera = MagicMock()
    monkeypatch.setattr(camera, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(camera.cv2, "VideoCapture", lambda: mock_camera)
    settings = load_settings(tmp_path, {})
    with pytest.raises(RuntimeError, match="synthetic read error"), camera.open_camera(settings):
        with pytest.raises(camera.CameraError, match="already in use"), camera.open_camera(settings):
            pytest.fail("The second camera must not open")
        raise RuntimeError("synthetic read error")
    mock_camera.release.assert_called_once()
    with camera.open_camera(settings):
        pass
    assert mock_camera.release.call_count == 2
    mock_camera.open.return_value = False
    with pytest.raises(camera.CameraError, match="Could not open"), camera.open_camera(settings):
        pytest.fail("An unavailable webcam must not be yielded")
    assert mock_camera.release.call_count == 3


def test_worker_resumes_and_releases_on_completion(store, tmp_path, monkeypatch):
    member = store.register("Synthetic Person")
    earlier = store.start_session(member.id, "train")
    store.save_sample(earlier, np.full((32, 32), 90, np.uint8))
    store.finish_session(earlier, "stopped")
    released = Event()

    @contextmanager
    def fake_camera(settings):
        try:
            yield MagicMock(read=lambda: (True, cv2.cvtColor(texture(), cv2.COLOR_GRAY2BGR)))
        finally:
            released.set()

    monkeypatch.setattr(enrollment, "open_camera", fake_camera)
    monkeypatch.setattr(enrollment, "load_detector", lambda: object())
    monkeypatch.setattr(enrollment, "detect_faces", lambda *args: [BOX])
    worker = enrollment.EnrollmentWorker(store, replace(load_settings(tmp_path, {}), face_image_size=32))
    with pytest.raises(DatasetError, match="consent"):
        worker.start("owner", member.id, "train", 2, consent=False)
    worker.start("owner", member.id, "train", 2, consent=True)
    assert released.wait(3)
    worker.close()
    state = worker.snapshot("owner")
    assert state is not None and (state.status, state.saved, state.accepted) == ("complete", 2, 1)
    assert state.frame is None and state.session_id != earlier
    assert worker.snapshot("another browser") is None
    assert store.stats(member.id, "train").valid == 2


def test_enrollment_configuration_validation(tmp_path):
    override = load_settings(tmp_path, {"FACE_TRAIN_TARGET": "12", "FACE_MIN_SAMPLE_INTERVAL": "1.5"})
    assert (override.enrollment.train_target, override.enrollment.min_sample_interval) == (12, 1.5)
    with pytest.raises(ConfigurationError, match="FACE_MIN_BRIGHTNESS"):
        load_settings(tmp_path, {"FACE_MIN_BRIGHTNESS": "220"})


@pytest.mark.parametrize("reason", ["stopped", "expired"])
def test_stop_or_expiry_does_not_save_pending_frame(store, tmp_path, monkeypatch, reason):
    member = store.register("Synthetic Person")
    reading = Event()
    continue_reading = Event()
    released = Event()
    clock = MagicMock(return_value=1.0)
    monkeypatch.setattr(enrollment, "monotonic", clock)

    def read():
        reading.set()
        if not continue_reading.wait(3):
            return False, None
        return True, cv2.cvtColor(texture(), cv2.COLOR_GRAY2BGR)

    @contextmanager
    def fake_camera(settings):
        try:
            yield MagicMock(read=read)
        finally:
            released.set()

    monkeypatch.setattr(enrollment, "open_camera", fake_camera)
    monkeypatch.setattr(enrollment, "load_detector", lambda: object())
    monkeypatch.setattr(enrollment, "detect_faces", lambda *args: [BOX])
    worker = enrollment.EnrollmentWorker(store, load_settings(tmp_path, {}))
    worker.start("owner", member.id, "train", 2, consent=True)
    try:
        assert reading.wait(3)
        assert worker.snapshot("other browser") is None
        with pytest.raises(camera.CameraError, match="already active"):
            worker.start("other browser", member.id, "validation", 2, consent=True)
        worker.stop("other browser")
        assert worker.snapshot("owner").status == "collecting"
        if reason == "stopped":
            worker.stop("owner")
        else:
            clock.return_value = 20.0
    finally:
        continue_reading.set()
        released.wait(3)
        worker.close()
    assert released.is_set()
    assert worker.snapshot("owner").status == reason
    assert store.stats(member.id, "train").valid == 0


def test_streamlit_registration_requires_collection_consent(store, tmp_path, monkeypatch):
    worker = enrollment.EnrollmentWorker(store, load_settings(tmp_path, {}))
    start = MagicMock()
    monkeypatch.setattr(enrollment_page, "_worker", lambda: worker)
    monkeypatch.setattr(worker, "start", start)
    app = AppTest.from_string(
        "from smart_home_ai.dashboard.enrollment import main\nmain()", default_timeout=15,
    ).run()
    assert not app.exception
    assert not store.root.exists()
    app.text_input[0].set_value("Synthetic Participant")
    app.button[0].click().run()
    assert not app.exception
    assert len(store.members()) == 1
    start_button = next(button for button in app.button if button.label == "Start collection")
    assert start_button.proto.disabled
    assert app.number_input[0].value == 100
    app.checkbox[0].check().run()
    start_button = next(button for button in app.button if button.label == "Start collection")
    assert not start_button.proto.disabled
    start.assert_not_called()
