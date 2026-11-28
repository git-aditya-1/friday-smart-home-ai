import sqlite3
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from smart_home_ai.config import ConfigurationError, LBPHSettings, load_settings
from smart_home_ai.dashboard import training as lab
from smart_home_ai.storage import model_bundle
from smart_home_ai.storage.dataset import SPLITS, DatasetStore
from smart_home_ai.storage.model_bundle import ModelStore
from smart_home_ai.vision import training
from smart_home_ai.vision.dataset_audit import audit_dataset
from smart_home_ai.vision.lbph import ModelError, fit, stable_labels
from smart_home_ai.vision.training import (
    Score,
    select_threshold,
    summarize_scores,
    train_model,
)


def texture(seed):
    return np.random.default_rng(seed).integers(0, 256, (32, 32), dtype=np.uint8)


def populate(root, identities=1):
    dataset = DatasetStore(root / "dataset", 32)
    for member_index in range(identities):
        member = dataset.register(("Synthetic Alpha", "Synthetic Beta")[member_index])
        for split_index, split in enumerate(SPLITS):
            session = dataset.start_session(member.id, split)
            for sample_index in range(2):
                dataset.save_sample(session, texture(member_index * 100 + split_index * 10 + sample_index))
            dataset.finish_session(session, "complete")
    return dataset, ModelStore(root / "models")


def test_audit_detects_cross_split_duplicates_and_unreadable_crops(tmp_path):
    dataset, _ = populate(tmp_path)
    member = dataset.members()[0]
    audit = audit_dataset(dataset)
    assert audit.counts == dict.fromkeys(SPLITS, 2)
    assert audit.session_counts == dict.fromkeys(SPLITS, 1)
    assert not audit.blocked
    session = dataset.start_session(member.id, "validation")
    dataset.save_sample(session, audit.split("train")[0].image)
    dataset.finish_session(session, "complete")
    training_files = sorted((dataset.root / "train" / member.id).glob("*.png"))
    training_files[1].unlink()
    testing_files = sorted((dataset.root / "test" / member.id).glob("*.png"))
    wrong_color = cv2.cvtColor(texture(25), cv2.COLOR_GRAY2BGR)
    ok, png = cv2.imencode(".png", wrong_color)
    assert ok
    testing_files[0].write_bytes(png.tobytes())
    (testing_files[0].parent / "unindexed.png").write_bytes(png.tobytes())
    after = audit_dataset(dataset)
    assert (after.missing, after.unreadable, after.unindexed) == (1, 1, 1)
    assert after.exact_cross_split == 1
    assert after.blocked


def test_audit_empty_dataset_has_no_side_effects(tmp_path):
    dataset = DatasetStore(tmp_path / "dataset", 32)
    assert audit_dataset(dataset).counts == dict.fromkeys(SPLITS, 0)
    assert not dataset.root.exists()


def test_audit_blocks_overlapping_capture_intervals(tmp_path):
    dataset, _ = populate(tmp_path)
    with sqlite3.connect(dataset.database) as db:
        db.execute(
            "UPDATE sessions SET started_at = ?, ended_at = ? WHERE split = 'train'",
            ("2000-01-01T00:00:00+00:00", "2099-01-01T00:00:00+00:00"),
        )
    assert audit_dataset(dataset).blocked
    assert audit_dataset(dataset).overlapping_sessions > 0


def test_stable_labels_do_not_change_as_registry_grows(tmp_path):
    dataset, _ = populate(tmp_path, identities=2)
    first, second = (member.id for member in dataset.members())
    single, multiple = stable_labels({first}), stable_labels({first, second})
    assert single.items() <= multiple.items()
    assert len(multiple) == 2
    assert all(0 <= label <= np.iinfo(np.int32).max for label in multiple)


@pytest.mark.parametrize(
    "parameters",
    [
        LBPHSettings(radius=0), LBPHSettings(neighbors=11), LBPHSettings(grid_x=17),
        LBPHSettings(percentile=100), LBPHSettings(margin=-1), LBPHSettings(radius=8, grid_y=16),
    ],
)
def test_parameter_validation(parameters):
    with pytest.raises(ConfigurationError):
        parameters.validate(24)


def test_fit_rejects_validation_test_and_invalid_crops(tmp_path):
    dataset, _ = populate(tmp_path)
    audit = audit_dataset(dataset)
    labels = stable_labels({member.id for member in audit.members})
    for split in ("validation", "test"):
        with pytest.raises(ModelError, match="training crops"):
            fit(audit.split(split), labels, LBPHSettings(), 32)
    with pytest.raises(ModelError, match="training crops"):
        fit(audit.split("train"), labels, LBPHSettings(), 30)


@pytest.mark.parametrize("identity_count", [1, 2])
def test_training_uses_separate_splits_then_reloads(tmp_path, monkeypatch, identity_count):
    dataset, models = populate(tmp_path, identities=identity_count)
    calls = []
    original_fit, original_score, original_select = training.fit, training._score, training.select_threshold

    def checked_fit(samples, *args):
        assert {sample.split for sample in samples} == {"train"}
        calls.append("train")
        return original_fit(samples, *args)

    def checked_score(recognizer, samples, *args):
        (split,) = {sample.split for sample in samples}
        calls.append(split)
        return original_score(recognizer, samples, *args)

    def checked_select(*args):
        calls.append("freeze")
        return original_select(*args)

    monkeypatch.setattr(training, "fit", checked_fit)
    monkeypatch.setattr(training, "_score", checked_score)
    monkeypatch.setattr(training, "select_threshold", checked_select)
    result = train_model(dataset, models, LBPHSettings(), 65)
    assert calls == ["train", "validation", "freeze", "test"]
    assert result.model.metadata["registered_members"] == identity_count
    assert result.model.metadata["training_images"] == identity_count * 2
    assert result.model.metadata["training_seconds"] > 0
    assert result.model.metrics["test"]["latency_ms"]["mean"] > 0
    assert {path.name for path in result.model.directory.iterdir()} == {
        "trainer.yml", "labels.json", "model_metadata.json", "metrics.json",
    }
    names = {member.id: member.name for member in dataset.members()}
    loaded = ModelStore(models.root).load(names, 32)
    original = audit_dataset(dataset).split("train")[0]
    prediction = loaded.predictor.predict(original.image)
    assert prediction.accepted and prediction.member_id == original.member_id
    assert prediction.member_name == names[original.member_id]
    assert prediction.version == result.model.metadata["version"]
    assert not loaded.predictor.predict(np.zeros((32, 32, 3), np.uint8)).accepted
    with pytest.raises(ModelError, match="preprocessing"):
        models.load(names, 30)
    with pytest.raises(ModelError, match="registered member"):
        models.load({}, 32)


def test_saved_threshold_accepts_training_match_and_rejects_distance(tmp_path):
    dataset, models = populate(tmp_path)
    result = train_model(dataset, models, LBPHSettings(), 0.001)
    target = audit_dataset(dataset).split("train")[0]
    assert result.model.predictor.predict(target.image).accepted
    rejected = result.model.predictor.predict(texture(99999))
    assert rejected.error is None and not rejected.accepted
    assert rejected.distance > rejected.threshold


def test_missing_and_corrupt_artifacts_fail_closed(tmp_path):
    dataset, models = populate(tmp_path)
    names = {member.id: member.name for member in dataset.members()}
    with pytest.raises(ModelError, match="No published"):
        models.load(names, 32)
    model = train_model(dataset, models, LBPHSettings(), 65).model
    (model.directory / "trainer.yml").write_bytes(b"corrupted")
    with pytest.raises(ModelError, match="corrupt"):
        models.load(names, 32)


def test_interrupted_publication_keeps_previous_pointer(tmp_path, monkeypatch):
    dataset, models = populate(tmp_path)
    previous = train_model(dataset, models, LBPHSettings(), 65).model
    original_replace = model_bundle.os.replace

    def interrupted(source, destination):
        if Path(destination).name == "current.json":
            raise OSError("synthetic pointer replacement failure")
        return original_replace(source, destination)

    monkeypatch.setattr(model_bundle.os, "replace", interrupted)
    with pytest.raises(ModelError, match="previous active"):
        train_model(dataset, models, LBPHSettings(margin=3), 65)
    names = {member.id: member.name for member in dataset.members()}
    assert models.load(names, 32).metadata["version"] == previous.metadata["version"]


def test_repeat_reuses_results_and_new_policy_requires_fresh_test(tmp_path):
    dataset, models = populate(tmp_path)
    initial = train_model(dataset, models, LBPHSettings(), 65)
    repeated = train_model(dataset, models, LBPHSettings(), 65)
    assert repeated.reused
    assert repeated.model.metadata["version"] == initial.model.metadata["version"]
    updated = train_model(dataset, models, LBPHSettings(margin=3), 65)
    assert not updated.reused
    assert updated.model.metrics["test"]["status"] == "fresh-holdout-required"
    assert updated.model.metrics["test"]["genuine_acceptance_rate"] is None
    assert "False acceptance rate" in updated.model.metrics["unavailable"]
    member = dataset.members()[0]
    session = dataset.start_session(member.id, "test")
    dataset.save_sample(session, texture(900))
    dataset.finish_session(session, "complete")
    refreshed = train_model(dataset, models, LBPHSettings(margin=3), 65)
    assert refreshed.model.metrics["test"]["total"] == 1
    assert refreshed.model.metrics["test"]["excluded_previously_used"] == 2
    assert audit_dataset(dataset).counts["test"] == 3


def test_threshold_and_genuine_metrics():
    validation = [Score(1, 1, 20, 1), Score(1, 1, 75, 2), Score(1, 2, 22, 3)]
    policy, candidates = select_threshold(validation, 65, LBPHSettings())
    assert policy["matched_validation_samples"] == 2
    assert policy["selected"] == 65
    assert candidates[-1]["accepted"] == 1
    test = [Score(1, 1, 64, 2), Score(1, 1, 65, 4), Score(1, 1, 66, 6), Score(1, error="invalid")]
    report = summarize_scores(test, policy["selected"])
    assert (report["total"], report["accepted"], report["rejected"], report["errors"]) == (4, 2, 2, 1)
    assert report["genuine_acceptance_rate"] == report["false_rejection_rate"] == 0.5
    assert report["latency_ms"]["mean"] == report["latency_ms"]["median"] == 4


def test_model_training_lock_refuses_second_writer(tmp_path):
    models = ModelStore(tmp_path / "models")
    with (
        models.training_lock(),
        pytest.raises(ModelError, match="already in progress"),
        ModelStore(models.root).training_lock(),
    ):
        pytest.fail("A second training writer must not enter")


def test_streamlit_training_requires_form_submit(tmp_path, monkeypatch):
    populate(tmp_path)
    settings = replace(load_settings(tmp_path, {}), face_image_size=32)
    monkeypatch.setattr(lab, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(lab, "load_settings", lambda: settings)
    app = AppTest.from_string(
        "from smart_home_ai.dashboard.training import main\nmain()", default_timeout=20,
    ).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert not (tmp_path / "models").exists()
    next(button for button in app.button if button.label == "Train Model").click().run()
    assert not app.exception
    assert not app.error
    assert (tmp_path / "models" / "current.json").is_file()
