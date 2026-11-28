"""Loopback Streamlit lab for consented, local LBPH training and evaluation."""

import sqlite3
from dataclasses import replace

import streamlit as st
from matplotlib.figure import Figure

from smart_home_ai.config import (
    PROJECT_ROOT,
    ConfigurationError,
    Settings,
    load_settings,
)
from smart_home_ai.storage.dataset import SPLITS, DatasetError, DatasetStore
from smart_home_ai.storage.model_bundle import LoadedModel, ModelStore
from smart_home_ai.vision.dataset_audit import NEAR_MEAN_DIFFERENCE, audit_dataset
from smart_home_ai.vision.lbph import ModelError
from smart_home_ai.vision.training import LIMITATIONS, UNAVAILABLE, train_model


def _histogram(values: list[float], label: str, threshold: float | None = None) -> None:
    if not values:
        return
    figure = Figure(figsize=(6, 2.7), layout="constrained")
    axis = figure.subplots()
    axis.hist(values, bins=min(12, max(5, len(values) // 3)), color="#316bb3")
    if threshold is not None:
        axis.axvline(threshold, color="#b85132", linestyle="--", label=f"Threshold {threshold:.2f}")
        axis.legend()
    axis.set(xlabel=label, ylabel="Crops")
    st.pyplot(figure, width="stretch")


def _bars(labels: list[str], counts: list[int], label: str) -> None:
    figure = Figure(figsize=(6, 2.4), layout="constrained")
    axis = figure.subplots()
    bars = axis.bar(labels, counts, color="#316bb3")
    axis.bar_label(bars, padding=2)
    axis.set(ylabel=label, ylim=(0, max([1, *counts]) * 1.2))
    st.pyplot(figure, width="stretch")


def _overview(dataset: DatasetStore) -> tuple[dict, dict[str, str], bool]:
    st.subheader("Dataset overview")
    refresh = st.button("Refresh dataset")
    if refresh or "training_audit" not in st.session_state:
        audit = audit_dataset(dataset)
        names = {member.id: member.name for member in audit.members}
        st.session_state["training_audit"] = (audit.summary(), names, audit.blocked)
    summary, names, blocked = st.session_state["training_audit"]
    counts = summary["counts"]
    columns = st.columns(5)
    for column, (label, value) in zip(columns, (
        ("Members", len(names)), ("Training", counts["train"]), ("Validation", counts["validation"]),
        ("Testing", counts["test"]), ("Verified total", sum(counts.values())),
    ), strict=True):
        column.metric(label, value)
    _bars(["Training", "Validation", "Testing"], [counts[split] for split in SPLITS], "Verified crops")
    if blocked:
        st.error("Resolve dataset integrity issues before training or interpreting evaluation results.")
        st.write({
            "Missing": summary["missing"], "Unreadable": summary["unreadable"],
            "Unindexed": summary["unindexed"], "Metadata errors": summary["metadata_errors"],
            "Overlapping sessions": summary["overlapping_sessions"],
            "Exact cross-split duplicates": summary["exact_cross_split"],
        })
    else:
        st.success("No blocking integrity issues detected.")
    if any(summary["near_pairs"].values()):
        st.warning(f"Potentially similar cross-split pairs: {summary['near_pairs']}. Review session conditions.")
    if summary["near_scan_truncated"]:
        st.warning("The near-duplicate comparison reached its pair limit.")
    st.caption(
        f"Capture sessions: {summary['sessions']}. Near-duplicate screen uses 32×32 grayscale "
        f"mean pixel difference ≤ {NEAR_MEAN_DIFFERENCE:g}. Similarity and timestamps cannot prove "
        "that the sittings were independently staged."
    )
    if summary["unknown_count"]:
        st.info("Unknown-person crops are excluded from this evaluation.")
    return summary, names, blocked


def _controls(settings: Settings, active: bool, disabled: bool):
    defaults = settings.lbph
    with st.form("lbph"):
        st.subheader("Model configuration")
        st.caption(
            f"OpenCV LBPH · {settings.face_image_size}×{settings.face_image_size} grayscale · "
            f"configured threshold ceiling {settings.face_threshold:g}"
        )
        columns = st.columns(4)
        radius = columns[0].number_input("Radius", 1, 8, defaults.radius)
        neighbors = columns[1].number_input("Neighbors", 4, 10, defaults.neighbors)
        grid_x = columns[2].number_input("Grid X", 1, 16, defaults.grid_x)
        grid_y = columns[3].number_input("Grid Y", 1, 16, defaults.grid_y)
        left, right = st.columns(2)
        percentile = left.number_input("Validation percentile", 90.0, 95.0, defaults.percentile)
        margin = right.number_input("Distance margin", 0.0, 10.0, defaults.margin)
        st.caption(
            "Select the smaller of the configured ceiling and the genuine validation percentile plus "
            "margin. The test split does not participate in threshold selection."
        )
        submitted = st.form_submit_button(
            "Retrain Model" if active else "Train Model", type="primary", disabled=disabled,
        )
    return submitted, replace(
        defaults, radius=radius, neighbors=neighbors, grid_x=grid_x, grid_y=grid_y,
        percentile=percentile, margin=margin,
    )


def _show_results(saved: LoadedModel, names: dict[str, str]) -> None:
    meta = saved.metadata
    policy = meta["threshold"]
    threshold = policy["selected"]
    st.subheader("Saved model")
    st.success("The published bundle loaded into a fresh OpenCV recognizer.")
    columns = st.columns(3)
    columns[0].metric("Training time", f"{meta['training_seconds']:.3f} s")
    columns[1].metric("Training crops", meta["training_images"])
    columns[2].metric("Provisional threshold", f"{threshold:.2f}")
    validation, testing, info = st.tabs(["Validation", "Independent testing", "Model information"])
    with validation:
        valid = saved.metrics["validation"]
        st.caption(
            f"{valid['total']} genuine validation crops · {valid['errors']} scoring errors. "
            f"Selected {threshold:.2f} from P{policy['percentile']:g} "
            f"({policy['percentile_distance']:.2f}) + {policy['margin']:g}, "
            f"capped at {policy['configured']:g}."
        )
        st.table([{key: round(value, 3) for key, value in valid["distance"].items()}])
        st.dataframe(valid["candidates"], hide_index=True, width="stretch")
        _histogram(
            [row["distance"] for row in valid["samples"] if row["distance"] is not None],
            "Validation LBPH distance (lower is closer)", threshold,
        )
    with testing:
        test = saved.metrics["test"]
        if test["excluded_previously_used"]:
            st.caption(f"{test['excluded_previously_used']} crop(s) excluded from previously scored sessions.")
        if test["status"] != "evaluated":
            st.info(test.get("reason", "Independent testing is unavailable."))
        else:
            st.caption(
                f"{test['total']} scored test crops · {test['errors']} scoring errors "
                "(included as rejected in the genuine sample denominator)."
            )
            left, right = st.columns(2)
            left.metric("Genuine acceptance rate", f"{test['genuine_acceptance_rate']:.1%}")
            right.metric("False rejection rate", f"{test['false_rejection_rate']:.1%}")
            _bars(["Accepted", "Rejected"], [test["accepted"], test["rejected"]], "Test crops")
            if test["distance"]:
                st.table([{key: round(value, 3) for key, value in test["distance"].items()}])
            _histogram(
                [row["distance"] for row in test["samples"] if row["distance"] is not None],
                "Test LBPH distance (lower is closer)", threshold,
            )
            if test["latency_ms"]:
                st.caption("Native model-only inference latency (ms)")
                st.table([{key: round(value, 3) for key, value in test["latency_ms"].items()}])
            _histogram(
                [row["latency_ms"] for row in test["samples"] if row["latency_ms"] is not None],
                "Model-only inference latency (ms)",
            )
    with info:
        st.text(f"Version: {meta['version']}\nTrained at: {meta['trained_at']}\nOpenCV: {meta['opencv_version']}")
        st.text(f"Trained identities: {meta['registered_members']} · Current registry: {len(names)}")
        st.text("Trained members: " + ", ".join(
            names.get(member_id, "Registered member") for member_id in saved.member_ids
        ))
        st.write(meta["hyperparameters"])
        st.write(meta["preprocessing"])
        st.text(f"Threshold status: {policy['status']}")
        st.code(f"models/{saved.directory.name}/\n  trainer.yml\n  labels.json\n  model_metadata.json\n  metrics.json")


def _limitations(member_count: int) -> None:
    st.subheader("Known limitations")
    if member_count == 1:
        st.warning("Only one registered identity is available. Nearest-label results do not establish security.")
    st.caption("Unknown-person rejection remains unverified. This is an experimental academic prototype.")
    for limitation in LIMITATIONS:
        st.write(limitation)
    st.table([{"Metric": label, "Status": "Unavailable", "Reason": reason}
              for label, reason in UNAVAILABLE.items()])


def _render(settings: Settings, dataset: DatasetStore, models: ModelStore) -> None:
    audit, names, blocked = _overview(dataset)
    active = models.has_active()
    submitted, parameters = _controls(settings, active, blocked or not all(audit["counts"].values()))
    saved = None
    if submitted:
        progress = st.progress(0, text="Starting local training")
        try:
            result = train_model(
                dataset, models, parameters, settings.face_threshold,
                notify=lambda amount, message: progress.progress(amount, text=message),
            )
        except (ConfigurationError, ModelError) as error:
            progress.empty()
            st.error(str(error))
            _limitations(len(names))
            return
        saved = result.model
        if result.reused:
            st.info("Reused the prior bundle and evaluation for unchanged inputs.")
    elif active and not blocked:
        try:
            saved = models.load(names, dataset.image_size)
        except ModelError as error:
            st.error(str(error))
    if saved is not None:
        if saved.metadata["dataset"]["fingerprint"] != audit["fingerprint"]:
            st.warning("The saved results describe an earlier dataset snapshot.")
        _show_results(saved, names)
    elif not active:
        st.info("No model is published. Training starts only when you submit the form.")
    _limitations(len(names))


def main() -> None:
    st.set_page_config(page_title="SmartHome AI · Model laboratory", layout="wide")
    st.title("SmartHome AI · Model laboratory")
    st.caption("Audit your private dataset, train OpenCV LBPH, and review held-out results locally.")
    try:
        settings = load_settings()
        _render(
            settings, DatasetStore(PROJECT_ROOT / "dataset", settings.face_image_size),
            ModelStore(PROJECT_ROOT / "models"),
        )
    except (ConfigurationError, DatasetError, ModelError) as error:
        st.error(str(error))
    except (OSError, sqlite3.Error):
        st.error("Could not read the local dataset or model directory. Check permissions and disk space.")


if __name__ == "__main__":
    main()
