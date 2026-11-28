"""Local, hash-pinned YuNet and SFace inference for a single enrolled owner."""

import json
from hashlib import file_digest
from pathlib import Path
from time import perf_counter
from uuid import UUID

import cv2
import numpy as np

from smart_home_ai.vision.faces import SampleDecision
from smart_home_ai.vision.lbph import ModelError, Prediction

DETECTOR = "face_detection_yunet_2023mar.onnx"
RECOGNIZER = "face_recognition_sface_2021dec.onnx"
WEIGHTS = {
    DETECTOR: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    RECOGNIZER: "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
}


def unit(vector):
    flat = np.asarray(vector, dtype=np.float64).ravel()
    magnitude = np.linalg.norm(flat)
    if not np.isfinite(magnitude) or magnitude == 0:
        raise ValueError("Invalid embedding.")
    return flat / magnitude


class SFace:
    def __init__(self, root: Path):
        for name, digest in WEIGHTS.items():
            with (root / name).open("rb") as source:
                if file_digest(source, "sha256").hexdigest() != digest:
                    raise ModelError("An OpenCV Zoo model failed SHA-256 verification.")
        self.detector = cv2.FaceDetectorYN.create(str(root / DETECTOR), "", (320, 320), 0.9)
        self.encoder = cv2.FaceRecognizerSF.create(str(root / RECOGNIZER), "")

    def detect(self, image):
        rows, columns = image.shape[:2]
        ratio = min(320 / rows, 320 / columns)
        width, height = max(1, round(columns * ratio)), max(1, round(rows * ratio))
        scaled = cv2.resize(image, (width, height))
        canvas = np.zeros((320, 320, 3), np.uint8)
        canvas[:height, :width] = scaled
        _, boxes = self.detector.detect(canvas)
        if boxes is None:
            return []
        boxes[:, :14:2] *= columns / width
        boxes[:, 1:14:2] *= rows / height
        return list(boxes)

    def feature(self, image, landmarks):
        return unit(self.encoder.feature(self.encoder.alignCrop(image, landmarks)))

    @staticmethod
    def usable(image, box, minimum):
        left, top, width, height = box
        return (min(width, height) >= minimum and left >= 0 and top >= 0
                and left + width <= image.shape[1] and top + height <= image.shape[0])

    def embed(self, image, minimum):
        faces = self.detect(image)
        if len(faces) == 1 and self.usable(image, tuple(map(int, faces[0][:4])), minimum):
            return self.feature(image, faces[0])
        return None


class SFacePredictor:
    calibration_status = "validation calibrated · limited holdout"

    def __init__(self, encoder, centroid, threshold, version, member_id, name):
        self.encoder, self.centroid, self.threshold = encoder, centroid, threshold
        self.version, self.member_id, self.name = version, member_id, name

    def observe_frame(self, image, minimum):
        faces = self.encoder.detect(image)
        boxes = [tuple(map(int, face[:4])) for face in faces]
        if len(faces) != 1:
            return boxes, SampleDecision("One visible face is required."), None
        if not self.encoder.usable(image, boxes[0], minimum):
            return boxes, SampleDecision("Move closer and keep your face inside the frame."), None
        started = perf_counter()
        similarity = float(np.clip(self.centroid @ self.encoder.feature(image, faces[0]), -1.0, 1.0))
        accepted = similarity >= self.threshold
        prediction = Prediction(0, self.member_id, self.name, similarity, self.threshold, accepted,
                                self.version, self.calibration_status,
                                latency_ms=(perf_counter() - started) * 1000)
        return boxes, SampleDecision("YuNet detected five landmarks and alignment succeeded."), prediction


def load_candidate(models: Path, members):
    target = models / "sface-candidate.json"
    try:
        artifact = json.loads(target.read_text(encoding="utf-8"))
        identifier = artifact["member_id"]
        cutoff = artifact["cutoff"]
        centroid = unit(artifact["centroid"])
        version = artifact["version"]
        test = artifact["comparison"]["sface"]["all"]
        if (artifact["schema"] != 1 or artifact["weights"] != WEIGHTS or identifier not in members
                or len(members) != 1 or centroid.shape != (128,) or UUID(version).hex != version
                or type(cutoff) not in (int, float) or not -1 <= cutoff <= 1
                or test["scored_genuine"] < 10 or test["scored_unknown"] < 10
                or test["false_acceptance"] != 0 or test["genuine_acceptance"] <= 0):
            raise ValueError
        return SFacePredictor(SFace(models / "opencv-zoo"), centroid, cutoff, version,
                              identifier, members[identifier])
    except (OSError, KeyError, ValueError, TypeError, AttributeError, cv2.error):
        raise ModelError("No valid calibrated SFace trial is available.") from None
