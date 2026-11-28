"""Collect consented color capture sessions for the private SFace comparison."""

import argparse
import json
import os
import re
import sys
from time import monotonic
from uuid import uuid4

import cv2

from smart_home_ai.config import PROJECT_ROOT, load_settings
from smart_home_ai.runtime.file_lock import lock_file
from smart_home_ai.storage.dataset import DatasetStore
from smart_home_ai.vision.camera import CameraError, open_camera
from smart_home_ai.vision.lbph import ModelError
from smart_home_ai.vision.sface import SFace

LABEL = re.compile(r"[a-z0-9][a-z0-9-]{0,39}", re.IGNORECASE)


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--unknown", help="Anonymous volunteer ID, e.g. volunteer-a. Never use their name.")
    parser.add_argument("--condition", required=True, help="Label such as evening or daylight.")
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.count <= 100 or not LABEL.fullmatch(args.condition):
        parser.error("Use a short condition label and request 1 to 100 frames.")
    if args.unknown and (args.split == "train" or not LABEL.fullmatch(args.unknown)):
        parser.error("Use an anonymous volunteer ID in validation or testing only.")
    return args


def save_frame(root, manifest, records, record, image):
    encoded, data = cv2.imencode(".png", image)
    if not encoded:
        raise OSError("Could not encode the frame.")
    with (root / record["image"]).open("xb") as stream:
        stream.write(data.tobytes())
    staging = root / f"manifest-{uuid4().hex}.tmp"
    staging.write_text(json.dumps([*records, record], indent=2), encoding="utf-8")
    os.replace(staging, manifest)
    records.append(record)


def collect(args):
    settings = load_settings()
    members = DatasetStore(PROJECT_ROOT / "dataset", settings.face_image_size).members()
    if sum(member.unknown_split is None for member in members) != 1:
        raise ValueError("A single existing owner registration is required.")
    engine = SFace(PROJECT_ROOT / "models" / "opencv-zoo")
    root = PROJECT_ROOT / "dataset" / "recovery-benchmark"
    if root.resolve() != root or not root.is_relative_to(PROJECT_ROOT):
        raise ValueError("The capture storage path is redirected.")
    root.mkdir(exist_ok=True)
    manifest = root / "manifest.json"
    owner = not args.unknown
    subject = "registered-owner" if owner else f"unknown-{args.unknown.casefold()}"
    session = uuid4().hex
    saved = 0
    last = 0.0
    window = "SmartHome AI color capture"
    with (root / "capture.lock").open("a+b") as permit:
        lock_file(permit)
        if manifest.is_symlink():
            raise ValueError("The capture manifest must be a local file.")
        records = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else []
        if not owner and any(row["subject"] == subject and row["split"] != args.split for row in records):
            raise ValueError("Choose a different volunteer for each evaluation split.")
        try:
            with open_camera(settings) as camera:
                while saved < args.count:
                    available, image = camera.read()
                    if not available or image is None:
                        raise CameraError("The webcam did not deliver a frame.")
                    faces = engine.detect(image)
                    boxes = [tuple(map(int, face[:4])) for face in faces]
                    okay = len(boxes) == 1 and engine.usable(image, boxes[0], settings.enrollment.min_face_pixels)
                    preview = image.copy()
                    for left, top, width, height in boxes:
                        cv2.rectangle(preview, (left, top), (left + width, top + height),
                                      (50, 220, 50) if okay else (30, 30, 230), 2)
                    note = "Space: save | Esc: finish" if okay else "One centered face required"
                    cv2.putText(preview, f"{saved}/{args.count}  {note}", (10, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 2)
                    cv2.imshow(window, preview)
                    key = cv2.waitKey(1) & 0xff
                    if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if key == 32 and okay and monotonic() - last >= 0.8:
                        engine.feature(image, faces[0])
                        record = {"image": f"{uuid4().hex}.png", "split": args.split, "session": session,
                                  "subject": subject, "genuine": owner, "condition": args.condition}
                        save_frame(root, manifest, records, record, image)
                        saved += 1
                        last = monotonic()
        finally:
            cv2.destroyAllWindows()
    print(f"Saved {saved} consented color frames in the private benchmark dataset.")


def main():
    args = parse()
    if not sys.stdin.isatty() or input("Participant consents to local color capture? Type YES: ") != "YES":
        print("Capture cancelled.")
        return 1
    try:
        collect(args)
    except (CameraError, ModelError, OSError, ValueError, cv2.error) as error:
        print(f"Capture unavailable ({type(error).__name__}). Check the webcam and private benchmark directory.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
