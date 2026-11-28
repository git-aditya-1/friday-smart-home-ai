"""Finite webcam probe and optional live detection preview."""

from contextlib import ExitStack
from time import perf_counter

import cv2

from smart_home_ai.config import Settings
from smart_home_ai.diagnostics.console import confirm
from smart_home_ai.vision.camera import CameraError, open_camera
from smart_home_ai.vision.faces import FaceError, detect_faces, grayscale, load_detector


def run(settings: Settings, preview: bool = False) -> int:
    try:
        detector = load_detector()
    except (FaceError, cv2.error):
        print("FAILED Haar Cascade: bundled frontal-face detector could not be loaded.")
        return 1
    print("PASSED Haar Cascade loaded.")
    if preview and not confirm("Open a local webcam preview for up to 30 seconds?"):
        print("MANUAL CONFIRMATION PENDING: webcam preview skipped.")
        return 2

    resources = ExitStack()
    try:
        camera = resources.enter_context(open_camera(settings))
        started = perf_counter()
        resolutions = set()
        for _ in range(20):
            ok, frame = camera.read()
            if not ok or frame is None:
                print("FAILED webcam returned an unreadable frame.")
                return 1
            height, width = frame.shape[:2]
            resolutions.add((width, height))
        if len(resolutions) != 1:
            print("FAILED webcam changed resolution during the frame probe.")
            return 1
        print(
            f"PASSED webcam: 20 frames at {width}x{height}, "
            f"approximately {20 / (perf_counter() - started):.1f} FPS."
        )
        if not preview:
            return 0

        window = "SmartHome AI webcam diagnostic (Q or Esc)"
        deadline = perf_counter() + 30
        while perf_counter() < deadline:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("FAILED webcam frame during preview.")
                return 1
            faces = detect_faces(grayscale(frame), detector)
            for left, top, width, height in faces:
                cv2.rectangle(frame, (left, top), (left + width, top + height), (0, 255, 0), 2)
            cv2.putText(frame, f"Faces: {len(faces)}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)
            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
        print("PASSED preview loop completed. Confirm the video and overlays were visible.")
        return 0
    except (CameraError, FaceError) as error:
        print(f"FAILED webcam: {error}")
        return 1
    except cv2.error:
        print("FAILED webcam or GUI operation. For preview, use a local Windows desktop terminal.")
        return 1
    finally:
        resources.close()
        if preview:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
