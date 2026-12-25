import sys
import time

import cv2
import numpy as np
from pose_stickers.camera import open_camera
from pose_stickers.detector import Detector, draw_points
from pose_stickers.stickers import draw_sticker, load_sticker
from pose_stickers.store import find_sticker, has_samples, pose_names, save_samples

COUNTDOWN = 3
SAMPLE_COUNT = 30
SAMPLE_GAP = 0.1
# a few missed frames are fine, any more and the take is no good
MIN_GOOD = 24

VIEW_HEIGHT = 540
PANEL_WIDTH = 360
BLACK = (0, 0, 0)
RED = (0, 0, 220)


def to_sample(result, width, height):
    body = result.pose_landmarks
    # 11 and 12 are your shoulders, everything gets measured from them later
    if not body or min(body[11].visibility, body[12].visibility) < 0.5:
        return None

    def points(landmarks):
        return [[round(p.x, 5), round(p.y, 5), round(p.z, 5)] for p in landmarks] or None

    return {
        "width": width,
        "height": height,
        "body": [xyz + [round(p.visibility, 5)] for xyz, p in zip(points(body), body)],
        "left_hand": points(result.left_hand_landmarks),
        "right_hand": points(result.right_hand_landmarks),
        "face": {item.category_name: round(item.score, 5) for item in result.face_blendshapes or []},
    }


def draw_view(frame, sticker, lines, big_text):
    width = round(frame.shape[1] * VIEW_HEIGHT / frame.shape[0])
    # flipped so it acts like a mirror
    frame = cv2.flip(cv2.resize(frame, (width, VIEW_HEIGHT)), 1)
    cv2.putText(frame, big_text, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 6)
    panel = np.full((VIEW_HEIGHT, PANEL_WIDTH, 3), 255, np.uint8)
    if sticker is not None:
        draw_sticker(panel, sticker)
    for row, (text, colour) in enumerate(lines):
        cv2.putText(panel, text, (15, 35 + row * 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1, cv2.LINE_AA)
    return np.hstack([frame, panel])


def record_pose(camera, detector, name, progress):
    """Returns "saved", "skipped" or "quit"."""
    path = find_sticker(name)
    sticker = load_sticker(path, 330) if path else None
    state = "ready"
    started = 0
    samples = []
    hint = [("Sit normally. Talk, look around.", BLACK)] if name == "neutral" else []
    notes = []

    while True:
        ok, frame = camera.read()
        if not ok:
            sys.exit("Lost the camera.")
        result = detector.detect(frame)
        now = time.monotonic()

        if state == "countdown" and now - started >= COUNTDOWN:
            state, started, samples = "recording", now, []
        if state == "recording" and now - started >= len(samples) * SAMPLE_GAP:
            height, width = frame.shape[:2]
            samples.append(to_sample(result, width, height))
            if len(samples) == SAMPLE_COUNT:
                samples = [sample for sample in samples if sample]
                if len(samples) < MIN_GOOD:
                    state = "ready"
                    notes = [("Couldn't see your shoulders.", RED), ("Move back a bit and try again.", RED)]
                else:
                    state = "review"
                    left = sum(bool(sample["left_hand"]) for sample in samples)
                    right = sum(bool(sample["right_hand"]) for sample in samples)
                    notes = [(f"Saw left hand {left}/{len(samples)}, right {right}/{len(samples)}", BLACK)]
                    if max(left, right) < len(samples) / 2:
                        notes.append(("Hands not seen. Redo if it needs them.", RED))
                    if sum(bool(sample["face"]) for sample in samples) < len(samples) / 2:
                        notes.append(("Face not seen. Redo if it needs it.", RED))

        keys = {
            "ready": "space start   s skip   q quit",
            "review": "space save   r redo   s skip",
            "countdown": "Get ready",
            "recording": "Hold it",
        }[state]
        big_text = ""
        if state == "countdown":
            big_text = str(COUNTDOWN - int(now - started))
        if state == "recording":
            big_text = f"{len(samples)}/{SAMPLE_COUNT}"

        draw_points(frame, result)
        lines = [(f"{name} ({progress})", BLACK), (keys, BLACK)] + hint + notes
        cv2.imshow("Pose Stickers", draw_view(frame, sticker, lines, big_text))

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            return "quit"
        if key == ord("s") and state in ("ready", "review"):
            return "skipped"
        if key == ord(" ") and state == "review":
            save_samples(name, samples)
            return "saved"
        if (key == ord(" ") and state == "ready") or (key == ord("r") and state == "review"):
            state, started, notes = "countdown", now, []


def record(names):
    known = pose_names()
    for name in names:
        if name not in known:
            sys.exit(f"There's no pose called {name}. You have: {', '.join(known)}")
    todo = names or [name for name in known if not has_samples(name)]
    if not todo:
        print("Everything is recorded. To redo one: python -m pose_stickers record <name>")
        return

    camera = open_camera()
    detector = Detector()
    try:
        for number, name in enumerate(todo, 1):
            outcome = record_pose(camera, detector, name, f"{number} of {len(todo)}")
            if outcome == "quit":
                break
            print(f"{name}: {outcome}")
    finally:
        detector.close()
        camera.release()
        cv2.destroyAllWindows()
