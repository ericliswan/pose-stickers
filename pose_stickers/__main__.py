import sys
import time

import cv2
from pose_stickers.camera import open_camera
from pose_stickers.detector import Detector, draw_points
from pose_stickers.features import to_features
from pose_stickers.matcher import best_match, load_poses
from pose_stickers.recorder import record, to_sample
from pose_stickers.stickers import draw_sticker, load_sticker
from pose_stickers.store import find_sticker

if len(sys.argv) > 1:
    if sys.argv[1] != "record":
        sys.exit("Usage: python -m pose_stickers [record [name]]")
    sys.exit(record(sys.argv[2:]))

poses = load_poses()
if not poses:
    sys.exit("No poses recorded yet. Run: python -m pose_stickers record")

camera = open_camera()
detector = Detector()
mirrored = True
fps = 0
last_time = time.monotonic()
sticker_size = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT) * 0.35)
stickers = {name: load_sticker(find_sticker(name), sticker_size) for name in poses if find_sticker(name)}

# a video is just loads of pictures, so keep grabbing one and showing it
while True:
    ok, frame = camera.read()
    if not ok:
        print("Lost the camera.")
        break

    result = detector.detect(frame)
    draw_points(frame, result)

    sample = to_sample(result, frame.shape[1], frame.shape[0])
    features = sample and to_features(sample)
    pose, distance = best_match(features, poses) if features else ("neutral", 0)

    # flip before writing the text, otherwise the text is backwards
    if mirrored:
        frame = cv2.flip(frame, 1)

    now = time.monotonic()
    fps = 0.9 * fps + 0.1 / (now - last_time)
    last_time = now
    cv2.putText(frame, f"{fps:.0f} FPS  {pose} {distance:.2f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    if pose in stickers:
        draw_sticker(frame, stickers[pose])

    cv2.imshow("Pose Stickers", frame)

    # checks if you pressed q, but the window also won't show anything without waitKey
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("m"):
        mirrored = not mirrored

detector.close()
camera.release()
cv2.destroyAllWindows()
