import sys
import time

import cv2
from pose_stickers.detector import Detector
from pose_stickers.stickers import draw_sticker, load_sticker

# 0 is usually your built-in webcam, try 1 if your iphone pops up instead
CAMERA_INDEX = 0

camera = cv2.VideoCapture(CAMERA_INDEX)
if not camera.isOpened():
    sys.exit("Camera won't open. Check camera permissions for your terminal app.")

detector = Detector()
mirrored = True
fps = 0
last_time = time.monotonic()
sticker_size = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT) * 0.35)
sticker = load_sticker("poses/shocked/sticker.jpg", sticker_size)

# a video is just loads of pictures, so keep grabbing one and showing it
while True:
    ok, frame = camera.read()
    if not ok:
        print("Lost the camera.")
        break

    result = detector.detect(frame)
    # draw a green dot on every point it found
    height, width = frame.shape[:2]
    for points in (result.pose_landmarks, result.left_hand_landmarks, result.right_hand_landmarks):
        for point in points:
            # points go from 0 to 1, so turn them into pixels
            x = int(point.x * width)
            y = int(point.y * height)
            cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

    # face is None when nobodys there, so skip those frames
    if result.face_blendshapes and result.pose_landmarks:
        face = {item.category_name: item.score for item in result.face_blendshapes}
        # 15 and 16 are your wrists
        left = result.pose_landmarks[15].visibility
        right = result.pose_landmarks[16].visibility
        print(f"mouth {face['jawOpen']:.2f}  left wrist {left:.2f}  right wrist {right:.2f}")

    body = result.pose_landmarks
    # smaller y means higher up
    panic = bool(body) and body[15].y < body[0].y and body[16].y < body[0].y

    # flip before writing the text, otherwise the text is backwards
    if mirrored:
        frame = cv2.flip(frame, 1)

    now = time.monotonic()
    fps = 0.9 * fps + 0.1 / (now - last_time)
    last_time = now
    cv2.putText(frame, f"{fps:.0f} FPS", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    if panic:
        draw_sticker(frame, sticker)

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
