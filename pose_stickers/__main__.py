import sys

import cv2
from pose_stickers.detector import Detector

# 0 is usually your built-in webcam, try 1 if your iphone pops up instead
CAMERA_INDEX = 0

camera = cv2.VideoCapture(CAMERA_INDEX)
if not camera.isOpened():
    sys.exit("Camera won't open. Check camera permissions for your terminal app.")

detector = Detector()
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

    cv2.imshow("Pose Stickers", frame)

    # checks if you pressed q, but the window also won't show anything without waitKey
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

detector.close()
camera.release()
cv2.destroyAllWindows()
