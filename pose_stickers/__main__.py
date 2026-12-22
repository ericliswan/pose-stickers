import sys

import cv2

CAMERA_INDEX = 0

camera = cv2.VideoCapture(CAMERA_INDEX)
if not camera.isOpened():
    sys.exit("Camera won't open. Check camera permissions for your terminal app.")

while True:
    ok, frame = camera.read()
    if not ok:
        print("Lost the camera.")
        break

    cv2.imshow("Pose Stickers", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
