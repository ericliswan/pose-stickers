import sys

import cv2

# 0 is usually your built-in webcam, try 1 if your iphone pops up instead
CAMERA_INDEX = 0

camera = cv2.VideoCapture(CAMERA_INDEX)
if not camera.isOpened():
    sys.exit("Camera won't open. Check camera permissions for your terminal app.")

# a video is just loads of pictures, so keep grabbing one and showing it
while True:
    ok, frame = camera.read()
    if not ok:
        print("Lost the camera.")
        break

    cv2.imshow("Pose Stickers", frame)

    # checks if you pressed q, but the window also won't show anything without waitKey
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
