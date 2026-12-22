import sys

import cv2

CAMERA_INDEX = 0

camera = cv2.VideoCapture(CAMERA_INDEX)
if not camera.isOpened():
    sys.exit("Camera won't open. Check camera permissions for your terminal app.")

ok, frame = camera.read()
print (ok, frame.shape if ok else "no picture")