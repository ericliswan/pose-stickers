import sys

import cv2

# 0 is usually your built-in webcam, try 1 if your iphone pops up instead
CAMERA_INDEX = 0


def open_camera():
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        sys.exit("Camera won't open. Check camera permissions for your terminal app.")
    return camera
