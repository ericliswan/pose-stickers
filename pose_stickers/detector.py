import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

MODEL_PATH = "models/holistic_landmarker.task"


class Detector:
    def __init__(self):
        options = vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            output_face_blendshapes=True,
        )
        self.landmarker = vision.HolisticLandmarker.create_from_options(options)

    def detect(self, frame):
        # opencv does colours backwards, so swap them for mediapipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return self.landmarker.detect_for_video(image, int(time.monotonic() * 1000))

    def close(self):
        self.landmarker.close()


def draw_points(frame, result):
    height, width = frame.shape[:2]
    for points in (result.pose_landmarks, result.left_hand_landmarks, result.right_hand_landmarks):
        for point in points:
            # points go from 0 to 1, so turn them into pixels
            x = int(point.x * width)
            y = int(point.y * height)
            cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
