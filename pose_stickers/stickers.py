import cv2
import numpy as np
from PIL import Image, ImageOps


def load_sticker(path, size):
    image = ImageOps.contain(Image.open(path).convert("RGBA"), (size, size))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGBA2BGRA)


def draw_sticker(frame, sticker):
    height, width = sticker.shape[:2]
    corner = frame[-height:, -width:]
    alpha = sticker[:, :, 3:] / 255
    corner[:] = sticker[:, :, :3] * alpha + corner * (1 - alpha)
