import math

BODY_POINTS = (0, 7, 8, 13, 14, 15, 16)
FACE_SCORES = (
    "jawOpen", "mouthSmileLeft", "mouthSmileRight", "mouthPucker", "browInnerUp", "browDownLeft",
    "browDownRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeWideLeft", "eyeWideRight",
)


def to_features(sample):
    """Centre and scale the positions so it doesn't matter where you sit. None if they can't be used."""
    # x and y both go from 0 to 1, so a wide frame squashes x
    aspect = sample["width"] / sample["height"]

    def normalise(points, centre, size):
        return [((x * aspect - centre[0]) / size, (y - centre[1]) / size) for x, y, *_ in points]

    def hand(points):
        if not points:
            return None
        wrist = (points[0][0] * aspect, points[0][1])
        size = math.dist(wrist, (points[9][0] * aspect, points[9][1]))
        return normalise(points, wrist, size) if size else None

    body = sample["body"]
    left, right = [(body[i][0] * aspect, body[i][1]) for i in (11, 12)]
    shoulder_width = math.dist(left, right)
    if shoulder_width < 0.01:
        return None
    middle = ((left[0] + right[0]) / 2, (left[1] + right[1]) / 2)
    points = normalise([body[i] for i in BODY_POINTS], middle, shoulder_width)
    return {
        # anything under 0.5 is mostly a guess
        "body": [point if body[i][3] >= 0.5 else None for i, point in zip(BODY_POINTS, points)],
        "left_hand": hand(sample["left_hand"]),
        "right_hand": hand(sample["right_hand"]),
        "face": [sample["face"][name] for name in FACE_SCORES] if sample["face"] else None,
    }


def mirror(sample):
    """The same pose done with the other hand."""

    def flip(points):
        return points and [[1 - x, *rest] for x, *rest in points]

    def swap(name):
        if name.endswith("Left"):
            return name[:-4] + "Right"
        return name[:-5] + "Left" if name.endswith("Right") else name

    body = flip(sample["body"])
    # after the nose and eyes, odd points are left and even ones are right
    for i in range(7, 33, 2):
        body[i], body[i + 1] = body[i + 1], body[i]
    return {
        **sample,
        "body": body,
        "left_hand": flip(sample["right_hand"]),
        "right_hand": flip(sample["left_hand"]),
        "face": {swap(name): score for name, score in sample["face"].items()},
    }
