import math
import random

from pose_stickers.features import mirror, to_features
from pose_stickers.matcher import best_match, sample_distance


def fake_sample(seed):
    rand = random.Random(seed)

    def points(count, *extra):
        return [[rand.random(), rand.random(), 0.0, *extra] for _ in range(count)]

    body = points(33, 1.0)
    body[11][:2], body[12][:2] = [0.7, 0.6], [0.3, 0.6]
    names = "jawOpen mouthPucker browInnerUp mouthSmile browDown eyeBlink eyeWide".split()
    face = {n + side: rand.random() for n in names[3:] for side in ("Left", "Right")}
    face |= {n: rand.random() for n in names[:3]}
    return {"width": 1280, "height": 720, "body": body, "left_hand": points(21), "right_hand": None, "face": face}


def close(a, b):
    return math.isclose(sample_distance(a, b), 0, abs_tol=1e-9)


def test_moving_and_resizing_changes_nothing():
    sample = fake_sample(1)
    moved = dict(sample)
    for key in ("body", "left_hand"):
        moved[key] = [[x * 0.5 + 0.2, y * 0.5 + 0.1, *rest] for x, y, *rest in sample[key]]
    assert close(to_features(sample), to_features(moved))


def test_mirror():
    sample = fake_sample(1)
    flipped = mirror(sample)
    assert flipped["left_hand"] is None and len(flipped["right_hand"]) == 21
    assert flipped["body"][15][1] == sample["body"][16][1]
    assert flipped["face"]["eyeBlinkLeft"] == sample["face"]["eyeBlinkRight"]
    assert not close(to_features(sample), to_features(flipped))
    assert close(to_features(sample), to_features(mirror(flipped)))


def test_best_match():
    a, b, far = [to_features(fake_sample(seed)) for seed in (1, 2, 3)]
    assert best_match(a, {"nerd": [b], "shush": [a]}) == ("shush", 0)
    assert best_match(far, {"nerd": [b]})[0] == "neutral"
    assert best_match(a, {})[0] == "neutral"


if __name__ == "__main__":
    test_moving_and_resizing_changes_nothing()
    test_mirror()
    test_best_match()
    print("ok")
