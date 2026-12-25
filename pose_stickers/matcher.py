import math

from pose_stickers.features import mirror, to_features
from pose_stickers.store import has_samples, load_samples, pose_names

# hands count the most, otherwise luv-you and nerd look the same
WEIGHTS = {"body": 1, "left_hand": 2, "right_hand": 2, "face": 1}
MISSING_PENALTY = 1
# lower is stricter
THRESHOLD = 0.45


def load_poses():
    poses = {}
    for name in pose_names():
        if not has_samples(name):
            continue
        try:
            samples = load_samples(name)
            # flipped copies so either hand works
            features = [to_features(s) for s in samples + [mirror(s) for s in samples]]
        except (ValueError, KeyError, TypeError, IndexError):
            print(f"Skipping {name}, its recording is broken. Redo it: python -m pose_stickers record {name}")
            continue
        poses[name] = [f for f in features if f]
    return poses


def group_distance(name, a, b):
    if a is None and b is None:
        return None
    if a is None or b is None:
        return MISSING_PENALTY
    if name == "face":
        return math.dist(a, b)
    parts = [
        MISSING_PENALTY if p is None or q is None else math.dist(p, q)
        for p, q in zip(a, b)
        if p is not None or q is not None
    ]
    return sum(parts) / len(parts) if parts else None


def sample_distance(a, b):
    total = weight = 0
    for name, group_weight in WEIGHTS.items():
        distance = group_distance(name, a[name], b[name])
        if distance is not None:
            total += group_weight * distance
            weight += group_weight
    return total / weight if weight else math.inf


def best_match(features, poses):
    """Returns the closest pose and how far off it was, or neutral if nothing is close."""
    scored = [(sample_distance(features, s), name) for name, samples in poses.items() for s in samples]
    distance, name = min(scored, default=(math.inf, "neutral"))
    return (name if distance <= THRESHOLD else "neutral"), distance
