import json
from pathlib import Path

POSES = Path("poses")


def find_sticker(name):
    return next((POSES / name).glob("sticker.*"), None)


def pose_names():
    stickers = sorted(path.parent.name for path in POSES.glob("*/sticker.*"))
    return ["neutral"] + [name for name in stickers if name != "neutral"]


def has_samples(name):
    return (POSES / name / "samples.json").exists()


def load_samples(name):
    return json.loads((POSES / name / "samples.json").read_text())["samples"]


def save_samples(name, samples):
    path = POSES / name / "samples.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    # write a spare file first so a crash cant wreck the old recording
    spare = path.with_suffix(".tmp")
    spare.write_text(json.dumps({"version": 1, "samples": samples}))
    spare.replace(path)
