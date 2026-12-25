import tempfile
from pathlib import Path

from pose_stickers import store


def test_store():
    with tempfile.TemporaryDirectory() as folder:
        store.POSES = Path(folder)
        (store.POSES / "shush").mkdir()
        (store.POSES / "shush" / "sticker.jpg").touch()
        assert store.pose_names() == ["neutral", "shush"]
        assert not store.has_samples("neutral")

        store.save_samples("neutral", [{"body": [[0.1, 0.2, 0.3, 1.0]], "left_hand": None}])
        store.save_samples("neutral", [{"body": [[0.5, 0.2, 0.3, 1.0]], "left_hand": None}])
        assert store.load_samples("neutral") == [{"body": [[0.5, 0.2, 0.3, 1.0]], "left_hand": None}]
        assert store.pose_names() == ["neutral", "shush"]


if __name__ == "__main__":
    test_store()
    print("ok")
