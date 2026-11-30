import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roadscan.dataset import Sample, load_coco, prepare, split, to_yolo_line  # noqa: E402
from roadscan.severity import score  # noqa: E402


def _coco(folder: Path, n: int = 4):
    folder.mkdir(parents=True)
    images, anns = [], []
    for i in range(n):
        (folder / f"img{i}.jpg").write_bytes(b"fake")
        images.append({"id": i, "file_name": f"img{i}.jpg", "width": 100, "height": 50})
        anns.append({"id": i, "image_id": i, "category_id": 0, "bbox": [10, 10, 20, 10],
                     "segmentation": [[10, 10, 30, 10, 30, 20, 10, 20]] if i % 2 == 0 else []})
    (folder / "_annotations.coco.json").write_text(json.dumps(
        {"images": images, "annotations": anns, "categories": [{"id": 0, "name": "pothole"}]}))


def test_yolo_line_is_normalised_and_clipped():
    line = to_yolo_line([0, 0, 100, 50, 150, -5], 100, 50)
    assert line == "0 0.000000 0.000000 1.000000 1.000000 1.000000 0.000000"


def test_load_coco_uses_box_when_no_polygon(tmp_path):
    _coco(tmp_path / "train")
    samples = load_coco(tmp_path / "train")
    assert len(samples) == 4
    assert samples[1].polygons == [[10, 10, 30, 10, 30, 20, 10, 20]]  # built from bbox


def test_split_is_reproducible_and_disjoint():
    s = [Sample(Path(f"{i}.jpg"), 1, 1, []) for i in range(90)]
    a, b = split(s, seed=42), split(s, seed=42)
    assert [x.image for x in a["test"]] == [x.image for x in b["test"]]
    names = [x.image for part in a.values() for x in part]
    assert len(names) == len(set(names)) == 90
    assert (len(a["train"]), len(a["val"]), len(a["test"])) == (62, 14, 14)


def test_prepare_writes_yolo_tree(tmp_path):
    _coco(tmp_path / "raw" / "train", n=10)
    yaml, counts = prepare(tmp_path / "raw", tmp_path / "yolo", limit_train=3)
    assert counts["train"] == 3 and yaml.exists()
    assert len(list((tmp_path / "yolo" / "labels" / "train").glob("*.txt"))) == 3
    assert "names:" in yaml.read_text()


def test_severity_levels():
    assert score(np.zeros((0, 10, 10))).level == "none"
    small = np.zeros((1, 100, 100), bool)
    small[0, :5, :5] = True                     # 0.25 %
    assert score(small).level == "low"
    medium = np.zeros((2, 100, 100), bool)
    medium[0, :20, :5] = True                   # 1 %
    medium[1, 50:60, :10] = True                # 1 %
    assert score(medium).level == "medium" and score(medium).count == 2
    big = np.zeros((1, 100, 100), bool)
    big[0, :30, :20] = True                     # 6 % in one pothole
    assert score(big).level == "high"
