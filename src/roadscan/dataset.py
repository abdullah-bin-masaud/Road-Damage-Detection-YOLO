"""COCO -> YOLO-segmentation conversion and a reproducible train/val/test split.

Roboflow exports come pre-split 80/5/5, which leaves only 5 test images. We pool all images and re-split them
with a fixed seed so that validation and test sets are large enough to give meaningful metrics.
"""
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Sample:
    image: Path
    width: int
    height: int
    polygons: list[list[float]]  # absolute pixel coords [x1, y1, x2, y2, ...]


def load_coco(folder: Path) -> list[Sample]:
    """Read one Roboflow COCO export folder (images + _annotations.coco.json)."""
    data = json.loads((folder / "_annotations.coco.json").read_text(encoding="utf-8"))
    polys: dict[int, list[list[float]]] = {}
    for ann in data["annotations"]:
        segs = [s for s in (ann.get("segmentation") or []) if isinstance(s, list) and len(s) >= 6]
        if not segs:  # box only: use the box corners as a polygon
            x, y, w, h = ann["bbox"]
            segs = [[x, y, x + w, y, x + w, y + h, x, y + h]]
        polys.setdefault(ann["image_id"], []).extend(segs)
    return [Sample(folder / im["file_name"], im["width"], im["height"], polys.get(im["id"], []))
            for im in data["images"]]


def to_yolo_line(poly: list[float], width: int, height: int, cls: int = 0) -> str:
    """Normalise a polygon to 0-1 and format it as a YOLO-seg label line."""
    pts = []
    for i in range(0, len(poly) - 1, 2):
        x = min(max(poly[i] / width, 0.0), 1.0)
        y = min(max(poly[i + 1] / height, 0.0), 1.0)
        pts += [f"{x:.6f}", f"{y:.6f}"]
    return f"{cls} " + " ".join(pts)


def split(samples: list[Sample], val: float = 0.15, test: float = 0.15, seed: int = 42) -> dict[str, list[Sample]]:
    items = sorted(samples, key=lambda s: s.image.name)
    random.Random(seed).shuffle(items)
    n_test, n_val = round(len(items) * test), round(len(items) * val)
    return {"test": items[:n_test], "val": items[n_test:n_test + n_val], "train": items[n_test + n_val:]}


def write_yolo(splits: dict[str, list[Sample]], out: Path, limit_train: int | None = None) -> Path:
    """Write images/ and labels/ folders plus data.yaml. `limit_train` keeps only the first N training images
    (used for the data-size experiment)."""
    if out.exists():
        shutil.rmtree(out)
    for name, items in splits.items():
        if name == "train" and limit_train:
            items = items[:limit_train]
        (out / "images" / name).mkdir(parents=True)
        (out / "labels" / name).mkdir(parents=True)
        for s in items:
            shutil.copy2(s.image, out / "images" / name / s.image.name)
            lines = [to_yolo_line(p, s.width, s.height) for p in s.polygons]
            (out / "labels" / name / (s.image.stem + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    yaml = out / "data.yaml"
    yaml.write_text(f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                    "names:\n  0: pothole\n", encoding="utf-8")
    return yaml


def prepare(raw: Path, out: Path, seed: int = 42, limit_train: int | None = None) -> tuple[Path, dict[str, int]]:
    samples = [s for sub in ("train", "valid", "test") if (raw / sub).exists() for s in load_coco(raw / sub)]
    if not samples:
        raise FileNotFoundError(f"No COCO data in {raw}. Run scripts/download_data.py first.")
    parts = split(samples, seed=seed)
    yaml = write_yolo(parts, out, limit_train)
    counts = {k: (min(len(v), limit_train) if k == "train" and limit_train else len(v)) for k, v in parts.items()}
    return yaml, counts
