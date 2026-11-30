"""Download the public pothole dataset (90 images, CC BY 4.0) into data/raw/.

Source: Roboflow Universe "Pothole Detection" v4, mirrored on Hugging Face as keremberke/pothole-segmentation.
    python scripts/download_data.py
"""
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://huggingface.co/datasets/keremberke/pothole-segmentation/resolve/main/data/{}.zip"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        target = RAW / split
        if (target / "_annotations.coco.json").exists():
            print(f"[skip] {split} already downloaded")
            continue
        zpath = RAW / f"{split}.zip"
        print(f"[get ] {split} ...")
        urllib.request.urlretrieve(BASE.format(split), zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(target)
        zpath.unlink()
    n = len(list(RAW.rglob("*.jpg")))
    print(f"[done] {n} images in {RAW}")
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
