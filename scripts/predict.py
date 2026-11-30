"""Detect potholes and score road damage.

    python scripts/predict.py --source data/yolo/images/test --weights models/roadscan-yolo11n-seg.pt
    python scripts/predict.py --source road.mp4 --weights models/roadscan-yolo11n-seg.onnx
    python scripts/predict.py --source 0 --show            # webcam / CSI camera on Jetson or Pi
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roadscan.infer import run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="image, folder, video file or camera index")
    ap.add_argument("--weights", default=str(ROOT / "models" / "roadscan-yolo11n-seg.pt"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    report = run(a.source, a.weights, a.out, a.conf, a.show)
    print(f"[done] annotated output and {report.name} in {Path(a.out).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
