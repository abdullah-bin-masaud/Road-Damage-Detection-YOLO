"""Export the model to ONNX and measure real inference speed on THIS device.

    python scripts/export_and_benchmark.py                 # laptop: PyTorch vs ONNX Runtime
    python scripts/export_and_benchmark.py --tag jetson    # run the same on the Jetson Nano / Raspberry Pi
Writes results/benchmark_<tag>.json.
"""
import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bench(weights: str, images: list, imgsz: int, runs: int) -> dict:
    from ultralytics import YOLO
    model = YOLO(weights, task="segment")
    for im in images[:3]:  # warm-up
        model.predict(im, imgsz=imgsz, verbose=False)
    times = []
    for i in range(runs):
        t = time.perf_counter()
        model.predict(images[i % len(images)], imgsz=imgsz, verbose=False)
        times.append((time.perf_counter() - t) * 1000)
    ms = statistics.mean(times)
    return {"mean_ms": round(ms, 1), "p95_ms": round(sorted(times)[int(len(times) * 0.95) - 1], 1),
            "fps": round(1000 / ms, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "models" / "roadscan-yolo11n-seg.pt"))
    ap.add_argument("--tag", default="laptop-cpu")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--runs", type=int, default=50)
    a = ap.parse_args()
    from ultralytics import YOLO
    import cv2

    images = [cv2.imread(str(p)) for p in sorted((ROOT / "data" / "yolo" / "images" / "test").glob("*.jpg"))]
    onnx = Path(a.weights).with_suffix(".onnx")
    if not onnx.exists():
        YOLO(a.weights).export(format="onnx", imgsz=a.imgsz, simplify=True, dynamic=False)
    res = {"device": f"{platform.processor() or platform.machine()} ({platform.system()})", "imgsz": a.imgsz,
           "pytorch": bench(a.weights, images, a.imgsz, a.runs), "onnxruntime": bench(str(onnx), images, a.imgsz, a.runs)}
    out = ROOT / "results" / f"benchmark_{a.tag}.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
