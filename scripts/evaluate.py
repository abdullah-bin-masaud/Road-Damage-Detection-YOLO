"""Evaluate every trained experiment on the held-out TEST split and write the results table.

    python scripts/evaluate.py
Writes results/metrics.json, results/experiments.md, results/samples/*.jpg and copies the best model to models/.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from roadscan.experiments import EXPERIMENTS  # noqa: E402
from roadscan.infer import Detector, draw  # noqa: E402


def main() -> int:
    from ultralytics import YOLO
    data = ROOT / "data" / "yolo" / "data.yaml"
    train_log = json.loads((ROOT / "results" / "training_log.json").read_text()) \
        if (ROOT / "results" / "training_log.json").exists() else {}
    metrics = {}
    for name in EXPERIMENTS:
        w = ROOT / "runs" / name / "weights" / "best.pt"
        if not w.exists():
            print(f"[skip] {name}: not trained")
            continue
        r = YOLO(str(w)).val(data=str(data), split="test", imgsz=512, batch=8, device="cpu", plots=False,
                             verbose=False, project=str(ROOT / "runs" / "_eval"), name=name, exist_ok=True)
        metrics[name] = {
            "train_images": train_log.get(name, {}).get("train_images"),
            "box_precision": round(float(r.box.mp), 3), "box_recall": round(float(r.box.mr), 3),
            "box_mAP50": round(float(r.box.map50), 3), "box_mAP50_95": round(float(r.box.map), 3),
            "mask_mAP50": round(float(r.seg.map50), 3), "mask_mAP50_95": round(float(r.seg.map), 3),
            "train_minutes_cpu": train_log.get(name, {}).get("minutes"),
        }
        print(name, metrics[name])
    if not metrics:
        return 1
    out = ROOT / "results"
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    rows = ["| Experiment | Train images | Box P | Box R | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 |",
            "|---|---|---|---|---|---|---|---|"]
    for k, m in metrics.items():
        rows.append(f"| {k} | {m['train_images']} | {m['box_precision']} | {m['box_recall']} | {m['box_mAP50']} | "
                    f"{m['box_mAP50_95']} | {m['mask_mAP50']} | {m['mask_mAP50_95']} |")
    (out / "experiments.md").write_text("\n".join(rows) + "\n", encoding="utf-8")

    best = max(metrics, key=lambda k: metrics[k]["mask_mAP50"])
    (ROOT / "models").mkdir(exist_ok=True)
    best_w = ROOT / "models" / "roadscan-yolo11n-seg.pt"
    shutil.copy2(ROOT / "runs" / best / "weights" / "best.pt", best_w)
    for plot in ("results.png", "MaskPR_curve.png", "BoxPR_curve.png", "confusion_matrix_normalized.png"):
        p = ROOT / "runs" / best / plot
        if p.exists():
            shutil.copy2(p, out / f"{best}_{plot}")
    (out / "best_experiment.txt").write_text(best + "\n")

    samples = out / "samples"
    samples.mkdir(exist_ok=True)
    det = Detector(str(best_w))
    for img in sorted((ROOT / "data" / "yolo" / "images" / "test").glob("*.jpg"))[:8]:
        frame = cv2.imread(str(img))
        m, sev = det(frame)
        cv2.imwrite(str(samples / (img.name.split("_jpg")[0].replace("img", "test") + ".jpg")), draw(frame, m, sev))
    print(f"[best] {best} -> {best_w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
