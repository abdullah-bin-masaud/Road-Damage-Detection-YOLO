"""Prepare the data and train the experiments.

    python scripts/train.py                 # all experiments
    python scripts/train.py --only E2_augmented --epochs 30
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roadscan.dataset import prepare  # noqa: E402
from roadscan.experiments import COMMON, EXPERIMENTS  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="experiment names to run")
    ap.add_argument("--epochs", type=int, help="override epochs (e.g. a quick smoke run)")
    ap.add_argument("--device", default=None, help="cpu, 0 (GPU), ...")
    args = ap.parse_args()

    from ultralytics import YOLO

    full_yaml, counts = prepare(ROOT / "data" / "raw", ROOT / "data" / "yolo")
    print(f"[data] split: {counts}")
    log = {}
    for name, exp in EXPERIMENTS.items():
        if args.only and name not in args.only:
            continue
        yaml = full_yaml
        if exp["train_fraction"] < 1.0:
            n = max(1, int(counts["train"] * exp["train_fraction"]))
            yaml, _ = prepare(ROOT / "data" / "raw", ROOT / "data" / f"yolo_{name}", limit_train=n)
            print(f"[data] {name}: {n} training images")
        params = {**COMMON, **exp["hyp"]}
        model = YOLO(params.pop("model"))
        if args.epochs:
            params["epochs"] = args.epochs
        if args.device:
            params["device"] = args.device
        t0 = time.time()
        model.train(data=str(yaml), project=str(ROOT / "runs"), name=name, exist_ok=True, **params)
        log[name] = {"minutes": round((time.time() - t0) / 60, 1), "epochs": params["epochs"],
                     "train_images": int(counts["train"] * exp["train_fraction"])}
        print(f"[done] {name} in {log[name]['minutes']} min")
    (ROOT / "results").mkdir(exist_ok=True)
    out = ROOT / "results" / "training_log.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps({**old, **log}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
