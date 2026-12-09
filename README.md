# RoadScan: pothole segmentation and damage-severity scoring with YOLO

[![tests](https://github.com/abdullah-bin-masaud/Road-Damage-Detection-YOLO/actions/workflows/ci.yml/badge.svg)](https://github.com/abdullah-bin-masaud/Road-Damage-Detection-YOLO/actions/workflows/ci.yml)
![YOLO11](https://img.shields.io/badge/YOLO11n--seg-Ultralytics-0b23a9) ![PyTorch](https://img.shields.io/badge/PyTorch-CPU-ee4c2c)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-005ced) ![License](https://img.shields.io/badge/license-MIT-green)

Road maintenance teams in Pakistan mostly find potholes through complaints. RoadScan segments potholes in
road images or dash-cam video and turns the masks into a **severity score** (how much of the road surface is
damaged), so a city could rank streets for repair. The project is built as a **data-efficient** study:
the model is fine-tuned on only **62 training images** (a 90-image public dataset), and three controlled
experiments show what actually improves accuracy with so little data.

![Predictions on held-out test images](docs/predictions_grid.jpg)
*Predictions of the best model on test images it never saw during training: mask, pothole count and severity.*

## Results (held-out test set: 14 images, 21 potholes)

| Experiment | Training images | Augmentation | Box P | Box R | Box mAP50 | **Mask mAP50** | Mask mAP50-95 | CPU training |
|---|---|---|---|---|---|---|---|---|
| E1 baseline | 62 | none | 0.979 | 0.429 | 0.586 | 0.609 | 0.348 | 24.9 min |
| **E2 augmented** | 62 | mosaic, flips, HSV, scale, rotate | 0.798 | 0.754 | **0.769** | **0.814** | **0.478** | 27.0 min |
| E3 half data | 31 | same as E2 | 0.521 | 0.519 | 0.512 | 0.455 | 0.209 | 10.5 min |

What the experiments show:
- **Augmentation is the biggest lever with small data**: mask mAP50 rose from 0.61 to 0.81 (+0.20). Without it
  the model was very precise (0.98) but missed more than half the potholes (recall 0.43); augmentation
  traded a little precision for much higher recall (0.75).
- **Data size still matters**: halving the training set cut mask mAP50 from 0.81 to 0.46, so the next step is
  more data, not a bigger model.
- All runs use the same seed, split, model (YOLO11n-seg, COCO-pretrained, 2.8 M parameters), 60 epochs at
  512 px, trained on a laptop CPU (Intel i7-10610U). Training curves: [results/E2_augmented_results.png](results/E2_augmented_results.png).

**Speed** (same laptop CPU, 512 px, `scripts/export_and_benchmark.py`): PyTorch 78 ms (12.8 FPS),
ONNX Runtime 80 ms (12.5 FPS). Jetson Nano and Raspberry Pi 4 instructions are in [`deploy/`](deploy/); the
same script records their numbers.

## Severity score
The union of all pothole masks gives the share of the frame that is damaged:

| Level | Rule (defaults, configurable) |
|---|---|
| none | no pothole |
| low | potholes cover < 1 % of the frame |
| medium | 1 % to 8 % |
| high | >= 8 %, or any single pothole >= 4 % |

`scripts/predict.py` writes annotated images/video plus a `report.csv` (one row per image or frame), ready to
aggregate per street.

## How it works
```mermaid
flowchart LR
    D[90 images<br/>COCO polygons] --> P[re-split 62/14/14<br/>seed 42] --> Y[YOLO-seg labels]
    Y --> T1[E1 no aug] & T2[E2 aug] & T3[E3 half data]
    T1 & T2 & T3 --> V[test-set evaluation] --> B[best model]
    B --> O[ONNX export] --> J[Jetson / Pi / laptop benchmark]
    B --> I[inference: masks -> severity -> CSV report]
```

| File | Purpose |
|---|---|
| `src/roadscan/dataset.py` | COCO to YOLO-seg conversion, reproducible split (the original 80/5/5 split left only 5 test images) |
| `src/roadscan/experiments.py` | the three experiment configurations (one change each) |
| `src/roadscan/severity.py` | masks to severity level |
| `src/roadscan/infer.py` | image / folder / video / camera inference with overlays and CSV report |
| `scripts/train.py`, `evaluate.py`, `predict.py`, `export_and_benchmark.py` | the pipeline |
| `tests/` | unit tests for conversion, split and severity (run in CI) |

## Run it
```bash
pip install -r requirements.txt
python scripts/download_data.py           # 90 images, CC BY 4.0
python scripts/train.py                   # all experiments (~1 h on a laptop CPU, minutes on a GPU)
python scripts/evaluate.py                # test-set metrics -> results/, best model -> models/
python scripts/predict.py --source data/yolo/images/test
python scripts/predict.py --source road.mp4            # dash-cam video
python scripts/export_and_benchmark.py                 # ONNX + speed on this machine
pytest -q tests
```
The trained model is included (`models/roadscan-yolo11n-seg.pt`, 6 MB), so `predict.py` works without training.

Use your own data: put a COCO segmentation export in `data/raw/<split>/` and run the same scripts.

## Limitations
- 90 images from one dataset: lighting, road types and camera angles are limited, so expect lower accuracy
  on very different roads. The test set is small (14 images), so the metrics have wide uncertainty.
- Severity uses image area, not real-world size; with a calibrated camera height the masks could be
  converted to square metres.

## Data and licence
Dataset: "Pothole Detection" v4, Roboflow Universe (imacs-pothole-detection-wo8mu), **CC BY 4.0**, via the
Hugging Face mirror `keremberke/pothole-segmentation`. Code: MIT.
