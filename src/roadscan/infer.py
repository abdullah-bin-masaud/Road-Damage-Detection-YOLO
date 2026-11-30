"""Run the model on images, folders, videos or a camera and draw masks + a severity banner."""
import csv
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .severity import Severity, score

COLOURS = {"none": (120, 200, 120), "low": (0, 200, 255), "medium": (0, 140, 255), "high": (40, 40, 230)}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def masks_of(result, shape: tuple[int, int]) -> np.ndarray:
    """Binary masks (N, H, W) at the original image size from one Ultralytics result."""
    if result.masks is None or len(result.masks) == 0:
        return np.zeros((0, *shape), dtype=bool)
    m = result.masks.data.cpu().numpy()
    if m.shape[1:] != shape:
        m = np.stack([cv2.resize(x, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) for x in m])
    return m > 0.5


def draw(frame: np.ndarray, masks: np.ndarray, sev: Severity) -> np.ndarray:
    out = frame.copy()
    colour = COLOURS[sev.level]
    if len(masks):
        overlay = out.copy()
        union = np.logical_or.reduce(masks, axis=0)
        overlay[union] = colour
        out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
        for m in masks:
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, colour, 2)
    text = f"Severity: {sev.level.upper()}  |  {sev.count} pothole(s)  |  {sev.damaged_pct:.1f}% of frame"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(out, (0, 0), (tw + 16, th + 16), (20, 20, 20), -1)
    cv2.putText(out, text, (8, th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
    return out


class Detector:
    def __init__(self, weights: str, conf: float = 0.25, imgsz: int = 512):
        from ultralytics import YOLO
        self.model = YOLO(weights, task="segment")
        self.conf, self.imgsz = conf, imgsz

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, Severity]:
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        m = masks_of(r, frame.shape[:2])
        return m, score(m)


def run(source: str, weights: str, out_dir: str, conf: float = 0.25, show: bool = False) -> Path:
    """Process `source` (image, folder, video file or camera index) and write annotated output + report.csv."""
    det = Detector(weights, conf)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    src = Path(source)
    if source.isdigit() or src.suffix.lower() in VIDEO_EXT:
        cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        writer, i = None, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            m, sev = det(frame)
            vis = draw(frame, m, sev)
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(vis)
            rows.append({"item": f"frame_{i}", **asdict(sev)})
            i += 1
            if show:
                cv2.imshow("RoadScan", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
    else:
        files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXT)
        for f in files:
            frame = cv2.imread(str(f))
            if frame is None:
                continue
            m, sev = det(frame)
            cv2.imwrite(str(out / f.name), draw(frame, m, sev))
            rows.append({"item": f.name, **asdict(sev)})
    report = out / "report.csv"
    with open(report, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["item", "level", "damaged_pct", "largest_pct", "count"])
        w.writeheader()
        w.writerows(rows)
    return report
