"""Turn segmentation masks into a road-damage severity score.

Severity uses the share of the road surface covered by potholes in the frame, plus the largest single pothole.
Thresholds are configurable; the defaults are a simple, explainable starting point for a maintenance team.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Severity:
    level: str            # "none" | "low" | "medium" | "high"
    damaged_pct: float    # % of the image covered by potholes
    largest_pct: float    # % covered by the biggest pothole
    count: int


def score(masks: np.ndarray | None, low: float = 1.0, high: float = 8.0, big: float = 4.0) -> Severity:
    """masks: (N, H, W) boolean/0-1 array of pothole masks for one image (N may be 0).

    level = high   if total damage >= `high`% or one pothole >= `big`%
            medium if total damage >= `low`%
            low    if any pothole is present
    """
    if masks is None or len(masks) == 0:
        return Severity("none", 0.0, 0.0, 0)
    m = np.asarray(masks).astype(bool)
    pixels = m.shape[1] * m.shape[2]
    union = np.logical_or.reduce(m, axis=0).sum() / pixels * 100
    largest = max(x.sum() for x in m) / pixels * 100
    if union >= high or largest >= big:
        level = "high"
    elif union >= low:
        level = "medium"
    else:
        level = "low"
    return Severity(level, round(float(union), 2), round(float(largest), 2), int(len(m)))
