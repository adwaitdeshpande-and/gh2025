"""Vehicle utilities (type + color estimation)."""
from __future__ import annotations

from typing import Dict

import cv2
import numpy as np

_CLASS_NAME: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorbike",
    5: "bus",
    7: "truck",
}

_COLOR_BINS = [
    "red",
    "orange",
    "yellow",
    "lime",
    "green",
    "cyan",
    "sky",
    "blue",
    "purple",
    "magenta",
    "pink",
    "red",
]


def vehicle_type(class_id: int) -> str:
    """Map YOLO class id to human readable type."""

    return _CLASS_NAME.get(class_id, "unknown")


def dominant_color(image_bgr: np.ndarray) -> str:
    """Estimate a naive dominant color using HSV histogram."""

    if image_bgr is None or image_bgr.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    hist = cv2.calcHist([hue], [0], None, [len(_COLOR_BINS)], [0, 180])
    if hist is None:
        return "unknown"
    idx = int(np.argmax(hist))
    return _COLOR_BINS[idx]
