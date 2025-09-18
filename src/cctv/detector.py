"""YOLOv8 detection wrapper."""
from __future__ import annotations

import logging
from typing import Iterable, List, Sequence, Tuple

import numpy as np
from ultralytics import YOLO

LOGGER = logging.getLogger(__name__)


class Detector:
    """Light wrapper around Ultralytics YOLOv8 for CPU inference."""

    DEFAULT_CLASSES: Sequence[int] = (0, 1, 2, 3, 5, 7)  # person + vehicle classes

    def __init__(
        self,
        model_path: str,
        classes: Iterable[int] | None = None,
        conf_threshold: float = 0.3,
        imgsz: int = 640,
        device: str = "cpu",
    ) -> None:
        self.model = YOLO(model_path)
        self.classes = tuple(classes) if classes is not None else self.DEFAULT_CLASSES
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.device = device
        LOGGER.info("Loaded YOLO model from %s", model_path)

    def run(self, frame_bgr: np.ndarray) -> List[Tuple[int, int, int, int, int, float]]:
        """Run detection on a BGR frame."""

        if frame_bgr is None or frame_bgr.size == 0:
            return []

        results = self.model.predict(
            source=frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )
        detections: List[Tuple[int, int, int, int, int, float]] = []
        if not results:
            return detections

        first = results[0]
        boxes = first.boxes
        if boxes is None:
            return detections

        for box in boxes:
            cls_id = int(box.cls.item())
            if cls_id not in self.classes:
                continue
            conf = float(box.conf.item())
            x1, y1, x2, y2 = map(int, box.xyxy.cpu().numpy().flatten())
            detections.append((x1, y1, x2, y2, cls_id, conf))
        return detections
