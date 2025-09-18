"""Simple IOU-based multi-object tracker."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass
class Track:
    """Represents a single tracked object."""

    id: int
    box: Tuple[int, int, int, int]
    cls: int
    score: float
    missed: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)

    def update(self, box: Tuple[int, int, int, int], score: float) -> None:
        self.box = box
        self.score = score
        self.missed = 0
        self.meta["last_update"] = time.time()


def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


class Tracker:
    """IOU + maximum age tracker, suitable for CPU execution."""

    def __init__(self, iou_thr: float = 0.3, max_missed: int = 20) -> None:
        self.iou_thr = iou_thr
        self.max_missed = max_missed
        self._tracks: List[Track] = []
        self._next_id = 1

    def update(self, detections: Iterable[Tuple[int, int, int, int, int, float]]) -> List[Track]:
        """Update tracker state with the latest detections."""

        dets = list(detections)
        assigned: Dict[int, int] = {}
        used_detection_indices: set[int] = set()

        # First, try to match existing tracks with detections.
        for track in self._tracks:
            best_idx: Optional[int] = None
            best_iou = 0.0
            for idx, det in enumerate(dets):
                if idx in used_detection_indices:
                    continue
                x1, y1, x2, y2, cls_id, conf = det
                if track.cls != cls_id:
                    continue
                score = _iou(track.box, (x1, y1, x2, y2))
                if score > best_iou:
                    best_iou = score
                    best_idx = idx
            if best_idx is not None and best_iou >= self.iou_thr:
                x1, y1, x2, y2, cls_id, conf = dets[best_idx]
                track.update((x1, y1, x2, y2), conf)
                track.cls = cls_id
                assigned[track.id] = best_idx
                used_detection_indices.add(best_idx)
            else:
                track.missed += 1

        # Create new tracks for unmatched detections.
        for idx, det in enumerate(dets):
            if idx in used_detection_indices:
                continue
            x1, y1, x2, y2, cls_id, conf = det
            track = Track(
                id=self._next_id,
                box=(x1, y1, x2, y2),
                cls=cls_id,
                score=conf,
                missed=0,
                meta={"first_seen": time.time(), "last_update": time.time()},
            )
            self._tracks.append(track)
            self._next_id += 1

        # Prune tracks that have been lost for too long.
        self._tracks = [track for track in self._tracks if track.missed <= self.max_missed]
        return list(self._tracks)

    @property
    def tracks(self) -> List[Track]:
        return list(self._tracks)
