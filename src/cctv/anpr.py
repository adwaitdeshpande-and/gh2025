"""Naive ANPR helper built on EasyOCR."""
from __future__ import annotations

import logging
import re
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import easyocr

LOGGER = logging.getLogger(__name__)


class ANPR:
    """Handles plate reading and aggregation per track."""

    def __init__(self, min_conf: float = 0.5, aggregation_window: float = 15.0) -> None:
        self.reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        self.min_conf = min_conf
        self.aggregation_window = aggregation_window
        self._history: Dict[int, List[Tuple[float, str]]] = defaultdict(list)
        LOGGER.info("Initialized EasyOCR for ANPR")

    def _normalize(self, text: str) -> str:
        text = text.upper()
        text = re.sub(r"[^A-Z0-9]", "", text)
        return text

    def read_plate(self, crop_bgr: np.ndarray) -> str:
        """Attempt to read a license plate from the given crop."""

        if crop_bgr is None or crop_bgr.size == 0:
            return ""
        results = self.reader.readtext(crop_bgr)
        best_text = ""
        best_conf = 0.0
        for _, text, conf in results:
            normalized = self._normalize(text)
            if conf >= self.min_conf and len(normalized) >= 4:
                if conf > best_conf:
                    best_conf = conf
                    best_text = normalized
        if best_text:
            LOGGER.debug("Plate read: %s (%.2f)", best_text, best_conf)
        return best_text

    def add_read(self, track_id: int, text: str, window: Optional[float] = None) -> Optional[str]:
        """Add a plate read for the track and return the aggregated result."""

        if not text:
            return None
        now = time.time()
        hist = self._history[track_id]
        hist.append((now, text))
        win = window if window is not None else self.aggregation_window
        if win > 0:
            cutoff = now - win
            self._history[track_id] = [(ts, txt) for ts, txt in hist if ts >= cutoff]
        hist = self._history[track_id]
        if not hist:
            return None
        counter = Counter(txt for _, txt in hist)
        return counter.most_common(1)[0][0]
