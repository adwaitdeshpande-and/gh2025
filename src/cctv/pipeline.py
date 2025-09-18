"""Main CCTV analytics pipeline orchestrating detection, tracking and analytics."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import cv2
import numpy as np

from .anpr import ANPR
from .detector import Detector
from .events import EventEngine
from .faces import FaceEngine
from .sinks import Sinks
from .tracker import Track, Tracker
from .vehicles import dominant_color, vehicle_type
from .zones import Zones

LOGGER = logging.getLogger(__name__)


class Pipeline:
    """High level orchestrator to process CCTV streams."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.cfg = config
        models_cfg = config.get("models", {})
        paths_cfg = config.get("paths", {})
        matching_cfg = config.get("matching", {})
        events_cfg = config.get("events", {})
        anpr_cfg = config.get("anpr", {})

        yolo_model = models_cfg.get("yolo", "yolov8n.pt")
        arcface_model = models_cfg.get("arcface", "buffalo_l")
        enroll_dir = paths_cfg.get("enroll_dir", "data/enrollments")
        out_dir = paths_cfg.get("out_dir", "data/outputs")
        crops_dir = paths_cfg.get("crops_dir", "data/crops")

        self.detector = Detector(yolo_model)
        self.face_engine = FaceEngine(
            arcface_model,
            enroll_dir=enroll_dir,
            match_threshold=float(matching_cfg.get("face_thr", 0.35)),
            default_topk=int(matching_cfg.get("face_topk", 5)),
        )
        self.anpr = ANPR(
            min_conf=float(anpr_cfg.get("min_conf", 0.5)),
            aggregation_window=float(anpr_cfg.get("aggregation_window", 15)),
        )
        self.crops_dir = Path(crops_dir)
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        self.sinks = Sinks(
            out_dir,
            write_jsonl=bool(events_cfg.get("write_jsonl", True)),
            write_db=bool(events_cfg.get("write_db", True)),
        )
        LOGGER.info("Pipeline initialized")

    def _stream_config(self, source: str) -> Dict[str, Any]:
        for stream in self.cfg.get("streams", []):
            if stream.get("source") == source or stream.get("id") == source:
                return stream
        return {
            "id": Path(source).stem,
            "source": source,
            "roi_polygons": {},
            "loiter_seconds": 30,
            "crowd_threshold": 10,
        }

    def run_stream(self, source: str) -> None:
        """Process a single stream (file path or RTSP URI)."""

        stream_cfg = self._stream_config(source)
        stream_source = stream_cfg.get("source", source)
        zones = Zones(stream_cfg.get("roi_polygons", {}))
        loiter_seconds = float(stream_cfg.get("loiter_seconds", 30))
        crowd_threshold = int(stream_cfg.get("crowd_threshold", 10))
        event_engine = EventEngine(loiter_seconds=loiter_seconds, crowd_threshold=crowd_threshold)
        tracker = Tracker()

        cap = cv2.VideoCapture(stream_source)
        if not cap.isOpened():
            LOGGER.error("Failed to open video source %s", stream_source)
            return

        LOGGER.info("Processing stream %s", stream_source)
        frame_index = 0
        start_time = time.time()
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_index += 1

                detections = self.detector.run(frame)
                tracks = tracker.update(detections)
                self._analyse_tracks(frame, tracks)

                events = event_engine.update(tracks, zones)
                for event in events:
                    track_id = event.get("track_id")
                    if track_id is not None:
                        track = self._find_track(tracks, track_id)
                        if track:
                            self._enrich_event(event, track)
                    self.sinks.write_event(event)
        finally:
            cap.release()
            elapsed = max(1e-6, time.time() - start_time)
            fps = frame_index / elapsed
            LOGGER.info("Finished processing %s at %.2f FPS", stream_source, fps)

    def _find_track(self, tracks: Iterable[Track], track_id: int) -> Optional[Track]:
        for track in tracks:
            if track.id == track_id:
                return track
        return None

    def _analyse_tracks(self, frame: np.ndarray, tracks: Iterable[Track]) -> None:
        for track in tracks:
            crop = self._extract_crop(frame, track.box)
            if crop is None:
                continue
            if track.cls == 0:
                self._handle_person(track, crop)
            else:
                self._handle_vehicle(track, crop)
            self._maybe_store_crop(track, crop)

    def _extract_crop(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> Optional[np.ndarray]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        x1 = int(max(0, min(x1, w - 1)))
        y1 = int(max(0, min(y1, h - 1)))
        x2 = int(max(0, min(x2, w)))
        y2 = int(max(0, min(y2, h)))
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2].copy()

    def _handle_person(self, track: Track, crop: np.ndarray) -> None:
        last_embed_ts = track.meta.get("last_face_time", 0.0)
        if time.time() - last_embed_ts > 1.5:
            embedding = self.face_engine.embed_face_crop(crop)
            if embedding is not None:
                track.meta["face_embedding"] = embedding
                track.meta["last_face_time"] = time.time()

    def _handle_vehicle(self, track: Track, crop: np.ndarray) -> None:
        track.meta["vehicle_type"] = vehicle_type(track.cls)
        track.meta["vehicle_color"] = dominant_color(crop)
        plate_text = self.anpr.read_plate(crop)
        aggregated = self.anpr.add_read(track.id, plate_text)
        if aggregated:
            track.meta["plate"] = aggregated

    def _maybe_store_crop(self, track: Track, crop: np.ndarray) -> None:
        now = time.time()
        last_saved = track.meta.get("last_crop_saved", 0.0)
        if now - last_saved < 1.0:
            return
        crop_path = self.crops_dir / f"track_{track.id}.jpg"
        cv2.imwrite(str(crop_path), crop)
        track.meta["crop_path"] = str(crop_path)
        track.meta["last_crop_saved"] = now

    def _enrich_event(self, event: Dict[str, Any], track: Track) -> None:
        event.setdefault("box", track.box)
        event.setdefault("cls", track.cls)
        if "crop_path" in track.meta:
            event.setdefault("crop_path", track.meta["crop_path"])
        if track.cls == 0:
            if "face_embedding" in track.meta:
                event.setdefault("has_face", True)
        else:
            if "vehicle_type" in track.meta:
                event.setdefault("vehicle_type", track.meta["vehicle_type"])
            if "vehicle_color" in track.meta:
                event.setdefault("vehicle_color", track.meta["vehicle_color"])
            if "plate" in track.meta:
                event.setdefault("plate", track.meta["plate"])

    def close(self) -> None:
        """Close resources associated with the pipeline."""

        self.sinks.close()
