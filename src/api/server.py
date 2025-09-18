"""FastAPI server exposing enrollment, search and event APIs."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile

from backend.db import DB
from backend.schemas import EnrollResponse, EventsResponse, FaceMatch, FaceSearchResponse, HealthResponse
from cctv.faces import FaceEngine

LOGGER = logging.getLogger(__name__)

CONFIG_PATH = Path(os.environ.get("PIPELINE_CONFIG", "config.yaml"))
if not CONFIG_PATH.exists():
    raise RuntimeError(f"Config file not found at {CONFIG_PATH}")

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)
LOGGER.info("Loaded API config from %s", CONFIG_PATH)

paths_cfg = CONFIG.get("paths", {})
matching_cfg = CONFIG.get("matching", {})
models_cfg = CONFIG.get("models", {})

ENROLL_DIR = Path(paths_cfg.get("enroll_dir", "data/enrollments"))
CROPS_DIR = Path(paths_cfg.get("crops_dir", "data/crops"))
OUT_DIR = Path(paths_cfg.get("out_dir", "data/outputs"))
ENROLL_DIR.mkdir(parents=True, exist_ok=True)
CROPS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

FACE_ENGINE = FaceEngine(
    model_name=models_cfg.get("arcface", "buffalo_l"),
    enroll_dir=str(ENROLL_DIR),
    match_threshold=float(matching_cfg.get("face_thr", 0.35)),
    default_topk=int(matching_cfg.get("face_topk", 5)),
)

DB_PATH = OUT_DIR / "events.db"
DATABASE = DB(DB_PATH)

app = FastAPI(title="CCTV Analytics API", version="0.1.0")


@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    """Simple health check endpoint."""

    return HealthResponse(ok=True, time=time.time())


@app.post("/enroll/face", response_model=EnrollResponse)
async def enroll_face(name: str = Form(...), image: UploadFile = File(...)) -> EnrollResponse:
    data = await image.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty upload")
    np_img = np.frombuffer(data, dtype=np.uint8)
    img_bgr = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid image data")
    success = FACE_ENGINE.enroll_image(name, img_bgr)
    LOGGER.info("Enrollment attempted for %s: %s", name, success)
    return EnrollResponse(enrolled=success)


@app.get("/search/face", response_model=FaceSearchResponse)
def search_face(track_crop_path: str = Query(..., description="Path to a stored track crop")) -> FaceSearchResponse:
    crop_path = Path(track_crop_path)
    if not crop_path.is_absolute():
        crop_path = (CROPS_DIR / crop_path).resolve()
    else:
        crop_path = crop_path.resolve()
    crops_root = CROPS_DIR.resolve()
    if not str(crop_path).startswith(str(crops_root)):
        raise HTTPException(status_code=400, detail="Crop path outside allowed directory")
    if not crop_path.exists():
        raise HTTPException(status_code=404, detail="Crop not found")
    img_bgr = cv2.imread(str(crop_path))
    if img_bgr is None:
        raise HTTPException(status_code=404, detail="Unable to read crop image")
    embedding = FACE_ENGINE.embed_face_crop(img_bgr)
    if embedding is None:
        return FaceSearchResponse(matches=[])
    matches = [FaceMatch(name=name, distance=distance) for name, distance in FACE_ENGINE.match(embedding)]
    LOGGER.info("Face search against %s returned %d matches", crop_path.name, len(matches))
    return FaceSearchResponse(matches=matches)


@app.get("/events", response_model=EventsResponse)
def list_events(
    type: Optional[str] = Query(default=None, description="Event type filter"),
    since: Optional[float] = Query(default=None, description="Return events after this timestamp"),
) -> EventsResponse:
    events = DATABASE.events(type=type, since=since)
    return EventsResponse(events=events)
