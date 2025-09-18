"""Face embedding and enrollment helpers using InsightFace."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np
from insightface.app import FaceAnalysis

LOGGER = logging.getLogger(__name__)


class FaceEngine:
    """Manages face embeddings, enrollment and matching."""

    def __init__(
        self,
        model_name: str,
        enroll_dir: str,
        match_threshold: float = 0.35,
        default_topk: int = 5,
    ) -> None:
        self.model_name = model_name
        self.enroll_dir = Path(enroll_dir)
        self.enroll_dir.mkdir(parents=True, exist_ok=True)
        self.match_threshold = match_threshold
        self.default_topk = default_topk
        self._app = FaceAnalysis(name=model_name, providers=["CPUExecutionProvider"])
        self._app.prepare(ctx_id=0, det_size=(256, 256))
        self._embeddings: Dict[str, np.ndarray] = {}
        self._load_enrollments()
        LOGGER.info("FaceEngine initialized with model %s", model_name)

    def _load_enrollments(self) -> None:
        for person_dir in self.enroll_dir.iterdir():
            if not person_dir.is_dir():
                continue
            emb_path = person_dir / "embeddings.npy"
            if emb_path.exists():
                try:
                    data = np.load(emb_path)
                except Exception as exc:  # pragma: no cover - corruption guard
                    LOGGER.warning("Failed to load embeddings for %s: %s", person_dir.name, exc)
                    continue
                if data.ndim == 1:
                    data = np.expand_dims(data, axis=0)
                self._embeddings[person_dir.name] = data.astype(np.float32)
        LOGGER.info("Loaded %d enrolled identities", len(self._embeddings))

    def _save_embeddings(self, name: str) -> None:
        embeddings = self._embeddings.get(name)
        if embeddings is None:
            return
        emb_path = self.enroll_dir / name / "embeddings.npy"
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(emb_path, embeddings)

    def embed_face_crop(self, crop_bgr: np.ndarray) -> np.ndarray | None:
        """Generate a normalized embedding from a cropped face image."""

        if crop_bgr is None or crop_bgr.size == 0:
            return None
        faces = self._app.get(crop_bgr)
        if not faces:
            return None
        face = faces[0]
        embedding = getattr(face, "normed_embedding", None)
        if embedding is None:
            embedding = face.embedding
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
        return embedding.astype(np.float32)

    def enroll_image(self, name: str, img_bgr: np.ndarray) -> bool:
        """Enroll a new image under the provided identity name."""

        embedding = self.embed_face_crop(img_bgr)
        if embedding is None:
            LOGGER.warning("No face detected for enrollment of %s", name)
            return False

        person_dir = self.enroll_dir / name
        person_dir.mkdir(parents=True, exist_ok=True)
        timestamp = int(time.time())
        img_path = person_dir / f"{timestamp}.jpg"
        cv2.imwrite(str(img_path), img_bgr)

        current = self._embeddings.get(name)
        if current is None:
            self._embeddings[name] = embedding[np.newaxis, :]
        else:
            self._embeddings[name] = np.vstack([current, embedding[np.newaxis, :]])
        self._save_embeddings(name)
        LOGGER.info("Enrolled face for %s", name)
        return True

    def match(self, embedding: np.ndarray, topk: int | None = None) -> List[Tuple[str, float]]:
        """Compare an embedding against the enrolled gallery."""

        if embedding is None or embedding.size == 0:
            return []
        if topk is None:
            topk = self.default_topk

        matches: List[Tuple[str, float]] = []
        for name, gallery in self._embeddings.items():
            if gallery.size == 0:
                continue
            distances = 1.0 - np.dot(gallery, embedding)
            best = float(np.min(distances))
            if best <= self.match_threshold:
                matches.append((name, best))
        matches.sort(key=lambda item: item[1])
        return matches[:topk]

    def enroll_directory(self, name: str, image_paths: Iterable[str]) -> int:
        """Utility to bulk enroll from paths, returns number of successful additions."""

        count = 0
        for path in image_paths:
            img = cv2.imread(path)
            if img is None:
                continue
            if self.enroll_image(name, img):
                count += 1
        return count
