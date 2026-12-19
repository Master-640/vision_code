"""Composition root for the GlassID software prototype."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .aligner import align_face
from .config import DB_PATH
from .detector import FaceDetector
from .embedder import FaceEmbedder
from .registry import FaceRegistry
from .resolver import Decision, ReliabilityCalibration, ReliabilityResolver

if TYPE_CHECKING:
    from .hardware_port import InferenceBackend


@dataclass(frozen=True)
class Observation:
    bbox: tuple[int, int, int, int]
    detection_score: float
    embedding: np.ndarray


class GlassIDEngine:
    """Perception -> prototype vault -> reliability resolver -> decision."""

    def __init__(self, db_path: Path = DB_PATH,
                 calibration: ReliabilityCalibration | None = None,
                 backend: InferenceBackend | None = None) -> None:
        if backend is not None:
            if not callable(getattr(backend, "detect", None)) or not callable(getattr(backend, "embed", None)):
                raise TypeError("backend must provide callable detect() and embed()")
            self.detector = backend
            self.embedder = backend
        else:
            self.detector = FaceDetector()
            self.embedder = FaceEmbedder()
        self.registry = FaceRegistry(db_path)
        self.resolver = ReliabilityResolver(self.registry, calibration)

    def observe(self, image_bgr: np.ndarray) -> list[Observation]:
        observations = []
        for face in self.detector.detect(image_bgr):
            vector = self.embedder.embed(align_face(image_bgr, face["landmarks"]))
            observations.append(Observation(tuple(int(x) for x in face["bbox"]),
                                            float(face["score"]), vector))
        return sorted(observations, key=lambda o: o.bbox[2] * o.bbox[3], reverse=True)

    def enroll_image(self, name: str, image_bgr: np.ndarray) -> bool:
        observations = self.observe(image_bgr)
        if not observations:
            return False
        self.registry.enroll(name, observations[0].embedding)
        return True

    def identify(self, observations: list[Observation], max_frames: int = 2) -> Decision:
        if not observations:
            raise ValueError("no tracked face observation")
        return self.resolver.resolve([o.embedding for o in observations[:max_frames]], max_frames)

    def close(self) -> None:
        self.registry.close()
