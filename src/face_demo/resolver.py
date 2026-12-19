"""Reliability-aware identity resolution with deferred second-frame evidence.

The resolver never changes the face embedding model. It uses two observable
signals from the closed-set similarity vector: the best similarity and the gap
to the second-best candidate. Calibration is a small JSON artefact produced by
``src/scripts/study_reliability.py`` on a person-disjoint calibration split.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import RELIABILITY_CALIBRATION
from .registry import FaceRegistry


def _normalise(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-6:
        raise ValueError("embedding norm is zero")
    return vector / norm


@dataclass(frozen=True)
class ReliabilityCalibration:
    """Operating point for single-frame and two-frame gates."""

    alpha: float
    tau: float
    gamma: float
    tau_fused: float
    gamma_fused: float

    @classmethod
    def from_file(cls, path: Path = RELIABILITY_CALIBRATION) -> "ReliabilityCalibration":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        key = next(k for k, v in payload["thresholds"].items() if abs(v["alpha"] - 0.05) < 1e-9)
        t = payload["thresholds"][key]
        return cls(alpha=float(t["alpha"]), tau=float(t["tau"]), gamma=float(t["gamma"]),
                   tau_fused=float(t["tau2"]), gamma_fused=float(t["gamma2"]))


@dataclass(frozen=True)
class Evidence:
    identity: str
    similarity: float
    runner_up: str
    runner_up_similarity: float
    margin: float


@dataclass(frozen=True)
class Decision:
    """A user-facing answer. Only ``identified`` carries a name."""

    state: str                      # identified | abstain
    identity: str | None
    similarity: float
    margin: float
    frames_used: int
    reason: str

    def as_dict(self) -> dict:
        return asdict(self)


class ReliabilityResolver:
    """Top-1 + margin gate; defer uncertain first-frame cases to fusion."""

    def __init__(self, registry: FaceRegistry, calibration: ReliabilityCalibration | None = None):
        self.registry = registry
        self.calibration = calibration or ReliabilityCalibration.from_file()

    def evidence(self, embeddings: Sequence[np.ndarray]) -> Evidence:
        names, gallery = self.registry.all_embeddings()
        if len(names) < 2:
            raise ValueError("reliability resolution needs at least two enrolled identities")
        query = _normalise(np.mean([_normalise(e) for e in embeddings], axis=0))
        scores = gallery @ query
        order = np.argsort(scores)[::-1]
        best, second = int(order[0]), int(order[1])
        return Evidence(names[best], float(scores[best]), names[second],
                        float(scores[second]), float(scores[best] - scores[second]))

    def resolve(self, embeddings: Sequence[np.ndarray], max_frames: int = 2) -> Decision:
        """Resolve one track. An unresolved track returns ``abstain``.

        With ``max_frames=1`` the first-frame gate is applied once. With the
        default two, a first-frame rejection is not a final negative: the
        resolver pools both frames and applies the separately calibrated fused
        gate. More than two frames are outside the validated protocol.
        """
        if not 1 <= max_frames <= 2:
            raise ValueError("validated frame budgets are 1 or 2")
        if not embeddings:
            raise ValueError("at least one embedding is required")
        c = self.calibration
        first = self.evidence(embeddings[:1])
        first_pass = first.similarity >= c.tau and first.margin >= c.gamma
        if first_pass:
            return Decision("identified", first.identity, first.similarity, first.margin, 1, "reliable_first_frame")
        if max_frames == 1:
            return Decision("abstain", None, first.similarity, first.margin, 1, "below_reliability_gate")
        if len(embeddings) < 2:
            raise ValueError("two-frame resolution requires two embeddings")
        fused = self.evidence(embeddings[:2])
        fused_pass = fused.similarity >= c.tau_fused and fused.margin >= c.gamma_fused
        if fused_pass:
            return Decision("identified", fused.identity, fused.similarity, fused.margin, 2, "consistent_second_frame")
        return Decision("abstain", None, fused.similarity, fused.margin, 2, "insufficient_evidence")
