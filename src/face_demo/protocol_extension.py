"""Protocol and trajectory helpers for the 2026-12-18 identity extension.

The functions are pure and work offline. See
docs/02_软件与算法/prereg_identity_decision_extension_20261218.md for the frozen definitions.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

RAW_GRID = np.round(np.linspace(0.0, 1.0, 401), 4)
NORM_GRID = np.round(np.arange(-10.0, 100.0001, 0.05), 4)


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("embedding norm is invalid")
    return vector / norm


def top1(scores: np.ndarray) -> tuple[int, float, float]:
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    return int(order[0]), float(scores[order[0]]), float(scores[order[0]] - scores[order[1]])


def normalize_scores(vector: np.ndarray, gallery: np.ndarray, cohort: np.ndarray) -> dict:
    """Cohort T-normalization keyed by one query; ranking must stay unchanged."""
    vector = normalize(vector)
    gallery = np.asarray(gallery, dtype=np.float32)
    cohort = np.asarray(cohort, dtype=np.float32)
    raw = gallery @ vector
    reference = cohort @ vector
    center = float(np.median(reference))
    mad = float(np.median(np.abs(reference - center)))
    scale = max(1.4826 * mad, 1e-3)
    norm = (raw - center) / scale
    return {"raw": raw, "norm": norm, "center": center, "scale": scale}


def crc_threshold(losses: np.ndarray, grid: np.ndarray, alpha: float) -> tuple[float | None, float | None]:
    """Smallest feasible grid threshold and its conformal expected-risk bound.

    losses[i, j] is the [0, 1] loss for calibration unit i at grid[j]. It must be
    non-increasing along the threshold axis. None means no finite threshold
    satisfies the budget (the caller records an always-abstain policy).
    """
    losses = np.asarray(losses, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    if losses.ndim != 2 or losses.shape[1] != len(grid) or losses.shape[0] == 0:
        raise ValueError("losses must have shape (n_units, len(grid))")
    if np.any(losses < -1e-12) or np.any(losses > 1 + 1e-12):
        raise ValueError("losses must lie in [0, 1]")
    if np.any(np.diff(losses, axis=1) > 1e-12):
        raise ValueError("losses must be non-increasing with the threshold")
    n = losses.shape[0]
    bounds = n / (n + 1) * losses.mean(axis=0) + 1 / (n + 1)
    feasible = np.flatnonzero(bounds <= alpha + 1e-12)
    if len(feasible) == 0:
        return None, None
    index = int(feasible[0])
    return float(grid[index]), float(bounds[index])


def empirical_threshold(
    known_scores: Iterable[float],
    known_correct: Iterable[bool],
    unknown_scores: Iterable[float],
    grid: np.ndarray,
    alpha: float,
) -> float:
    """Legacy-style calibration point, but ties resolve to the larger threshold."""
    known_scores = np.asarray(list(known_scores), dtype=np.float64)
    known_correct = np.asarray(list(known_correct), dtype=bool)
    unknown_scores = np.asarray(list(unknown_scores), dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    best_key: tuple[int, float] | None = None
    best_tau: float | None = None
    for tau in grid:
        if np.mean(unknown_scores >= tau) > alpha + 1e-12:
            continue
        correct_accept = int(np.sum((known_scores >= tau) & known_correct))
        key = (correct_accept, float(tau))
        if best_key is None or key > best_key:
            best_key, best_tau = key, float(tau)
    if best_tau is None:
        raise RuntimeError("no empirical threshold satisfies the calibration constraint")
    return best_tau


def quality_weight(
    detection_score: float,
    area_fraction: float,
    yaw: float,
    roll: float,
    laplacian_variance: float,
    *,
    yaw_scale: float = 0.20,
    roll_scale: float = 0.20,
) -> float:
    """Fixed positive weight; invalid/fallback observations receive exactly zero."""
    values = (detection_score, area_fraction, yaw, roll, laplacian_variance)
    if not all(math.isfinite(value) for value in values):
        return 0.0
    if detection_score <= 0 or area_fraction <= 0 or laplacian_variance <= 0:
        return 0.0
    pose = math.exp(-0.5 * (yaw / yaw_scale) ** 2 - 0.5 * (roll / roll_scale) ** 2)
    return float(detection_score * math.sqrt(area_fraction) * pose * math.log1p(laplacian_variance))


def weighted_fusion(embeddings: np.ndarray, weights: np.ndarray) -> np.ndarray | None:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float64)
    if embeddings.ndim != 2 or len(embeddings) != len(weights):
        raise ValueError("one weight per embedding is required")
    if np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise ValueError("weights must be finite and non-negative")
    if float(weights.sum()) <= 0:
        return None
    return normalize(np.sum(embeddings * weights[:, None].astype(np.float32), axis=0))


def pose_quality(landmarks: np.ndarray) -> tuple[float, float]:
    """Return absolute yaw proxy and roll (radians) from the five YuNet landmarks."""
    points = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)
    right_eye, left_eye, nose = points[0], points[1], points[2]
    interocular = float(np.linalg.norm(left_eye - right_eye))
    if interocular < 1e-6:
        raise ValueError("interocular distance is zero")
    eye_mid = (right_eye + left_eye) / 2
    yaw = abs(float(nose[0] - eye_mid[0])) / interocular
    roll = abs(math.atan2(float(left_eye[1] - right_eye[1]),
                          float(left_eye[0] - right_eye[0])))
    return yaw, roll
