"""Low-dimensional calibration helpers for the CREMA-D face–voice exploration.

These are statistical calibration utilities, not pretrained encoders. See
docs/02_软件与算法/prereg_multimodal_dynamic_fusion_20261218.md for the frozen choices.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .protocol_extension import crc_threshold


def sigmoid(value: np.ndarray | float) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    positive = value >= 0
    out = np.empty_like(value)
    out[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    exp_value = np.exp(value[~positive])
    out[~positive] = exp_value / (1.0 + exp_value)
    return out


def fit_logistic(features: np.ndarray, target: np.ndarray, l2: float = 1.0,
                 max_iter: int = 100, tol: float = 1e-9) -> np.ndarray:
    """Fit an L2-penalized logistic model; the first column is the intercept."""
    features = np.asarray(features, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if features.ndim != 2 or len(features) != len(target) or len(target) == 0:
        raise ValueError("features and target must be aligned non-empty arrays")
    if np.any((target != 0) & (target != 1)):
        raise ValueError("target must be binary")
    n_features = features.shape[1]
    if n_features == 0 or np.any(features[:, 0] != 1):
        raise ValueError("the first feature column must be an intercept of ones")
    coefficients = np.zeros(n_features, dtype=np.float64)
    if np.all(target == target[0]):
        # A finite, mildly smoothed intercept is safer than a separated fit.
        rate = (float(target.sum()) + 0.5) / (len(target) + 1.0)
        coefficients[0] = float(np.log(rate / (1.0 - rate)))
        return coefficients
    penalty = l2 * np.eye(n_features, dtype=np.float64)
    penalty[0, 0] = 0.0
    for _ in range(max_iter):
        probability = sigmoid(features @ coefficients)
        weights = probability * (1.0 - probability)
        gradient = features.T @ (probability - target) + penalty @ coefficients
        hessian = features.T @ (features * weights[:, None]) + penalty
        try:
            step = np.linalg.solve(hessian + 1e-10 * np.eye(n_features), gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        updated = coefficients - step
        if float(np.max(np.abs(updated - coefficients))) < tol:
            coefficients = updated
            break
        coefficients = updated
    return coefficients


def standardized_quality(features: np.ndarray, mean: np.ndarray, std: np.ndarray,
                         coefficients: np.ndarray) -> np.ndarray:
    """Apply the frozen standardization, clipping, and logistic calibration."""
    features = np.asarray(features, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != len(mean) or np.any(std <= 0):
        raise ValueError("invalid feature calibration arrays")
    standardized = np.clip((features - mean) / std, -5.0, 5.0)
    design = np.column_stack([np.ones(len(features)), standardized])
    return sigmoid(design @ coefficients)


def normalized_weights(face_quality: np.ndarray, voice_quality: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized face/voice weights and a valid mask."""
    face_quality = np.asarray(face_quality, dtype=np.float64)
    voice_quality = np.asarray(voice_quality, dtype=np.float64)
    if face_quality.shape != voice_quality.shape:
        raise ValueError("modality qualities must have the same shape")
    total = face_quality + voice_quality
    valid = total > 0
    face_weight = np.full(total.shape, np.nan)
    voice_weight = np.full(total.shape, np.nan)
    face_weight[valid] = face_quality[valid] / total[valid]
    voice_weight[valid] = voice_quality[valid] / total[valid]
    return face_weight, voice_weight, valid


def accept_threshold(unknown_scores: Iterable[float], alpha: float) -> tuple[float | None, float | None]:
    """CRC threshold using query-level calibration losses, reusing P1's helper."""
    unknown_scores = np.asarray(list(unknown_scores), dtype=np.float64)
    if unknown_scores.ndim != 1:
        raise ValueError("accept_threshold expects one fused top-1 score per query")
    if len(unknown_scores) == 0 or np.any(~np.isfinite(unknown_scores)):
        raise ValueError("unknown scores must be a non-empty finite vector")
    unique = np.sort(np.unique(unknown_scores))
    grid = np.append(unique, np.nextafter(unique[-1], np.inf))
    losses = (unknown_scores[:, None] >= grid[None, :]).astype(np.float64)
    return crc_threshold(losses, grid, alpha)


def top1_scores(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return argmax index and winning score for each row."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] == 0:
        raise ValueError("scores must be a non-empty matrix")
    index = np.argmax(scores, axis=1)
    return index, scores[np.arange(len(scores)), index]


def roc_auc(target: np.ndarray, score: np.ndarray) -> float | None:
    """Rank-based AUC with average ranks for ties; None for a single class."""
    target = np.asarray(target, dtype=bool)
    score = np.asarray(score, dtype=np.float64)
    if target.shape != score.shape:
        raise ValueError("target and score must have the same shape")
    positives = int(target.sum())
    negatives = len(target) - positives
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(score, kind="stable")
    sorted_score = score[order]
    ranks = np.empty(len(score), dtype=np.float64)
    start = 0
    while start < len(score):
        end = start + 1
        while end < len(score) and sorted_score[end] == sorted_score[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    rank_sum = float(ranks[target].sum())
    return float((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def det_curve(known_scores: np.ndarray, known_correct: np.ndarray,
              unknown_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All useful threshold points for a DET curve, ordered by decreasing threshold."""
    known_scores = np.asarray(known_scores, dtype=np.float64).reshape(-1)
    known_correct = np.asarray(known_correct, dtype=bool).reshape(-1)
    unknown_scores = np.asarray(unknown_scores, dtype=np.float64).reshape(-1)
    if len(known_scores) != len(known_correct) or len(known_scores) == 0 or len(unknown_scores) == 0:
        raise ValueError("invalid DET arrays")
    thresholds = np.sort(np.unique(np.concatenate([known_scores, unknown_scores])))[::-1]
    # Include an always-abstain point above the largest observed score.
    thresholds = np.concatenate([[np.nextafter(thresholds[0], np.inf)], thresholds])
    far = np.asarray([np.mean(unknown_scores >= tau) for tau in thresholds])
    tar = np.asarray([np.mean((known_scores >= tau) & known_correct) for tau in thresholds])
    return far, tar


def paired_cluster_bootstrap(
    success_a: np.ndarray,
    success_b: np.ndarray,
    clusters: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 20261218,
) -> dict:
    """Paired cluster bootstrap for the difference of two binary proportions."""
    success_a = np.asarray(success_a, dtype=np.float64)
    success_b = np.asarray(success_b, dtype=np.float64)
    clusters = np.asarray(clusters)
    if not (len(success_a) == len(success_b) == len(clusters)) or len(clusters) == 0:
        raise ValueError("aligned non-empty bootstrap inputs are required")
    unique, inverse = np.unique(clusters, return_inverse=True)
    count = np.bincount(inverse)
    sum_a = np.bincount(inverse, weights=success_a)
    sum_b = np.bincount(inverse, weights=success_b)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        selected = rng.integers(0, len(unique), size=len(unique))
        denominator = float(count[selected].sum())
        draws[i] = (sum_a[selected].sum() - sum_b[selected].sum()) / denominator
    point = float((success_a.sum() - success_b.sum()) / len(success_a))
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"difference": point, "ci95": [float(low), float(high)], "draws": n_bootstrap}
