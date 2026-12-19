"""Deterministic imaging stress transforms for the preregistered P1 datasets.

All transforms start from the original decoded query image and return uint8
BGR.  They are conditional digital degradations, not camera measurements.
"""

from __future__ import annotations

import hashlib
from typing import Any

import cv2
import numpy as np

MASTER_SEED = 20261219
FULL_WELL_E = 4096.0
READ_NOISE_E = 2.0

RESOLUTION_SCALES = (1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1)
LIGHT_STOPS = (0, 1, 2, 3, 4, 5)
BACKLIGHT_DEFICITS = (1, 2, 3, 4)
BACKLIGHT_GLARES = (0.10, 0.20, 0.30)
MOTION_LENGTHS = (0, 2, 4, 8, 12, 16, 24, 32)
MOTION_PROBE_LENGTHS = (8, 16)
MOTION_PROBE_ANGLES = (45, 90)


def _linearize(image_bgr: np.ndarray) -> np.ndarray:
    c = image_bgr.astype(np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _encode_srgb(linear: np.ndarray) -> np.ndarray:
    c = np.clip(linear, 0.0, 1.0).astype(np.float32)
    out = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return np.round(np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


def resolution_transform(image_bgr: np.ndarray, scale: float) -> np.ndarray:
    """Return a smaller image; scale=1 is exactly the decoded input."""
    if scale == 1.0:
        return image_bgr.copy()
    side = int(round(image_bgr.shape[0] * scale))
    return cv2.resize(image_bgr, (side, side), interpolation=cv2.INTER_AREA)


def low_light_transform(image_bgr: np.ndarray, stops: int, rng: np.random.Generator) -> np.ndarray:
    """Fixed-exposure underexposure with explicit shot and read noise."""
    mu = _linearize(image_bgr).astype(np.float64) * (FULL_WELL_E * 2.0 ** (-stops))
    observed = rng.poisson(mu).astype(np.float32)
    observed += rng.normal(0.0, READ_NOISE_E, size=mu.shape).astype(np.float32)
    return _encode_srgb(observed / FULL_WELL_E)


def backlight_transform(image_bgr: np.ndarray, deficit_stops: int, glare: float) -> np.ndarray:
    """Underexposed face plus a smooth additive bright-side digital glare proxy."""
    h, w = image_bgr.shape[:2]
    linear = _linearize(image_bgr) * (2.0 ** (-deficit_stops))
    x = np.arange(w, dtype=np.float32) / max(1, w - 1)
    y = np.arange(h, dtype=np.float32) / max(1, h - 1)
    ramp = 0.5 * (x[None, :] + (1.0 - y[:, None]))
    return _encode_srgb(linear + glare * np.square(ramp)[..., None])


def motion_psf_kernel(length: float, angle_deg: float) -> np.ndarray:
    """Unit-sum subpixel linear-motion PSF; length is its full extent in pixels."""
    if length == 0:
        return np.ones((1, 1), dtype=np.float32)
    theta = np.deg2rad(angle_deg)
    half = int(np.ceil(length / 2.0)) + 2
    size = 2 * half + 1
    samples = max(16, int(np.ceil(4.0 * length)))
    offsets = np.linspace(-0.5, 0.5, samples) * float(length)
    xx = half + offsets * np.cos(theta)
    yy = half + offsets * np.sin(theta)
    x0 = np.floor(xx).astype(int)
    y0 = np.floor(yy).astype(int)
    fx = (xx - x0).astype(np.float32)
    fy = (yy - y0).astype(np.float32)
    kernel = np.zeros((size, size), dtype=np.float32)
    for dx, dy, weight in (
        (0, 0, (1 - fx) * (1 - fy)),
        (1, 0, fx * (1 - fy)),
        (0, 1, (1 - fx) * fy),
        (1, 1, fx * fy),
    ):
        np.add.at(kernel, (y0 + dy, x0 + dx), weight)
    return (kernel / kernel.sum()).astype(np.float32)


def motion_blur_transform(image_bgr: np.ndarray, length: float, angle_deg: float) -> np.ndarray:
    if length == 0:
        return image_bgr.copy()
    kernel = motion_psf_kernel(length, angle_deg)
    linear = _linearize(image_bgr)
    blurred = cv2.filter2D(linear, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    return _encode_srgb(blurred)


def _condition(cid: str, group: str, **params: Any) -> dict[str, Any]:
    return {"id": cid, "group": group, "params": params}


def build_condition_specs() -> list[dict[str, Any]]:
    """Ordered unique conditions; the 1.0 resolution and L=0 are the clean anchor."""
    out = [_condition("clean", "clean")]
    for scale in RESOLUTION_SCALES:
        if scale != 1.0:
            out.append(_condition(f"res_s{int(round(scale * 100)):03d}", "resolution", scale=scale))
    for stops in LIGHT_STOPS:
        out.append(_condition(f"light_e{stops}", "lowlight", stops=stops))
    for stops in BACKLIGHT_DEFICITS:
        for glare in BACKLIGHT_GLARES:
            out.append(_condition(
                f"backlight_e{stops}_g{int(round(glare * 100)):02d}",
                "backlight", deficit_stops=stops, glare=glare,
            ))
    for length in MOTION_LENGTHS:
        if length != 0:
            out.append(_condition(f"motion_L{length:02d}_A00", "motion", length=length, angle_deg=0.0))
    for length in MOTION_PROBE_LENGTHS:
        for angle in MOTION_PROBE_ANGLES:
            out.append(_condition(f"motion_L{length:02d}_A{angle:02d}", "motion", length=length, angle_deg=float(angle)))
    return out


def rng_for(source: str, condition_id: str, master_seed: int = MASTER_SEED) -> np.random.Generator:
    """Per-image deterministic stream keyed by source filename and condition."""
    digest = hashlib.sha256(f"{master_seed}|{condition_id}|{source}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def transform_image(image_bgr: np.ndarray, spec: dict[str, Any], source: str) -> np.ndarray:
    group = spec["group"]
    p = spec["params"]
    if group == "clean":
        return image_bgr.copy()
    if group == "resolution":
        return resolution_transform(image_bgr, p["scale"])
    if group == "lowlight":
        return low_light_transform(image_bgr, p["stops"], rng_for(source, spec["id"]))
    if group == "backlight":
        return backlight_transform(image_bgr, p["deficit_stops"], p["glare"])
    if group == "motion":
        return motion_blur_transform(image_bgr, p["length"], p["angle_deg"])
    raise ValueError(f"unknown condition group: {group}")
