"""Preregistered C2 exposure-time/gain tradeoff transforms on P1's camera model."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import cv2
import numpy as np

from face_demo import imaging_p1 as p1

MASTER_SEED = 20261219
DEFICIT_STOPS = (0, 2, 4)
NOMINAL_BLURS_PX = (0, 4, 8)
SHUTTER_CAPS_PX = (4, 8, 12, 16, None)
FULL_WELL_E = p1.FULL_WELL_E
READ_NOISE_E = p1.READ_NOISE_E


def _auto_setting(e: int, b: int, cap: int | None) -> dict[str, Fraction]:
    c = Fraction(2**e)
    if b == 0 or cap is None:
        x = c
    else:
        x = min(c, Fraction(cap, b))
    return {"e": Fraction(e), "b": Fraction(b), "x": x, "g": c / x, "L": Fraction(b) * x}


def _locked_setting(e: int, b: int) -> dict[str, Fraction]:
    return {"e": Fraction(e), "b": Fraction(b), "x": Fraction(1), "g": Fraction(1), "L": Fraction(b)}


def _auto_id(s: dict[str, Fraction]) -> str:
    if s["L"].denominator != 1:
        raise ValueError(f"non-integer resulting blur: {s}")
    return f"auto_e{int(s['e']):02d}_b{int(s['b']):02d}_L{int(s['L']):03d}"


def _params(s: dict[str, Fraction]) -> dict[str, Any]:
    return {
        "deficit_stops": int(s["e"]), "nominal_blur_px": int(s["b"]),
        "exposure_multiplier": float(s["x"]), "digital_gain": float(s["g"]),
        "blur_length_px": float(s["L"]), "angle_deg": 0.0,
    }


def _all_specs_and_policies() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    auto_by_key: dict[tuple[Fraction, Fraction, Fraction, Fraction], str] = {}
    auto_specs: list[dict[str, Any]] = []
    for e in DEFICIT_STOPS:
        for b in NOMINAL_BLURS_PX:
            for cap in SHUTTER_CAPS_PX:
                s = _auto_setting(e, b, cap)
                key = (s["e"], s["b"], s["x"], s["g"])
                if key not in auto_by_key:
                    cid = _auto_id(s)
                    auto_by_key[key] = cid
                    auto_specs.append({"id": cid, "group": "auto", "params": _params(s)})

    locked: dict[tuple[int, int], str] = {}
    locked_specs: list[dict[str, Any]] = []
    for e in DEFICIT_STOPS:
        for b in NOMINAL_BLURS_PX:
            s = _locked_setting(e, b)
            key = (s["e"], s["b"], s["x"], s["g"])
            if key in auto_by_key:
                cid = auto_by_key[key]
            else:
                cid = f"locked_e{e:02d}_b{b:02d}"
                locked_specs.append({"id": cid, "group": "locked", "params": _params(s)})
            locked[(e, b)] = cid

    policies: list[dict[str, Any]] = []
    for e in DEFICIT_STOPS:
        for b in NOMINAL_BLURS_PX:
            for cap in SHUTTER_CAPS_PX:
                s = _auto_setting(e, b, cap)
                cid = auto_by_key[(s["e"], s["b"], s["x"], s["g"])]
                policies.append({
                    "policy": "auto_uncapped" if cap is None else f"auto_cap{cap:02d}",
                    "role": "auto", "cap_px": cap, "deficit_stops": e, "nominal_blur_px": b,
                    "condition": cid, **_params(s),
                })
            s = _locked_setting(e, b)
            policies.append({
                "policy": "locked", "role": "locked", "cap_px": None,
                "deficit_stops": e, "nominal_blur_px": b,
                "condition": locked[(e, b)], **_params(s),
            })
    return ([{"id": "clean", "group": "clean", "params": {}}] + auto_specs + locked_specs), policies


def build_condition_specs() -> list[dict[str, Any]]:
    """Unique ordered C2 conditions: clean, 25 automatic targets, 6 extra locked."""
    specs, _policies = _all_specs_and_policies()
    return specs


def build_policy_map() -> list[dict[str, Any]]:
    """All 54 (deficit, nominal blur, policy) records, including aliases."""
    _specs, policies = _all_specs_and_policies()
    return policies


def exposure_motion_transform(image_bgr: np.ndarray, params: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    """Apply linear-motion PSF, light deficit, shot/read noise, post-readout gain."""
    linear = p1._linearize(image_bgr)
    length = float(params["blur_length_px"])
    if length > 0:
        kernel = p1.motion_psf_kernel(length, float(params["angle_deg"]))
        linear = cv2.filter2D(linear, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    # float32 convolution can leave tiny negative ringing; radiance for shot noise is nonnegative.
    linear = np.clip(linear, 0.0, None)
    light = 2.0 ** (-int(params["deficit_stops"]))
    exposure = float(params["exposure_multiplier"])
    gain = float(params["digital_gain"])
    mu = linear.astype(np.float64) * (FULL_WELL_E * light * exposure)
    observed = rng.poisson(mu).astype(np.float32)
    observed += rng.normal(0.0, READ_NOISE_E, size=mu.shape).astype(np.float32)
    observed = np.clip(observed, 0.0, FULL_WELL_E)
    return p1._encode_srgb(observed * (gain / FULL_WELL_E))


def transform_image(image_bgr: np.ndarray, spec: dict[str, Any], source: str) -> np.ndarray:
    if spec["group"] == "clean":
        return image_bgr.copy()
    if spec["group"] not in ("auto", "locked"):
        raise ValueError(f"unknown C2 condition group: {spec['group']}")
    rng = p1.rng_for(source, spec["id"], MASTER_SEED)
    return exposure_motion_transform(image_bgr, spec["params"], rng)
