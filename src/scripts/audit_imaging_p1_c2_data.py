"""Audit C2 generated images and the frozen exposure-policy grid."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.imaging_p1_c2 import build_condition_specs, build_policy_map, transform_image  # noqa: E402

OUT = ROOT / "outputs" / "imaging_p1_c2_20261219"
PREREG_SHA256 = "559229709239847f53a921351a4e7804401f2bfd05d7eb15a08d50e40f1fb827"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out_dir
    manifest = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
    specs = build_condition_specs()
    policies = build_policy_map()
    issues: list[str] = []
    if sha256_file(ROOT / manifest["prereg"]["path"]) != PREREG_SHA256:
        issues.append("prereg hash")
    if manifest["prereg"]["sha256"] != PREREG_SHA256:
        issues.append("manifest prereg hash")
    g = manifest["generator"]
    if g["module_sha256"] != sha256_file(ROOT / g["module"]):
        issues.append("generator module hash")
    if g["script_sha256"] != sha256_file(ROOT / g["script"]):
        issues.append("generator script hash")
    if g["reused_p1_sha256"] != sha256_file(ROOT / g["reused_p1_module"]):
        issues.append("reused P1 module hash")
    manifest_queries = [q["source"] for q in manifest["queries"]]
    nq = len(manifest_queries)
    smoke = manifest["source"].get("queries") != 610
    if len(set(manifest_queries)) != nq or manifest["source"]["queries"] != nq:
        issues.append("query count or uniqueness")
    if not smoke and (nq != 610 or manifest["source"]["known"] != 306 or manifest["source"]["unknown"] != 304):
        issues.append("full query role counts")
    if [c["id"] for c in manifest["conditions"]] != [s["id"] for s in specs]:
        issues.append("condition ordering/ids differ from frozen spec")
    if len(specs) != 32 or sum(s["group"] == "auto" for s in specs) != 25 or sum(s["group"] == "locked" for s in specs) != 6:
        issues.append("frozen condition inventory differs")
    if manifest["policies"] != policies or len(policies) != 54:
        issues.append("policy map differs from frozen module")
    spec_by_id = {s["id"]: s for s in specs}
    for cond in manifest["conditions"]:
        s = spec_by_id.get(cond["id"])
        if s is not None and (cond["group"] != s["group"] or cond["params"] != s["params"]):
            issues.append(f"spec params mismatch {cond['id']}")

    by_id = {c["id"]: c for c in manifest["conditions"]}
    for p in policies:
        c = by_id.get(p["condition"])
        if c is None:
            issues.append(f"policy points to missing condition {p['policy']}")
            continue
        for key in ("deficit_stops", "nominal_blur_px", "exposure_multiplier", "digital_gain",
                    "blur_length_px", "angle_deg"):
            if p[key] != c["params"][key]:
                issues.append(f"policy settings mismatch {p['policy']}/{p['condition']}/{key}")
        if p["role"] == "auto":
            q = c["params"]
            target = 2.0 ** q["deficit_stops"]
            if abs(q["exposure_multiplier"] * q["digital_gain"] - target) > 1e-10 * target:
                issues.append(f"auto brightness target product {p['condition']}")
            if abs(q["blur_length_px"] - q["nominal_blur_px"] * q["exposure_multiplier"]) > 1e-10:
                issues.append(f"auto blur relation {p['condition']}")
            if p["cap_px"] is not None and q["blur_length_px"] > p["cap_px"] + 1e-10:
                issues.append(f"shutter cap exceeded {p['policy']}/{p['condition']}")
        elif (p["exposure_multiplier"], p["digital_gain"]) != (1.0, 1.0):
            issues.append(f"locked is not x=g=1 {p['condition']}")

    table = pq.read_table(ROOT / "data" / "lfw_full.parquet", columns=["filename", "image"])
    rows = dict(zip(table.column("filename").to_pylist(), table.column("image").to_pylist()))
    raw = {name: cv2.imdecode(np.frombuffer(rows[name]["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
           for name in manifest_queries}
    probe_q = (0, 137, 305, 609) if nq == 610 else tuple(sorted({0, nq // 3, 2 * nq // 3, nq - 1}))
    checks = 0
    stored_images = 0
    clean_exact = True
    for cond in manifest["conditions"]:
        path = out / cond["path"]
        if not path.exists():
            issues.append(f"missing {cond['path']}")
            continue
        if sha256_file(path) != cond["sha256"]:
            issues.append(f"sha mismatch {cond['id']}")
        z = np.load(path, allow_pickle=False)
        images, queries = z["images"], z["queries"].tolist()
        if queries != manifest_queries:
            issues.append(f"query order mismatch {cond['id']}")
        if images.shape != tuple(cond["shape"]) or images.shape[0] != nq or str(images.dtype) != "uint8":
            issues.append(f"shape/dtype mismatch {cond['id']}")
        if images.shape[1:] != (250, 250, 3):
            issues.append(f"image size mismatch {cond['id']}")
        stored_images += len(images)
        for qi in probe_q:
            expected = transform_image(raw[manifest_queries[qi]], cond, manifest_queries[qi])
            checks += 1
            if not np.array_equal(images[qi], expected):
                issues.append(f"recompute mismatch {cond['id']} q{qi}")
        diag = cond["diagnostics"]
        checks += 1
        if (round(float(images.mean()), 4) != diag["pixel_mean"] or
                round(float((images == 255).mean()), 6) != diag["frac_255"]):
            issues.append(f"diagnostics mismatch {cond['id']}")
        if cond["id"] == "clean":
            for qi in range(nq):
                checks += 1
                if not np.array_equal(images[qi], raw[manifest_queries[qi]]):
                    clean_exact = False
                    issues.append(f"clean not original q{qi}")
                    break
    if stored_images != nq * len(specs) or manifest["source"]["known"] + manifest["source"]["unknown"] != nq:
        issues.append("stored image total")
    audit = {
        "status": "PASS" if not issues else "FAIL", "issues": issues[:50],
        "n_conditions": len(manifest["conditions"]), "stored_images": stored_images,
        "stored_images_expected": nq * len(specs), "equal_checks": checks,
        "checked_groups": {g: sum(c["group"] == g for c in manifest["conditions"]) for g in ("clean", "auto", "locked")},
        "policy_records_checked": len(policies), "policy_targets_unique": len({p["condition"] for p in policies}),
        "clean_exact_bytes_vs_lfw_decode": clean_exact,
        "smoke": smoke,
        "method": "all file hashes/shapes/keys; fixed 4 rows per condition recomputed from raw parquet; all clean rows exact; all policy equations and aliases checked",
    }
    (out / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
