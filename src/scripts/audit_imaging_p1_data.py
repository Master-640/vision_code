"""Audit the generated P1 imaging datasets against their manifest and prereg."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from face_demo.imaging_p1 import build_condition_specs, transform_image  # noqa: E402

OUT = ROOT / "outputs" / "imaging_p1_20261219"
PREREG_SHA256 = "5dbea214fe8176e8789d46d12f6392d975f337efc35432b465925000c965310b"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    out = OUT
    manifest = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
    specs = build_condition_specs()
    issues: list[str] = []
    if sha256_file(ROOT / manifest["prereg"]["path"]) != PREREG_SHA256:
        issues.append("prereg hash")
    if manifest["prereg"]["sha256"] != PREREG_SHA256:
        issues.append("manifest prereg hash")
    if manifest["source"]["queries"] != 610 or manifest["source"]["known"] != 306 or manifest["source"]["unknown"] != 304:
        issues.append("query role counts")
    if [c["id"] for c in manifest["conditions"]] != [s["id"] for s in specs]:
        issues.append("condition ordering/ids differ from frozen spec")
    manifest_queries = [q["source"] for q in manifest["queries"]]
    if len(set(manifest_queries)) != 610:
        issues.append("query keys not unique")

    table = pq.read_table(ROOT / "data" / "lfw_full.parquet", columns=["filename", "image"])
    rows = dict(zip(table.column("filename").to_pylist(), table.column("image").to_pylist()))
    raw = {name: cv2.imdecode(np.frombuffer(rows[name]["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
           for name in manifest_queries}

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
        if images.shape != tuple(cond["shape"]) or images.shape[0] != 610 or str(images.dtype) != "uint8":
            issues.append(f"shape/dtype mismatch {cond['id']}")
        stored_images += len(images)
        if cond["group"] == "resolution" and images.shape[1] != cond["expected_side"]:
            issues.append(f"resized side mismatch {cond['id']}")
        # Deterministic recomputation on fixed interior/edge rows for every condition.
        for qi in (0, 137, 305, 609):
            expected = transform_image(raw[manifest_queries[qi]], cond, manifest_queries[qi])
            checks += 1
            if not np.array_equal(images[qi], expected):
                issues.append(f"recompute mismatch {cond['id']} q{qi}")
        if cond["id"] == "clean":
            for qi in range(610):
                checks += 1
                if not np.array_equal(images[qi], raw[manifest_queries[qi]]):
                    clean_exact = False
                    issues.append(f"clean not original q{qi}")
                    break
    means = {c["id"]: c["diagnostics"]["pixel_mean"] for c in manifest["conditions"]}
    if any(means[f"light_e{k}"] > means[f"light_e{k-1}"] for k in range(1, 6)):
        issues.append("low-light pixel mean is not decreasing")
    audit = {
        "status": "PASS" if not issues else "FAIL", "issues": issues,
        "n_conditions": len(manifest["conditions"]), "stored_images": stored_images,
        "stored_images_expected": 610 * len(specs), "equal_checks": checks,
        "checked_groups": {g: sum(c["group"] == g for c in manifest["conditions"]) for g in
                           ("clean", "resolution", "lowlight", "backlight", "motion")},
        "clean_exact_bytes_vs_lfw_decode": clean_exact,
        "method": "all file hashes/shapes/keys; fixed 4 rows per condition recomputed from raw parquet; all 610 clean rows exact",
    }
    (out / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
