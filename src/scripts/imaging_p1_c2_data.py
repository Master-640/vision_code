"""Generate the preregistered C2 exposure/gain conditions from raw held-out queries."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from face_demo.detector import FaceDetector  # noqa: E402
from face_demo.imaging_p1 import MASTER_SEED  # noqa: E402
from face_demo.imaging_p1_c2 import (  # noqa: E402
    DEFICIT_STOPS,
    NOMINAL_BLURS_PX,
    SHUTTER_CAPS_PX,
    build_condition_specs,
    build_policy_map,
    transform_image,
)
from imaging_p1_data import build_queries  # noqa: E402
from quantization_eval import prepare_plan  # noqa: E402

PARQUET = ROOT / "data" / "lfw_full.parquet"
OUT = ROOT / "outputs" / "imaging_p1_c2_20261219"
PREREG = ROOT / "docs" / "03_硬件与仿真" / "prereg_imaging_p1_c2_20261219.md"
PREREG_SHA256 = "559229709239847f53a921351a4e7804401f2bfd05d7eb15a08d50e40f1fb827"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=PARQUET)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--limit", type=int, default=0, help="smoke only; 0 means all 610 queries")
    args = parser.parse_args()
    if sha256_file(PREREG) != PREREG_SHA256:
        raise RuntimeError("preregistration hash changed; do not run")
    if args.limit and args.out_dir.resolve() == OUT.resolve():
        raise RuntimeError("smoke runs must use a separate --out-dir")
    plan, files_by_id, _needed, digest = prepare_plan(args.parquet)
    queries = build_queries(plan, files_by_id)
    if args.limit:
        queries = queries[:args.limit]
    assert len(queries) == (args.limit or 610)
    out = args.out_dir
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    if (out / "dataset.json").exists():
        raise FileExistsError(f"refusing to overwrite existing dataset manifest: {out / 'dataset.json'}")

    table = pq.read_table(args.parquet, columns=["filename", "image"])
    rows = dict(zip(table.column("filename").to_pylist(), table.column("image").to_pylist()))
    raw: dict[str, np.ndarray] = {}
    detector = FaceDetector()
    for q in queries:
        img = cv2.imdecode(np.frombuffer(rows[q["source"]]["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape != (250, 250, 3):
            raise RuntimeError(f"unexpected source image: {q['source']}: {None if img is None else img.shape}")
        raw[q["source"]] = img
        faces = detector.detect(img)
        if not faces:
            raise RuntimeError(f"clean query has no face: {q['source']}")
        face = max(faces, key=lambda f: int(f["bbox"][2]) * int(f["bbox"][3]))
        q["clean_bbox_h"] = int(face["bbox"][3])
        q["clean_bbox_w"] = int(face["bbox"][2])
        q["clean_detection_score"] = round(float(face["score"]), 8)

    specs = build_condition_specs()
    policies = build_policy_map()
    conditions: list[dict] = []
    started = time.perf_counter()
    for k, spec in enumerate(specs, 1):
        arrays: list[np.ndarray] = []
        for q in queries:
            img = transform_image(raw[q["source"]], spec, q["source"])
            if img.dtype != np.uint8 or img.ndim != 3 or img.shape != (250, 250, 3):
                raise AssertionError((spec["id"], img.dtype, img.shape))
            arrays.append(img)
        stacked = np.stack(arrays)
        path = data_dir / f"{spec['id']}.npz"
        np.savez(path, images=stacked, queries=np.asarray([q["source"] for q in queries]))
        cond = {
            **spec, "path": str(path.relative_to(out)).replace("\\", "/"),
            "n": len(arrays), "shape": list(stacked.shape), "dtype": str(stacked.dtype),
            "sha256": sha256_file(path), "file_bytes": path.stat().st_size,
            "diagnostics": {
                "pixel_mean": round(float(stacked.mean()), 4),
                "pixel_std": round(float(stacked.std()), 4),
                "frac_0": round(float((stacked == 0).mean()), 6),
                "frac_255": round(float((stacked == 255).mean()), 6),
            },
        }
        conditions.append(cond)
        print(f"[{k}/{len(specs)}] {spec['id']} mean={cond['diagnostics']['pixel_mean']} "
              f"elapsed={time.perf_counter()-started:.1f}s", flush=True)

    manifest = {
        "status": "completed", "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "prereg": {"path": str(PREREG.relative_to(ROOT)).replace("\\", "/"), "sha256": PREREG_SHA256},
        "scope": "P1-C2 ideal target-brightness exposure-time/gain tradeoff with horizontal motion; descriptive",
        "source": {
            "parquet": str(args.parquet.relative_to(ROOT)).replace("\\", "/"), "parquet_sha256": digest,
            "split": "P1 fixed protocol: 305 calibration + 305 test identities; held-out test queries only",
            "queries": len(queries), "known": sum(q["role"] == "known" for q in queries),
            "unknown": sum(q["role"] == "unknown" for q in queries),
        },
        "generator": {
            "module": "src/face_demo/imaging_p1_c2.py",
            "module_sha256": sha256_file(ROOT / "src/face_demo/imaging_p1_c2.py"),
            "reused_p1_module": "src/face_demo/imaging_p1.py",
            "reused_p1_sha256": sha256_file(ROOT / "src/face_demo/imaging_p1.py"),
            "script": "src/scripts/imaging_p1_c2_data.py", "script_sha256": sha256_file(Path(__file__)),
            "master_seed": MASTER_SEED, "full_well_electrons": 4096.0, "read_noise_electrons": 2.0,
            "smoke_limit": args.limit or None,
            "note": "8-bit LFW inputs; linear light, horizontal PSF, shot/read noise, post-readout gain; no RAW/auto-exposure implementation claim",
        },
        "grid": {"deficit_stops": list(DEFICIT_STOPS), "nominal_blurs_px": list(NOMINAL_BLURS_PX),
                 "shutter_caps_px": [x if x is not None else "inf" for x in SHUTTER_CAPS_PX]},
        "queries": queries,
        "conditions": conditions,
        "policies": policies,
    }
    write_json(out / "dataset.json", manifest)
    print("wrote", out / "dataset.json", "conditions", len(conditions), "policies", len(policies),
          "elapsed", round(time.perf_counter() - started, 1), flush=True)


if __name__ == "__main__":
    main()
