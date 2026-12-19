"""Generate the three preregistered P1 imaging-stress datasets (held-out queries)."""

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

from face_demo.config import EMB_MODEL  # noqa: E402
from face_demo.detector import FaceDetector  # noqa: E402
from face_demo.imaging_p1 import MASTER_SEED, build_condition_specs, transform_image  # noqa: E402
from quantization_eval import prepare_plan  # noqa: E402

PARQUET = ROOT / "data" / "lfw_full.parquet"
OUT = ROOT / "outputs" / "imaging_p1_20261219"
PREREG = ROOT / "docs" / "03_硬件与仿真" / "prereg_imaging_p1_20261219.md"
PREREG_SHA256 = "5dbea214fe8176e8789d46d12f6392d975f337efc35432b465925000c965310b"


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


def build_queries(plan: dict, files_by_id: dict[str, list[str]]) -> list[dict]:
    queries: list[dict] = []
    for identity in sorted(n for n, p in plan.items() if p["split"] == "test"):
        for frame, source in enumerate(files_by_id[identity][2:4]):
            queries.append({
                "index": len(queries), "identity": identity, "role": "known" if plan[identity]["known"] else "unknown",
                "frame": frame, "source": source,
            })
    return queries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=PARQUET)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--limit", type=int, default=0, help="smoke only; 0 means all 610 queries")
    parser.add_argument("--compress", action="store_true")
    args = parser.parse_args()

    if sha256_file(PREREG) != PREREG_SHA256:
        raise RuntimeError("preregistration hash changed; do not run")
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
    for q in queries:
        img = cv2.imdecode(np.frombuffer(rows[q["source"]]["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape != (250, 250, 3):
            raise RuntimeError(f"unexpected source image: {q['source']}: {None if img is None else img.shape}")
        raw[q["source"]] = img
    detector = FaceDetector()
    for q in queries:
        faces = detector.detect(raw[q["source"]])
        if not faces:
            raise RuntimeError(f"clean query has no face: {q['source']}")
        face = max(faces, key=lambda f: int(f["bbox"][2]) * int(f["bbox"][3]))
        q["clean_bbox_h"] = int(face["bbox"][3])
        q["clean_bbox_w"] = int(face["bbox"][2])
        q["clean_detection_score"] = round(float(face["score"]), 8)

    specs = build_condition_specs()
    conditions: list[dict] = []
    started = time.perf_counter()
    saver = np.savez_compressed if args.compress else np.savez
    for k, spec in enumerate(specs, 1):
        arrays: list[np.ndarray] = []
        for q in queries:
            img = transform_image(raw[q["source"]], spec, q["source"])
            if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
                raise AssertionError((spec["id"], img.dtype, img.shape))
            arrays.append(img)
        stacked = np.stack(arrays)
        path = data_dir / f"{spec['id']}.npz"
        saver(path, images=stacked, queries=np.asarray([q["source"] for q in queries]))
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
        if spec["group"] == "resolution":
            cond["expected_side"] = int(round(250 * spec["params"]["scale"]))
        conditions.append(cond)
        print(f"[{k}/{len(specs)}] {spec['id']} shape={stacked.shape} mean={cond['diagnostics']['pixel_mean']} "
              f"elapsed={time.perf_counter()-started:.1f}s", flush=True)

    manifest = {
        "status": "completed", "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "prereg": {"path": str(PREREG.relative_to(ROOT)).replace("\\", "/"), "sha256": PREREG_SHA256},
        "scope": "P1-A resolution, P1-B lowlight/backlight, P1-C motion blur; held-out test queries only; descriptive",
        "source": {
            "parquet": str(args.parquet.relative_to(ROOT)).replace("\\", "/"), "parquet_sha256": digest,
            "split": "study_reliability.build_plan; fixed 305 calibration + 305 test identities",
            "queries": len(queries), "known": sum(q["role"] == "known" for q in queries),
            "unknown": sum(q["role"] == "unknown" for q in queries),
        },
        "generator": {
            "module": "src/face_demo/imaging_p1.py", "sha256": sha256_file(ROOT / "src" / "face_demo" / "imaging_p1.py"),
            "script": "src/scripts/imaging_p1_data.py", "sha256": sha256_file(Path(__file__)),
            "master_seed": MASTER_SEED, "full_well_electrons": 4096.0, "read_noise_electrons": 2.0,
            "smoke_limit": args.limit or None, "compression": bool(args.compress),
            "note": "8-bit decoded LFW BGR inputs, sRGB inverse/encode is an explicit numeric approximation; no RAW sensor claim",
        },
        "queries": queries,
        "conditions": conditions,
    }
    write_json(out / "dataset.json", manifest)
    print("wrote", out / "dataset.json", "conditions", len(conditions), "elapsed", round(time.perf_counter() - started, 1))


if __name__ == "__main__":
    main()
