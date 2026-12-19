"""Encode frozen LFW queries, send every payload through loopback HTTP, and record link cost."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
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

from face_demo.compression_relay import (  # noqa: E402
    JPEG_QUALITIES, LocalRelayServer, PNG_COMPRESSION, condition_specs,
    encode_payload, sha256_bytes,
)
from face_demo.hardware_port import HttpRelayPeer  # noqa: E402
from hardware_a2_ble_simulation import frame_chunks, simulate_transaction  # noqa: E402
from imaging_p1_data import build_queries  # noqa: E402
from quantization_eval import prepare_plan  # noqa: E402

PARQUET = ROOT / "data" / "lfw_full.parquet"
OUT = ROOT / "outputs" / "compression_relay_20261219"
PREREG = ROOT / "docs" / "03_硬件与仿真" / "prereg_compression_relay_20261219.md"
PREREG_SHA256 = "c4e5b081e76d6ce42b8135cf0479b195d7a3cb9cf42e8e3d08c0076d64142174"
BLE_MODE = "2M_DLE251"
BLE_CI_MS = 15.0
BLE_CAP = 6
BLE_LOSS = 0.0
BLE_FRAMES = 1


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


def ble_cost(payload_bytes: int) -> dict[str, int]:
    chunks = frame_chunks(payload_bytes, BLE_FRAMES, BLE_MODE)
    result = simulate_transaction(chunks, BLE_MODE, BLE_CI_MS, BLE_CAP, BLE_LOSS, None)
    return {
        "ble_packets": len(chunks), "ble_attempts": int(result["attempts"]),
        "ble_retransmissions": int(result["retransmissions"]), "ble_events": int(result["events"]),
        "ble_duration_us": float(result["duration_us"]), "ble_active_us": float(result["active_us"]),
    }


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
    expected_n = args.limit or 610
    if len(queries) != expected_n:
        raise AssertionError((len(queries), expected_n))
    if not args.limit and (sum(q["role"] == "known" for q in queries) != 306
                           or sum(q["role"] == "unknown" for q in queries) != 304):
        raise AssertionError("frozen role counts changed")
    out = args.out_dir
    if (out / "dataset.json").exists():
        raise FileExistsError(f"refusing to overwrite existing dataset manifest: {out / 'dataset.json'}")
    out.mkdir(parents=True, exist_ok=True)
    payload_dir = out / "payloads"
    payload_dir.mkdir(exist_ok=True)

    table = pq.read_table(args.parquet, columns=["filename", "image"])
    rows = dict(zip(table.column("filename").to_pylist(), table.column("image").to_pylist()))
    raw: dict[str, np.ndarray] = {}
    for q in queries:
        image = cv2.imdecode(np.frombuffer(rows[q["source"]]["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (250, 250, 3) or image.dtype != np.uint8:
            raise RuntimeError(f"unexpected source image: {q['source']}")
        raw[q["source"]] = image
        q["original_pixel_sha256"] = sha256_bytes(np.ascontiguousarray(image).tobytes())

    specs = condition_specs()
    if tuple(JPEG_QUALITIES) != (95, 85, 70, 50, 35, 20, 10, 5) or PNG_COMPRESSION != 3:
        raise AssertionError("frozen codec grid changed")
    payload_rows: list[dict] = []
    conditions: list[dict] = []
    started = time.perf_counter()

    with LocalRelayServer() as relay:
        peer = HttpRelayPeer(relay.url, timeout_s=10.0)
        for ci, spec in enumerate(specs, 1):
            cid = spec["id"]
            pack_path = payload_dir / f"{cid}.bin"
            if pack_path.exists():
                raise FileExistsError(f"refusing to overwrite: {pack_path}")
            condition_rows: list[dict] = []
            with pack_path.open("wb") as pack:
                for q in queries:
                    image = raw[q["source"]]
                    payload = encode_payload(image, spec["codec"], spec["quality"])
                    sent_sha = sha256_bytes(payload)
                    offset = pack.tell()
                    pack.write(payload)
                    transaction_id = f"cr20261219:{cid}:{q['index']:03d}"
                    receipt = peer.send(transaction_id, payload)
                    captured = relay.capture(transaction_id)
                    if (not receipt.ok or receipt.status != 204 or receipt.transaction_id != transaction_id
                            or receipt.bytes_sent != len(payload) or captured is None
                            or captured["payload_bytes"] != len(payload)
                            or captured["payload_sha256"] != sent_sha):
                        raise RuntimeError(f"loopback relay failed for {transaction_id}: {receipt}, {captured}")
                    cost = ble_cost(len(payload))
                    condition_rows.append({
                        "condition": cid, "group": spec["group"], "codec": spec["codec"],
                        "quality": "" if spec["quality"] is None else spec["quality"],
                        "query_index": q["index"], "identity": q["identity"], "role": q["role"],
                        "frame": q["frame"], "source": q["source"],
                        "transaction_id": transaction_id, "offset": offset, "payload_bytes": len(payload),
                        "payload_sha256": sent_sha, "received_sha256": captured["payload_sha256"],
                        "received_equal": True, "http_ok": True, "http_status": receipt.status,
                        "http_round_trip_ms": round(receipt.round_trip_s * 1000.0, 6),
                        **cost,
                    })
            payload_rows.extend(condition_rows)
            file_bytes = pack_path.stat().st_size
            if file_bytes != sum(row["payload_bytes"] for row in condition_rows):
                raise AssertionError(f"payload pack size mismatch: {cid}")
            conditions.append({
                **spec, "n": len(condition_rows), "file": str(pack_path.relative_to(out)).replace("\\", "/"),
                "file_bytes": file_bytes, "file_sha256": sha256_file(pack_path),
                "total_payload_bytes": file_bytes,
                "payload_bytes_min": min(row["payload_bytes"] for row in condition_rows),
                "payload_bytes_max": max(row["payload_bytes"] for row in condition_rows),
            })
            print(f"[{ci}/{len(specs)}] {cid} bytes_total={file_bytes} elapsed={time.perf_counter()-started:.1f}s",
                  flush=True)
        relay_count = len(payload_rows)
        relay_address = relay.address

    if len(payload_rows) != expected_n * len(specs) or relay_count != expected_n * len(specs):
        raise AssertionError("payload row count mismatch")
    fields = list(payload_rows[0])
    payload_csv = out / "payloads.csv"
    if payload_csv.exists():
        raise FileExistsError(f"refusing to overwrite: {payload_csv}")
    with payload_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(payload_rows)

    source_paths = (
        "src/face_demo/compression_relay.py", "src/face_demo/hardware_port.py",
        "src/scripts/compression_relay_data.py", "src/scripts/hardware_a2_ble_simulation.py",
        "src/face_demo/detector.py", "src/face_demo/aligner.py", "src/face_demo/embedder.py",
        "src/face_demo/config.py",
    )
    asset_hashes = {
        "detector": {"path": "assets/models/face_detection_yunet_2023mar.onnx",
                     "sha256": sha256_file(ROOT / "assets/models/face_detection_yunet_2023mar.onnx")},
        "embedder": {"path": "assets/models/mobilefacenet.onnx",
                     "sha256": sha256_file(ROOT / "assets/models/mobilefacenet.onnx")},
    }
    manifest = {
        "schema": "glassid.compression_relay.dataset.v1",
        "status": "completed", "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": "frozen LFW queries; image JPEG/PNG compression, loopback byte relay, conditional BLE cost; descriptive simulation",
        "prereg": {"path": str(PREREG.relative_to(ROOT)).replace("\\", "/"), "sha256": PREREG_SHA256},
        "source": {
            "parquet": str(args.parquet.relative_to(ROOT)).replace("\\", "/"), "parquet_sha256": digest,
            "split": "frozen P1/C2 test identities; 306 known + 304 unknown queries",
            "queries": len(queries), "known": sum(q["role"] == "known" for q in queries),
            "unknown": sum(q["role"] == "unknown" for q in queries),
        },
        "queries": queries,
        "conditions": conditions,
        "payload_rows": len(payload_rows),
        "payloads_csv_sha256": sha256_file(payload_csv),
        "asset_sha256": asset_hashes,
        "code_sha256": {name: sha256_file(ROOT / name) for name in source_paths},
        "encoder": {"opencv": cv2.__version__, "opencv_file": cv2.__file__, "numpy": np.__version__,
                    "python": platform.python_version(), "platform": platform.platform(),
                    "jpeg_qualities": list(JPEG_QUALITIES), "png_compression": PNG_COMPRESSION,
                    "limit": args.limit or None},
        "relay": {"implementation": "face_demo.hardware_port.HttpRelayPeer", "path": "/relay",
                  "loopback_address": relay_address, "requests": relay_count, "all_ok": True,
                  "note": "loopback only; not a phone, radio or production service"},
        "ble_model": {"implementation": "src/scripts/hardware_a2_ble_simulation.py", "functions": ["frame_chunks", "simulate_transaction"],
                      "mode": BLE_MODE, "ci_ms": BLE_CI_MS, "cap": BLE_CAP, "loss_prob": BLE_LOSS,
                      "n_frames": BLE_FRAMES, "deterministic": True,
                      "note": "A2 unencrypted conditional link model; no RF measurement, no loss/retry"},
    }
    write_json(out / "dataset.json", manifest)
    print("wrote", out / "dataset.json", "payload_rows", len(payload_rows),
          "elapsed", round(time.perf_counter() - started, 1), flush=True)


if __name__ == "__main__":
    main()
