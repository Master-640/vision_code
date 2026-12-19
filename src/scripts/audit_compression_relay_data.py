"""Independently re-encode and audit the compression-relay payload dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from hardware_a2_ble_simulation import frame_chunks, simulate_transaction  # noqa: E402
from imaging_p1_data import build_queries  # noqa: E402
from quantization_eval import prepare_plan  # noqa: E402

OUT = ROOT / "outputs" / "compression_relay_20261219"
PREREG_SHA256 = "c4e5b081e76d6ce42b8135cf0479b195d7a3cb9cf42e8e3d08c0076d64142174"
QUALITIES = (95, 85, 70, 50, 35, 20, 10, 5)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out_dir
    issues: list[str] = []
    passed = 0

    def check(ok: bool, message: str) -> None:
        nonlocal passed
        passed += 1
        if not ok:
            issues.append(message)

    check(sha256_file(ROOT / "docs/03_硬件与仿真/prereg_compression_relay_20261219.md") == PREREG_SHA256, "prereg hash")
    manifest = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
    check(manifest.get("schema") == "glassid.compression_relay.dataset.v1", "dataset schema")
    check(manifest.get("status") == "completed", "dataset status")
    check(manifest["prereg"]["sha256"] == PREREG_SHA256, "manifest prereg hash")
    code_hashes = manifest["code_sha256"]
    for name, digest in code_hashes.items():
        check(sha256_file(ROOT / name) == digest, f"code hash changed at audit time: {name}")
    check(manifest["asset_sha256"]["embedder"]["sha256"] == sha256_file(ROOT / "assets/models/mobilefacenet.onnx"), "embedder hash")
    check(manifest["asset_sha256"]["detector"]["sha256"] == sha256_file(ROOT / "assets/models/face_detection_yunet_2023mar.onnx"), "detector hash")

    expected_ids = ["png"] + [f"jpeg_q{q:02d}" for q in QUALITIES]
    conditions = manifest["conditions"]
    check([c["id"] for c in conditions] == expected_ids, "condition ids/order")
    check(len(conditions) == 9, "condition count")
    for cond in conditions:
        if cond["codec"] == "png":
            check(cond["quality"] is None and cond["params"] == {"codec": "png", "png_compression": 3}, f"PNG params {cond['id']}")
        else:
            q = int(cond["id"].split("q", 1)[1])
            check(cond["quality"] == q and cond["params"] == {"codec": "jpeg", "quality": q}, f"JPEG params {cond['id']}")

    plan, files_by_id, _needed, digest = prepare_plan(ROOT / "data" / "lfw_full.parquet")
    check(manifest["source"]["parquet_sha256"] == digest, "parquet digest")
    fresh_queries = build_queries(plan, files_by_id)
    queries = manifest["queries"]
    check(len(queries) == 610 and manifest["source"]["queries"] == 610, "query count")
    check(manifest["source"]["known"] == 306 and manifest["source"]["unknown"] == 304, "role counts in manifest")
    check([{k: q[k] for k in ("index", "identity", "role", "frame", "source")} for q in queries]
          == [{k: q[k] for k in ("index", "identity", "role", "frame", "source")} for q in fresh_queries], "query list")
    table = pq.read_table(ROOT / "data" / "lfw_full.parquet", columns=["filename", "image"])
    source_rows = dict(zip(table.column("filename").to_pylist(), table.column("image").to_pylist()))
    originals: list[np.ndarray] = []
    for q in queries:
        image = cv2.imdecode(np.frombuffer(source_rows[q["source"]]["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        check(image is not None and image.shape == (250, 250, 3) and image.dtype == np.uint8, f"source decode {q['source']}")
        originals.append(image)
        check(sha256_bytes(np.ascontiguousarray(image).tobytes()) == q["original_pixel_sha256"], f"original pixel sha {q['source']}")

    with (out / "payloads.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    check(len(rows) == 5490 and manifest["payload_rows"] == 5490, "payload row count")
    check(len({r["transaction_id"] for r in rows}) == 5490, "unique transaction ids")
    check(manifest["payloads_csv_sha256"] == sha256_file(out / "payloads.csv"), "payloads CSV hash")
    by_cond: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_cond[row["condition"]].append(row)
    check(list(by_cond) == expected_ids, "payload CSV condition order")
    check(manifest["relay"]["loopback_address"].startswith("127.0.0.1:"), "relay not loopback")
    check(manifest["relay"]["requests"] == 5490 and manifest["relay"]["all_ok"] is True, "relay summary")
    check(manifest["ble_model"]["mode"] == "2M_DLE251" and manifest["ble_model"]["ci_ms"] == 15.0
          and manifest["ble_model"]["cap"] == 6 and manifest["ble_model"]["loss_prob"] == 0.0
          and manifest["ble_model"]["n_frames"] == 1, "BLE frozen condition")
    ble_cache: dict[int, dict] = {}
    for cond in conditions:
        cid = cond["id"]
        group = by_cond[cid]
        check(len(group) == 610, f"{cid}: group size")
        check([int(r["query_index"]) for r in group] == list(range(610)), f"{cid}: query order")
        data = (out / cond["file"]).read_bytes()
        check(sha256_file(out / cond["file"]) == cond["file_sha256"], f"{cid}: pack hash")
        check(len(data) == cond["file_bytes"] and cond["file_bytes"] == cond["total_payload_bytes"], f"{cid}: pack bytes")
        offset = 0
        for qi, row in enumerate(group):
            q = queries[qi]
            check(row["identity"] == q["identity"] and row["role"] == q["role"] and row["frame"] == str(q["frame"])
                  and row["source"] == q["source"] and row["group"] == cond["group"]
                  and row["codec"] == cond["codec"]
                  and row["quality"] == ("" if cond["quality"] is None else str(cond["quality"])), f"{cid}/{qi}: row query fields")
            check(row["transaction_id"] == f"cr20261219:{cid}:{qi:03d}", f"{cid}/{qi}: transaction id")
            check(int(row["offset"]) == offset, f"{cid}/{qi}: contiguous offset")
            check(row["http_ok"] == "True" and row["http_status"] == "204" and row["received_equal"] == "True", f"{cid}/{qi}: HTTP flags")
            rtt = float(row["http_round_trip_ms"])
            check(math.isfinite(rtt) and rtt > 0, f"{cid}/{qi}: HTTP roundtrip")
            length = int(row["payload_bytes"])
            payload = data[offset:offset + length]
            offset += length
            check(len(payload) == length and sha256_bytes(payload) == row["payload_sha256"], f"{cid}/{qi}: slice sha")
            check(row["received_sha256"] == row["payload_sha256"], f"{cid}/{qi}: received mismatch")
            image = originals[qi]
            if cond["codec"] == "png":
                ok, encoded = cv2.imencode(".png", image, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
            else:
                ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(cond["quality"])])
            check(ok and encoded.tobytes() == payload, f"{cid}/{qi}: independent re-encode differs")
            decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            check(decoded is not None and decoded.shape == (250, 250, 3) and decoded.dtype == np.uint8, f"{cid}/{qi}: decode shape")
            if cond["codec"] == "png":
                check(np.array_equal(decoded, image), f"{cid}/{qi}: PNG not pixel exact")
            if length not in ble_cache:
                chunks = frame_chunks(length, 1, "2M_DLE251")
                got = simulate_transaction(chunks, "2M_DLE251", 15.0, 6, 0.0, None)
                ble_cache[length] = {"packets": len(chunks), **got}
            ble = ble_cache[length]
            checks = [
                (int(row["ble_packets"]) == ble["packets"], "packets"),
                (abs(float(row["ble_duration_us"]) - float(ble["duration_us"])) < 1e-6, "duration_us"),
                (abs(float(row["ble_active_us"]) - float(ble["active_us"])) < 1e-6, "active_us"),
                (int(row["ble_attempts"]) == int(ble["attempts"]), "attempts"),
                (int(row["ble_events"]) == int(ble["events"]), "events"),
            ]
            for ok_ble, label in checks:
                if not ok_ble:
                    issues.append(f"{cid}/{qi}: BLE {label}")
            passed += len(checks)
        check(offset == len(data), f"{cid}: pack fully covered")

    old_typical = ROOT / "outputs/hardware_a2_ble_20261218/typical_15ms_six_packets.csv"
    old_rows = {(int(r["payload_bytes"]), int(r["n_frames"]), r["mode"], float(r["ci_ms"]), int(r["cap"]), float(r["loss_prob"])): r
                for r in csv.DictReader(old_typical.open(newline="", encoding="utf-8"))}
    for payload_bytes in (50_000, 150_528):
        old = old_rows[(payload_bytes, 1, "2M_DLE251", 15.0, 6, 0.0)]
        got = ble_cache.get(payload_bytes)
        if got is None:
            chunks = frame_chunks(payload_bytes, 1, "2M_DLE251")
            got = {"packets": len(chunks), **simulate_transaction(chunks, "2M_DLE251", 15.0, 6, 0.0, None)}
        check(abs(got["duration_us"] / 1000.0 - float(old["mean_duration_ms"])) < 1e-6, f"old A2 anchor {payload_bytes}")

    audit = {
        "status": "PASS" if not issues else "FAIL", "checked_items": passed,
        "independent_issue_count": len(issues), "issues": issues[:50],
        "dataset_manifest_sha256": sha256_file(out / "dataset.json"),
        "payloads_checked": len(rows), "conditions_checked": len(conditions), "queries_checked": len(queries),
        "checks": ["prereg/code/model hashes", "query split", "condition grid", "offset/length/SHA",
                   "loopback receipt flags and sent/received hashes", "independent full re-encode",
                   "PNG pixel exactness and JPEG decodability", "BLE recomputation", "old A2 anchors"],
        "note": "HTTP was executed by compression_relay_data.py; this audit rechecks its persisted byte hashes and flags.",
    }
    (out / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: audit[k] for k in ("status", "checked_items", "independent_issue_count", "issues",
                                             "payloads_checked", "conditions_checked", "queries_checked")}, ensure_ascii=False))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
