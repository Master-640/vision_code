"""Exercise the real GlassID chain through the pluggable hardware ports."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.config import DET_MODEL, EMB_MODEL, IMAGES_DIR, RELIABILITY_CALIBRATION  # noqa: E402
from face_demo.engine import GlassIDEngine  # noqa: E402
from face_demo.image_io import imread  # noqa: E402
from face_demo.hardware_port import (  # noqa: E402
    HardwareBridge,
    HttpRelayPeer,
    ReplayCameraSource,
)

PREREG = ROOT / "docs" / "03_硬件与仿真" / "prereg_hardware_port_arm64_20261219.md"
PREREG_SHA256 = "9cee3c9fdb059cc357e0fe8f757e9bdc3e08db77499f4ec450b9278a7f574159"
ENROLL = (("obama.jpg", "Barack Obama"), ("biden.jpg", "Joe Biden"),
          ("lin-manuel-miranda.png", "Lin-Manuel Miranda"))
QUERIES = ("obama2.jpg", "obama-240p.jpg", "alex-lacamoire.png")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--relay-url", default=None, help="optional HTTP peer implementing POST")
    args = parser.parse_args()
    if sha256_file(PREREG) != PREREG_SHA256:
        raise RuntimeError("preregistration hash changed; do not run")
    out = args.out_json.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    db = out.parent / "hardware_port_demo.sqlite3"
    if db.exists():
        db.unlink()
    started = time.perf_counter()

    manifest = out.parent / "frames.jsonl"
    rows = []
    for i, name in enumerate(QUERIES):
        relative = Path(os.path.relpath(IMAGES_DIR / name, out.parent)).as_posix()
        rows.append({"image": relative, "timestamp_ns": 1_000_000_000 + i * 33_000_000, "source_id": name})
    manifest.write_bytes(("\n".join(json.dumps(row) for row in rows) + "\n").encode("utf-8"))

    engine = GlassIDEngine(db)
    try:
        enrollments = []
        for image_name, label in ENROLL:
            enrolled = bool(engine.enroll_image(label, imread(IMAGES_DIR / image_name)))
            enrollments.append({"image": image_name, "label": label, "enrolled": enrolled})
        relay = HttpRelayPeer(args.relay_url) if args.relay_url else None
        records = HardwareBridge(engine, ReplayCameraSource(manifest), relay).run()
    finally:
        engine.close()

    os_release = {}
    if Path("/etc/os-release").exists():
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                os_release[key] = value.strip('"')
    source_files = ("src/face_demo/hardware_port.py", "src/face_demo/engine.py",
                    "src/face_demo/detector.py", "src/face_demo/embedder.py",
                    "src/scripts/hardware_port_smoke.py")
    result = {
        "schema": "glassid.hardware_port.smoke.v1",
        "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "elapsed_s": round(time.perf_counter() - started, 3),
        "prereg_sha256": PREREG_SHA256,
        "runtime": {
            "platform_machine": platform.machine(), "uname_machine": platform.uname().machine,
            "platform": platform.platform(), "sys_platform": sys.platform,
            "python": platform.python_version(), "python_executable": sys.executable,
            "numpy": np.__version__, "opencv": cv2.__version__, "onnxruntime": onnxruntime.__version__,
            "numpy_file": np.__file__, "opencv_file": cv2.__file__, "onnxruntime_file": onnxruntime.__file__,
            "os_release": os_release, "wsl_distro_name": os.environ.get("WSL_DISTRO_NAME"),
            "cpu_count": os.cpu_count(),
        },
        "code_sha256": {name: sha256_file(ROOT / name) for name in source_files},
        "inputs": {
            "models": {path.name: sha256_file(path) for path in (DET_MODEL, EMB_MODEL)},
            "calibration_sha256": sha256_file(RELIABILITY_CALIBRATION),
            "images": {name: sha256_file(IMAGES_DIR / name) for name in
                       [name for name, _ in ENROLL] + list(QUERIES)},
            "frames_manifest_sha256": sha256_file(manifest),
        },
        "enrollments": enrollments,
        "records": records,
        "checks": {
            "all_enrollments": all(row["enrolled"] for row in enrollments),
            "all_queries_have_one_face": all(row["faces"] == 1 and row["decision"] is not None for row in records),
        },
    }
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    brief = {"runtime": result["runtime"], "checks": result["checks"],
             "decisions": [row["decision"] for row in records]}
    print(json.dumps(brief, ensure_ascii=False))
    if not all(result["checks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
