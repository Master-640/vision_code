"""Smoke-test the real GlassID engine through the loopback HTTP edge entry.

Enrols three public example identities in a fresh temporary SQLite store, then
calls GET /health and POST /identify with raw image bytes. Writes the runtime
facts and every response to a JSON artifact; it is not a population benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import onnxruntime

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.config import IMAGES_DIR  # noqa: E402
from face_demo.edge_http import serve  # noqa: E402
from face_demo.engine import GlassIDEngine  # noqa: E402
from face_demo.image_io import imread  # noqa: E402


def call(url: str, data: bytes | None = None, content_type: str | None = None) -> tuple[int, dict, float]:
    headers = {"Content-Type": content_type} if content_type else {}
    request = Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    start = time.perf_counter()
    try:
        with urlopen(request, timeout=60) as response:
            status, raw = int(response.status), response.read()
    except HTTPError as error:
        status, raw = int(error.code), error.read()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return status, json.loads(raw.decode("utf-8")), round(elapsed_ms, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "linux_wsl_sim_20261218" / "smoke")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    db = out / "linux_demo.sqlite3"
    if db.exists():
        db.unlink()

    engine = GlassIDEngine(db)
    try:
        enrollments = []
        for image_name, label in (("obama.jpg", "Barack Obama"), ("biden.jpg", "Joe Biden"),
                                  ("lin-manuel-miranda.png", "Lin-Manuel Miranda")):
            ok = engine.enroll_image(label, imread(IMAGES_DIR / image_name))
            if not ok:
                raise RuntimeError(f"enrollment failed for {image_name}")
            enrollments.append({"image": image_name, "label": label, "enrolled": ok})

        server = serve(engine, port=0, quiet=True)
        base = f"http://127.0.0.1:{server.server_address[1]}"
        outcome: dict = {}
        client_error: list[BaseException] = []

        def client_calls() -> None:
            try:
                health_status, health_body, health_ms = call(base + "/health")
                requests = []
                for image_name in ("obama2.jpg", "obama-240p.jpg", "alex-lacamoire.png"):
                    raw = (IMAGES_DIR / image_name).read_bytes()
                    suffix = Path(image_name).suffix.lower()
                    content_type = "image/png" if suffix == ".png" else "image/jpeg"
                    status, body, elapsed_ms = call(base + "/identify", raw, content_type)
                    requests.append({"image": image_name, "sha256": hashlib.sha256(raw).hexdigest(),
                                     "content_type": content_type, "http_status": status,
                                     "roundtrip_ms": elapsed_ms, "body": body})
                negative_status, negative_body, negative_ms = call(base + "/not-found")
                outcome.update(health=(health_status, health_body, health_ms), requests=requests,
                               negative=(negative_status, negative_body, negative_ms))
            except BaseException as exc:
                client_error.append(exc)
            finally:
                server.shutdown()

        thread = threading.Thread(target=client_calls)
        thread.start()
        try:
            server.serve_forever(poll_interval=0.05)
        finally:
            server.server_close()
            thread.join(timeout=10)
        if client_error:
            raise client_error[0]
        health_status, health_body, health_ms = outcome["health"]
        requests = outcome["requests"]
        negative_status, negative_body, negative_ms = outcome["negative"]
    finally:
        engine.close()

    os_release = {}
    if Path("/etc/os-release").exists():
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                os_release[key] = value.strip('"')
    result = {
        "kind": "GlassID Linux-side loopback HTTP smoke (not a population benchmark)",
        "runtime": {"sys_platform": sys.platform, "platform": platform.platform(),
                    "python": platform.python_version(), "kernel": platform.release(),
                    "executable": sys.executable, "os_release": os_release,
                    "wsl_distro_name": os.environ.get("WSL_DISTRO_NAME"),
                    "wsl_interop": bool(os.environ.get("WSL_INTEROP"))},
        "versions": {"numpy": np.__version__, "opencv": cv2.__version__,
                     "onnxruntime": onnxruntime.__version__},
        "enrollments": enrollments,
        "health": {"http_status": health_status, "elapsed_ms": health_ms, "body": health_body},
        "requests": requests,
        "negative_route": {"http_status": negative_status, "elapsed_ms": negative_ms, "body": negative_body},
        "all_checks_passed": bool(health_status == 200 and health_body.get("ok") and
                                   all(row["http_status"] == 200 and row["body"].get("ok") for row in requests) and
                                   negative_status == 404 and not negative_body.get("ok")),
    }
    (out / "smoke_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"runtime": result["runtime"], "all_checks_passed": result["all_checks_passed"],
                      "requests": [{"image": row["image"], "http_status": row["http_status"],
                                    "decision": row["body"].get("decision", row["body"])} for row in requests]},
                     ensure_ascii=False))
    if not result["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
