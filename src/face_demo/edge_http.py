"""Minimal loopback HTTP entry point for the Linux-side GlassID simulation.

The service accepts raw image bytes and returns the existing reliability-aware
Decision. It is deliberately small: one request at a time, no authentication,
no file paths and loopback binding only. It is a local prototype, not a
production or smart-glasses service.
"""

from __future__ import annotations

import json
import platform
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import cv2
import numpy as np

from .engine import GlassIDEngine

MAX_IMAGE_BYTES = 8 * 1024 * 1024
ALLOWED_HOSTS = ("127.0.0.1", "localhost")


class EdgeApplication:
    """Small transport-independent face API around an already loaded engine."""

    def __init__(self, engine: GlassIDEngine) -> None:
        self.engine = engine

    def health(self) -> tuple[int, dict[str, Any]]:
        return 200, {
            "ok": True,
            "status": "ok",
            "service": "GlassID Linux edge simulation",
            "platform": sys.platform,
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "identities": len(self.engine.registry),
        }

    def identify(self, image_bytes: bytes) -> tuple[int, dict[str, Any]]:
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return 400, {"ok": False, "error": "invalid_image"}
        observations = self.engine.observe(image)
        if not observations:
            return 422, {"ok": False, "error": "no_face"}
        decision = self.engine.identify(observations, max_frames=1)
        return 200, {"ok": True, "faces": len(observations), "decision": decision.as_dict()}


def make_handler(application: EdgeApplication, quiet: bool = False):
    class Handler(BaseHTTPRequestHandler):
        server_version = "GlassIDEdge/0.1"

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802 - stdlib handler naming
            if self.path != "/health":
                self._send(404, {"ok": False, "error": "not_found"})
                return
            self._send(*application.health())

        def do_POST(self) -> None:  # noqa: N802 - stdlib handler naming
            if self.path != "/identify":
                self._send(404, {"ok": False, "error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                length = -1
            if length <= 0 or length > MAX_IMAGE_BYTES:
                self._send(413, {"ok": False, "error": "invalid_or_oversized_body"})
                return
            body = self.rfile.read(length)
            if len(body) != length:
                self._send(400, {"ok": False, "error": "incomplete_body"})
                return
            content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type not in ("image/jpeg", "image/png"):
                self._send(415, {"ok": False, "error": "expected_image_jpeg_or_png"})
                return
            try:
                status, payload = application.identify(body)
            except Exception as exc:  # Keep the daemon alive; details stay in its stderr.
                self.log_error("identify failed: %s", type(exc).__name__)
                self._send(500, {"ok": False, "error": "internal_error"})
                return
            self._send(status, payload)

        def log_message(self, format: str, *args: Any) -> None:
            if not quiet:
                super().log_message(format, *args)

    return Handler


def serve(engine: GlassIDEngine, host: str = "127.0.0.1", port: int = 8765, quiet: bool = False) -> HTTPServer:
    if host not in ALLOWED_HOSTS:
        raise ValueError("the unauthenticated prototype only binds to loopback")
    return HTTPServer((host, port), make_handler(EdgeApplication(engine), quiet=quiet))
