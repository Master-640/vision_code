"""Image-payload compression and byte-exact local relay for the joint simulation."""

from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2
import numpy as np

JPEG_QUALITIES = (95, 85, 70, 50, 35, 20, 10, 5)
PNG_COMPRESSION = 3


def condition_specs() -> list[dict[str, Any]]:
    """Frozen payload conditions: one lossless anchor followed by JPEG qualities."""
    specs = [{"id": "png", "group": "lossless", "codec": "png", "quality": None,
              "params": {"codec": "png", "png_compression": PNG_COMPRESSION}}]
    specs += [{"id": f"jpeg_q{quality:02d}", "group": "jpeg", "codec": "jpeg", "quality": quality,
               "params": {"codec": "jpeg", "quality": quality}} for quality in JPEG_QUALITIES]
    return specs


def _check_image(image_bgr: np.ndarray) -> None:
    if (not isinstance(image_bgr, np.ndarray) or image_bgr.dtype != np.uint8
            or image_bgr.ndim != 3 or image_bgr.shape[2] != 3
            or image_bgr.shape[0] <= 0 or image_bgr.shape[1] <= 0):
        raise ValueError("image_bgr must be a non-empty uint8 HxWx3 BGR array")


def encode_payload(image_bgr: np.ndarray, codec: str, quality: int | None = None) -> bytes:
    """Encode one BGR image with the frozen PNG/JPEG settings and return actual bytes."""
    _check_image(image_bgr)
    if codec == "png":
        if quality is not None:
            raise ValueError("PNG quality must be None")
        extension = ".png"
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), PNG_COMPRESSION]
    elif codec == "jpeg":
        if isinstance(quality, bool) or not isinstance(quality, int) or not 1 <= quality <= 100:
            raise ValueError("JPEG quality must be an integer in [1, 100]")
        extension = ".jpg"
        params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    else:
        raise ValueError(f"unknown codec: {codec}")
    ok, encoded = cv2.imencode(extension, image_bgr, params)
    if not ok:
        raise RuntimeError(f"cv2.imencode failed for {codec}")
    payload = encoded.tobytes()
    if not payload:
        raise RuntimeError("encoder returned an empty payload")
    return payload


def decode_payload(payload: bytes, codec: str) -> np.ndarray:
    """Decode the exact bytes received from the relay."""
    if codec not in {"png", "jpeg"}:
        raise ValueError(f"unknown codec: {codec}")
    if not isinstance(payload, (bytes, bytearray)) or not payload:
        raise ValueError("payload must be non-empty bytes")
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("relay payload did not decode to a uint8 HxWx3 BGR image")
    return image


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class _CaptureHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _RelayHandler)
        self.captures: dict[str, dict[str, Any]] = {}


class _RelayHandler(BaseHTTPRequestHandler):
    server: _CaptureHTTPServer

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self.path != "/relay":
            self.send_error(404)
            return
        raw_length = self.headers.get("Content-Length")
        transaction_id = self.headers.get("Idempotency-Key")
        if raw_length is None or transaction_id is None:
            self.send_error(400)
            return
        try:
            length = int(raw_length)
        except ValueError:
            self.send_error(400)
            return
        if length < 0:
            self.send_error(400)
            return
        payload = self.rfile.read(length)
        if len(payload) != length:
            self.send_error(400)
            return
        if transaction_id in self.server.captures:
            self.send_response(409)
            self.end_headers()
            return
        self.server.captures[transaction_id] = {
            "payload_bytes": len(payload), "payload_sha256": sha256_bytes(payload),
        }
        self.send_response(204)
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        return


class LocalRelayServer:
    """Loopback-only HTTP receiver that records received-byte length and SHA-256."""

    def __init__(self) -> None:
        self._server = _CaptureHTTPServer()
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/relay"

    @property
    def address(self) -> str:
        host, port = self._server.server_address[:2]
        return f"{host}:{port}"

    def capture(self, transaction_id: str) -> dict[str, Any] | None:
        value = self._server.captures.get(transaction_id)
        return None if value is None else dict(value)

    def __enter__(self) -> "LocalRelayServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            raise RuntimeError("local relay server did not stop")
