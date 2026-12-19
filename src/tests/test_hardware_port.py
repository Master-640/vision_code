from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo import hardware_port as port  # noqa: E402
from face_demo.engine import GlassIDEngine  # noqa: E402


def encoded_png(image: np.ndarray) -> bytes:
    return cv2.imencode(".png", image)[1].tobytes()


class HardwarePortTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="hardware_port_", dir=ROOT / ".test_tmp"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def manifest(self, rows: list[dict]) -> Path:
        path = self.tmp / "frames.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
        return path

    def test_frame_packet_validates_shape_dtype_and_metadata(self) -> None:
        image = np.zeros((6, 8, 3), dtype=np.uint8)
        frame = port.FramePacket(image, 2, 123456, "cam", exposure_us=1000.0, gain=2.0)
        self.assertEqual((frame.height, frame.width), (6, 8))
        self.assertEqual(frame.metadata(), {
            "sequence": 2, "timestamp_ns": 123456, "source_id": "cam",
            "width": 8, "height": 6, "exposure_us": 1000.0, "gain": 2.0,
        })
        with self.assertRaises(ValueError):
            port.FramePacket(np.zeros((6, 8), dtype=np.uint8), 0, 0, "cam")
        with self.assertRaises(ValueError):
            port.FramePacket(image.astype(np.float32), 0, 0, "cam")
        with self.assertRaises(ValueError):
            port.FramePacket(image, -1, 0, "cam")
        with self.assertRaises(ValueError):
            port.FramePacket(image, 0, 0, "cam", gain=0.0)

    def test_replay_camera_order_metadata_and_lifecycle(self) -> None:
        a = np.full((5, 7, 3), 17, dtype=np.uint8)
        b = np.full((5, 7, 3), 99, dtype=np.uint8)
        (self.tmp / "a.png").write_bytes(encoded_png(a))
        (self.tmp / "b.png").write_bytes(encoded_png(b))
        manifest = self.manifest([
            {"image": "a.png", "timestamp_ns": 10, "source_id": "cam-a", "exposure_us": 500.0},
            {"image": "b.png", "timestamp_ns": 20, "gain": 4.0},
        ])
        camera = port.ReplayCameraSource(manifest)
        with self.assertRaises(RuntimeError):
            camera.read()
        camera.start()
        first, second = camera.read(), camera.read()
        self.assertTrue(np.array_equal(first.image_bgr, a))
        self.assertEqual((first.sequence, first.timestamp_ns, first.source_id, first.exposure_us),
                         (0, 10, "cam-a", 500.0))
        self.assertTrue(np.array_equal(second.image_bgr, b))
        self.assertEqual((second.sequence, second.timestamp_ns, second.source_id, second.gain),
                         (1, 20, "b.png", 4.0))
        self.assertIsNone(camera.read())
        camera.close()
        with self.assertRaises(RuntimeError):
            camera.read()
        camera.start()
        self.assertEqual(camera.read().sequence, 0)
        camera.close()

    def test_replay_camera_rejects_nonmonotonic_sequence(self) -> None:
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        (self.tmp / "x.png").write_bytes(encoded_png(image))
        manifest = self.manifest([
            {"image": "x.png", "sequence": 2, "timestamp_ns": 10},
            {"image": "x.png", "sequence": 2, "timestamp_ns": 20},
        ])
        camera = port.ReplayCameraSource(manifest)
        with self.assertRaises(ValueError):
            camera.start()

    def test_opencv_camera_adapter_uses_device_frames(self) -> None:
        class FakeCapture:
            def __init__(self) -> None:
                self.frames = [np.full((4, 5, 3), 3, dtype=np.uint8), None]
                self.settings = []
                self.released = False

            def isOpened(self) -> bool:
                return True

            def set(self, prop: int, value: float) -> bool:
                self.settings.append((prop, value))
                return True

            def read(self):
                image = self.frames.pop(0)
                return image is not None, image

            def release(self) -> None:
                self.released = True

        fake = FakeCapture()
        with patch.object(port.cv2, "VideoCapture", return_value=fake) as constructor:
            camera = port.OpenCVCameraSource(device_index=2, width=640, height=480, fps=15.0)
            camera.start()
            constructor.assert_called_once_with(2)
            self.assertEqual([v for _, v in fake.settings], [640.0, 480.0, 15.0])
            frame = camera.read()
            self.assertEqual(frame.sequence, 0)
            self.assertEqual(frame.source_id, "camera:2")
            self.assertEqual(frame.image_bgr.shape, (4, 5, 3))
            self.assertIsNone(camera.read())
            camera.close()
            self.assertTrue(fake.released)

    def test_http_relay_round_trip_idempotency_and_error_receipt(self) -> None:
        seen: list[tuple[str, dict, bytes]] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["Content-Length"])
                seen.append((self.path, dict(self.headers), self.rfile.read(length)))
                self.send_response(204 if self.path == "/relay" else 503)
                self.end_headers()

            def log_message(self, format, *args):
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            receipt = port.HttpRelayPeer(base + "/relay", timeout_s=2.0).send("tx-001", b"hello")
            self.assertTrue(receipt.ok)
            self.assertEqual((receipt.status, receipt.bytes_sent, receipt.transaction_id), (204, 5, "tx-001"))
            self.assertEqual(len(seen), 1)
            path, headers, body = seen[0]
            self.assertEqual((path, body), ("/relay", b"hello"))
            self.assertEqual(headers["Idempotency-Key"], "tx-001")
            self.assertEqual(headers["Content-Type"], "application/octet-stream")
            failed = port.HttpRelayPeer(base + "/fail", timeout_s=2.0).send("tx-002", b"retry")
            self.assertFalse(failed.ok)
            self.assertEqual(failed.status, 503)
            self.assertEqual(failed.bytes_sent, 5)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_power_log_trapezoid_integration_and_validation(self) -> None:
        path = self.tmp / "power.csv"
        path.write_text("timestamp_ns,voltage_v,current_ma\n"
                        "0,3.0,1.0\n1000000000,3.0,1.0\n3000000000,4.0,2.0\n", encoding="utf-8")
        samples = port.CsvPowerLog(path).read()
        summary = port.integrate_power(samples)
        self.assertEqual(summary.sample_count, 3)
        self.assertAlmostEqual(summary.duration_s, 3.0, places=12)
        self.assertAlmostEqual(summary.energy_j, 0.014, places=12)
        self.assertAlmostEqual(summary.charge_mah, 4.0 / 3600.0, places=12)
        self.assertAlmostEqual(summary.peak_mw, 8.0, places=12)
        path.write_text("timestamp_ns,voltage_v,current_ma\n10,3.0,1.0\n5,3.0,1.0\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            port.CsvPowerLog(path).read()

    def test_engine_backend_injection_and_bridge_records(self) -> None:
        class FakeBackend:
            def __init__(self) -> None:
                self.detects = 0

            def detect(self, image_bgr: np.ndarray) -> list[dict]:
                self.detects += 1
                return [] if float(image_bgr.mean()) == 0.0 else [{"bbox": [0, 0, 4, 4]}]

            def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
                raise AssertionError("no aligned face is expected in this test")

        class DummyDecision:
            def as_dict(self) -> dict:
                return {"state": "abstain", "identity": None}

        class DummyEngine:
            def __init__(self) -> None:
                self.calls = 0

            def observe(self, image_bgr: np.ndarray) -> list[object]:
                self.calls += 1
                return [object()] if float(image_bgr.mean()) > 0 else []

            def identify(self, observations: list[object], max_frames: int = 2) -> DummyDecision:
                assert max_frames == 1
                return DummyDecision()

        backend = FakeBackend()
        engine = GlassIDEngine(self.tmp / "store.sqlite3", backend=backend)
        try:
            self.assertIs(engine.detector, backend)
            self.assertIs(engine.embedder, backend)
            self.assertEqual(engine.observe(np.zeros((8, 8, 3), dtype=np.uint8)), [])
            self.assertEqual(backend.detects, 1)
        finally:
            engine.close()
        with self.assertRaises(TypeError):
            GlassIDEngine(self.tmp / "bad.sqlite3", backend=object())

        white = np.full((4, 4, 3), 255, dtype=np.uint8)
        black = np.zeros((4, 4, 3), dtype=np.uint8)
        (self.tmp / "white.png").write_bytes(encoded_png(white))
        (self.tmp / "black.png").write_bytes(encoded_png(black))
        manifest = self.manifest([
            {"image": "white.png", "timestamp_ns": 100, "source_id": "testcam"},
            {"image": "black.png", "timestamp_ns": 200, "source_id": "testcam"},
        ])
        dummy = DummyEngine()
        relay = _RecordingRelay()
        bridge = port.HardwareBridge(dummy, port.ReplayCameraSource(manifest), relay)
        records = bridge.run()
        self.assertEqual(len(records), 2)
        self.assertEqual([r["faces"] for r in records], [1, 0])
        self.assertEqual(records[0]["decision"], {"state": "abstain", "identity": None})
        self.assertIsNone(records[1]["decision"])
        self.assertTrue(all(r["relay"]["ok"] for r in records))
        self.assertEqual(len(relay.calls), 2)
        self.assertEqual(dummy.calls, 2)


class _RecordingRelay:
    def __init__(self) -> None:
        self.calls: list[tuple[str, bytes]] = []

    def send(self, transaction_id: str, payload: bytes) -> port.RelayReceipt:
        self.calls.append((transaction_id, payload))
        return port.RelayReceipt(transaction_id, True, len(payload), 0.001, 204)


if __name__ == "__main__":
    unittest.main()
