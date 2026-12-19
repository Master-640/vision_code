from __future__ import annotations

import json
import sys
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.edge_http import serve  # noqa: E402
from face_demo.resolver import Decision  # noqa: E402


class _Registry:
    def __len__(self) -> int:
        return 3


class _FakeEngine:
    def __init__(self) -> None:
        self.registry = _Registry()
        self.has_face = True

    def observe(self, image: np.ndarray) -> list[object]:
        self.seen_shape = image.shape
        return [object()] if self.has_face else []

    def identify(self, observations: list[object], max_frames: int = 2) -> Decision:
        assert len(observations) == 1 and max_frames == 1
        return Decision("identified", "Alice", 0.93, 0.41, 1, "reliable_first_frame")


class EdgeHttpTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = _FakeEngine()
        self.server = serve(self.engine, port=0, quiet=True)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.image = cv2.imencode(".png", np.zeros((8, 8, 3), dtype=np.uint8))[1].tobytes()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def request(self, path: str, data: bytes | None = None, content_type: str | None = None):
        headers = {"Content-Type": content_type} if content_type else {}
        try:
            with urlopen(Request(self.base + path, data=data, headers=headers), timeout=5) as response:
                return int(response.status), json.loads(response.read())
        except HTTPError as error:
            return int(error.code), json.loads(error.read())

    def test_health_is_json_and_includes_runtime(self) -> None:
        status, body = self.request("/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["platform"], sys.platform)
        self.assertEqual(body["identities"], 3)

    def test_identify_returns_the_engine_decision(self) -> None:
        status, body = self.request("/identify", self.image, "image/png")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["faces"], 1)
        self.assertEqual(body["decision"], {
            "state": "identified", "identity": "Alice", "similarity": 0.93,
            "margin": 0.41, "frames_used": 1, "reason": "reliable_first_frame",
        })
        self.assertEqual(self.engine.seen_shape, (8, 8, 3))

    def test_no_face_and_bad_inputs_have_structured_errors(self) -> None:
        self.engine.has_face = False
        self.assertEqual(self.request("/identify", self.image, "image/png"),
                         (422, {"ok": False, "error": "no_face"}))
        self.assertEqual(self.request("/identify", b"not-an-image", "image/png"),
                         (400, {"ok": False, "error": "invalid_image"}))
        self.assertEqual(self.request("/identify", self.image, "application/json")[0], 415)
        self.assertEqual(self.request("/unknown")[0], 404)
        self.assertEqual(self.request("/identify", b"", "image/png")[0], 413)

    def test_non_loopback_binding_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            serve(self.engine, host="0.0.0.0", port=0)


if __name__ == "__main__":
    unittest.main()
