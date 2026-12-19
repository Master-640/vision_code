from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from compression_relay_data import ble_cost  # noqa: E402
from compression_relay_eval import distribution  # noqa: E402
from face_demo import compression_relay as cr  # noqa: E402
from face_demo.hardware_port import HttpRelayPeer  # noqa: E402


class CompressionRelayTests(unittest.TestCase):
    @staticmethod
    def sample_image() -> np.ndarray:
        rng = np.random.default_rng(20261219)
        image = np.zeros((250, 250, 3), dtype=np.uint8)
        for y in range(250):
            for x in range(250):
                image[y, x] = ((x * 255) // 249, (y * 255) // 249, ((x + y) * 127) // 249)
        image = cv2.GaussianBlur(image, (9, 9), 0)
        noise = rng.normal(0.0, 2.0, image.shape).round().astype(np.int16)
        return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    def test_condition_grid_is_frozen(self) -> None:
        specs = cr.condition_specs()
        self.assertEqual([s["id"] for s in specs],
                         ["png", "jpeg_q95", "jpeg_q85", "jpeg_q70", "jpeg_q50",
                          "jpeg_q35", "jpeg_q20", "jpeg_q10", "jpeg_q05"])
        self.assertEqual(len(specs), 9)
        self.assertEqual(cr.JPEG_QUALITIES, (95, 85, 70, 50, 35, 20, 10, 5))
        self.assertEqual(specs[0]["params"], {"codec": "png", "png_compression": 3})
        self.assertEqual(specs[-1]["params"], {"codec": "jpeg", "quality": 5})

    def test_payload_encoding_roundtrip_determinism_and_budget(self) -> None:
        image = self.sample_image()
        png = cr.encode_payload(image, "png")
        self.assertTrue(np.array_equal(cr.decode_payload(png, "png"), image))
        self.assertEqual(cr.encode_payload(image, "png"), png)
        lengths = []
        for quality in cr.JPEG_QUALITIES:
            payload = cr.encode_payload(image, "jpeg", quality)
            decoded = cr.decode_payload(payload, "jpeg")
            self.assertEqual(decoded.shape, image.shape)
            self.assertEqual(decoded.dtype, np.uint8)
            self.assertEqual(cr.encode_payload(image, "jpeg", quality), payload)
            self.assertEqual(cr.sha256_bytes(payload), cr.sha256_bytes(payload))
            lengths.append(len(payload))
        self.assertEqual(lengths, sorted(lengths, reverse=True))
        self.assertLess(lengths[-1], lengths[0])

    def test_invalid_encoding_inputs_are_rejected(self) -> None:
        image = self.sample_image()
        with self.assertRaises(ValueError):
            cr.encode_payload(image[..., 0], "png")
        with self.assertRaises(ValueError):
            cr.encode_payload(image.astype(np.float32), "png")
        with self.assertRaises(ValueError):
            cr.encode_payload(image, "png", 3)
        for bad_quality in (0, 101, True, 30.0):
            with self.assertRaises(ValueError):
                cr.encode_payload(image, "jpeg", bad_quality)
        with self.assertRaises(ValueError):
            cr.encode_payload(image, "webp")
        with self.assertRaises(ValueError):
            cr.decode_payload(b"not an image", "jpeg")
        with self.assertRaises(ValueError):
            cr.decode_payload(b"not an image", "webp")

    def test_local_relay_receives_exact_bytes_and_rejects_duplicates(self) -> None:
        payload = b"jpeg bytes \x00\x01\xff"
        with cr.LocalRelayServer() as server:
            self.assertTrue(server.url.startswith("http://127.0.0.1:"))
            peer = HttpRelayPeer(server.url, timeout_s=2.0)
            first = peer.send("tx-001", payload)
            self.assertTrue(first.ok)
            self.assertEqual((first.status, first.bytes_sent), (204, len(payload)))
            captured = server.capture("tx-001")
            self.assertEqual(captured, {"payload_bytes": len(payload), "payload_sha256": cr.sha256_bytes(payload)})
            second = peer.send("tx-001", b"different")
            self.assertFalse(second.ok)
            self.assertEqual(second.status, 409)
            self.assertEqual(server.capture("tx-001"), captured)

    def test_ble_cost_matches_old_a2_anchors(self) -> None:
        small = ble_cost(50_000)
        large = ble_cost(150_528)
        self.assertEqual((small["ble_packets"], small["ble_events"], small["ble_attempts"]), (205, 35, 205))
        self.assertEqual((large["ble_packets"], large["ble_events"], large["ble_attempts"]), (617, 103, 617))
        self.assertAlmostEqual(small["ble_duration_us"], 511356.0, places=6)
        self.assertAlmostEqual(large["ble_duration_us"], 1536924.0, places=6)

    def test_distribution_summary(self) -> None:
        summary = distribution([1.0, 2.0, 3.0, 4.0], "x")
        self.assertEqual(summary["x_min"], 1.0)
        self.assertEqual(summary["x_max"], 4.0)
        self.assertEqual(summary["x_median"], 2.5)
        self.assertEqual(summary["x_mean"], 2.5)
        self.assertEqual(summary["x_sum"], 10.0)


if __name__ == "__main__":
    unittest.main()
