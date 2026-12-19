from __future__ import annotations

import socket
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "scripts"))


class QuantizationHelperTests(unittest.TestCase):
    def test_threshold_respects_calibration_far_and_maximises_correct(self) -> None:
        import quantization_eval as quant

        rows = []
        for i in range(10):
            rows.append({"role": "known", "score_top1": 0.50 + i * 0.02, "top1_correct": True})
        for i in range(20):
            rows.append({"role": "known", "score_top1": 0.10, "top1_correct": True})
        for i in range(100):
            rows.append({"role": "unknown", "score_top1": 0.55 if i < 4 else 0.10, "top1_correct": False})
        result = quant.choose_tau(rows, alpha=0.05)
        self.assertLessEqual(result["calibration_far"], 0.05)
        self.assertEqual(result["tau"], 0.50)
        self.assertEqual(result["known_correct_accept"], 10)
        self.assertEqual(result["unknown_accept"], 4)


class MtlsFrameTests(unittest.TestCase):
    def test_length_prefixed_frames_preserve_payload(self) -> None:
        import mtls_experiment as mtls

        left, right = socket.socketpair()
        self.addCleanup(left.close)
        self.addCleanup(right.close)
        payload = bytes(range(256)) * 10
        mtls.send_frame(left, payload)
        self.assertEqual(mtls.recv_frame(right), payload)

    def test_frame_rejects_oversize_payload(self) -> None:
        import mtls_experiment as mtls

        left, right = socket.socketpair()
        self.addCleanup(left.close)
        self.addCleanup(right.close)
        with self.assertRaises(ValueError):
            mtls.send_frame(left, b"x" * (mtls.MAX_FRAME + 1))


if __name__ == "__main__":
    unittest.main()
