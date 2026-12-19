"""Hardware integration ports for GlassID.

Adapters are ordinary Python objects with small duck-typed contracts.  The
repository ships replay/loopback adapters and thin UVC/HTTP adapters so real
devices can be attached without changing the recognition chain.
"""

from __future__ import annotations

import csv
import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import cv2
import numpy as np


@dataclass(frozen=True)
class FramePacket:
    """A BGR frame plus the timing metadata a hardware source must preserve."""

    image_bgr: np.ndarray
    sequence: int
    timestamp_ns: int
    source_id: str
    exposure_us: float | None = None
    gain: float | None = None

    def __post_init__(self) -> None:
        image = self.image_bgr
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image_bgr must be a uint8 HxWx3 BGR array")
        if image.shape[0] <= 0 or image.shape[1] <= 0:
            raise ValueError("image_bgr must be non-empty")
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        if isinstance(self.timestamp_ns, bool) or not isinstance(self.timestamp_ns, int) or self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer")
        if not isinstance(self.source_id, str) or not self.source_id:
            raise ValueError("source_id must be a non-empty string")
        for name, value in (("exposure_us", self.exposure_us), ("gain", self.gain)):
            if value is not None and (not math.isfinite(float(value)) or float(value) <= 0.0):
                raise ValueError(f"{name} must be positive and finite when supplied")

    @property
    def width(self) -> int:
        return int(self.image_bgr.shape[1])

    @property
    def height(self) -> int:
        return int(self.image_bgr.shape[0])

    def metadata(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence, "timestamp_ns": self.timestamp_ns, "source_id": self.source_id,
            "width": self.width, "height": self.height, "exposure_us": self.exposure_us, "gain": self.gain,
        }


@runtime_checkable
class CameraSource(Protocol):
    def start(self) -> None: ...
    def read(self) -> FramePacket | None: ...
    def close(self) -> None: ...


class ReplayCameraSource:
    """Read frames and capture metadata from a deterministic JSONL manifest."""

    backend_name = "replay-manifest"

    def __init__(self, manifest_path: Path | str) -> None:
        self.manifest_path = Path(manifest_path)
        self._frames: list[FramePacket] = []
        self._cursor = 0
        self._started = False

    def start(self) -> None:
        if self._started:
            raise RuntimeError("camera already started")
        frames: list[FramePacket] = []
        with self.manifest_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                if "image" not in item or "timestamp_ns" not in item:
                    raise ValueError(f"manifest line {line_number}: image and timestamp_ns are required")
                image_path = Path(item["image"])
                if not image_path.is_absolute():
                    image_path = self.manifest_path.parent / image_path
                image = cv2.imdecode(np.frombuffer(image_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"cannot decode image on manifest line {line_number}: {image_path}")
                frame = FramePacket(
                    image_bgr=image, sequence=int(item.get("sequence", len(frames))),
                    timestamp_ns=int(item["timestamp_ns"]), source_id=str(item.get("source_id", image_path.name)),
                    exposure_us=item.get("exposure_us"), gain=item.get("gain"),
                )
                if frames and (frame.sequence <= frames[-1].sequence or frame.timestamp_ns < frames[-1].timestamp_ns):
                    raise ValueError("frame sequence must strictly increase and timestamps must not go backwards")
                frames.append(frame)
        self._frames = frames
        self._cursor = 0
        self._started = True

    def read(self) -> FramePacket | None:
        if not self._started:
            raise RuntimeError("camera is not started")
        if self._cursor >= len(self._frames):
            return None
        frame = self._frames[self._cursor]
        self._cursor += 1
        return frame

    def close(self) -> None:
        self._frames = []
        self._cursor = 0
        self._started = False


class OpenCVCameraSource:
    """Thin adapter for a real UVC/camera device exposed through OpenCV.

    Exposure and gain units differ by backend, so those fields remain None;
    a vendor adapter must translate its calibrated metadata into FramePacket.
    """

    backend_name = "opencv-uvc"

    def __init__(self, device_index: int = 0, width: int | None = None,
                 height: int | None = None, fps: float | None = None,
                 source_id: str | None = None) -> None:
        if device_index < 0:
            raise ValueError("device_index must be non-negative")
        self.device_index = int(device_index)
        self.width = width
        self.height = height
        self.fps = fps
        self.source_id = source_id or f"camera:{device_index}"
        self._capture: Any | None = None
        self._sequence = 0

    def start(self) -> None:
        if self._capture is not None:
            raise RuntimeError("camera already started")
        capture = cv2.VideoCapture(self.device_index)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"cannot open camera device {self.device_index}")
        for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, self.width),
                            (cv2.CAP_PROP_FRAME_HEIGHT, self.height),
                            (cv2.CAP_PROP_FPS, self.fps)):
            if value is not None:
                capture.set(prop, float(value))
        self._capture = capture
        self._sequence = 0

    def read(self) -> FramePacket | None:
        if self._capture is None:
            raise RuntimeError("camera is not started")
        ok, image = self._capture.read()
        if not ok or image is None:
            return None
        frame = FramePacket(image_bgr=image, sequence=self._sequence, timestamp_ns=time.monotonic_ns(),
                            source_id=self.source_id)
        self._sequence += 1
        return frame

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


@runtime_checkable
class InferenceBackend(Protocol):
    """Vendor runtime object implementing the two perception calls."""

    def detect(self, image_bgr: np.ndarray) -> list[dict[str, Any]]: ...

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class RelayReceipt:
    transaction_id: str
    ok: bool
    bytes_sent: int
    round_trip_s: float
    status: int | None = None
    detail: str = ""


@runtime_checkable
class RelayPeer(Protocol):
    def send(self, transaction_id: str, payload: bytes) -> RelayReceipt: ...


class HttpRelayPeer:
    """One-shot HTTP byte relay with an idempotency key; no hidden retries."""

    backend_name = "http-relay"

    def __init__(self, endpoint: str, timeout_s: float = 5.0) -> None:
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError("endpoint must be an http(s) URL")
        if not math.isfinite(float(timeout_s)) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self.endpoint = endpoint
        self.timeout_s = float(timeout_s)

    def send(self, transaction_id: str, payload: bytes) -> RelayReceipt:
        if not isinstance(transaction_id, str) or not transaction_id:
            raise ValueError("transaction_id must be non-empty")
        if not isinstance(payload, (bytes, bytearray)):
            raise TypeError("payload must be bytes")
        payload = bytes(payload)
        request = urllib.request.Request(
            self.endpoint, data=payload, method="POST",
            headers={"Content-Type": "application/octet-stream", "Idempotency-Key": transaction_id},
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                status = int(response.status)
                response.read(256)
            elapsed = time.perf_counter() - started
            return RelayReceipt(transaction_id, 200 <= status < 300, len(payload), elapsed, status)
        except urllib.error.HTTPError as exc:
            elapsed = time.perf_counter() - started
            return RelayReceipt(transaction_id, False, len(payload), elapsed, int(exc.code),
                                f"HTTP {exc.code}")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            elapsed = time.perf_counter() - started
            return RelayReceipt(transaction_id, False, len(payload), elapsed, None, type(exc).__name__)


@dataclass(frozen=True)
class PowerSample:
    timestamp_ns: int
    voltage_v: float
    current_ma: float

    def __post_init__(self) -> None:
        if isinstance(self.timestamp_ns, bool) or not isinstance(self.timestamp_ns, int) or self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer")
        if not math.isfinite(float(self.voltage_v)) or float(self.voltage_v) <= 0.0:
            raise ValueError("voltage_v must be positive and finite")
        if not math.isfinite(float(self.current_ma)) or float(self.current_ma) < 0.0:
            raise ValueError("current_ma must be non-negative and finite")


@dataclass(frozen=True)
class PowerSummary:
    sample_count: int
    duration_s: float
    energy_j: float
    charge_mah: float
    peak_mw: float


@runtime_checkable
class PowerLog(Protocol):
    def read(self) -> Sequence[PowerSample]: ...


def integrate_power(samples: Sequence[PowerSample]) -> PowerSummary:
    """Trapezoidal integration of instrument samples (mW*s -> J, mA*s -> mAh)."""
    if len(samples) < 2:
        raise ValueError("at least two power samples are required")
    for previous, current in zip(samples, samples[1:]):
        if current.timestamp_ns <= previous.timestamp_ns:
            raise ValueError("power timestamps must strictly increase")
    durations_s = [(current.timestamp_ns - previous.timestamp_ns) / 1e9
                   for previous, current in zip(samples, samples[1:])]
    powers_mw = [sample.voltage_v * sample.current_ma for sample in samples]
    energy_mj = sum(0.5 * (a + b) * dt for a, b, dt in zip(powers_mw, powers_mw[1:], durations_s))
    charge_ma_s = sum(0.5 * (a.current_ma + b.current_ma) * dt
                      for a, b, dt in zip(samples, samples[1:], durations_s))
    return PowerSummary(len(samples), (samples[-1].timestamp_ns - samples[0].timestamp_ns) / 1e9,
                        energy_mj / 1000.0, charge_ma_s / 3600.0, max(powers_mw))


class CsvPowerLog:
    """PowerLog over columns timestamp_ns,voltage_v,current_ma."""

    columns = ("timestamp_ns", "voltage_v", "current_ma")

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def read(self) -> list[PowerSample]:
        with self.path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or any(name not in reader.fieldnames for name in self.columns):
                raise ValueError("power CSV needs timestamp_ns,voltage_v,current_ma columns")
            samples = [PowerSample(int(row["timestamp_ns"]), float(row["voltage_v"]),
                                   float(row["current_ma"])) for row in reader]
        integrate_power(samples)
        return samples


class HardwareBridge:
    """Drive the real engine from a camera source and optionally relay each frame."""

    def __init__(self, engine: Any, camera: CameraSource, relay: RelayPeer | None = None) -> None:
        self.engine = engine
        self.camera = camera
        self.relay = relay

    def run(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        self.camera.start()
        try:
            while True:
                frame = self.camera.read()
                if frame is None:
                    break
                observations = self.engine.observe(frame.image_bgr)
                decision = self.engine.identify(observations, max_frames=1).as_dict() if observations else None
                record: dict[str, Any] = {"frame": frame.metadata(), "faces": len(observations), "decision": decision}
                if self.relay is not None:
                    ok, encoded = cv2.imencode(".jpg", frame.image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    if not ok:
                        raise RuntimeError("cannot encode relay payload")
                    receipt = self.relay.send(
                        f"{frame.source_id}:{frame.sequence}:{frame.timestamp_ns}", encoded.tobytes())
                    record["relay"] = asdict(receipt)
                records.append(record)
        finally:
            self.camera.close()
        return records
