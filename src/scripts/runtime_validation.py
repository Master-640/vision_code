"""Measure the GlassID PC pipeline latency and (optional) 24 h stability.

The timed path starts from an in-memory BGR image and ends at a resolver
decision. Camera capture, file I/O and the glasses hardware are out of scope;
the frozen protocol is docs/02_软件与算法/prereg_emergency_20261217.md.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
from ctypes import wintypes
import json
import os
import platform
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import psutil
import pyarrow

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.engine import GlassIDEngine, Observation  # noqa: E402
from face_demo.config import IMAGES_DIR  # noqa: E402
from face_demo.image_io import imread  # noqa: E402

WARMUP = 20
LATENCY_FRAMES = 500
ENROLL = (
    ("Barack Obama", "obama.jpg"),
    ("Joe Biden", "biden.jpg"),
    ("Lin-Manuel Miranda", "lin-manuel-miranda.png"),
)
QUERY = "obama2.jpg"
EXPECTED = "Barack Obama"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def percentiles(values: list[float]) -> dict:
    a = np.asarray(values, dtype=np.float64)
    if len(a) == 0:
        return {"n": 0}
    q = np.quantile(a, [0.5, 0.9, 0.95, 0.99])
    return {
        "n": int(len(a)),
        "mean_ms": float(a.mean()),
        "std_ms": float(a.std()),
        "min_ms": float(a.min()),
        "p50_ms": float(q[0]),
        "p90_ms": float(q[1]),
        "p95_ms": float(q[2]),
        "p99_ms": float(q[3]),
        "max_ms": float(a.max()),
        "sum_ms": float(a.sum()),
    }


def environment() -> dict:
    return {
        "timestamp": now_iso(),
        "platform": platform.platform(),
        "python": sys.version,
        "opencv": cv2.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "pyarrow": pyarrow.__version__,
        "psutil": psutil.__version__,
        "physical_cpus": psutil.cpu_count(logical=False),
        "logical_cpus": psutil.cpu_count(logical=True),
    }


def disable_windows_power_throttling() -> dict:
    """Opt this process out of EcoQoS so a detached benchmark is not E-core-only."""
    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, wintypes.INT,
                                              ctypes.c_void_p, wintypes.DWORD]
    kernel.SetProcessInformation.restype = wintypes.BOOL
    result = {}
    for mask in (0x1 | 0x4, 0x1):
        state = State(1, mask, 0)
        ok = bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4,
                                                 ctypes.byref(state), ctypes.sizeof(state)))
        result[f"mask_{mask}"] = {"ok": ok, "last_error": 0 if ok else ctypes.get_last_error()}
        if ok:
            break
    return result


def load_benchmark_image() -> np.ndarray:
    image = imread(IMAGES_DIR / QUERY)
    if image is None:
        raise FileNotFoundError(IMAGES_DIR / QUERY)
    return image


def one_frame(engine: GlassIDEngine, image: np.ndarray) -> tuple[list[Observation], object, float]:
    t0 = time.perf_counter_ns()
    observations = engine.observe(image)
    decision = engine.identify(observations, max_frames=1) if observations else None
    return observations, decision, (time.perf_counter_ns() - t0) / 1e6


def new_engine(out_dir: Path) -> GlassIDEngine:
    db = out_dir / "runtime_registry.sqlite3"
    if db.exists():
        db.unlink()
    engine = GlassIDEngine(db)
    for name, filename in ENROLL:
        image = imread(IMAGES_DIR / filename)
        if image is None or not engine.enroll_image(name, image):
            engine.close()
            raise RuntimeError(f"enrollment failed: {filename}")
    image = load_benchmark_image()
    for _ in range(WARMUP):
        observations, decision, _ = one_frame(engine, image)
        if not observations or decision is None:
            engine.close()
            raise RuntimeError("the preregistered query has no detectable face")
    return engine


def frame_outcome(decision) -> tuple[str, str, bool]:
    if decision is None:
        return "no_face", "", False
    outcome = (decision.state, decision.identity or "", decision.state == "identified" and decision.identity == EXPECTED)
    return outcome


def run_latency(out: Path, frames: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "result.json"
    if result_path.exists():
        raise FileExistsError(f"refusing to overwrite existing result: {result_path}")
    engine = new_engine(out)
    image = load_benchmark_image()
    rows: list[dict] = []
    started = now_iso()
    try:
        loop_start = time.perf_counter()
        for i in range(frames):
            _, decision, ms = one_frame(engine, image)
            state, identity, correct = frame_outcome(decision)
            rows.append({
                "frame": i, "latency_ms": f"{ms:.6f}", "state": state,
                "identity": identity, "correct": int(correct),
                "frames_used": decision.frames_used if decision else 0,
                "reason": decision.reason if decision else "no_face",
            })
        wall_s = time.perf_counter() - loop_start
    finally:
        engine.close()
    with (out / "latency_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    latencies = [float(r["latency_ms"]) for r in rows]
    stats = percentiles(latencies)
    stats["serial_fps_from_latency_sum"] = frames / (stats["sum_ms"] / 1000.0)
    stats["serial_fps_from_wall"] = frames / wall_s
    stats["serial_wall_s"] = wall_s
    result = {
        "status": "completed", "started": started, "finished": now_iso(),
        "protocol": {
            "warmup_frames": WARMUP, "timed_frames": frames, "query": QUERY,
            "enrolled": [n for n, _ in ENROLL], "expected": EXPECTED,
            "timed_segment": "in-memory BGR image -> observe -> identify(max_frames=1)",
            "excluded": ["camera capture", "file read", "JPEG decode", "display", "glasses link"],
        },
        "environment": environment(), "latency": stats,
        "outcomes": {
            "identified_correct": sum(r["correct"] for r in rows),
            "identified_wrong": sum(r["state"] == "identified" and not r["correct"] for r in rows),
            "abstain": sum(r["state"] == "abstain" for r in rows),
            "no_face": sum(r["state"] == "no_face" for r in rows),
        },
    }
    write_json(result_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def summarize_windows(rows: list[dict], planned_seconds: float, started: str, finished: str,
                      duration_seconds: float, scheduler: dict | None = None) -> dict:
    def nums(key: str) -> np.ndarray:
        return np.asarray([float(r[key]) for r in rows if r[key] != ""], dtype=np.float64)

    total_frames = sum(int(r["frames"]) for r in rows)
    lat_mean = sum(float(r["latency_mean_ms"]) * int(r["frames"]) for r in rows) / total_frames
    result = {
        "status": "completed",
        "started": started,
        "finished": finished,
        "planned_seconds": planned_seconds,
        "duration_seconds": duration_seconds,
        "windows": len(rows),
        "total_frames": total_frames,
        "mean_ms_weighted_by_frames": lat_mean,
        "window_p50_ms_median": float(np.median(nums("latency_p50_ms"))),
        "window_p95_ms_median": float(np.median(nums("latency_p95_ms"))),
        "worst_window_p95_ms": float(nums("latency_p95_ms").max()),
        "max_single_frame_ms": float(nums("latency_max_ms").max()),
        "outcomes": {
            "identified_correct": int(sum(int(r["identified_correct"]) for r in rows)),
            "identified_wrong": int(sum(int(r["identified_wrong"]) for r in rows)),
            "abstain": int(sum(int(r["abstain"]) for r in rows)),
            "no_face": int(sum(int(r["no_face"]) for r in rows)),
            "exceptions": int(sum(int(r["exceptions"]) for r in rows)),
        },
        "resources": {},
        "environment": environment(),
        "scheduler": scheduler,
    }
    for key in ("process_cpu_percent", "process_machine_cpu_percent", "system_cpu_percent",
                "rss_mb", "vms_mb", "process_memory_percent", "system_memory_percent"):
        a = nums(key)
        result["resources"][key] = {
            "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max()),
            "p95": float(np.quantile(a, 0.95)),
        }
    result["resources"]["windows_system_cpu_gt_50pct"] = int(sum(float(r["system_cpu_percent"]) > 50 for r in rows))
    result["resources"]["windows_process_machine_cpu_gt_50pct"] = int(
        sum(float(r["process_machine_cpu_percent"]) > 50 for r in rows))
    result["resources"]["windows_system_memory_gt_70pct"] = int(
        sum(float(r["system_memory_percent"]) > 70 for r in rows))
    return result


def run_soak(out: Path, duration_seconds: float, window_seconds: float) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if (out / "windows.csv").exists() or (out / "result.json").exists():
        raise FileExistsError(f"refusing to overwrite existing soak output: {out}")
    scheduler = None
    if os.name == "nt":
        throttle_opt_out = disable_windows_power_throttling()
        process = psutil.Process()
        before = process.nice()
        process.nice(psutil.HIGH_PRIORITY_CLASS)
        scheduler = {"priority_before": before, "priority_after": process.nice(),
                     "power_throttling_opt_out": throttle_opt_out,
                     "note": "raised from Normal to High and disabled EcoQoS so a detached benchmark is not E-core-only"}
    engine = new_engine(out)
    image = load_benchmark_image()
    proc = psutil.Process()
    logical = psutil.cpu_count(logical=True)
    started = now_iso()
    started_dt = datetime.now().astimezone()
    planned_end = (started_dt + timedelta(seconds=duration_seconds)).isoformat(timespec="seconds")
    fields = [
        "window", "started", "ended", "elapsed_s", "window_s", "frames",
        "identified_correct", "identified_wrong", "abstain", "no_face", "exceptions",
        "latency_mean_ms", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "latency_max_ms",
        "process_cpu_percent", "process_machine_cpu_percent", "system_cpu_percent",
        "rss_mb", "vms_mb", "process_memory_percent", "system_memory_percent",
    ]
    windows: list[dict] = []
    total_frames = 0
    windows_file = (out / "windows.csv").open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(windows_file, fieldnames=fields)
    writer.writeheader()
    windows_file.flush()
    # Prime the non-blocking CPU meters immediately before the measured period.
    proc.cpu_percent(None)
    psutil.cpu_percent(None)
    start = time.perf_counter()
    deadline = start + duration_seconds
    next_boundary = start + window_seconds
    window_start = start
    window_index = 0
    state = {"status": "running", "started": started, "started_epoch": time.time(),
             "planned_end": planned_end, "planned_seconds": duration_seconds,
             "window_seconds": window_seconds, "elapsed_seconds": 0.0, "windows_completed": 0}
    write_json(out / "status.json", state)

    def close_window(at: float) -> None:
        nonlocal window_start, window_index, total_frames
        elapsed = at - start
        window_time = at - window_start
        lat = percentiles(latency_ms)
        rss = proc.memory_info()
        proc_cpu = proc.cpu_percent(None)
        sys_cpu = psutil.cpu_percent(None)
        record = {
            "window": window_index,
            "started": datetime.fromtimestamp(time.time() - window_time).astimezone().isoformat(timespec="seconds"),
            "ended": now_iso(), "elapsed_s": f"{elapsed:.3f}", "window_s": f"{window_time:.3f}",
            "frames": len(latency_ms), "identified_correct": n_correct,
            "identified_wrong": n_wrong, "abstain": n_abstain, "no_face": n_no_face,
            "exceptions": n_exceptions,
            "latency_mean_ms": f"{lat.get('mean_ms', float('nan')):.4f}",
            "latency_p50_ms": f"{lat.get('p50_ms', float('nan')):.4f}",
            "latency_p95_ms": f"{lat.get('p95_ms', float('nan')):.4f}",
            "latency_p99_ms": f"{lat.get('p99_ms', float('nan')):.4f}",
            "latency_max_ms": f"{lat.get('max_ms', float('nan')):.4f}",
            "process_cpu_percent": f"{proc_cpu:.3f}",
            "process_machine_cpu_percent": f"{proc_cpu / logical:.3f}",
            "system_cpu_percent": f"{sys_cpu:.3f}", "rss_mb": f"{rss.rss / 1048576:.3f}",
            "vms_mb": f"{rss.vms / 1048576:.3f}",
            "process_memory_percent": f"{proc.memory_percent():.4f}",
            "system_memory_percent": f"{psutil.virtual_memory().percent:.3f}",
        }
        writer.writerow(record)
        windows_file.flush()
        os.fsync(windows_file.fileno())
        windows.append(record)
        total_frames += len(latency_ms)
        state.update({"elapsed_seconds": elapsed, "windows_completed": len(windows),
                      "total_frames": total_frames, "last_window": record})
        write_json(out / "status.json", state)
        print(f"window={window_index} elapsed={elapsed:.1f}s frames={len(latency_ms)} "
              f"p95={record['latency_p95_ms']}ms cpu={record['system_cpu_percent']}% "
              f"proc_machine={record['process_machine_cpu_percent']}% rss={record['rss_mb']}MB",
              flush=True)
        window_start = at
        window_index += 1

    latency_ms: list[float] = []
    n_correct = n_wrong = n_abstain = n_no_face = n_exceptions = 0
    exception_log = (out / "exceptions.log").open("w", encoding="utf-8")
    es_continue = 0x80000000
    es_system_required = 0x00000001
    previous_execution_state = None
    if os.name == "nt":
        previous_execution_state = ctypes.windll.kernel32.SetThreadExecutionState(
            es_continue | es_system_required)
    try:
        while True:
            now = time.perf_counter()
            if now >= deadline:
                break
            try:
                _, decision, ms = one_frame(engine, image)
                frame_state, _, correct = frame_outcome(decision)
                if frame_state == "identified":
                    if correct:
                        n_correct += 1
                    else:
                        n_wrong += 1
                elif frame_state == "abstain":
                    n_abstain += 1
                else:
                    n_no_face += 1
            except Exception as exc:
                n_exceptions += 1
                ms = (time.perf_counter() - now) * 1000.0
                exception_log.write(f"{now_iso()} {type(exc).__name__}: {exc}\n")
                exception_log.flush()
            latency_ms.append(ms)
            now = time.perf_counter()
            if now >= next_boundary:
                close_window(now)
                next_boundary = now + window_seconds
                latency_ms = []
                n_correct = n_wrong = n_abstain = n_no_face = n_exceptions = 0
        if latency_ms:
            close_window(time.perf_counter())
        finished = now_iso()
        actual_duration = time.perf_counter() - start
        result = summarize_windows(windows, duration_seconds, started, finished, actual_duration, scheduler)
        result["protocol"] = {
            "warmup_frames": WARMUP, "query": QUERY, "enrolled": [n for n, _ in ENROLL],
            "expected": EXPECTED, "window_seconds": window_seconds,
            "timed_segment": "in-memory BGR image -> observe -> identify(max_frames=1)",
            "excluded": ["camera capture", "file read", "JPEG decode", "display", "glasses link"],
            "cpu_note": "process_cpu_percent is psutil process % (100 = one logical CPU); "
                        "process_machine_cpu_percent divides it by logical CPU count; "
                        "system_cpu_percent is the host-wide non-blocking psutil reading.",
        }
        write_json(out / "result.json", result)
        state.update({"status": "completed", "finished": finished, "elapsed_seconds": actual_duration,
                      "total_frames": total_frames})
        write_json(out / "status.json", state)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return result
    finally:
        exception_log.close()
        if previous_execution_state:
            ctypes.windll.kernel32.SetThreadExecutionState(previous_execution_state)
        windows_file.close()
        engine.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    lat = sub.add_parser("latency")
    lat.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "runtime_validation" / "latency")
    lat.add_argument("--frames", type=int, default=LATENCY_FRAMES)
    soak = sub.add_parser("soak")
    soak.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "runtime_validation" / "soak")
    soak.add_argument("--duration-seconds", type=float, default=86400.0)
    soak.add_argument("--window-seconds", type=float, default=10.0)
    args = parser.parse_args()
    if args.mode == "latency":
        run_latency(args.out_dir, args.frames)
    else:
        run_soak(args.out_dir, args.duration_seconds, args.window_seconds)


if __name__ == "__main__":
    main()
