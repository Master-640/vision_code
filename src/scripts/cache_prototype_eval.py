"""Evaluate the in-process prototype-gallery snapshot cache on existing embeddings."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import platform
import re
import shutil
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.engine import GlassIDEngine  # noqa: E402
from face_demo.image_io import imread  # noqa: E402
from face_demo.registry import FaceRegistry  # noqa: E402
from face_demo.resolver import ReliabilityCalibration, ReliabilityResolver  # noqa: E402

OUT = ROOT / "outputs" / "cache_prototype_20261218"
PREREG = ROOT / "docs" / "02_软件与算法" / "prereg_cache_20261218.md"
CALIBRATION = ROOT / "outputs" / "reliability" / "calibration.json"
SEED = 20261218
ROUNDS = 9
WARMUP = 30


class UncachedFaceRegistry(FaceRegistry):
    """The pre-cache all_embeddings() behaviour, used only as the paired baseline."""

    def all_embeddings(self) -> tuple[list[str], np.ndarray]:
        return self._read_embeddings()


def _normalise(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def _load_main():
    data = np.load(ROOT / "outputs" / "reliability" / "lfw480_embeddings.npz", allow_pickle=False)
    files = data["files"].tolist()
    embeddings = data["embeddings"]
    by_name = {name: i for i, name in enumerate(files)}
    rows = list(csv.DictReader(
        (ROOT / "outputs" / "quantization" / "per_query_fp32_test.csv").open(encoding="utf-8")
    ))
    assert len(rows) == 610
    assert sum(row["role"] == "known" for row in rows) == 306
    assert sum(row["role"] == "unknown" for row in rows) == 304
    known = sorted({row["identity"] for row in rows if row["role"] == "known"})
    assert len(known) == 153
    prototypes = []
    for identity in known:
        member_files = sorted(
            f for f in files if re.fullmatch(re.escape(identity) + r"_\d{4}\.jpg", f)
        )
        assert len(member_files) == 4, (identity, member_files)
        prototype = np.mean([embeddings[by_name[f]] for f in member_files[:2]], axis=0)
        prototypes.append(_normalise(prototype))
    queries = [embeddings[by_name[row["source"]]] for row in rows]
    return known, np.stack(prototypes).astype(np.float32), queries, rows


def _load_stress():
    data = np.load(ROOT / "outputs" / "expanded_lfw" / "lfw480_embeddings.npz", allow_pickle=False)
    files = data["files"].tolist()
    embeddings = data["embeddings"]
    by_identity: dict[str, list[int]] = {}
    for i, filename in enumerate(files):
        identity = re.sub(r"_\d{4}\.jpg$", "", filename)
        by_identity.setdefault(identity, []).append(i)
    identities = sorted(by_identity)
    assert len(identities) == 5749
    galleries = {}
    for n in (3, 1680, 5749):
        chosen = identities[:n]
        prototypes = []
        for identity in chosen:
            rows = sorted(by_identity[identity], key=lambda i: files[i])
            prototypes.append(_normalise(embeddings[rows[0]]))
        galleries[n] = (chosen, np.stack(prototypes).astype(np.float32))
    return galleries


def _write_gallery(path: Path, names: list[str], prototypes: np.ndarray) -> None:
    if path.exists():
        path.unlink()
    registry = FaceRegistry(path)
    registry.close()
    connection = sqlite3.connect(path)
    try:
        connection.executemany(
            "INSERT INTO identity_profiles(name,embedding,observations,updated_at) VALUES(?,?,?,?)",
            [(name, np.asarray(vector, dtype=np.float32).tobytes(), 1,
              "2026-12-18T04:00:00+00:00") for name, vector in zip(names, prototypes)],
        )
        connection.commit()
    finally:
        connection.close()


def _mlperf_quantiles(values_ms: list[float]) -> dict:
    return {
        "median": round(float(np.median(values_ms)), 4),
        "p95": round(float(np.percentile(values_ms, 95)), 4),
        "min": round(float(np.min(values_ms)), 4),
        "max": round(float(np.max(values_ms)), 4),
    }


def _gallery_bench(path: Path, names: list[str], prototypes: np.ndarray,
                   queries: list[np.ndarray], calibration: ReliabilityCalibration,
                   source_rows: list[dict]) -> tuple[dict, list[dict]]:
    cached = FaceRegistry(path)
    uncached = UncachedFaceRegistry(path)
    try:
        names_c, matrix_c = cached.all_embeddings()
        names_u, matrix_u = uncached.all_embeddings()
        assert names_c == names == names_u
        assert np.array_equal(matrix_c, matrix_u)
        assert not matrix_c.flags.writeable
        rc = ReliabilityResolver(cached, calibration)
        ru = ReliabilityResolver(uncached, calibration)

        exact_evidence = 0
        exact_decisions = 0
        for query in queries:
            ec, eu = rc.evidence([query]), ru.evidence([query])
            assert ec == eu, (ec, eu)
            exact_evidence += 1
            dc, du = rc.resolve([query], max_frames=1), ru.resolve([query], max_frames=1)
            assert dc == du, (dc, du)
            exact_decisions += 1

        legacy = None
        if len(names) == 153:
            top1_mismatch = 0
            max_diff = 0.0
            for query, row in zip(queries, source_rows):
                evidence = rc.evidence([query])
                top1_mismatch += evidence.identity != row["top1"]
                max_diff = max(
                    max_diff,
                    abs(evidence.similarity - float(row["score_top1"])),
                    abs(evidence.runner_up_similarity - float(row["score_top2"])),
                )
            assert max_diff < 1e-5
            legacy = {
                "legacy_csv": "outputs/quantization/per_query_fp32_test.csv",
                "queries": len(queries),
                "top1_mismatch": top1_mismatch,
                "max_abs_score_diff": max_diff,
            }

        for resolver in (rc, ru):
            for i in range(WARMUP):
                resolver.evidence([queries[i % len(queries)]])

        times = {"cached": np.empty((ROUNDS, len(queries)), dtype=np.int64),
                 "uncached": np.empty((ROUNDS, len(queries)), dtype=np.int64)}
        clock = time.perf_counter_ns
        gc.collect()
        gc.disable()
        try:
            for round_index in range(ROUNDS):
                order = np.random.default_rng(SEED + round_index).permutation(len(queries))
                for position, query_index in enumerate(order):
                    query = queries[int(query_index)]
                    first = "cached" if (position + round_index) % 2 == 0 else "uncached"
                    pairs = [(first, rc if first == "cached" else ru),
                             ("uncached" if first == "cached" else "cached",
                              ru if first == "cached" else rc)]
                    for method, resolver in pairs:
                        start = clock()
                        resolver.evidence([query])
                        times[method][round_index, int(query_index)] = clock() - start
        finally:
            gc.enable()

        summary = {"n_identities": len(names), "n_queries": len(queries)}
        per_query_medians = {}
        for method in ("uncached", "cached"):
            per_query = np.median(times[method], axis=0)
            per_query_medians[method] = per_query
            round_medians = np.median(times[method], axis=1) / 1e6
            summary[method] = {
                "median_of_query_medians_ms": round(float(np.median(per_query) / 1e6), 4),
                "p95_of_query_medians_ms": round(float(np.percentile(per_query, 95) / 1e6), 4),
                "round_median_range_ms": [
                    round(float(np.min(round_medians)), 4),
                    round(float(np.max(round_medians)), 4),
                ],
                **_mlperf_quantiles((times[method].reshape(-1) / 1e6).tolist()),
            }

        uncached_med = per_query_medians["uncached"]
        cached_med = per_query_medians["cached"]
        point_diff_ms = float((np.median(uncached_med) - np.median(cached_med)) / 1e6)
        rng = np.random.default_rng(SEED + 777)
        boot = np.empty(2000, dtype=np.float64)
        for i in range(len(boot)):
            draw = rng.integers(0, len(queries), len(queries))
            boot[i] = (np.median(uncached_med[draw]) - np.median(cached_med[draw])) / 1e6
        ci = np.percentile(boot, [2.5, 97.5])
        summary["paired_median_difference_ms"] = round(point_diff_ms, 4)
        summary["paired_median_difference_ci95_ms"] = [round(float(ci[0]), 4), round(float(ci[1]), 4)]
        summary["speedup"] = round(summary["uncached"]["median_of_query_medians_ms"] /
                                   summary["cached"]["median_of_query_medians_ms"], 3)
        summary["median_reduction_pct"] = round(
            100.0 * (summary["uncached"]["median_of_query_medians_ms"] -
                     summary["cached"]["median_of_query_medians_ms"]) /
            summary["uncached"]["median_of_query_medians_ms"], 2
        )
        summary["correctness"] = {
            "array_equal": True,
            "read_only_snapshot": True,
            "exact_evidence": exact_evidence,
            "exact_decisions": exact_decisions,
            "legacy": legacy,
        }
        snapshot_names, snapshot_matrix = cached._snapshot
        summary["memory"] = {
            "matrix_nbytes": int(snapshot_matrix.nbytes),
            "name_strings_nbytes": int(sum(sys.getsizeof(name) for name in snapshot_names)),
            "snapshot_tuple_nbytes": int(sys.getsizeof(snapshot_names)),
        }

        rows_out = []
        for i, (query, row) in enumerate(zip(queries, source_rows)):
            rows_out.append({
                "gallery_n": len(names), "query_index": i, "source": row["source"],
                "uncached_median_ms": float(per_query_medians["uncached"][i] / 1e6),
                "cached_median_ms": float(per_query_medians["cached"][i] / 1e6),
                "difference_ms": float((per_query_medians["uncached"][i] -
                                        per_query_medians["cached"][i]) / 1e6),
            })
        return summary, rows_out
    finally:
        cached.close()
        uncached.close()


def _run_full_pipeline(calibration: ReliabilityCalibration) -> dict:
    work = OUT / "tmp_pipeline"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    named_images = [
        ("obama.jpg", "Barack Obama"),
        ("biden.jpg", "Joe Biden"),
        ("lin-manuel-miranda.png", "Lin-Manuel Miranda"),
    ]
    query = imread(ROOT / "assets" / "images" / "obama2.jpg")
    assert query is not None

    def make_engine(path: Path, uncached: bool) -> GlassIDEngine:
        engine = GlassIDEngine(path)
        for filename, identity in named_images:
            image = imread(ROOT / "assets" / "images" / filename)
            assert image is not None and engine.enroll_image(identity, image)
        if uncached:
            old = engine.registry
            engine.registry = UncachedFaceRegistry(path)
            engine.resolver.registry = engine.registry
            old.close()
        return engine

    cached = make_engine(work / "cached.sqlite3", uncached=False)
    uncached = make_engine(work / "uncached.sqlite3", uncached=True)
    try:
        assert cached.observe(query) and uncached.observe(query)
        for name, engine in (("cached", cached), ("uncached", uncached)):
            decision = engine.identify(engine.observe(query), max_frames=1)
            assert (decision.state, decision.identity) == ("identified", "Barack Obama"), (name, decision)

        for _ in range(20):
            for engine in (cached, uncached):
                engine.identify(engine.observe(query), max_frames=1)
        times = {"cached": [], "uncached": []}
        clock = time.perf_counter_ns
        for round_index in range(6):
            order = [("cached", cached), ("uncached", uncached)]
            if round_index % 2:
                order.reverse()
            for name, engine in order:
                block = []
                for _ in range(100):
                    start = clock()
                    decision = engine.identify(engine.observe(query), max_frames=1)
                    block.append(clock() - start)
                times[name].extend(block)
        out = {"timed_segment": "in-memory BGR image -> observe -> identify(max_frames=1)",
               "calibration": str(CALIBRATION.relative_to(ROOT)),
               "enrolled_identities": 3, "n_frames_per_round": 100, "rounds": 6}
        for name in ("uncached", "cached"):
            arr = np.asarray(times[name], dtype=np.int64) / 1e6
            out[name] = _mlperf_quantiles(arr.tolist())
            round_medians = np.asarray(times[name]).reshape(6, 100)
            out[name]["round_median_range_ms"] = [
                round(float(np.min(np.median(round_medians, axis=1) / 1e6)), 4),
                round(float(np.max(np.median(round_medians, axis=1) / 1e6)), 4),
            ]
        out["difference_of_medians_ms"] = round(
            out["uncached"]["median"] - out["cached"]["median"], 4
        )
        out["median_reduction_pct"] = round(
            100.0 * (out["uncached"]["median"] - out["cached"]["median"]) /
            out["uncached"]["median"], 2
        )
        return out
    finally:
        cached.close()
        uncached.close()
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    started = time.perf_counter()
    rss_start = psutil.Process().memory_info().rss
    OUT.mkdir(parents=True, exist_ok=True)
    calibration = ReliabilityCalibration.from_file()
    known_153, gallery_153, queries, source_rows = _load_main()
    stress = _load_stress()
    galleries = {153: (known_153, gallery_153)}
    galleries.update(stress)
    work = OUT / "tmp_db"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    results = {
        "status": "running",
        "created": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "prereg": str(PREREG.relative_to(ROOT)),
        "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest(),
        "protocol": {"seed": SEED, "rounds": ROUNDS, "warmup": WARMUP,
                     "n_queries": len(queries)},
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "sqlite": sqlite3.sqlite_version,
        },
        "galleries": {},
    }
    all_rows = []
    try:
        for n in (3, 153, 1680, 5749):
            names, prototypes = galleries[n]
            db = work / f"gallery_{n}.sqlite3"
            _write_gallery(db, names, prototypes)
            print(f"benchmark gallery {n} ...", flush=True)
            summary, rows_out = _gallery_bench(db, names, prototypes, queries, calibration, source_rows)
            results["galleries"][str(n)] = summary
            all_rows.extend(rows_out)
            print("  uncached", summary["uncached"]["median_of_query_medians_ms"], "ms",
                  "cached", summary["cached"]["median_of_query_medians_ms"], "ms",
                  "CI", summary["paired_median_difference_ci95_ms"], flush=True)
        results["full_pipeline"] = _run_full_pipeline(calibration)
        results["process_rss_mib_start"] = round(rss_start / 1024 ** 2, 2)
        results["process_rss_mib"] = round(psutil.Process().memory_info().rss / 1024 ** 2, 2)
        results["wall_seconds_including_setup"] = round(time.perf_counter() - started, 2)
        results["status"] = "finished"
        results["finished"] = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
        (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        with (OUT / "per_query_medians.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
        print(json.dumps(results["galleries"]["153"], ensure_ascii=False, indent=2), flush=True)
        print("full pipeline", json.dumps(results["full_pipeline"], ensure_ascii=False, indent=2), flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
