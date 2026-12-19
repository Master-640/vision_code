"""Generate the fixed cache trace and compare four bounded-cache policies.

This is a trace-driven policy study using anonymised, real 512-d prototypes and
a synthetic access sequence. It does not run face recognition or measure latency.
Run from the repository root: python src/scripts/low_frequency_cache_study.py
"""

from __future__ import annotations

from collections import Counter, OrderedDict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from face_demo.low_frequency_cache import LowFrequencyCache  # noqa: E402

OUT = ROOT / "outputs" / "low_frequency_cache_20261218"
PREREG = ROOT / "docs" / "02_软件与算法" / "prereg_low_frequency_cache_20261218.md"
SEED = 20261218
N_IDENTITIES = 48
N_RECURRING = 32
N_TRANSIENTS = 16
RECURRING_REQUESTS = 3000
CAPACITY = 8
WINDOW = 512
MIN_COUNT = 2
ZIPF_EXPONENT = 1.1
METHODS = ("none", "lru", "lfu", "low_frequency")
GROUPS = ("high", "mid", "low", "transient")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def group_of(index: int) -> str:
    if index < 8:
        return "high"
    if index < 24:
        return "mid"
    if index < N_RECURRING:
        return "low"
    return "transient"


def generate_trace(seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, N_RECURRING + 1, dtype=np.float64)
    weights = ranks ** (-ZIPF_EXPONENT)
    recurring = rng.choice(N_RECURRING, size=RECURRING_REQUESTS, p=weights / weights.sum()).tolist()
    transient_positions = sorted(rng.choice(len(recurring) + N_TRANSIENTS, N_TRANSIENTS, replace=False).tolist())
    transient_identities = rng.permutation(np.arange(N_RECURRING, N_IDENTITIES)).tolist()
    inserted = dict(zip(transient_positions, transient_identities))
    trace: list[int] = []
    recurring_cursor = 0
    for position in range(len(recurring) + N_TRANSIENTS):
        if position in inserted:
            trace.append(inserted[position])
        else:
            trace.append(recurring[recurring_cursor])
            recurring_cursor += 1
    assert len(trace) == RECURRING_REQUESTS + N_TRANSIENTS
    return trace


def load_prototypes() -> np.ndarray:
    """Rebuild 48 real G153 prototypes with the same recipe as the prior cache study."""
    data = np.load(ROOT / "outputs" / "reliability" / "lfw480_embeddings.npz", allow_pickle=False)
    files = data["files"].tolist()
    embeddings = data["embeddings"]
    by_name = {name: i for i, name in enumerate(files)}
    with (ROOT / "outputs" / "quantization" / "per_query_fp32_test.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 610
    known = sorted({row["identity"] for row in rows if row["role"] == "known"})
    assert len(known) == 153
    prototypes = []
    for identity in known[:N_IDENTITIES]:
        member_files = sorted(f for f in files if re.fullmatch(re.escape(identity) + r"_\d{4}\.jpg", f))
        assert len(member_files) == 4, (identity, member_files)
        prototype = np.mean([embeddings[by_name[f]] for f in member_files[:2]], axis=0)
        prototype = np.asarray(prototype, dtype=np.float32)
        prototypes.append(prototype / np.linalg.norm(prototype))
    matrix = np.stack(prototypes).astype(np.float32)
    assert matrix.shape == (N_IDENTITIES, 512)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5)
    return matrix


def identity_names() -> list[str]:
    return [f"id_{index + 1:02d}" for index in range(N_IDENTITIES)]


def write_primary_dataset(trace: list[int], matrix: np.ndarray) -> dict:
    dataset = OUT / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    names = identity_names()
    with (dataset / "requests.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["request_index", "identity_id", "frequency_group"])
        for i, key in enumerate(trace, start=1):
            writer.writerow([i, names[key], group_of(key)])
    np.savez_compressed(dataset / "prototypes.npz", identity_id=np.asarray(names),
                        prototypes=matrix.astype(np.float32, copy=False))
    observed = Counter(names[key] for key in trace)
    recurring_counts = {names[key]: observed[names[key]] for key in range(N_RECURRING)}
    metadata = {
        "dataset_id": "experience_cache_synthetic_v1",
        "seed": SEED,
        "n_identities": N_IDENTITIES,
        "n_requests": len(trace),
        "recurring_draws": RECURRING_REQUESTS,
        "transient_identities": N_TRANSIENTS,
        "zipf_exponent": ZIPF_EXPONENT,
        "generation": "32 recurring identities sampled iid; 16 one-off identities inserted once at random positions",
        "groups_by_identity_number": {"high": "id_01..id_08", "mid": "id_09..id_24",
                                      "low": "id_25..id_32", "transient": "id_33..id_48"},
        "observed_counts": dict(sorted(observed.items())),
        "prototype_source": "first 48 sorted G153 known identities; mean of first two embeddings, L2 normalized; names anonymised",
        "note": "Synthetic access sequence; prototypes are real frozen MobileFaceNet embeddings. Not real user activity.",
        "files": {"requests.csv": sha256_file(dataset / "requests.csv"),
                  "prototypes.npz": sha256_file(dataset / "prototypes.npz")},
    }
    (dataset / "dataset.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata


class _LRUCache:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.entries: OrderedDict = OrderedDict()

    def observe(self, key: str, value: np.ndarray):
        if key in self.entries:
            self.entries.move_to_end(key)
            return True, (), ()
        evicted = ()
        if len(self.entries) >= self.capacity:
            old, _ = self.entries.popitem(last=False)
            evicted = (old,)
        self.entries[key] = value
        return False, (key,), evicted


class _LFUCache:
    """Lifetime-frequency LFU; evict least count, oldest last-use on ties."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.counts: Counter = Counter()
        self.entries: dict[str, tuple[int, int]] = {}
        self.tick = 0

    def observe(self, key: str, value: np.ndarray):
        del value
        self.tick += 1
        self.counts[key] += 1
        if key in self.entries:
            self.entries[key] = (self.counts[key], self.tick)
            return True, (), ()
        if len(self.entries) < self.capacity:
            self.entries[key] = (self.counts[key], self.tick)
            return False, (key,), ()
        victim = min(self.entries, key=lambda k: (self.entries[k][0], self.entries[k][1]))
        if (self.counts[key], self.tick) <= self.entries[victim]:
            return False, (), ()
        del self.entries[victim]
        self.entries[key] = (self.counts[key], self.tick)
        return False, (key,), (victim,)


def simulate(trace: list[int], matrix: np.ndarray, method: str) -> list[dict]:
    names = identity_names()
    if method == "none":
        return [{"identity_id": names[k], "frequency_group": group_of(k), "hit": False,
                 "cache_size": 0, "admitted": "", "evicted": ""} for k in trace]
    if method == "lru":
        policy = _LRUCache(CAPACITY)
    elif method == "lfu":
        policy = _LFUCache(CAPACITY)
    elif method == "low_frequency":
        policy = LowFrequencyCache(CAPACITY, window=WINDOW, min_count=MIN_COUNT)
    else:
        raise ValueError(method)
    events = []
    for key in trace:
        event = policy.observe(names[key], matrix[key])
        if not isinstance(event, tuple):
            event = (event.hit, event.admitted, event.evicted)
        hit, admitted, evicted = event
        events.append({"identity_id": names[key], "frequency_group": group_of(key), "hit": bool(hit),
                       "cache_size": len(policy.entries) if method in ("lru", "lfu") else len(policy),
                       "admitted": ";".join(admitted), "evicted": ";".join(evicted)})
    return events


def summarise(events: list[dict]) -> dict:
    n = len(events)
    hits = sum(event["hit"] for event in events)
    by_group = {}
    for group in GROUPS:
        selected = [event for event in events if event["frequency_group"] == group]
        count = sum(event["hit"] for event in selected)
        by_group[group] = {"hits": count, "requests": len(selected), "hit_rate": count / len(selected)}
    return {"requests": n, "hits": hits, "hit_rate": hits / n, "by_group": by_group,
            "max_cache_size": max(event["cache_size"] for event in events)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    matrix = load_prototypes()
    trace = generate_trace(SEED)
    dataset_metadata = write_primary_dataset(trace, matrix)

    primary_events = {method: simulate(trace, matrix, method) for method in METHODS}
    summaries = {method: summarise(primary_events[method]) for method in METHODS}
    assert all(item["by_group"]["transient"]["requests"] == N_TRANSIENTS for item in summaries.values())
    assert all(item["max_cache_size"] <= CAPACITY for item in summaries.values())
    assert summaries["none"]["hits"] == 0
    for method in ("lru", "lfu", "low_frequency"):
        assert [event["hit"] for event in primary_events[method]] == [event["hit"] for event in simulate(trace, matrix, method)]

    fields = ["request_index", "identity_id", "frequency_group", "method", "hit", "cache_size", "admitted", "evicted"]
    with (OUT / "per_request.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for method in METHODS:
            for i, event in enumerate(primary_events[method], start=1):
                writer.writerow({"request_index": i, "method": method, "hit": int(event["hit"]),
                                 "identity_id": event["identity_id"], "frequency_group": event["frequency_group"],
                                 "cache_size": event["cache_size"], "admitted": event["admitted"],
                                 "evicted": event["evicted"]})

    replicates = []
    for offset in range(20):
        replay = trace if offset == 0 else generate_trace(SEED + offset)
        row = {"seed": SEED + offset, "methods": {}}
        for method in METHODS:
            summary = summarise(simulate(replay, matrix, method))
            row["methods"][method] = {"overall_hit_rate": summary["hit_rate"],
                                      "low_hit_rate": summary["by_group"]["low"]["hit_rate"]}
        replicates.append(row)
    with (OUT / "replicates.json").open("w", encoding="utf-8") as handle:
        json.dump(replicates, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    stability = {}
    for method in METHODS:
        stability[method] = {}
        for metric in ("overall_hit_rate", "low_hit_rate"):
            values = np.asarray([row["methods"][method][metric] for row in replicates], dtype=np.float64)
            stability[method][metric] = {"mean": float(values.mean()), "std": float(values.std()),
                                         "min": float(values.min()), "max": float(values.max())}

    low = {method: summaries[method]["by_group"]["low"]["hit_rate"] for method in METHODS}
    results = {
        "study": "experience-oriented low-frequency dynamic cache (trace-driven prototype)",
        "prereg_sha256": sha256_file(PREREG),
        "parameters": {"capacity": CAPACITY, "window": WINDOW, "min_count": MIN_COUNT,
                       "zipf_exponent": ZIPF_EXPONENT, "seed": SEED},
        "dataset": dataset_metadata,
        "metrics": summaries,
        "primary_low_group_hit_rate": low,
        "primary_differences": {"low_frequency_minus_lru": low["low_frequency"] - low["lru"],
                                "low_frequency_minus_lfu": low["low_frequency"] - low["lfu"]},
        "primary_direction_supported": bool(low["low_frequency"] > low["lru"] and low["low_frequency"] > low["lfu"]),
        "replicates": {"n_seeds": len(replicates), "summary": stability},
        "scope": "Synthetic identity-access trace with real frozen prototypes; hit counts only. No recognition execution, latency or human UX measurement.",
    }
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for method in METHODS:
        print(method, "overall", round(summaries[method]["hit_rate"], 4),
              "low", round(low[method], 4),
              "groups", {g: round(summaries[method]["by_group"][g]["hit_rate"], 4) for g in GROUPS})
    print("primary_direction_supported:", results["primary_direction_supported"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
