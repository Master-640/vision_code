"""Independently check the saved low-frequency cache study before reporting it."""

from __future__ import annotations

from collections import Counter, deque
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "low_frequency_cache_20261218"
PREREG = ROOT / "docs" / "02_软件与算法" / "prereg_low_frequency_cache_20261218.md"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    metadata = json.loads((OUT / "dataset" / "dataset.json").read_text(encoding="utf-8"))
    with (OUT / "per_request.csv").open(encoding="utf-8") as handle:
        per_request = list(csv.DictReader(handle))
    with (OUT / "dataset" / "requests.csv").open(encoding="utf-8") as handle:
        requests = list(csv.DictReader(handle))
    checks: list[tuple[str, bool]] = []

    def check(name: str, condition: bool) -> None:
        checks.append((name, bool(condition)))

    check("prereg hash matches frozen record", sha256_file(PREREG) == results["prereg_sha256"])
    check("requests hash matches metadata", sha256_file(OUT / "dataset" / "requests.csv") == metadata["files"]["requests.csv"])
    check("prototypes hash matches metadata", sha256_file(OUT / "dataset" / "prototypes.npz") == metadata["files"]["prototypes.npz"])
    data = np.load(OUT / "dataset" / "prototypes.npz", allow_pickle=False)
    matrix = data["prototypes"]
    names = data["identity_id"].tolist()
    check("prototype shape is 48 by 512 float32", matrix.shape == (48, 512) and matrix.dtype == np.float32)
    check("prototypes are unit normalised", bool(np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5)))
    check("48 anonymised identities and 3016 requests are present",
          len(requests) == 3016 and len({r["identity_id"] for r in requests}) == 48)
    observed = Counter(r["identity_id"] for r in requests)
    check("observed counts match metadata", dict(observed) == metadata["observed_counts"])
    check("16 transients occur exactly once", all(observed[f"id_{i:02d}"] == 1 for i in range(33, 49)))
    group_counts = Counter(r["frequency_group"] for r in requests)
    check("fixed group totals are 2152/663/185/16",
          group_counts == {"high": 2152, "mid": 663, "low": 185, "transient": 16})

    methods = ("none", "lru", "lfu", "low_frequency")
    check("per-request has four methods and all requests", len(per_request) == 4 * len(requests))
    for method in methods:
        rows = [row for row in per_request if row["method"] == method]
        check(f"{method}: 3016 ordered rows", len(rows) == len(requests) and
              all(int(row["request_index"]) == i for i, row in enumerate(rows, 1)))
        cached: set[str] = set()
        membership_ok = True
        for row in rows:
            evicted = {x for x in row["evicted"].split(";") if x}
            admitted = {x for x in row["admitted"].split(";") if x}
            if bool(int(row["hit"])) != (row["identity_id"] in cached):
                membership_ok = False
            if not evicted <= cached or admitted & cached or row["cache_size"] != str(len((cached - evicted) | admitted)):
                membership_ok = False
            cached = (cached - evicted) | admitted
        check(f"{method}: hits, admissions, evictions and sizes agree", membership_ok)
        for group in ("high", "mid", "low", "transient"):
            selected = [row for row in rows if row["frequency_group"] == group]
            stored = results["metrics"][method]["by_group"][group]
            check(f"{method}/{group}: count and hits match summary",
                  len(selected) == stored["requests"] and sum(int(row["hit"]) for row in rows if row["frequency_group"] == group) == stored["hits"])
        check(f"{method}: overall matches summary",
              sum(int(row["hit"]) for row in rows) == results["metrics"][method]["hits"])
        check(f"{method}: cache never exceeds capacity 8", all(int(row["cache_size"]) <= 8 for row in rows))

    # Recompute the new policy from raw requests without calling its implementation.
    history: deque[str] = deque()
    last_seen: dict[str, int] = {}
    entries: set[str] = set()
    expected_hits = []
    for tick, row in enumerate(requests, 1):
        key = row["identity_id"]
        expected_hits.append(key in entries)
        if len(history) == 512:
            old = history.popleft()
            if old not in history:
                last_seen.pop(old, None)
        history.append(key)
        last_seen[key] = tick
        counts = Counter(history)
        eligible = [k for k, count in counts.items() if count >= 2]
        eligible.sort(key=lambda k: (counts[k], -last_seen[k], k))
        desired = set(eligible[:8])
        entries &= desired
        if key in desired and key not in entries:
            entries.add(key)
    actual = [bool(int(row["hit"])) for row in per_request if row["method"] == "low_frequency"]
    check("independent low-frequency replay reproduces all 3016 hit bits", actual == expected_hits)

    check("primary direction is recorded as supported",
          results["primary_direction_supported"] is True and
          results["metrics"]["low_frequency"]["by_group"]["low"]["hit_rate"] > results["metrics"]["lfu"]["by_group"]["low"]["hit_rate"] and
          results["metrics"]["low_frequency"]["by_group"]["low"]["hit_rate"] > results["metrics"]["lru"]["by_group"]["low"]["hit_rate"])
    check("overall hit tradeoff is explicitly present",
          results["metrics"]["low_frequency"]["hit_rate"] < results["metrics"]["lru"]["hit_rate"] < results["metrics"]["lfu"]["hit_rate"])
    replicate_rows = json.loads((OUT / "replicates.json").read_text(encoding="utf-8"))
    check("20 replicates use declared consecutive seeds",
          len(replicate_rows) == 20 and [row["seed"] for row in replicate_rows] == list(range(20261218, 20261238)))
    for method in methods:
        for metric in ("overall_hit_rate", "low_hit_rate"):
            values = np.asarray([row["methods"][method][metric] for row in replicate_rows])
            recorded = results["replicates"]["summary"][method][metric]
            check(f"replicate aggregate {method}/{metric}",
                  np.isclose(values.mean(), recorded["mean"]) and np.isclose(values.std(), recorded["std"]) and
                  np.isclose(values.min(), recorded["min"]) and np.isclose(values.max(), recorded["max"]))

    report = {"checks_total": len(checks), "checks_passed": sum(passed for _, passed in checks),
              "all_passed": all(passed for _, passed in checks),
              "failed": [name for name, passed in checks if not passed]}
    (OUT / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
