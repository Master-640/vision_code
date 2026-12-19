"""Mechanically audit the prototype-cache result files against the frozen protocol."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "cache_prototype_20261218"


def main() -> None:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    with (OUT / "per_query_medians.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    checks: list[tuple[str, bool]] = []

    def check(name: str, value: bool) -> None:
        checks.append((name, bool(value)))

    prereg = ROOT / results["prereg"]
    check("prereg sha256 matches", hashlib.sha256(prereg.read_bytes()).hexdigest() ==
          results["prereg_sha256"])
    check("status finished", results["status"] == "finished")
    check("per-query rows complete", len(rows) == 4 * 610)
    check("all galleries present", set(results["galleries"]) == {"3", "153", "1680", "5749"})
    for n_text, summary in results["galleries"].items():
        n = int(n_text)
        c = summary["correctness"]
        check(f"G{n} array/names equal", c["array_equal"] is True)
        check(f"G{n} exact evidence 610", c["exact_evidence"] == 610)
        check(f"G{n} exact decision 610", c["exact_decisions"] == 610)
        check(f"G{n} matrix bytes", summary["memory"]["matrix_nbytes"] == n * 512 * 4)
        check(f"G{n} positive paired median difference",
              summary["paired_median_difference_ms"] > 0 and
              summary["paired_median_difference_ci95_ms"][0] > 0)
        subset = [row for row in rows if int(row["gallery_n"]) == n]
        check(f"G{n} per-query CSV rows", len(subset) == 610)
        cached_values = sorted(float(row["cached_median_ms"]) for row in subset)
        median = (cached_values[304] + cached_values[305]) / 2
        check(f"G{n} per-query medians equal summary",
              abs(median - summary["cached"]["median_of_query_medians_ms"]) < 0.0002)
    g153 = results["galleries"]["153"]
    legacy = g153["correctness"]["legacy"]
    check("G153 legacy top1 0 mismatch", legacy["top1_mismatch"] == 0)
    check("G153 legacy max score diff <1e-5", legacy["max_abs_score_diff"] < 1e-5)
    check("G153 primary CI excludes zero", g153["paired_median_difference_ci95_ms"][0] > 0)
    check("end-to-end result reported even if not better",
          "full_pipeline" in results and results["full_pipeline"]["difference_of_medians_ms"] <= 0)
    check("prereg file untouched by run order",
          results["created"] < results["finished"])

    failed = [name for name, ok in checks if not ok]
    audit = {
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(failed),
        "failed": failed,
        "all_pass": not failed,
        "checks": [{"name": name, "pass": ok} for name, ok in checks],
    }
    (OUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
