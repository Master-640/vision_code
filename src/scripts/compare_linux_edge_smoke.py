"""Compare the Windows control and WSL Linux smoke artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "outputs" / "linux_wsl_sim_20261218"
FLOAT_TOLERANCE = 1e-4


def decision_signature(decision: dict) -> tuple:
    return (decision["state"], decision["identity"], decision["frames_used"], decision["reason"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, default=DEFAULT / "windows_control" / "smoke_results.json")
    parser.add_argument("--linux", type=Path, default=DEFAULT / "wsl_linux_run" / "smoke_results.json")
    parser.add_argument("--out", type=Path, default=DEFAULT / "comparison.json")
    args = parser.parse_args()
    win = json.loads(args.windows.read_text(encoding="utf-8"))
    lin = json.loads(args.linux.read_text(encoding="utf-8"))
    checks = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("windows control platform is win32", win["runtime"]["sys_platform"] == "win32")
    check("linux run platform is linux", lin["runtime"]["sys_platform"] == "linux")
    check("linux run is inside WSL with a distro", bool(lin["runtime"]["wsl_distro_name"]) and lin["runtime"]["wsl_interop"])
    check("both smoke runs passed their own checks", win["all_checks_passed"] and lin["all_checks_passed"])
    check("same three enrolled identities",
          [(x["image"], x["label"], x["enrolled"]) for x in win["enrollments"]] ==
          [(x["image"], x["label"], x["enrolled"]) for x in lin["enrollments"]])
    check("health reports same identity count", win["health"]["body"]["identities"] == lin["health"]["body"]["identities"] == 3)
    check("same query images by filename and sha256",
          [(x["image"], x["sha256"]) for x in win["requests"]] == [(x["image"], x["sha256"]) for x in lin["requests"]])
    queries = []
    for w, l in zip(win["requests"], lin["requests"]):
        assert w["image"] == l["image"]
        wd, ld = w["body"]["decision"], l["body"]["decision"]
        sdiff = abs(float(wd["similarity"]) - float(ld["similarity"]))
        mdiff = abs(float(wd["margin"]) - float(ld["margin"]))
        checks.append({"name": f"{w['image']}: same HTTP status and categorical decision",
                       "passed": w["http_status"] == l["http_status"] == 200 and decision_signature(wd) == decision_signature(ld)})
        checks.append({"name": f"{w['image']}: similarity/margin differ by less than {FLOAT_TOLERANCE}",
                       "passed": sdiff < FLOAT_TOLERANCE and mdiff < FLOAT_TOLERANCE})
        queries.append({"image": w["image"], "windows": wd, "linux": ld,
                        "abs_similarity_diff": sdiff, "abs_margin_diff": mdiff,
                        "categorical_match": decision_signature(wd) == decision_signature(ld),
                        "windows_roundtrip_ms": w["roundtrip_ms"], "linux_roundtrip_ms": l["roundtrip_ms"]})
    report = {"float_tolerance": FLOAT_TOLERANCE, "checks": checks,
              "all_passed": all(row["passed"] for row in checks), "queries": queries,
              "runtime": {"windows": win["runtime"], "linux": lin["runtime"]},
              "versions": {"windows": win["versions"], "linux": lin["versions"]}}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": report["all_passed"], "checks": len(checks),
                      "passed": sum(row["passed"] for row in checks),
                      "queries": [{"image": q["image"], "decision": decision_signature(q["linux"]),
                                   "abs_similarity_diff": q["abs_similarity_diff"],
                                   "abs_margin_diff": q["abs_margin_diff"]} for q in queries]}, ensure_ascii=False))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
