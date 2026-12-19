"""Independently audit the saved Windows-control and WSL2 Linux smoke evidence."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "linux_wsl_sim_20261218"
RUN = OUT / "wsl_linux_run"
LOGS = RUN / "logs"

EXPECTED_ROOTFS_SHA = "8251e27ffff381a4af5f41dcb94d867de3e0d9774a9241908ab34555d99315ea"
EXPECTED_STAGING_SHA = "7bfe9cd762c7f11105d13af8ef4d7313d6635b2a2d414fb2ea61b9fcaf906138"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    checks: list[dict] = []

    def check(name: str, passed: bool, observed=None) -> None:
        row = {"name": name, "passed": bool(passed)}
        if observed is not None:
            row["observed"] = observed
        checks.append(row)

    env = json.loads((RUN / "wsl_environment.json").read_text(encoding="utf-8"))
    smoke = json.loads((RUN / "smoke_results.json").read_text(encoding="utf-8"))
    control = json.loads((OUT / "windows_control" / "smoke_results.json").read_text(encoding="utf-8"))
    comparison = json.loads((OUT / "comparison.json").read_text(encoding="utf-8"))
    linux_log = (LOGS / "linux_unittest.log").read_text(encoding="utf-8-sig")
    windows_log = (LOGS / "windows_unittest_after_linux.log").read_text(encoding="utf-8-sig")
    first_linux_log = (LOGS / "linux_unittest_first_missing_asset.log").read_text(encoding="utf-8-sig")

    before = datetime.fromisoformat(env["boot_time_before_local"])
    after = datetime.fromisoformat(env["boot_time_after_local"])
    check("Windows boot time advanced beyond the old 2026-12-11 boot",
          after > before and after.date().isoformat() == "2026-12-18",
          {"before": before.isoformat(), "after": after.isoformat()})
    check("wsl --status succeeds and reports default distro Ubuntu and version 2",
          env["wsl_status_exit"] == 0
          and "默认分发: Ubuntu" in env["wsl_status_text"]
          and "默认版本: 2" in env["wsl_status_text"],
          env["wsl_status_text"])
    check("wsl --version reports WSL 3.0.5.0 with kernel 6.18.58.1-1",
          "WSL 版本: 3.0.5.0" in env["wsl_version_text"]
          and "内核版本: 6.18.58.1-1" in env["wsl_version_text"])
    check("Ubuntu is listed as a version-2 distro",
          bool(re.search(r"\*\s+Ubuntu\s+\S+\s+2(?:\s|$)", env["wsl_distro_list_text"])),
          env["wsl_distro_list_text"])
    services = {row["name"]: row for row in env["services"]}
    check("WSLService, hns and vmcompute are running",
          all(services.get(name, {}).get("status") == "Running"
              for name in ("WSLService", "hns", "vmcompute")),
          services)
    check("CBS and Windows Update no longer report a pending reboot",
          env["cbs_reboot_pending"] is False and env["windows_update_reboot_required"] is False)
    check("rootfs and staging archive hashes still match the saved setup manifest",
          env["rootfs_sha256"] == EXPECTED_ROOTFS_SHA
          and env["staging_sha256"] == EXPECTED_STAGING_SHA
          and sha256(OUT / "setup" / "ubuntu-noble-wsl-amd64-wsl.rootfs.tar.gz") == EXPECTED_ROOTFS_SHA
          and sha256(OUT / "setup" / "linux_staging.tar.gz") == EXPECTED_STAGING_SHA)

    linux_summary = re.search(r"Ran (\d+) tests in [0-9.]+s\s+OK\s*$", linux_log.strip())
    check("Linux test log ends with 64 passing tests",
          bool(linux_summary) and int(linux_summary.group(1)) == 64,
          linux_summary.group(0).strip() if linux_summary else None)
    check("the first Linux test attempt is preserved as a missing-asset failure",
          "FileNotFoundError" in first_linux_log and "energizer_handbook_p4_180dpi.png" in first_linux_log)
    windows_summary = re.search(r"Ran (\d+) tests in [0-9.]+s\s+OK\s*$", windows_log.strip())
    check("current Windows repository suite still ends with 68 passing tests",
          bool(windows_summary) and int(windows_summary.group(1)) == 68,
          windows_summary.group(0).strip() if windows_summary else None)

    runtime = smoke["runtime"]
    check("Windows control passed its own checks on win32", control["all_checks_passed"]
          and control["runtime"]["sys_platform"] == "win32")
    check("Linux smoke passed its own checks on linux inside WSL Ubuntu",
          smoke["all_checks_passed"] and runtime["sys_platform"] == "linux"
          and runtime["wsl_distro_name"] == "Ubuntu" and runtime["wsl_interop"] is True,
          {"platform": runtime["platform"], "wsl_distro_name": runtime["wsl_distro_name"],
           "wsl_interop": runtime["wsl_interop"]})
    check("Linux smoke runs on Ubuntu 24.04 LTS with the WSL2 kernel",
          runtime["os_release"]["PRETTY_NAME"] == "Ubuntu 24.04 LTS"
          and runtime["os_release"]["VERSION_ID"] == "24.04"
          and runtime["kernel"] == "6.18.58.1-microsoft-standard-WSL2"
          and runtime["python"] == "3.12.3")
    check("Windows and Linux ran the same numpy/OpenCV/onnxruntime versions",
          control["versions"] == smoke["versions"],
          {"windows": control["versions"], "linux": smoke["versions"]})
    check("health is HTTP 200, ok, and reports three identities",
          smoke["health"]["http_status"] == 200 and smoke["health"]["body"]["ok"] is True
          and smoke["health"]["body"]["identities"] == 3)
    check("all three identify requests are HTTP 200 and ok",
          len(smoke["requests"]) == 3
          and all(row["http_status"] == 200 and row["body"]["ok"] is True for row in smoke["requests"]))
    check("unknown route is controlled 404",
          smoke["negative_route"]["http_status"] == 404
          and smoke["negative_route"]["body"]["ok"] is False)

    check("comparison has 13 checks and all pass",
          len(comparison["checks"]) == 13 and comparison["all_passed"] is True
          and all(row["passed"] for row in comparison["checks"]))
    check("three query categorical decisions match",
          len(comparison["queries"]) == 3
          and all(row["categorical_match"] is True for row in comparison["queries"]))
    check("all similarity and margin absolute differences are below 1e-4 and observed zero",
          all(row["abs_similarity_diff"] < comparison["float_tolerance"]
              and row["abs_margin_diff"] < comparison["float_tolerance"]
              and row["abs_similarity_diff"] == 0.0 and row["abs_margin_diff"] == 0.0
              for row in comparison["queries"]))
    check("decisions are two identified Obama probes and one reliability abstention",
          [(row["linux"]["state"], row["linux"]["identity"], row["linux"]["reason"])
           for row in comparison["queries"]]
          == [("identified", "Barack Obama", "reliable_first_frame"),
              ("identified", "Barack Obama", "reliable_first_frame"),
              ("abstain", None, "below_reliability_gate")])

    report = {"all_passed": all(row["passed"] for row in checks),
              "checks_total": len(checks), "checks_passed": sum(row["passed"] for row in checks),
              "checks": checks,
              "artifact_sha256": {name: sha256(path) for name, path in {
                  "wsl_environment.json": RUN / "wsl_environment.json",
                  "smoke_results.json": RUN / "smoke_results.json",
                  "windows_control/smoke_results.json": OUT / "windows_control" / "smoke_results.json",
                  "comparison.json": OUT / "comparison.json",
                  "logs/linux_unittest.log": LOGS / "linux_unittest.log",
                  "logs/linux_unittest_first_missing_asset.log": LOGS / "linux_unittest_first_missing_asset.log",
                  "logs/windows_unittest_after_linux.log": LOGS / "windows_unittest_after_linux.log",
              }.items()}}
    (RUN / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": report["all_passed"], "checks_total": report["checks_total"],
                      "checks_passed": report["checks_passed"]}, ensure_ascii=False))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
