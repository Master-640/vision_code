"""Independently audit the x86/ARM64 hardware-port smoke pair and test logs."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "hardware_port_arm64_20261219"
PREREG = ROOT / "docs" / "03_硬件与仿真" / "prereg_hardware_port_arm64_20261219.md"
PREREG_SHA256 = "9cee3c9fdb059cc357e0fe8f757e9bdc3e08db77499f4ec450b9278a7f574159"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def text_from_log(path: Path) -> str:
    data = path.read_bytes()
    return data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8")


def main() -> None:
    issues: list[str] = []
    checked = 0

    def check(condition: bool, message: str) -> None:
        nonlocal checked
        checked += 1
        if not condition:
            issues.append(message)

    x86_path, arm_path = OUT / "x86_baseline" / "result.json", OUT / "arm64_qemu" / "result.json"
    x86 = json.loads(x86_path.read_text(encoding="utf-8"))
    arm = json.loads(arm_path.read_text(encoding="utf-8"))
    env = json.loads((OUT / "arm64_qemu" / "environment.json").read_text(encoding="utf-8"))
    check(sha256_file(PREREG) == PREREG_SHA256, "prereg hash")
    check(x86["prereg_sha256"] == PREREG_SHA256 and arm["prereg_sha256"] == PREREG_SHA256, "results prereg hashes")
    check(x86["schema"] == arm["schema"] == "glassid.hardware_port.smoke.v1", "result schemas")
    check(all(x86["checks"].values()) and all(arm["checks"].values()), "self checks")

    # The same code and immutable inputs on both runs, matching the present files.
    check(x86["code_sha256"] == arm["code_sha256"], "code hash sets differ")
    for relative, digest in arm["code_sha256"].items():
        check(sha256_file(ROOT / relative) == digest, f"code hash mismatch {relative}")
    check(x86["inputs"] == arm["inputs"], "immutable input hash sets differ")
    for name, digest in arm["inputs"]["models"].items():
        check(sha256_file(ROOT / "assets" / "models" / name) == digest, f"model hash mismatch {name}")
    check(sha256_file(ROOT / "outputs/reliability/calibration.json") == arm["inputs"]["calibration_sha256"], "calibration hash")
    for name, digest in arm["inputs"]["images"].items():
        check(sha256_file(ROOT / "assets" / "images" / name) == digest, f"image hash mismatch {name}")
    for label in ("x86_baseline", "arm64_qemu"):
        manifest = OUT / label / "frames.jsonl"
        check(sha256_file(manifest) == arm["inputs"]["frames_manifest_sha256"], f"manifest hash {label}")
    xrows = [json.loads(line) for line in (OUT / "x86_baseline/frames.jsonl").read_text(encoding="utf-8").splitlines()]
    arows = [json.loads(line) for line in (OUT / "arm64_qemu/frames.jsonl").read_text(encoding="utf-8").splitlines()]
    check(xrows == arows and len(xrows) == 3, "frame manifest content")
    check([row["image"].rsplit("/", 1)[-1] for row in arows] == ["obama2.jpg", "obama-240p.jpg", "alex-lacamoire.png"], "replay frame order")

    # Architecture and ELF claims from the target itself.
    xr, ar = x86["runtime"], arm["runtime"]
    check(xr["sys_platform"] == "win32" and xr["platform_machine"] in ("AMD64", "x86_64"), "x86 runtime identity")
    check(ar["sys_platform"] == "linux" and ar["platform_machine"] == "aarch64" and ar["uname_machine"] == "aarch64", "ARM64 runtime identity")
    check("aarch64" in ar["platform"], "platform description")
    check(ar["python_executable"].startswith("/opt/glassid-venv/"), "ARM64 venv executable path")
    check(ar["onnxruntime_file"].startswith("/opt/glassid-venv/") and ar["opencv_file"].startswith("/opt/glassid-venv/"), "ARM64 package paths")
    check([xr[k] for k in ("numpy", "opencv", "onnxruntime")] == [ar[k] for k in ("numpy", "opencv", "onnxruntime")], "package versions differ")
    check(ar["os_release"].get("VERSION_ID") == "24.04" and "24.04.3" in ar["os_release"].get("PRETTY_NAME", ""), "Ubuntu target version")
    check(env["machine"] == env["uname_machine"] == "aarch64" and env["system"] == "Linux", "environment probe identity")
    check(env["packages"] == {"numpy": ar["numpy"], "opencv": ar["opencv"], "onnxruntime": ar["onnxruntime"]}, "environment vs result versions")
    elf_paths = [item["path"] for item in env["elf_files"]]
    check(len(env["elf_files"]) == 4 and all(item["e_machine"] == 183 and item["elf_machine"] == "AArch64" for item in env["elf_files"]), "ELF machine")
    check(any("onnxruntime_pybind11_state" in p and p.endswith(".so") for p in elf_paths), "ONNX compiled extension not recorded")
    check(any(p.endswith("cv2.abi3.so") for p in elf_paths), "OpenCV compiled extension not recorded")
    check(math.isfinite(float(x86["elapsed_s"])) and float(x86["elapsed_s"]) > 0
          and math.isfinite(float(arm["elapsed_s"])) and float(arm["elapsed_s"]) > 0, "run timing missing")

    # Enrollment and per-frame decisions.
    check(x86["enrollments"] == arm["enrollments"], "enrollment records differ")
    check(len(arm["enrollments"]) == 3 and all(row["enrolled"] for row in arm["enrollments"]), "enrollments")
    check([row["label"] for row in arm["enrollments"]] == ["Barack Obama", "Joe Biden", "Lin-Manuel Miranda"], "enrollment labels")
    check(len(x86["records"]) == len(arm["records"]) == 3, "frame record count")
    expected = [("identified", "Barack Obama"), ("identified", "Barack Obama"), ("abstain", None)]
    max_similarity_diff = max_margin_diff = 0.0
    per_frame = []
    for i, (xrrow, arrow) in enumerate(zip(x86["records"], arm["records"])):
        check(xrrow["frame"] == arrow["frame"], f"frame metadata {i}")
        check(xrrow["faces"] == arrow["faces"] == 1 and arrow["decision"] is not None, f"face count {i}")
        xd, ad = xrrow["decision"], arrow["decision"]
        for key in ("state", "identity", "frames_used", "reason"):
            check(xd[key] == ad[key], f"decision key differs {i}/{key}")
        check((ad["state"], ad["identity"]) == expected[i], f"unexpected decision {i}")
        diffs = {key: abs(float(xd[key]) - float(ad[key])) for key in ("similarity", "margin")}
        check(diffs["similarity"] <= 1e-4 and diffs["margin"] <= 1e-4, f"numeric parity tolerance {i}")
        max_similarity_diff = max(max_similarity_diff, diffs["similarity"])
        max_margin_diff = max(max_margin_diff, diffs["margin"])
        per_frame.append({
            "image": arrow["frame"]["source_id"], "fp32_state": ad["state"], "identity": ad["identity"],
            "x86_similarity": xd["similarity"], "arm64_similarity": ad["similarity"],
            "similarity_abs_diff": diffs["similarity"], "x86_margin": xd["margin"], "arm64_margin": ad["margin"],
            "margin_abs_diff": diffs["margin"],
        })
    check(max_similarity_diff <= 1e-4 and max_margin_diff <= 1e-4, "overall numeric parity")

    win_log = text_from_log(ROOT / "outputs" / "verification" / "hardware_port_unittest.log")
    arm_log = text_from_log(OUT / "arm64_qemu" / "arm64_unittest.log")
    wm = re.search(r"Ran (\d+) tests in", win_log)
    am = re.search(r"Ran (\d+) tests in", arm_log)
    check(wm is not None and int(wm.group(1)) == 92 and win_log.rstrip().endswith("OK"), "Windows full unittest")
    check(am is not None and int(am.group(1)) == 18 and arm_log.rstrip().endswith("OK"), "ARM64 unittest")
    check("skipped" not in win_log.lower() and "skipped" not in arm_log.lower(), "skipped tests")
    check("test_reliable_demo_path" in arm_log and "tests.test_hardware_port" in arm_log and "tests.test_edge_http" in arm_log, "ARM64 selected modules")

    audit = {
        "status": "PASS" if not issues else "FAIL", "checked_items": checked,
        "independent_issue_count": len(issues), "issues": issues[:50],
        "x86_runtime": {"os": xr["platform"], "machine": xr["platform_machine"], "python": xr["python"]},
        "arm64_runtime": {"os": ar["platform"], "machine": ar["platform_machine"], "python": ar["python"],
                          "python_executable": ar["python_executable"]},
        "packages": env["packages"], "elf_machines": [item["elf_machine"] for item in env["elf_files"]],
        "windows_tests": int(wm.group(1)) if wm else None, "arm64_tests": int(am.group(1)) if am else None,
        "max_abs_similarity_diff": max_similarity_diff, "max_abs_margin_diff": max_margin_diff,
        "parity_tolerance": 1e-4, "per_frame": per_frame,
        "elapsed_s": {"x86": x86["elapsed_s"], "arm64_qemu": arm["elapsed_s"]},
        "note": "QEMU user-mode timing is recorded only, not a hardware performance benchmark.",
    }
    (OUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
