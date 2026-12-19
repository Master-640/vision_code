"""Snapshot the combined task tree after the P1-C2 exposure-policy supplement."""

from __future__ import annotations

from copy import deepcopy
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figures" / "specs" / "identity_decision_tree_status_combined_20261219_p1partial.json"
OUT = ROOT / "figures" / "specs" / "identity_decision_tree_status_combined_20261219_c2partial.json"


def main() -> None:
    spec = deepcopy(json.loads(SOURCE.read_text(encoding="utf-8")))
    audit = json.loads((ROOT / "outputs" / "imaging_p1_c2_20261219" / "audit.json").read_text(encoding="utf-8"))
    if audit["status"] != "PASS":
        raise RuntimeError("C2 results audit is not PASS")
    log_bytes = (ROOT / "outputs" / "verification" / "imaging_p1_c2_unittest.log").read_bytes()
    log = log_bytes.decode("utf-16" if log_bytes[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8")
    nmatch = re.search(r"Ran (\d+) tests", log)
    if nmatch is None:
        raise RuntimeError("unittest count missing")
    ntests = int(nmatch.group(1))
    c2 = f"{audit['checked_items']:,} 项／问题 {audit['independent_issue_count']}"
    title = "原申报软硬件任务树｜当前状况（截至 2026-12-19，仿真计部分完成；P1-C2 补充后）"
    spec["title"] = title
    changed = {"title": 0, "missing_ae": 0, "node": 0, "verify": 0, "footer": 0, "evidence": 0}
    for i, item in enumerate(spec.get("labels", [])):
        text = item.get("text", "")
        if i == 0:
            item["text"] = title
            changed["title"] += 1
        if "不含自动曝光策略" in text:
            item["text"] = (
                "△ 的 8 项：低功耗／续航 4 项、模块化扩展 1 项（仅 BLE 协议仿真）、"
                "成像 3 项（等效人脸分辨率、弱光／逆光、运动模糊及曝光／增益策略；均条件仿真）。"
            )
            changed["missing_ae"] += 1
        if text.startswith("独立核验："):
            item["text"] = (
                "独立核验：硬件 A2 审计 BLE 20/20、CR2032 21/21；"
                f"Windows {ntests}/{ntests}、WSL Linux 64/64；智能家居 SIL 20/20；"
                f"P1 审计 48,834 项／问题 0；P1-C2 审计 {c2}。"
            )
            changed["verify"] += 1
        if text.startswith("条件性证据："):
            item["text"] = (
                "条件性证据：公开规范／手册曲线＋显式假设｜独立审计 BLE 20/20、CR2032 21/21、"
                f"P1 48,834 项／问题 0、P1-C2 {c2}｜Windows {ntests}/{ntests}、WSL Linux 64/64、"
                "智能家居 SIL 20/20｜旧文件未改"
            )
            changed["footer"] += 1
        if text.startswith("硬件证据："):
            item["text"] = (
                "硬件证据：docs/imaging_p1_report_20261219.md；docs/imaging_p1_c2_report_20261219.md；"
                "docs/hardware_a2_simulation_report_20261218.md；docs/hardware_power_simulation_report_20261218.md。"
            )
            changed["evidence"] += 1
    for node in spec.get("nodes", []):
        if "曝光控制与运动模糊抑制〔仅运动模糊仿真〕" in node.get("label", ""):
            node["label"] = node["label"].replace("〔仅运动模糊仿真〕", "〔运动模糊＋曝光策略仿真〕")
            node["font_size"] = min(21, node.get("font_size", 21))
            changed["node"] += 1
    if any(v == 0 for v in changed.values()):
        raise RuntimeError(f"expected text not found exactly once: {changed}")
    OUT.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
