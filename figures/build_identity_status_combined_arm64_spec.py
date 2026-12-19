"""Snapshot the task tree after the hardware-port / ARM64 virtual-target check."""

from __future__ import annotations

from copy import deepcopy
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figures" / "specs" / "identity_decision_tree_status_combined_20261219_c2partial.json"
OUT = ROOT / "figures" / "specs" / "identity_decision_tree_status_combined_20261219_arm64partial.json"


def main() -> None:
    spec = deepcopy(json.loads(SOURCE.read_text(encoding="utf-8")))
    audit = json.loads((ROOT / "outputs" / "hardware_port_arm64_20261219" / "audit.json").read_text(encoding="utf-8"))
    if audit["status"] != "PASS":
        raise RuntimeError("hardware-port audit is not PASS")
    log = (ROOT / "outputs" / "verification" / "hardware_port_unittest.log").read_bytes()
    text = log.decode("utf-16" if log[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8")
    match = re.search(r"Ran (\d+) tests", text)
    if match is None:
        raise RuntimeError("unittest count missing")
    tests = int(match.group(1))
    checked = f"{audit['checked_items']} 项／问题 {audit['independent_issue_count']}"
    title = "原申报软硬件任务树｜当前状况（截至 2026-12-19，仿真计部分完成；ARM64 虚拟目标后）"
    spec["title"] = title
    replaced = {key: 0 for key in ("title", "hardware_top", "hardware_card", "nine_partial", "card_hw",
                                    "verify", "evidence", "footer", "node", "legend_partial", "legend_todo", "legend_sim")}
    for i, item in enumerate(spec["labels"]):
        old = item.get("text", "")
        new = old
        if i == 0:
            new = title
            replaced["title"] += 1
        elif old.startswith("硬件 16 项｜已完成 0"):
            new = "硬件 16 项｜已完成 0 · 部分完成 9（8 条件仿真＋1 ARM64 虚拟目标）· 未完成 7"
            replaced["hardware_top"] += 1
        elif old.startswith("硬件 16 项：已完成 0；部分完成 8"):
            new = "硬件 16 项：已完成 0；部分完成 9（8 条件仿真＋1 ARM64 虚拟目标）；未完成 7；无智能眼镜实物、驱动或整机实测。"
            replaced["hardware_card"] += 1
        elif old.startswith("△ 的 8 项："):
            new = "△ 的 9 项：低功耗／续航 4、模块化扩展（仅 BLE）1、成像 3、Android／Linux 平台（ARM64 虚拟目标）1；均非实物。"
            replaced["nine_partial"] += 1
        elif old.startswith("硬件侧：已完成 0 · 部分完成 8"):
            new = "硬件侧：已完成 0 · 部分完成 9（8 条件仿真＋1 ARM64 虚拟目标）· 未完成 7；"
            replaced["card_hw"] += 1
        elif old.startswith("独立核验："):
            new = ("独立核验：硬件 A2 审计 BLE 20/20、CR2032 21/21；"
                   f"Windows {tests}/{tests}、WSL Linux 64/64；智能家居 SIL 20/20；"
                   f"P1 审计 48,834 项／问题 0；P1-C2 审计 40,960 项／问题 0；硬件接入／ARM64 审计 {checked}。")
            replaced["verify"] += 1
        elif old.startswith("硬件证据："):
            new = ("硬件证据：docs/hardware_port_arm64_report_20261219.md；"
                   "docs/imaging_p1_c2_report_20261219.md；docs/hardware_a2_simulation_report_20261218.md；"
                   "docs/hardware_power_simulation_report_20261218.md。")
            replaced["evidence"] += 1
        elif old.startswith("条件性证据："):
            new = ("条件性证据：公开规范／手册曲线＋显式假设｜独立审计 BLE 20/20、CR2032 21/21、"
                   f"P1 48,834 项／问题 0、P1-C2 40,960 项／问题 0、硬件接入／ARM64 {checked}｜"
                   f"Windows {tests}/{tests}、WSL Linux 64/64、智能家居 SIL 20/20｜旧文件未改")
            replaced["footer"] += 1
        item["text"] = new
    for node in spec["nodes"]:
        if node["id"] == "hw_leaf_1_3":
            node["label"] = "△ 部分完成｜Android / Linux 嵌入式平台〔ARM64虚拟目标〕"
            node.update({"fill": "#FEF3C7", "stroke": "#D97706", "text_color": "#92400E", "font_size": 18})
            replaced["node"] += 1
        elif node["id"] == "legend_partial":
            node["label"] = "△ 部分完成（15 项＝软件6＋硬件9）"
            replaced["legend_partial"] += 1
        elif node["id"] == "legend_todo":
            node["label"] = "○ 未完成（7 项｜软件0＋硬件7）"
            replaced["legend_todo"] += 1
        elif node["id"] == "legend_sim":
            node["label"] = "注：硬件9项△为条件仿真或虚拟目标，非实测"
            node["font_size"] = 17
            replaced["legend_sim"] += 1
    if any(value != 1 for value in replaced.values()):
        raise RuntimeError(f"expected one replacement each: {replaced}")
    OUT.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
