"""Rebuild the original 16-item software tree with the current 2026-12-19 status.

The low-frequency cache leaf is completed as a strategy prototype, and the
quantization-and-pruning leaf is completed as a PC software prototype after
the preregistered structured pruning evaluation. The Android/Linux leaf is
partial after a WSL2 Ubuntu prototype passed Linux tests and the HTTP smoke
comparison with Windows. Smart-home/security integration is partial after the
preregistered software-in-the-loop closed-loop simulation passed. Android, real
devices and hardware tasks are unchanged.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_SPEC = Path(
    r"D:\collections2026\大创善后\原申报任务树状图_20261217\specs"
    r"\original_application_software_tree_completion.json"
)
OUT_SPEC = ROOT / "figures" / "specs" / "identity_decision_tree_status_20261219.json"


def build():
    spec = deepcopy(json.loads(BASE_SPEC.read_text(encoding="utf-8")))
    spec["title"] = "原申报软件任务树｜当前状态（截至 2026-12-19）"
    spec["canvas"]["height"] = 1500

    for label in spec["labels"]:
        text = label["text"]
        if text.startswith("原申报软件任务树｜完成情况"):
            label["text"] = "原申报软件任务树｜当前状态（截至 2026-12-19）"
        elif text.startswith("依据 2025 年申请书软件任务"):
            label["text"] = "依据 2025 年申请书任务｜截至 2026-12-19｜Windows PC / Linux WSL2 / 软件在环仿真，非眼镜整机"
        elif text.startswith("已完成 8 ·"):
            label["text"] = "已完成 10 · 部分完成 6 · 未完成 0（共 16 项）"
        elif text.startswith("判定口径"):
            label["text"] = "判定口径（截至 2026-12-19，仅软件原型，非眼镜整机）：已完成＝有可运行代码与验证证据；部分完成＝只实现局部或替代能力；未完成＝要求的能力尚未实现。"
            label["font_size"] = 16.4
        elif text.startswith("部分完成说明"):
            label["text"] = "部分完成说明：① PostgreSQL 多模态主库实为 SQLite 单原型库；② Python/C++ 中间件仅有 Python 数据层；③ 虹膜纹理未做（声纹仅探索）。"
            label["font_size"] = 15.4
            label["y"] = 1330
        elif text.startswith("边界："):
            label["text"] = "边界：缓存为策略原型与合成回放；Linux 为 WSL2 x86_64 回环原型；智能家居为软件在环与虚拟设备；均非真机或真实平台集成。"
            label["font_size"] = 15.4
            label["color"] = "#334155"
            label["y"] = 1384

    for node in spec["nodes"]:
        if node["id"] == "leaf_4_1":
            node.update({
                "label": "✓ 已完成｜识别算法量化与裁剪（INT8＋通道裁剪）",
                "fill": "#DCFCE7", "stroke": "#16A34A", "text_color": "#14532D",
            })
        elif node["id"] == "leaf_1_4":
            node.update({
                "label": "△ 部分完成｜多模态动态加权融合（仅双模态探索）",
                "fill": "#FEF3C7", "stroke": "#D97706", "text_color": "#92400E",
            })
        elif node["id"] == "leaf_2_3":
            node.update({
                "label": "△ 部分完成｜虹膜纹理 / 声纹特征（声纹已探索）",
                "fill": "#FEF3C7", "stroke": "#D97706", "text_color": "#92400E",
            })
        elif node["id"] == "leaf_2_4":
            node.update({
                "label": "✓ 已完成｜低频优先动态缓存（策略原型）",
                "fill": "#DCFCE7", "stroke": "#16A34A", "text_color": "#14532D",
            })
        elif node["id"] == "leaf_3_1":
            node.update({
                "label": "△ 部分完成｜Android / Linux 端侧程序（Linux WSL2 已验）",
                "fill": "#FEF3C7", "stroke": "#D97706", "text_color": "#92400E",
                "font_size": 20,
            })
        elif node["id"] == "leaf_4_4":
            node.update({
                "label": "△ 部分完成｜智能家居 / 安防集成（软件在环仿真）",
                "fill": "#FEF3C7", "stroke": "#D97706", "text_color": "#92400E",
                "font_size": 20,
            })
        elif node["id"] == "legend_done":
            node["label"] = "✓ 已完成（10 项）"
        elif node["id"] == "legend_partial":
            node["label"] = "△ 部分完成（6 项）"
        elif node["id"] == "legend_todo":
            node["label"] = "○ 未完成（0 项）"

    extra_labels = [
        (1357, "④ 多模态仅人脸+声纹 CREMA-D 探索，主判据 NOT_SUPPORTED；⑤ Android 未做，Linux 仅 WSL2 本地原型；⑥ 智能家居仅软件在环仿真。", 15.4, "#92400E"),
        (1412, "智能家居证据：固定场景 8/8（54/54 检查）、随机 256/256 试验全通过；六条硬不变量零违反；独立审计 20/20；全仓 75/75 测试。", 15.4, "#334155"),
        (1440, "本次变化：智能家居 / 安防集成由未完成改为部分完成（软件在环仿真），软件计数 10/5/1→10/6/0；未完成 0 项不等于各项都已验收。", 15.4, "#334155"),
        (1468, "详细证据：docs/smart_home_sil_report_20261219.md；docs/linux_wsl_edge_report_20261218.md；docs/pruning_report_20261218.md；其余见 README。", 15.4, "#64748B"),
    ]
    for y, text, size, color in extra_labels:
        spec["labels"].append({"text": text, "x": 60, "y": y, "font_size": size,
                               "color": color, "anchor": "start"})
    return spec


def main():
    OUT_SPEC.parent.mkdir(parents=True, exist_ok=True)
    OUT_SPEC.write_text(json.dumps(build(), ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT_SPEC)


if __name__ == "__main__":
    main()
