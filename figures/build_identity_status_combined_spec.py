"""Build the combined status view after the P1 imaging-simulation update.

P1 adds weak-light/backlight, motion-blur and equivalent-face-height
simulations.  Conditional hardware simulations count as partial per the user's
2026-12-19 rule; older same-day specs and renders remain historical snapshots.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOFTWARE = ROOT / "figures" / "specs" / "identity_decision_tree_status_20261219.json"
HARDWARE = Path(
    r"D:\collections2026\大创善后\原申报任务树状图_20261217\specs"
    r"\original_application_hardware_tree.json"
)
OUT = ROOT / "figures" / "specs" / "identity_decision_tree_status_combined_20261219_p1partial.json"
SHIFT = 1920


def label(text, x, y, size, color, anchor):
    return {"text": text, "x": x, "y": y, "font_size": size, "color": color, "anchor": anchor}


def main():
    spec = deepcopy(json.loads(SOFTWARE.read_text(encoding="utf-8")))
    hardware = json.loads(HARDWARE.read_text(encoding="utf-8"))
    spec["title"] = "原申报软硬件任务树｜当前状况（截至 2026-12-19，仿真计部分完成）"
    spec["canvas"] = {"width": 3600, "height": 2070}

    # Free labels are drawn after the nodes.  Replace the software-only heading
    # and notes with a shared heading and side-specific evidence notes.
    spec["labels"] = [
        label(spec["title"], 1800, 66, 38, "#0F172A", "middle"),
        label(
            "依据 2025 年申请书任务｜软件按代码与测试证据（Windows PC／Linux WSL2／软件在环仿真）；"
            "硬件条件仿真只记部分完成，不表示实物完成",
            1800, 106, 20, "#64748B", "middle",
        ),
        label("软件 16 项｜已完成 10 · 部分完成 6 · 未完成 0", 60, 41, 20, "#0F172A", "start"),
        label(
            "硬件 16 项｜已完成 0 · 部分完成 8（均仅条件仿真） · 未完成 8",
            3540, 41, 20, "#1E3A8A", "end",
        ),
        label("状态图例", 1490, 837, 20, "#0F172A", "middle"),
        label(
            "软件判定口径（截至 2026-12-19；仅软件原型，非眼镜整机）：已完成＝有可运行代码与验证证据；"
            "部分完成＝只实现局部或替代能力；未完成＝要求的能力尚未实现。",
            60, 1302, 16.4, "#334155", "start",
        ),
        label(
            "部分完成说明：① PostgreSQL 多模态主库实为 SQLite 单原型库；"
            "② Python/C++ 中间件仅有 Python 数据层；③ 虹膜纹理未做（声纹仅探索）。",
            60, 1330, 15.4, "#92400E", "start",
        ),
        label(
            "④ 多模态仅人脸+声纹 CREMA-D 探索，主判据 NOT_SUPPORTED；"
            "⑤ Android 未做，Linux 仅 WSL2 本地原型；⑥ 智能家居仅软件在环仿真。",
            60, 1357, 15.4, "#92400E", "start",
        ),
        label(
            "边界：缓存为策略原型与合成回放；Linux 为 WSL2 x86_64 回环原型；"
            "智能家居为软件在环与虚拟设备；均非真机或真实平台集成。",
            60, 1384, 15.4, "#334155", "start",
        ),
        label(
            "智能家居证据：固定场景 8/8（54/54 检查）、随机 256/256 试验全通过；"
            "六条硬不变量零违反；独立审计 20/20；全仓 75/75 测试。",
            60, 1412, 15.4, "#334155", "start",
        ),
        label(
            "软件侧更新：智能家居 / 安防集成由未完成改为部分完成（软件在环仿真），"
            "计数10/5/1→10/6/0；软件侧未完成0项不等于各项都已验收。",
            60, 1440, 15.4, "#334155", "start",
        ),
        label(
            "软件证据：docs/smart_home_sil_report_20261219.md；docs/linux_wsl_edge_report_20261218.md；"
            "docs/pruning_report_20261218.md；其余见 README。",
            60, 1468, 15.4, "#64748B", "start",
        ),
        label(
            "硬件判定口径（截至 2026-12-19）：有可复现条件仿真可记部分完成；"
            "不代表已有实物、驱动或整机验证。",
            1980, 1302, 16.4, "#334155", "start",
        ),
        label(
            "硬件 16 项：已完成 0；部分完成 8（均仅条件仿真）；未完成 8；"
            "无智能眼镜实物、驱动或端侧／整机实测。",
            1980, 1330, 16.4, "#334155", "start",
        ),
        label(
            "△ 的 8 项：低功耗／续航 4 项、模块化扩展 1 项（仅 BLE 协议仿真）、"
            "成像 3 项（等效人脸分辨率、弱光／逆光、运动模糊；不含自动曝光策略）。",
            1980, 1357, 16.4, "#92400E", "start",
        ),
        label(
            "口径更新（用户确认）：以“稳定运行 10 min（600 s）”为本轮目标与验收尺度，"
            "不再使用 1000 h／24 h；条件仿真不写成硬件已达标。",
            1980, 1384, 16.4, "#334155", "start",
        ),
        label(
            "证据边界：182 mW 是 12 MP@30 fps 持续满载压力，不是按需占空比；"
            "1 W 只是 AR1-class 压力参考，无 AR1 实测功耗。",
            1980, 1412, 16.4, "#64748B", "start",
        ),
        label(
            "独立核验：硬件 A2 审计 BLE 20/20、CR2032 21/21；"
            "Windows 81/81、WSL Linux 64/64；智能家居 SIL 20/20；P1 审计 48,834 项／问题 0。",
            1980, 1440, 16.4, "#334155", "start",
        ),
        label(
            "硬件证据：docs/imaging_p1_report_20261219.md；docs/hardware_a2_simulation_report_20261218.md；"
            "docs/hardware_power_simulation_report_20261218.md（含预注册、偏差记录与 SHA）。",
            1980, 1468, 15.4, "#64748B", "start",
        ),
    ]

    # Software statuses are unchanged from the software-only version.  Widen
    # and extend the legend because the same figure now shows the hardware side.
    for node in spec["nodes"]:
        if node["id"].startswith("legend_"):
            node["x"] = 1490
            node["width"] = 380
            node["font_size"] = 20
    legend = {node["id"]: node for node in spec["nodes"]}
    legend["legend_done"]["label"] = "✓ 已完成（10 项·软件）"
    legend["legend_partial"]["label"] = "△ 部分完成（14 项＝软件6＋硬件8）"
    legend["legend_todo"]["label"] = "○ 未完成（8 项｜软件0＋硬件8）"
    spec["nodes"].append({
        "id": "legend_sim",
        "label": "注：硬件8项△仅来自条件仿真，非实测",
        "x": 1490, "y": 1061, "width": 380, "height": 46, "shape": "rounded",
        "fill": "#FFFBEB", "stroke": "#FCD34D", "text_color": "#92400E", "font_size": 18,
    })
    spec["groups"] = [{
        "node_ids": ["legend_done", "legend_partial", "legend_todo", "legend_sim"],
        "fill": "#F8FAFC", "stroke": "#CBD5E1", "padding": 20,
    }]

    simulated_partial = {
        "leaf_3_1": "低功耗电路与算法",
        "leaf_3_2": "纽扣电池供电方案",
        "leaf_3_3": "摄像头按需唤醒",
        "leaf_3_4": "稳定运行 10 min",
        "leaf_4_1": "模块化扩展：蓝牙 / Wi-Fi 6",
        "leaf_2_2": "弱光 / 逆光成像",
        "leaf_2_3": "曝光控制与运动模糊抑制",
        "leaf_2_4": "有效识别距离设计",
    }
    for node in hardware["nodes"]:
        n = deepcopy(node)
        old_id = n["id"]
        n["id"] = "hw_" + old_id
        n["x"] += SHIFT
        if old_id.startswith("leaf_"):
            if old_id in simulated_partial:
                qualifier = {
                    "leaf_4_1": "〔仅 BLE 协议仿真〕", "leaf_2_2": "〔成像条件仿真〕",
                    "leaf_2_3": "〔仅运动模糊仿真〕", "leaf_2_4": "〔等效像素仿真〕",
                }.get(old_id, "〔条件仿真〕")
                n.update({
                    "label": "△ 部分完成｜" + simulated_partial[old_id] + qualifier,
                    "fill": "#FEF3C7", "stroke": "#D97706", "text_color": "#92400E",
                })
            else:
                n.update({
                    "label": "○ 未完成｜" + n["label"],
                    "fill": "#F1F5F9", "stroke": "#94A3B8", "text_color": "#475569",
                })
        spec["nodes"].append(n)
    for edge in hardware["edges"]:
        e = deepcopy(edge)
        e["from"] = "hw_" + e["from"]
        e["to"] = "hw_" + e["to"]
        spec["edges"].append(e)
    spec["nodes"].extend([
        {
            "id": "hw_footer_rule", "label": "", "x": 2760, "y": 1273,
            "width": 1560, "height": 2, "shape": "rect",
            "fill": "#CBD5E1", "stroke": "#CBD5E1",
        },
        {
            "id": "section_rule", "label": "", "x": 1800, "y": 1494,
            "width": 3480, "height": 2, "shape": "rect",
            "fill": "#CBD5E1", "stroke": "#CBD5E1",
        },
    ])

    # Bottom evidence band: each card is one background node plus one header
    # node; its body text is placed as free labels so every line is left-aligned.
    cards = [
        {
            "title": "① 口径与状态｜条件仿真计部分完成，不是硬件实测",
            "header": "#102A43", "body": "#F8FAFC", "border": "#CBD5E1",
            "lines": [
                "目标口径：稳定运行 10 min（600 s）；不再使用 1000 h／24 h。",
                "软件侧（Windows PC＋WSL2 Linux＋软件在环）：已完成 10 · 部分完成 6 · 未完成 0。",
                "硬件侧：已完成 0 · 部分完成 8（均仅条件仿真）· 未完成 8；",
                "无眼镜实物、驱动或整机实测，仿真仅记部分完成，不等于验收。",
                "PC 软件实际记录 22.7 min／41,407 帧不能替代硬件实测。",
            ],
        },
        {
            "title": "② BLE 事务级时延—能耗｜A2-1",
            "header": "#0F766E", "body": "#F0FDFA", "border": "#99F6E4",
            "lines": [
                "乐观条件：2M+DLE251、CI 15 ms、cap 6、无丢包、20 mW。",
                "150,528 B×2 帧：墙钟 3.0805 s，A 轨理想串行 1.7203 s，×1.79；",
                "射频忙时 1.7266 s，耗 34.53 mJ（理想 34.41 mJ，+0.37%）。",
                "关 DLE：2M 151.54 mJ（4.40×）、1M 207.54 mJ（6.03×）。",
                "cap1：18.50 s；独立丢包 1%：均值 3.112 s／P95 3.126 s。",
                "204 场景单次事务均<600 s（最慢确定性 73.98 s）；不等于连续稳定。",
            ],
        },
        {
            "title": "③ CR2032 直接供电｜A2-2 曲线数字化",
            "header": "#B45309", "body": "#FFFBEB", "border": "#FCD34D",
            "lines": [
                "手册典型曲线：新鲜 OCV 3.1705 V、IR 10.396 Ω、Pmax 225.2 mW；",
                "A 轨 3.0 V／10 Ω（Pmax 200 mW）是更保守的另一输入。",
                "连续 600 s（±1 px 误差带）：10／20／46 mW 三档走满；",
                "182 mW 在 175.2 s 先破 2.0 V（165.3–187.2 s），走不满 10 min；",
                "1 W 压力起始无实数解（曲线外推，仅门槛示意）。182 mW 是",
                "12 MP@30 fps 持续满载压力，不是按需采集实际占空比。",
            ],
        },
        {
            "title": "④ 脉冲缓冲与 10 min 按需中继会话｜条件边界",
            "header": "#1D4ED8", "body": "#EFF6FF", "border": "#BFDBFE",
            "lines": [
                "理想电容、3.3→3.0 V 示意窗、无 ESR／漏电／纹波：",
                "46 mW FHD 一帧→1.62 mF；182 mW 12 MP 一帧→6.42 mF。",
                "1 W 压力 10／100／1000 ms→10.58／105.82／1058.2 mF。",
                "BLE CI 15 ms、cap 6、p=1%，1–60 次/min × η=1/.8/.6 ×",
                "mean/P95 共 48/48 条件通过；最重慢供 78.62 mW、耗 4.742 mAh、",
                "末压 2.585 V、缓冲 47.17 mJ。假设缓冲初满，未含 AR1／待机／屏幕／音频。",
            ],
        },
    ]
    for i, card in enumerate(cards):
        cx = 485 + i * 880
        spec["nodes"].append({
            "id": f"evidence_body_{i + 1}", "label": "", "x": cx, "y": 1805,
            "width": 850, "height": 288, "shape": "rounded",
            "fill": card["body"], "stroke": card["border"], "font_size": 20,
        })
        spec["nodes"].append({
            "id": f"evidence_head_{i + 1}", "label": card["title"], "x": cx, "y": 1629,
            "width": 850, "height": 58, "shape": "rounded",
            "fill": card["header"], "stroke": card["header"],
            "text_color": "#FFFFFF", "font_size": 24,
        })
        for j, line in enumerate(card["lines"]):
            spec["labels"].append(label(line, 92 + i * 880, 1712 + j * 36, 20, "#1E293B", "start"))

    spec["labels"].extend([
        label(
            "条件性证据：公开规范／手册曲线＋显式假设｜独立审计 BLE 20/20、CR2032 21/21、P1 48,834 项／问题 0｜"
            "Windows 81/81、WSL Linux 64/64、智能家居 SIL 20/20｜旧 A 轨文件未改",
            60, 2005, 17, "#475569", "start",
        ),
        label(
            "完整出处、参数、限制与 SHA：docs/hardware_a2_simulation_report_20261218.md；"
            "docs/hardware_power_simulation_report_20261218.md。",
            60, 2035, 15.4, "#64748B", "start",
        ),
    ])
    OUT.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
