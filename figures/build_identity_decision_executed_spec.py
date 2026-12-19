"""Replace the old plan overlay with the completed/negative-result work tree.

The original 16 leaves and counts are copied untouched from the frozen base.
The added nodes report the frozen 2026-12-18 experiments; they are not counted
among the original 16 items.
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
OUT_SPEC = ROOT / "figures" / "specs" / "identity_decision_tree_executed_20261218.json"


def add_label(spec, text, x, y, size, color, anchor="start"):
    spec["labels"].append({"text": text, "x": x, "y": y, "font_size": size,
                           "color": color, "anchor": anchor})


def add_box(spec, node_id, x, y, width, height, fill, stroke, shape="rounded"):
    spec["nodes"].append({"id": node_id, "label": "", "x": x, "y": y, "width": width,
                          "height": height, "shape": shape, "fill": fill, "stroke": stroke})


def card_body(spec, lines, x, top, spacing, size, color):
    for j, line in enumerate(lines):
        add_label(spec, line, x, top + 132 + j * spacing, size, color)


def build():
    spec = deepcopy(json.loads(BASE_SPEC.read_text(encoding="utf-8")))
    spec["canvas"]["height"] = 2480
    # Everything above y=1438 is the original completion tree, unchanged.
    add_box(spec, "work_separator", 840, 1438, 1560, 3, "#CBD5E1", "#CBD5E1", "rect")
    add_label(spec, "2026-12-18 已开展｜身份识别与决策：协议扩展与创新算法", 60, 1487, 28, "#0F172A")
    add_label(spec,
              "已实现并完成一次性 AgeDB 探索｜新增工作不计入原树 16 项，不改旧状态、旧 LFW 主表或 AgeDB v1 数字。",
              60, 1521, 18, "#475569")
    add_label(spec, "挂接方式｜“身份识别与决策”父节点下新增已开展工作子分支",
              1620, 1487, 17.5, "#0F766E", "end")
    add_label(spec, "读法｜青色虚线＝新工作挂接；实线＝新子节点；边框色＝本轮判定",
              1620, 1521, 17.5, "#475569", "end")
    add_label(spec, "← 新工作子分支", 1620, 1576, 16.5, "#0F766E", "end")

    spec["nodes"].append({
        "id": "work_branch", "label": "已开展工作｜身份识别与决策扩展（未计入原 16 项）",
        "x": 840, "y": 1585, "width": 760, "height": 58,
        "shape": "rounded", "fill": "#CCFBF1", "stroke": "#0F766E",
        "text_color": "#115E59", "font_size": 22.5,
    })
    spec["nodes"].append({
        "id": "innovation_node", "label": "创新算法｜本轮新增两个实现与评测节点",
        "x": 545, "y": 1675, "width": 620, "height": 54,
        "shape": "rounded", "fill": "#E0E7FF", "stroke": "#4338CA",
        "text_color": "#312E81", "font_size": 21.5,
    })

    top, card_h = 1735, 485
    # A1 (left) and A2 (middle) are real children of the innovation node.
    add_box(spec, "a1_card", 285, top + card_h / 2, 470, card_h, "#FFF7ED", "#D97706")
    add_box(spec, "a2_card", 805, top + card_h / 2, 470, card_h, "#F0FDF4", "#15803D")
    # P1 is the protocol-extension child directly under work_branch.
    add_box(spec, "protocol_card", 1340, top + card_h / 2, 520, card_h, "#FFF1F2", "#BE123C")
    for source, target, color in (
        ("work_branch", "protocol_card", "#0F766E"),
        ("work_branch", "innovation_node", "#4338CA"),
        ("innovation_node", "a1_card", "#4338CA"),
        ("innovation_node", "a2_card", "#4338CA"),
    ):
        spec["edges"].append({"from": source, "to": target, "color": color, "thickness": 2.4})

    # A1 — quality-weighted trajectory; point gate GO, mechanism attribution FAIL.
    x = 76
    add_label(spec, "A1｜轨迹级多帧顺序证据", x, top + 49, 22.5, "#9A3412")
    add_label(spec, "预注册判定｜点门槛 GO；质量加权归因未过", x, top + 84, 16.8, "#C2410C")
    card_body(spec, [
        "做法｜质量加权融合 + 过线停帧（≤4 帧）",
        "最终闭环 Top-1｜106/107 = 99.07%",
        "T-B2｜106/107；T-B4 等权｜107/107",
        "α=.05｜TAR 97.20% / FAR 2.83%",
        "T-B2｜TAR 96.26% / FAR 9.43%",
        "ΔTAR +0.93 pp [−1.87, +4.67]（含 0）",
        "ΔFAR −6.60 pp [−11.32, −1.89]",
        "均值 2.63 帧；T-B2 固定 2 帧",
        "等权消融｜TAR 97.20% / FAR 2.83%（同）",
        "判定｜点门槛 GO；质量加权归因未过",
        "结论｜多帧/停帧有信号，不能归因于权重",
    ], x, top, 30.2, 17.0, "#172534")

    # A2 — frozen public encoder; primary alpha=.05 gates pass, strict point reverses.
    x = 596
    add_label(spec, "A2｜AdaFace IR-50 冻结表征", x, top + 49, 22.5, "#166534")
    add_label(spec, "预注册判定｜α=.05 双门 PASS（仅探索）", x, top + 84, 16.8, "#15803D")
    card_body(spec, [
        "做法｜换公开预训练、不微调；全量重注册",
        "阈值｜只在校准集重选；FP32 为主对比",
        "闭环 Top-1｜415/428 = 96.96%",
        "FP32 对照｜402/428 = 93.93%；p=.00117",
        "α=.05｜TAR 92.99% / FAR 3.77%",
        "FP32 同底座｜TAR 82.94% / FAR 5.90%",
        "ΔTAR +10.05 pp [6.78, 13.79]",
        "ΔFAR −2.12 pp [−4.95, +0.94]（含 0）",
        "α=.01 反向｜TAR 30.37% vs FP32 46.73%",
        "代价｜28.36 ms / 166.3 MiB；FP32 3.82 / 13.0",
        "判定｜α=.05 双门 PASS；严格点不占优",
        "边界｜探索性；不替换 LFW 主表或产品证明",
    ], x, top, 30.5, 16.6, "#172534")

    # P1 — protocol extension; a negative result on the frozen utility gate.
    x = 1116
    add_label(spec, "P1｜协议扩展：归一化 + CRC", x, top + 49, 22.5, "#9F1239")
    add_label(spec, "预注册判定｜FAR 降但 TAR 也降：未支持", x, top + 84, 16.8, "#BE123C")
    card_body(spec, [
        "做法｜参考人群 T-归一化 → 身份级 CRC",
        "FP32 α=.05｜TAR 82.94% / FAR 5.90%",
        "Raw-Empirical｜TAR 85.98% / FAR 8.96%",
        "ΔTAR −3.04 pp [−5.61, −0.93]（<0）",
        "ΔFAR −3.07 pp [−5.66, −0.71]（同样<0）",
        "INT8｜TAR 84.81→79.67；FAR 8.25→4.48",
        "校准期望风险上界≤.05；测试实测可超目标",
        "α=.01｜FP32 TAR 82.01→46.73；FAR→0",
        "Top-1｜归一化未改变任何查询的排序",
        "判定｜FAR 降、TAR 也降：不是同风险更优",
        "结论｜已实现并评测；未过门槛，保留负结果",
    ], x, top, 30.2, 17.0, "#172534")

    add_box(spec, "work_footer_rule", 840, 2255, 1560, 2, "#E2E8F0", "#E2E8F0", "rect")
    add_label(spec,
              "判定口径｜三条线均先预注册再跑；报计数/分母、点估计与配对区间；未过门槛保留负结果，不按测试集再调阈值或权重。",
              60, 2292, 18.2, "#334155")
    add_label(spec,
              "边界｜AgeDB 测试集在旧 B0–B3 已使用，本轮只是一次探索；同人离线帧组不是连续视频；AdaFace 为公开镜像权重（SHA 已核），仅研究筛选。",
              60, 2328, 17.4, "#475569")
    add_label(spec,
              "状态｜原树 16 项及完成/部分完成/未完成数量未改；P1/A1/A2 是新增工作节点，不并入旧数。证据与可复现命令见本轮报告。",
              60, 2364, 17.4, "#475569")
    return spec


def main():
    OUT_SPEC.parent.mkdir(parents=True, exist_ok=True)
    OUT_SPEC.write_text(json.dumps(build(), ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT_SPEC)


if __name__ == "__main__":
    main()
