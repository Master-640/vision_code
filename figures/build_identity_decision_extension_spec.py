"""Append the 2026-12-18 identity/decision plan to the frozen software tree.

The original completion figure is read-only. This script writes a new
FigureSpec; the original 16 leaves and their statuses are copied unchanged.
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
OUT_SPEC = ROOT / "figures" / "specs" / "identity_decision_tree_extension_20261218.json"


def add_label(spec, text, x, y, size, color, anchor="start"):
    spec["labels"].append({
        "text": text, "x": x, "y": y, "font_size": size,
        "color": color, "anchor": anchor,
    })


def add_box(spec, node_id, x, y, width, height, fill, stroke, shape="rounded"):
    spec["nodes"].append({
        "id": node_id, "label": "", "x": x, "y": y, "width": width,
        "height": height, "shape": shape, "fill": fill, "stroke": stroke,
    })


def build():
    spec = deepcopy(json.loads(BASE_SPEC.read_text(encoding="utf-8")))
    spec["canvas"]["height"] = 2350
    # The original top tree, title and dated footnotes are copied unchanged.
    # The dated addition below is self-explanatory and keeps the original
    # completion counts untouched.

    # ---- new section heading ------------------------------------------------
    add_box(spec, "plan_separator", 840, 1438, 1560, 3, "#CBD5E1", "#CBD5E1", "rect")
    add_label(spec, "2026-12-18 增补｜身份识别与决策：拟开展的三条算法路线",
              60, 1487, 28, "#0F172A")
    add_label(spec,
              "计划，未开跑｜挂在“身份识别与决策”父节点下，与原四个子项并列；"
              "不改原树 16 项或旧主结果。",
              60, 1521, 18, "#475569")
    add_label(spec, "挂接方式｜“身份识别与决策”父节点下新增拟议子分支",
              1620, 1487, 17.5, "#0F766E", "end")
    add_label(spec, "读法｜青色实线＝父节点；青色虚线＝归属；彩色虚线框＝计划",
              1620, 1521, 17.5, "#475569", "end")
    add_label(spec, "← 接入拟议子分支", 1620, 1576, 16.5, "#0F766E", "end")

    spec["nodes"].append({
        "id": "plan_branch",
        "label": "拟议扩展｜身份识别与决策（计划，未开跑）",
        "x": 840, "y": 1585, "width": 760, "height": 58,
        "shape": "rounded", "fill": "#CCFBF1", "stroke": "#0F766E",
        "text_color": "#115E59", "font_size": 23,
    })

    top = 1650
    card_w = 504
    card_h = 520
    lefts = [60, 588, 1116]
    centers = [left + card_w / 2 for left in lefts]
    card_styles = [
        ("#EEF5FF", "#2563EB", "#93C5FD"),
        ("#F4EEFF", "#7C3AED", "#C4B5FD"),
        ("#FFF3E8", "#EA580C", "#FDBA74"),
    ]

    for i, (center, (fill, stroke, note_stroke)) in enumerate(
            zip(centers, card_styles), 1):
        add_box(spec, f"plan_card_{i}", center, top + card_h / 2, card_w, card_h,
                fill, stroke)
        # Inner note panel: blank node, with all copy added as free labels below.
        add_box(spec, f"plan_note_{i}", center, top + 395, 458, 132,
                "#FFFFFF", note_stroke)
        spec["edges"].append({
            "from": "plan_branch", "to": f"plan_card_{i}",
            "color": "#0F766E", "thickness": 2.2, "style": "dashed",
        })

    tx = [left + 24 for left in lefts]

    # 1 — evidence aggregation
    add_label(spec, "1｜轨迹级质量加权多帧证据", tx[0], top + 49, 24, "#1E3A8A")
    add_label(spec, "改判定层｜已有相对正信号，但绝对未达门槛", tx[0], top + 85, 18, "#475569")
    c1 = [
        "输入｜同一目标连续帧 + 检测框 / 关键点",
        "质量｜检测分、面积、姿态、清晰度 → 逐帧权重",
        "汇总｜质量加权融合；候选翻转单列，不盲平均",
        "停止｜过线即接受；未过继续取帧；预算尽则弃权",
    ]
    for j, line in enumerate(c1):
        add_label(spec, line, tx[0], top + 145 + j * 40, 18.5, "#172534")
    add_label(spec, "读数｜闭环 Top-1 优先，再看 TAR / FAR 与用时",
              tx[0], top + 309, 18.5, "#1E3A8A")
    for j, line in enumerate([
        "先做已有同人 3+ 帧离线代理；真实轨迹另开确认。",
        "对照 B0 单帧、B2 固定两帧；成功线：Top-1 不降，",
        "且同风险 TAR 更高或同 TAR 下 FAR 更低，否则停止。",
    ]):
        add_label(spec, line, tx[0], top + 363 + j * 30, 16.4, "#1E3A8A")

    # 2 — stronger frozen representation
    add_label(spec, "2｜更强的跨龄、低质预训练表征", tx[1], top + 49, 24, "#4C1D95")
    add_label(spec, "改表征层｜AgeDB Top-1 93.93/91.59%，先补表征",
              tx[1], top + 85, 18, "#475569")
    c2 = [
        "基线｜冻结 w600k_mbf（FP32 / INT8 现状）",
        "候选｜公开预训练 AdaFace / QMagFace，逐个筛",
        "不动｜不训练、不微调；仍用 YuNet 与五点对齐",
        "重来｜新模型全量重注册；只在校准集重选阈值",
    ]
    for j, line in enumerate(c2):
        add_label(spec, line, tx[1], top + 145 + j * 40, 18.5, "#172534")
    add_label(spec, "读数｜Top-1 第一；同风险 TAR / FAR，时延与内存",
              tx[1], top + 309, 18.4, "#4C1D95")
    for j, line in enumerate([
        "阈值不跨模型沿用；新模型在已看过数据上仅算探索筛选。",
        "独立确认另开未见人物；收益抵不过内存 / 时延只记权衡。",
        "同权重翻转 / 多裁剪 TTA 单开，不混作更换模型。",
    ]):
        add_label(spec, line, tx[1], top + 363 + j * 30, 16.4, "#4C1D95")

    # 3 — shared score normalization / risk-controlled operating point
    add_label(spec, "3｜分数归一化与风险受控阈值", tx[2], top + 49, 24, "#9A3412")
    add_label(spec, "公共判分底座｜给 1 的停帧、2 的阈值重选共用口径",
              tx[2], top + 85, 18, "#475569")
    c3 = [
        "单帧｜校准 FAR 4.95/4.48% → 测试 8.96/8.25%",
        "归一｜原始余弦 → 参考人群 / 身份分布归一化",
        "校准｜人物隔离 + 风险上界 / Learn then Test",
        "边界｜同分布才谈控制；跨库偏移单列，不能外推",
        "代价｜可能更保守、TAR 下降；不承诺提高 Top-1",
    ]
    for j, line in enumerate(c3):
        add_label(spec, line, tx[2], top + 145 + j * 37, 18.0, "#172534")
    for j, line in enumerate([
        "只在校准人物上拟合；报告目标 vs 实测 + 区间。",
        "归一先不逐身份硬调阈值，避免小样本过拟合。",
        "风险控制只对同分布成立；跨库偏移单独报告。",
        "若只得到安全–召回权衡，如实记录，不改叫准确率提升。",
    ]):
        add_label(spec, line, tx[2], top + 357 + j * 29, 16.4, "#9A3412")

    # ---- execution order / boundary ----------------------------------------
    add_box(spec, "plan_footer_rule", 840, 2200, 1560, 2, "#E2E8F0", "#E2E8F0", "rect")
    add_label(spec,
              "执行顺序｜先预注册并冻结判据 → 1 用已有同人帧组做离线代理（真实轨迹另开确认） →",
              60, 2238, 19, "#334155")
    add_label(spec,
              "2 逐模型重注册、重校准 → 3 两条线共用风险口径 → 达不到门槛就保留负结果，不追加调参。",
              60, 2272, 19, "#334155")
    add_label(spec,
              "边界｜本图是 2026-12-18 计划，未开跑；旧 LFW 主表、AgeDB v1 与所有历史文件不改。"
              "已看过数据只作探索筛选，独立确认另开未见人物。",
              60, 2310, 17, "#64748B")

    return spec


def main():
    OUT_SPEC.parent.mkdir(parents=True, exist_ok=True)
    OUT_SPEC.write_text(json.dumps(build(), ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT_SPEC)


if __name__ == "__main__":
    main()
