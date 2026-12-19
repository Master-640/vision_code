"""Append the completed face–voice multimodal exploration to the current tree.

The original 16 item states and the earlier P1/A1/A2 records are copied without
change from the frozen 2026-12-18 executed tree. M1 is a new work item, not a
reclassification of any original leaf.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_SPEC = ROOT / "figures" / "specs" / "identity_decision_tree_executed_20261218.json"
OUT_SPEC = ROOT / "figures" / "specs" / "identity_decision_tree_current_20261218.json"


def add_label(spec, text, x, y, size, color, anchor="start"):
    spec["labels"].append({"text": text, "x": x, "y": y, "font_size": size,
                           "color": color, "anchor": anchor})


def add_box(spec, node_id, x, y, width, height, fill, stroke):
    spec["nodes"].append({"id": node_id, "label": "", "x": x, "y": y, "width": width,
                          "height": height, "shape": "rounded", "fill": fill, "stroke": stroke})


def card_body(spec, lines, x, top, spacing, size, color):
    for j, line in enumerate(lines):
        add_label(spec, line, x, top + 132 + j * spacing, size, color)


def build():
    spec = deepcopy(json.loads(BASE_SPEC.read_text(encoding="utf-8")))
    spec["title"] = "原申报软件任务树｜截至 2026-12-18 的当前进展"
    for label in spec["labels"]:
        if label["text"].startswith("原申报软件任务树｜完成情况"):
            label["text"] = "原申报软件任务树｜截至 2026-12-18 的当前进展"
    spec["canvas"]["height"] = 3480

    # New section starts below the earlier P1/A1/A2 extension and leaves it intact.
    add_box(spec, "m1_separator", 840, 2465, 1560, 3, "#CBD5E1", "#CBD5E1")
    add_label(spec, "2026-12-18 新增｜多模态动态加权融合：人脸 RGB + 声纹（CREMA-D 探索）", 60, 2508, 28, "#0F172A")
    add_label(spec,
              "真实双模态、预注册与留出评测已完成｜主判据 NOT_SUPPORTED｜M1 为新增探索，不计旧 16 项",
              60, 2542, 18, "#475569")
    add_label(spec, "挂接方式｜由上方“已开展工作”分支续接的 M1 探索", 1620, 2508, 17.5, "#0F766E", "end")
    add_label(spec, "读法｜红色边框＝本轮负结果；旧树状态、旧数字、旧工作卡不变", 1620, 2542, 17.5, "#475569", "end")

    spec["nodes"].append({
        "id": "m1_branch", "label": "已开展工作｜M1 人脸–声纹动态质量加权融合（新增探索）",
        "x": 840, "y": 2600, "width": 760, "height": 58,
        "shape": "rounded", "fill": "#CCFBF1", "stroke": "#0F766E",
        "text_color": "#115E59", "font_size": 22.0,
    })

    top, card_h = 2690, 560
    add_box(spec, "m1_main_card", 510, top + card_h / 2, 780, card_h, "#FFF1F2", "#BE123C")
    add_box(spec, "m1_side_card", 1230, top + card_h / 2, 600, card_h, "#F8FAFC", "#64748B")
    for target, color in (("m1_main_card", "#BE123C"), ("m1_side_card", "#64748B")):
        spec["edges"].append({"from": "m1_branch", "to": target, "color": color, "thickness": 2.2})

    x = 160
    add_label(spec, "M1｜人脸–声纹动态质量加权融合", x, top + 49, 22.5, "#9F1239")
    add_label(spec, "预注册判定｜NOT_SUPPORTED（TAR 无提升空间）", x, top + 84, 16.8, "#BE123C")
    card_body(spec, [
        "范围｜仅人脸 RGB + 声纹；虹膜未做",
        "数据｜CREMA-D 91 人 / 7,442 段；MOBIO 未获许可",
        "划分｜校准 16 身份；测试 30 known / 29 unknown",
        "共同分析集｜2,358 known / 2,370 unknown",
        "方法｜冻结 MobileFaceNet + WeSpeaker；质量权重",
        "α=.01 Top-1｜2,358/2,358 = 100%",
        "α=.01 TAR｜2,358/2,358 = 100%",
        "α=.01 FAR｜127/2,370 = 5.36%",
        "对照 FAR｜人脸 9.16%；等权 / 固定 5.74%",
        "ΔTAR｜相对等权 / 固定 / 最佳单模态均 0",
        "C1 PASS；C2 FAIL；动态加权未获支持",
        "质量｜声纹 AUC=.669；人脸全对，AUC 无定义",
    ], x, top, 29.2, 16.8, "#172534")

    x = 1000
    add_label(spec, "边界与偏差｜不能写成动态加权成功", x, top + 49, 22.5, "#334155")
    add_label(spec, "证据登记｜探索性诊断，非 MOBIO 独立确认", x, top + 84, 16.8, "#475569")
    card_body(spec, [
        "偏差｜首次阈值矩阵展平错误，整轮已作废",
        "修正｜取每查询融合最高分后按同一预注册重跑",
        "已看测试后重跑｜只能作探索性诊断",
        "测试集｜人脸单模态 Top-1 已达 100%",
        "阈值迁移｜校准 FAR=.01 → 测试动态 FAR 5.36%",
        "诊断｜测试阈值 oracle：含人脸 4 法 FAR=0 / TAR=100%",
        "事后 FAR｜动态−等权/固定 −0.38 pp，区间含 0",
        "仅声纹驱动权重｜人脸质量模型只剩常数截距",
        "边界｜CREMA-D 为表演语料；虹膜未做",
        "状态｜原 16 项与上节 P1/A1/A2 状态不改",
    ], x, top, 30.5, 16.6, "#172534")

    add_box(spec, "m1_footer_rule", 840, 3305, 1560, 2, "#E2E8F0", "#E2E8F0")
    add_label(spec,
              "判定口径｜预注册先冻结；主判据未过如实保留。作废运行、偏差记录、审计与主图在报告中有完整出处。",
              60, 3342, 18.0, "#334155")
    add_label(spec,
              "边界｜MOBIO EULA 受限；CREMA-D 是情绪表演语料；本轮不是原申报完整多模态达标，也不改旧 LFW / AgeDB 数字。",
              60, 3378, 17.4, "#475569")
    add_label(spec,
              "状态｜M1 为新增已开展工作（探索性负结果），不并入原 16 项；旧树 8 完成 / 3 部分 / 5 未完成数量保持不变。",
              60, 3414, 17.4, "#475569")
    return spec


def main():
    OUT_SPEC.parent.mkdir(parents=True, exist_ok=True)
    OUT_SPEC.write_text(json.dumps(build(), ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT_SPEC)


if __name__ == "__main__":
    main()
