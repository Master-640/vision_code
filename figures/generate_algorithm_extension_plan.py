"""Render the planned expansion of GlassID's identity/decision branch.

This is a planning diagram, not an experimental result. It reuses the
explainer-diagram-v2 canvas only for layout and text-box QA.
"""

from __future__ import annotations

import sys
from pathlib import Path

from matplotlib.patches import Circle, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
KIT = Path(r"C:\Users\24478\.dsh\skills\explainer-diagram-v2\scripts")
sys.path.insert(0, str(KIT))

from diagram_kit import Canvas  # noqa: E402


INK = "#172534"
SOFT = "#475569"
MUTED = "#64748B"
RULE = "#CBD5E1"

BLUE = "#1D4ED8"
BLUE_TEXT = "#1E3A8A"
BLUE_BG = "#EFF6FF"
BLUE_BORDER = "#60A5FA"

PURPLE = "#6D28D9"
PURPLE_TEXT = "#4C1D95"
PURPLE_BG = "#F5F3FF"
PURPLE_BORDER = "#A78BFA"

ORANGE = "#C2410C"
ORANGE_TEXT = "#7C2D12"
ORANGE_BG = "#FFF7ED"
ORANGE_BORDER = "#FB923C"

GREEN_BG = "#DCFCE7"
GREEN_BORDER = "#16A34A"
GREEN_TEXT = "#166534"
GREY_BG = "#F1F5F9"
GREY_BORDER = "#94A3B8"
GREY_TEXT = "#475569"
TEAL_BG = "#CCFBF1"
TEAL_BORDER = "#0F766E"


def rounded(c: Canvas, x, y, w, h, fc, ec, lw=1.2, dashed=False, radius=0.12, z=1):
    c.ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.02,rounding_size={radius}",
            fc=fc,
            ec=ec,
            lw=lw,
            linestyle=(0, (5, 3)) if dashed else "-",
            zorder=z,
        )
    )


def circle_number(c: Canvas, x, y, n, color, r=0.235):
    c.ax.add_patch(Circle((x, y), r, fc=color, ec="white", lw=1.4, zorder=4))
    c.text(x, y, str(n), size=15.5, color="white", weight="bold",
           ha="center", va="center")


def badge(c: Canvas, x, y, text, color):
    w = 0.18 + len(text) * 0.118
    rounded(c, x - w, y, w, 0.34, "white", color, lw=1.0, radius=0.08, z=3)
    c.text(x - w / 2, y + 0.17, text, size=10.2, color=color,
           ha="center", va="center", weight="bold")


def step_row(c: Canvas, x, y, label, body, color):
    c.text(x, y, label, size=12.4, color=color, weight="bold", va="top")
    c.text(x + 0.86, y, body, size=12.3, color=INK, va="top")


def build():
    W, H = 19.0, 14.2
    c = Canvas(W, H, dpi=160, facecolor="white")

    # ---- page heading -----------------------------------------------------
    c.text(0.55, H - 0.18,
           "原树单支扩展｜身份识别与决策：三条候选路线怎么验证",
           size=23.0, color=INK, weight="bold", va="top")
    c.text(0.57, H - 0.79,
           "先做 1、2 的可证伪实验；3 是它们共用的判分与风险口径。"
           "本图是计划，所有虚线框都未开跑。",
           size=12.8, color=SOFT, va="top")
    c.ax.plot([0.55, 18.45], [13.09, 13.09], color="#DDE3EA", lw=1.1)

    # ---- left: selected branch from the original task tree ----------------
    rounded(c, 0.5, 4.55, 5.65, 8.15, "#F8FAFC", RULE, lw=1.2, radius=0.13)
    c.text(0.74, 12.43, "原树中的选中分支", size=15.6, color=INK,
           weight="bold", va="top")
    c.text(5.94, 12.44, "原树状态：2026-12-17", size=10.5, color=MUTED,
           ha="right", va="top")

    leaves = [
        ("已完成｜人脸检测", GREEN_BG, GREEN_BORDER, GREEN_TEXT, 11.43),
        ("已完成｜特征提取", GREEN_BG, GREEN_BORDER, GREEN_TEXT, 10.61),
        ("已完成｜相似度比对", GREEN_BG, GREEN_BORDER, GREEN_TEXT, 9.79),
        ("未完成｜多模态动态加权融合", GREY_BG, GREY_BORDER, GREY_TEXT, 8.97),
    ]
    for label, fc, ec, tc, y in leaves:
        rounded(c, 0.74, y, 2.93, 0.60, fc, ec, lw=1.15, radius=0.10)
        c.text(2.205, y + 0.30, label, size=11.9, color=tc,
               ha="center", va="center")

    # The selected hub is a deliberate visual echo of the original tree.
    hub_y, hub_h = 9.67, 1.55
    c.text(4.93, 11.56, "选中｜本图从这里展开", size=10.8, color=ORANGE,
           weight="bold", ha="center", va="top")
    rounded(c, 3.90, hub_y, 1.96, hub_h, TEAL_BG, TEAL_BORDER, lw=2.2, radius=0.15, z=2)
    c.text(4.88, 10.68, "身份识别与决策", size=14.7, color="#115E59",
           weight="bold", ha="center", va="center", zorder=5)
    c.text(4.88, 10.17, "感知 -> 比对 -> 融合", size=10.2, color="#0F766E",
           ha="center", va="center", zorder=5)

    for _, _, _, _, y in leaves:
        cy = y + 0.30
        c.ax.plot([3.67, 3.79], [cy, cy], color="#0F766E", lw=1.5, zorder=3)
        c.ax.plot([3.79, 3.79], [cy, 10.53], color="#0F766E", lw=1.5, zorder=3)
        c.ax.plot([3.79, 3.90], [10.53, 10.53], color="#0F766E", lw=1.5, zorder=3)
    c.arrow(5.87, 10.53, 6.43, 10.53, color=TEAL_BORDER, lw=2.6, ms=18)
    c.text(6.15, 10.74, "展开", size=10.8, color=TEAL_BORDER,
           weight="bold", ha="center", va="bottom",
           bbox=dict(facecolor="white", edgecolor="none", pad=0.6))

    c.text(0.75, 8.55, "读法：绿框是原树已完成，灰框是原树未完成，虚线彩框才是新计划。",
           size=10.7, color=SOFT, va="top")

    rounded(c, 0.73, 5.02, 5.19, 2.55, ORANGE_BG, "#F59E0B",
            lw=1.25, dashed=True, radius=0.11)
    c.text(0.93, 7.31, "为什么选这支", size=13.2, color=ORANGE, weight="bold", va="top")
    lines = [
        "三项主指标都落在感知、表征、判分的链上。",
        "候选 1 改判定层；候选 2 改表征层；",
        "候选 3 改两条线共用的风险口径。",
        "它们不是原树“多模态动态加权融合”的改名；",
        "其他分支与旧主结果不动。",
    ]
    yy = 6.94
    for line in lines:
        c.text(0.93, yy, line, size=11.65, color=ORANGE_TEXT, va="top")
        yy -= 0.39

    c.text(0.75, 4.72, "状态：规划，未开跑，未改代码。", size=11.1,
           color="#B91C1C", weight="bold", va="top")

    # ---- candidate 1 ------------------------------------------------------
    rounded(c, 6.45, 7.80, 5.90, 4.90, BLUE_BG, BLUE_BORDER,
            lw=1.8, dashed=True, radius=0.14, z=1)
    circle_number(c, 6.83, 12.30, 1, BLUE)
    c.text(7.17, 12.31, "轨迹级、质量加权的多帧证据", size=16.8, color=BLUE_TEXT,
           weight="bold", va="center")
    badge(c, 12.16, 12.13, "候选｜未开跑", BLUE)
    c.text(6.72, 11.84, "扩展判定层：从 1-2 帧等权均值，改成证据够了才停",
           size=11.35, color=SOFT, va="top")
    c.ax.plot([6.70, 12.10], [11.57, 11.57], color="#BFDBFE", lw=1.0)

    step_row(c, 6.76, 11.35, "输入", "同一目标的连续帧；保留检测框与五点关键点", BLUE)
    step_row(c, 6.76, 10.79, "质量", "检测分、脸部面积、姿态、清晰度 -> 逐帧权重 q_t", BLUE)
    step_row(c, 6.76, 10.23, "汇总", "质量加权证据；候选翻转单列，不用均值抹平", BLUE)
    step_row(c, 6.76, 9.67, "停止", "证据过线即接受；未过继续取帧；预算尽则弃权", BLUE)

    c.text(6.76, 9.22,
           "读数：Top-1 第一优先，再 TAR / FAR；另报平均 / P95 用帧数、时延。",
           size=11.1, color=BLUE_TEXT, va="top")
    rounded(c, 6.72, 8.00, 5.38, 1.01, "white", BLUE_BORDER,
            lw=1.05, dashed=True, radius=0.10)
    c.text(6.91, 8.83,
           "先用已有同人帧组（3 帧以上）做离线代理；真实轨迹必须另开确认。",
           size=10.65, color=INK, va="top")
    c.text(6.91, 8.53,
           "对照单帧 B0、固定两帧 B2；成功线：Top-1 不降，且同风险 TAR 更高，",
           size=10.65, color=INK, va="top")
    c.text(6.91, 8.24,
           "或同 TAR 下 FAR 更低。质量加权、帧数、停帧分开做消融。",
           size=10.65, color=INK, va="top")

    # ---- candidate 2 ------------------------------------------------------
    rounded(c, 12.57, 7.80, 5.93, 4.90, PURPLE_BG, PURPLE_BORDER,
            lw=1.8, dashed=True, radius=0.14, z=1)
    circle_number(c, 12.95, 12.30, 2, PURPLE)
    c.text(13.29, 12.31, "更强的跨龄、低质预训练表征", size=16.8, color=PURPLE_TEXT,
           weight="bold", va="center")
    badge(c, 18.30, 12.13, "候选｜未开跑", PURPLE)
    c.text(12.84, 11.84, "扩展表征层：一次只换一个编码器，评测口径不动",
           size=11.35, color=SOFT, va="top")
    c.ax.plot([12.82, 18.23], [11.57, 11.57], color="#DDD6FE", lw=1.0)

    step_row(c, 12.88, 11.35, "基线", "冻结 w600k_mbf（FP32 / INT8 现状）", PURPLE)
    step_row(c, 12.88, 10.79, "候选", "公开预训练模型；AdaFace / QMagFace 这一类逐个筛", PURPLE)
    step_row(c, 12.88, 10.23, "不动", "不训练、不微调；仍用 YuNet 与五点对齐", PURPLE)
    step_row(c, 12.88, 9.67, "重来", "新模型全量重注册原型；只在校准集重选阈值", PURPLE)

    c.text(12.88, 9.22,
           "先看闭环 Top-1，再看同风险 TAR / FAR；另记时延、内存、模型体积。",
           size=11.1, color=PURPLE_TEXT, va="top")
    rounded(c, 12.84, 8.00, 5.41, 1.01, "white", PURPLE_BORDER,
            lw=1.05, dashed=True, radius=0.10)
    c.text(13.03, 8.83,
           "阈值不跨模型沿用；新模型在已看过的数据上只算探索性筛选。",
           size=10.65, color=INK, va="top")
    c.text(13.03, 8.53,
           "独立确认另开未见人物；若 Top-1 增益抵不过时延 / 内存，只记为权衡。",
           size=10.65, color=INK, va="top")
    c.text(13.03, 8.24,
           "同权重翻转 / 多裁剪 TTA 单独作轻量对照，不与换模型混成一项。",
           size=10.65, color=INK, va="top")

    # ---- candidate 3: shared measurement layer ----------------------------
    rounded(c, 6.45, 4.55, 12.05, 3.00, ORANGE_BG, ORANGE_BORDER,
            lw=1.8, dashed=True, radius=0.14, z=1)
    circle_number(c, 6.83, 7.18, 3, ORANGE)
    c.text(7.18, 7.19, "公共判分底座：分数归一化 + 有限样本风险受控阈值",
           size=16.2, color=ORANGE_TEXT, weight="bold", va="center")
    badge(c, 18.30, 7.00, "候选｜未开跑", ORANGE)
    c.text(6.74, 6.77,
           "为 1 的停帧判据与 2 的阈值重选共用；不承诺 Top-1 上升，可能更保守、TAR 下降。",
           size=11.3, color=SOFT, va="top")

    subcards = [
        (6.70, 3.64, "A  分数先变可比",
         ["原始余弦 -> 用 cohort / 身份参考分布归一化；",
          "先不逐身份硬调阈值，避免小样本过拟合。"]),
        (10.52, 3.64, "B  工作点按风险选",
         ["只用人物隔离校准；以有限样本上界 / LTT 选阈值；",
          "报告 目标 vs 实测 + 区间，不把点估计当保证。"]),
        (14.34, 3.93, "C  给 1、2 共用",
         ["1 的停帧、2 的阈值重选共用风险口径；",
          "同分布才谈有限样本控制；跨库偏移单列，不能外推。"]),
    ]
    for x, w, title, body in subcards:
        rounded(c, x, 4.74, w, 1.58, "white", "#FDBA74", lw=1.0, radius=0.10)
        c.text(x + 0.15, 6.13, title, size=12.6, color=ORANGE, weight="bold", va="top")
        c.text(x + 0.15, 5.73, body[0], size=10.95, color=ORANGE_TEXT, va="top")
        c.text(x + 0.15, 5.31, body[1], size=10.95, color=ORANGE_TEXT, va="top")

    # ---- execution order --------------------------------------------------
    c.ax.plot([0.50, 18.50], [4.27, 4.27], color=RULE, lw=1.0)
    c.text(0.55, 4.08, "我建议的执行顺序：先立约，后筛选；最后才确认",
           size=14.6, color=INK, weight="bold", va="top")

    cards = [
        (0.50, "#F8FAFC", RULE, "先立约", INK,
         ["冻结数据版本与人物隔离；", "把主指标顺序、成功线、", "停止线和失败去向写进", "预注册，再看任何新结果。"]),
        (4.98, BLUE_BG, BLUE_BORDER, "先做 1 的离线代理", BLUE,
         ["已有同人帧组：质量加权、", "帧数、停帧逐因素消融；", "只有真实连续轨迹，才报", "“轨迹级”的结论。"]),
        (9.46, PURPLE_BG, PURPLE_BORDER, "并行筛 2 的表征", PURPLE,
         ["一次换一个公开权重，", "重注册、重校准；已看过的", "LFW / AgeDB 只作探索筛选，", "独立确认另开未见人物。"]),
        (13.94, ORANGE_BG, ORANGE_BORDER, "按共同门槛收口", ORANGE,
         ["Top-1 不降优先；同风险", "TAR 更高或同 TAR 下 FAR", "更低；过不了就保留负结果，", "不追加调参。"]),
    ]
    for idx, (x, fc, ec, title, tc, body) in enumerate(cards):
        rounded(c, x, 1.70, 4.06, 2.10, fc, ec, lw=1.15, radius=0.11)
        c.text(x + 0.18, 3.60, title, size=12.9, color=tc, weight="bold", va="top")
        yy = 3.20
        for line in body:
            c.text(x + 0.18, yy, line, size=11.3, color=INK if idx else SOFT, va="top")
            yy -= 0.35
        if idx < 3:
            c.arrow(x + 4.11, 2.76, x + 4.44, 2.76, color="#64748B", lw=1.4, ms=11)

    c.text(0.57, 1.25,
           "图的口径：本图只画计划，没有新结果。旧 LFW 主表、AgeDB v1 读数及所有历史文件不变；"
           "已看过的数据只用于筛选，不称独立确认。",
           size=11.1, color=SOFT, va="top")
    c.text(0.57, 0.86,
           "方法依据：原树状态与 GlassID 源码；算法路线参考 cohort score normalization、"
           "Learn then Test / Conformal Risk Control、AdaFace / QMagFace 等已发表工作。",
           size=10.8, color=MUTED, va="top")

    png = ROOT / "figures" / "algorithm_extension_plan_20261218.png"
    svg = ROOT / "figures" / "algorithm_extension_plan_20261218.svg"
    c.save(str(png))
    c.save(str(svg))
    return c.qa()


if __name__ == "__main__":
    result = build()
    raise SystemExit(0 if not (result["overlaps"] or result["outside"] or result["glyphs"]) else 1)
