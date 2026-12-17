"""Generate the two editable FigureSpec architecture diagrams."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "figures" / "specs"
FIGURES = ROOT / "figures"
RENDERER = Path.home() / ".dsh" / "skills" / "figure-spec" / "scripts" / "figure_renderer.py"
FONT = "Microsoft YaHei, Noto Sans SC, sans-serif"

# Roles, not decoration: teal = frozen pretrained perception; indigo = new
# prototype memory; orange = new reliability layer; green/grey = decisions.
C = {
    "ink": "#0F172A", "muted": "#475569",
    "teal_fill": "#E6FFFA", "teal_stroke": "#0D9488",
    "indigo_fill": "#EEF2FF", "indigo_stroke": "#4F46E5",
    "orange_fill": "#FFF7ED", "orange_soft": "#FFEDD5", "orange_stroke": "#C2410C",
    "green_fill": "#DCFCE7", "green_stroke": "#15803D",
    "neutral_fill": "#F1F5F9", "neutral_stroke": "#64748B",
}


def node(id, label, x, y, w, h, *, fill="#FFFFFF", stroke="#94A3B8", text=None,
         fs=22, sublabel=None, shape="rounded"):
    return {"id": id, "label": label, "x": x, "y": y, "width": w, "height": h,
            "shape": shape, "fill": fill, "stroke": stroke, "text_color": text or C["ink"],
            "font_size": fs, **({"sublabel": sublabel} if sublabel else {})}


def edge(a, b, **kw):
    return {"from": a, "to": b, "thickness": 2, **kw}


def label(text, x, y, *, size=22, color="#334155", anchor="start"):
    return {"text": text, "x": x, "y": y, "font_size": size, "color": color, "anchor": anchor}


def architecture():
    nodes = [
        # Frozen perception backbone.
        node("input", "输入帧", 118, 162, 176, 84, fill=C["teal_fill"], stroke=C["teal_stroke"]),
        node("detect", "YuNet 检测\n框 + 5 个关键点", 354, 162, 226, 92, fill=C["teal_fill"], stroke=C["teal_stroke"], fs=21),
        node("align", "五点对齐\n112 × 112", 624, 162, 206, 92, fill=C["teal_fill"], stroke=C["teal_stroke"], fs=22),
        node("embed", "MobileFaceNet\n512 维 L2 嵌入", 906, 162, 256, 92, fill=C["teal_fill"], stroke=C["teal_stroke"], fs=22),
        # New memory and resolver.
        node("vault", "身份原型库 · SQLite\n每人 1 个原型 + 观测计数", 1350, 162, 360, 92,
             fill=C["indigo_fill"], stroke=C["indigo_stroke"], fs=21, text="#1E1B4B"),
        node("score", "① 原型相似度评分\n得到 s₁、s₂ 与间隔 m = s₁ − s₂", 1320, 360, 400, 104,
             fill=C["orange_fill"], stroke=C["orange_stroke"], fs=21, text="#7C2D12"),
        node("gate1", "② 首帧可靠性门\ns₁ ≥ τ  且  m ≥ γ", 1320, 518, 400, 100,
             fill=C["orange_soft"], stroke=C["orange_stroke"], fs=23, text="#7C2D12"),
        node("accept1", "IDENTIFIED\n识别成功\n仅用 1 帧", 1620, 518, 170, 112,
             fill=C["green_fill"], stroke=C["green_stroke"], fs=20, text="#14532D"),
        node("defer", "③ DEFER · 证据不足\n暂不报姓名，请求下一帧", 1320, 686, 400, 96,
             fill=C["orange_fill"], stroke=C["orange_stroke"], fs=22, text="#7C2D12"),
        node("fuse", "④ 两帧证据融合\n归一化均值 → 重打分", 1040, 836, 360, 100,
             fill=C["orange_soft"], stroke=C["orange_stroke"], fs=22, text="#7C2D12", sublabel="仅首帧未过门时触发"),
        node("gate2", "⑤ 融合门\ns₁ ≥ τ_f  且  m ≥ γ_f", 1040, 1002, 400, 92,
             fill=C["orange_soft"], stroke=C["orange_stroke"], fs=22, text="#7C2D12"),
        node("accept2", "IDENTIFIED\n识别成功\n用 2 帧", 806, 1124, 245, 94,
             fill=C["green_fill"], stroke=C["green_stroke"], fs=20, text="#14532D"),
        node("abstain", "ABSTAIN\n不输出姓名\n最多 2 帧", 1238, 1124, 270, 94,
             fill=C["neutral_fill"], stroke=C["neutral_stroke"], fs=20, text="#334155"),
        # Static design-principle cards balance the lower-left area.
        node("p1", "主干冻结 · CPU ONNX 推理\n不更新预训练权重，不占 GPU", 250, 428, 390, 86,
             fill="#F8FAFC", stroke="#CBD5E1", fs=19, text="#334155"),
        node("p2", "原型记忆 · 每人 1 个原型\n原始嵌入不落库，注册越多越省", 250, 548, 390, 86,
             fill="#F8FAFC", stroke="#CBD5E1", fs=19, text="#334155"),
        node("p3", "默认不猜 · 证据不足即弃权\n低可信才请求第 2 帧，不硬猜", 250, 668, 390, 86,
             fill="#F8FAFC", stroke="#CBD5E1", fs=19, text="#334155"),
    ]
    edges = [
        edge("input", "detect", color=C["teal_stroke"], thickness=3),
        edge("detect", "align", color=C["teal_stroke"], thickness=3),
        edge("align", "embed", color=C["teal_stroke"], thickness=3),
        edge("embed", "vault", label="注册观测", color=C["indigo_stroke"], thickness=3),
        edge("embed", "score", label="查询嵌入", color=C["orange_stroke"], thickness=3),
        edge("vault", "score", label="读取原型", color=C["indigo_stroke"], thickness=3),
        edge("score", "gate1", color=C["orange_stroke"], thickness=3),
        edge("gate1", "accept1", color=C["green_stroke"], thickness=3),
        edge("gate1", "defer", label="未通过", color=C["orange_stroke"], thickness=3),
        edge("defer", "fuse", label="请求第 2 帧", color=C["orange_stroke"], thickness=3),
        edge("embed", "fuse", label="下一帧特征（按需）", style="dashed", color=C["orange_stroke"], thickness=3),
        edge("fuse", "gate2", color=C["orange_stroke"], thickness=3),
        edge("gate2", "accept2", color=C["green_stroke"], thickness=3),
        edge("gate2", "abstain", color=C["neutral_stroke"], thickness=3),
    ]
    groups = [
        {"node_ids": ["input", "detect", "align", "embed"], "fill": "#F0FDFA", "stroke": "#99F6E4", "padding": 28},
        {"node_ids": ["vault"], "fill": "#F5F3FF", "stroke": "#C4B5FD", "padding": 24},
        {"node_ids": ["score", "gate1", "defer", "fuse", "gate2"], "fill": "#FFFBF5", "stroke": "#FED7AA", "padding": 26},
    ]
    labels = [
        label("01  感知主干 · 预训练 ONNX，权重冻结", 36, 66, color="#0F766E", size=23),
        label("02  身份记忆", 1178, 66, color="#4338CA", size=23),
        label("03  可靠性感知解析 · 本工作新增", 42, 306, color="#C2410C", size=23),
        label("设计不变量", 42, 372, color="#334155", size=23),
    ]
    return {"title": "GlassID reliability-aware identity resolution architecture", "canvas": {"width": 1740, "height": 1210},
            "style": {"font_family": FONT, "font_size": 22, "bg_color": "#FFFFFF"},
            "nodes": nodes, "edges": edges, "groups": groups, "labels": labels}


def decision_flow():
    nodes = [
        node("frame", "第 1 帧观测\n检测 → 对齐 → 512 维嵌入", 260, 112, 330, 92, fill=C["teal_fill"], stroke=C["teal_stroke"], fs=22),
        node("score1", "原型库余弦评分\ns₁, s₂, m = s₁ − s₂", 260, 255, 330, 92, fill=C["orange_fill"], stroke=C["orange_stroke"], fs=22, text="#7C2D12"),
        node("gate", "可靠性门\ns₁ ≥ τ  且  m ≥ γ ？", 260, 400, 330, 100, fill=C["orange_soft"], stroke=C["orange_stroke"], fs=22, text="#7C2D12"),
        node("ok1", "IDENTIFIED\n报出 top-1 姓名 · 1 帧", 760, 400, 340, 96, fill=C["green_fill"], stroke=C["green_stroke"], fs=22, text="#14532D"),
        node("defer", "DEFER\n证据不足，暂不报姓名", 260, 550, 330, 86, fill=C["orange_fill"], stroke=C["orange_stroke"], fs=22, text="#7C2D12"),
        node("frame2", "第 2 帧观测\n只新增一次嵌入", 760, 550, 340, 86, fill=C["teal_fill"], stroke=C["teal_stroke"], fs=22),
        node("fuse", "证据融合 → 重打分\n均值嵌入先 L2 归一化，再取 top-1 / margin", 470, 700, 500, 104, fill=C["orange_soft"], stroke=C["orange_stroke"], fs=22, text="#7C2D12"),
        node("gate2", "融合可靠性门\ns₁ ≥ τ_f  且  m ≥ γ_f ？", 260, 880, 370, 100, fill=C["orange_soft"], stroke=C["orange_stroke"], fs=22, text="#7C2D12"),
        node("known", "IDENTIFIED\n报出 top-1 姓名 · 2 帧", 770, 880, 340, 92, fill=C["green_fill"], stroke=C["green_stroke"], fs=22, text="#14532D"),
        node("unk", "ABSTAIN\n不报姓名，请对方确认", 770, 1000, 340, 92, fill=C["neutral_fill"], stroke=C["neutral_stroke"], fs=22, text="#334155"),
    ]
    edges = [
        edge("frame", "score1", color=C["teal_stroke"], thickness=3),
        edge("score1", "gate", color=C["orange_stroke"], thickness=3),
        edge("gate", "ok1", label="通过", color=C["green_stroke"], thickness=3),
        edge("gate", "defer", label="未通过", color=C["orange_stroke"], thickness=3),
        edge("defer", "frame2", label="继续采集", color=C["teal_stroke"], thickness=3),
        edge("frame2", "fuse", color=C["teal_stroke"], thickness=3),
        edge("fuse", "gate2", color=C["orange_stroke"], thickness=3),
        edge("gate2", "known", label="通过", color=C["green_stroke"], thickness=3),
        edge("gate2", "unk", label="未通过", color=C["neutral_stroke"], thickness=3),
    ]
    labels = [
        label("帧预算 = 1 → 2；通过门控即结束；证据不足永不硬猜", 40, 54, color="#0F172A", size=24),
        label("预先冻结的原则", 1150, 112, color="#475569", size=22),
        label("• 仅用 s₁ 与候选间隔 m", 1150, 166, color="#334155", size=21),
        label("• 阈值只在独立校准集选择", 1150, 220, color="#334155", size=21),
        label("• 未过门只表示存疑，非陌生人", 1150, 274, color="#334155", size=21),
        label("• 单帧与融合门限独立校准", 1150, 328, color="#334155", size=21),
        label("延迟只在不确定时发生", 1150, 450, color="#C2410C", size=23),
        label("首帧通过 → 立即输出姓名", 1150, 496, color="#15803D", size=21),
        label("首帧未过 → 请求第 2 帧", 1150, 542, color="#C2410C", size=21),
        label("预算耗尽 → ABSTAIN", 1150, 588, color="#475569", size=21),
    ]
    return {"title": "Deferred reliability-aware resolution", "canvas": {"width": 1580, "height": 1110},
            "style": {"font_family": FONT, "font_size": 22, "bg_color": "#FFFFFF"},
            "nodes": nodes, "edges": edges, "groups": [], "labels": labels}
def main():
    SPECS.mkdir(parents=True, exist_ok=True)
    for name, spec in (("fig1_glassid_architecture", architecture()),
                       ("fig2_reliability_flow", decision_flow())):
        spec_path = SPECS / f"{name}.json"
        spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
        subprocess.run([sys.executable, str(RENDERER), "render", str(spec_path),
                        "--output", str(FIGURES / f"{name}.svg")], check=True)
        print("rendered", name)


if __name__ == "__main__":
    main()
