# GlassID — 可靠性感知的本地人脸身份解析原型

GlassID 是一个可复现的 PC 端人脸识别软件原型。它复用冻结的 YuNet、五点对齐与
MobileFaceNet 主干，以每个身份一个归一化原型建立本地身份库，再用最高相似度
$s_1$ 与候选间隔 $m=s_1-s_2$ 决定是否接受。证据不足时不报姓名：单帧不确定时可按
两帧协议暂缓，再融合判定；仍不可靠则返回 `ABSTAIN`。

> **当前是 CPU 软件原型，不是已经集成到智能眼镜的产品。** 成像、BLE、供电和
> ARM64 的证据均为条件仿真或虚拟目标，不是相机、手机、电池、射频或整机实测。

![GlassID 总体架构](figures/fig1_glassid_architecture.png)

## 四部分导航

| 部分 | 内容 | 入口 |
|---|---|---|
| 01 背景与指标 | 问题、总体架构、Top-1／TAR／FAR 口径、论文与工作总目录 | [docs/01_背景与指标](docs/01_背景与指标/README.md) |
| 02 软件与算法 | 识别主链、可靠性决策、原型库、效率、扩大复核和软件落地验证 | [docs/02_软件与算法](docs/02_软件与算法/README.md) |
| 03 硬件与仿真 | 成像退化、曝光策略、BLE／供电、ARM64 虚拟目标和条件边界 | [docs/03_硬件与仿真](docs/03_硬件与仿真/README.md) |
| 04 自定义章节 | 代码与 NAS 交付情况 | [docs/04_自定义章节](docs/04_自定义章节/README.md) |

四部分对应组会汇报 slide 的四个章节。每部分入口都列出该章的文档、主图、代码与结果。

## 快速开始

以下命令在仓库根目录执行（Windows、Python 3.12）：

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe src/scripts/download_assets.py
.venv/Scripts/python.exe src/scripts/demo_reliable.py
.venv/Scripts/python.exe -m unittest discover -s src/tests -v
```

模型和示例图由 `src/scripts/download_assets.py` 下载，默认位于被 Git 忽略的
`assets/`。定量实验需要 `data/lfw_full.parquet`（13,233 张、5,749 人）；LFW 原始
数据不随仓库分发，`data/` 由使用者自备。

## 仓库结构

```text
vision_code/
├─ README.md · LICENSE · CITATION.cff · requirements.txt · .gitignore
├─ src/
│  ├─ face_demo/       可复用实现：检测、对齐、嵌入、原型库、决策与仿真模块
│  ├─ scripts/         可复现实验入口
│  └─ tests/           99 项回归测试
├─ docs/               按 slide 四部分组织的文档与预注册
├─ figures/            主图、历史图与生成脚本
├─ outputs/            核心结果、审计与哈希；原始大件不入 Git
└─ slides/             最终汇报稿及源文件
```

![vision_code 文件夹结构示意](figures/vision_code_folder_tree_20261219.png)

图中展开 `src/` 的三个子目录和 `docs/` 的四章；灰色虚线框表示仅保留在本地与
NAS 完整副本中的内容，不进入 Git。颜色仅用于区分五个一级目录。

## 结果与边界

主协议为人物隔离的 LFW 留出集：干净输入下 FP32 闭环 Top-1 为 **305/306**、TAR
**303/306**、FAR **16/304**、检出 **610/610**。扩大身份、负结果、失败尝试、条件
仿真和未完成事项都保留在报告中；各项结论只能在其数据与条件下解读。详细口径见
[指标与数据划分](docs/01_背景与指标/main_metrics_and_data_split.md)，完整实验索引见
[工作成果目录](docs/01_背景与指标/completed_work_catalog_20261219.md)。

## 交付、许可与引用

- 版本管理以 GitHub 仓库为准；完整项目目录（含 `data/`、`assets/`、原始
  `outputs/` 大件与 `.venv/`）已归档到 NAS 的
  `Z:\个人文件夹\刘睿涵\vision_code`，见
  [04 自定义章节](docs/04_自定义章节/README.md)。
- 许可见 [LICENSE](LICENSE)；引用见 [CITATION.cff](CITATION.cff)。
- 当前汇报稿：[slides/GlassID_工作汇报_20261219.pptx](slides/GlassID_工作汇报_20261219.pptx)。
