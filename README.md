# vision_code — 端侧人脸识别 Demo

本地可跑的人脸识别 demo，流程与答辩口径一致：

```
输入照片 → 人脸检测(YuNet) → 5 点对齐(112×112) → MobileFaceNet 512 维特征
→ 余弦相似度比对注册库 → 输出"是谁 + 分数"（低于阈值判为陌生人）
```

对应项目架构中的"手机端向量转化 + 云端匹配"链路：检测/对齐/特征在本地（`src/face_demo`），
特征库用 **SQLite**（`face_db.sqlite3`，表 `face_entries(name, source, embedding BLOB)`）模拟云端
PostgreSQL 特征库；匹配是全库余弦扫描（对应答辩口径：小规模全扫，规模化换 pgvector/FAISS 做 ANN）。

## 安装

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/download_assets.py   # 拉测试图 + 模型（不入库）
```

素材说明（assets/images，来自 face_recognition 官方示例）：
- Barack Obama：obama.jpg / obama2.jpg / obama_small.jpg / obama-240p / 480p / 720p / 1080p
- Joe Biden：biden.jpg
- Lin-Manuel Miranda：lin-manuel-miranda.png
- Alex Lacamoire：alex-lacamoire.png（未注册，用于"陌生人"测试）
- two_people.jpg（双人图，测多脸标注）

模型说明（assets/models）：
- `face_detection_yunet_2023mar.onnx`：OpenCV Zoo YuNet 人脸检测（~0.2 MB）
- `mobilefacenet.onnx`：InsightFace buffalo_s 的 w600k_mbf（~13 MB），112×112 → 512 维

## 运行

```bash
# 1) M3-M5 联测：检测 → 对齐 → 特征 → 相似度矩阵
.venv/Scripts/python scripts/test_pipeline.py

# 2) 端到端 demo：注册 Obama/Biden/Lin-Manuel → 识别新照片 → 双人图标注
.venv/Scripts/python scripts/demo.py
```

输出在 `output/`：`detect_*.jpg`（检测画框）、`aligned_*.jpg`（对齐人脸）、
`demo_result.jpg`（双人图标注识别结果）。

## 实测结果

| 查询图 | 识别结果 | 分数 | 说明 |
|---|---|---|---|
| obama2.jpg | Barack Obama | 0.587 | 同人跨图 |
| obama-240p.jpg | Barack Obama | 0.912 | 低分辨率鲁棒性 |
| obama-1080p.jpg | Barack Obama | 0.950 | 高分辨率 |
| alex-lacamoire.png | UNKNOWN | 0.002 | 未注册陌生人，低于阈值被拒 |

同人相似度 ≈ 0.59~0.95，不同人全部 < 0.15，分离清晰。默认阈值 `MATCH_THRESHOLD = 0.4`（见 `src/face_demo/config.py`）。

## 大规模统计试验（LFW，200 人 × 3 张）

数据：LFW（真实人脸数据集，13233 张 / 5749 人）。协议：每人第 1 张注册（共 200 人入库），
第 2、3 张作 probe（共 400 张），1:N 全库比对。

```bash
# 先下载 LFW parquet（188MB，hf-mirror）到 data/lfw_full.parquet，然后：
.venv/Scripts/python scripts/benchmark_lfw.py
# 报告: output/benchmark_lfw_report.txt, 明细: output/benchmark_lfw_probes.csv
```

| 分数分布 | Genuine(同人) | Impostor(异人最高分) |
|---|---|---|
| mean | 0.519 | 0.208 |
| median | 0.524 | 0.203 |
| p5 / p95 | 0.282 / 0.718 | 0.157 / 0.271 |
| max | 0.836 | 0.327 |

- **top-1 识别率（无阈值 argmax）= 98.0%（392/400）**
- 阈值扫描：t=0.25 → Acc 0.990（FAR 0.125 / FRR 0.8%）；t=0.30 → Acc 0.958（FAR 0 / FRR 4.3%）
- 默认 0.4 在 demo 精选图上合适；在 LFW 非受控图上偏严（FRR 13.8%），
  推荐工作点 **0.25~0.30**（FAR≈0，FRR 0.8~4.3%）

结论：同人/异人分数分布分离清晰（中位 0.52 vs 0.20），1:N 识别率 98%；调阈值即可在
"少拒识（FRR）"和"零误识（FAR）"之间选择工作点。

## 模块结构

```
src/face_demo/
├── config.py       # 路径 / 模型名 / 阈值
├── detector.py     # YuNet 检测（框 + 5 关键点）
├── aligner.py      # 5 点 → ArcFace 模板 112×112
├── embedder.py     # MobileFaceNet 512 维 L2 归一化
├── registry.py     # 注册库（SQLite：name + source + embedding BLOB）
└── matcher.py      # 余弦相似度 + 阈值判定（全库扫描）
```

> 注意：landmark 顺序与预处理口径（(x-127.5)/127.5）已在真实图片上验证，修改需回归相似度矩阵。
