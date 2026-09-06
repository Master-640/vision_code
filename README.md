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
