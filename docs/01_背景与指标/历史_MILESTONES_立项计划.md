# Vision Code — 人脸识别端侧 Demo 里程碑方案

> 目标：在本地搓一个可跑的人脸识别 demo，流程与答辩口径一致：
> 输入照片 → 人脸检测 → 5 点对齐 → 像素预处理 → MobileFaceNet 特征提取（512 维）
> → 余弦相似度比对注册库 → 输出"是谁 + 相似度"
> 仓库：github.com/Master-640/vision_code（全新实现，不沿用旧代码）

## 环境事实（已确认）

- Windows / Python 3.12.10 / pip 25.0.1
- git 2.53、gh 2.92 已登录 Master-640（token 有效）
- 依赖计划：onnxruntime + opencv-python + numpy（+ matplotlib 可选，仅可视化）
- ⚠️ 已知风险：直连 github.com:443 失败（git clone 不通），模型/图片下载可能需要代理或换源，M2 专门处理

## 里程碑

### M1 环境与仓库初始化
- [ ] 解决 github 连通性（代理 / gh 凭据 / 换协议）
- [ ] clone 空仓库到 `D:\code_in_vscode\vision_code`
- [ ] `python -m venv .venv`，安装依赖并导出 requirements.txt
- [ ] 建目录骨架：`src/face_demo/`、`assets/models/`、`assets/images/`、`scripts/`
- ✅ 验收：仓库克隆成功、venv 可 import onnxruntime/cv2

### M2 素材与模型下载脚本
- [ ] 写 `scripts/download_assets.py`：测试人脸图片（Obama/Biden 等多张，便于 enroll + 识别）+ 模型（YuNet 检测 ONNX ~0.2MB、MobileFaceNet 特征 ONNX 数 MB）
- [ ] `.gitignore` 排除模型/venv/大图；assets 由脚本拉取，不入库
- ✅ 验收：离线目录里检测模型、特征模型、≥5 张测试图齐全

### M3 人脸检测模块（src/face_demo/detector.py）
- [ ] YuNet ONNX 推理：输入 BGR 图 → 人脸框 + 5 关键点 + 置信度
- [ ] visualize：在原图画框画点存到 `output/`
- ✅ 验收：能框出样例图所有人脸，置信度正常

### M4 人脸对齐模块（src/face_demo/aligner.py）
- [ ] 5 点关键点 → 仿射变换（ArcFace 模板：眼/鼻/嘴角）→ 112×112
- [ ] 与检测模块解耦：输入任意 5 点即可对齐
- ✅ 验收：对齐输出尺寸恒为 112×112，人眼基本水平

### M5 特征提取模块（src/face_demo/embedder.py）
- [ ] MobileFaceNet ONNX 前向：像素预处理（float32 → /255 → 归一化）→ 512 维 → L2 归一化
- [ ] 封装 `embed(image_bgr) -> np.ndarray[512]`
- ✅ 验收：同一人多张照片余弦相似度 > 0.6；不同人 < 0.4（阈值待实测标定）

### M6 注册库与比对匹配（src/face_demo/registry.py + matcher.py）
- [ ] 注册库：JSON 持久化 `{name: [512 维向量列表]}`，支持 enroll/identify/list/delete
- [ ] 匹配：余弦相似度 + 阈值判定，返回 top-1 与分数
- ✅ 验收：注册 Obama/Biden 后，新照片能认出对应的人；陌生人能正确判"不认识"

### M7 端到端 demo 与推送
- [ ] `scripts/demo.py`：一键 enroll（用 2 人的注册照）→ identify（用各自新照片 + 1 张陌生人）
- [ ] README.md：架构说明（对应大创答辩口径）、安装、运行、结果示例
- [ ] 整理输出样例图到 `output/`
- [ ] git 提交并 push 到 Master-640/vision_code
- ✅ 验收：demo 全流程可复现，仓库代码与 README 完整

## 代码结构（目标形态）

```
vision_code/
├── README.md
├── requirements.txt
├── .gitignore
├── src/face_demo/
│   ├── __init__.py
│   ├── config.py        # 路径/阈值/模型名常量
│   ├── detector.py      # YuNet 检测
│   ├── aligner.py       # 5 点 → 112×112
│   ├── embedder.py      # MobileFaceNet 512 维
│   ├── registry.py      # 注册库 JSON
│   └── matcher.py       # 余弦比对
├── assets/
│   ├── models/          # gitignore（脚本下载）
│   └── images/          # 测试人脸（脚本下载）
├── scripts/
│   ├── download_assets.py
│   └── demo.py
└── output/              # 可视化结果
```

## 各里程碑验收通过标准（统一）

- 每步有可运行脚本/函数 + 一条命令能验证
- 关键数字（相似度/阈值）记录到 README 或 output 样例
- M3 起所有模块在 venv 下可 `python -m` 或 import 复现
