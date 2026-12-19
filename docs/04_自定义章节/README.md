# 04 自定义章节：代码与 NAS 交付情况

本部分对应 slide 的“自定义章节”，记录代码与资料的交付位置及组织方式。

## GitHub

- 代码仓库：[Master-640/vision_code](https://github.com/Master-640/vision_code)。
- 统一入口：[根目录 README](../../README.md)，包括项目定位、快速开始和四部分导航。
- 组织形式：可复用实现在 `src/face_demo/`，实验入口在 `src/scripts/`，测试在
  `src/tests/`；文档按 slide 四部分放在 `docs/`，主图在 `figures/`，核心证据在
  `outputs/`，最终汇报稿在 `slides/`。

## NAS

完整项目文件夹已归档到 NAS 的 `Z:\个人文件夹\刘睿涵\vision_code`。该副本保留
`.git/`、`.venv/`、`assets/`、`data/` 和 `outputs/` 原始大件；GitHub 负责规范
版本，文档和 slide 的版本入口分别是仓库的 [`docs/`](../README.md) 与
[`slides/`](../../slides/README.md)。
