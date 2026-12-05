# vpipe-analysis

## 项目背景

在 Apple Silicon 上跑生成式 AI，会遇到一组和 NVIDIA 生态完全不同的约束：

- **统一内存，没有独立显存**：权重、KV cache、激活和系统共享同一块 RAM；超过物理内存就进入压缩器/swap。
- **没有 CUDA/cuBLAS**：GEMM、attention、量化矩阵乘都必须自己实现。
- **硬件代际差异大**：M4 及更早没有硬件矩阵单元，M5 有 `matmul2d`/NAX；走错路径可能更慢。
- **ANE 与 GPU 并存**：某些负载（FFN、QKV）放 ANE 更快，某些放 GPU 更快。
- **无风扇机器会降频**：A/B 测试的绝对值不可信，必须交错测量。

[VPIPE](https://github.com/tgo-app-dev/vpipe) 是针对这些约束设计的本地多模态 AI 运行时：C++20 + Metal Shading Language，自研 `metal-compute` 后端，生成式模型的前向不经过 MLX、MPS 或 PyTorch。它支持文本/图像/视频/音频流水线，能在 16 GB Mac 上运行 12B/35B 级模型。

VPIPE 的源码约 60 万行，其中 `generative-models/` 占一半以上，`gpu-kernels/metal/` 约 7 万行。复杂度中心不在图运行时，而在模型实现、量化/流式与手写 Metal 内核。

## 本项目做什么

从源码出发，按性能主线逐层拆解 VPIPE：

- **不是官方文档的翻译**——README 已有的安装/用法不再重复；
- **不是 API 手册**——聚焦"为什么这样实现"以及"性能上的代价与收益"；
- **可点击直达源码行号**——每个引用链接到 submodule 中固定 commit 的精确行；
- **保留负结果**——不仅写什么赢了，也写什么输了、为什么、在什么条件下可能赢。

## 快速开始

```bash
git clone --recurse-submodules https://github.com/chen3feng/vpipe-analysis.git
cd vpipe-analysis
```

源码通过 git submodule 引入，固定在文档生成时的 commit。在 VS Code 中打开，`Cmd/Ctrl + 点击` 代码引用即可跳转到对应行。

## 文档索引

| # | 文档 | 内容 |
|---|------|------|
| 1 | [项目背景与概述](docs/01-项目背景与概述.md) | VPIPE 是什么、硬件约束、官方性能数字、六个设计原则、分析边界 |
| 2 | [整体架构与数据流](docs/02-整体架构与数据流.md) | 分层架构、控制平面/数据平面、Stage 生命周期、一次生成的完整旅程 |
| 3 | [代码结构与构建系统](docs/03-代码结构与构建系统.md) | 仓库布局、CMake 决策、Metal 内核两种构建模式、插件 ABI、注释文化 |
| 4 | [图运行时与调度](docs/04-图运行时与调度.md) | 协程线程池、Stage Driver、InitBarrier、OportBuffer、内存计划、资源计划 |
| 5 | [Metal 计算后端](docs/05-Metal计算后端.md) | MetalCompute、heap、SharedBuffer、MemoryBudget、命令缓冲切分、并发编码、wired pool |
| 6 | [GEMM 与量化内核](docs/06-GEMM与量化内核.md) | dense/mma/steel GEMM、tile 选择、Split-K、affine QMM/QMV、动态 int8、融合 SwiGLU |
| 7 | [注意力与 KV Cache](docs/07-注意力与KV-Cache.md) | online softmax、steel/NAX/mma flash、paged KV、GQA decode、Sol-Attn、局部窗口 |
| 8 | [权重加载、量化与流式](docs/08-权重加载量化与流式.md) | WeightSet 去重、Mapped/Copied、pread 流式、affine 量化、块驻留、wired pool、MoE 缓存 |
| 9 | [多模态流水线与硬件协同](docs/09-多模态流水线与硬件协同.md) | 图的硬件分工、ANE 行切分、TP overlap、媒体零拷贝、accel bag、流式音频分离 |
| 10 | [性能可观测性与自动调优](docs/10-性能可观测性与自动调优.md) | PerfEvent、FLOP/s 表、GPU 遥测、SoC activity、交错投票、session 答案缓存 |
| 11 | [性能优化技巧总结](docs/11-性能优化技巧总结.md) | 十条原则、被否决的做法、按层检查清单、如何复用到别的项目 |
| 12 | [总结与工程启示](docs/12-总结与工程启示.md) | 取舍账本、对系统构建者的启示、设计边界、阅读路线 |

## 文档特点

- **精确行号**：每个代码引用形如 `[file:123](vpipe/path/to/file#L123)`，可点击直接跳转；
- **可验证**：所有行号基于 submodule 中的固定 commit，不会溯源失效；
- **实测数字**：尽量引用源码注释中的芯片、形状与测量条件，而不是泛泛而谈；
- **负结果**：记录被否决的方案与原因，避免重复实验；
- **架构图**：ASCII 流程图、调用链、分层关系，无需外部工具即可阅读。

## 这些文档是如何生成的

### 探索

按照人类分析代码的路径，系统性地阅读代码：

1. **确定分析角度**——每篇文档围绕一个核心问题（"一个 Beat 如何变成 GPU dispatch？""权重如何从磁盘到 GPU？"）；
2. **逐层探索**——从入口点开始跟踪调用链，找到关键类/函数后读取具体实现；
3. **回到源头**——文档中的行号通过 `grep -n` / `sed -n` 精确查找，不靠推测；
4. **交叉验证**——性能数字尽量与源码注释、README、`docs/` 原文对照。

### 生成

1. **代码引用可点击**——每个关键类、函数、常量后附 `[file:line](path#L行号)`；
2. **架构图**——ASCII 流程图、调用链、层次关系；
3. **交叉引用**——文档间互相链接，形成体系；
4. **每章末尾有性能要点表**——把机制、收益、边界放在一张表里。

### 版本锁定

`vpipe/` 作为 git submodule，固定在文档生成时的 commit：

```
fa556eb8c0aa6f0801c75f1fdafd0ffdc63b81af  (2026-12-02)
```

这保证了：

- 所有行号永久有效；
- 查看者可以在 GitHub 上看到**文档引用的那个版本的**源码；
- 后续更新时，只需更新 submodule 指针并检查差异。

## 更新到新版本

```bash
cd vpipe-analysis
cd vpipe && git fetch origin && git checkout <new-commit> && cd ..
git add vpipe
# 对比新旧版本差异，更新文档中的行号与结论
git commit -m "Update vpipe submodule to <new-commit>"
```

> **注意**：`docs/index.md` 是 GitHub Pages 的入口页面，Jekyll 构建时会将其生成为 `index.html`。缺少此文件会导致站点根路径 404。新增文档时无需动它，但不要删除。

## 创建 GitHub Pages 检查清单

首次部署或迁移仓库时，确认以下文件齐全：

```
docs/
├── index.md          # ★ 必须：首页，Jekyll 生成 index.html
├── _config.yml       # ★ 必须：Jekyll 配置（remote_theme, url 等）
├── 01-xxx.md         # 分析文档（需要有 YAML frontmatter: title + nav_order）
├── 02-xxx.md
└── ...
```

`.github/workflows/deploy.yml` 中的 link rewrite step 需要注意：

- `sed` 的匹配模式要与文档中的链接格式一致（本项目为 `](../vpipe/`）；
- submodule 路径变更时需要同步更新；
- `submodules: false` 加速 checkout（只需 submodule 的 commit hash）。

## 贡献

欢迎提交 PR 修正错误或补充新内容。请确保引用的行号与当前 submodule 版本一致。

## 许可

本项目仅用于学习与研究。VPIPE 的源码版权归其作者所有，请遵循上游仓库的许可协议。
