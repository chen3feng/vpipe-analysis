---
title: GEMM 与量化矩阵乘内核
nav_order: 7
---

# GEMM 与量化矩阵乘内核

Transformer 的绝大部分 FLOPs 落在矩阵乘上。VPIPE 没有 cuBLAS，也没有 MLX 的运行时，所以它必须自己准备一整套 GEMM：稠密 f16/bf16、4-bit/8-bit 仿射量化、动态 int8、Split-K、融合 SwiGLU，以及解码期的 GEMV。这一章按"什么形状走哪条路径"来组织，重点解释每条路径为什么存在、在哪些形状上赢，以及代价是什么。

## 1. 内核地图：先看形状，再看硬件

VPIPE 的矩阵乘选择不是一张按模型写死的表，而是由三个维度决定：

| 维度 | 取值 | 决定 |
|---|---|---|
| **M（输出行数）** | 1 ~ 几十（decode）；数百到数千（prefill/DiT） | GEMV 还是 GEMM |
| **权重格式** | 稠密 f16/bf16；affine w4/w8；动态 int8 | 稠密 kernel / 量化 kernel / int8 路径 |
| **GPU 能力** | M4 及更早（无矩阵单元）；M5+（matmul2d/NAX） | steel（simdgroup_matrix）还是 matrix-core |

由此得到的主干：

```
M 很小 ──────────────────────────────> affine_qmv_*        （解码，带宽受限）
M 很大
 ├─ 权重稠密 ────────────────────────> dense_gemm_mma / dense_gemm（steel）
 ├─ 权重 affine w4/w8
 │    ├─ M5+ ──> dequant + dense_gemm_mma（矩阵单元）
 │    └─ M4  ──> affine_qmm_steel_*（steel BlockMMA）
 └─ 动态 int8（显式 opt-in）──────────> I8GemmContext（matmul2d + int8）
```

这张图里有两条"代际分叉"值得先记住：

- **矩阵单元不是免费的**。M5 的 `matmul2d` 在稠密 GEMM 上明显更快，但前提是先把 4-bit 权重反量化成稠密 f16/bf16 scratch。VPIPE 的做法是 prefill 时 dequant 一次、随后走矩阵单元；M4 则保留 steel 量化 GEMM，避免反量化的额外带宽（[metal-qwen-model.cc:1986-2035](../vpipe/generative-models/qwen3/metal-qwen-model.cc#L1986)）。
- **f16 与 bf16 是两套 metallib**。同一份 `.metal` 用 `VPIPE_ELT=half` 与 `VPIPE_ELT=bfloat` 各编译一次，调用方必须让库与 buffer 的元素类型匹配，否则位模式会被重新解释成垃圾（[i8-gemm.h:91-96](../vpipe/generative-models/shared/i8-gemm.h#L91)）。

## 2. 稠密 GEMM

### 2.1 `dense_gemm.metal`：正确性优先的基线

`dense_gemm.metal` 是一个经典的共享内存分块 GEMM：16×16 的输出块、16 深的 K 步、f16 存储 + f32 累加，M/N/K 的尾部用零填充处理（[dense_gemm.metal:1-12](../vpipe/gpu-kernels/metal/gemm/dense_gemm.metal#L1)、[dense_gemm.metal:27-35](../vpipe/gpu-kernels/metal/gemm/dense_gemm.metal#L27)）。注释直接说明它"correctness-first (not steel-tuned)"，主要服务 Qwen3-VL 视觉塔的稠密 Linear，视觉塔还不是性能关键路径。

它有一个容易被忽略但很重要的细节：行偏移用 `ulong` 而不是 `uint`。VAE 解码的 conv-GEMM 用 im2col 形式表达，`M*Kd` 在 2048×1536 输出、`Kd=9*256` 时会超过 2³²，32 位索引会回绕（[dense_gemm.metal:55-61](../vpipe/gpu-kernels/metal/gemm/dense_gemm.metal#L55)）。这是"形状变大后正确性先崩"的典型例子。

### 2.2 `dense_gemm_mma.metal`：M5 的矩阵单元路径

M5 及以后提供 Metal 4 的 `matmul2d`（`cooperative_tensor`）。`dense_gemm_mma.metal` 用一层 `dense_gemm_mma_impl<BM, BN, SG, TM, TN>` 把"每个 threadgroup 负责一个 `TM*BM × TN*BN` 区域、`SG` 个 simdgroup 合作完成一个 `BM×BN` tile"表达出来（[dense_gemm_mma.metal:1-18](../vpipe/gpu-kernels/metal/gemm/dense_gemm_mma.metal#L1)、[dense_gemm_mma.metal:37-43](../vpipe/gpu-kernels/metal/gemm/dense_gemm_mma.metal#L37)）。矩阵单元内部用 f32 累加、只在 store 时舍入一次，所以精度与 steel 路径一致。

生产 tile 的选择来自一次 M5 tile sweep，规则非常具体（[dense_gemm_mma.metal:112-123](../vpipe/gpu-kernels/metal/gemm/dense_gemm_mma.metal#L112)）：

| tile | simdgroups | 实测 | 适用 |
|---|---:|---|---|
| 128×128 | 8 | K ≤ 4096 时约 **13 TFLOP/s**，K 更深后退化 | 浅 K 投影 |
| 128×256 | 8 | 所有 K 约 **10.3 TFLOP/s**，非常稳定 | 深 K 投影（`down_proj`，K=ffn） |
| 64×64 | 4 | 参考实现 / 兜底 | 正确性测试、超安全回退 |
| 256×128、256×256/16 | — | 输给上面两个，未发布 | — |

模型层据此在 `K <= 4096` 时派发 `n128`，否则派发 `n128x256`（[metal-qwen-model.cc:2006-2012](../vpipe/generative-models/qwen3/metal-qwen-model.cc#L2006)）。规则本身被抽到 `mma-tile.h`，因为 qwen3 与 gemma4 有多个调用点，"tile 规则在两个模型族之间漂移"会变成无声的性能差异（[mma-tile.h:4-20](../vpipe/generative-models/shared/mma-tile.h#L4)）。

`mma_use_wide_tile` 里还记录了一个**负结果**：曾经想按 N 选择宽 tile，探针显示 1.07-1.22×，但那个探针先跑完 A 的所有轮次再跑 B，A 吸收了新分配 buffer 的首次触碰成本，两臂还处在不同的 SoC 功耗状态。真正交错测量后，128×256 在 M=1024 只有 0.85-0.95×，端到端 Qwen3.5-4B 甚至回归 7%。所以规则最终只保留 K 项（[mma-tile.h:27-56](../vpipe/generative-models/shared/mma-tile.h#L27)）。这段注释比结论更有价值：它说明了为什么 VPIPE 的调优代码反复强调"交错"。

两个生产 tile 还经过比特一致性验证：56M 输出、四种形状（含 ragged M/N）下完全相同，因为二者都把完整 K 作为动态收缩维度，只改变每个 threadgroup 拥有的输出列数。因此切换 tile 只需要 benchmark，不需要重跑 token-exactness（[mma-tile.h:10-18](../vpipe/generative-models/shared/mma-tile.h#L10)）。

### 2.3 软件 tiling：`tn2` 与 LoRA

`DGVT` 宏允许一个 threadgroup 计算 `TM×TN` 个 `BM×BN` tile，提高 x/W 的复用。实际发布的只有 `n128x256_tn2`：每个 threadgroup 算两个相邻的 128×256 N-tile，即 128×512 区域，x 切片只加载一次。在 Krea-2 的 K=6144、M≈4106 块投影上，它比普通 128×256 快 **1.14-1.19×**；但在 K=16384 的 `ff-down` 上会输，所以模型只在 `K ∈ [6144, 12288)` 路由到它（[dense_gemm_mma.metal:188-195](../vpipe/gpu-kernels/metal/gemm/dense_gemm_mma.metal#L188)）。

LoRA 的两个半边也复用同一套寄存器 tile：第一个 GEMM 在 store 前把累加器乘以强度 `s`，第二个 GEMM 直接在已有 `y` 上累加。注释解释了为什么缩放放在第一个：`t = x A^T` 是 `[M, rank]`，元素数远少于结果，缩放它最便宜；而 `s*(x A^T) B^T` 与先算完再缩放等价（[dense_gemm_mma.metal:197-214](../vpipe/gpu-kernels/metal/gemm/dense_gemm_mma.metal#L197)）。

## 3. 量化 prefill：steel QMM

### 3.1 为什么直接复用 MLX 的 steel

`affine_qmm_steel.metal` 的开头把动机写得很直白：自研的 affine QMM 在 **1.17× MLX** 处进入平台期，剩余差距来自 steel 手工调优的寄存器 tile 与 load 调度；与其重写，不如直接 vendored MLX 的 steel BlockMMA + BlockLoader，把量化部分（dequantize、QuantizedBlockLoader、`qmm_t_impl`）逐字复制，保证数学与打包布局完全一致（[affine_qmm_steel.metal:1-13](../vpipe/gpu-kernels/metal/quant/affine_qmm_steel.metal#L1)）。

基础 tile 是 32×32、`WM=WN=2`，group size 64、4-bit、f16 激活（[affine_qmm_steel.metal:15-23](../vpipe/gpu-kernels/metal/quant/affine_qmm_steel.metal#L15)）。`qmm_t_impl` 的累加类型是模板参数：默认 `float` 把 A/B fragment 加宽到 FP32 管道；`half` 让整个乘加留在 FP16 管道（M3/M4 上 ALU 速率 2×），代价是 K 方向的 f16 累加误差（[affine_qmm_steel.metal:66-70](../vpipe/gpu-kernels/metal/quant/affine_qmm_steel.metal#L66)）。

### 3.2 tile 的取舍：BM 32 / 64 / 128

| tile | 线程/simdgroup | 设计意图 | 实测 |
|---|---|---|---|
| BM=32 | 128 | 基础 tile | 小 M 的默认 |
| BM=64 | 128（tg `{32,2,2}`） | 每个反量化后的 `[BN,BK]` 权重 tile 服务两倍输出行，权重 code 重读与 per-FLOP dequant ALU 都减半 | M ≥ 128 的默认（[affine_qmm_steel.metal:261-268](../vpipe/gpu-kernels/metal/quant/affine_qmm_steel.metal#L261)） |
| BM=128 | 256（tg `{32,2,4}`） | 再减半 code 重读与 dequant | M4 Pro 上慢 **7-8%**；M 越大差距越小，M=19008 的 fused gate\|up 只慢 1.5%（[affine_qmm_steel.metal:291-309](../vpipe/gpu-kernels/metal/quant/affine_qmm_steel.metal#L291)） |
| BM=16 | — | 更小 tile | 所有 (M,K) 都最慢，未保留（[affine_qmm_steel.metal:254-259](../vpipe/gpu-kernels/metal/quant/affine_qmm_steel.metal#L254)） |

BM=128 的注释值得单独引用：这些 GEMM 在 M4 上是**计算/占用率受限，而不是权重带宽受限**，所以减少权重重读攻击的不是瓶颈；而 128 行/256 线程的 tile 把 threadgroup 数减半，降低了延迟隐藏能力。它仍然被保留为 opt-in（host 在 M ≥ 1024 时可选），理由不是"它在 M4 上快"，而是"在核更多的更大芯片上它可能赢，而笔记本测量无法判定"（[affine_qmm_steel.metal:303-307](../vpipe/gpu-kernels/metal/quant/affine_qmm_steel.metal#L303)）。这是 VPIPE 调优里反复出现的态度：**保留可测的分叉，而不是把当前机器的结论当成普遍真理**。

### 3.3 FP16 管道：`_acc16`

`_acc16` 入口把 simdgroup MMA 放在 half8x8 fragment 上，只有 f16 矩阵速率高于 f32 的 GPU 才值得。M4 Pro 的测量是 f16 **10.4** vs f32 **10.1 TFLOP/s**（+3%），而混合 f16+f32 反而只有 7.6；没有双倍速率/双发射的 f16 管道，所以它在 M4 上是性能中性的，且要付出精度代价（w4 golden 0.0456→0.0506，w8 0.0161→0.0290），因此保持 opt-in（[affine_qmm_steel.metal:333-340](../vpipe/gpu-kernels/metal/quant/affine_qmm_steel.metal#L333)、[metal-krea2-transformer.h:1034-1044](../vpipe/generative-models/krea2/metal-krea2-transformer.h#L1034)）。

### 3.4 融合 SwiGLU：把 epilogue 变成寄存器操作

MLP 的 `silu(gate) * up` 通常需要两个 GEMM 加一个逐元素 kernel。VPIPE 的做法是在加载权重时就把 gate/up **按输出特征交错**成 `[2*ffn, K]`：fused 行 `2g` 是 gate 特征 g，`2g+1` 是 up 特征 g。由于 BN 为偶数、8×8 simdgroup fragment 的列基址总是偶数，相邻两列正好落在同一个线程持有的两个累加器元素上，于是 `silu(gate)*up` 完全是寄存器局部的，不需要跨 lane shuffle，输出宽度也减半为 `[M, ffn]`（[affine_qmm_steel.metal:412-426](../vpipe/gpu-kernels/metal/quant/affine_qmm_steel.metal#L412)）。

这个融合 kernel 也有 BM 变体。BM=128 针对的是 DiT 里最大的 GEMM：`N = 2*FF = 32768`，此前唯一停留在 BM=32 的量化 tile，在 M=4106 时要把 fused gate|up 的 code 重读 `M/32 = 128` 次；BM=128 降到 `M/128 = 33` 次（[affine_qmm_steel.metal:593-599](../vpipe/gpu-kernels/metal/quant/affine_qmm_steel.metal#L593)）。Krea-2 的实际路由是 `M >= 1024` 才启用（[metal-krea2-transformer.cc:3881-3900](../vpipe/generative-models/krea2/metal-krea2-transformer.cc#L3881)）。

MoE 的 prefill 走另一条 grouped GEMM：`(token, expert)` 对先按专家计数排序、每段 padding 到 BM 行，每个 M-tile 只属于一个专家，权重 slab 直接偏移到该专家，于是 steel MMA 按专家读一次权重并保持满矩阵效率（[affine_qmm_steel.metal:744-750](../vpipe/gpu-kernels/metal/quant/affine_qmm_steel.metal#L744)）。

## 4. 解码 GEMV：带宽决定一切

解码时 M=1，矩阵乘退化成"读一遍权重、做一次点积"，性能由**权重读取带宽**决定，而不是 ALU。`affine_qmv.metal` 是 MLX `qmv_fast_impl` 的移植，专门处理 4-bit、group 64、f16 激活（[affine_qmv.metal:1-14](../vpipe/gpu-kernels/metal/quant/affine_qmv.metal#L1)）。

它的调优旋钮是 `RPS / PPT / NSG`（results-per-simdgroup、packs-per-thread、num-simdgroups）：更多 rows-per-simdgroup 与 packs-per-thread 意味着更多在途权重加载，用来隐藏 DRAM 延迟。默认值就是 MLX 的 qmv_fast（4/2/2），但 kernel 暴露了 `*_rNpM_sK` 入口，让 host 按 GPU 选（[affine_qmv.metal:252-261](../vpipe/gpu-kernels/metal/quant/affine_qmv.metal#L252)）。

几个针对解码热路径的变体：

| 变体 | 作用 | 收益 |
|---|---|---|
| `affine_qmv_w4g32_q40` | GGUF Q4_0 的对称量化：不读 bias buffer，`b = -8*scale` 在寄存器里算 | 权重读字节少约 **11%**（每 20 B block 省 2 B），位级一致（[affine_qmv.metal:403-408](../vpipe/gpu-kernels/metal/quant/affine_qmv.metal#L403)） |
| `affine_qmv_w4g64_add` | 把 residual 加进 matmul 的写回 | 每个 residual 少一个 dispatch + barrier（[affine_qmv.metal:425-428](../vpipe/gpu-kernels/metal/quant/affine_qmv.metal#L425)） |
| `affine_qmv_qkv_*` | Q/K/V 三个投影一次完成 | 少两次 kernel 启动与中间缓冲 |
| `affine_qmv_qkv_rms_*` | 先做 RMSNorm 再 QKV | 省掉一次读回与独立 norm kernel |
| `affine_qmv_gelu_mul_*` / `affine_qmv_swiglu_*` | GELU/SwiGLU 融合进 GEMV | 省掉逐元素 pass |
| `affine_gather_qmv_swiglu_*` / `_down_*` | MoE 专家 gather + 激活融合 | 解码期 MoE 的关键路径 |

这些融合的共同点是：**解码是 dispatch 延迟与带宽的竞争**。一个独立的逐元素 kernel 不仅要再读一遍中间结果，还要在命令缓冲里多一次启动/屏障；把它折进 GEMV 的写回，几乎总是划算的。

## 5. 动态 int8：一次显式的精度换速率

`I8GemmContext` 不是量化格式，而是一个**运行时决定是否把 f16/bf16 权重临时量化成 int8** 的上下文。它的注释把边界写得很清楚：

> LOSSY: int8 quantization, rel-L2 ~1e-2 per GEMM. Strictly OPT-IN and never part of a token-exact path.

每次调用的权重量化只多一遍权重读取，约占一个合格 GEMM 的 1-2%，所以没有持久内存成本，也能与所有已经产出 f16/bf16 权重的 checkpoint 组合（[i8-gemm.h:100-106](../vpipe/generative-models/shared/i8-gemm.h#L100)）。

### 5.1 形状门槛

默认的行门槛是 **1024 行**，即 requant 路径的交叉点；调用方如果权重已经以 fast layout 持有，可以降低门槛，因为那种 GEMM 在任何行数下都只读 f16 路径一半的权重字节（[i8-gemm.h:108-127](../vpipe/generative-models/shared/i8-gemm.h#L108)）。K 还必须能切成完整 group，或者 padding 足够便宜：padding 是精确的，但会多出 `(KP-K)/K` 的 int8 MAC，默认最多允许 10% 的 padding（[i8-gemm.h:128-145](../vpipe/generative-models/shared/i8-gemm.h#L128)）。

### 5.2 group 大小的整张表

`i8-gemm.h` 里有一张完整的 M5 测量表（4096×12288×4096 / 4096×4096×12288），同时给出速率与多种数据分布下的 rel-L2（[i8-gemm.h:67-88](../vpipe/generative-models/shared/i8-gemm.h#L67)）：

| group | TOP/s | gaussian | 1/64 异常通道 | Krea-2 | VOSR |
|---:|---:|---:|---:|---:|---:|
| 32 | 14.0 / 13.6 | 7.6e-3 | 1.35e-2 | 5.6e-3 | 361 ms / 4.40e-2 |
| **64** | **17.3 / 16.4** | **8.4e-3** | **1.86e-2** | **8.3e-3** | **297 ms / 4.72e-2** |
| 128 | 19.3 / 18.5 | 9.2e-3 | 2.36e-2 | 7.5e-3 | 303 ms / 5.81e-2 |
| 512 | 20.3 / 19.2 | 10.6e-3 | 3.38e-2 | 11.3e-3 | 273 ms / 7.12e-2 |

结论不是"越大越快就用越大"：深度从来不是成本，成本是**每个 group 每个输出一次的 epilogue**。group 减半就把同样的 epilogue 工作再加一遍，所以 g32 比自己的上限低 30%，g64 低 13%，g128 只低 4%。更细的 group 买的是异常通道上的精度。最终默认 64：32 会让 VOSR 的 int8 tier 比普通 matrix-core tier 还慢，128 则用 12% 的速率换回三分之一的异常行精度（[i8-gemm.h:79-88](../vpipe/generative-models/shared/i8-gemm.h#L79)）。

### 5.3 Walsh-Hadamard 旋转

group 64 默认做旋转：两个操作数在取 scale 前都做 Walsh-Hadamard 变换，一个异常通道的能量被摊到整个 group，而不是让它独自决定 group 的 scale；group 内的点积在旋转基下不变，所以 GEMM 数学不变（[i8-gemm.h:43-49](../vpipe/generative-models/shared/i8-gemm.h#L43)）。

实测在 base M5 上是"免费"的：Qwen-Image-2.1 的七个投影每次调用快 0.9-1.0%，量化器耗时在 0.01 ms 内。在真实权重/激活上（672 个投影 + MiniMax-H3 的 600 个），输出 rel-L2 中位数从 **6.27e-3 降到 5.04e-3**，H3 从 **8.71e-3 降到 7.22e-3**，最坏也从 2.13e-2 降到 1.12e-2（[i8-gemm.h:49-54](../vpipe/generative-models/shared/i8-gemm.h#L49)）。代价是有边界的：如果一个 group 的值共享一个很大的公共偏移（均值是散布的数倍），旋转会把均值聚到一个系数上（8 倍均值），反而更差；所以 `gemm_unrotated` 保留给这种操作数（例如全正的概率）[i8-gemm.h:56-63](../vpipe/generative-models/shared/i8-gemm.h#L56)。

### 5.4 快档与 token 档

除了精确档（group 64），还有两个"fast tier"：

- **FAST**：两个操作数都用粗 group `gc=512`，每组只做一次 fold，一个 group 的收缩是一次 matmul；两个操作数都先旋转，所以乘积不变。实测在无异常时误差是精确档的 1.30-1.45×，但有异常通道时只有 0.5-0.6×（未旋转时是 1.8-2.7×）。速度上 Qwen-Image-2.1 的 cached step 在 M5 Ultra 1024² 是 **1.041×**，base M5 512² 是 **1.156-1.183×**（[i8-gemm.h:362-392](../vpipe/generative-models/shared/i8-gemm.h#L362)）。
- **TOKEN**：group 是整行（`gc == kTokenGroup = 1<<30`），不做旋转，权重按输出通道、激活按 token 各一个 scale，K 方向没有变化，所以一个 GEMM 就是一次 int32 累加，store 时乘两个 scale。这是 Draw Things 的 "8-bit" (i8x) checkpoint 的布局（[i8-gemm.h:393-400](../vpipe/generative-models/shared/i8-gemm.h#L393)、[i8-gemm.h:418](../vpipe/generative-models/shared/i8-gemm.h#L418)）。

## 6. Split-K：深收缩的分而治之

当 K 很深（`down_proj`、DiT 的 fc2）而 M 不够大时，单个 threadgroup 的 K 循环太长，threadgroup 总数不足以填满 GPU，矩阵单元会饿。Split-K 把 K 切成 S 段，每段一个独立的 threadgroup plane（`grid.z`），threadgroup 数乘 S，每段收缩回到快区间，最后用一个 fold kernel 求和（[mma-splitk.h:4-22](../vpipe/generative-models/shared/mma-splitk.h#L4)）。

M5 上的实测收益（[mma-splitk.h:17-22](../vpipe/generative-models/shared/mma-splitk.h#L17)）：

| K | N | 单 op | Split-K | 增益 |
|---:|---:|---:|---:|---:|
| 12288 | 4096 | 8974 | 11134（S=6, kc2048） | 1.24× |
| 14336 | 5376 | 6821 | 10697（S=7, kc2048） | 1.57× |
| 17408 | 5120 | 4745 | 10363（S=8, kc2176） | 2.18× |
| 21504 | 5376 | 4352 | 10444（S=12, kc1792） | 2.40× |

策略不是硬编码每个深度：遍历能整除 K 的 split 数，保留有已编译 kernel 且 plane 预算装得下的，选 chunk 宽度最接近 `kTargetKC = 2048` 的那个；没有候选就不拆，调用方保持单 op（[mma-splitk.h:90-103](../vpipe/generative-models/shared/mma-splitk.h#L90)）。

两个门槛同样来自测量：

- `kMinSplitK = 12288`：12288 与 14336 都实测约 2×，9216 没测过，所以门槛放在两者之间（[mma-splitk.h:108-116](../vpipe/generative-models/shared/mma-splitk.h#L108)）。
- `kMinSplitM = 512`：split 修的是大 M 的缺陷。128-256 行时单 op 已经有 10-12 TFLOP/s，split 反而输（0.77-1.11×）；512 行开始赢（1.09-1.68×），1024 行赢 1.5-2.1×。没有这个门槛，一个 91 token 的短对话在 Qwen3.5-9B 上会从 0.38 s 变成 0.99 s（[mma-splitk.h:120-128](../vpipe/generative-models/shared/mma-splitk.h#L120)）。

数值上，VPIPE 在 LM 路径用 **f32 plane + f32 fold**，而不是扩散模型用的 f16 plane。f16 plane 每个 plane 一次舍入，实测会扰动 37.5% 的输出、最多约 5 ulp——这对 rel-L2 验证的 DiT 可以接受，但足以翻转 decoder 里的近似平局 argmax。f32 plane 下输出只舍入一次，与单 op 的差别只剩"f32 收缩在哪里被切开"的重结合：0.48-0.60% 的输出差一个 f16 ulp，最大相对误差 1.9e-3（[mma-splitk.h:29-47](../vpipe/generative-models/shared/mma-splitk.h#L29)）。

## 7. 自动调优：交错、投票、别信一次测量

VPIPE 的 kernel 选择经常在运行时做 A/B/N，因为同一形状在不同 GPU、不同功耗状态下可能给出不同赢家。`autotune_vote` 的实现包含三条经验（[kernel-autotune.h:47-65](../vpipe/generative-models/shared/kernel-autotune.h#L47)）：

1. **交错测量**：每一轮按候选顺序各跑一次，所有候选共享同一时钟/热状态；每轮的赢家投票。绝对时间会随 DVFS 漂移，但"这一轮谁更快"稳定得多。
2. **平票不能按索引**：两个候选两轮很容易 1:1 平票。若按索引决定，先测的那个总是赢。实测 Drama 3 的 prefill attention 中，qtile 在 6 次加载里赢了 2 次，而 flash 在均值上快 8-10%。所以平票时选总时间更小的。
3. **新 stream 的首次 commit 有 1-2 ms 成本**：如果样本本身只有几毫秒，这个噪声会盖过 kernel 差异。`autotune_time` 每次新建 stream，适合粗测；`autotune_time_on` 复用调用方的 stream，适合"样本只有几毫秒"的精细比较（[kernel-autotune.h:112-145](../vpipe/generative-models/shared/kernel-autotune.h#L112)）。实测中，用新 stream 时较慢的 kernel 在 24 次加载里赢了 5 次，每次都改变模型输出。

这套方法也解释了为什么 VPIPE 的注释里到处是"MEASURED ... on M5/M4 Pro"以及具体形状：调优结论是**带条件的**，条件不写下来，下一个模型族就会在错误的形状上复用它。

## 8. 这一层的性能要点

| 机制 | 收益 | 边界/代价 |
|---|---|---|
| 128×128 tile（K≤4096） | 约 13 TFLOP/s | 深 K 退化 |
| 128×256 tile（K>4096） | 全 K 约 10.3 TFLOP/s | 比 128×128 在浅 K 慢 |
| `tn2` 软件 tiling | Krea-2 K=6144 快 1.14-1.19× | K=16384 输，需按 K 路由 |
| steel QMM BM64 | 权重 code 重读与 dequant 减半 | M<128 不划算 |
| steel QMM BM128 | 再减半 | M4 上慢 7-8%，仅 opt-in |
| 融合 SwiGLU | 省两个 GEMM + 一个逐元素 pass，输出减半 | 要求 N 对齐，ragged N 不能用 |
| QMV scale-only | 权重字节少约 11% | 仅对称 Q4_0 |
| QMV residual/QKV/RMS 融合 | 少 dispatch 与中间缓冲 | 绑定具体模型结构 |
| 动态 int8 g64 | 17.3 TOP/s，rel-L2 ~8e-3 | LOSSY，opt-in，M≥1024 |
| int8 旋转 | 真实激活 rel-L2 降 20-25%，速度不变 | 大公共偏移的 group 例外 |
| Split-K | 深 K 最多 2.4× | M<512 会输；需 f32 plane 保数值 |
| 交错投票调优 | 抵消 DVFS/热降频 | 需要每轮多次采样 |

下一章从矩阵乘转向 attention：online softmax、flash、matrix-core SDPA 与 paged KV cache 如何共同决定长上下文与推测解码的成本。
