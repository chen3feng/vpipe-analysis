---
title: 注意力与 KV Cache
nav_order: 8
---

# 注意力与 KV Cache

注意力是 VPIPE 里形状最分裂的一类计算：decode 时它是"读一遍 KV、做一次点积"的带宽问题，prefill 时它是 O(T²) 的计算问题，DiT 里它是全序列自注意力，视频/音频模型还会给它加上空间窗口、滑动窗口或稀疏路由。VPIPE 没有试图用一个 kernel 覆盖所有情况，而是准备了一组按**上下文长度、头维度、KV 是否分页、硬件代际**分流的实现。

## 1. 三种成本形态

| 场景 | 主导成本 | 关键指标 |
|---|---|---|
| **decode**（M=1，逐 token） | 读 KV cache 的字节数 | 每 token 每层 `2 * Hkv * T * D * 2 B`；GQA 把 KV 头数从 Hq 降到 Hkv |
| **prefill**（整段 prompt） | QKᵀ 与 PV 的 FLOPs | O(T²·D)，矩阵单元/寄存器 tile 决定上限 |
| **DiT 全注意力** | O(seq²) 的 score 矩阵 | 1024² latent、joint [text; image] 序列时尤其昂贵 |
| **长上下文 decode** | KV 带宽 + 占用率 | 需要把 KV 扫描切成多段，填满 GPU |

因此同一份"attention"在代码里有四种完全不同的优化方向：decode 追求**每个 KV 头只读一次**、prefill 追求**矩阵单元吞吐**、长上下文追求**切分与占用率**、DiT 追求**少算块**（稀疏/窗口）。

## 2. Online softmax：不物化 T×T

所有 flash 类 kernel 的共同基础是 online softmax：维护 running max `m`、running sum `l` 和输出 `O`，每读一个 K/V block，用新的 max 修正旧的 `O`，再累加当前 block 的贡献。这样 score 矩阵永远不会被写回 DRAM。

VPIPE 的 steel 路径把这份状态完全放在**寄存器**里：`attn_steel.metal` 使用 MLX 的 `MMATile`，`row_reduce` / `row_bin_op` 直接在 register fragment 上做行最大值与行归一化，没有 threadgroup 往返（[attn_steel.metal:1-10](../vpipe/gpu-kernels/metal/attention/attn_steel.metal#L1)）。

`sdpa_mma.metal` 则做了一个不同的取舍：QKᵀ 与 P·V 跑在矩阵单元上，但 online-softmax 状态（`m`、`l`、`BQ×D` 的输出 `O`）放在 **threadgroup memory**。原因是 `cooperative_tensor` 的布局对 matmul2d 是不透明的，不适合 flash 的逐行 rescale；只有两个 matmul 用矩阵单元，softmax 仍用普通索引操作（[sdpa_mma.metal:1-9](../vpipe/gpu-kernels/metal/attention/sdpa_mma.metal#L1)）。

这两种做法的分界不是风格，而是**寄存器预算**：把 `O` 放寄存器能省掉 threadgroup 读写，但 `BQ×D` 的 f32 输出在 D=256 时很快吃满寄存器；放到 threadgroup 则把预算压到 32 KB 以下，代价是每次 rescale 多一次 tg 访问。

## 3. 解码：把 KV 读一遍，而不是 G 遍

### 3.1 从标量到多 simdgroup

`sdpa.metal` 是最基础的实现：一个 simdgroup 负责一个 `(query head, query position)` 的输出向量 `[D]`，单遍扫描它能看到的 key。decode 时 `n_q=1`、`q_offset=T_kv-1`；prefill 时 `n_q=n`、`q_offset=0`，query `qi` 只看 `0..qi`（[sdpa.metal:1-18](../vpipe/gpu-kernels/metal/attention/sdpa.metal#L1)）。

它的 `kv_stride` 参数允许 K/V 分配的长度大于有效长度 `T_kv`，这样可以直接从 `[Hkv, MAX_SEQ, D]` 的 KV cache 读取，而不必为每个上下文重新打包（[sdpa.metal:13-18](../vpipe/gpu-kernels/metal/attention/sdpa.metal#L13)）。短上下文时标量 kernel 反而赢，所以 Qwen 的 decode 在 `pos < 128` 时仍走它，超过阈值才切到多 simdgroup 的 paged kernel（[metal-qwen-model.h:1955-1957](../vpipe/generative-models/qwen3/metal-qwen-model.h#L1955)）。

### 3.2 GQA：每个 KV 头只读一次

GQA 的 `Hq/Hkv` 通常是 8 或 4。如果每个 query head 都独立扫描 KV，同一个 KV 头会被读 G 遍——decode 是带宽受限的，这直接把成本乘以 G。VPIPE 的 flash-decode-GQA 路径让每个 KV 头只被读一次，为所有 G 个 query head 复用，KV 带宽降到 1/G（[metal-qwen-model.h:1965-1971](../vpipe/generative-models/qwen3/metal-qwen-model.h#L1965)）。

### 3.3 解码 kernel set：按上下文区间自动选型

`DecodeGqaAttnSet` 是一个"kernel set"：一组可互换的 kernel，共享同一套 paged-KV 协议，在加载时按机器与上下文区间自动调优，调用方只调 `dispatch()`（[decode-gqa-attn-set.h:5-17](../vpipe/generative-models/shared/kernel-sets/decode-gqa-attn-set.h#L5)）。成员目前有两个：

- **vec2**：MLX `sdpa_vector` 的两遍形式 + 合并（merge2）。
- **kbl**：key-across-lanes 的 block flash + merge。

协议本身很简单：一行 query `[Hq,D]` 在全局位置 `pos` 上，访问 paged pool `[n_pages, Hkv, page_tokens, D]`，结果写回 `[Hq,D]`；page table 是 `{pid, nvalid, gstart}` 三元组（[decode-gqa-attn-set.h:31-61](../vpipe/generative-models/shared/kernel-sets/decode-gqa-attn-set.h#L31)）。

调优不是选一次全局赢家，而是**按三个上下文区间分别选**：`[0, 8k)`、`[8k, 24k)`、`[24k, ∞)`，每个区间在自己的探测上下文（4k / 16k / 32k）上比较 4 个候选（vec2/kbl × 两个 split），用交错投票选出 kernel 与 position-split（[decode-gqa-attn-set.cc:20-30](../vpipe/generative-models/shared/kernel-sets/decode-gqa-attn-set.cc#L20)、[decode-gqa-attn-set.cc:241-276](../vpipe/generative-models/shared/kernel-sets/decode-gqa-attn-set.cc#L241)）。结果会写入 session 级 tuning cache，下一次加载直接复用（[decode-gqa-attn-set.cc:193-209](../vpipe/generative-models/shared/kernel-sets/decode-gqa-attn-set.cc#L193)）。

### 3.4 split 随上下文增长

长上下文 decode 的另一个问题是占用率：只有 `Hq` 个 head、每个 head 一个 threadgroup，GPU 填不满。解决办法是把 KV 扫描按位置切成 `split` 段，每段一个 threadgroup，最后 merge。

最优 split 随 KV 长度增长。Qwen 的微基准给出的经验是"约 `pos/128`"：2k 时 16、8k 时 64、16k 时 128、32k 时 256。固定 32 在 16k-32k 会落后 15-20%（[metal-qwen-model.h:1981-1987](../vpipe/generative-models/qwen3/metal-qwen-model.h#L1981)）。kernel set 的 kbl 成员用同一个公式；vec2 的 split 则在 8k 处从 128 翻到 256（[decode-gqa-attn-set.cc:24-27](../vpipe/generative-models/shared/kernel-sets/decode-gqa-attn-set.cc#L24)）。

### 3.5 共享前缀：N 个分支只读一次

批量解码时，N 个分支常常共享同一段前缀（从同一个 base 分叉出来），这些页是引用计数共享、字节相同的。如果每个分支各跑一次 SDPA，共享前缀会被读 N 遍。VPIPE 的做法分两相：

1. **Phase A**：对共享前缀跑一次 attention，得到公共的部分 softmax 状态。
2. **Phase B**：每个分支只处理自己的私有页，再与 Phase A 的结果合并。

`shared_prefix_pages_` 逐页比较 page id，找出所有分支共同的前缀长度（[metal-qwen-model.cc:129-150](../vpipe/generative-models/qwen3/metal-qwen-model.cc#L129)）。开关是 `_shared_attn`，默认开，`VPIPE_QWEN_SHARED_ATTN=0` 可强制回到逐分支路径（[metal-qwen-model.h:1958-1968](../vpipe/generative-models/qwen3/metal-qwen-model.h#L1958)）。

### 3.6 推测解码：一次 dispatch 多行

推测解码的 verify 步骤要同时算几行 query。如果每行一次 dispatch，每次都是延迟受限的（一行 query 的 KV 扫描太短，填不满 GPU）。`dispatch_rows` 把 `rows` 行 query 放进同一次 dispatch、同一次 merge：第 r 行在 `a.pos + r`，q 偏移 `r * Hq * D`，每行的算术与单行在 `a.pos` 的 split 下完全相同（[decode-gqa-attn-set.h:83-95](../vpipe/generative-models/shared/kernel-sets/decode-gqa-attn-set.h#L83)）。

## 4. Prefill：矩阵单元与寄存器 flash

### 4.1 新鲜 prefill：直接用 MLX steel

`attn_steel.metal` 是 MLX 自己发布的 steel flash kernel：QKᵀ 与 PV 都是 simdgroup_matrix matmul，online softmax 完全在寄存器 `MMATile` 上，Q/K/V 用双缓冲 BlockLoader。VPIPE 的注释给出了一个诚实的定位：自家的 `sdpa_paged_mma_f16` 端到端已经超过 MLX，但**孤立测**仍落后这个 kernel 约 **1.8×**，所以"新鲜 prefill（连续 K/V、`q_offset == 0`）直接交给它"（[attn_steel.metal:1-10](../vpipe/gpu-kernels/metal/attention/attn_steel.metal#L1)）。

### 4.2 中段 prefill：paged steel，直接读池

分支上下文的中段 prefill（`q_offset > 0`）没有连续的 K/V 前缀。早期做法是把 paged KV gather 成一个连续的 `kfull/vfull` scratch，但这要多分配、多拷贝一份整个前缀。`attn_steel_paged` 保留了 steel 的寄存器核心，只把 K/V 的加载改成**直接从 paged pool 搬进 threadgroup memory**，于是前缀 K/V 原地读取，不需要 de-paged scratch（[attn_steel.metal:165-180](../vpipe/gpu-kernels/metal/attention/attn_steel.metal#L165)）。

这里有一个必须"走表"而不是"算页"的细节：一个页可能只被分支填了 `nvalid` 个 key，下一页可能从序列中间开始，所以 `position / page_tokens` **不是**它的页号。kernel 逐页走 page table，每页读 `[0, nvalid)`，越界 key 像 `t_kv` 之后一样 mask。实测在 Qwen3.5-4B 上，把 2200 token 的 chunk prefill 到分支上下文，如果按位置算页，12 个 greedy token 只有 1 个与不分枝的运行一致（[attn_steel.metal:175-183](../vpipe/gpu-kernels/metal/attention/attn_steel.metal#L175)）。

BD=256 时还有一个头维度切分（MLX #4505）：`WN=2` 个 simdgroup 共享一个 query 行组，各算一半 D 的 QKᵀ，通过 threadgroup memory 交换部分 score（此时 K buffer 已经用完），两边都在完整 score 上做 softmax，再各自累加 P·V 到一半 D。这样 O 寄存器减半。M4 Pro 上 32-key block 实测：16k 上下文 **380 ms vs 未切分 523 ms（1.38×）**，4096 时 26.0 vs 35.4 ms。BD=128 时这个切分反而输（0.87-0.91×），所以 bd128 保持原形状（[attn_steel.metal:185-196](../vpipe/gpu-kernels/metal/attention/attn_steel.metal#L185)）。

### 4.3 M5 prefill：matmul2d 版 SDPA

`sdpa_mma.metal` 把 QKᵀ 与 P·V 放到硬件矩阵单元上，D 作为模板参数实例化 256（Qwen3.5）与 128（Llama-3 / Krea-2 的 Qwen3-VL 文本编码器）。K/V 直接在 paged pool 里读：一个页内 BK 个 key 是连续的，matmul2d 可以从 device 直接读，不需要 tg staging，这让 D=256 的 threadgroup 预算保持在 32 KB 以下（[sdpa_mma.metal:1-15](../vpipe/gpu-kernels/metal/attention/sdpa_mma.metal#L1)）。同一文件还有 D=512 的 Gemma-4 全局层 prefill，BQ=8，使 `Of[BQ*512]` 的 f32 恰好 16 KB，给 matmul2d 的 scratch 留出余量（[sdpa_mma.metal:160-172](../vpipe/gpu-kernels/metal/attention/sdpa_mma.metal#L160)）。

### 4.4 NAX：MLX 在 M5 上的矩阵单元 flash

`attn_steel_nax.metal` 是 MLX 在 M5 上实际派发的 NAX flash：`bq=64, bk=32, wm=4`，QKᵀ/PV 走 MPP matmul2d，softmax 仍在寄存器 MMATile 上。注释记录了另一条负结果：VPIPE 手写的 tg-staged `sdpa_full_mma2_d64` 输给了 ALU steel kernel，而 NAX 版本用的是 stock MLX 用不上的矩阵单元，所以它应当超过 no-NAX 参考（[attn_steel_nax.metal:1-9](../vpipe/gpu-kernels/metal/attention/attn_steel_nax.metal#L1)）。已实例化 head_dim 64（视觉塔/音频编码器）与 128（Krea-2 MMDiT joint attention，GQA 48q/12kv）[attn_steel_nax.metal:76-96](../vpipe/gpu-kernels/metal/attention/attn_steel_nax.metal#L76)。

### 4.5 非因果与窗口变体

`sdpa.metal` 还包含视觉/音频需要的几种变体：

- `sdpa_full_f16`：双向全注意力，Qwen3-VL 视觉塔每个 patch 看所有 patch（[sdpa.metal:36-41](../vpipe/gpu-kernels/metal/attention/sdpa.metal#L36)）。
- `sdpa_full_wide_f16`：D 超出 16 个寄存器槽的宽头版本，服务 Qwen-Image-2.1 VAE 的 1152/768 通道 mid-block。注释记录了一个真实 bug：D=1152 撞上 `MAXP=16` 时，Metal 不报错，而是给出"每个通道都均匀错误"的 rel-L2 0.17，看起来像精度问题（[sdpa.metal:43-56](../vpipe/gpu-kernels/metal/attention/sdpa.metal#L43)）。
- `sdpa_window_f16` / `sdpa_varwindow_f16`：固定窗口与逐 query 可变窗口，分别对应 Qwen3-ASR 的块对角 mask 与 Qwen2.5-VL 的 4×4 merge 窗口（[sdpa.metal:160-167](../vpipe/gpu-kernels/metal/attention/sdpa.metal#L160)、[sdpa.metal:221-228](../vpipe/gpu-kernels/metal/attention/sdpa.metal#L221)）。

## 5. Paged KV Cache：为分支、回滚与共享而设计

### 5.1 布局

KV pool 是 `[n_pages, Hkv, page_tokens, D]`，page table 每项三个 int32：`pid`（页号）、`nvalid`（该页有效 key 数）、`gstart`（全局起始位置）。`kv_write_paged_f16` 把新 token 写进页的 `dst_slot`，`kv_gather_paged_f16` 是逆操作，按 page table 逐页把一个上下文拼成连续的 `[Hkv, dst_rows, D]`（[llm_elementwise.metal:3465-3495](../vpipe/gpu-kernels/metal/ops/llm_elementwise.metal#L3465)）。

这套布局解决四个问题：

1. **分支**：从同一上下文分叉时，前缀页可以引用计数共享，新分支只分配私有页。
2. **回滚**：推测解码被拒绝的尾部只需把 page table 的有效长度回退，不必搬数据。
3. **不连续增长**：上下文变长时按页追加，不需要重新分配并拷贝整个 KV。
4. **共享前缀注意力**：Phase A 可以直接对共享页做一次扫描（见 3.5）。

### 5.2 容量按 2 的幂增长

paged pool 的容量是"在用页数的下一个 2 的幂"，而且**上下文释放后不收缩**。所以一个长序列解码完之后，后续阶段仍然占着那个容量。`docs/MODEL-MEMORY.md` 给出的例子：3B decoder 上 12,000 token 的歌需要 47 页，实际持有 64 页；带 CFG 的两个上下文持有 128 页。因此内存计划必须按**容量**而不是"token 数 × 每 token 字节"来记，并且这笔账要 claim 成 unphased（整个运行期存活），不能记在分配它的那个 phase 里（[MODEL-MEMORY.md:2052-2068](../vpipe/docs/MODEL-MEMORY.md#L2052)）。

## 6. 少算块：稀疏与局部窗口

### 6.1 Sol-Attn

Sol-Attn 是 DiT 上的**有损**稀疏注意力，默认关闭。它按 key block 路由：每个 query block 用 key centroid 算一个 proxy score，超过阈值的 block 走精确的 steel flash，其余 block 用 centroid 汇总近似。文件开头把分工写得很清楚：精确那半不在这个文件里，就是树里已有的 steel flash 跑一个 block-sparse 列表；这个文件只做 steel 不能做的两件事——**决定子集**与**汇总子集之外的内容**（[sol_attn_mma.metal:1-16](../vpipe/gpu-kernels/metal/attention/sol_attn_mma.metal#L1)）。

两个让它成立的设计细节：

- value 的汇总是 block **均值**，score 里带 `+log2(64)`。`exp2(s+6) * (sum v / 64)` 与 `exp2(s) * sum v` 是同一个分子，而分母项变成普通行和，不需要按列长度加权，于是没有任何 per-column 权重进入 MMA fragment（[sol_attn_mma.metal:21-25](../vpipe/gpu-kernels/metal/attention/sol_attn_mma.metal#L21)）。
- **尾块永远精确**。它是唯一长度不是 64 的块，强制精确才能让 `+log2(64)` 统一；它也是 centroid 汇总 key 最少的块，本来就最不值得近似（[sol_attn_mma.metal:26-30](../vpipe/gpu-kernels/metal/attention/sol_attn_mma.metal#L26)）。

Krea-2 的配置是：joint [text; image] 自注意力，文本前缀作为精确 sink（对 prompt token 做 centroid 等于"只读一半 prompt"），key block 默认 64，阈值默认 1.0 个标准差，局部半径 1 个 block（[metal-krea2-transformer.h:96-110](../vpipe/generative-models/krea2/metal-krea2-transformer.h#L96)、[accel-keys.h:64-80](../vpipe/generative-models/accel-keys.h#L64)）。低于 16 个路由 block 时直接不启用：局部带、sink 和精确尾块已经覆盖了大部分序列，路由只会花额外的 pass 去"保留几乎全部"（[metal-krea2-transformer.cc:4102-4111](../vpipe/generative-models/krea2/metal-krea2-transformer.cc#L4102)）。

### 6.2 空间局部窗口

视频超分/关键帧 DiT 的注意力不是沿序列的因果窗口，而是沿**二维空间**的矩形窗口。`local_window_attn.metal` 让每个 query `(y,x)` 在最多四个 key plane 上只看自己窗口内的 key，支持两种窗口规则：`shifted=1` 时窗口在边界向内平移以保持完整（关键帧 DiT），`shifted=0` 时居中、半开、在边界截断（FlashVSR 的局部 GQA）（[local_window_attn.metal:1-28](../vpipe/gpu-kernels/metal/attention/local_window_attn.metal#L1)）。

实现上，一个 threadgroup 取 4×8 的 query tile，每个 plane 走这些 query 窗口的**并集**矩形，按 16-key block 扫描，窗口外的 key 逐元素 mask。并集的代价是 `(wh+3)(ww+7)` 个 key/tile，对比每 query `wh*ww`：48×48 窗口是 1.2×，24×24 是 1.45×，22×40 是 1.35×（[local_window_attn.metal:28-33](../vpipe/gpu-kernels/metal/attention/local_window_attn.metal#L28)）。这是一笔明确的交换：用少量重复读取换取不物化 mask、不扫全图。

## 7. 这一层的性能要点

| 机制 | 收益 | 边界/代价 |
|---|---|---|
| 标量 paged SDPA（pos<128） | 短上下文无多 simdgroup 开销 | 长上下文会主导关键路径 |
| GQA serial decode | KV 带宽降到 1/G | 需要 D≤256、G≤4 |
| vec2/kbl kernel set | 按上下文区间选最优 kernel+split | 加载时调优，有缓存 |
| split 随 pos 增长 | 16k-32k 比固定 32 快 15-20% | 短上下文不能过度切 |
| 共享前缀两相 attention | N 分支共享 KV 只读一次 | 仅当页 id 真共享 |
| `dispatch_rows` | 推测 verify 多行一次 dispatch/merge | 调用方持有 partial |
| steel flash（新鲜 prefill） | 孤立测比自家 paged mma 快 1.8× | 仅连续 K/V、q_offset=0 |
| paged steel（中段 prefill） | 前缀 K/V 原地读，无 de-paged scratch | 必须走 page table，不能算页 |
| paged steel WN=2 @BD256 | 16k 上下文 1.38×（380 vs 523 ms） | BD128 会输 |
| sdpa_mma | matmul2d 吞吐，tg 预算 <32 KB | M5+，D 需实例化 |
| Sol-Attn | 少算未命中的 key block | 有损、默认关、<16 block 不启用 |
| 空间窗口 | 只读窗口内 key | 并集有 1.2-1.45× 重复读取 |
| paged pool 按 2 的幂 | 追加不拷贝、分支共享、可回滚 | 释放后不收缩，按容量记账 |

下一章离开计算，进入权重：checkpoint 如何被加载、量化、驻留与流式，以及这些选择如何决定一台 16 GB Mac 能不能跑起来。
