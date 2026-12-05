---
title: Metal 计算后端
nav_order: 6
---

# Metal 计算后端

`apple-silicon/metal-compute/` 是 VPIPE 的"CUDA 形状"封装：模型代码只看到流、编码器、共享缓冲、事件与栅栏，不直接管理 `MTL::CommandBuffer` 的生命周期。这一层决定了**CPU 编码与 GPU 执行能否重叠**、**依赖是否用最便宜的方式表达**、**内存能否被正确驻留与回收**——三者都是性能的主开关。

## 1. 门面与资源

### 1.1 MetalCompute

`MetalCompute` 是会话级单例（每 `Session` 一个），构造时获取系统默认 `MTL::Device`，并预分配一个 **4 MB 的 automatic heap** 用于小缓冲（[metal-compute.cc:255-271](../vpipe/apple-silicon/metal-compute/metal-compute.cc#L255)）。

`make_shared_buffer` 的分配策略（[metal-compute.cc:945-1035](../vpipe/apple-silicon/metal-compute/metal-compute.cc#L945)）：

- **小且 Tracked**（≤ 64 KB）：从 heap 子分配，避免每次 `newBuffer` 的系统开销。
- **Untracked 或大缓冲**：直接 `device->newBuffer`。Untracked 必须绕过 heap，因为 heap 的 hazard 模式在创建时固定。
- **共享存储模式（Shared）**：UMA 上 CPU 与 GPU 同址，`contents()` 可直接读写，不需要显式拷贝。

分配后会把字节记入 `SharedBuffer` 的全局账本，并记录"这笔内存属于谁"（`memory_owner`），供内存计划与遥测归因（[metal-compute.cc:1012-1029](../vpipe/apple-silicon/metal-compute/metal-compute.cc#L1012)）。

### 1.2 能力探测

M5 及以后的 GPU 有硬件矩阵单元（Metal 4 `matmul2d`），M4 及更早没有。`supports_matrix_cores()` 缓存一次设备族查询（[metal-compute.h:60-67](../vpipe/apple-silicon/metal-compute/metal-compute.h#L60)），而 `matrix_core_gate()` 把判定拆成四个输入：设备族、macOS 版本、`VPIPE_NO_MATRIX_CORES`、`VPIPE_FORCE_MATRIX_CORES`（[metal-compute.h:69-85](../vpipe/apple-silicon/metal-compute/metal-compute.h#L69)）。拆开的目的是可诊断：用户报"matrix_cores: false"时，能知道是硬件、系统还是环境变量决定的。

模型层据此在 steel（ALU）与 mma/NAX（矩阵单元）路径之间选择。走错路径的代价是实打实的：在没有矩阵单元的 GPU 上，matmul2d 会退化为模拟，比 steel 慢。

### 1.3 SharedBuffer 的两种"回收"语义

`SharedBuffer` 是 UMA 缓冲的拥有句柄，支持 `subview()`（共享同一 `MTL::Buffer` 的引用计数窗口，零拷贝）与两种驻留操作：

- **`mark_inactive()` / `reactivate()`**：把页交给内核作为可回收，但保留分配与 GPU 地址；`reactivate()` 返回内容是否幸存。这是"内存压力下释放、之后不重载"的中间态（[shared-buffer.h:135-164](../vpipe/apple-silicon/metal-compute/shared-buffer.h#L135)）。
- **`page_residency()`**：用 `mincore()` 抽样检查缓冲页是否还在 RAM（[shared-buffer.h:116-133](../vpipe/apple-silicon/metal-compute/shared-buffer.h#L116)）。这是块驻留"测量而非预测"的基础：一个名义上驻留但已被压缩/换出的块，价值与流式块相同，甚至更差。

### 1.4 内存预算

`memory_budget()` 返回一组比"剩余内存"更细的信号（[metal-compute.h:172-260](../vpipe/apple-silicon/metal-compute/metal-compute.h#L172)、[metal-compute.cc:727-800](../vpipe/apple-silicon/metal-compute/metal-compute.cc#L727)）：

| 字段 | 含义 | 用途 |
|---|---|---|
| `recommended` | `recommendedMaxWorkingSetSize()` | GPU 可常驻而不分页的预算 |
| `allocated` | `currentAllocatedSize()` | 当前已分配 |
| `headroom` | recommended - allocated | 新分配的安全余量 |
| `available_physical` | free + purgeable + file-backed | OS 可立即给出的页（含干净 mmap） |
| `free_physical` | free + purgeable + speculative | **不含文件缓存**的真空闲 |
| `compressed` / `swap_used` | 压缩器/swap | 机器已经在付出分页代价 |
| `self_compressed` | 本进程被压缩的页 | 自己的权重被挤出的直接证据 |
| `self_graphics` | 图形账本占用 | 已释放但页尚未归还的缓冲 |
| `wired` | 系统级 wired | mlock 的上限竞争 |
| `file_cache` | 文件缓存 | 解释 available 与 free 的差距 |

注释里有一个关键教训：在流式模型上，`available_physical` 的很大一部分正是模型刚刚读过的 checkpoint 文件缓存，所以这个信号是**自生成的**——越流式，它越显得有空间。实测在 64 GB 机器上读到约 18.5 GB 可用，其中 18.54 GB 是文件缓存，而机器已经持有 33 GB 压缩与 28.7 GB swap（[metal-compute.h:196-215](../vpipe/apple-silicon/metal-compute/metal-compute.h#L196)）。这就是为什么块驻留最终改为用 `mincore()` 测量，而不是算空闲内存。

## 2. 命令流与命令缓冲

### 2.1 CommandStream

`CommandStream` 包一个 `MTL::CommandQueue`，是"独立排序的 GPU 工作流"，类比 CUDA stream（[command-stream.h:30-44](../vpipe/apple-silicon/metal-compute/command-stream.h#L30)）。它的命令缓冲是**懒创建**的：`begin_compute()` / `encode_signal()` / `encode_wait()` 在需要时打开一个，`commit()` 提交并返回 `Fence`。

### 2.2 自动切分：让 CPU 编码与 GPU 执行重叠

一个长前向可能编码几百个 dispatch。如果全部塞进一个命令缓冲，CPU 要等全部编码完才提交，GPU 在编码期间闲置。VPIPE 的做法是**每 N 个 dispatch 自动切分**：

- 默认 50，`VPIPE_MC_CMDBUF_SPLIT=N` 可覆盖，0 关闭（[command-stream.cc:103-108](../vpipe/apple-silicon/metal-compute/command-stream.cc#L103)）。
- 切分只在**干净的 op 边界**发生：`set_function()` 开始一个新 op，此时才检查 `_since_split`（[compute-encoder.cc:246-260](../vpipe/apple-silicon/metal-compute/compute-encoder.cc#L246)）。
- 切分点不能在 `dispatch()`，否则会把刚绑定的 buffer/constant 遗留在旧编码器上；`_state_dirty` 就是防止这一点（[compute-encoder.h:264-284](../vpipe/apple-silicon/metal-compute/compute-encoder.h#L264)）。

`split_encoder_` 提交中间缓冲后**不等待**，而是给它挂一个完成回调，把第一个失败记录到 stream 的 `Failure` 闩锁里（[command-stream.cc:209-268](../vpipe/apple-silicon/metal-compute/command-stream.cc#L209)）。原因很实际：中间缓冲没人等，如果它 OOM，调用方最终等的那个缓冲可能仍然"成功"，结果是静默的错误输出。闩锁让 `Fence::wait_ok()` 能报告之前任何一个缓冲的失败（[command-stream.cc:443-467](../vpipe/apple-silicon/metal-compute/command-stream.cc#L443)）。

### 2.3 并发编码与显式依赖

`ComputeEncoder` 有两种排序模式（[compute-encoder.h:39-55](../vpipe/apple-silicon/metal-compute/compute-encoder.h#L39)）：

- **Serial**（默认）：Metal 根据资源 hazard 自动插入屏障，安全但有每 dispatch 的跟踪成本。
- **Concurrent**：不插入隐式屏障，后续 dispatch 可与前面的并行；需要配 Untracked 资源 + 显式 `memory_barrier()`。

`ConcurrentScope` 提供了一个 RAII 的折中：在一段**可证明独立**的 dispatch 组内，把底层编码器临时换成 Concurrent；作用域结束时换回 Serial（[compute-encoder.h:178-191](../vpipe/apple-silicon/metal-compute/compute-encoder.h#L178)、[compute-encoder.cc:176-204](../vpipe/apple-silicon/metal-compute/compute-encoder.cc#L176)）。注释给出的典型用途是"未融合的 q|k|v、gate|up、GDN 的 in_proj qkv|z|a|b"——这些投影互不依赖，可以同时跑。

`memory_barrier_buffer(buf)` 是更细的屏障：只排序对**一个 buffer** 的访问，让下一个 kernel 的独立 DRAM 流量（例如它的权重）可以在这个 kernel 排空时提前发出（[compute-encoder.h:160-166](../vpipe/apple-silicon/metal-compute/compute-encoder.h#L160)、[compute-encoder.cc:442-450](../vpipe/apple-silicon/metal-compute/compute-encoder.cc#L442)）。比全量 `memory_barrier(Buffers)` 便宜得多。

### 2.4 Fence 与失败诊断

`Fence` 是对已提交命令缓冲的 RAII 句柄（[command-stream.h:144-201](../vpipe/apple-silicon/metal-compute/command-stream.h#L144)）：

- `wait()`：阻塞到完成。
- `wait_ok()`：完成并报告成功；会同时检查中间缓冲的闩锁。
- `out_of_memory()`：把 `OutOfMemory` 与 `PageFault` 都视为过载——在 UMA 上，GPU 触碰非驻留页正是过度提交的症状（[command-stream.cc:404-410](../vpipe/apple-silicon/metal-compute/command-stream.cc#L404)）。
- `gpu_times()`：返回 `GPUStartTime..GPUEndTime` 与 `kernelStartTime..kernelEndTime`，用于区分 GPU 执行时间与调度/编码开销（[command-stream.h:188-195](../vpipe/apple-silicon/metal-compute/command-stream.h#L188)）。

`VPIPE_MC_GPU_TIME=1` 会累计所有命令缓冲的 GPU 忙时；`=2` 还会保留每个缓冲的 commit/start/end 时间戳，用于分析间隙（[command-stream.h:126-142](../vpipe/apple-silicon/metal-compute/command-stream.h#L126)）。

## 3. 内存驻留策略

### 3.1 wired pool 与 wire-on-alloc

普通匿名页在内存压力下会被压缩或换出。对于一个"每步读一次、从不写"的权重块，这意味着它会在两次使用之间被压缩器拿走，运行变成"admit → compress → measure → shed → re-admit"的循环。`mlock` 的页不能被压缩或换出，所以驻留块值得被 wired。

`WireOnAlloc` 在**分配时**就把 ≥ 64 KB 的缓冲 mlock，而不是等第一次 GPU 使用（[wire-on-alloc.h:1-45](../vpipe/apple-silicon/metal-compute/wire-on-alloc.h#L1)）。注释给出了一个触目惊心的测量：24 GB M5 Pro 上加载 16 GB 的 Qwen3.8-27B 4-bit，另有进程占 2.5 GB；不 wire 时压缩器两秒内涨到 12.5 GB，第一个前向花了 32 秒、每秒约 3.5 万次解压/3 万次压缩/1.7 万次换入；wire 后 1.8 秒（[wire-on-alloc.h:13-22](../vpipe/apple-silicon/metal-compute/wire-on-alloc.h#L13)）。

`WireOnAlloc` 有"房间"概念：它只能 wire 到某个上限，超过的缓冲保持未 wire 并计入 `held_back_bytes()`。这样语言模型的加载也受 wired pool 的总预算约束。

### 3.2 驻留集与 PSO 缓存

`MetalCompute` 维护进程级的 **library cache** 与 **PSO cache**，按名字键控、永不驱逐（[metal-compute.h:95-110](../vpipe/apple-silicon/metal-compute/metal-compute.h#L95)）。理由是一个编译好的库与 pipeline state 对每个流水线都一样，理应比任何一次运行活得更久。代价是卸载重图后它们仍占着，所以 `cache_stats()` 暴露数量，避免"设计如此"变成"看不见"。

`MTL::BinaryArchive` 则把 PSO 编译产物持久化到磁盘，下次启动直接解析（[metal-compute.h:106-121](../vpipe/apple-silicon/metal-compute/metal-compute.h#L106)）。对内核变体多的模型，这能显著缩短冷启动。

### 3.3 常驻集的记账

`shared_buffer_memory_stats()` 提供 `live_bytes`、`peak_bytes`、`total_bytes`、`live_count`（[shared-buffer.h:222-239](../vpipe/apple-silicon/metal-compute/shared-buffer.h#L222)）。`live_bytes` 统计拥有句柄仍存活的缓冲；subview 不计入，避免"一个模型 subview 很多次就报告数倍足迹"（[shared-buffer.h:198-205](../vpipe/apple-silicon/metal-compute/shared-buffer.h#L198)）。

这套账本让 `peak_bytes` 可以在阶段边界重置，例如加载后测 prefill 的峰值（[shared-buffer.h:239-241](../vpipe/apple-silicon/metal-compute/shared-buffer.h#L239)）。

## 4. 这一层的性能清单

| 机制 | 收益 | 代价/边界 |
|---|---|---|
| 4 MB automatic heap | 小缓冲免系统分配 | 仅 Tracked、≤64 KB |
| 命令缓冲自动切分（50） | CPU 编码与 GPU 执行重叠 | 中间缓冲失败需闩锁报告 |
| `ConcurrentScope` | 独立 dispatch 并行 | 调用方必须证明无依赖 |
| 资源级 `memory_barrier_buffer` | 只排序一个 buffer，保留其他流量 | 需正确的 buffer 粒度 |
| Untracked + Fence/Event | 去掉每 dispatch 的 hazard 跟踪 | 同步责任转移到调用方 |
| `WireOnAlloc` | 避免权重边读边被压缩 | 受 wired 上限约束 |
| `mark_inactive`/`reactivate` | 压力下释放、无需重载 | 内容可能被丢弃，需检查返回值 |
| `mincore` 驻留测量 | 用真实驻留代替空闲内存算术 | 抽样有成本，需 stride |
| BinaryArchive | 冷启动免 PSO 编译 | 磁盘档案需保存 |
| `Fence::out_of_memory` | 把静默错误变成可诊断失败 | 需调用方检查 |

下一章进入真正吃算力的部分：GEMM 与量化矩阵乘内核。
