# 第 13 章 GPU 硬件执行原理：从 DeepSeek-V4.1-Flash 内核穿透 Blackwell SM100/SM103 微架构

> **证据分级说明**：本章所有结论均按证据可靠性标注：`[A]` 源码直接验证（附精确 GitHub Commit SHA 永久链接与核实过的行号范围）；`[B]` 官方 README / 仓库技术报告 / NVIDIA 官方白皮书公开规格；`[C]` 基于开源源码与硬件手册的工程推演；`[D]` 社区实现参考；`[U]` 当前环境缺少对应实测数据（注：本次写作环境无物理 SM100/SM103 GPU，无法实采 Nsight Compute / SASS 指令地址，所有涉及 Nsight 指标的讨论均严格基于仓库代码注释、公开文档与微架构机理，并标注 `[B]`/`[C]`/`[U]`，绝不伪造截图或实测数字）。
>
> **源码基线**：
> - `DeepGEMM`：`09e7d8e7edfb12b84042526bff814844b2c1dbbf` `[A]`
> - `FlashMLA`：`98cea9223f942d0dac14e19a7151da860207d169` `[A]`
> - `DeepSelect`：`e90f113014a2b8ad49082ecc4829c4511b1e9c13` `[A]`
> - `DeepEP`：`009ee50ae7f076c2e73a15318a4429a442971c5f` `[A]`
> - `DeepInfer`：`cdd32f0ce5827ccdb817745d961d27c5353ec61e` `[A]`
> - `TileKernels`：`370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18` `[A]`
> - `DeepJIT`：`735b46b40a03af9acc0f778214d56df3e47256e5` `[A]`

---

## 1. 本章技术目标

本章**不是** CUDA 编程入门，而是站在 GPU 微架构与 PTX/SASS 性能工程视角，完全围绕 **DeepSeek-V4.1-Flash 真实生产级算子代码**（`FlashMLA`、`DeepGEMM`、`DeepEP`、`DeepSelect`、`TileKernels`、`DeepInfer`、`DeepJIT`），把现代 NVIDIA GPU（以 Blackwell **SM100/SM103** 为主线，对照 Hopper **SM90**）的执行机制彻底讲透。

读完本章后，读者应能够：

1. **建立完整的物理数据通路模型**：准确追踪一个张量字节从 `HBM3e` → `L2 Cache` → `TMA / LDG.256` → `SMEM (Swizzled)` → `UTCCP / TMEM` 或 `Register File` → `tcgen05` Tensor Core / CUDA Core → `TMEM` → `SMEM` → `TMA Store / STG.256` → `L2` → `HBM3e / NVLink 5 / RDMA GIN` 的全链路物理路径与异步同步原语 `[A][B][C]`。
2. **完整掌握 20 个 GPU 硬件核心主题的源码级落点**：覆盖 SM90 vs SM100/SM103 微架构演进、CTA/Cluster、非对称 `setmaxnreg` 寄存器重配、227 KiB SMEM 复用与 `offsetof` 别名、HBM3e/L1/L2 Cache Hint、`tcgen05` UMMA + 512 列 TMEM、TMA/`tma_gather4`、`wgmma` vs `tcgen05`、Warp Specialization、多级环形缓冲与 `mbarrier` 奇偶翻转、Occupancy 权衡、零 Spill 门禁与 I-Cache 控制、访存合并、Bank Conflict 与 Swizzle/PRMT、Mega 内核融合、PDL 与 DeepJIT、CUDA Graph、异步 Stream/Event、`CopyStreams` 与 NVLink/NCCL GIN Doorbell 批处理 `[A]`。
3. **能够独立进行 Roofline 判定与反优化诊断**：定量区分 `DeepGEMM`、`FlashMLA`、`DeepSelect`、`Mega-mHC` 的算术强度与瓶颈类型（Compute / Memory / Latency Bound），并识别过度 unroll 引发的 I-Cache 击穿与 Register Spill、盲目拉高 Occupancy、PDL 误用 `__ldg`、`tma_gather4` 对齐违规等真实工程陷阱及其源码级防护措施 `[A][C]`。

### 1.1 Infra 工程师 60 秒速查卡（Architecture Cheat Sheet）

#### (1) SM100/B200 vs SM90/H100 核心硬件规格一行速查 `[B]`

| 对比项 | SM90 / H100 SXM | SM100 / B200 SXM | 工程含义一句话 |
| :--- | :--- | :--- | :--- |
| **SM / 累加器存储** | 132 SMs / **无 TMEM**（累加器占通用 Reg） | 148 SMs / **TMEM `256 KB`/SM**（512 列×128×32b） | 解耦 Tensor Core 与 Register File，`WG0`/`WG2` 吃满 208–224 Reg |
| **SMEM / 单 CTA 上限** | `228 KB`/SM（`227 KiB` 单 CTA） | `228 KB`/SM（**`227 KiB` = 232,448 B** 单 CTA） | 硬卡 `static_assert(smem <= 227*1024)`，靠 `union` + `offsetof` 复用 |
| **L2 Cache / HBM** | L2 `50 MB` / HBM3 `3.35 TB/s` | **L2 `126 MB` / HBM3e `~7.7–8.0 TB/s`** | 流式写/读加 `EVICT_FIRST`，共享权重 `Fn` 加 `EVICT_LAST` |
| **NVLink / 算力脊点** | NVLink4 `900 GB/s` / BF16·FP8 `~989`·`~1979 TFLOPS` | **NVLink5 `1,800 GB/s`** / BF16·FP8·FP4 `~2250`·`~4500`·`~9000 TFLOPS` | 单卡 BF16 脊点 `~281 FLOP/B`；FP4 `288 B/token` 跨过脊点 |
| **MMA 指令 / 低精度** | `wgmma`（128T 协同）/ FP8 | `tcgen05` UMMA（单线程发射、`cta_group::1/2`）/ 原生 `MXF4`·`MXF8F6F4` `block_scale` | 彻底转向事件驱动 `mbarrier`，无需 CUDA Core 手乘 block scale |

#### (2) 8 条零退化铁律（Zero-Regression Iron Rules）`[A]`

1. **零 Spill 构建门禁**：所有自研算子必须通过 `ptxas --warn-on-spills` + 产物级自动扫描（`FlashMLA` 容忍 0 B，`DeepSelect` 仅豁免 `STACK_BASELINE=8` 给 `printf`）；`cvt` 多步转换必须塞进单 `asm` 块隐藏临时寄存器。
2. **PDL 消费者严禁 `__ldg`**：启用 Programmatic Dependent Launch 时，所有读上游核输出的负载禁用 `__ldg`（`.nc` 只读路径可能越过 `cudaGridDependencySynchronize()` 读到脏缓存行）。
3. **SMEM 无冲突布局**：BF16 Tile 一律用 **SW128 XOR**（`col ^ row_in_atom`）；FP8 raw 用 **576 B** 步长（`mod 128 = 64 B`），FP4 raw 用 **288 B** 步长（`mod 64 = 32 B`），`o_accum` 用 **520** FP32 奇数步长。
4. **UTCCP + `tcgen05` 显式内存序**：`Q` 进 TMEM 走 `SM100_UTCCP_128dp256bit_1cta` + `umma_arrive_noelect`；跨线程域访问 TMEM 必须夹 `tcgen05.fence::before/after_thread_sync` 与 `fence_view_async_tmem_load()`。
5. **`tma_gather4` 强制 128 B 对齐**：PTX 文档写 16 B，但 SM100 真实硬件按 64 B 对齐会直接抛 `misaligned address`，必须加 `static_assert(4 * stride % 128 == 0)` 与 `alignas(128)`。
6. **`setmaxnreg` 延迟变量绑定**：严禁在 `warpgroup_reg_alloc/dealloc` 边界之前计算线程角色局部变量或循环索引；总预算严格满足 `sum(128 * r_g) <= 64,512`（SM 物理 65,536）。
7. **低 Occupancy + 控 I-Cache**：SM100 主力核锁死 `__launch_bounds__(..., 1)`；Decode 大核开启 `COMPACT_PER_JOB_CODE` 折叠 per-job 循环并把中间规约放 TMEM（避免 I-Cache 抖动）。
8. **精确控 Cache Hint 与 FTZ**：流式大张量用 `L1::no_allocate` + `EVICT_FIRST` 防污染，复用权重用 `EVICT_LAST` 驻留 L2；含 FP32 模拟整数计数的核（`DeepSelect`）必须显式传 **`--ftz=false`**。

#### (3) 关键编译选项与环境变量速查 `[A]`

| 类别 | 名称 / 选项 | 所在仓库 / 作用 |
| :--- | :--- | :--- |
| **架构目标** | `-gencode arch=compute_100a,code=sm_100a` / `sm_103a` | `FlashMLA/setup.py#L29`：禁止退化为 `sm_100f`（需 `.scaled::n2::ue8m0`）；NVCC ≥ 13.1（`DeepSelect` ≥ 12.9） |
| **PTXAS 门禁** | `--ptxas-options=-v,--register-usage-level=10,--warn-on-spills,--warn-on-local-memory-usage,--warn-on-double-precision-use` | `FlashMLA/setup.py#L216`；配合 `-lineinfo --source-in-ptx` 定位 Spill 源码行 |
| **FTZ / 并发** | `--ftz=false`、`NVCC_THREADS`、`FLASH_MLA_SKIP_REG_SPILL_CHECK` | `DeepSelect/setup.py#L158` 防次正规数冲零；`NVCC_THREADS` 控制并行编译（默认 32 / 16） |
| **DeepJIT 缓存与诊断** | `DJ_JIT_CACHE_DIR`、`JIT_CHECK_NO_SPILLS=1`、`JIT_CHECK_NO_LOCAL_MEMORY=1`、`JIT_PTXAS_VERBOSE=1`、`JIT_DUMP_PTX=1`、`JIT_DUMP_SASS=1`、`JIT_WITH_LINEINFO=1`、`JIT_DEBUG=1` | `DeepJIT/README.md#L41,L370-L384`：共享 CUBIN 缓存 + 编译期零 Spill/LocalMem 拦截 + PTX/SASS 落盘 |
| **关键编译期宏** | `COMPACT_PER_JOB_CODE`、`NUM_RAW_BARS=2`、`KERUTILS_ENABLE_SM100` | 控制 Decode I-Cache 体积、双缓冲 `gather4` front 隐藏与 `LDG.256`/`STG.256` 升级 |

#### (4) Top-3 锁定 SHA PTX/CUDA 核心源码永久链接 `[A]`

1. **`DeepGEMM` `tcgen05` UMMA / 原生 `MXF4` `block_scale` / TMEM 围栏**：[`ptx/tcgen05.cuh#L12-L219`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tcgen05.cuh#L12-L219)
2. **`FlashMLA` 无冲突反量化、SW128 XOR 与 FP4 `PRMT` scale 广播**：[`sm100/dequant_utils.cuh#L27-L114`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L27-L114)
3. **`FlashMLA` `head64` 224/72/208 重配、TMEM 512 列与五流异步流水线**：[`head64/kernel.cuh#L167-L493`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L167-L493)

---

## 2. 架构图与文字解读

### 2.1 图 14：GPU Kernel 执行时序图（SM100/SM103 单 CTA/Cluster 异步流水线）

下图以 `FlashMLA`（[`head64/kernel.cuh`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh) 与 [`core_attn/kernel.cuh`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.cuh)）及 `DeepGEMM`（[`sm100_mega_mhc_inference.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh)）为原型，描绘单个 SM100 CTA（或 2-CTA Cluster）在稳态执行期间的 **硬件单元并发与同步时序**。

```mermaid
sequenceDiagram
    autonumber
    participant HBM as "HBM3e / L2 Cache"
    participant IDX as "Index/Sched Warp\n(WG1 Warp7 / CLC)"
    participant TMA as "TMA Producer Warp\n(WG1 Warp5 / Warp11)"
    participant MB as "mbarrier 环与\nNamedBarrier"
    participant SMEM as "SMEM (<=227 KiB)\nraw_quant / SW128 Tile"
    participant DEQ as "Dequant WG\n(WG2, 208 Reg)"
    participant MMA as "MMA Warp\n(WG1 Warp4, tcgen05)"
    participant TMEM as "TMEM (512 列/SM)\nO | Q | P"
    participant CONS as "Consumer WG\n(WG0, 224 Reg)"
    participant OUT as "HBM / NVLink /\nPDL 后继核"

    Note over HBM,OUT: "阶段 0：初始化与前驱核重叠 (PDL)"
    MMA->>TMEM: "Allocator1Sm().allocate(512)"
    TMA->>MB: "bar_q_tma.expect_tx(MMA_M*D_Q*2)"
    HBM-->>SMEM: "tma_Q_SW128 异步搬运 (EVICT_FIRST)"
    SMEM-->>MB: "硬件完成字节计数 -> bar_q_tma 翻转"
    MMA->>MB: "wait(bar_q_tma) + tcgen05_after_thread_sync()"
    SMEM->>TMEM: "UTCCP 128dp256bit (Q -> TMEM[256..384])"
    MMA->>MB: "umma_arrive_noelect(bar_q_utccp)"

    Note over HBM,OUT: "阶段 1..k：稳态多级软件流水线 (NUM_BUFS=2, NUM_RAW_BARS=2)"
    par "索引与 TMA 预取 (第 k+1 块)"
        IDX->>MB: "int2 LDG + 除余页坐标 -> bar_valid_coord_ready[i]"
        TMA->>MB: "wait(bar_raw_free[b]) / wait(bar_wg1_past_raw)"
        HBM-->>SMEM: "tma_gather4 抓取 576B FP8 / 288B FP4 交错行"
        SMEM-->>MB: "complete_tx::bytes -> bar_raw_ready[b]"
    and "反量化流水 (第 k 块, 无 Bank Conflict)"
        DEQ->>MB: "wait(bar_raw_ready[b]) & wait(bar_sv_done[b], phase^1)"
        SMEM->>DEQ: "LDS.64(FP8) / LDS.32(FP4) + PRMT 取 scale"
        DEQ->>SMEM: "cvt.rn.bf16x2 -> st.weak.shared.b128 (SW128)"
        DEQ->>MB: "fence_view_async_shared + arrive(bar_quant_part_dequant_ready[b], bar_raw_free[b])"
    and "Tensor Core 异步发射 (第 k 块, 单线程 elect)"
        MMA->>MB: "wait(bar_quant_part_dequant_ready[b]) + tcgen05_after_thread_sync()"
        TMEM->>MMA: "utcmma_ts: QK^T Dual-GEMM (A=TMEM[Q], B=SMEM[K])"
        MMA-->>TMEM: "累加结果写入 TMEM[400..464] (P)"
        MMA->>MB: "tcgen05.commit -> bar_qk_done[b]"
    and "Softmax & Rescale & SV 发射 (第 k-1/k 块)"
        CONS->>MB: "wait(bar_valid_coord_ready[i]) & wait(bar_qk_done[b])"
        TMEM->>CONS: "tmem_ld 读 P -> mask + rowwise_max_buf"
        CONS->>SMEM: "online softmax -> S (bf16x2) 写 s_p.s"
        CONS->>MB: "arrive(bar_so_ready[b], bar_valid_coord_free[i])"
        MMA->>MB: "wait(bar_so_ready[b])"
        SMEM->>MMA: "utcmma_ss: SV (A=SMEM[S], B=SMEM[V]) -> TMEM[0..256] (O)"
        MMA->>MB: "tcgen05.commit -> bar_sv_done[b]"
    end

    Note over HBM,OUT: "阶段 E：Epilogue 与 PDL 尾部重叠"
    CONS->>MB: "wait(bar_sv_done[last]) + tcgen05_after_thread_sync()"
    CONS->>OUT: "cudaTriggerProgrammaticLaunchCompletion() (提前拉起 Combine/后继核)"
    TMEM->>CONS: "tmem_ld_32dp32bNx 读 O -> /li -> BF16/FP32"
    CONS->>SMEM: "ST.128 写入 SW128 sO / stride=520 o_accum_buf"
    SMEM-->>OUT: "tma_store (SM90_BULK_COPY_S2G / TMA) 异步落盘"
    OUT->>OUT: "后继核执行 cudaGridDependencySynchronize() 后读取 (禁 __ldg)"
```

### 2.2 文字解读：为何 SM100 呈现“五流并发”？

1. **控制面与数据面彻底解耦**：在 Hopper SM90 上，参与 `wgmma` 的 128 个线程（Warpgroup）必须自己持有累加器寄存器 `D`，因此 Tensor Core 计算与寄存器文件紧密耦合。而在 Blackwell SM100 上，**MMA 发射仅需单个 Warp 内的 1 个 elected 线程**（如 `FlashMLA` [`head64/kernel.cuh#L411`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L411) 的 `warp_idx == 4 && elect_one_sync()`），`Q` 与累加器 `P`/`O` 直接驻留片上 **TMEM (512 列)**，从而把 `WG0`（224 Reg，Softmax/Epilogue）与 `WG2`（208 Reg，KV 反量化）完全解放出来 `[A]`。
2. **双层 `mbarrier` 环消除伪串行**：原始字节搬运（`bar_raw_ready`/`bar_raw_free` 或 `NUM_RAW_BARS=2` 的 `bar_raw_kv_full`/`bar_wg1_past_raw`）、反量化 tile（`bar_quant_part_dequant_ready`/`bar_sv_done`）以及索引元数据（`NUM_INDEX_BUFS=4` 的 `bar_valid_coord_ready`/`bar_valid_coord_free`）各自独立维护环形索引与奇偶 `phase`，让 TMA 预取、反量化、Tensor Core、Softmax 与 Epilogue 在时间上完全交错 `[A]`。
3. **PDL 消除 Grid 尾效应气泡**：在 `head64/kernel.cuh`（代码保留了触发点但当前发射处注释了 PDL 属性以规避潜在编译器 Bug，详见 8.3 节）及 `DeepGEMM` 的全系 SM100 算子中，生产者核在完成最后一次 TMEM 计算依赖后提前发出 `cudaTriggerProgrammaticLaunchCompletion()`，让后继核得以并行完成 SMEM/TMEM 初始化，再于读取上游数据前停在 `cudaGridDependencySynchronize()` `[A]`。

---

## 3. 原理解释：DeepSeek 源码视角下的 20 个 GPU 硬件核心主题

### 3.1 完整物理数据路径总览

一个典型 DeepSeek-V4.1-Flash SM100 算子的物理数据通路如下（按字节真实流经的硅片结构排序）`[A][B][C]`：

```text
HBM3e (8 TB/s 级)
  └─> L2 Cache (126 MB, 配合 L2::cache_hint: EVICT_FIRST / EVICT_LAST / no_allocate)
        ├─[异步 DMA, 绕过 L1/Reg]─> TMA / tma_gather4 / cp.async.bulk ──┐
        └─[标量/向量, 需注意 PDL]─> LDG.256 / LDG.128 / __ldg (.nc)    │
                                                                       ▼
                                                        SMEM (<=227 KiB/CTA, 32 Banks, Swizzled)
                                                          ├─ raw_quant (576B FP8 / 288B FP4)
                                                          │    └─> LDS.64/32 -> Reg -> cvt.rn.bf16x2 -> STS.128 (SW128)
                                                          ├─ UTCCP (tcgen05.cp) ──> TMEM (512 cols × 128 lanes × 32b = 256 KB/SM)
                                                          └─ UMMA 描述符 (desc_a / desc_b) ──┐
                                                                                             ▼
                                                        5th-Gen Tensor Core (tcgen05.mma, 1-CTA / 2-CTA)
                                                          └─ 累加器 D / 原生 block_scale ──> TMEM
                                                                                             │
                                                        tmem_ld_32dp32bNx (+ fence_view_async_tmem_load)
                                                                                             ▼
                                                        Consumer Reg (exp2f / online softmax / RMSNorm / FP8 Cast)
                                                                                             │
                                                        ST.128 (SW128 / stride=520) ──> SMEM
                                                                                             │
                                                        TMA Store / STG.256 (L1::no_allocate, L2::evict_first)
                                                                                             ▼
                                                        L2 Cache ──> HBM3e / NVLink 5 (P2P) / RDMA (NCCL GIN GDAKI)
```

#### 3.1.1 SM100 单个 SM 内部存储与执行层级物理图（位/字节级）`[A][B][C]`

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  Off-SM 片外与共享存储层级                                                    │
│  HBM3e (192 GB, ~7.7-8.0 TB/s) ◄──► L2 Cache (126 MB, Slice 局部性感知)       │
│   └─ Cache Hint: L2::EVICT_FIRST (流式 KV/输出) | EVICT_LAST (共享 Fn 权重)   │
└───────────────────────────────┬──────────────────────────────────────────────┘
                                │ 异步 DMA (TMA, 128B 对齐) / LDG.256 (32B/thread)
                                ▼
┌──────────────────── Blackwell SM100 单个 SM (共 148 SMs) ─────────────────────┐
│ ┌──────────────────────────────────────────────────────────────────────────┐ │
│ │ Shared Memory (物理 228 KiB / 单 CTA 可寻址上限 227 KiB = 232,448 B)       │ │
│ │ 32 Banks × 4 B = 128 B/cycle (SW128 XOR 消冲突 + union/offsetof 错峰复用) │ │
│ │  ┌───────────────────────┬────────────────────────┬────────────────────┐ │ │
│ │  │ raw_quant[2] (align128)│ dequant[2] / q (SW128) │ s_p / o_accum      │ │ │
│ │  │ FP8: 576 B/row        │ BF16 K-major 8×128B    │ stride=520 FP32    │ │ │
│ │  │ FP4: 288 B/row        │ (union 复用, ≥sizeof(Q))│ (+8 bank padding)  │ │ │
│ │  └───────────┬───────────┴───────────┬────────────┴──────────▲─────────┘ │ │
│ └──────────────┼───────────────────────┼───────────────────────┼───────────┘ │
│    LDS.64/32   │                       │ UTCCP (tcgen05.cp)    │ ST.128      │
│    (反量化读)   ▼                       │ 128dp256bit           │ (SW128/520) │
│  ┌──────────────────────┐              ▼                       │             │
│  │  5th-Gen Tensor Core │◄─────► ┌──────────────────────────────────────┐    │
│  │  (tcgen05.mma UMMA)  │  acc   │ TMEM (256 KB / SM)                   │    │
│  │  • 单线程 elect 发射  │  D     │ 512 cols × 128 lanes × 32 bit        │    │
│  │  • cta_group::1 / 2  │        │ [  0,256): O (FP32, 256 cols)        │    │
│  │  • 原生 MXF4/MXF8    │        │ [256,384): Q (BF16 dual-rail, 128c)  │    │
│  │    block_scale       │        │ [400,464): P (FP32, 64 cols)         │    │
│  │  • tcgen05.commit -> │        │ [SFA/SFB]: Mega-MoE UE8M0 scales     │    │
│  │    mbarrier 异步通知  │        └─────────────────┬────────────────────┘    │
│  └──────────────────────┘                          │ tmem_ld_32dp32bNx       │
│                                                    │ + fence_view_async_tmem │
│                                                    ▼                         │
│ ┌──────────────────────────────────────────────────────────────────────────┐ │
│ │ Register File (65,536 × 32-bit Reg = 256 KB / SM)                        │ │
│ │ setmaxnreg 非对称重配 (8 对齐, [24,256], head64: 224 + 72 + 208 = 504)    │ │
│ │  ┌──────────────────┬──────────────────┬──────────────────────────────┐  │ │
│ │  │ WG0 (224 Reg)    │ WG1 (72 Reg)     │ WG2 (208 Reg)                │  │ │
│ │  │ Softmax/Epilogue │ MMA/TMA/Idx 调度 │ FP8/FP4 反量化 (单 asm 块)    │  │ │
│ │  └────────┬─────────┴────────┬─────────┴──────────────┬───────────────┘  │ │
│ └───────────┼──────────────────┼────────────────────────┼──────────────────┘ │
│             ▼                  ▼                        ▼                    │
│ ┌──────────────────────────────────────────────────────────────────────────┐ │
│ │ Execution Units: FP32 / BF16x2 (HMUL2/FMA) │ SFU (exp2f/rcp) │ ALU/INT   │ │
│ │  • PRMT (prmt.b32): FP4 scale 字节广播 (0x11*k) & 比较掩码压包 (0x7531)   │ │
│ │  • lop3.b32 (0x1e) + dp4a.s32.s32 (0xF8FCFEFF) + cvt.rn.bf16x2.e2m1x2    │ │
│ └──────────────────────────────────────────────────────────────────────────┘ │
│  输出通路: SMEM ──► TMA Store (EVICT_NORMAL) / STG.256 (L1::no_allocate)     │
│            ──► L2 Cache ──► HBM3e / NVLink 5 (red_add_rel_sys) / RDMA GIN    │
└──────────────────────────────────────────────────────────────────────────────┘
```

#### 3.1.2 SMEM 32 Banks × 4 B = 128 B/cycle 与 SW128 XOR 消冲突示意图 `[A]`

SMEM 一行物理宽度为 **32 banks × 4 B = 128 B/cycle**（单 bank 每周期服务 4 B）。`FlashMLA` `dequant_utils.cuh#L66-L67` 将每 128 B 拆为 **8 个 16 B Chunk（`c = 0..7`，每 Chunk 跨 4 个 Bank）**，并以原子内行号 `r_a = group_idx % 8` 执行 3-bit XOR：`phys_col = c ^ r_a`：

```text
物理 Bank 分组:  [B00-03] [B04-07] [B08-11] [B12-15] [B16-19] [B20-23] [B24-27] [B28-31]
Chunk 字节偏移:   0..15B  16..31B  32..47B  48..63B  64..79B  80..95B  96.111B 112.127B

[A] 无 Swizzle (stride=128B) — 按列读取 c=0 产生 8-way Bank Conflict!
    r_a=0:  [c=0]    c=1      c=2      c=3      c=4      c=5      c=6      c=7
    r_a=1:  [c=0]    c=1      c=2      c=3      c=4      c=5      c=6      c=7
    r_a=2:  [c=0]    c=1      c=2      c=3      c=4      c=5      c=6      c=7
    ...      ^^^ 8 行全部撞进 B00-03 -> 串行化为 8 个周期 (带宽跌至 1/8)!

[B] SW128 XOR (phys_col = c ^ r_a) — 行写 ST.128 与列读 UMMA/LDS 同时 0 冲突!
    r_a=0:  [c=0]    c=1      c=2      c=3      c=4      c=5      c=6      c=7
    r_a=1:   c=1    [c=0]     c=3      c=2      c=5      c=4      c=7      c=6
    r_a=2:   c=2     c=3     [c=0]     c=1      c=6      c=7      c=4      c=5
    r_a=3:   c=3     c=2      c=1     [c=0]     c=7      c=6      c=5      c=4
    r_a=4:   c=4     c=5      c=6      c=7     [c=0]     c=1      c=2      c=3
    r_a=5:   c=5     c=4      c=7      c=6      c=1     [c=0]     c=3      c=2
    r_a=6:   c=6     c=7      c=4      c=5      c=2      c=3     [c=0]     c=1
    r_a=7:   c=7     c=6      c=5      c=4      c=3      c=2      c=1     [c=0]
             ───► 任意固定逻辑列 c=0 横跨 r_a=0..7 恰好独占全部 8 组 Bank (0 冲突, 128 B/cycle)
             ───► 任意固定物理行 r_a 横跨 c=0..7 亦为双射排列 (0 冲突, 128 B/cycle)

[C] 其余三类行步长错位消冲突 (FlashMLA head64 / dequant_utils.cuh):
    • FP8 raw (576 B/row):  576 mod 128 = 64 B (+16 banks)  -> 相邻行错开半圈, LDS.64 零冲突
    • FP4 raw (288 B/row):  288 mod  64 = 32 B (+ 8 banks)  -> 4 行分落 4 个 Bank 季区, LDS.32 零冲突
    • o_accum (520 FP32):   520 mod  32 =  8 banks          -> 相对 512 错开 8 个 Bank, 写回零冲突
```

---

### 主题 1：SM 架构（SM90 Hopper vs SM100/SM103 Blackwell 微架构差异）

| 硬件维度 | Hopper SM90 (H100 SXM) `[B]` | Blackwell SM100/SM103 (B200 SXM) `[B]` | DeepSeek 源码适配体现 `[A]` |
| :--- | :--- | :--- | :--- |
| SM 数量 | 132 SMs | 148 SMs | `DeepGEMM` / `FlashMLA` 持久化 `kNumSMs` 动态适配 |
| L2 Cache 容量 | 50 MB | 126 MB | 显式 `EVICT_FIRST` / `EVICT_LAST` 精细控驻留 |
| HBM 带宽 | 3.35 TB/s (HBM3) | ~7.7–8.0 TB/s (HBM3e) | 解码核 `FP4` KV 进一步压缩访存字节数 |
| Tensor Core 代际 | 第 4 代（`wgmma`） | 第 5 代（`tcgen05.mma` / UMMA） | `FlashMLA` 于 2026.09.30 移除 SM90，专攻 `sm_100a`/`sm_103a` |
| 累加器物理位置 | 线程 Register File | 专用 **TMEM（256 KB / SM）** | 彻底解除 `O`/`P` 累加器对通用寄存器的挤压 |
| 原生低精度 | FP8（E4M3/E5M2） | FP8 / FP6 / **FP4（MXF4/MXF8F6F4）** + 原生 `block_scale` | `tcgen05.cuh` 提供 `MXF4` / `MXF8F6F4` 封装 |
| Dense 峰值算力（BF16 / FP8 / FP4） | ~989 / ~1979 TFLOPS / 不支持 | ~2250 / ~4500 / ~9000 TFLOPS | 见第 8 章 Roofline 对比 |
| 单 GPU NVLink 双向带宽 | 900 GB/s (NVLink 4) | 1800 GB/s (NVLink 5) | `DeepEP` / `DeepGEMM` `nvlink_barrier` 对称内存协同 |
| 编译目标差异 | `sm_90a` | **`sm_100a` vs `sm_103a`** | `FlashMLA` `setup.py#L26-L29` 注释说明：`sm_100a`/`sm_103a` 不可退化为 `sm_100f`，因内核使用 `cvt` `.scaled::n2::ue8m0`；`sm_103a` 额外生成更优 `exp` 代码，`core_attn/kernel.cuh#L20-L24` 在 SM103A 启用 `tmem_ld_red_32dp32bNx` |

### 主题 2：Thread、Warp、Warpgroup、Block、Cluster（2-CTA MMA 与 16-CTA `v3_cluster`）

Blackwell 延续并强化了 **5 级执行层次**：
- **Thread**（标量/向量执行单元）→ **Warp**（32 线程，SIMT 锁步调度与 `__shfl_sync` / `__ballot_sync` / `elect_one_sync` 粒度）→ **Warpgroup**（4 个连续 Warp = 128 线程，`setmaxnreg` 与 `wgmma` 的最小硬件粒度）→ **Block / CTA**（共享 227 KiB SMEM 与 512 列 TMEM）→ **Thread Block Cluster**（多个 CTA 通过高速片上网络共享 **Distributed Shared Memory, DSMEM** 并协同执行 `cta_group::2` MMA 或跨 CTA 归约）`[A][B]`。

DeepSeek 源码中有两种极具代表性的 Cluster 用法：
1. **2-CTA MMA（`cta_group::2`）**：`FlashMLA` `core_attn` 在 `H_Q = 128` 时启用 2-CTA Cluster（[`setup.py#L37-L38`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/setup.py#L37-L38)，[`core_attn/config.h#L251-L265`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L251-L265)），`TiledMMA_QK` 切换到 `SM100_MMA_F16BF16_2x1SM_TS_NOELECT`，`TiledMMA_SV` 通过置换 Layout 让 **CTA0 负责 `V[:, 0:256]`、CTA1 负责 `V[:, 256:512]`**，两颗 SM 协作完成 `M=128` 的大 Tile MMA `[A]`。`DeepGEMM` 的 `tcgen05.cuh` 也为每种精度都配齐了 `cta_group::1` 与 `cta_group::2`（`2x1SM`）双版本 `[A]`。
2. **16-CTA `v3_cluster`**：`DeepSelect` 的 [`v3_cluster/topk_select.cuh#L57-L69`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh#L57-L69) 为避免单序列扫描时的 wave quantization，强制 `cluster_size == 16`：16 个 CTA 并行扫描同一条序列的 16 个分片，得出各自本地 Top-K 后，用 **`cute::set_block_rank(..., 0)` + `st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.s32`** 直接把候选键值对异步写入 CTA0 的共享内存（绕过 HBM），再由 CTA0 完成最终归约 `[A]`。

### 主题 3：Register File（非对称 `setmaxnreg` 重配与零 Spill 门禁）

每个 SM 的通用寄存器文件总量固定为 **65,536 个 32-bit 寄存器（256 KB）**`[B]`。默认情况下，CTA 内各 Warpgroup 平均分配寄存器；但在 Warp Specialization 下，TMA/MMA 发射 Warp 只需要 32~72 个寄存器，而 Softmax、反量化、Epilogue Warpgroup 极度饥渴寄存器。

PTX `setmaxnreg.inc` / `setmaxnreg.dec`（CUTLASS 封装为 `warpgroup_reg_alloc<N>()` / `warpgroup_reg_dealloc<N>()`）要求 **`N` 为 8 的倍数且 ∈ [24, 256]**`[A]`：
- **`FlashMLA` `head64` Decode**（3 WG = 384 线程，总预算 `3 × 128 × 128` 仍可由 SM 64K 寄存器 pool 覆盖，实际配置 `224 + 72 + 208 = 504` per-thread-slot，`504 × 128 = 64,512 ≤ 65,536`）：
  - `WG0`（Scale & Exp + Epilogue）：`warpgroup_reg_alloc<224>()`（[`head64/kernel.cuh#L170`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L170)）`[A]`
  - `WG1`（MMA + TMA + Indices 轻载调度）：`warpgroup_reg_dealloc<72>()`（[`head64/kernel.cuh#L408`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L408)）`[A]`
  - `WG2`（FP8/FP4 反量化）：`warpgroup_reg_alloc<208>()`（[`head64/kernel.cuh#L624`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L624)）`[A]`
- **`FlashMLA` `core_attn`**（4 WG = 512 线程）：[`core_attn/config.h#L174-L182`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L174-L182) 中 1-CTA Prefill（`WIDE_WG0`）配为 **`256 / 56 / 72 / 128`**（和为 512），其余配为 **`184 / 128 / 72 / 128`**，并用 `static_assert` 强约束 8 对齐与 `[24, 256]` 边界 `[A]`。
- **`DeepGEMM` `Mega-mHC`**（6 WG = 768 线程）：[`sm100_mega_mhc_inference.cuh#L79-L88`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L79-L88) 显式约束 `(32 + 136*2 + 40*2 + 96) * 128 = 61,440 ≤ 64,512`（相对 64,512 门限再留出 3,072 寄存器余量，相对 65,536 物理总数留出 4,096），且 `kRegisterBudget = 480 <= 80 * 6` 不超过入场寄存器池 `[A]`。

> **关键工程细节**：`head64/kernel.cuh#L98` 与 `L409`、以及 `sm100_mega_mhc_inference.cuh#L95-L96` 均明确注释：绝不能把运行时索引计算放到 `warpgroup_reg_dealloc/alloc` 边界之前，否则跨重配存活的变量会迫使 `ptxas` 产生寄存器溢出（Register Spill）到 Local Memory `[A]`！

### 主题 4：Shared Memory（227/228 KiB 极限分配、Union 复用与 `offsetof` 别名）

Blackwell SM100 与 Hopper 相同，每 SM 最大可配置 SMEM 为 **228 KiB**，受驱动/硬件保留 1 KiB 影响，**单 CTA 可寻址动态共享内存上限为 227 KiB（232,448 Bytes）**`[A][B]`。因此 DeepSeek 多个核心算子都写了硬性编译期断言：
- `FlashMLA` [`head64/kernel.cuh#L731`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L731)：`static_assert(smem_size <= 227*1024);` `[A]`
- `FlashMLA` [`core_attn/config.h#L297`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L297)：`static_assert(sizeof(SharedMemoryPlan) <= 227 * 1024);` `[A]`
- `DeepGEMM` [`sm100_bf16_gemm_nt_with_add_norm_n1024_k2816.cuh#L373`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/experimental/sm100_bf16_gemm_nt_with_add_norm_n1024_k2816.cuh#L373)：`sizeof(SharedStorage) <= 232448` `[A]`

在 227 KiB 天花板下，**生命周期错峰复用** 是必修课：
1. **`union` 别名复用**：在 `FlashMLA` [`head64/config.h#L141-L161`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L141-L161) 中，`u.qo`（`q` + `o_buf`/`o_accum_buf`）与 `u.kv`（`dequant[2]` + `raw_quant[2]`）共用同一段 SMEM，并通过 `static_assert(sizeof(dequant) >= sizeof(bf16) * (MMA_M*D_Q))` 保证 `Q` 拷贝不会踩坏后方的 `raw_quant`；同时 `s_p.p_exchange_buf` 与 `s_p.s` 也共用同一块空间（靠 `NamedBarriers::wg0_sync` 隔离读写阶段）`[A]`。
2. **`offsetof` 精确切分可复用前缀**：在 `DeepGEMM` [`sm100_fp8_fp4_mega_moe_inference.cuh#L230`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L230) 中，`constexpr uint32_t kNumReusableSmemBytes = offsetof(SharedStorage, reduction);` 将位于 `reduction` 之前的发送缓冲、`smem_d`、`smem_a`、`smem_b`、`smem_sfa/b` 全部纳入阶段间可复用区，而把 `reduction`、`task_infos` 与所有 `mbarrier` 放在后面免遭覆盖 `[A]`。

### 主题 5：Global Memory (HBM3e)

Blackwell B200 搭载 HBM3e 显存（单卡高达 192 GB，峰值带宽 ~7.7–8.0 TB/s）`[B]`。但在真实 Decode/Indexer 负载中，HBM 远不是“无限带宽池”：
- **KV Cache 压缩直击带宽墙**：`FlashMLA` 为 V4.1 设计了 `528 B/token`（FP8）与 `288 B/token`（FP4，仅作 `extra_k_cache`）的紧凑交错行格式（原数据紧跟 scale，一次 `tma_gather4` 同步取回），相对于旧版 Hopper 656 B 格式，主 KV 流量降低超过 **56%**（`1 - 288/656 ≈ 56.1%`）`[A][C]`。
- **跨层去碎片与单次读**：`DeepSelect` 仅对输入打分张量做**随机块序的单遍流式读取**（[`DeepSelect-deep-dive.zh.md#L48`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/docs/DeepSelect-deep-dive.zh.md#L48)），避免多轮 Pass 反复穿透 HBM3e `[A][B]`。

### 主题 6：L1/L2 Cache（`__ldg` 禁用、`evict_first`/cold 策略、PDL 同步与 Locality Domain）

SM100 提供 **126 MB L2 Cache**`[B]`，DeepSeek 对缓存层次的控制极度克制而精准：
1. **显式逐出策略（`L1::no_allocate` + `L2::cache_hint`）**：
   - 在 `DeepGEMM` [`ptx/ld_st.cuh#L250-L276`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/ld_st.cuh#L250-L276) 中，`ld_evict_first` / `st_evict_first` 使用 `ld/st.weak.global.L1::no_allocate.L2::cache_hint.v4.b32` 搭配 `CacheHintSm100::EVICT_FIRST`，避免一次性流式数据污染 L1/L2；
   - 在 `Mega-mHC` [`sm100_mega_mhc_inference.cuh#L210-L214`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L210-L214) 中，跨所有 token 共享的权重 `Fn` 显式标记 **`EVICT_LAST`** 以钉死在 L2；
   - 在 `DeepGEMM` [`ptx/tma.cuh#L80-L106`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tma.cuh#L80-L106) 中，`tma_load_1d` 默认 `EVICT_FIRST`（用完即弃），`tma_store_1d/2d` 默认 `EVICT_NORMAL`（写后常被下一算子马上读取）。
2. **PDL 场景强制禁用 `__ldg`**：`__ldg` 会走只读纹理/常量缓存路径（`.nc`），编译器与硬件可能将其调度在 `cudaGridDependencySynchronize()` 之前或读到前驱核写入前的旧缓存行！因此三处核心源码都留下了血淋淋的防呆注释：
   - `FlashMLA` [`combine.cu#L97`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/combine/combine.cu#L97)：`// NOTE We don't use __ldg here since it is incompatible with PDL` `[A]`
   - `DeepEP` [`dispatch_copy_epilogue.cuh#L60`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.cuh#L60) 与 [`combine_reduce_epilogue.cuh#L61`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/combine_reduce_epilogue.cuh#L61)：`// NOTES: PDL is used, please do not use __ldg` `[A]`
3. **L2 局部性探测（Locality Domain）**：`DeepGEMM` 新增 [`sm100_locality_domain.cuh#L8-L24`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_locality_domain.cuh#L8-L24)，通过 `ld.global.cg`（绕过 L1、直达 L2）的指针追逐微基准测量不同 SM 对各 L2 Slice 的访问延迟周期，从而为持久化任务分发建立拓扑感知映射 `[A]`。
4. **冷分支（Cold）提示优化**：在 `TileKernels` [`swiglu_forward_cuda.py#L43-L46`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/swiglu_forward_cuda.py#L43-L46) 中，对极少触发的窄输出 clamp 计数器使用 `__builtin_expect(..., 0)` 冷路径提示，避免 `nvcc` 生成投机性的 `IADD3 + IMAD.MOV` 回退指令对与 `FSEL` `[A]`。

### 主题 7：Tensor Core（第 5 代 `tcgen05`、TMEM 512 列与原生 `block_scale`）

Blackwell 第 5 代 Tensor Core 带来三项质变 `[A][B]`：
1. **TMEM（Tensor Memory）**：每个 SM 独立拥有 **128 lanes × 512 cols × 32 bit = 256 KB** 的专用片上矩阵存储器 `[B]`。在 `FlashMLA` `head64` 中，512 列被静态划分为：
   - `[0, 256)`：`O` 累加器（FP32）
   - `[256, 384)`：`Q`（BF16 双 rail 打包，通过 `SM100_UTCCP_128dp256bit_1cta` 从 SMEM 搬入）
   - `[400, 464)`：`P` 临时得分（FP32）
   见 [`head64/config.h#L78-L85`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L78-L85) `[A]`。
   而在 `core_attn` 中（[`core_attn/config.h#L231-L249`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L231-L249)），`O`、`Q` 与双缓冲 `P_0/P_1` 通过 `static_assert(... <= 512)` 精打细算塞满 512 列 `[A]`。
2. **原生硬件 `block_scale`**：无需像 Hopper 那样在 CUDA Core 上用 FFMA 软件缩放，SM100 支持把 UE8M0 缩放因子直接放入 TMEM（如 `Mega-MoE` [`sm100_fp8_fp4_mega_moe_inference.cuh#L240-L246`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L240-L246) 中 `kTmemStartColOfSFA` 与 `kTmemStartColOfSFB`），在单条 `tcgen05.mma.kind::mxf8f6f4.block_scale` 或 `.kind::mxf4.block_scale.block32` 指令内由硬件自动应用 `[A]`。
3. **跨线程域内存序围栏**：TMEM 读写必须配合 `tcgen05.fence::before_thread_sync` / `tcgen05.fence::after_thread_sync` 与 `cutlass::arch::fence_view_async_tmem_load()`（见第 6 节源码剖析）`[A]`。

### 主题 8：TMA（`tma_load_1d` / `tma_store` / `tma_gather4` / Multicast）

TMA（Tensor Memory Accelerator）是卸载地址计算与多维越界检查的专用硬件 DMA 引擎：
- **1D/2D/3D Bulk Load & Store**：`DeepGEMM` [`ptx/tma.cuh#L80-L132`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tma.cuh#L80-L132) 封装了带 `L2::cache_hint` 的 `cp.async.bulk` 与 `cp.async.bulk.tensor.{2d,3d}`。
- **硬件原生 `tma_gather4`**：稀疏注意力最大的痛点是离散 token 行收集。SM100 新增 `tile::gather4` 修饰符（[`ptx/tma.cuh#L140-L153`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tma.cuh#L140-L153)），单条指令携带 4 个离散 `row_idx`（`int4`），将 4 行交错 KV+Scale 一次性异步写入 SMEM 并触发 `mbarrier::complete_tx::bytes` `[A]`。
  - **硬件踩坑警示**：`FlashMLA` [`core_attn/config.h#L150-L151`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L150-L151) 指出：`tma_gather4` 的 SMEM 目标地址**必须 128 B 对齐**（仅按 PTX 文档的 16 B 或 64 B 对齐会在真实硬件上触发 misaligned address 异常）`[A]`！
- **Cluster Multicast**：`DeepGEMM` 的 `tma::copy<..., kMulticast>` 与 `kerutils` 的 `clusterlaunchcontrol.try_cancel...multicast::cluster::all`（[`sm100/intrinsics.cuh#L138-L142`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/3rdparty/kerutils/include/kerutils/device/cuda/sm100/intrinsics.cuh#L138-L142)）允许一次全局读或一次 CLC 调度响应同时广播给 Cluster 内所有 CTA `[A]`。
- **Device 端动态改写 TensorMap**：[`ptx/tma.cuh#L18-L32`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tma.cuh#L18-L32) 通过 `tensormap.replace.tile.global_address/dim/stride.shared::cta.b1024` 实现 MoE / 变长输入下的零 Host 介入描述符热更新 `[A]`。

### 主题 9：WGMMA 与 UMMA 指令对比

| 特性 | SM90 `wgmma` (`ptx/wgmma.cuh`) | SM100 `tcgen05.mma` UMMA (`ptx/tcgen05.cuh`) |
| :--- | :--- | :--- |
| 发射线程粒度 | 整个 Warpgroup（128 线程协同 `sync.aligned`） | **单线程（1 elected thread）** |
| 操作数位置 | `A` 可在 Reg/SMEM，`B` 在 SMEM，`D` **必须在 Reg** | `A` 可在 TMEM/SMEM，`B` 在 SMEM，`D` **必须在 TMEM** |
| 完成同步原语 | `wgmma.fence` + `wgmma.commit_group` + `wgmma.wait_group N` | `tcgen05.commit.mbarrier::arrive::one`（异步通知 `mbarrier`） |
| 多 SM 协作 | 不支持单指令 2-CTA | 原生支持 `cta_group::2`（`2x1SM`） |
| 原生块缩放 | 不支持（需 CUDA Core 后乘 FP32 scale） | 原生 `.kind::mxf8f6f4.block_scale` / `.kind::mxf4.block_scale.block32` |

两者真实 PTX 封装源码的逐行对比见第 6.1 节 `[A]`。

### 主题 10：Warp Specialization（生产 / 消费 / 调度 / 通信分离）

DeepSeek 把 CTA 内部的 Warp 拆成专职流水线角色，而不是让所有线程同质化跑同一个循环：
- **`FlashMLA` `head64`（3 WG = 12 Warps）**：WG0（w0–3，224 Reg）负责 Softmax/Rescale/Epilogue；WG1（w4–7，72 Reg）中 w4 发射 UTCCP+UMMA、w5 发射 `tma_gather4`、w6 空闲、w7 做 `int2 LDG` 索引除余与掩码生成；WG2（w8–11，208 Reg）专职 FP8/FP4 反量化 `[A]`。
- **`FlashMLA` `core_attn`（4 WG = 16 Warps）**：在 Decode 模式下，WG2 的 4 个 Warp 进一步细分为 MMA（w8）、硬件 **CLC 动态任务取消/获取**（w9）、Indices（w10）与 Gather Front（w11）`[A]`（[`core_attn/config.h#L193-L202`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L193-L202)）。
- **`DeepGEMM` `Mega-mHC`（6 WG = 24 Warps）**：WG0（32 Reg）拆成 IO TMA Load（w0）、Fn TMA Load（w1）、HC MMA（w2）、TMEM Alloc（w3）；WG1–2（136 Reg）做 Post；WG3（40 Reg）做 Workspace Epilogue；WG4（40 Reg）做 Mix；WG5（96 Reg）做 RMSNorm `[A]`（[`sm100_mega_mhc_inference.cuh#L165-L169`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L165-L169)）。

### 主题 11：Software Pipeline（多级环形缓冲、`mbarrier` 奇偶翻转与 `NUM_RAW_BARS=2`）

Hardware `mbarrier` 内部自带 1-bit `phase`（0/1 交替翻转）用于区分前后两代消费者/生产者。当 Ring Buffer 回绕时，`phase ^= 1` 即可复用同一个 barrier 而无需昂贵的重置：
- `FlashMLA` [`head64/kernel.cuh#L153-L164`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L153-L164) 的 `RingState`：每完成 `NUM_BUFS=2` 步翻转 `bar_phase`，每完成 `NUM_INDEX_BUFS=4` 步翻转 `index_bar_phase` `[A]`。
- `DeepGEMM` [`ptx/tma.cuh#L64-L78`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tma.cuh#L64-L78) 的 `mbarrier_wait_and_flip_phase` 直接在循环内调用 `mbarrier.try_wait.parity.shared::cta.b64`（带超时参数 `0x989680` = 10M ticks）并在返回前执行 `phase ^= 1` `[A]`。
- **`NUM_RAW_BARS = 2`**：在 `FlashMLA` [`core_attn/config.h#L223-L227`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L223-L227) 与 [`core_attn/kernel.cuh#L1441-L1450`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.cuh#L1441-L1450) 中，如果只有 1 个 `bar_raw_kv_full`，第 `k+1` 块的 `gather4` front 必须等第 `k` 块数据完全到达后才能发射，front 发射延迟会串联进每一块传输时间；引入交替的一对 barrier（`NUM_RAW_BARS = 2`）后，第 `k+1` 块的 front 只需等待 WG1 通过 `bar_wg1_past_raw` 确认已越过第 `k-1` 块即可提前发射，完全隐藏 front 开销 `[A]`！

### 主题 12：Occupancy（低 Occupancy 换取极致单 CTA 吞吐）

传统 CUDA 教科书常把“提升 Occupancy”当作金科玉律，但在 SM100 Tensor Core 算子中恰恰相反：**`FlashMLA` `head64`、`DeepGEMM` `Mega-mHC`/`Mega-Gate`/`Mega-MoE` 与 `DeepSelect` `v3_cluster` 全部采用 `__launch_bounds__(..., 1)`（即 Occupancy = 1 CTA/SM）** `[A]`！

原因很直接：单 CTA 独占 **227 KiB SMEM + 512 列 TMEM + ~64K Registers**，已经可以通过 **Warpgroup 级多流水线 + 多级环形缓冲** 在单 SM 内填满指令级并行（ILP）与内存级并行（MLP）。唯有部分小 `MAX_TOPK` / 轻量 `DeepSelect` 非 Cluster 核（如 `numthreads_256_occupancy_2`）才选用 Occupancy = 2（[`common_parts.cuh#L116`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L116) 甚至据此动态决定 CUB `BlockRadixSort` 是否关闭 `MemoizeOuterScan` 以控寄存器）`[A]`。

### 主题 13：Register Pressure（零 Spill 构建门禁与 I-Cache `COMPACT_PER_JOB_CODE`）

1. **自动化零 Register Spill 构建门禁**：
   - `FlashMLA` [`setup.py#L153-L185`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/setup.py#L153-L185) 在 `nvcc` 中开启 `--ptxas-options=-v,--register-usage-level=10,--warn-on-spills,--warn-on-local-memory-usage`，构建完成后自动调用 `check_kernel_reg_spill_in_artifact()` 扫描 `.so` 产物：除上游 CUTLASS FMHA 核豁免外，**任何自研核出现哪怕 1 字节 Spill 直接 `sys.exit(1)` 失败** `[A]`。
   - `DeepSelect` [`setup.py#L178-L193`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py#L178-L193) 的 `SpillCheckBuildExtension` 同样在编译后强制检查（仅允许 `STACK_BASELINE = 8` 供 `printf` 使用），发现 Spill 立即抛 `RuntimeError` `[A]`。
   - `FlashMLA` [`helpers.h#L96-L115`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/helpers.h#L96-L115) 与 `L142-L171` 故意把多步转换塞进**单个 `asm` 块**，把临时 `f16x2`/`f32` 隐藏在 `ptxas` 视角内，防止编译器跨循环展开拉长活性区间 `[A]`。
2. **Instruction Cache（I-Cache）压力控制：`COMPACT_PER_JOB_CODE`**：
   - `FlashMLA` [`core_attn/config.h#L164-L169`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L164-L169) 记录了极其珍贵的官方实测结论 `[B]`：在 `h128` q-norm Decode 核上，**per-job 代码全部展开时 I-Cache 命中率仅 82.7%，开启 `COMPACT_PER_JOB_CODE = IS_DECODE`（关闭 O Epilogue 循环展开、把 q-norm 平方和改为从 TMEM 回读）后命中率跃升至 89.6%** `[A][B]`！（见 [`core_attn/kernel.cuh#L616-L636,L837-L843`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.cuh#L837-L843)）。

### 主题 14：Memory Coalescing（向量化 `LDG.256`/`STG.256`/`int4`/`bf16x2` 与布局）

SM100 新增硬件原生 **256-bit（32 B）全局访存指令 `LDG.256` / `STG.256`**（需 CUDA 13+ `longlong4_32a` 32B 对齐类型，见 `DeepGEMM` [`ptx/ld_st.cuh#L14-L16`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/ld_st.cuh#L14-L16)）`[A]`：
- `DeepSelect` [`common_parts.cuh#L25-L37`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L25-L37) 在 `KERUTILS_ENABLE_SM100` 下自动从 `LDG.128`/`STG.128` 升级至 `KU_LDG_256`/`KU_STG_256`，一个 Warp 单条指令即可合并搬运 **1,024 B** 连续显存（8 个 128 B Cache Line）`[A]`。
- `FlashMLA` `head64` 的 `combine.cu#L97` 用 `float4`（128-bit）连续读取 `oaccum_ptr + lane_idx*4` 实现完美合并；`head64/kernel.cuh#L102` 则用 `KU_LDG_256` 一次性读取 `DecodingSchedMeta` `[A]`。
- **Token-Interleaved vs Block-Wide**：`FlashMLA` 将每个 token 的量化载荷与 scale **按行交错存放（token-interleaved）**（`528 B` 或 `288 B`），让一次 `tma_gather4` 对离散 tokenId 的访存只需发射 1 组连续扇区请求，而无需再为分离的 `scale` 张量发起第二次随机 gather 事务 `[A]`。

### 主题 15：Bank Conflict 与 Swizzle（576 B 步长、SW128、520 步长、FP4 `PRMT` 广播）

Shared Memory 由 **32 个 4-Byte Bank** 组成（总行宽 `32 × 4 = 128 B`）。若一个 Warp 内的多条线程同时访问同一 Bank 的不同地址，会产生串行化 Bank Conflict。DeepSeek 源码展现了四类教科书级的无冲突设计 `[A]`：
1. **576 B 行步长（FP8 `RAW_TOKEN_SMEM_STRIDE`）**：[`head64/config.h#L54-L57`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L54-L57) 将 512 B FP8 + 16 B scale 填充 48 B 至 **576 B**（`576 mod 128 = 64 B`），使相邻行的起始地址在 Bank 维度错开半圈，彻底消除 `KVBlockDequantizer` `LDS.64` 时的 Bank Conflict！而 FP4 格式为 `288 B`（`288 mod 64 = 32 B`），恰好也满足 `LDS.32` 的 4 路 Bank 季分无冲突（[`dequant_utils.cuh#L44`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L44)：`RAW_TOKEN_SMEM_STRIDE / 4 % 16 == 8`）`[A]`。
2. **SW128 异或 Swizzle**：写回 BF16 Tile 时，[`dequant_utils.cuh#L66-L67`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L66-L67) 对 16 B 列号与原子内行号执行 `idx_in_group ^ row_in_atom`（即 3-bit XOR Swizzle），让行写与 Tensor Core 列读同时零冲突 `[A]`。
3. **`o_accum` 奇数 Padding 步长 `520`**：[`head64/config.h#L107-L110`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L107-L110) 将 `SmemLayoutOAccumBuf` 的行步长由 512 改为 **520** 个 FP32（错开 8 个 Bank），消除跨行写回冲突 `[A]`。
4. **FP4 `PRMT` 字节广播去共享访存**：[`dequant_utils.cuh#L68,L92-L93`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L68) 先将整行 FP4 scale 载入寄存器 `scales_row`，再用单条 `__byte_perm(scale_word, 0, (idx_in_group/2) * 0x11)`（编译为 PTX **`prmt.b32`**）把单个 `e4m3` scale 字节复制到低 16 位的两个字节中，实现寄存器内零冲突广播 `[A]`。

### 主题 16：Kernel Fusion（`Mega-mHC`、`Mega-Gate`、`Mega-MoE` 与 `fused_norm_rope_attn_rope_cast`）

当算子受限于 HBM 带宽或 Kernel 启动间隔时，跨算子融合是最直接的收益来源：
- **`Mega-mHC`**（[`sm100_mega_mhc_inference.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh)）：把 HyperConnection 的 Pre-Norm / HC-GEMM / Post-Add / Mix / RMSNorm 五个阶段塞进单个 **6-WG 持久化 Kernel**，中间张量通过 SMEM/TMEM 与片上 `gmem_split_barriers` 接力 `[A]`（详阅第 04 章）。
- **`Mega-Gate`**（[`sm100_bf16_mega_gate.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_gate.cuh)）：融合路由投影 GEMM（支持 1/2-CTA MMA + Split-K + 专家分组）、偏置/图像 mask 处理与 Top-K 路由逻辑，减少中间 logits 落盘 `[A]`。
- **`Mega-MoE`**（[`sm100_fp8_fp4_mega_moe_inference.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh)）：把跨卡 Dispatch → L1 GEMM → SwiGLU/FP8 Cast → L2 GEMM → 跨卡 Combine 全部融合在一个 SM100 持久化超级内核内 `[A]`。
- **`fused_norm_rope_attn_rope_cast`**：以离线权重预排列（`permute_q_b_proj`、`permute_wv_proj`）为代价，消除 Q-Norm、Q-RoPE、O-RoPE 与 FP8 Cast 四个独立小核，在 B200 上将稀疏 Prefill 从 1350 TFLOPS 推高至 **1460 TFLOPS** `[B]`。

### 主题 17：Kernel Launch 开销（PDL `griddepcontrol`、Host 异步与 `DeepJIT` 编译特化）

1. **PDL（Programmatic Dependent Launch）**：硬件级 `griddepcontrol` 在 PTX 层面对应 CUDA API 的 `cudaTriggerProgrammaticLaunchCompletion()` 与 `cudaGridDependencySynchronize()`。前驱核在计算收尾阶段主动触发后继核入场执行 prologue 初始化，把数微秒的 grid 排空与发射气泡完全重叠掉 `[A]`。全仓库检索显示，`DeepGEMM` 的主流 SM100 核（`sm100_bf16_gemm.cuh`、`sm100_fp8_fp4_gemm_1d1d.cuh`、`sm100_mega_mhc_inference.cuh#L158`、`sm100_bf16_mega_gate.cuh#L120`、`sm100_fp8_fp4_mega_moe_inference.cuh#L300` 等）均已广泛接入 `cudaGridDependencySynchronize()` `[A]`。
2. **`DeepJIT` 运行时编译特化**：[`DeepJIT/README.md#L1-L32`](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/README.md#L1-L32) 提供 header-only C++20 JIT 运行时（支持 CUDA Driver API 直发与分布式共享磁盘缓存 `DJ_JIT_CACHE_DIR`）。通过把 `kHidden`、`kNumExperts`、`kNumSplits`、GIN 后端类型等固化为编译期模板常量，`nvcc` 可消除大量运行时分支并把参数作为立即数编码进指令，同时绕过 CUDA Runtime 的额外派发层 `[A][C]`。

### 主题 18：CUDA Graph（`DeepInfer` 多图池协同与图内事件计时）

在低 Batch Decode 场景下，Python/C++ 逐个 Launch Kernel 的 CPU 开销极易超过 GPU 执行本身。`DeepInfer` 通过三组核心组件压平发射延迟：
1. **`DFlashCudaGraphRunner`**（[`dflash_cuda_graph_runner.py#L44-L90`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/dflash_cuda_graph_runner.py#L44-L90)）：按 `batch_sizes` 档位从大到小逆序捕获（`capture_error_mode="thread_local"`），复用同一 `graph_memory_pool` 节省显存；Replay 时用 `bisect_left` 命中最小不小于 `req_cnt` 的图档位，先 `copy_dflash_decode_input` 填充固定地址缓冲区，再单次 `data.graph.replay()` 发射整条草稿推理链 `[A]`。
2. **`TargetSamplingCudaGraphRunner`**（[`target_sampling_cuda_graph_runner.py#L33-L105`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/target_sampling_cuda_graph_runner.py#L33-L105)）：把 norm/matmul、pinned CPU bitmask 应用与验证融进同一张图，并与主模型和 DFlash 共享同一个图内存池、在同 Stream 顺序回放；且**特意把 `self.replay_done.record(...)` 放在 capture 上下文之外**，确保 CPU 复用 host mask 前等待的是实际执行完成而非图内节点 `[A]`。
3. **`graph_timer_cuda.cpp`**（[`graph_timer_cuda.cpp#L19-L85`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/graph_timer/graph_timer_cuda.cpp#L19-L85)）：通过 `cudaEventRecordWithFlags(..., cudaEventRecordExternal)`、`cudaGraphGetNodes` 遍历 `cudaGraphNodeTypeEventRecord` 及 `cudaGraphExecEventRecordNodeSetEvent` 实现对已实例化 CUDA Graph 内部节点的低开销动态插桩计时，无需重新捕获图 `[A]`。

### 主题 19：异步执行（`CopyStreams`、`EventOverlap`、`gin.put_data` 与 `flush_async`）

1. **批量异步 H2D（`CopyStreams`）**：[`copy_streams.cpp#L25-L145`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/copy_streams.cpp#L25-L145) 将所有 `≤ 64 KiB`（`kMaxStagedTensorBytes`）的小 CPU Tensor 聚合拷贝进一块 256 B 对齐的 pinned staging buffer 做单次 DMA，而大张量（如 128k tokens / 图像）走零拷贝直传；整批异步提交到独立的 `copy_stream` 后用 `c10::Event` 通知 `caller` stream，并用 `recordDataPtrOnStream` 防止缓存分配器提前回收 `[A]`。
2. **`EventOverlap` 生命周期管理**：`DeepEP` [`event.py#L8-L100`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/utils/event.py#L8-L100) 以 Python `with event_overlap:` 上下文封装跨 Stream 通信/计算重叠，进入作用域时在主 Stream 插入无关算子，退出作用域自动调用 `current_stream_wait()` 并执行注册的 `hook_after_wait` 回调函数，同时避免 PyTorch `record_stream` 对 CUDA Graph 的不兼容性 `[A]`。
3. **Device 端异步 RDMA（`gin.put_data` 与 `flush_async`）**：通信 Warp 发起异步 `gin.put_data` / `gin.get` 后不阻塞当前线程，仅在阶段末通过 `gin.flush_async` 推进完成队列，让多 Warp 的网络请求流水线化在飞 `[A]`。

### 主题 20：多 GPU 通信（NVLink 5 P2P 与 NCCL GIN GDAKI / Doorbell 批处理）

1. **机内 NVLink P2P 对称内存同步**：`DeepGEMM` [`comm/barrier.cuh#L54-L94`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/comm/barrier.cuh#L54-L94) 实现了无 Host 介入的设备端 `nvlink_barrier`：先在本地做 `grid_sync`（用最高位 `0x80000000u` 做 phase tag），再仅由 `sm_idx == 0` 通过 `sym_buffer.map(signal_ptr, thread_idx)` + **`red_add_rel_sys`**（system scope 原子加）向所有对端 GPU 写信号，用 `ld_acq_sys` 自旋等待（带 60 s 周期超时保护）`[A]`。
2. **跨机 NCCL GIN GDAKI 与 Doorbell 批处理**：`DeepEP` [`csrc/runtime/jit.hpp#L20-L29`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/runtime/jit.hpp#L20-L29) 默认启用 `NCCL_GIN_TYPE_GDAKI`（GPU-Direct Async Kernel-Initiated），让 GPU Warp 绕过 CPU 直接操作网卡 QP（Queue Pair）。若每条小请求都敲一次 PCIe Doorbell（MMIO 写），总线开销会爆炸；因此 [`engram_fetch.cuh#L92-L190`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L92-L190) 实现了精密的 **Doorbell 批处理**：非最后一批且未达 `doorbell_threshold` 时传入 `ncclGinOptFlagsAggregateRequests` 聚合 WQE，仅在跨阈值或最后一批传入 `ncclGinOptFlagsDefault` 敲响 Doorbell；同一 Peer Context 的多条 Warp 则通过 `atomic_ref::fetch_add` 释放语义协调，由最后一个抵达的 Warp 执行 `fence_acquire_gpu()` + 单次 `gin.flush_async` `[A]`！

---

## 4. 数学公式与张量维度演进

### 4.1 Roofline 算术强度与转折点（Ridge Point）

定义算术强度 $I$（Arithmetic Intensity，单位 $\text{FLOP/B}$）与 GPU 硬件脊点 $I_{\text{ridge}}$：

$$I = \frac{\text{Total FLOPs}}{\text{Total HBM Bytes}}, \qquad I_{\text{ridge}}(\text{dtype}) = \frac{P_{\text{peak}}(\text{dtype})}{BW_{\text{HBM}}}$$

以 B200 SXM（$BW_{\text{HBM}} \approx 8.0\ \text{TB/s}$ `[B]`）计算各精度理论脊点 `[C]`：
- **BF16 Dense**（$P \approx 2250\ \text{TFLOPS}$）：$I_{\text{ridge}} \approx 281.3\ \text{FLOP/B}$
- **FP8 Dense**（$P \approx 4500\ \text{TFLOPS}$）：$I_{\text{ridge}} \approx 562.5\ \text{FLOP/B}$
- **FP4 Dense**（$P \approx 9000\ \text{TFLOPS}$）：$I_{\text{ridge}} \approx 1125.0\ \text{FLOP/B}$

以 H100 SXM（$BW_{\text{HBM}} \approx 3.35\ \text{TB/s}$ `[B]`）作为对照：
- **BF16 Dense**（$P \approx 989\ \text{TFLOPS}$）：$I_{\text{ridge}} \approx 295.2\ \text{FLOP/B}$
- **FP8 Dense**（$P \approx 1979\ \text{TFLOPS}$）：$I_{\text{ridge}} \approx 590.7\ \text{FLOP/B}$

**典型 DeepSeek 算子的算术强度估算** `[C]`：
1. **Sparse MLA Decode（`h_q = 64`, `d_qk = d_v = 512`, `s_q = 1`）**：每个被选中的 KV token 执行 $QK^T$ 与 $SV$ 约 $4 \cdot h_q \cdot d = 4 \times 64 \times 512 = 131{,}072\ \text{FLOP}$；
   - 若读 `V41` FP8（$528\ \text{B/token}$）：$I \approx 131072 / 528 \approx \mathbf{248.2\ \text{FLOP/B}} < 281.3$（逼近 BF16 脊点，受 **HBM 带宽 + Dequant/TMEM 延迟** 双重钳制）；
   - 若读 `V41_FP4`（$288\ \text{B/token}$）：$I \approx 131072 / 288 \approx \mathbf{455.1\ \text{FLOP/B}} > 281.3$（跨过 BF16 脊点，**转向 Compute/Latency 混合受限**，这也正是 `FlashMLA` 拼命优化 `fp4x8_to_bf16x2x4` 与 `PRMT` 广播的原因）！
2. **DeepGEMM FP8 大矩阵 GEMM**（$M=4096, N=4096, K=4096$）：$I = \frac{2MNK}{(MK + NK + 2MN)} \approx 1024\ \text{FLOP/B} > 562.5$ → **典型 Compute Bound**。
3. **DeepSelect BF16 Top-K**（单行长度 $N=128\text{k}$）：每个 BF16 元素仅做约数条比较/位运算、读 2 B → $I \approx 1\text{–}3\ \text{FLOP/B} \ll 281.3$ → **极致 Memory Bound + 候选回压 Latency Bound**。
4. **Mega-mHC（Decode 小 Batch）**：读取残差与权重矩阵 $F_n$，计算量与隐藏维线性相关 → **Memory + Launch Latency Bound**（因此融合 + PDL + `EVICT_LAST` 驻留 L2 是关键）。

### 4.2 非对称寄存器预算与 Occupancy 约束公式

单 SM 物理寄存器池为 $R_{\text{SM}} = 65{,}536$（32-bit registers），`setmaxnreg` 分配约束为：

$$\sum_{g=0}^{G-1} 128 \cdot r_g \le R_{\text{SM}}^{\text{eff}} \quad (r_g \in \{24, 32, \dots, 256\}), \qquad \sum_{g=0}^{G-1} r_g \le r_{\text{entry}} \cdot G$$

以 `FlashMLA` `head64`（$G=3$）为例：$128 \times (224 + 72 + 208) = 64{,}512 \le 65{,}536$；以 `Mega-mHC`（$G=6$）为例：$128 \times (32 + 2\times 136 + 2\times 40 + 96) = 61{,}440 \le 64{,}512$，且 $480 \le 80 \times 6 = 480$ 恰好压满入口池 `[A]`。

理论 Occupancy（以 Warps/SM 计）为多资源瓶颈的最小值：

$$\text{Occupancy} = \min\left(\left\lfloor\frac{W_{\max}^{\text{SM}}}{W_{\text{CTA}}}\right\rfloor,\ \left\lfloor\frac{S_{\max}^{\text{SM}}}{S_{\text{CTA}}}\right\rfloor,\ \left\lfloor\frac{R_{\text{SM}}}{\sum 128 r_g}\right\rfloor,\ \left\lfloor\frac{T_{\max}^{\text{SM}}}{T_{\text{CTA}}}\right\rfloor,\ C_{\max}^{\text{SM}}\right)$$

其中 SM100 的 $S_{\max}^{\text{SM}} = 228\ \text{KiB}$、$T_{\max}^{\text{SM}} = 512\ \text{cols}$ `[B]`。只要 $S_{\text{CTA}} > 114\ \text{KiB}$ 或 $T_{\text{CTA}} > 256\ \text{cols}$，硬件上限立刻锁定为 **1 CTA/SM**。

### 4.3 Shared Memory Bank 索引与 SW128 异或 Swizzle 公式

对于字节偏移 $a$ 的 4-Byte 字访存，SMEM Bank 索引为：

$$\text{bank}(a) = \left\lfloor \frac{a}{4} \right\rfloor \bmod 32$$

在 `FlashMLA` 的 `KVBlockDequantizer` 中：
- **FP8 `LDS.64`**（8 字节/线程，每 wavefront 8 个线程对应 8 行）：若行步长 $S_{\text{raw}} = 576\ \text{B}$，则第 $r$ 行的 Bank 偏移为 $\lfloor (r \cdot 576) / 4 \rfloor \bmod 32 = (r \cdot 16) \bmod 32$，相邻行严格错开 **16 个 Bank（64 B）**，零冲突 `[A]`。
- **SW128 写回偏移**（[`dequant_utils.cuh#L66-L67`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L66-L67)）：对于 8 行 × 128 B 的原子块，原子内行号 $r_a = g \bmod 8$、16 B 列索引 $c \in [0, 7]$，最终偏移为：

$$\text{dst\_offset} = \left\lfloor\frac{g}{8}\right\rfloor \cdot (8 \times 128) + r_a \cdot 128 + (c \oplus r_a) \cdot 16$$

### 4.4 BF16 位重映射（Distort）的数学单调性

`DeepSelect` 基数排序需要将 IEEE-754 有符号浮点数双射为无符号整数序：

$$\text{distort}(x) = \begin{cases} x \oplus \text{0x8000\dots 0} & \text{if } \text{MSB}(x) = 0\ (\ge +0) \\ x \oplus \text{0xFFFF\dots F} & \text{if } \text{MSB}(x) = 1\ (\le -0) \end{cases}$$

正数仅翻转符号位映射到高半区 `[0x80..., 0xFF...]`，负数按位取反映射到低半区 `[0x00..., 0x7F...]`，严格保持全序关系 `[A]`。

---

## 5. 真实源码定位

| 硬件主题 | 仓库 | 精确文件路径与 Commit 永久链接 |
| :--- | :--- | :--- |
| `tcgen05` UMMA / `block_scale` / TMEM Load | `DeepGEMM` | [`tcgen05.cuh#L12-L219`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tcgen05.cuh#L12-L219) |
| Hopper `wgmma` PTX Wrapper 对照 | `DeepGEMM` | [`wgmma.cuh#L7-L23`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/wgmma.cuh#L7-L23) |
| TMA / `tma_gather4` / `mbarrier` 翻转 / TensorMap 热更新 | `DeepGEMM` | [`tma.cuh#L9-L153`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tma.cuh#L9-L153) |
| `LDG.256` / `evict_first` / `stmatrix` / `ld.acquire` | `DeepGEMM` | [`ld_st.cuh#L14-L100`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/ld_st.cuh#L14-L100), [`#L250-L310`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/ld_st.cuh#L250-L310) |
| `Mega-mHC` 6-WG 拓扑与 `EVICT_LAST` / PDL | `DeepGEMM` | [`sm100_mega_mhc_inference.cuh#L69-L260`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L69-L260) |
| `Mega-MoE` `offsetof` 复用与 TMEM Scale 分配 | `DeepGEMM` | [`sm100_fp8_fp4_mega_moe_inference.cuh#L201-L246`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L201-L246) |
| `nvlink_barrier` 与 `grid_sync` | `DeepGEMM` | [`comm/barrier.cuh#L25-L94`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/comm/barrier.cuh#L25-L94) |
| L2 Locality Domain 探测微基准 | `DeepGEMM` | [`sm100_locality_domain.cuh#L8-L24`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_locality_domain.cuh#L8-L24) |
| `cvt.rn.bf16x2` 与单 `asm` 块控寄存器 | `FlashMLA` | [`sm100/helpers.h#L42-L180`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/helpers.h#L42-L180) |
| 无冲突反量化、SW128 与 FP4 `PRMT` 广播 | `FlashMLA` | [`sm100/dequant_utils.cuh#L27-L114`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L27-L114) |
| `head64` 224/72/208 重配、TMEM 512 列、UTCCP 与 PDL | `FlashMLA` | [`head64/config.h#L48-L172`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L48-L172), [`head64/kernel.cuh#L167-L493,L730-L736`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L167-L493) |
| `COMPACT_PER_JOB_CODE` 与 `NUM_RAW_BARS=2` | `FlashMLA` | [`core_attn/config.h#L164-L249`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L164-L249) |
| Combine 禁用 `__ldg`（PDL 兼容性） | `FlashMLA` | [`combine.cu#L88-L98`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/combine/combine.cu#L88-L98) |
| 零 Register Spill 构建门禁 (`sm_100a`/`sm_103a`) | `FlashMLA` | [`setup.py#L26-L29,L153-L185`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/setup.py#L153-L185) |
| `lop3` / `prmt` / `dp4a` / `red.shared.add.u32` | `DeepSelect` | [`bit_utils.cuh#L32-L88`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/bit_utils.cuh#L32-L88), [`common_parts.cuh#L903-L967,L1415-L1432`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L1415-L1432) |
| 16-CTA `v3_cluster` + `st.async.weak.shared::cluster` | `DeepSelect` | [`v3_cluster/topk_select.cuh#L25-L33,L156-L200`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh#L156-L200) |
| `SpillCheckBuildExtension` & `--ftz=false` | `DeepSelect` | [`setup.py#L158-L193`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py#L158-L193) |
| GDAKI Doorbell 批处理 / `flush_async` / `EventOverlap` | `DeepEP` | [`engram_fetch.cuh#L92-L195`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L92-L195), [`event.py#L8-L100`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/utils/event.py#L8-L100) |
| CUDA Graph / External Event Timer / `CopyStreams` | `DeepInfer` | [`dflash_cuda_graph_runner.py#L44-L90`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/dflash_cuda_graph_runner.py#L44-L90), [`graph_timer_cuda.cpp#L19-L85`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/graph_timer/graph_timer_cuda.cpp#L19-L85), [`copy_streams.cpp#L25-L145`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/copy_streams.cpp#L25-L145) |

---

## 6. 逐行中文源码注释与深度解剖

### 6.1 `wgmma` vs `tcgen05.mma` UMMA 与原生 `block_scale` PTX 封装

来源：[`DeepGEMM/.../ptx/wgmma.cuh#L7-L23`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/wgmma.cuh#L7-L23) 与 [`tcgen05.cuh#L124-L169,L206-L217`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tcgen05.cuh#L124-L169) `[A]`：

```cpp
// ===== Hopper SM90: wgmma 必须整个 Warpgroup (128T) 同步围栏与等待 =====
CUTLASS_DEVICE void warpgroup_arrive() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");         // 保证通用寄存器->WGMMA可见
}
CUTLASS_DEVICE void warpgroup_commit_batch() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");  // 将此前发射的 WGMMA 打包成组
}
template <int N>
CUTLASS_DEVICE void warpgroup_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); // 阻塞等待，至多保留 N 组在飞
}

// ===== Blackwell SM100: tcgen05.mma 原生 MXF4 块缩放 (仅单线程发射!) =====
struct SM100_MMA_MXF4_2x1SM_SS {
    CUTLASS_DEVICE static void
    fma(uint64_t const& desc_a, uint64_t const& desc_b,
        uint32_t const& tmem_c, uint32_t const& scale_c,
        uint64_t const& desc, uint32_t const& tmem_sfa, uint32_t const& tmem_sfb) {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"                                       // p=0 清零累加；p=1 在原 TMEM 上累加
#if (__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)
            "tcgen05.mma.cta_group::2.kind::mxf4.block_scale.block32 "        // 2-CTA 协作 + MXFP4 + 硬件 block32 缩放
            "[%0], %1, %2, %3, [%5], [%6], p; \n\t"                           // [tmem_c], smem_A, smem_B, idesc, [SFA], [SFB]
#else
            "tcgen05.mma.cta_group::2.kind::mxf4.block_scale.scale_vec::2X "  // 旧版 CUDA 12.8 助记符兼容
            "[%0], %1, %2, %3, [%5], [%6], p; \n\t"
#endif
            "}\n"
            :: "r"(tmem_c), "l"(desc_a), "l"(desc_b),
               "r"(static_cast<uint32_t>(desc >> 32)), "r"(scale_c),
               "r"(tmem_sfa), "r"(tmem_sfb));
    }
};

CUTLASS_DEVICE void umma_arrive_no_elect(cutlass::arch::ClusterTransactionBarrier& barrier) {
    // 非阻塞：由 Tensor Core 硬件在算完本批 UMMA 后自动向 Cluster 内 mbarrier arrive 一次
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::
                 "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&barrier))));
}
CUTLASS_DEVICE void tcgen05_before_thread_sync() { asm volatile("tcgen05.fence::before_thread_sync;"); }
CUTLASS_DEVICE void tcgen05_after_thread_sync()  { asm volatile("tcgen05.fence::after_thread_sync;"); }
```

**深度解读**：Notice `scale_c` 通过谓词寄存器 `p` 实现首块覆盖、后续块累加，省去 `memset` TMEM 的指令；而 `tcgen05.commit` 把 `wait_group` 同步阻塞改造成**硬件事件驱动的 `mbarrier` 通知**，这是 SM100 能跑出高异步深度的根基 `[A][C]`。

### 6.2 `FlashMLA` `helpers.h`：原生 `cvt.rn.bf16x2` 与单 `asm` 块隐藏中间寄存器

来源：[`FlashMLA/.../sm100/helpers.h#L121-L180,L232-L241`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/helpers.h#L121-L180) `[A]`：

```cpp
// 8 个 FP4 (e2m1, 打包在 32-bit 内) -> 4 个 bf16x2
// 刻意写进同一个 asm 块：促使 ptxas 用 F2FP 指令的 .B0~.B3 字节选择器直读源字节，避免额外 PRMT！
CUTE_DEVICE void fp4x8_to_bf16x2x4(uint32_t packed, ku::nvbf16x2 *out) {
    uint32_t o0, o1, o2, o3;
#if SM100_HAS_NATIVE_BF16X2_CVT  // CUDA 13.2+ (PTX ISA 9.2) 新增直接转换指令
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"        // 拆解 32-bit 为 4 个字节别名（零搬移成本）
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"         // 直接 2x e2m1 -> 2x bf16，无需绕道 f16->f32->bf16
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3) : "r"(packed));
#else
    // 旧工具链：单 asm 块串行化四次展开，避免编译器同时保留 4 组 (f16x2, f32) 中间寄存器导致 Spill
    ...
#endif
    out[0] = *(ku::nvbf16x2*)&o0; out[1] = *(ku::nvbf16x2*)&o1;
    out[2] = *(ku::nvbf16x2*)&o2; out[3] = *(ku::nvbf16x2*)&o3;
}

// 替代 CUDA __bfloat1622float2（后者会花 1 条 PRMT + 2 条 SHF.L.U32）
CUTE_DEVICE float2 bf16x2_to_float2(uint32_t packed) {
    float2 f;
    f.x = __uint_as_float(packed << 16);         // 低 16 位 bf16 左移 16 变成 float32 高半部
    f.y = __uint_as_float(packed & 0xffff0000u); // 高 16 位直接按位与掩码，零移位！
    return f;
}
```

### 6.3 `FlashMLA` `dequant_utils.cuh`：SW128 异或写回与 FP4 `PRMT` scale 广播

来源：[`FlashMLA/.../sm100/dequant_utils.cuh#L58-L69,L90-L110`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L58-L69) `[A]`：

```cpp
// 构造函数中静态解析 Swizzle 与 PRMT 选择子
if constexpr (!F::IS_FP4 && RAW_TOKEN_SMEM_STRIDE % 128 == 32) {
    // 当步长 mod 128 == 32 时，按 0,2,1,3 重排 warp 内行顺序以消除 LDS.64 Bank 冲突
    group_idx = (group_idx & ~3) | ((group_idx & 1) << 1) | ((group_idx & 2) >> 1);
}
const int row_in_atom = group_idx % 8;
// SW128 异或映射：16B 列索引 XOR 行号
dst_offset = group_idx / 8 * (8 * 128) + row_in_atom * 128 + (idx_in_group ^ row_in_atom) * 16;
// 例如 idx_in_group/2 == 2 -> selector = 0x22，把第 2 字节同时复制到输出低 16 位的 byte0 和 byte1
scale_prmt_sel11 = (uint32_t)(idx_in_group / 2) * 0x11;

// 内循环：FP4 反量化核心
if constexpr (F::IS_FP4) {
    fp4x8_to_bf16x2x4(data, data_bf16);                                       // 8x e2m1 -> 4x bf16x2
    const uint32_t scale_word = *(const uint32_t*)(scales_row + scale_idx_base); // 编译期常量偏移 -> 留驻寄存器
    ku::nvbf16x2 scale = e4m3x2_to_bf16x2(__byte_perm(scale_word, 0, scale_prmt_sel11)); // PRMT 复制成 (s, s)
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i)
        data_bf16[i] = __hmul2(data_bf16[i], scale);                          // 精确乘法：e2m1(2b)×e4m3(4b) 无损进 bf16
}
// 弱内存序 128-bit SMEM 写回（随后由 fence_view_async_shared 统一向 TMA/UMMA 发布）
asm volatile ("st.weak.shared::cta.b128 [%0], %1;\n"
    :: "r"(dst + dst_offset + local_row_idx * NUM_GROUPS * 128 + local_col_idx * B_TOPK * 128),
       "q"(*(__int128_t*)data_bf16));
```

### 6.4 `DeepSelect`：`lop3`、`prmt`、`dp4a` 与 `red.shared.add.u32` 极致位操作

来源：[`bit_utils.cuh#L41-L65`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/bit_utils.cuh#L41-L65) 与 [`common_parts.cuh#L914-L927,L1416-L1431`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L1416-L1431) `[A]`：

```cpp
// 1) FP32 distort：2 条指令替代分支判断
asm ("shr.s32 %0, %2, 31;\n"                       // 正数 -> 0x00000000；负数 -> 0xFFFFFFFF（算术右移）
     "lop3.b32 %1, %2, %0, 0x80000000, 0x1e;\n"    // LUT 0x1e = a ^ (b | c)：正数翻转符号位，负数全翻转！
     : "=r"(t), "=r"(d) : "r"((uint32_t)x));

// 2) SIMD 筛选生成 4-bit hit_mask（避免第二次扫描 shared memory！）
asm volatile (
    "{\n"
    ".reg .b32 r0, r1, ind, nib;\n"
    "set.gtu.s32.bf16x2 r0, %1, %3;\n"             // .gtu 保证 NaN 必命中；满足条件时对应 16-bit 填 0xFFFF
    "set.gtu.s32.bf16x2 r1, %2, %3;\n"
    "prmt.b32 ind, r0, r1, 0x7531;\n"              // 抽出 4 个比较结果的各 1 个符号字节 -> {b3, b2, b1, b0} (0x00/0xFF)
    "dp4a.s32.s32 nib, ind, 0xF8FCFEFF, 0;\n"      // 有符号点积：0xFF(-1) 乘权重 {-1,-2,-4,-8} 恰好得出 {1,2,4,8}！
    "mad.lo.u32 %0, %0, 16, nib;\n"                // 左移 4 位并拼入 uint32_t hit_mask
    "}\n"
    : "+r"(hit_mask)
    : "r"(*(const uint32_t*)(values + j)), "r"(*(const uint32_t*)(values + j + 2)), "r"(threshold_x2_bits));

// 3) 基数直方图无返回值共享内存原子累加（fire-and-forget）
asm volatile (
    "{\n"
    ".reg .b32 i0, i1, a0, a1;\n"
    "bfe.u32 i0, %0, 8, 8;\n"                      // 提取低半 bf16 的高 8 位桶号
    "bfe.u32 i1, %0, 24, 8;\n"                     // 提取高半 bf16 的高 8 位桶号
    "mad.lo.u32 a0, i0, 4, %1;\n"
    "mad.lo.u32 a1, i1, 4, %1;\n"
    "red.shared.add.u32 [a0], 1;\n"                // red（而非 atom）：硬件不回传旧值，节省写回通路与目标寄存器！
    "red.shared.add.u32 [a1], 1;\n"
    "}\n" :: "r"(distorted), "r"(bucket_base) : "memory");
```

**为什么 `dp4a.s32.s32` 配 `0xF8FCFEFF` 如此精妙？** 把 `0xF8FCFEFF` 拆成 4 个有符号字节（`int8`）就是 `-8, -4, -2, -1`；而 `ind` 的每个字节为 `0x00 (0)` 或 `0xFF (-1)`（注意 `dp4a.s32.s32` 要求操作数按**有符号字节**解释！）。当某位命中时，`(-1) × (-2^k) = +2^k`，1 条 Tensor/IMAD 级 `dp4a` 指令就同时完成了 4 路条件压缩与 bitmask 编码 `[A][C]`。

---

## 7. 执行流程与内存布局

### 7.1 `FlashMLA` `head64` SMEM 与 TMEM 物理布局对照表 `[A]`

| 片上存储 | 区域 / 偏移 | 逻辑维度与格式 | 对齐 / 复用策略 |
| :--- | :--- | :--- | :--- |
| **SMEM** | `u.qo.q` / `u.kv.dequant[2]` | `Q`: `64×512 BF16 (64 KiB)`；`dequant[2]`: `2×64×512 BF16 (128 KiB)` | `union` 复用，`static_assert(sizeof(dequant) >= sizeof(Q))` |
| **SMEM** | `u.qo.o.o_buf` / `o_accum_buf` | `o_buf`: SW128 BF16；`o_accum_buf`: `64×520 FP32` | 写回期覆盖 `kv`；520 步长消除 Bank Conflict |
| **SMEM** | `u.kv.raw_quant[2]` | FP8: `576 B/row`；FP4: `288 B/row` | `alignas(128)` 满足 `tma_gather4` 128 B 硬件对齐硬约束 |
| **SMEM** | `s_p.p_exchange_buf` / `s_p.s` | `P` 跨 warp 归约暂存 / `64×64 BF16` `S` | `union` 复用，由 `NamedBarriers::wg0_sync` 隔开 |
| **TMEM** | `[0, 256)` | `O` 累加器（FP32，256 列） | 跨整个 `block_idx` 循环常驻，零 HBM 往返 |
| **TMEM** | `[256, 384)` | `Q`（Dual-GEMM 双 rail 视图，128 列） | 开局 `UTCCP` 一次性写入，全循环只读 |
| **TMEM** | `[400, 464)` | `P = QK^T`（FP32，64 列） | `umma` 写入 → `tmem_ld` 读出做在线 Softmax |

### 7.2 典型 `DeepGEMM` `Mega-mHC` / `Mega-MoE` 端到端生命周期

1. **Host/JIT 准备期**：`DeepJIT` 将形状与结构参数编译为模板常量并缓存 CUBIN；`DeepInfer` 若在 Decode 热路径上则回放预捕获的 `CUDA Graph`。
2. **Kernel 发射期（PDL）**：前驱核提前调用 `cudaTriggerProgrammaticLaunchCompletion()`，新核并行完成 `prefetch_tma_descriptor`、`mbarrier.init`、`TMEM::Allocator.allocate()` 与 `setmaxnreg` 重配，随后停在 `cudaGridDependencySynchronize()` 等待全局内存可见。
3. **稳态计算期**：Producer Warp 通过 `RingPipeline` / `mbarrier` 奇偶翻转驱动多级 TMA/Gather 流水线；MMA Warp 单线程发起 `tcgen05.mma` + `tcgen05.commit`；Consumer WG 与 Dequant WG 并发消化 TMEM/SMEM 数据；多 GPU 核同时由通信 Warp 通过 `red_add_rel_sys` / `gin.put_data` 聚合 Doorbell。
4. **收尾落盘期**：释放 TMEM（`Allocator1Sm().free(0, 512)`），经 `tma_store`（默认 `EVICT_NORMAL`）或 `STG.256`（`EVICT_FIRST`）写回，若存在 Split-KV 则交由 PDL 后继核（禁用 `__ldg`）完成归约。

---

## 8. 性能数据与瓶颈分析

### 8.1 官方公开基准数据 `[B]`（非本地 Nsight 实采）

> **说明**：当前开发环境无物理 Blackwell B200 GPU，无法运行 Nsight Compute 采集 Warp Stall、SM Issue Active、DRAM Throughput 等硬件计数器（相关指标均标 `[U]`）。以下数据全部引自仓库官方 README `[B]`：

| 算子库与内核 | 硬件与工具链 | 官方实测吞吐 `[B]` | 主导瓶颈判断 `[C]` | Nsight 实采 `[U]` |
| :--- | :--- | :--- | :--- | :--- |
| `FlashMLA` `fused_norm_rope_attn_rope_cast` (Sparse Prefill) | B200, CUDA 13.3 | **1460 TFLOPS** | Tensor Core / SMEM 流水线平衡 | 未在本机实采 `[U]` |
| `FlashMLA` `fused_norm_rope_attn_rope_cast` (Sparse Decode) | B200, CUDA 13.3 | **950 TFLOPS** | 稀疏 Gather 延迟 + 反量化 + I-Cache | 未在本机实采 `[U]` |
| `FlashMLA` `sparse_prefill` (非融合) | B200, CUDA 13.3 | **1350 TFLOPS** | 独立小核启动/往返开销 | 未在本机实采 `[U]` |
| `FlashMLA` `sparse_decode` (非融合) | B200, CUDA 13.3 | **1024 TFLOPS** | HBM3e 带宽 + `tma_gather4` 延迟 | 未在本机实采 `[U]` |
| `FlashMLA` Dense FMHA Forward / Backward | B200 | **1460 / 1000 TFLOPS** | Compute Bound (UMMA 吞吐) | 未在本机实采 `[U]` |
| `FlashMLA` `h128` q-norm Decode (I-Cache 调优) | B200 | **I-Cache 命中率 82.7% → 89.6%** | **I-Cache Footprint Bound** | 来自源码注释 `[B]` |
| `DeepGEMM` Dense FP8 GEMM (前代参考) | H800 SXM5 | **1550 TFLOPS** | Compute Bound | SM100 峰值未见 README 汇总 `[U]` |

### 8.2 三类瓶颈的特征对照 `[C]`

- **Compute Bound**（如大 $M$ `DeepGEMM`、Dense FMHA、高命中 Sparse Prefill）：受第 5 代 Tensor Core 发射率限制；核心手段为扩大 Tile（2-CTA MMA）、`tcgen05` 原生 `block_scale`、消除 `mbarrier` 气泡。
- **Memory Bound**（如 `DeepSelect`、非融合小算子、`V41` FP8 Decode）：受 HBM3e 带宽与合并效率限制；核心手段为 FP4 压缩（`288 B/token`）、`LDG.256`/`STG.256`、`EVICT_FIRST` 防 L2 污染、以及 `Mega-*` 融合减少 HBM 往返。
- **Latency Bound**（如低 Batch Decode、Tail Wave、小消息 RDMA）：受发射开销、I-Cache miss、barrier 往返与 PCIe Doorbell 限制；核心手段为 CUDA Graph、PDL、`NUM_RAW_BARS=2`、16-CTA `v3_cluster`、Doorbell 批处理与 `COMPACT_PER_JOB_CODE`。

### 8.3 “反优化”陷阱案例与 DeepSeek 源码级防护措施

| 反优化陷阱 | 典型后果 | DeepSeek 源码中的真实防护措施 `[A]` |
| :--- | :--- | :--- |
| **1. 无脑 `#pragma unroll` 全展开** | 寄存器暴涨引发 Local Memory Spill，且二进制膨胀挤爆 L1 I-Cache | `FlashMLA` [`core_attn/config.h#L164-L169`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L164-L169) 设置 `COMPACT_PER_JOB_CODE = IS_DECODE`（命中率 82.7% → 89.6%）；`head64/kernel.cuh#L119,L196,L473` 关键主循环显式 `CUTE_NO_UNROLL` / `#pragma unroll 1` |
| **2. 盲目追求高 Occupancy** | 单个 CTA 可用 SMEM/寄存器/TMEM 腰斩，被迫缩小 Tile、削弱流水线深度，甚至触发 Spill | `FlashMLA`、`Mega-mHC`、`Mega-Gate`、`Mega-MoE`、`DeepSelect v3_cluster` 全员锁定 `__launch_bounds__(..., 1)`，用单 CTA 227 KiB SMEM + 512 列 TMEM 换满片上吞吐 |
| **3. PDL 消费者误用 `__ldg`** | `__ldg` 走只读 `.nc` 缓存路径，可能在生产者核完成写入前提前取到脏缓存行，导致静默精度错乱 | `FlashMLA` [`combine.cu#L97`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/combine/combine.cu#L97)、`DeepEP` [`dispatch_copy_epilogue.cuh#L60`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.cuh#L60) 与 [`combine_reduce_epilogue.cuh#L61`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/combine_reduce_epilogue.cuh#L61) 全部禁用 `__ldg` |
| **4. `setmaxnreg` 之前预计算局部变量** | 编译器把跨 `warpgroup_reg_dealloc/alloc` 边界存活的变量溢出到 Local Memory | `FlashMLA` [`head64/kernel.cuh#L98,L409`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L409) 强制在分支内部重新获取 `canonical_warp_idx_sync()`；`Mega-mHC#L95-L96` 将下标计算做成 lambda 延后到角色分支内执行 |
| **5. 忽略 `tma_gather4` 真实对齐约束** | PTX 文档写 16 B 对齐，但 SM100 硬件 64 B 对齐实测直接抛 `misaligned address` | `FlashMLA` [`core_attn/config.h#L150-L155`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L150-L155) 与 [`head64/config.h#L60`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L60) 强制 `static_assert(4 * stride % 128 == 0)` |
| **6. 盲目开启 `--ftz=true`** | 会把次正规数（Subnormal）冲零，破坏用 FP32 加法模拟整数计数的黑科技 | `DeepSelect` [`setup.py#L158`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py#L158) 显式覆写 `--ftz=false` |
| **7. 不加验证地强开 PDL 发射属性** | 特定编译器版本下可能触发代码生成缺陷 | `FlashMLA` [`head64/kernel.cuh#L734`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L734) 暂留注解 `// NOTE Don't use PDL because of potential compiler bugs!`，待工具链验证后再启用 |
| **8. 忽视 `cvt` 多步转换的临时寄存器活性** | 每次反量化中间值暴露给编译器调度器，导致 Register Spill | `FlashMLA` [`helpers.h#L96-L171`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/helpers.h#L96-L171) 用单个 `asm` 块封装并串行化，配合 `SpillCheckBuildExtension` 编译期门禁兜底 |

### 8.4 线上排障、性能剖析与源码精读路线（Debug, Profiling & Reading Playbook）

> **环境声明 `[U]`**：当前编写环境**无物理 SM100/SM103 GPU**，本节不含任何本机 Nsight Compute 实采计数器数值。以下排障判据、指标名与命令模板均严格依据仓库源码 `[A]`、官方注释 `[B]` 与公开 NVIDIA 微架构/工具文档 `[C]` 整理，供读者在目标 B200 节点复现验证。

#### (1) 4 个 GPU 微架构级退化排障场景

| 故障现象 | 根因机理 | 排查手段（编译期 / 运行期） | 源码级止血方案 `[A]` |
| :--- | :--- | :--- | :--- |
| **1. Register Spill 断崖**（延迟突增、Local Memory 流量暴涨） | `setmaxnreg` 边界前计算了跨重配存活变量；`cvt` 中间值暴露给 `ptxas`；循环过度 `#pragma unroll` | 构建时盯 `ptxas -v` 的 `lmem` / `spill stores/loads`；`DeepJIT` 开 `JIT_CHECK_NO_SPILLS=1` 与 `JIT_CHECK_NO_LOCAL_MEMORY=1`；运行期看 `ncu` Local Memory 指标 `[C]` | 将角色下标/指针计算移入 `warpgroup_reg_alloc/dealloc` 分支内；多步 `cvt` 塞入单 `asm` 块；关键循环显式 `CUTE_NO_UNROLL` |
| **2. `tma_gather4` 对齐触发陷阱**（`cudaErrorIllegalAddress` / `misaligned address`） | PTX ISA 文档仅要求 16 B 对齐，但 SM100 真实硬件要求 `gather4` 目标 SMEM **128 B 对齐**；按 64 B 对齐在真机必崩 | 对照 `RAW_KV_GROUP_BYTES` 与 SMEM 起始偏移，用 `compute-sanitizer --tool memcheck` 捕获异常指令 `[C]`；静态检查步长倍数 | 强制 `alignas(128)` 并写死 `static_assert(4 * stride % 128 == 0)`（参见 `core_attn/config.h#L150-L155` 与 `head64/config.h#L60`） |
| **3. I-Cache 抖动**（Decode 核 Warp 频繁停等取指、吞吐低于 Roofline） | per-job 代码（O Epilogue、q-norm 平方和）全展开撑爆 L1 I-Cache（`FlashMLA` `h128` q-norm 实测命中率跌至 **82.7%** `[B]`） | 对比 `JIT_DUMP_SASS=1` / `cuobjdump -sass` 函数字节体积；在真机用 `ncu` 采集 L1 I-Cache 命中率与 `no_instruction` stall `[C][U]` | 对 Decode 启用 `COMPACT_PER_JOB_CODE = IS_DECODE`（折叠 Epilogue 循环、q-norm 平方和改从 TMEM 回读，命中率升至 **89.6%** `[B]`） |
| **4. PDL 早读 `__ldg` 竞态**（偶发静默精度错误、仅在大并发/PDL 下出现，关 PDL 或插 sync 后消失） | 后继核误用 `__ldg` 走只读 `.nc` 缓存路径，硬件/编译器可能在 `cudaGridDependencySynchronize()` 前预取到前驱核写入前的旧行 | 全仓 `grep -rn "__ldg"` 审查 PDL 消费者核；对比禁用 PDL 环境变量或插入 `cudaDeviceSynchronize()` 后的结果一致性 `[C]` | 消费者核全面禁用 `__ldg`，改为普通/向量 `LDG` 且确保在 `cudaGridDependencySynchronize()` 之后发射；若遇编译器 Bug 则暂注释 PDL 发射属性（`head64/kernel.cuh#L734`） |

#### (2) Nsight Compute (`ncu`) 必看指标速查 `[C][U]`

> **未实采提示**：以下表格仅定义 B200 真机剖析时应采集的指标方向，**不填写虚构实测数字**（全部 `[U]`）。

| 诊断维度 | 建议关注的 Nsight Compute 指标 / 区域 | 典型异常信号与对应本章主题 |
| :--- | :--- | :--- |
| **Roofline 与总体利用率** | `SOL`（Compute Tensor / Memory DRAM %）、`sm__pipe_tensor_op_hmma/umma` | 结合第 4.1 节脊点判定 Compute / Memory / Latency Bound |
| **Warp Stall 归因** | `smsp__warps_issue_stalled_long_scoreboard` / `wait` / `barrier` / `short_scoreboard` / `no_instruction` | `no_instruction` 偏高 → I-Cache 抖动（`COMPACT_PER_JOB_CODE`）；`barrier` 偏高 → `NUM_RAW_BARS=2` 或流水线深度不足；`long_scoreboard` → HBM/`tma_gather4` |
| **Spill 与 Local Memory** | `l1tex__t_sectors_pipe_lsu_mem_local_op_ld/st`、`Register Usage / Thread` | 任意非零 local ld/st（除 `printf` 基线外）→ 回查 `setmaxnreg` 边界与单 `asm` 块 |
| **SMEM 冲突与对齐** | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld/st` | 冲突偏高 → 核查 SW128 XOR、576 B/288 B/520 步长 |
| **L2 驻留与 HBM 合并** | `lts__t_sector_hit_rate`、`l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` / requests | 命中率异常下跌 → 排查流式张量是否漏标 `EVICT_FIRST`；扇区/请求比偏高 → 排查是否未升 `LDG.256` 或交错行不对齐 |
| **L1 I-Cache** | `icache` / Instruction Cache Hit Rate（`sm__inst_executed` vs miss） | 命中率低于 ~88–90% 区间时重点检查 unroll 膨胀 `[B][C]` |

B200 真机参考采样命令模板（本机未执行 `[U]`）：

```bash
# 采集单个目标 Kernel 的完整 Roofline、Stall 与 Memory 统计（需物理 SM100 GPU + Nsight Compute）
ncu --set full --target-processes all \
    --kernel-name regex:".*head64.*|.*mega_mhc.*" \
    --launch-skip 5 --launch-count 3 \
    -o sm100_profile python your_bench.py

# 编译期零 Spill 与 SASS 离线排查（无需物理 GPU，仅需 CUDA 13.1+ 工具链）
JIT_CHECK_NO_SPILLS=1 JIT_CHECK_NO_LOCAL_MEMORY=1 JIT_PTXAS_VERBOSE=1 JIT_DUMP_SASS=1 python your_jit_test.py
```

#### (3) 3 阶段源码精读路线（从底层原语到全栈编排）

1. **阶段 1（硬件原语与布局约束，约 2–3 小时）**：先读 `DeepGEMM` [`ptx/wgmma.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/wgmma.cuh) → [`ptx/tcgen05.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tcgen05.cuh) → [`ptx/tma.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tma.cuh) → [`ptx/ld_st.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/ld_st.cuh)，再读 `FlashMLA` [`sm100/helpers.h`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/helpers.h) 与 [`sm100/dequant_utils.cuh`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh)。*通关自检*：能徒手写出 `SW128` 异或公式、`tcgen05.commit` 替代 `wgmma.wait_group` 的原因、以及 FP4 `PRMT` 选择子 `0x11 * (idx_in_group / 2)` 的字节映射。
2. **阶段 2（单 CTA/Cluster 五流异步内核，约半天）**：精读 `FlashMLA` [`head64/config.h`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h) + [`head64/kernel.cuh`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh)（追清 `WG0/1/2` 寄存器重配、TMEM 512 列切分、`union` 别名复用与 `RingState` `phase` 翻转），再对照 `core_attn/config.h`（`NUM_RAW_BARS=2`、`COMPACT_PER_JOB_CODE`、`tma_gather4` 128 B 约束）与 `DeepSelect` [`v3_cluster/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh)。*通关自检*：能画出每个 `mbarrier` 的生产者/消费者与 `phase` 翻转时机。
3. **阶段 3（融合内核、多卡通信与系统层去气泡，约半天）**：读 `DeepGEMM` [`sm100_mega_mhc_inference.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh)（6-WG + `EVICT_LAST` + PDL）、[`comm/barrier.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/comm/barrier.cuh)（`nvlink_barrier`），`DeepEP` [`engram_fetch.cuh`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh)（Doorbell 批处理），以及 `DeepInfer` [`copy_streams.cpp`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/copy_streams.cpp) 与 [`graph_timer_cuda.cpp`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/graph_timer/graph_timer_cuda.cpp)。*通关自检*：能解释为何 `TargetSamplingCudaGraphRunner` 把 `replay_done.record` 放在 capture 外、以及为何 PDL 消费者禁用 `__ldg`。

---

## 9. 关键结论与模块关系

1. **硬件范式已全面迁至 TMEM + 异步事件驱动**：Hopper 的 `wgmma`（128T 锁步、寄存器存累加器）已被 Blackwell 的 `tcgen05` UMMA（单线程发射、TMEM 512 列存累加器与缩放因子、`mbarrier` 事件完成）彻底取代。DeepSeek-V4.1-Flash 的所有 SM100 主力库都围绕这一新抽象重写 `[A]`。
2. **“极致局部性 + 零浪费”贯穿每一层硅片**：从 HBM3e（FP4 交错格式）、L2（`EVICT_FIRST`/`EVICT_LAST`/Locality Domain）、SMEM（227 KiB `union` + `offsetof` 复用、576 B/520 无冲突步长、SW128）、Register（非对称 `setmaxnreg` + 零 Spill 门禁）、I-Cache（`COMPACT_PER_JOB_CODE`）到 PCIe/RDMA（Doorbell 批处理 + `CopyStreams`），没有任何一层采用默认策略 `[A]`。
3. **跨库协同图景**：
   - `DeepJIT` 提供编译期常数特化与低开销 Driver API 发射底座；
   - `FlashMLA`、`DeepGEMM`、`DeepSelect`、`TileKernels` 在 SM100 内部榨干 Tensor Core、TMEM、`tma_gather4` 与位操作 ALU；
   - `DeepEP` 通过 NVLink 5 P2P 与 NCCL GIN GDAKI 把跨卡通信拉入同一个持久化异步模型；
   - `DeepInfer` 在系统层用 `CUDA Graph`、`graph_timer` 与 `CopyStreams` 消除 Host 发射与 H2D 气泡。

---

## 10. 参考文献与跨章索引

### 官方文档与源码基线

1. `[A]` `DeepGEMM`（Commit `09e7d8e7edfb12b84042526bff814844b2c1dbbf`）：https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf
2. `[A]` `FlashMLA`（Commit `98cea9223f942d0dac14e19a7151da860207d169`）：https://github.com/deepseek-ai/FlashMLA/tree/98cea9223f942d0dac14e19a7151da860207d169
3. `[A]` `DeepSelect`（Commit `e90f113014a2b8ad49082ecc4829c4511b1e9c13`）：https://github.com/deepseek-ai/DeepSelect/tree/e90f113014a2b8ad49082ecc4829c4511b1e9c13
4. `[A]` `DeepEP`（Commit `009ee50ae7f076c2e73a15318a4429a442971c5f`）：https://github.com/deepseek-ai/DeepEP/tree/009ee50ae7f076c2e73a15318a4429a442971c5f
5. `[A]` `DeepInfer`（Commit `cdd32f0ce5827ccdb817745d961d27c5353ec61e`）：https://github.com/deepseek-ai/DeepInfer/tree/cdd32f0ce5827ccdb817745d961d27c5353ec61e
6. `[A]` `TileKernels`（Commit `370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18`）：https://github.com/deepseek-ai/TileKernels/tree/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18
7. `[A]` `DeepJIT`（Commit `735b46b40a03af9acc0f778214d56df3e47256e5`）：https://github.com/deepseek-ai/DeepJIT/tree/735b46b40a03af9acc0f778214d56df3e47256e5
8. `[B]` NVIDIA Blackwell B200 / SM100 公开微架构规格与 PTX ISA 文档（TMEM 256 KB/SM、SMEM 228 KB/SM、L2 126 MB、HBM3e ~8 TB/s、NVLink 5 1800 GB/s、148 SMs、BF16/FP8/FP4 Dense ~2250/4500/9000 TFLOPS）；`FlashMLA` [`README.md`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md) 与 `DeepGEMM` [`README.md`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md)。

### 跨章索引

- 架构全景与算子边界：[第 01 章 DeepSeek 模型架构](./01_DeepSeek模型架构.md)
- 注意力双缓存数学定义：[第 02 章 CED 与 Attention](./02_CED与Attention.md)
- 专家路由与 MoE 融合动机：[第 03 章 MoE 与专家路由](./03_MoE与专家路由.md)
- Engram 与 Mega-mHC 原理：[第 04 章 Engram 与 mHC](./04_Engram与mHC.md)
- DSpark 与 DFlash CUDA Graph 协作：[第 05 章 DSpark 推测解码](./05_DSpark推测解码.md)
- FlashMLA SM100 全量源码导读：[第 06 章 FlashMLA 源码](./06_FlashMLA源码.md)
- DeepGEMM / Mega-mHC / Mega-MoE 全量源码导读：[第 07 章 DeepGEMM 源码](./07_DeepGEMM源码.md)
- DeepEP / NCCL GIN GDAKI 源码导读：[第 08 章 DeepEP 源码](./08_DeepEP源码.md)
- TileLang / TileKernels 量化与冷分支优化：[第 09 章 TileLang 与 TileKernels](./09_TileLang与TileKernels.md)
- DeepSelect 16-CTA Cluster 与位操作技巧：[第 10 章 DeepSelect 源码](./10_DeepSelect源码.md)
