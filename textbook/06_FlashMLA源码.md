# 第 06 章 FlashMLA 源码导读：Blackwell SM100/SM103 稀疏注意力与 FP8/FP4 融合内核

> **证据分级说明**：本章所有结论均按证据可靠性标注：`[A]` 源码直接验证（附精确 GitHub Commit SHA 永久链接与核实过的行号范围）；`[B]` 官方 README / 仓库技术报告；`[C]` 基于开源源码与硬件手册的工程推演；`[D]` 社区实现参考；`[U]` 当前仓库未公开或缺少直接实测数据。
>
> **源码基线**：
> - `FlashMLA`：`98cea9223f942d0dac14e19a7151da860207d169`（2026-09-30 之后版本，**已移除 Hopper SM90 与 V3/V3.2/V4.0 支持，专攻 NVIDIA SM100/SM103 与华为昇腾 Ascend 950**）`[A]`
> - `DeepInfer`：`cdd32f0ce5827ccdb817745d961d27c5353ec61e` `[A]`
>
> **版本演进特别提示**：根据 [`README.md#L3`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md#L3) 与 [`README.md#L25-L27`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md#L25-L27)，2026.09.30 版本移除了 NVIDIA Hopper（SM90）架构和前代模型支持，并重构了 FP8/FP4 KV Cache 格式（若需查看旧版 Hopper `WGMMA` / 656 B 格式请切回历史 commit `ba89a3466e9470ad08ab39738d4e7bb66989e1e7`）。本章严格以当前 `98cea9223f94` 的 **SM100/SM103 (`tcgen05` / UMMA / TMEM / TMA gather4 / CLC)** 实现为主线，并在原理对照中结合仓库保留的历史文档分析 SM90 `WGMMA` → SM100 `UMMA` 的架构跃迁。

---

## 1. 本章技术目标

读完本章后，读者应能够：

1. **掌握 FlashMLA 在 DeepSeek-V4.1-Flash 中的工程边界与完整调用链**：厘清 Python API (`flash_mla_interface.py`、`fused_norm_rope_attn_rope_cast.py`) → PyTorch Stable C++ ABI (`STABLE_TORCH_LIBRARY(flash_mla, m)`) → C++ 特征分发器 (`ImplBase` + `dispatch_kv_formats`) → SM100/SM103 CUDA Kernel（及 Ascend 950 NPU 分支）的全栈路径 `[A]`。
2. **精确区分两套仓库的 KV Cache 格式命名与物理布局**：对照 FlashMLA 的 `ModelType::V41` / `ModelType::V41_FP4` 与 DeepInfer 的 `V41_FORMAT` / `V41_FP4_FORMAT` / `FP4_INDEX_KV_FORMAT`，彻底理清为什么 FP4 主缓存 (`288 B/token`) **只能作为 `extra_k_cache`** 搭配 FP8 SWA 缓存 (`528 B/token`) 使用，而 `FP4_INDEX_KV_FORMAT` (`68 B/token`) 属于上游 Indexer 而不进入 FlashMLA `[A]`。
3. **穿透 Blackwell SM100/SM103 硬件执行模型**：理解 `Warpgroup` 角色特化、Tensor Memory (`TMEM`, 512 列)、`tcgen05` UMMA (`utcmma_ts` / `utcmma_ss`)、`SM100_UTCCP_128dp256bit_1cta`、Dual-GEMM 折叠、`tma_gather4`、Cluster Launch Control (`CLC`) 动态持久化调度、Programmatic Dependent Launch (`PDL`) 以及零寄存器溢出（Register Spill Gate）编译约束 `[A]`。
4. **读懂三大核心 CUDA 源码**：逐行解剖 (a) FP8/FP4 原生转换与无 Bank Conflict 反量化器 `KVBlockDequantizer`；(b) `head64` 稀疏解码核 `flash_fwd_splitkv_mla_fp8_sparse_kernel_devfunc`；(c) 单 Warp 贪心 Split-KV 调度器 `get_mla_metadata_kernel`（及 PDL Combine 与权重预排列核） `[A]`。
5. **理解融合算子 `fused_norm_rope_attn_rope_cast` 的系统级收益与代价**：说明为何在 CUDA 端需要预先执行 `permute_q_b_proj` 与 `permute_wv_proj` 才能消除 Q-Norm、Q-RoPE、O-RoPE 和 FP8 Cast 四个独立小算子，以及 DeepInfer `attention_backend.py` 与 `v4_modules/attn.py` 如何无缝接入 `[A]`。

> ### Infra 工程师 60 秒速查卡（Architecture Cheat Sheet）
>
> | 维度 | 核心事实 / 工程不变量 |
> | :--- | :--- |
> | **目标硬件与架构不变量** | 仅编译 NVIDIA **`sm_100a` / `sm_103a`**（Blackwell `tcgen05` UMMA / TMEM / TMA `gather4` / CLC；禁用族级 `sm_100f`，依赖 `.scaled::n2::ue8m0` 等特化指令）与华为昇腾 **`dav-3510`**（Ascend 950DT）；已移除 Hopper SM90（旧版见 commit `ba89a346`）`[A]` |
> | **ABI / Binding 层** | PyTorch 2.10+ Stable C++ ABI **`STABLE_TORCH_LIBRARY(flash_mla, m)`** + CPython Limited API (`abi3`)；暴露 8 个算子，单 wheel 跨 CPython 3.10+ 免重编 `[A]` |
> | **KV Cache 格式双轨** | **`ModelType::V41` (FP8)**：`528 B/token`（512 B `e4m3` + 16 B `ue8m0`, tile=32）；**`ModelType::V41_FP4` (FP4)**：`288 B/token`（256 B `e2m1` + 32 B `e4m3`, tile=16，**仅允许作为 `extra_k_cache`** 搭配 FP8 `k_cache`）`[A]` |
> | **Warpgroup 非对称寄存器重配** | `head64` Decode（384T / 3 WG）：**`224 / 72 / 208`**（WG0 Softmax+Epilogue / WG1 MMA+TMA+Indices / WG2 Dequant）；`fused`（512T / 4 WG）：1-CTA Prefill **`256 / 56 / 72 / 128`**，2-CTA / Decode **`184 / 128 / 72 / 128`**（严格守恒 `4 × 128 = 512 regs/CTA`）`[A]` |
> | **关键编译参数与运行时开关** | `CUDA_ARCHS=["sm_100a", "sm_103a"]`；`-DTORCH_TARGET_VERSION=0x020a000000000000`；`NVCC_THREADS`（默认 32）；`FLASH_MLA_SKIP_REG_SPILL_CHECK`（应急跳过门禁，线上禁开）；`SM100_HAS_NATIVE_BF16X2_CVT`（CUDA 13.2+ 原生转换）；`COMPACT_PER_JOB_CODE = IS_DECODE`（防 Decode I-Cache 抖动）；Split-KV 阈值 `topk + extra_topk > 640 && !enable_batch_invariant` `[A]` |
> | **主瓶颈象限** | **Sparse / Fused Prefill**：Compute-bound（B200 实测 `1350–1460 TFlops` `[B]`）；**Fused Decode**：**I-Cache 压力**（展开时 82.7% → 折叠后 89.6% `[A]`）与 **`tma_gather4` 元数据发射**（靠 `NUM_RAW_BARS=2` 隐藏 `[A]`）；**历史 Hopper**：Dequant-bound（已被 Blackwell 原生 `cvt.rn.bf16x2.*` 解除 `[B]`） |
> | **Top-3 核心源码（锁定 SHA）** | 1. [`decode/sparse/head64/kernel.cuh#L45-L742`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L45-L742)（3-WG Decode 流水线）<br>2. [`sm100/dequant_utils.cuh#L32-L114`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L32-L114)（无 Bank Conflict 反量化器）<br>3. [`core_attn/config.h#L86-L356`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L86-L356)（Fused 核 SMEM/TMEM/I-Cache 约束） |

---

## 2. 架构图与文字解读

### 2.1 图 5：FlashMLA Kernel 执行图（SM100/SM103 实装主线 + SM90 历史对照）

```mermaid
flowchart TB
    subgraph Caller["上层调用侧 (DeepInfer / PyTorch)"]
        PY_DEC["flash_mla_with_kvcache\n(Sparse Decode)"]
        PY_PRE["flash_mla_sparse_fwd\n(Sparse Prefill)"]
        PY_FUS["fused_norm_rope_attn_rope_cast\n(.prefill / .decode)"]
        PY_DEN["flash_attn_varlen_func\n(Dense MHA/FMHA)"]
        META["get_mla_metadata()\n(仅返回空 FlashMLASchedMeta 占位符)"]
    end

    subgraph ABI["PyTorch Stable ABI 绑定层 (csrc/api/)"]
        REG["STABLE_TORCH_LIBRARY(flash_mla, m)\n(api.cpp, abi3 跨 CPython 3.10+)"]
        DISP["特征分发器 ImplBase\n+ detect_kv_cache_format_for_headdim_512()\n+ dispatch_kv_formats()"]
        SCHED_K["get_mla_metadata_kernel\n(Grid 1, Block 32 单 Warp 贪心切分\n输出 32B DecodingSchedMeta + num_splits)"]
    end

    subgraph SM100_DEC["SM100/SM103 Sparse Decode (head64, 384 Threads / 3 WG)"]
        direction LR
        D_W7["WG1 Warp 7\nIndices 转换\nint2 LDG + 除余页坐标\nvalid_mask 生成"]
        D_W5["WG1 Warp 5\nTMA Producer\ntma_gather4 批量抓取\n528B FP8 / 288B FP4 交错行"]
        D_WG2["WG2 (128T, 208 Reg)\nKVBlockDequantizer\nLDS.64/LDS.32 -> cvt.rn.bf16x2\nSW128 st.weak.shared.b128"]
        D_W4["WG1 Warp 4\nUMMA / UTCCP 发起\nQ -> TMEM[256..384]\nutcmma_ts (QK^T Dual-GEMM)\nutcmma_ss (SV)"]
        D_WG0["WG0 (128T, 224 Reg)\nScale & Exp + Epilogue\nTMEM[400..464] 读 P -> online softmax\nrescale_O(TMEM[0..256]) -> TMA Store / o_accum"]
        D_W7 --> D_W5 --> D_WG2 --> D_W4 --> D_WG0
    end

    subgraph SM100_COMB["Split-KV 归约 (PDL 重叠发射)"]
        COMB["flash_fwd_mla_combine_kernel\ncudaGridDependencySynchronize()\nlog2f 稳定归约 + attn_sink 融合 -> BF16 O"]
    end

    subgraph SM100_FUS["SM100/SM103 Fused Kernel (512 Threads / 4 WG, CLC 持久化)"]
        direction LR
        F_WG0["WG0: Q 加载/可选 Q-Norm/Q-RoPE\n-> TMEM & O Epilogue\n(O-RoPE 共轭 + FP8 per-32 Cast)"]
        F_WG1["WG1: KV Producer\nPrefill: TMA gather4 (BF16)\nDecode: 原地反量化 (DequantRows)"]
        F_WG2["WG2: MMA (w8) + CLC (w9)\n+ Indices (w10) + Gather Front (w11)"]
        F_WG3["WG3: Scale & Exp\nP 归约 + 在线 Softmax -> S"]
        F_WG2 --> F_WG1 --> F_WG2 --> F_WG3 --> F_WG0
    end

    subgraph SM100_DEN["Dense MHA/FMHA (CUTLASS SM100)"]
        DEN_K["fmha_cutlass_fwd/bwd_sm100\n(d_qk=128/192, d_vo=128, BF16)\nWarp-Specialized TMA + UMMA"]
    end

    subgraph HW["Blackwell SM100/SM103 片上存储层次"]
        SMEM["Shared Memory (<= 227 KB)\nSW128 BF16 Tile / raw_quant\np_exchange_buf / mbarrier 环"]
        TMEM["Tensor Memory (TMEM, 512 cols)\nO: [0..256) | Q: [256..384) | P: [400..464)"]
        REGS["Register File\n(强制 Zero Register Spill 检查)"]
    end

    subgraph LEGACY["历史参考: Hopper SM90 (2026.09.30 已移除)"]
        SM90_NOTE["旧版 commit ba89a346\n656B KV (512 FP8 + 4 FP32 + 64 BF16)\nWGMMA + Seesaw / DSMEM Crossover"]
    end

    PY_DEC --> REG
    PY_PRE --> REG
    PY_FUS --> REG
    PY_DEN --> REG
    META -.->|"首次调用懒初始化"| SCHED_K
    REG --> DISP
    DISP -->|"topk+extra_topk > 640\n且非 batch_invariant"| SCHED_K
    SCHED_K --> SM100_DEC
    DISP -->|"head64"| SM100_DEC
    SM100_DEC -->|"enable_split_kv=true\nPDL Trigger"| COMB
    DISP -->|"fused_*"| SM100_FUS
    DISP -->|"dense_prefill_*"| SM100_DEN
    SM100_DEC -.-> SMEM
    SM100_DEC -.-> TMEM
    SM100_DEC -.-> REGS
    SM100_FUS -.-> SMEM
    SM100_FUS -.-> TMEM
    SM90_NOTE -.->|"架构演进"| SM100_DEC
```

### 2.2 架构图文字解读

1. **为什么图 5 以 SM100/SM103 为中心，同时标出 SM90 为“历史参考”？**
   - 当前仓库（`98cea9223f94`）的 `setup.py#L29` 仅编译 `CUDA_ARCHS = ["sm_100a", "sm_103a"]`（并附带华为昇腾 `dav-3510` 后端），不再包含 Hopper SM90 的 `WGMMA` `.cu` 文件 `[A]`。
   - **SM90 → SM100 的核心微架构代差**：在 SM90（Hopper）上，`WGMMA` 要求累加器矩阵 $O$（$64 \times 512$ FP32 = 32,768 个 32-bit 寄存器）必须驻留寄存器文件，挤爆了每 SM 65,536 个寄存器上限，迫使 FlashMLA 在历史版本采用 Seesaw 双缓冲调度与 DSMEM Crossover 跨 CTA 共享反量化结果 `[B]`。而在 SM100（Blackwell）上，新增了独立的 **Tensor Memory (`TMEM`)** 硬件（每 SM 128 行 × 512 列 32-bit），将 $O$（256 列）、$Q$（128 列）与 $P$（64 列）全部卸载到 TMEM 中，释放出大量寄存器给 **Warp Specialization**（独立反量化 Warpgroup、独立 Softmax Warpgroup、轻量 MMA/TMA 发射 Warp）与多级软件流水线 `[A]`。
2. **四种算子路径各自承担不同的工作负载特征**：
   - **Sparse Decode (`flash_mla_with_kvcache`)**：针对 paged 量化 KV Cache（`V41` FP8 / `V41_FP4` FP4），`h_q=64` 走单 CTA 专用核 `sm100::decode::sparse::head64`（384 线程 / 3 WG）；`h_q=128` 复用 2-CTA Cluster 核 `sm100::prefill::sparse_fwd_for_small_topk::head128`（512 线程 / 4 WG），均在 `topk + extra_topk > 640 && !enable_batch_invariant` 时启用 Split-KV 与 PDL Combine `[A]`。
   - **Sparse Prefill (`flash_mla_sparse_fwd`)**：处理非分页 BF16 KV 张量，`h_q=64` 走单 CTA CLC 持久化核 `sm100::prefill::sparse_fwd::head64`（`NUM_BUFS=3` 槽位）；`h_q=128` 走 2-CTA Cluster 核 `fwd_for_small_topk::head128` `[A]`。
   - **Fused Kernel (`fused_norm_rope_attn_rope_cast`)**：DeepSeek-V4.1 推理生产环境的**主力推荐路径**，将可选 Q-Norm、Q-RoPE、核心稀疏注意力、共轭 O-RoPE 和按 32 通道分组的 FP8 E4M3 + Packed UE8M0 量化融合进单个持久化 CLC 内核，消除 4 次独立 Kernel Launch 与中间 HBM 读写 `[A][B]`。
   - **Dense MHA/FMHA (`flash_attn_varlen_*`)**：保留了 NVIDIA 贡献的 CUTLASS SM100 稠密前向/反向核，仅实例化 `(head_dim_qk, head_dim_vo) ∈ {(192, 128), (128, 128)}` 且仅限 BF16 `[A]`。
3. **跨模块边界（Lightning Indexer / CSA2）**：
   - **FlashMLA 仓库内部不包含 Lightning Indexer 或 CSA2 打分/Top-K 选择算子**（全库检索无相关实现）`[A]`。在 DeepSeek-V4.1-Flash 推理链路中，Indexer（`MQA`、`FP4_INDEX_KV_FORMAT`）位于 `DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py` 中，通过 `deep_gemm` 计算 `relu(q@k) * weights` 并经 `deep_select.interface.topk` 选出压缩 KV 索引，再转换为 paged 偏移量传入 FlashMLA 的 `indices` / `extra_indices` 参数 `[A]`。

---

## 3. 原理解释

### 3.1 从 MQA 视图到“单 CTA 64 头 / 双 CTA 128 头”的硬件映射

在 DeepSeek-V4.1 的 MLA/DSA 推理阶段（参见[第 02 章 CED 与 Attention](./02_CED与Attention.md)），每个 KV Token 共享单一 Key/Value 潜向量（`h_kv = 1`, `d_qk = d_v = 512`），因此核心注意力在数学上退化为 **MQA（Multi-Query Attention）**。

这一结构带来了两个决定性的算子设计自由度：
- **极高的计算访存比提升空间**：同一 query token 的 64 或 128 个 Q 头共同复用同一份 gather 进来的 KV block（`B_TOPK` 个 token），因此 TMA 抓取和反量化成本被所有 Q 头摊销 `[A][B]`。
- **Dual-GEMM（双轨多头折叠）**：Blackwell 的 SM100 `tcgen05` / TMEM 原生面向 128 行（lanes）设计（`SM100_MMA_F16BF16_WS_TS_NOELECT` 等指令在单 CTA `M=64` 时只占半数 lane 宽度）。FlashMLA 将一个 $64 \times 512$ 的 $Q$ 矩阵沿 $D$ 维度拆成偶奇两半（8 个 64-dim chunk 分为 `|0|2|4|6|` 和 `|1|3|5|7|`），**叠放在 TMEM 的 128 行中**（`lane 0..63` 与 `lane 64..127`），从而用单次 `utcmma_ts(M=64, N=2*B_TOPK)` 并行完成前后两半 $D$ 维度的点积，得到两份部分结果 $P^{(0)}$ 与 $P^{(1)}$ 存放在 TMEM 的不同行区间，最后由 Softmax Warpgroup 经 `p_exchange_buf` 共享内存相加归约 `[A]`。

### 3.2 为什么 `V41_FP4` 只能作为 `extra_k_cache`？

对比两个仓库的源码可以清晰还原这一设计动机：
- 在 `DeepInfer` 中，注意力层同时维护 **SWA 滑动窗口缓存** (`kv_cache.swa_cache`) 与 **压缩主 KV 缓存** (`kv_cache.ca_cache`)（[`attn.py#L699-L712`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L699-L712)）。
- 滑动窗口近期 Token 精度更敏感，因此 `swa_cache` 固定采用 FP8 (`V41_FORMAT`, `528 B/token`)；远端压缩主 KV `ca_cache` 可进一步压缩为 FP4 (`V41_FP4_FORMAT`, `288 B/token`) 以节约显存与 HBM 带宽 `[A][C]`。
- 因此在 FlashMLA 的 C++ 分发器中，显式拒绝主 `kv` 为 `V41_FP4`，仅允许 `(V41, V41)` 与 `(V41, V41_FP4)` 两种格式对 (`is_valid_kv_format_pair`) `[A]`。
- 更精妙的是：**同一套 `KernelTemplate` 通过 `for_each_kv_block<OrigKVFormat, ExtraKVFormat>`** 在编译期特化两个独立循环，避免了混合格式分支导致的寄存器生命周期重叠（live range overlap），且 `KVBlockDequantizer` 将 FP8 与 FP4 统一反量化到同一个 **SW128 K-major BF16 shared-memory tile**，后续 `utcmma_ts` 与 `utcmma_ss` 完全感知不到格式差异 `[A]`。

### 3.3 原生 `cvt.rn.bf16x2` 与软件流水线的协同

- 在 Hopper 时代（见 `docs/20250929-hopper-fp8-sparse-deep-dive.md#L21-L27`），因硬件缺乏 `e4m3 -> bf16` 直转指令，反量化 1 个 token 需要 `e4m3 -> f16 -> f32 -> bf16` 再乘 scale，每 token 耗费约 50 cycles，超过 MMA 本身的 34 cycles，导致 **dequantization-bound** `[B]`。
- 在 **Blackwell + CUDA 13.2+**（PTX ISA 9.2）环境下，FlashMLA 在 [`helpers.h#L42-L46`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/helpers.h#L42-L46) 定义 `SM100_HAS_NATIVE_BF16X2_CVT`，直接发射：
  - `cvt.rn.bf16x2.e4m3x2`（FP8 数据 & FP4 的 E4M3 scale）
  - `cvt.rn.bf16x2.e2m1x2`（FP4 原始数据，按 `.B0-.B3` 选择器避免 `PRMT`）
  - `cvt.rn.bf16x2.ue8m0x2`（FP8 的 UE8M0 scale）
  再配一次 `__hmul2` 即可**精确无损**得到 BF16（因为 `e2m1` 尾数 2-bit 与 `e4m3` 尾数 4-bit 乘积完全落在 BF16 的 8-bit 有效位内！）`[A]`。
- 而在 CUDA 13.1 上，代码回退为单块内联 PTX 串行化的 `f16x2 -> f32 -> bf16x2` 路径，避免中间寄存器同时存活撑爆寄存器配额 `[A]`。
- 之所以必须使用 `sm_100a` / `sm_103a`（架构特化而非族级 `sm_100f`），是因为内核使用了 `.scaled::n2::ue8m0` 等特化指令，且 `sm_103a` 能为 `exp` 生成更优指令（并在 `core_attn/kernel.cuh#L20-L24` 启用 `IS_TMEM_LD_WITH_RED_AVAILABLE`）`[A]`。

### 3.4 零溢出编译门禁与 4-Warpgroup 动态寄存器重配

`setup.py#L161-L185` 在 CUDA 扩展编译完成后自动调用 `check_kernel_reg_spill_in_artifact` 扫描产物 `.so`：除上游 CUTLASS FMHA (`_ZN7cutlass*`) 豁免外，**FlashMLA 自研的任意核函数一旦发生 Register Spill 直接构建失败** `[A]`。为此各核函数使用 `cutlass::arch::warpgroup_reg_alloc` / `warpgroup_reg_dealloc` 进行非对称寄存器配额分配（例如 `head64` 解码核：WG0 分配 224 regs、WG1 降至 72 regs、WG2 分配 208 regs；`fused` 核：1-CTA prefill 为 `256/56/72/128`，2-CTA / decode 为 `184/128/72/128`，严格守恒 $4 \times 128 = 512$ regs/CTA 总预算）`[A]`。

### 3.5 动态与静态相结合的双层 Tile 调度

1. **Sparse Decode 的静态贪心 Split-KV 调度器 (`get_mla_metadata_kernel`)**：
   - 仅启动 **1 个 CTA、1 个 Warp（32 线程）**，读取所有请求的 `topk_length` / `extra_topk_length`，将每个请求按 `block_size_topk = 64` 向上对齐为块数，并给每个请求附加 `fixed_overhead_num_blocks`（`head64` 为 `5`，`head128` 为 `3`）作为启停/写回代价模型 `[A]`。
   - 按 `payload = ceil_div(total_num_blocks, num_sm_parts) + fixed_overhead_num_blocks` 执行贪心装箱，生成长度 `num_sm_parts` 的 32-byte `DecodingSchedMeta` 数组与长度 `b + 1` 的前缀数组 `num_splits_ptr` `[A]`。
   - `head64` 取 `num_sm_parts = max(num_sms / s_q, 1)`，`head128`（2-CTA Cluster）取 `num_sm_parts = max(num_sms / s_q / 2, 1)` `[A]`。
2. **Sparse Prefill 与 Fused 核的硬件级 CLC 持久化调度**：
   - 通过 PTX `clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128`（2-CTA 时加 `.multicast::cluster::all`），在当前 `s_q_idx` 仍在计算时异步向硬件调度器“抢占”下一个未发射的 CTA ID 作为新 job，消除 wave quantization 与尾效应，同时隐藏 Kernel 间启动延迟 `[A]`。
3. **PDL（Programmatic Dependent Launch）跨 Kernel 重叠**：
   - Decode 主核在最后一个 batch 进入 Epilogue 前调用 `cudaTriggerProgrammaticLaunchCompletion()`，紧随其后的 Combine 核以 `cudaLaunchAttributeProgrammaticStreamSerialization` 发射并在读 `o_accum` 前执行 `cudaGridDependencySynchronize()`，让 Combine 的 Prologue 与 Decode 的尾声写回在硬件层面重叠 `[A]`。

### 3.6 权重预排列消除 Online RoPE/Quant 写回开销

在 `fused_norm_rope_attn_rope_cast` 中，为了让 WG0 直接以向量化合并方式从 `q` 读取 Q、并将 O-RoPE + FP8 Cast 后的输出直接写给 `deep_gemm.fp8_einsum`：
- **Q 端 (`permute_q_b_proj`)**：将 `q_b_proj` 行从 `[h_q, d_q]` 重排为按 16 维切块的交错布局：`[(h0, d0..15), (h1, d0..15), ..., (h_{H-1}, d0..15), (h0, d16..31), ...]`，对应输出行映射 `out_row_idx = (d % 16) + h * 16 + (d / 16) * (h_q * 16)` `[A]`。
- **O/Wv 端 (`permute_wv_proj`)**：对每个 `wv_group` 内的 `[wv_group_size, d_o]` 输入通道按 `CHUNK_SIZE = 32` 打包后做 `(head_idx, chunk_idx)` 转置：`output_chunk = chunk_idx * wv_group_size + head_idx`，同时重排 `per-32` scale factor 字节，使 FP8 Cast 输出零拷贝直喂 `deep_gemm.fp8_einsum("bhr,hdr->bhd", ..., recipe=(1,1,32))` `[A]`。

---

## 4. 数学公式与张量维度演进

### 4.1 稀疏注意力（含 Optional `attn_sink` 与 `topk_length`）

设单个 Query Token $q_t \in \mathbb{R}^{H_q \times D_{qk}}$（$D_{qk}=D_v=512$），KV 集合 $K = V \in \mathbb{R}^{S_{kv} \times D_{qk}}$，稀疏索引 $I_t \in \mathbb{Z}^{K_{\text{top}}}$，有效掩码：

$$
m_{t,j} = \mathbf{1}\!\left[0 \le I_{t,j} < S_{kv} \;\land\; j < L_t\right]
$$

其中 $L_t$ 为 `topk_length[t]`（未提供时为 $K_{\text{top}}$）。注意在 Decode 模式下，由于索引已是 paged 物理行号，内核**仅检测 `idx != -1`** 且不做上界越界检查 `[A]`。

打分矩阵（预计算 $\alpha = \text{sm\_scale} \cdot \log_2 e$ 以直接调用硬件 `exp2f`）：

$$
P_{t,h,j} = \begin{cases}
\alpha \cdot \langle q_{t,h}, k_{I_{t,j}} \rangle, & m_{t,j} = 1 \\
-\infty, & m_{t,j} = 0
\end{cases}
$$

**Online Softmax + Lazy Rescale 阈值优化**：
为避免每个 KV 块都执行昂贵的 TMEM 读→乘→写 (`rescale_O`)，FlashMLA 在 `head64` 解码与 prefill 核中设置了 **6.0（以 2 为底，即 $e^{6\ln 2}=64$）** 的滞后缩放门控：

$$
\text{should\_scale\_o} = \text{any\_warp}\!\left(\max_j P^{(b)}_{t,h,j} - m^{(b-1)}_{t,h} > 6.0\right)
$$

仅当局部最大值超过历史最大值超过 6 个 log2 单位时才更新 $m^{(b)} = \max(m^{(b-1)}, \max_j P^{(b)})$ 并缩放旧 $O$ 与 $l$，否则复用旧 $m^{(b-1)}$ 直接累加 `[A]`：

$$
s^{(b)}_j = 2^{P^{(b)}_j - m^{(b)}}, \quad l^{(b)} = l^{(b-1)} \cdot 2^{m^{(b-1)} - m^{(b)}} + \sum_j s^{(b)}_j, \quad O^{(b)} = O^{(b-1)} \cdot 2^{m^{(b-1)} - m^{(b)}} + s^{(b)} V^{(b)}
$$

**Optional `attn_sink` 最终归一化**（仅影响 `out`，不影响返回的 `lse` 和 `max_logits`）：

$$
\text{LSE}_{t,h} = m_{t,h} \ln 2 + \ln l_{t,h}, \qquad O^{\text{out}}_{t,h} = \frac{O_{t,h}}{l_{t,h} + 2^{\text{sink}_h \log_2 e - m_{t,h}}}
$$

若整行无任何有效索引（`real_mi == -inf`），约定返回 `max_logits = -inf`, `lse = +inf`, `out = 0`（而非 `NaN`）`[A]`。

**Split-KV Combine 跨分片归约**（分片索引 $s \in [0, S_b)$，核内以 $\log_2$ 域计算）：

$$
M = \max_s \tilde{\text{LSE}}_s, \quad \text{LSE}_{\text{global}} = M + \log_2 \sum_s 2^{\tilde{\text{LSE}}_s - M}, \quad \text{LSE}_{\text{final}} = \text{LSE}_{\text{global}} + \log_2\!\left(1 + 2^{\text{sink}\cdot \log_2 e - \text{LSE}_{\text{global}}}\right)
$$

$$
O_{\text{final}} = \sum_s 2^{\tilde{\text{LSE}}_s - \text{LSE}_{\text{final}}} \cdot O_s
$$

### 4.2 FP8 与 FP4 KV Cache 量化/反量化公式

严格对照 [`tests/quant.py#L72-L189`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/tests/quant.py#L72-L189)：

1. **`ModelType::V41` (FP8, 528 B/token, tile size $T=32$, 16 tiles)**：
   - 对每个 32 维切片 $x_k \in \mathbb{R}^{32}$（**包括最后 64 维 RoPE**）：
     $$
     s_k = 2^{\lceil \log_2(\max(\|x_k\|_\infty / 448.0, 10^{-4})) \rceil} \in \text{UE8M0}, \qquad \hat{x}_k = \text{cast}_{\text{E4M3}}(x_k / s_k)
     $$
   - 反量化：$x_k^{\text{bf16}} = \text{cast}_{\text{bf16}}(\hat{x}_k) \cdot \text{cast}_{\text{bf16}}(s_k)$。
2. **`ModelType::V41_FP4` (FP4, 288 B/token, tile size $T=16$, 32 tiles)**：
   - 对每个 16 维切片 $x_k \in \mathbb{R}^{16}$：
     $$
     s_k = \text{cast}_{\text{E4M3}}\!\left(\text{clip}\!\left(\frac{\|x_k\|_\infty}{6.0},\, 2^{-9},\, 448.0\right)\right), \qquad \hat{x}_k = \text{cvt\_rn\_satfinite\_e2m1}(x_k / \text{fp32}(s_k))
     $$
   - 打包规则：每字节存 2 个 4-bit `e2m1`（幅值表 `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`，bit 3 为符号），**偶数下标位于低 nibble (`0x0F`)，奇数下标位于高 nibble (`>> 4`)**；NaN 通过将对应 `e4m3` scale 置 `NaN`（`0x7f`）保留 `[A]`。
   - 反量化：$x_k^{\text{bf16}} = \text{bf16}(\hat{x}_k) \cdot \text{bf16}(s_k)$（精确乘法，零舍入误差）`[A]`。

### 4.3 关键入口张量维度演进表

| 算子入口 | 输入张量与 Shape / Dtype | 输出张量与 Shape / Dtype | 备注 |
| :--- | :--- | :--- | :--- |
| `flash_mla_with_kvcache` | `q: [b, s_q, h_q, 512]` bf16<br>`k_cache: [num_blocks, page_bs, 1, 528]` fp8/i8/u8<br>`indices: [b, s_q, topk]` i32<br>`extra_k_cache: [..., 1, 528\|288]` (可选) | `out: [b, s_q, h_q, 512]` bf16<br>`lse: [b, h_q, s_q]` fp32 (**转置**) | `block_table`/`cache_seqlens` 已忽略；`h_q ∈ {64, 128}` `[A]` |
| `flash_mla_sparse_fwd` | `q: [s_q, h_q, 512]` bf16<br>`kv: [s_kv, 1, 512]` bf16<br>`indices: [s_q, 1, topk]` i32 (`topk % 64 == 0`) | `out: [s_q, h_q, 512]` bf16<br>`max_logits: [s_q, h_q]` fp32<br>`lse: [s_q, h_q]` fp32 | 无 batch 维，需展平处理 `[A]` |
| `fused_norm_rope_attn_rope_cast.prefill` | 经 `permute_q_b_proj` 的 `q: [s_q, h_q, 512]` bf16<br>`kv: [s_kv, 1, 512]` bf16<br>`token_positions: [s_q]` i32<br>`cos_sin_cache: [pos, 64]` fp32 | `out_fp8: [s_q, n_wv, g*512]` fp8_e4m3<br>`out_sf: [s_q, n_wv, g*512/128]` i32 (packed ue8m0, `stride(0)==1`)<br>`max_logits, lse: [s_q, h_q]` fp32 | `g = h_q / n_wv`, `num_per_channels=32`, 非 neox RoPE `[A]` |
| `fused_norm_rope_attn_rope_cast.decode` | `q: [s_q, h_q, 512]` bf16 (固定 `b=1`)<br>`k_cache: [..., 1, 528]`<br>`indices_in_kvcache: [s_q, topk]` i32<br>可选 `extra_k_cache` (`528\|288`) | `out_fp8, out_sf, lse` | **不支持 Split-KV**（融合 Epilogue 无法跨分片合并）`[A]` |
| `flash_attn_varlen_func` | `q, k: [tot, h, 128\|192]` bf16<br>`v: [tot, h, 128]` bf16<br>`cu_seqlens_{qo,kv}: [b+1]` i32 | `out: [tot, h, 128]` bf16<br>`lse: [tot, h]` fp32 (`stride(0)==1`) | 仅 SM100 CUDA，反向不支持 GQA 与 deterministic `[A]` |

---

## 5. 真实源码定位

### 5.1 完整目录结构与核心文件职责

```text
repos/FlashMLA/
├── setup.py                          # 构建脚本：自动探测 CUDA/ASCEND，SM100a/103a + Zero Register Spill 检查
├── flash_mla/                        # Python 封装层
│   ├── __init__.py                   # 加载 _build_info.py 与 .so/.npu，触发 STABLE_TORCH_LIBRARY 注册
│   ├── flash_mla_interface.py        # get_mla_metadata, flash_mla_with_kvcache, flash_mla_sparse_fwd, flash_attn_varlen_*
│   └── fused_norm_rope_attn_rope_cast.py  # prefill, decode, permute_q_b_proj, permute_wv_proj
├── csrc/
│   ├── params.h                      # ModelType, SparseAttnFwdMode, DecodingSchedMeta, SparseAttn*Params
│   ├── api/                          # PyTorch Stable ABI 绑定与特征分发器
│   │   ├── api.cpp                   # STABLE_TORCH_LIBRARY(flash_mla, m) 算子签名注册
│   │   ├── common.h                  # Arch, DISPATCH_*, detect_kv_cache_format_for_headdim_512, ImplBase
│   │   ├── sparse_decode.cpp         # SparseDecode_Sm100_Head64/Head128_Impl 与 split-KV 决策
│   │   ├── sparse_prefill.cpp        # SparseFwd_Sm100_Head64/Head128_Small_TopK_Impl
│   │   ├── fused_norm_rope_attn_rope_cast_fwd.cpp  # 融合核 prefill/decode 参数校验与 SF 分配
│   │   └── dense_fwd.cpp / dense_bwd.cpp           # CUTLASS Dense FMHA 入口
│   ├── cuda_kernels/
│   │   ├── defines.h                 # bf16, fp8_e4m3, transac_bar_t, NamedBarrier 别名
│   │   ├── kv_cache_format.h         # KVCacheFormat<MT>, KVCachePart<F, NUM_CTAS, CTA>, KVFormatPair
│   │   ├── smxx/decode/
│   │   │   ├── get_decoding_sched_meta/get_decoding_sched_meta.cu  # 单 Warp 贪心 Split-KV 调度核
│   │   │   └── combine/combine.cu    # PDL Split-KV 归约核
│   │   └── sm100/
│   │       ├── helpers.h             # 原生 cvt.rn.bf16x2.* 与 CUDA 13.1 回退
│   │       ├── dequant_utils.cuh     # KVBlockDequantizer 无 Bank Conflict 反量化器
│   │       ├── kv_cache_utils.cuh    # for_each_kv_block, make_kv_quant_part_tensor_map
│   │       ├── common_subroutine.h   # load_indices_and_generate_mask, retrieve_mask_and_reduce_p, rescale_O
│   │       ├── decode/sparse/head64/ # h_q=64 稀疏解码核 (config.h, kernel.cuh, instantiations/v41*.cu)
│   │       ├── prefill/sparse/
│   │       │   ├── fwd/head64/       # h_q=64 CLC 持久化稀疏预填充核
│   │       │   ├── fwd_for_small_topk/head128/  # h_q=128 2-CTA Cluster 核 (兼管 decode & prefill!)
│   │       │   └── fused_norm_rope_attn_rope_cast_fwd/
│   │       │       ├── core_attn/    # 融合核心核 (config.h, kernel.cuh, 12 个实例化 .cu)
│   │       │       ├── permute_q_b_proj/kernel.cu
│   │       │       └── permute_wv_proj/kernel.cu
│   │       └── prefill/dense/        # CUTLASS SM100 Dense FMHA fwd/bwd
│   ├── ascend_kernels/prefill/sparse/# 华为昇腾 Ascend 950 .asc 核 (24 个实例化)
│   └── 3rdparty/kerutils/            # 自研底层封装 (tma_gather4, utcmma_ts/ss, CLC query, TMEM load/store)
├── docs/                             # 历史 Hopper 文档 (20250422 / 20250929) 与 Ascend 文档 (20260930)
└── tests/                            # quant.py, test-sparse-*.py, test-fused-*.py, test_fmha_sm100.py
```

### 5.2 Python → C++ Binding → CUDA Kernel 调用链

binding 层摒弃旧式 pybind11，改为 **PyTorch 2.10+ Stable C++ ABI (`STABLE_TORCH_LIBRARY`) + CPython Limited API (`abi3`)**，使单次编译的 CUDA wheel 可跨 CPython 3.10+ 与 PyTorch 2.10+ 免重编复用 `[A][B]`。

1. `import flash_mla` 执行 [`flash_mla/__init__.py#L32`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/__init__.py#L32) 的 `torch.ops.load_library(_extension_path)`，静态注册 [`csrc/api/api.cpp#L3-L14`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/api.cpp#L3-L14) 中的 `sparse_decode_fwd`、`sparse_prefill_fwd`、`dense_prefill_fwd`、`dense_prefill_bwd`、`fused_norm_rope_attn_rope_cast_fwd`、`fused_norm_rope_attn_rope_cast_decode`、`permute_q_b_proj`、`permute_wv_proj` 共 8 个算子 `[A]`。
2. Python 侧 [`flash_mla_with_kvcache`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/flash_mla_interface.py#L55-L182) 校验 `FlashMLASchedMeta` 一致性后，调用 `torch.ops.flash_mla.sparse_decode_fwd(...)` `[A]`。
3. C++ 侧 [`sparse_decode_fwd`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/sparse_decode.cpp#L176-L448) 完成：
   - 架构检查（`arch.is_sm100f()`）与 `enable_split_kv = !enable_batch_invariant && !(topk + extra_topk <= 640)`（`#L229`）`[A]`；
   - `detect_kv_cache_format_for_headdim_512(kv.size(3))` 识别 `528 -> V41` / `288 -> V41_FP4`，强制校验 `model_type != ModelType::V41_FP4`（`#L291-L294`）`[A]`；
   - 若 `enable_split_kv` 且 `tile_scheduler_metadata` 为空，懒调用 `smxx::decode::run_get_decoding_sched_meta_kernel`（`#L388-L408`）`[A]`；
   - 分发到 `SparseDecode_Sm100_Head64_Impl` 或 `SparseDecode_Sm100_Head128_Impl`，随后若启用 Split-KV 则发射 `run_flash_mla_combine_kernel`（`#L437-L442`）`[A]`。
4. 模板实例化通过 `instantiations/*.cu` 显式拆分编译（见 [`setup.py#L40-L71`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/setup.py#L40-L71)），`NVCC_THREADS` 默认 32 线程并行编译 `[A]`。

### 5.3 核心源码索引表

| 模块 | 文件与精确永久链接 | 关键符号 |
| :--- | :--- | :--- |
| KV 格式定义 | [`kv_cache_format.h#L7-L59`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/kv_cache_format.h#L7-L59) | `KVCacheFormat`, `KVCachePart`, `is_valid_kv_format_pair` |
| 原生转换指令 | [`helpers.h#L42-L180`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/helpers.h#L42-L180) | `fp8x2_to_bf16x2_with_scale`, `fp4x8_to_bf16x2x4`, `ue8m0_to_bf16x2` |
| 反量化器 | [`dequant_utils.cuh#L32-L114`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L32-L114) | `KVBlockDequantizer` |
| TMA 映射工具 | [`kv_cache_utils.cuh#L11-L62`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/kv_cache_utils.cuh#L11-L62) | `for_each_kv_block`, `make_kv_quant_part_tensor_map` |
| 解码公用子程 | [`common_subroutine.h#L74-L187`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/common_subroutine.h#L74-L187) | `retrieve_mask_and_reduce_p`, `rescale_O` |
| `head64` 稀疏解码 | [`decode/sparse/head64/kernel.cuh#L45-L742`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L45-L742) | `flash_fwd_splitkv_mla_fp8_sparse_kernel_devfunc` |
| `head64` 稀疏预填充 | [`prefill/sparse/fwd/head64/phase1.cuh#L70-L678`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fwd/head64/phase1.cuh#L70-L678) | `sparse_attn_fwd_kernel_devfunc` |
| `head128` 2-CTA 核 | [`fwd_for_small_topk/head128/config.h#L19-L152`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fwd_for_small_topk/head128/config.h#L19-L152) | `KernelTemplate`, `TiledMMA_P`, `TiledMMA_O` |
| 融合核心核配置 | [`core_attn/config.h#L86-L356`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L86-L356) | `WG0_REGS..WG3_REGS`, `tmem_cols`, `SharedMemoryPlan` |
| 权重预排列 | [`permute_q_b_proj/kernel.cu#L23-L63`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/permute_q_b_proj/kernel.cu#L23-L63) / [`permute_wv_proj/kernel.cu#L33-L95`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/permute_wv_proj/kernel.cu#L33-L95) | `permute_q_b_proj_kernel`, `permute_wv_proj_kernel` |
| 调度元数据 | [`get_decoding_sched_meta.cu#L26-L146`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu#L26-L146) | `get_mla_metadata_kernel` |
| Split-KV Combine | [`combine.cu#L43-L238`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/combine/combine.cu#L43-L238) | `flash_fwd_mla_combine_kernel` |
| DeepInfer 调用层 | [`attention_backend.py#L25-L139`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/attention_backend.py#L25-L139) | `prefill_attn_varlen_sparse`, `decode_mla_mqa_sparse` |

---

## 6. 逐行中文源码注释与深度解剖

### 6.1 核心片段一：FP8/FP4 原生反量化器 `KVBlockDequantizer`

源码位置：[`csrc/cuda_kernels/sm100/dequant_utils.cuh#L32-L114`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L32-L114) `[A]`

```cuda
template<typename F, int D, int B_TOPK, int RAW_TOKEN_SMEM_STRIDE, int SCALE_SMEM_STRIDE>
struct KVBlockDequantizer {
    // 128 线程 (1 个 Warpgroup) 协同反量化：每 8 个线程负责 1 行 token，一次同时处理 16 行
    static constexpr int GROUP_SIZE = 8, NUM_GROUPS = 128 / GROUP_SIZE, ROWS_PER_GROUP = B_TOPK / NUM_GROUPS;
    // 每个线程每步处理 8 个元素，因此 8 线程每步恰好覆盖 64 个元素 (= 1 个 SW128 swizzle atom 列宽 128B)
    static constexpr int ELEMS_PER_STEP = GROUP_SIZE * 8;
    static constexpr int NUM_STEPS = D / ELEMS_PER_STEP;
    // FP4 每元素 0.5B (64 元素 = 32B)；FP8 每元素 1B (64 元素 = 64B)
    static constexpr int RAW_BYTES_PER_STEP = F::IS_FP4 ? ELEMS_PER_STEP / 2 : ELEMS_PER_STEP;
    // 单线程每步读取的字节数：FP4 为 uint32_t (4B / LDS.32)；FP8 为 uint64_t (8B / LDS.64)
    static constexpr int RAW_BYTES_PER_THREAD_STEP = RAW_BYTES_PER_STEP / GROUP_SIZE;
    static constexpr int NUM_SCALES = D / F::QUANT_TILE_SIZE;         // V4.1 FP8: 16；FP4: 32
    static constexpr int SCALE_LOAD_BYTES = (NUM_SCALES + 3) / 4 * 4; // 向上对齐到 4B 整词加载
    using RawWord = std::conditional_t<F::IS_FP4, uint32_t, uint64_t>;
    // ... 编译期断言省略 ...

    int group_idx, idx_in_group;
    uint32_t raw_offset;        // 本线程在 raw_quant 缓冲中的起始字节偏移
    uint32_t dst_offset;        // 本线程在目标 SW128 K-major BF16 tile 中的起始偏移 (含 XOR swizzle)
    uint32_t scale_offset, scale_row_step;
    uint32_t scale_prmt_sel11;  // 仅 FP4 使用：PRMT 字节选择器，将本线程的 1B scale 复制到低 16 位两字节

    CUTE_DEVICE explicit KVBlockDequantizer(int idx_in_warpgroup, int scale_stride = SCALE_SMEM_STRIDE, int scale_base_offset = 0):
        group_idx(idx_in_warpgroup / GROUP_SIZE), idx_in_group(idx_in_warpgroup % GROUP_SIZE) {
        // 关键 Bank Conflict 消除：若 FP8 行步长 mod 128B == 32B，在每个 warp 内交换 row 1 与 row 2 (0,2,1,3)
        // 使 LDS.64 访问分散到不同 bank 集合
        if constexpr (!F::IS_FP4 && RAW_TOKEN_SMEM_STRIDE % 128 == 32) {
            group_idx = (group_idx & ~3) | ((group_idx & 1) << 1) | ((group_idx & 2) >> 1);
        }
        scale_offset = scale_base_offset + group_idx * scale_stride;
        scale_row_step = NUM_GROUPS * scale_stride;
        raw_offset = group_idx * RAW_TOKEN_SMEM_STRIDE + idx_in_group * RAW_BYTES_PER_THREAD_STEP;
        // 计算 SW128 K-major 目标地址：每个 swizzle atom 为 8 行 x 128B，
        // 行内 16B chunk 索引与 atom 内行号 (row_in_atom) 做 XOR 即可与 UMMA Layout_K_SW128_Atom 完全匹配
        const int row_in_atom = group_idx % 8;
        dst_offset = group_idx / 8 * (8 * 128) + row_in_atom * 128 + (idx_in_group ^ row_in_atom) * 16;
        // FP4 每 16 元素共享 1 个 E4M3 scale；8 线程覆盖 64 元素 (4 个 scale)，每 2 线程共用 1 个字节
        // 因此 selector = (idx_in_group / 2) * 0x11，将对应 byte 广播到 byte0 和 byte1
        scale_prmt_sel11 = (uint32_t)(idx_in_group / 2) * 0x11;
    }

    template<typename Fn>
    CUTE_DEVICE void run(const uint8_t *raw, const uint8_t *scales, uint32_t dst, Fn &&before_first_store) const {
        CUTE_UNROLL
        for (int local_row_idx = 0; local_row_idx < ROWS_PER_GROUP; ++local_row_idx) {
            // 一次性把本行所有 scale 读入寄存器数组 (alignas(16) + compile-time 偏移防止落入 local memory!)
            alignas(16) uint8_t scales_row[SCALE_LOAD_BYTES];
            copy_bytes<SCALE_LOAD_BYTES>(scales_row, scales + scale_offset + local_row_idx * scale_row_step);
            const uint8_t *raw_row = raw + raw_offset + local_row_idx * NUM_GROUPS * RAW_TOKEN_SMEM_STRIDE;
            // 软件流水预取：先发起第 0 步 LDS，后续循环内双缓冲重叠 LDS 与 CVT 计算
            RawWord cur_data = *(const RawWord*)raw_row;
            CUTE_UNROLL
            for (int local_col_idx = 0; local_col_idx < NUM_STEPS; ++local_col_idx) {
                RawWord data = cur_data;
                if (local_col_idx + 1 < NUM_STEPS)
                    cur_data = *(const RawWord*)(raw_row + (local_col_idx + 1) * RAW_BYTES_PER_STEP);
                const int scale_idx_base = local_col_idx * ELEMS_PER_STEP / F::QUANT_TILE_SIZE;
                ku::nvbf16x2 data_bf16[4];
                if constexpr (F::IS_FP4) {
                    // 1 条内联 PTX 将 uint32_t 中 8 个 e2m1 转为 4 个 bf16x2 (CUDA 13.2+ 用 cvt.rn.bf16x2.e2m1x2)
                    fp4x8_to_bf16x2x4(data, data_bf16);
                    // 编译期常量偏移读取 4B scale word，保证 scales_row 100% 驻留寄存器
                    const uint32_t scale_word = *(const uint32_t*)(scales_row + scale_idx_base);
                    // 单条 PRMT (__byte_perm) 复制出 (s, s) 并转为 bf16x2
                    ku::nvbf16x2 scale = e4m3x2_to_bf16x2(__byte_perm(scale_word, 0, scale_prmt_sel11));
                    CUTE_UNROLL
                    for (int i = 0; i < 4; ++i)
                        data_bf16[i] = __hmul2(data_bf16[i], scale); // 精确乘法：e2m1(2b) x e4m3(4b) <= bf16(8b)
                } else {
                    // FP8 tile=32，64 元素含 2 个 scale：前 4 线程取 base+0，后 4 线程取 base+1
                    const int scale_idx = scale_idx_base + (F::QUANT_TILE_SIZE == 32 ? idx_in_group >= GROUP_SIZE / 2 : 0);
                    CUTE_UNROLL
                    for (int i = 0; i < 4; ++i) {
                        data_bf16[i] = fp8x2_to_bf16x2_with_scale(((ku::nve4m3x2*)&data)[i], ((__nv_fp8_e8m0*)scales_row)[scale_idx]);
                    }
                }
                if (local_row_idx == 0 && local_col_idx == 0) {
                    before_first_store(); // 延迟同步：让等待目标 tile 空闲的开销与首步 LDS+CVT 重叠
                }
                // 使用 st.weak.shared::cta.b128 (STS.128) 一次性写回 8 个 BF16 到 swizzle 后位置
                asm volatile ("st.weak.shared::cta.b128 [%0], %1;\n"
                    :
                    : "r"(dst + dst_offset + local_row_idx * NUM_GROUPS * 128 + local_col_idx * B_TOPK * 128), "q"(*(__int128_t*)data_bf16)
                );
            }
        }
    }
};
```

**深度解剖**：
1. **为什么 `head64` 解码核把 FP8 `RAW_TOKEN_SMEM_STRIDE` 设为 `576 B` 而不是 `528 B`？**
   见 [`decode/sparse/head64/config.h#L54-L60`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L54-L60)：`512 raw + 16 scales + 48 padding = 576 B`。一方面 `576 % 128 == 64` 使相邻两行起始 bank 错开 64B，消除 `LDS.64` bank conflict；另一方面 `4 * 576 = 2304` 满足 `tma_gather4` 目标地址 **128 B 对齐**的硬约束！而 FP4 的 `288 B` 天然满足 `288 % 64 == 32` 与 `4 * 288 % 128 == 0`，**零额外 padding** `[A]`。
2. **寄存器零溢出的关键技巧**：`scales_row` 通过编译期常量 `scale_idx_base` 索引，使 `ptxas` 将其完全提升为标量寄存器；`before_first_store()` 把等待 `bar_sv_done` 推迟到第一次 `STS.128` 之前，把屏障等待隐藏在首行反量化计算内 `[A]`。

---

### 6.2 核心片段二：SM100 `head64` 稀疏解码核（3-Warpgroup 特化流水线）

源码位置：[`csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh)（节选三段核心主循环：`#L196-L281`、`#L473-L535`、`#L622-L658`）`[A]`

#### (a) WG0（128 线程，224 Regs）：Online Softmax + 滞后 `rescale_O`

```cuda
// 节选自 kernel.cuh#L196-L281
CUTE_NO_UNROLL
for (int block_idx = args.start_block_idx; block_idx < args.end_block_idx; ++block_idx) {
    // 保证上一轮对 p_exchange_buf 和 rowwise_max_buf 的读写全部结束
    NamedBarrier::arrive_and_wait(128, NamedBarriers::wg0_sync);
    plan.bar_valid_coord_ready[rs.index_buf_idx].wait(rs.index_bar_phase); // 等待 Warp 7 生成有效位掩码
    plan.bar_qk_done[rs.buf_idx].wait(rs.bar_phase);                       // 等待 Warp 4 的 QK^T UMMA 完成
    ku::tcgen05_after_thread_sync();                                       // 确保 TMEM 读可见性

    float p[NUM_ELEMS_PER_THREAD]; // NUM_ELEMS_PER_THREAD = 64 / 2 = 32
    // 从 TMEM[400..464] 读出 Dual-GEMM 的上下两份 P，按 bitmask 填入 -inf，再经 p_exchange_buf 归约
    retrieve_mask_and_reduce_p<
        MMA_M, NUM_ELEMS_PER_THREAD,
        NamedBarriers::wg0_warp02_sync, NamedBarriers::wg0_warp13_sync
    >(
        tmem_cols::P, plan.is_token_valid[rs.index_buf_idx],
        warp_idx, lane_idx, [&]() {}, plan.s_p.p_exchange_buf, p
    );

    float cur_pi_max = get_max<NUM_ELEMS_PER_THREAD>(p);
    cur_pi_max *= params.sm_scale_div_log2;

    // 同一 head 行由 (thread i) 与 (thread i^64) 分管左右各 32 个 token，通过 smem 交换最大值
    plan.rowwise_max_buf[idx_in_warpgroup] = cur_pi_max;
    NamedBarrier::arrive_and_wait(128, NamedBarriers::wg0_sync); // 同时隔离读 p_exchange_buf 与写 S
    plan.bar_valid_coord_free[rs.index_buf_idx].arrive();        // 及时释放索引槽位给 Warp 7
    cur_pi_max = max(cur_pi_max, plan.rowwise_max_buf[idx_in_warpgroup^64]);
    real_mi = max(real_mi, cur_pi_max);
    // 滞后缩放判断：只有单行最大 logit 超出历史 mi 超过 6.0 (log2 域) 才重缩放 O!
    bool should_scale_o = __any_sync(0xffffffff, cur_pi_max - mi > 6.0f);

    float new_max, scale_for_old;
    if (!should_scale_o) {
        scale_for_old = 1.0f;
        new_max = mi;
    } else {
        new_max = max(cur_pi_max, mi);
        scale_for_old = exp2f(mi - new_max);
    }
    mi = new_max;

    // 用 fma.rn.f32x2 + exp2f 计算权重并同步转为 bf16x2
    __nv_bfloat162 s[NUM_ELEMS_PER_THREAD/2];
    float2 neg_new_max = float2 {-new_max, -new_max};
    float2 cur_sum = float2 {0.0f, 0.0f};
    CUTE_UNROLL
    for (int i = 0; i < NUM_ELEMS_PER_THREAD/2; i += 1) {
        float2 d = ku::float2_fma(float2{p[i*2], p[i*2+1]}, scale, neg_new_max);
        d.x = exp2f(d.x);
        d.y = exp2f(d.y);
        cur_sum = ku::float2_add(cur_sum, d);
        s[i] = __float22bfloat162_rn(d);
    }
    li = fma(li, scale_for_old, (cur_sum.x + cur_sum.y));

    // 将 BF16 S 矩阵向量化写入共享内存 (s_p.s 与 p_exchange_buf 复用同一块 union!)
    CUTE_UNROLL
    for (int i = 0; i < NUM_ELEMS_PER_THREAD/8; i += 1) {
        *(uint128_t*)(sS_base + MMA_M*8*i) = *(uint128_t*)(s + i*4);
    }

    // 仅当非首块且触发滞后阈值时，原地读改写 TMEM[0..256] 中的 O 累加器
    if (block_idx != args.start_block_idx && should_scale_o) {
        ku::tcgen05_after_thread_sync();
        rescale_O<D_V / (128/MMA_M), 64, tmem_cols::O>(scale_for_old);
        ku::tcgen05_before_thread_sync();
    }

    fence_view_async_shared(); // 保证 S 写入对异步 UMMA 引擎可见
    plan.bar_so_ready[rs.buf_idx].arrive(); // 通知 Warp 4 可以发射 O += S @ V

    if (block_idx != args.end_block_idx-1) {
        rs.update(); // 末轮不推进 rs，供主循环外 wait bar_sv_done 使用
    }
}
```

#### (b) WG1（Warp 4 MMA 发射 + Warp 5 `tma_gather4` 搬运，72 Regs）

```cuda
// 节选自 kernel.cuh#L473-L535
// Warp 4 (elect_one_sync): 唯一发射 UMMA 的轻量线程
CUTE_NO_UNROLL
for (int block_idx = args.start_block_idx; block_idx < args.end_block_idx; ++block_idx) {
    // 等待 WG2 完成当前槽位的 FP8/FP4 -> BF16 反量化
    plan.bar_quant_part_dequant_ready[rs.buf_idx].wait(rs.bar_phase);
    ku::tcgen05_after_thread_sync();

    // Q 已通过 SM100_UTCCP_128dp256bit_1cta 预先常驻 TMEM[256..384]
    Tensor tQ = tiled_mma_P.get_slice(_0{}).make_fragment_A(
        partition_shape_A(tiled_mma_P, Shape<Int<MMA_M>, Int<D_Q/2>>{})
    );
    tQ.data().get() = tmem_cols::Q;
    // Dual-GEMM 视角：将 512 维拆成偶 (0,2,4,6) 与奇 (1,3,5,7) 两条 rail 一次算出 P
    Tensor sK = make_tensor(make_smem_ptr(plan.u.kv.dequant[rs.buf_idx].quant_part),
                            SmemLayoutKTiles_DualGemm_SW128<D_Q/64/2>{});
    ku::utcmma_ts(tiled_mma_P, tQ, sK, tP, true);       // TS 模式：A 在 TMEM, B 在 SMEM, C 在 TMEM
    ku::umma_arrive_noelect(plan.bar_qk_done[rs.buf_idx]);

    // 等待 WG0 写完 S 且完成可选 rescale_O
    plan.bar_so_ready[rs.buf_idx].wait(rs.bar_phase);
    ku::tcgen05_after_thread_sync();
    Tensor sS = make_tensor(make_smem_ptr(plan.s_p.s.data()), SmemLayoutS{});
    // V 直接复读同一块 quant_part（转置视图），MLA 中 K==V 无需额外拷贝！
    Tensor sV = make_tensor(make_smem_ptr(plan.u.kv.dequant[rs.buf_idx].quant_part),
                            SmemLayoutKTilesTransposed_SW128<D_V/64>{});
    ku::utcmma_ss(tiled_mma_O, sS, sV, tO, block_idx == args.start_block_idx); // SS 模式：A/B 均在 SMEM
    ku::umma_arrive_noelect(plan.bar_sv_done[rs.buf_idx]);
    rs.update();
}
// ...
// Warp 5 (elect_one_sync): 每次 tma_gather4 同时抓取 4 行交错 [raw | scale]
for_each_kv_block<OrigKVFormat, ExtraKVFormat>(args.start_block_idx, args.end_block_idx, args.num_orig_kv_blocks,
    [&]<typename F>(int block_idx, bool is_extra_block) {
        plan.bar_valid_coord_ready[rs.index_buf_idx].wait(rs.index_bar_phase);
        plan.bar_raw_free[rs.buf_idx].wait(rs.bar_phase^1);
        const CUtensorMap *tensor_map = is_extra_block ? &tma_params.tensor_map_extra_kv_quant_part
                                                       : &tma_params.tensor_map_kv_quant_part;
        // 双缓冲预取下一组 4 个 TMA 行坐标
        int4 cur_indices = *(int4*)(plan.tma_coord[rs.index_buf_idx] + 0);
        int4 nxt_cur_indices;
        CUTE_UNROLL
        for (int row = 0; row < B_TOPK; row += 4) {
            if (row+4 < B_TOPK)
                nxt_cur_indices = *(int4*)(plan.tma_coord[rs.index_buf_idx] + row + 4);
            ku::tma_gather4(
                tensor_map, plan.bar_raw_ready[rs.buf_idx],
                plan.u.kv.raw_quant[rs.buf_idx].data() + RAW_TOKEN_SMEM_STRIDE<F>*row,
                0, cur_indices, (int64_t)TMA::CacheHintSm90::EVICT_FIRST // L2 流式提示避免污染缓存
            );
            cur_indices = nxt_cur_indices;
        }
        // 一次性声明整个 B_TOPK 块的预期事务字节数，TMA 硬件完成后自动翻转 barrier
        plan.bar_raw_ready[rs.buf_idx].arrive_and_expect_tx(B_TOPK*RAW_TOKEN_SMEM_STRIDE<F>);
        plan.bar_valid_coord_free[rs.index_buf_idx].arrive();
        rs.update();
    });
```

#### (c) WG2（128 线程，208 Regs）：格式特化反量化

```cuda
// 节选自 kernel.cuh#L622-L658
cutlass::arch::warpgroup_reg_alloc<208>();
static_assert(NUM_BUFS == 2);
const Dequantizer<OrigKVFormat> dequant_orig(idx_in_warpgroup);
const Dequantizer<ExtraKVFormat> dequant_extra(idx_in_warpgroup); // 若无 fp4 extra_kv 则与 orig 完全相同
const uint8_t *raw_0 = plan.u.kv.raw_quant[0].data(), *raw_1 = plan.u.kv.raw_quant[1].data();
const uint32_t dst_0 = cute::cast_smem_ptr_to_uint(plan.u.kv.dequant[0].quant_part);
const uint32_t dst_1 = cute::cast_smem_ptr_to_uint(plan.u.kv.dequant[1].quant_part);

run_main_loop([&](const MainLoopArgs &args) {
    plan.bar_q_utccp.wait(args.bar_phase_batch_rel); // 等 Q 搬入 TMEM 后才可覆盖 q 与 dequant 共享的 union
    // 编译期分拆 [orig 块] 与 [extra 块] 两个独立循环，零运行时分支、零寄存器 live-range 膨胀
    for_each_kv_block<OrigKVFormat, ExtraKVFormat>(args.start_block_idx, args.end_block_idx, args.num_orig_kv_blocks,
        [&]<typename F>(int, bool) {
            plan.bar_raw_ready[rs.buf_idx].wait(rs.bar_phase);  // 等 TMA gather4 落盘
            plan.bar_sv_done[rs.buf_idx].wait(rs.bar_phase^1);  // 等上一轮 SV 用完目标 BF16 槽位
            const auto *dequant = [&] {
                if constexpr (std::is_same_v<F, OrigKVFormat>) return &dequant_orig; else return &dequant_extra;
            }();
            const uint8_t *raw = rs.buf_idx == 0 ? raw_0 : raw_1;
            dequant->run(raw, raw + F::QUANT_BYTES, rs.buf_idx == 0 ? dst_0 : dst_1, []{});
            cutlass::arch::fence_view_async_shared(); // 保障 STS.128 写入对 UMMA 可见
            plan.bar_quant_part_dequant_ready[rs.buf_idx].arrive(); // 唤醒 Warp 4
            plan.bar_raw_free[rs.buf_idx].arrive();                 // 释放 raw_quant 给 Warp 5
            rs.update();
        });
});
```

**深度解剖**：
- **Union 内存复用的艺术**：`SharedMemoryPlan`（[`config.h#L141-L157`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L141-L157)）把 `{q, o_buf / o_accum_buf}` 与 `{dequant[2], raw_quant[2]}` 叠放在同一个 `union` 中，并通过 `static_assert(sizeof(dequant) >= sizeof(bf16) * (MMA_M*D_Q))` 保障 Q 永不覆盖 `raw_quant`！`bar_q_utccp` 与 `bar_last_store_done` 两个 barrier 严格把 Prologue(Q)/Epilogue(O) 与 Mainloop(KV) 在时间上错开，压入 **227 KB** SMEM 硬件上限 `[A]`。
- **PDL 注意事项**：注意 `kernel.cuh#L734` 的源码注释 `// NOTE Don't use PDL because of potential compiler bugs!`，实际是 **Decode 主核触发 `cudaTriggerProgrammaticLaunchCompletion()`，仅 Combine 核使用 `cudaLaunchKernelEx` 启用 PDL 属性**，且 Combine 核内刻意禁用 `__ldg`（因与 PDL 不兼容，`combine.cu#L97`）`[A]`。

---

### 6.3 核心片段三：单 Warp 贪心 Split-KV 调度器 `get_mla_metadata_kernel`

源码位置：[`csrc/cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu#L26-L122`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu#L26-L122) `[A]`

```cuda
// Grid: [1, 1, 1], Block: [32, 1, 1] — 仅使用 1 个 Warp 极低开销生成全 batch 分片表
template<bool HAVE_TOPK_LEN, bool HAVE_EXTRA_TOPK, bool HAVE_EXTRA_TOPK_LEN>
__global__ void __launch_bounds__(32, 1, 1)
get_mla_metadata_kernel(__grid_constant__ const GetDecodeSchedMetaParams params) {
    DecodingSchedMeta *tile_scheduler_metadata_ptr = params.tile_scheduler_metadata_ptr;
    int *num_splits_ptr = params.num_splits_ptr;
    int batch_size = params.b, block_size_topk = params.block_size_topk;
    int fixed_overhead_num_blocks = params.fixed_overhead_num_blocks;
    int num_sm_parts = params.num_sm_parts;

    // 动态共享内存切分 4 个数组：[b], [b+1], [b], [b]
    extern __shared__ int shared_mem[];
    int* __restrict__ num_blocks_shared = shared_mem;
    int* __restrict__ num_splits_shared = shared_mem + batch_size;
    int* __restrict__ seqlens_k_shared = shared_mem + batch_size*2+1;
    int* __restrict__ last_block_idx_shared = shared_mem + batch_size*3+1;

    // 阶段 1：32 线程并行统计每个请求的 KV 块数与固定开销之和
    int total_num_blocks = 0;
    for (int i = threadIdx.x; i < batch_size; i += 32) {
        int cur_s_k = HAVE_TOPK_LEN ? __ldg(params.topk_length + i) : params.topk;
        if (cur_s_k == 0) cur_s_k = 1; // 保证解码主循环永不为空，简化内核边界处理
        if constexpr (HAVE_EXTRA_TOPK) {
            cur_s_k = ku::ceil(cur_s_k, block_size_topk); // 与解码核内 orig/extra 分段对齐！
            cur_s_k += HAVE_EXTRA_TOPK_LEN ? __ldg(params.extra_topk_length + i) : params.extra_topk;
        }
        seqlens_k_shared[i] = cur_s_k;
        int cur_last_block_idx = (int)((uint32_t)(cur_s_k-1) / (uint32_t)block_size_topk);
        int num_blocks = cur_last_block_idx + 1;
        total_num_blocks += num_blocks + fixed_overhead_num_blocks; // 计入每次请求切换的 Prologue/Epilogue 代价
        num_blocks_shared[i] = num_blocks;
        last_block_idx_shared[i] = cur_last_block_idx;
    }
    // Warp 内蝴蝶归约求和，零 Shared Memory 同步开销
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        total_num_blocks += __shfl_xor_sync(uint32_t(-1), total_num_blocks, offset);
    }
    __syncwarp();

    // 阶段 2：单线程贪心装箱，将 total_num_blocks 均匀划分到 num_sm_parts 个分区
    if (cute::elect_one_sync()) {
        int payload = (int)ku::ceil_div((uint32_t)total_num_blocks, (uint32_t)num_sm_parts) + fixed_overhead_num_blocks;
        int now_req_idx = 0, now_block = 0, now_n_split_idx = 0, cum_num_splits = 0;
        num_splits_shared[0] = 0;
        for (int i = 0; i < num_sm_parts; ++i) {
            DecodingSchedMeta cur_meta;
            cur_meta.begin_req_idx = now_req_idx;
            cur_meta.begin_block_idx = now_block;
            cur_meta.begin_split_idx = now_n_split_idx;
            cur_meta.is_first_req_splitted = now_block != 0;
            int remain_payload = payload;
            while (now_req_idx < batch_size) {
                int num_blocks = num_blocks_shared[now_req_idx];
                int now_remain_blocks = num_blocks - now_block;
                if (remain_payload >= now_remain_blocks + fixed_overhead_num_blocks) {
                    // 完整吞下当前请求
                    cum_num_splits += now_n_split_idx + 1;
                    num_splits_shared[now_req_idx + 1] = cum_num_splits;
                    remain_payload -= now_remain_blocks + fixed_overhead_num_blocks;
                    ++now_req_idx; now_block = 0; now_n_split_idx = 0;
                } else {
                    if (remain_payload - fixed_overhead_num_blocks > 0) {
                        // 当前请求被跨分区切分 (split-KV)
                        now_block += remain_payload - fixed_overhead_num_blocks;
                        ++now_n_split_idx;
                        remain_payload = 0;
                    }
                    break; // 剩余 payload 不足以覆盖一次固定切换开销则留给下一 SM 分区
                }
            }
            cur_meta.end_req_idx = now_block > 0 ? now_req_idx : now_req_idx - 1;
            cur_meta.end_block_idx = now_block > 0 ? now_block : last_block_idx_shared[now_req_idx-1] + 1;
            cur_meta.is_last_req_splitted = cur_meta.end_block_idx != last_block_idx_shared[cur_meta.end_req_idx] + 1;
            if (cur_meta.begin_req_idx == cur_meta.end_req_idx) {
                cur_meta.is_first_req_splitted = cur_meta.is_last_req_splitted = cur_meta.is_first_req_splitted || cur_meta.is_last_req_splitted;
            }
            // SM100 使用 256-bit (32B) 单指令向量化写回整条 DecodingSchedMeta!
            #ifdef KERUTILS_ENABLE_SM100A
                KU_STG_256(tile_scheduler_metadata_ptr+i, &cur_meta, "evict_normal", "evict_normal");
            #else
                tile_scheduler_metadata_ptr[i] = cur_meta;
            #endif
        }
        KU_TRAP_ONLY_DEVICE_ASSERT(now_req_idx == batch_size && now_block == 0 && now_n_split_idx == 0);
    }
    __syncwarp();
    // 阶段 3：32 线程并行写回 num_splits_ptr 前缀和数组
    for (int i = threadIdx.x; i <= batch_size; i += 32) {
        num_splits_ptr[i] = num_splits_shared[i];
    }
}
```

**易错警告**：正如 [`flash_mla_interface.py#L88-L93`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/flash_mla_interface.py#L88-L93) 的文档所强调，**运行时不会检查 `topk_length` / `extra_topk_length` 的数值是否改变**！如果复用了旧的 `FlashMLASchedMeta` 但实际有效长度已变更，会静默使用过期的 Split-KV 分片元数据，导致精度错误或漏算 `[A]`。

---

## 7. 执行流程与内存布局

### 7.1 DeepInfer 如何调用 FlashMLA

在 [`DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py) 与 [`attention_backend.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/attention_backend.py) 中，调用链路分为四步：

1. **初始化阶段权重预排列**：
   - `V4AttentionBase._permute_q_b_proj_for_fused()`（[`attn.py#L119-L128`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L119-L128)）对 `q_b_proj` 前 `num_heads * 512` 行调用 `fused_norm_rope_attn_rope_cast.permute_q_b_proj`（注意后半部分拼接了 Indexer 的 `index_q_b`，不会被 permute）`[A]`。
   - `V4AttentionBase._init_wv_o_proj()`（[`attn.py#L130-L157`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L130-L157)）先将 `wv_sf` 按 `recipe=(1, 1, 32)` 转换为 DeepGEMM 布局，再调用 `fused_norm_rope_attn_rope_cast.permute_wv_proj` `[A]`。
2. **启用条件判定**：
   - `self.use_fused_norm_rope_attn_rope_cast`（[`attn.py#L91-L95`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L91-L95)）在非 batch-invariant 的 prompt、稀疏层或无 packed KV 层且 `num_heads ∈ (8, 16, 24, 32, 40, 48, 56, 64, 128)` 时启用；否则回退到独立 `fused_norm_rope_cast_store_kvcache` + 非融合 FlashMLA `[A]`。
3. **非融合路径的 Head Padding 适配**：
   - 当 TP 切分后 `num_heads < 64`（或 `64 < num_heads < 128`）时，`attention_backend.py#L6-L22` 中的 `_pad_attention_heads` 将 Q 和 `attn_sink` 补零对齐到 `64` 或 `128`，调用完毕后再切片 `[:, :num_heads]` 返回 `[A]`。
4. **双缓存映射（SWA + Compressed Main KV）**：
   - `V4Attention._decode_attention()`（[`attn.py#L699-L728`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L699-L728)）在 `use_swa=True` 时，将 `kv_cache.swa_cache` (`V41_FORMAT` FP8, 528 B) 作为 `key_cache`，将 `kv_cache.ca_cache` (`V41_FORMAT` FP8 或 `V41_FP4_FORMAT` FP4, 288 B) 作为 `key_cache_extra`，并按 `self.sched_meta_key` 复用 `FlashMLASchedMeta` `[A]`。

### 7.2 跨仓库 KV Cache 格式权威对照表

| 格式标识 | 所属仓库与文件 | 原始数据 / Token | Scale / Token | 每 Token 总字节 | 物理排布 | 是否传入 FlashMLA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ModelType::V41` / `V41_FORMAT` | FlashMLA `params.h#L44`<br>DeepInfer `cache_common.py#L95` | `512 × fp8_e4m3` (512 B, 含 RoPE) | `16 × ue8m0` (16 B, tile=32) | **528 B** | Token 交错 `[data \| scale]` | 是（`k_cache` 或 `extra_k_cache`）`[A]` |
| `ModelType::V41_FP4` / `V41_FP4_FORMAT` | FlashMLA `params.h#L45`<br>DeepInfer `cache_common.py#L104` | `512 × fp4_e2m1` (256 B, 含 RoPE) | `32 × fp8_e4m3` (32 B, tile=16) | **288 B** | Token 交错 `[data \| scale]` | 是（**仅限 `extra_k_cache`**）`[A]` |
| `FP4_INDEX_KV_FORMAT` | DeepInfer `cache_common.py#L113` | `128 × fp4_e2m1` (64 B) | `4 × ue8m0` (4 B, tile=32) | **68 B** | Block 内分离 `[all data \| all scales]` | **否**（仅供 `index_attn.py`）`[A]` |
| 历史 Hopper V3.2 格式（已移除） | `docs/20250929-hopper-fp8-sparse-deep-dive.md#L9` | `512 × fp8_e4m3` + `64 × bf16` RoPE | `4 × fp32` (16 B, tile=128) | **656 B** | 旧版交错格式 | 已于 2026.09.30 移除 `[B]` |

### 7.3 内存布局与 TMEM / Shared Memory 分配对比

| 维度 | `head64` Sparse Decode | `head128` Sparse Decode/Prefill | `fused_norm_rope_attn_rope_cast` |
| :--- | :--- | :--- | :--- |
| Cluster 规模 | 1 CTA (`384T`, 3 WG) | 2-CTA Cluster (`512T/CTA`, 4 WG) | `H_Q=64`: 1 CTA; `H_Q=128`: 2-CTA (`512T/CTA`) |
| `B_TOPK` | `64` | `64` | 1-CTA: `64`; 2-CTA: `96` |
| TMEM 列划分 (`0..512`) | `O: [0..256)`<br>`Q: [256..384)`<br>`P: [400..464)` | `O: [0..256)`<br>`Q: [256..384)`<br>`P: [384..448)` | `O: [0..256)`<br>`Q: [256..384)`<br>`P_0: [384..448)`, 1-CTA 双缓冲 `P_1: [448..512)` |
| 关键 SMEM 技巧 | `{Q, O}` 与 `{dequant[2], raw[2]}` 复用 `union`；FP8 行填充至 576 B | Decode 时 CTA0 分离加载 scale（`SCALE_STAGE_OFFSET`），CTA1 随 TMA 一次抓全 | Decode **原地反量化**（`raw` 写入 `kv_slots` 开头再覆盖写回 BF16），`RAW_KV_GROUP_BYTES` 128 B 对齐 |
| `NUM_BUFS` / `NUM_KV_SLOTS` | `2` (dequant/raw), `4` (index) | Decode: `3` K / `2` raw / `4` index; Prefill: `4` K | `3` KV slots, `4` indices bufs, `2` raw bars |
| 寄存器分配 (per thread) | WG0: 224, WG1: 72, WG2: 208 | 见 `phase1.cuh` `[A]` | 1-CTA Prefill: `256/56/72/128`<br>其他: `184/128/72/128` |

#### (1) FlashMLA SM100 `head64` Sparse Decode：SMEM 227 KiB 物理布局图

以下字节偏移严格依据 [`head64/config.h#L141-L172`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L141-L172) 核验（`MMA_M=64, D_Q=D_V=D_FP8=512, B_TOPK=64, NUM_BUFS=2, NUM_INDEX_BUFS=4`，`static_assert(sizeof(SharedMemoryPlan) <= 227*1024)`）`[A]`：

```text
SharedMemoryPlan (alignas(1024), sizeof = 223,232 B = 218.0 KiB, 上限 227 KiB = 232,448 B)
偏移 (字节)
0        ┌────────────────────────────────────────────────────────────────────┐
         │ union u  (204,800 B = 200.0 KiB) — Prologue/Epilogue 与 Mainloop 复用 │
         ├─────────────────────────────────┬──────────────────────────────────┤
         │ 视图 A: qo (198,624 B = 194.0K)  │ 视图 B: kv (204,800 B = 200.0K)  │
         │  ┌────────────────────────────┐ │ ┌──────────────────────────────┐ │
         │  │ q: 64×512×2B (bf16)        │ │ │ dequant[0]: 64×512×2B (bf16) │ │
         │  │    65,536 B (64 KiB)       │ │ │    65,536 B (64 KiB, a=1024) │ │
         │  ├────────────────────────────┤ │ ├──────────────────────────────┤ │
         │  │ o union (max 133,088 B):   │ │ │ dequant[1]: 64×512×2B (bf16) │ │
         │  │  • o_buf: 65,536 B (64K)   │ │ │    65,536 B (64 KiB, a=1024) │ │
         │  │  • o_accum_buf (fp32,      │ │ ├──────────────────────────────┤ │ <- 131,072 B
         │  │    stride=520 避冲突):      │ │ │ raw_quant[0]: 64×576 B       │ │    static_assert:
         │  │    (63×520+512)×4 =        │ │ │    36,864 B (36 KiB, a=128)  │ │    sizeof(dequant)
         │  │    133,088 B (~130.0 KiB)  │ │ ├──────────────────────────────┤ │    >= sizeof(q)
         │  │  [尾差 6,176 B 未占用]      │ │ │ raw_quant[1]: 64×576 B       │ │    (128K >= 64K!)
         │  └────────────────────────────┘ │ │    36,864 B (36 KiB, a=128)  │ │
         │                                 │ └──────────────────────────────┘ │
204,800  ├─────────────────────────────────┴──────────────────────────────────┤
         │ union s_p (16,384 B = 16.0 KiB)                                    │
         │  • p_exchange_buf[4][32×32] fp32: 16,384 B (16 KiB)                │
         │  • s (bf16, 64×64):                8,192 B ( 8 KiB)                │
221,184  ├────────────────────────────────────────────────────────────────────┤
         │ rowwise_max_buf[128] fp32:            512 B  (CUTE_ALIGNAS(16))    │
221,696  ├────────────────────────────────────────────────────────────────────┤
         │ is_token_valid[4][8] char:             32 B  (64-bit mask × 4 buf) │
221,728  ├────────────────────────────────────────────────────────────────────┤
         │ tma_coord[4][64] int:               1,024 B  (4 × 64 行物理页号)    │
222,752  ├────────────────────────────────────────────────────────────────────┤
         │ tmem_start_addr (4B + 4B pad) + 23 × transac_bar_t (8B) = 192 B    │
         │   (last_store:1, q_tma/utccp:2, dequant_ready:2, raw_r/f:4,        │
         │    valid_coord_r/f:8, qk/so/sv:6)                                  │
222,944  ├────────────────────────────────────────────────────────────────────┤
         │ alignas(1024) 结构体尾对齐填充:       288 B                        │
223,232  ├────────────────────────────────────────────────────────────────────┤
         │ 距 227 KiB (232,448 B) 硬件上限余量: 9,216 B (9.0 KiB headroom)    │
232,448  └────────────────────────────────────────────────────────────────────┘
```

#### (2) `RAW_TOKEN_SMEM_STRIDE` Bank-Free 行步长布局图（576 B FP8 vs 288 B FP4）

严格依据 [`head64/config.h#L54-L60`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L54-L60) 与 [`dequant_utils.cuh#L27-L68`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L27-L68) `[A]`：

```text
[V41 FP8] 物理 KV 每行 528 B → SMEM 行步长 RAW_TOKEN_SMEM_STRIDE = 512 + 64 = 576 B
字节偏移: 0                                         512       528                576
         ┌─────────────────────────────────────────┬──────────┬──────────────────┐
row r    │  512 × fp8_e4m3 (含 64 维 RoPE, 512 B)  │ 16×ue8m0 │  48 B padding    │
         └─────────────────────────────────────────┴──────────┴──────────────────┘
bank 偏移: 576 mod 128 = 64 B → 相邻两行起点相差 64 B (16 个 4B bank)，LDS.64 零冲突!
gather4:   4 × 576 B = 2,304 B, 2,304 mod 128 = 0 → 满足 tma_gather4 128 B 硬对齐!

[V41_FP4] 物理 KV 每行 288 B → SMEM 行步长 RAW_TOKEN_SMEM_STRIDE = 288 B (零 padding!)
字节偏移: 0                         256       288
         ┌─────────────────────────┬──────────┐
row r    │ 512 × fp4_e2m1 (256 B)  │ 32×e4m3  │
         └─────────────────────────┴──────────┘
bank 偏移: 288 / 4 mod 16 = 8 (288 mod 64 = 32 B) → 连续 4 行落入 4 个不同 bank quarter，LDS.32 零冲突!
gather4:   4 × 288 B = 1,152 B, 1,152 mod 128 = 0 → 满足 tma_gather4 128 B 硬对齐!

dequant 写回目标 (SW128 K-major BF16 atom, 8 行 × 128 B):
  每个 Warpgroup 128 线程 = 16 groups × 8 lanes/row; 每步覆盖 8×8 = 64 elems (128 B)
  dst_offset = (group_idx / 8) * (8 * 128) + row_in_atom * 128 + (idx_in_group ^ row_in_atom) * 16
  → 单条 st.weak.shared::cta.b128 (STS.128) 写回，直接对齐 UMMA Layout_K_SW128_Atom!
```

#### (3) Blackwell SM100 Tensor Memory（TMEM 512 列 × 128 行）精确切分图

严格依据 [`head64/config.h#L78-L85`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L78-L85) 与 [`core_attn/config.h#L231-L249`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L231-L249) `[A]`：

```text
列号:    0                        256            384 400       448 464   480  512
         ├──────── 256 cols ──────┼─── 128 cols ─┼───┴─────────┴───┴─────┴────┤
head64   │   O (fp32, 64×512)     │ Q (bf16×2,   │空 │  P (fp32)   │   空闲   │
Decode   │   [0..256)             │ dual-rail)   │16 │  [400..464) │   48     │
(1-CTA)  │                        │ [256..384)   │   │  64 cols    │          │
         ├────────────────────────┼──────────────┼───┴───────┬─────┴──────────┤
fused    │   O (fp32, 64×512)     │ Q (bf16×2)   │ P_0 (64)  │   P_1 (64)     │
1-CTA    │   [0..256)             │ [256..384)   │ [384..448)│   [448..512)   │ ← 双缓冲免 tP_empty!
(B=64)   ├────────────────────────┼──────────────┼───────────┴─────────┬──────┤
fused    │   O (fp32, 64×512)     │ Q (bf16×2)   │ P_0 (96 cols, 单缓冲)│ 空闲 │
2-CTA    │   [0..256)             │ [256..384)   │ [384..480)          │ 32   │ ← 需 bar_tP_empty
(B=96)   └────────────────────────┴──────────────┴─────────────────────┴──────┘
  注: lane 0..63 存 rail 0 (偶 64-dim chunk: 0|2|4|6)，lane 64..127 存 rail 1 (奇 chunk: 1|3|5|7)
      每列为 32-bit 单元，故 Q 的 512 维 bf16 经 dual-rail 打包为 64×512/256 = 128 列。
```

---

## 8. 性能数据与瓶颈分析

### 8.1 官方基准性能汇总

以下数据均直接引自仓库 [`README.md#L13-L79`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md#L13-L79) `[B]`：

| 算子 | 硬件 / 软件环境 | 实测吞吐上限 | 备注 |
| :--- | :--- | :--- | :--- |
| `fused_norm_rope_attn_rope_cast` Prefill (Sparse) | B200, CUDA 13.3 | **up to 1460 TFlops** | 含 Q-Norm(V4)/Q-RoPE/O-RoPE/FP8 Cast 融合 |
| `fused_norm_rope_attn_rope_cast` Decode (Sparse) | B200, CUDA 13.3 | **up to 950 TFlops** | 2026.09.30 版较初版再提速 10%–15% |
| `flash_mla_sparse_fwd` Prefill (Sparse) | B200, CUDA 13.3 | **up to 1350 TFlops** | 官方建议优先使用融合核 |
| `flash_mla_with_kvcache` Decode (Sparse) | B200, CUDA 13.3 | **up to 1024 TFlops** | 官方建议优先使用融合核 |
| `flash_attn_varlen_func` Dense MHA Fwd / Bwd | B200 | **1460 / 1000 TFlops** | NVIDIA 贡献 CUTLASS FMHA |
| Ascend 950 Sparse Prefill / Decode（2026.11.26 更新） | Ascend 950DT | **425 TFlops (98.5%) / 372 TFlops (86.1%)** | 初版 2026.09.30 为 410 / 360 TFlops |
| Ascend 950 Fused Kernel Prefill / Decode | Ascend 950DT | **406 / 350 TFlops** | 无需权重预排列 |
| 历史 Hopper Sparse Prefill / Decode（已移除） | H800 SXM5 | **640 / 410 TFlops** | DeepSeek-V3.2 时代数据 |
| 历史 Hopper Dense MLA（已移除） | H800 SXM5 | **up to 660 TFlops** | 2025.04.22 Seesaw 版 |

> **未公开细分数据标注 `[U]`**：当前仓库 README 仅给出了各算子峰值 TFlops，未提供不同 `(batch, topk, s_q, FP8 vs FP4 混合比例)` 组合下的逐点延迟曲线、SM100a vs SM103a 的具体百分比增益对比，以及不同 CUDA 小版本（13.1 回退路径 vs 13.2+ 原生 `cvt.rn.bf16x2`）的定量性能落差表 `[U]`。

### 8.2 关键硬件瓶颈与针对性优化解剖

1. **指令缓存（I-Cache）压力（Decode 独有瓶颈）**：
   - 源码 [`core_attn/config.h#L164-L169`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L164-L169) 记录了极其珍贵的一手 profiling 证据：**在 h128 Q-Norm 解码融合核中，若展开每个 job 仅运行一次的 O Epilogue 与 Q-Norm 平方和代码，I-Cache 命中率仅 82.7%；改为循环折叠并从 TMEM 回读（`COMPACT_PER_JOB_CODE = IS_DECODE`）后，命中率跃升至 89.6%** `[A]`！
2. **Gather4 元数据发射成为主路径瓶颈（2-CTA Decode）**：
   - 若每个块只有单个 raw barrier，块 `k+1` 的坐标与 `tma_gather4` 必须等块 `k` 完全抵达才能启动。`core_attn/config.h#L223-L227` 引入 `NUM_RAW_BARS = 2` 交替双屏障，使 Warp 11（Gather Front）在反量化 WG1 释放 `k-1` 后即可提前发射 `k+1`，把传输发起时间彻底隐藏 `[A]`。
3. **跨 CTA / 跨 Kernel 尾效应**：
   - Prefill 与 Fused 核采用硬件 CLC 动态负载均衡消除 wave quantization；Decode 在 `topk + extra_topk > 640` 时用单 Warp 贪心 `get_mla_metadata_kernel` 将长请求切分到多 SM，配合 PDL Combine 重叠最后阶段写回 `[A]`。
4. **融合核在 Decode 的限制**：
   - 由于 `fused_norm_rope_attn_rope_cast.decode` 的 Epilogue 直接把结果按 per-32 FP8 + UE8M0 量化落盘，**无法跨分片做 FP32 加权归约，因此不支持 Split-KV 且固定 `batch_size = 1`**（[`core_attn/config.h#L58,L66`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L58)）`[A]`；大 batch 或超长 `topk` 仍需根据调度策略在非融合 Split-KV 路径与融合单核路径之间权衡 `[C]`。

---

## 9. 关键结论与模块关系

1. **架构范式彻底代际切换**：当前 FlashMLA (`98cea9223f94`) 已完全告别 Hopper SM90（`WGMMA` + 寄存器驻留 $O$ + 656 B 混合精度格式），全面围绕 Blackwell **SM100/SM103 (`TMEM` + `tcgen05` UMMA + `tma_gather4` + `CLC`)** 重构，并同步提供 Ascend 950 NPU 后端 `[A]`。
2. **格式解耦与双缓存共生**：SWA 缓存固定 `V41` FP8（528 B/token），压缩主 KV 可选 `V41_FP4` FP4（288 B/token，仅限 `extra_k_cache`）；反量化器 `KVBlockDequantizer` 通过编译期双循环与原生 `cvt.rn.bf16x2.*` 把两种格式统一收敛到同一套 SW128 BF16 Tensor Core 流水线 `[A]`。
3. **计算-访存-量化极致融合**：`fused_norm_rope_attn_rope_cast` 以离线权重预排列（`permute_q_b_proj` / `permute_wv_proj`）为代价，将 Q-Norm/Q-RoPE/Attention/O-RoPE/FP8 Cast 融为一核，使 `B200` 稀疏 prefill 触及 **1460 TFlops**、decode 达到 **950 TFlops** `[B]`。
4. **上下游协作边界清晰**：
   - 上游：`DeepInfer` 的 `MQA` Indexer（`FP4_INDEX_KV_FORMAT`, 68 B）+ `DeepGEMM` + `DeepSelect` 生成稀疏 `indices`；`q_b_proj` 经预排列后输出直连 FlashMLA `[A]`。
   - 下游：`out_fp8` / `out_sf` 经 `deep_gemm.fp8_einsum` 完成 `Wv` 分组投影（后续与 [DeepGEMM] 深度配合），并回到 `V4Attention` 的 `out_proj` `[A]`。
   - 兄弟库定位：FlashMLA 解决注意力层算力/显存墙；MoE 与通信重叠、推测解码草稿注意力复用等协同问题请结合第 03 章、第 05 章阅读。

---

## 10. 线上排障、性能剖析与源码精读路线（Debug, Profiling & Reading Playbook）

### 10.1 四个高频生产排障场景

| 故障现象 / 告警 | 根因定位（源码依据） | 排查手段与修复动作 |
| :--- | :--- | :--- |
| **1. 构建失败：`Register spilling detected. Build failed!`** | [`setup.py#L161-L185`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/setup.py#L161-L185) 的 `check_kernel_reg_spill_in_artifact` 仅豁免 `_ZN7cutlass*`，自研核出现任意栈帧溢出即中断构建；常见诱因是 (a) 将 `scales_row` 等小数组用运行期下标索引导致落入 local memory，(b) 把公共调度逻辑放到 warpgroup `switch` 之外延长 live range（`head64/kernel.cuh#L98`），(c) 非对称 `warpgroup_reg_alloc` 预算失衡 `[A]`。 | 用 `cuobjdump --dump-resource-usage` 或编译日志定位具体模板实例与 `STACK`/`LOCAL` 字节数；确保数组使用 `alignas(16)` + 编译期常量偏移（参考 `dequant_utils.cuh#L78,L92`），核对 `WG*_REGS` 守恒 `4 × 128`；仅可在本地诊断时临时设置 `FLASH_MLA_SKIP_REG_SPILL_CHECK=1`，**禁止带 spill 上线**。 |
| **2. 运行期 `CUDA error: misaligned address`（`tma_gather4`）** | [`core_attn/config.h#L150-L155`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L150-L155) 实测记录：尽管 PTX ISA 宣称 `16 B` 对齐即可，**Blackwell 硬件对 `tma_gather4` 目标 SMEM 地址实际强制要求 `128 B` 对齐**（仅 64 B 对齐会直接抛 misaligned address）`[A]`。 | 使用 `compute-sanitizer --tool memcheck` 捕获故障指令地址；检查新 KV 格式的 `static_assert(4 * RAW_TOKEN_SMEM_STRIDE % 128 == 0)`（`head64/config.h#L60`）以及 `RAW_KV_GROUP_BYTES` 是否向上圆整到 `128u` 倍数，且 `raw_quant` 缓冲区保持 `alignas(128)`。 |
| **3. Decode 吞吐莫名偏低、I-Cache 命中率跌至 ~82%** | 在 `h128` Q-Norm 融合解码核中，若将每个 job 只跑一次的 O Epilogue 与 Q-Norm 平方和展开，指令体积几乎塞满 L1I，命中率从 **89.6% 跌至 82.7%**（[`core_attn/config.h#L164-L169`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L164-L169)）`[A]`。 | 用 Nsight Compute (`ncu`) 采集 `L1/I-Cache` 命中率及 `smsp__warps_issue_stalled_no_instruction`；确认 Decode 模板实例开启 `COMPACT_PER_JOB_CODE = IS_DECODE`（循环折叠 + 中间和回读 TMEM），仅在代码体积可控的 Prefill 实例保留展开路径。 |
| **4. 启用 PDL 后偶发精度毛刺 / 读到脏 `o_accum`** | [`combine.cu#L88,L97`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/combine/combine.cu#L88) 明确警示：**`__ldg`（只读缓存路径）与 PDL 不兼容**；若在 `cudaGridDependencySynchronize()` 之后误用 `__ldg` 或在 Decode 主核本身启用 PDL launch attribute（`head64/kernel.cuh#L734` 备注编译器 bug），可能提前读到主核写入前的陈旧 `o_accum` `[A]`。 | 检查 Combine 核内是否使用普通 `*(float4*)` 指针而非 `__ldg` 加载 `o_accum`；确认主核只调用 `cudaTriggerProgrammaticLaunchCompletion()` 而不设 PDL launch attr；同时排查是否跨步复用了过期的 `FlashMLASchedMeta`（`topk_length` 变更不报错但会漏算，`flash_mla_interface.py#L88-L93`）。 |

### 10.2 3 阶段源码精读路线

1. **阶段 1 · 调用链与格式契约（约 1 小时）**：依次通读 `flash_mla/__init__.py` → `csrc/api/api.cpp` → `csrc/cuda_kernels/kv_cache_format.h` → `csrc/api/sparse_decode.cpp`（重点看 `detect_kv_cache_format_for_headdim_512`、`is_valid_kv_format_pair` 与 `enable_split_kv` 门控），并对照 `tests/quant.py` 复算一次 FP8 `528 B` 与 FP4 `288 B` 编码。
2. **阶段 2 · SM100 Decode 核心流水线（约 3 小时）**：先读 `sm100/helpers.h` 与 `sm100/dequant_utils.cuh`（对照 §7.3 的 bank-free 图手推 `dst_offset` XOR 映射），再读 `decode/sparse/head64/config.h`（核对 SMEM union 与 TMEM 切分），最后精读 `decode/sparse/head64/kernel.cuh` 的三个 warpgroup 分支及 `bar_*` 配对关系。
3. **阶段 3 · 进阶融合、调度与跨平台（约 4 小时）**：读 `smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu` 与 `combine/combine.cu`（理解贪心 Split-KV + PDL），然后攻克 `fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h`（CLC、`NUM_RAW_BARS=2`、`COMPACT_PER_JOB_CODE` 与 2-CTA Cluster 分工）及 `permute_q_b_proj` / `permute_wv_proj`，最后横向浏览 `ascend_kernels/prefill/sparse/` 理解 Ascend 950 映射差异。

---

## 11. 参考文献与跨章索引

### 官方与源码参考文献

1. `[A]` FlashMLA 主仓库（Commit `98cea9223f942d0dac14e19a7151da860207d169`）：https://github.com/deepseek-ai/FlashMLA/tree/98cea9223f942d0dac14e19a7151da860207d169
2. `[A]` DeepInfer 主仓库（Commit `cdd32f0ce5827ccdb817745d961d27c5353ec61e`）：`attention_backend.py`、`v4_modules/attn.py`、`v4_modules/index_attn.py`、`tilelang_ops/cache_common.py`
3. `[B]` FlashMLA README & 官方基准数据：[`README.md`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md)
4. `[B]` 历史 Hopper 架构技术报告（仓库保留）：
   - [`docs/20250422-new-kernel-deep-dive.md`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)（Seesaw 调度与算力/访存平衡推导）
   - [`docs/20250929-hopper-fp8-sparse-deep-dive.md`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250929-hopper-fp8-sparse-deep-dive.md)（旧版 656 B 格式、反量化瓶颈与 DSMEM Crossover）
5. `[B]` Ascend 950 稀疏预填充技术报告：[`docs/20260930-ascend-prefill-deep-dive-zh.md`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20260930-ascend-prefill-deep-dive-zh.md)

### 跨章索引

- 前置架构全景：[第 01 章 DeepSeek 模型架构](./01_DeepSeek模型架构.md)
- 算法与双缓存来源：[第 02 章 CED 与 Attention](./02_CED与Attention.md)（压缩 KV、SWA、MQA Indexer 数学定义）
- MoE 计算协同：[第 03 章 MoE 与专家路由](./03_MoE与专家路由.md)
- 记忆与残差组件：[第 04 章 Engram 与 mHC](./04_Engram与mHC.md)
- 推测解码调用特征：[第 05 章 DSpark 推测解码](./05_DSpark推测解码.md)（`s_q > 1` 验证步与 `DFlashAttention` 复用关系）
- 后续配套算子库：DeepGEMM（承接 `out_fp8` / `out_sf` 的 `fp8_einsum` 与 Indexer 打分）、DeepSelect（生成 `indices`）、DeepEP（EP 通信重叠）（见仓库索引与后续章节）。
