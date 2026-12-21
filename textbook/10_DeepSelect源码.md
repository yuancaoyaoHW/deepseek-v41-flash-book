# 第 10 章：DeepSelect 源码解剖与全栈融合算子生态

> **文档信息与版本锚定**
> - **DeepSelect**: `deepseek-ai/DeepSelect` @ [`e90f113014a2b8ad49082ecc4829c4511b1e9c13`](https://github.com/deepseek-ai/DeepSelect/tree/e90f113014a2b8ad49082ecc4829c4511b1e9c13) (v1.1.0)
> - **DeepGEMM**: `deepseek-ai/DeepGEMM` @ [`09e7d8e7edfb12b84042526bff814844b2c1dbbf`](https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf)
> - **DeepGEMM-Ascend**: `deepseek-ai/DeepGEMM-Ascend` @ [`fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7`](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7)
> - **DeepInfer**: `deepseek-ai/DeepInfer` @ [`cdd32f0ce5827ccdb817745d961d27c5353ec61e`](https://github.com/deepseek-ai/DeepInfer/tree/cdd32f0ce5827ccdb817745d961d27c5353ec61e)
> - **FlashMLA**: `deepseek-ai/FlashMLA` @ [`98cea9223f942d0dac14e19a7151da860207d169`](https://github.com/deepseek-ai/FlashMLA/tree/98cea9223f942d0dac14e19a7151da860207d169)
> - **DeepEP**: `deepseek-ai/DeepEP` @ [`009ee50ae7f076c2e73a15318a4429a442971c5f`](https://github.com/deepseek-ai/DeepEP/tree/009ee50ae7f076c2e73a15318a4429a442971c5f)
> - **TileKernels**: `deepseek-ai/TileKernels` @ [`370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18`](https://github.com/deepseek-ai/TileKernels/tree/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18)
> - **DeepJIT**: `deepseek-ai/DeepJIT` @ [`735b46b40a03af9acc0f778214d56df3e47256e5`](https://github.com/deepseek-ai/DeepJIT/tree/735b46b40a03af9acc0f778214d56df3e47256e5)
>
> **证据分级说明**：`[A]` 仓库源码直接证实（附精确永久链接与行号）；`[B]` 官方 README/技术文档明确记载；`[C]` 基于已证实代码常量的严格数学推导或工程分析；`[D]` 特定平台/条件分支/实验特性；`[U]` 仓库未以文本公开或尚未实现的内容（如仅以 PNG 图表发布的基准数值、未启用的参数）。

---

## 1. 本章技术目标

在 DeepSeek-V4.1-Flash 的长上下文稀疏推理与高吞吐解码流水线中，Top-K 选择虽不执行任何浮点乘加（FLOP），却在两个关键路径上直接受限于显存带宽与指令发射吞吐：

1. **DSA / CSA2 Lightning Indexer 路径**：在超长上下文（$10^5 \sim 10^6$ 级压缩 KV 槽位）上，为每个 Query 从 `bfloat16` 的 `relu(q @ k) * weights` 打分矩阵中选出 `topk_blocks`（候选块粗筛）与 `topk_tokens`（精筛，典型如 `512`），并要求输出按索引升序（`sorted_index=True`）且无需返回分数（`return_value=False`）`[A]`。
2. **Sampler 与 DSpark 推测解码路径**：在词表维度（如 `vocab_size ≈ 129280`）的 `float32` logits 上执行小 $k$ 筛选（`force_topk` 或日志导出 `max_top_logprobs`），支持按值降序输出（`sorted=True`）`[A]`。

读完本章后，读者将掌握：

- **第一主线（`DeepSelect` 完整源码解剖）**：看清 `DeepSelect` 并非传统全数组 Radix Select 或 Bitonic Sort，而是**随机块顺序阈值筛选 + Shared Memory 定期压缩（Scan → Filter → Compact）**的双阶段算法 `[A][B]`；掌握其 `distort` 位保序映射、FP32 非规格化加法模拟整数加法、`bf16x2` PTX 位掩码打包、`red.shared.add.u32` + sink 槽直方图、16-CTA Threadblock Cluster 跨 SM 归约以及 `sorted_index` 窗口偏移重排等底层技巧 `[A]`。
- **第二主线（Mega-\* 与融合算子生态定位）**：厘清 `Mega-mHC`、`Mega-Gate`、`Mega-MoE`、`v41f_wv_o_proj`、`v41f_qkv_lora`、`kv_quant`/`quant` 与 `fused_sample` 的真实源码仓库、平台差异与协同边界 `[A]`，区分哪些算子已全量开源 `[A]`、哪些仅在特定硬件或实验命名空间下启用 `[D]`。
- **全栈视图**：通过一张贯通**模型模块 → 数学运算 → 算子 API → Kernel 实现 → GPU/NPU 硬件执行单元**的五层依赖图，建立从 PyTorch 层到 SM/AICore 的端到端工程认知。

### 1.1 Infra 工程师 60 秒速查卡（Architecture Cheat Sheet）

| 维度 | 核心事实（源码锚定 @ `e90f1130`） |
| :--- | :--- |
| **算法范式** | **单遍 TMA 流式读取 + 随机块序阈值筛选 + SMEM 定期 Radix-Select 压缩**（Scan → Filter → Compact），期望片上工作量 $O\!\left(k \log\frac{N}{k}\right)$ `[A][B]` |
| **关键窗口常量** | `init_window = 32 KiB`（`NUM_ELEMS_IN_INIT_WINDOW = 32768 / sizeof(ValueT)`）：`bf16` 为 **16,384 elems (32 segs)**，`fp32` 为 **8,192 elems (16 segs)**；其中末尾 `NUM_TAIL_ELEMS = 4096`（8 segs）固定原序先扫，其余段按仿射模置换遍历 `[A]`（注：单段粒度 `NUM_ELEMS_PER_SEG = 512`） |
| **数值/指令铁律** | 编译期强制 **`--ftz=false`**（`setup.py#L158`），利用 FP32 非规格化加法模拟无进位整数加法（`add.f32 %0, %0, 0f00000008`），因此 CUDA 限制 `MAX_VOCAB_SIZE = 1u << 23` `[A]` |
| **编译期护栏** | **`SpillCheckBuildExtension`**（`setup.py#L178-L191`）：构建后反汇编扫描栈帧，超过 `STACK_BASELINE = 8` 字节直接 fail（逃生阀环境变量 `DEEP_SELECT_DISABLE_REG_SPILL_CHECK`）；默认仅编译 `sm_100a` / `sm_103a`（需 NVCC 12.9+） `[A]` |
| **`v3_cluster` 触发条件** | CUDA `bf16` 且 **`batch_size <= 6 && vocab_size >= 512K && topk <= 1024`**（`csrc/api.cpp#L157`）→ 启动 `CLUSTER_SIZE = 16`（`256t`, `occ1`, `B = 4096`, `TMA = 16`），以 `gather_val_bar` / `gather_bar` 双屏障重叠跨 SM 传输与 CTA0 pivot 搜索 `[A]` |
| **主瓶颈象限** | **Memory-Bandwidth Bound（主）+ ALU/INT Issue Bound（次）**：零 FLOP 算子，理论上限受 HBM3e 带宽支配，现实吞吐常被整数比较/位操作/直方图原子冲突拉低；`return_value=False` 省约 10% `[A][B]` |
| **Top-3 锁定 SHA 源码永久链接** | 1. [`common_parts.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh)（核心 Scan/Filter/Reconstruct/Epilogue）<br/>2. [`csrc/api.cpp`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/api.cpp)（对齐校验与分档 Dispatch）<br/>3. [`v3_cluster/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh)（16-CTA DSMEM 跨 SM 归约） |

---

## 2. 架构图与文字解读

### 2.1 `DeepSelect` 接口与 Dispatch 调用链

`DeepSelect` 对外暴露极简的 Python 接口 `deep_select.topk`，在导入期探测 `/dev/davinci_manager` 自动切换 CUDA 后端（`deep_select_cuda`）或昇腾 NPU 后端（`deep_select_npu`），随后经 `csrc/api.cpp` 根据 `dtype`、`batch_size`、`vocab_size`、`topk`、`num_waves` 分发至预生成的模板实例化核函数 `[A]`。

```mermaid
flowchart TD
    subgraph Callers["DeepInfer 调用方"]
        IA_CAND["index_attn.py: _topk_candidate_block<br/>(bf16, return_value=False, sorted_index=True)"]
        IA_TOK["index_attn.py: _topk_prefill / _topk_decode<br/>(bf16, return_value=False, sorted_index=True)"]
        SU["sampler_utils.py: process_sampling /<br/>prepare_top_info / _compute_prompt_logprobs_chunk<br/>(fp32, force_topk / max_top_logprobs)"]
        DF["dflash.py: sample_drafts<br/>(fp32, force_topk, output_idx 预分配)"]
    end

    subgraph PyLayer["Python 封装层 (deep_select/interface.py)"]
        API_PY["topk(...)<br/>1. 探测 _IS_ASCEND<br/>2. 32B 对齐分配 output_val / output_idx<br/>3. 校验 begin is None & hint is None"]
    end

    subgraph CppDispatch["C++ 分发层 (csrc/api.cpp)"]
        CHECK["参数/设备/Shape/Stride 对齐校验<br/>CUDA 输入行对齐 1024B / 输出 32B<br/>Ascend 输入输出均对齐 32B"]
        SW_PLAT{"平台分支"}
        SW_BF16{"CUDA bf16 路由<br/>batch<=6 & vocab>=512K<br/>& topk<=1024 ?"}
        SW_WAVE{"num_waves == 1 ?"}
        SW_FP32{"CUDA fp32 topk 分档"}
    end

    subgraph Kernels["CUDA / Ascend Kernel 层"]
        K_CLUS["v3_cluster::TopkSelectKernelBF16Cluster<br/>(CLUSTER_SIZE=16, 256t, occ1, B=4096, TMA=16)"]
        K_NORM1["v3::TopkSelectKernelBF16Normal<br/>(512t, occ1, B=8192, B2=4096, TMA=5)"]
        K_NORM2["v3::TopkSelectKernelBF16Normal<br/>(256t, occ2, B=4096, B2=4096, TMA=4/3)"]
        K_NORM4K["v3::TopkSelectKernelBF16Normal<br/>(max_topk=4096, 512t, occ1, B=8192, TMA=3)"]
        K_FP32S["v3_fp32::TopkSelectKernelFP32<br/>(topk<=128: max=256, 256t, occ2, B=4096)"]
        K_FP32M["v3_fp32::TopkSelectKernelFP32<br/>(topk<=1024: 512t, occ1, B=8192, RT=4096, TMA=3)"]
        K_FP32L["v3_fp32::TopkSelectKernelFP32<br/>(topk>1024: max=4096, 256t, occ1, B=4096, TMA=3)"]
        K_ASC["ascend_kernels/{bf16,fp32}<br/>(AscendC SIMD, vocab < 2M)"]
    end

    IA_CAND --> API_PY
    IA_TOK --> API_PY
    SU --> API_PY
    DF --> API_PY
    API_PY --> CHECK --> SW_PLAT
    SW_PLAT -->|"CUDA bf16"| SW_BF16
    SW_PLAT -->|"CUDA fp32"| SW_FP32
    SW_PLAT -->|"Ascend"| K_ASC
    SW_BF16 -->|"Yes"| K_CLUS
    SW_BF16 -->|"No"| SW_WAVE
    SW_WAVE -->|"num_waves==1 (topk<=1024)"| K_NORM1
    SW_WAVE -->|"num_waves>1 (topk<=1024)"| K_NORM2
    SW_WAVE -->|"topk in (1024,4096]"| K_NORM4K
    SW_FP32 -->|"<=128"| K_FP32S
    SW_FP32 -->|"129..1024"| K_FP32M
    SW_FP32 -->|"1025..4096"| K_FP32L
```

**解读要点**：
- `DeepInfer` 中 `index_attn.py` 同时在两级粗细筛选中复用同一个 `deep_select.interface.topk`：先对 `candidate_block_max` 输出的块级分数 `block_scores` 调用 `_topk_candidate_block` 选出候选块，再对 `fp8_fp4_sparse_mqa_logits` / `fp8_fp4_paged_sparse_mqa_logits` 输出的紧凑 token 分数调用 `topk` 选出最终 `topk_tokens`（如 512）`[A]`。
- 当 `batch_size <= 6` 且 `vocab_size >= 512K`、`topk <= 1024`（典型小 batch 超长上下文 decode）时，单 row 占 1 个 CTA 会严重浪费 SM，因此调度至 16-CTA Cluster 核函数 `v3_cluster` `[A]`。

### 2.2 `v3_cluster` 16-CTA 跨 SM 归约架构

```mermaid
flowchart LR
    subgraph Row["单条超长 BF16 序列 (vocab >= 512K)"]
        TAIL["Tail 尾部 (<=4096 elems)<br/>按原序访问"]
        P0["Perm 切片 0"]
        P1["Perm 切片 1"]
        PN["Perm 切片 15"]
    end

    subgraph Cluster["Threadblock Cluster (dim3(16, 1, 1))"]
        CTA0["CTA 0 (Leader)<br/>执行 scan_segs (Tail + Perm 切片 0)"]
        CTA1["CTA 1<br/>执行 scan_segs (Perm 切片 1)"]
        CTAN["CTA 15<br/>执行 scan_segs (Perm 切片 15)"]
        BAR["cluster_barrier (acquire/release)"]
        VAL["1) 先通过 st.async 写入 values + nan_seen<br/>-> CTA0.incoming_topk_pairs (触发 gather_val_bar)"]
        PAIR["2) 再写入 (val, idx) 64b pairs<br/>-> CTA0.tma_load_buf (触发 gather_bar)"]
        PIVOT["CTA0 在等待 gather_bar 期间<br/>提前基于 values 构建直方图并计算 pivot"]
        EPI["CTA0 筛选 Top-K 并执行 Epilogue<br/>(可选 sorted_index 窗口重排)"]
    end

    TAIL --> CTA0
    P0 --> CTA0
    P1 --> CTA1
    PN --> CTAN
    CTA0 --> BAR
    CTA1 --> BAR
    CTAN --> BAR
    BAR --> VAL --> PIVOT
    BAR --> PAIR --> EPI
    PIVOT --> EPI
```

**核心巧思**：CTA 0~15 先通过 `st.async.weak.shared::cluster.mbarrier::complete_tx::bytes` 发送**纯 16-bit 数值**与 NaN 标志（`gather_val_bar`），再发送完整的 64-bit `(value, index)` 对（`gather_bar`）。CTA0 一旦收到 `gather_val_bar`，立即开始 2-pass Radix Select 求 `pivot`，将 pivot 搜索延迟与跨 SM `(value, index)` 传输完全重叠 `[A]`（详见 `v3_cluster/topk_select.cuh#L159-L255`）。

### 2.3 五层全栈完整算子依赖图（核心交付）

下图贯通 DeepSeek-V4.1-Flash 推理引擎的五个抽象层级：**模型模块 → 数学运算 → 算子 API → Kernel 实现（仓库+文件）→ GPU/NPU 硬件执行单元**，涵盖 `FlashMLA`、`DeepGEMM`、`DeepEP`、`DeepSelect`、`TileKernels`、`DeepInfer/tilelang_ops` 与 `DeepJIT` 七大基础设施 `[A]`。

```mermaid
flowchart LR
    subgraph L1["第 1 层: 模型模块"]
        M_HC["mHC 残差与层间规范化<br/>(hc.py)"]
        M_QKV["Attention QKV LoRA 投影<br/>(attn.py / v41f_projections.py)"]
        M_IDX["Lightning Indexer<br/>(index_attn.py)"]
        M_MLA["Sparse MLA / CED Attention<br/>(attn.py / flash_mla)"]
        M_WVO["Attention WV + O 投影<br/>(attn.py / v41f_projections.py)"]
        M_MOE["MoE 路由 / 分发 / 专家 FFN<br/>(mlp.py)"]
        M_ENG["Engram 查表与门控<br/>(engram)"]
        M_SAMP["LM Head / Sampling / DSpark<br/>(sampler_utils.py / dflash.py)"]
    end

    subgraph L2["第 2 层: 数学运算"]
        OP_HC["Post 残差融合 + Sinkhorn-Knopp<br/>+ Pre Mix + RMSNorm (+FP8 Cast)"]
        OP_QKV["FP8 QKV GEMM + RMSNorm + RoPE<br/>+ Q_B GEMM + KV 量化写入"]
        OP_MQA["FP4/FP8 ReLU(Q@K)*W<br/>+ Block Max + Top-K 选择"]
        OP_ATTN["Sparse Paged Attention<br/>(O = softmax(QK^T)V)"]
        OP_WVO["Grouped WV GEMM (8x1024)<br/>+ FP8 Cast + O_proj GEMM"]
        OP_GATE["BF16 Router GEMM + Sigmoid/Softmax<br/>+ Bias + Group Top-K + EPLB 映射"]
        OP_MOE["EP Dispatch + Grouped FP8/FP4 FFN<br/>+ SwiGLU + EP Combine"]
        OP_SAMP["Top-K Logits 筛选 + Temp/Top-P/Top-K<br/>+ Fixed-Point CDF / 拒绝采样"]
    end

    subgraph L3["第 3 层: 算子 API"]
        A_MHC["deep_gemm.mega_mhc"]
        A_QKV["deep_gemm.experimental.v41f_qkv_lora<br/>tilelang_ops.fused_norm_rope_cast_store_kvcache"]
        A_MQA["deep_gemm.fp8_fp4_[paged_][sparse_]mqa_logits<br/>tilelang_ops.candidate_block_max"]
        A_DS["deep_select.interface.topk"]
        A_MLA["flash_mla_sparse_fwd /<br/>flash_mla_with_kvcache"]
        A_WVO["deep_gemm.experimental.v41f_wv_o_proj"]
        A_GATE["deep_gemm.bf16_mega_gate"]
        A_MMOE["deep_gemm.fp8_fp4_mega_moe /<br/>deep_ep.Buffer (dispatch/combine)"]
        A_ENG["tile_kernels.engram /<br/>deep_ep engram comm"]
        A_SAMP["tilelang_ops.fused_sample /<br/>random_sampling"]
        A_JIT["deep_jit::Runtime (编译/缓存/加载)"]
    end

    subgraph L4["第 4 层: Kernel 实现 (仓库 + 文件)"]
        K_MHC["DeepGEMM: sm100_mega_mhc_inference.cuh<br/>DeepGEMM-Ascend: mega_mhc.hpp"]
        K_QKV["DeepGEMM: experimental/sm100_v41f_qkv_lora.cuh<br/>DeepGEMM-Ascend: experimental/v41f_qkv_lora.hpp<br/>DeepInfer: tilelang_ops/{cuda/quant,asc/kv_quant}.py"]
        K_MQA["DeepGEMM: sm100_[sparse_]mqa_logits.cuh<br/>DeepInfer: tilelang_ops/candidate_blocks.py"]
        K_DS["DeepSelect: csrc/cuda_kernels/v3{,_cluster,_fp32}<br/>& csrc/ascend_kernels/{bf16,fp32}"]
        K_MLA["FlashMLA: csrc/cuda_kernels/sm100/<br/>{prefill,decode}/sparse/.../kernel.cuh"]
        K_WVO["DeepGEMM: experimental/sm100_v41f_wv_o_proj.cuh<br/>DeepGEMM-Ascend: experimental/v41f_wv_o_proj.hpp"]
        K_GATE["DeepGEMM: sm100_bf16_mega_gate.cuh<br/>DeepGEMM-Ascend: mega_gate.hpp"]
        K_MMOE["DeepGEMM: sm100_fp8_fp4_mega_moe_inference.cuh<br/>DeepEP: csrc/kernels/ep/{dispatch,combine}.hpp<br/>TileKernels: tile_kernels/{moe,quant,mhc}/"]
        K_ENG["DeepEP: csrc/kernels/engram/engram.hpp<br/>TileKernels: tile_kernels/engram/"]
        K_SAMP["DeepInfer: tilelang_ops/{cuda,asc}/fused_sample.py"]
        K_JIT["DeepJIT: include/deep_jit/...<br/>(NVCC CUBIN / Bisheng + ld.lld)"]
    end

    subgraph L5["第 5 层: GPU (SM100) / NPU (Ascend) 硬件执行单元"]
        H_TC["TC / Tensor Core (tcgen05 MMA)<br/>Ascend AICore Cube (MAD)"]
        H_TMEM["TMEM (Tensor Memory) & TMA 3D<br/>Ascend L1 / L0C / UB / FixPipe"]
        H_ALU["CUDA Core (FP/INT/SFU/PTX dp4a/prmt)<br/>Ascend AIV SIMD (asc_cumulative_histogram)"]
        H_SMEM["SMEM / Cluster DSMEM / mbarrier<br/>(st.async::cluster, red.shared.add)"]
        H_COMM["NVLink / NVSHMEM / IB RDMA<br/>(SymBuffer 零拷贝对称内存)"]
        H_HBM["HBM3e / 显存带宽<br/>(LDG.256 / STG.256 / L2_256B)"]
    end

    M_HC --> OP_HC --> A_MHC --> K_MHC
    M_QKV --> OP_QKV --> A_QKV --> K_QKV
    M_IDX --> OP_MQA --> A_MQA --> K_MQA
    M_IDX --> A_DS --> K_DS
    M_MLA --> OP_ATTN --> A_MLA --> K_MLA
    M_WVO --> OP_WVO --> A_WVO --> K_WVO
    M_MOE --> OP_GATE --> A_GATE --> K_GATE
    M_MOE --> OP_MOE --> A_MMOE --> K_MMOE
    M_ENG --> A_ENG --> K_ENG
    M_SAMP --> A_DS
    M_SAMP --> OP_SAMP --> A_SAMP --> K_SAMP

    K_MHC -.->|"JIT 编译"| A_JIT --> K_JIT
    K_QKV -.-> A_JIT
    K_WVO -.-> A_JIT
    K_GATE -.-> A_JIT
    K_MMOE -.-> A_JIT

    K_MHC --> H_TC & H_TMEM & H_ALU
    K_QKV --> H_TC & H_TMEM & H_HBM
    K_MQA --> H_TC & H_TMEM
    K_DS --> H_SMEM & H_ALU & H_HBM & H_TMEM
    K_MLA --> H_TC & H_TMEM & H_HBM
    K_WVO --> H_TC & H_TMEM & H_SMEM
    K_GATE --> H_TC & H_TMEM & H_ALU
    K_MMOE --> H_TC & H_COMM & H_TMEM
    K_ENG --> H_COMM & H_HBM
    K_SAMP --> H_ALU & H_SMEM & H_HBM
```

---

## 3. 原理解释

### 3.1 为什么不是传统 Radix Select 或 Bitonic Sort？

在 $N = 128\text{K} \sim 1\text{M}$、$k = 512$ 的场景下，传统算法存在明显短板：
- **全数组 Radix Select**（如 `torch.topk` 常用实现）需要对全局内存（HBM）反复扫描多轮（`bf16` 2 轮、`fp32` 4 轮）或维护大量全局直方图与原子冲突 `[C]`；
- **Bitonic Sort / Warp 归并排序**在 $k=512$、大 $N$ 时比较与寄存器交换复杂度过高，难以打满 HBM 带宽 `[C]`。

`DeepSelect` 采用**单遍全局内存流式读取 + 片上阈值筛选 + 定期 Radix-Select 压缩**的混合算法 `[A][B]`：
1. **Scan（扫描）**：将输入序列按 `NUM_ELEMS_PER_SEG = 512` 划分为段（Segment）。除了尾部最后 `NUM_TAIL_ELEMS = 4096` 个元素（8 个段）保持原序首先访问外，其余 `perm` 段通过与输入值无关的仿射伪随机置换遍历 `[A]`（`common_parts.cuh#L313-L348, L456-L459`）。
2. **Filter（筛选）**：维护单调不减的当前第 $k$ 大阈值 $T$（初值 $-\infty$）。每个元素从 HBM 经 TMA 仅读取一次进入 Shared Memory，与 $T$ 比较；仅将 $> T$（或 NaN，利用 `.gtu`）的元素追加至片上缓冲区 `incoming_topk_pairs` `[A]`。
3. **Compact（压缩，`reconstruct`）**：当 `incoming_topk_pairs` 中累积元素达到阈值 `reconstruct_trigger`（或扫描结束）时，在 Shared Memory 中对 `surviving_topk_pairs[survivor_buf_idx] ∪ incoming_topk_pairs` 执行 **8-bit Radix Select**（`bf16` 2 轮，`fp32` 最多 4 轮且支持提前退出），保留新的 Top-K 写入双缓冲的另一侧 `surviving_topk_pairs[survivor_buf_idx ^ 1]`，并同步抬高阈值 $T$ `[A]`。

> **为什么必须打乱段访问顺序？** 若输入严格单调递增（例如注意力分数存在强近邻递增趋势），顺序扫描会导致每个新块几乎所有元素都大于旧阈值，从而每轮都触发 `reconstruct` 退化 `[B][C]`。伪随机置换保证了在任意固定输入下，后续元素超过当前阈值的概率以 $O(1/i)$ 速度快速衰减 `[B]`。

### 3.2 `distort` / `un_distort`：IEEE-754 到无符号整数的保序双射

Radix Select 依赖按位无符号整数顺序提取直方图桶。IEEE-754 浮点数是“符号位 + 偏置指数 + 尾数”的原码表示，直接转无符号整数会破坏大小顺序（负数反序且排在正数之后）。`bit_utils.cuh` 通过 `distort` 解决该问题 `[A]`：
- 若符号位为 `0`（正数）：仅翻转最高位，映射至 `[0x80..., 0xFF...]`；
- 若符号位为 `1`（负数）：翻转全部比特，映射至 `[0x00..., 0x7F...]`。

对于 `bf16x2` 打包数据，`distort_x2` 使用 `prmt.b32` + `or.b32` + `xor.b32` 三条 PTX 指令同时变换两个 `bfloat16` `[A]`；对于 `fp32`，`distort` 使用 `shr.s32` + `lop3.b32 (lut=0x1e)` 仅需两条指令 `[A]`。更进一步，在第 2..4 轮直方图细化中，由于落入同一个 pivot 桶的所有元素必然同号，无需再次完整 `distort`，只需根据 `pivot_negative` 异或一个常量字节掩码 `0xFF` 或 `0x00` `[A]`（`common_parts.cuh#L938-L942`、`v3_fp32/topk_select.cuh#L152-L158`）。

### 3.3 用 FP32 非规格化加法模拟整数加法

在 `DeepSelect` 热点循环中，比较与位运算指令极其密集，会与整数 `IADD3` 抢占同一执行管道资源；即便改用 `IMAD`，吞吐也只有 FP 管道的一半 `[B]`。源码利用 IEEE-754 非规格化数（subnormal，需编译选项 `--ftz=false`，见 `setup.py#L158`）的性质：当 $0 \le x, y \le 2^{22}$ 时，两个非规格化 FP32 的尾数直接相加无进位舍入误差：

$$x + y = \mathrm{float\_as\_uint}(\mathrm{uint\_as\_float}(x) + \mathrm{uint\_as\_float}(y))$$

因此在 `common_parts.cuh#L1044, L1089` 中指针自增 8 字节被写作：
```ptx
add.f32 %0, %0, 0f00000008;
```
而在 `v3_fp32/topk_select.cuh#L69-L72`、`common_parts.cuh#L1303-L1304` 中索引偏移计算同样走 FP 管道 `[A]`。这也解释了为什么 `structs.h#L20-L22` 强制约束 `MAX_VOCAB_SIZE = 1u << 23` `[A]`。

> **为什么 Cluster 变体退回 `add.u32`？** 因为 `USE_CLUSTER_ADDRESSING = true` 时共享内存地址可能涉及 cluster 空间高位比特，超出非规格化表示安全范围，因此 `common_parts.cuh#L1041-L1042, L1086-L1087` 通过模板分支切回 `add.u32 %0, %0, 8;` `[A]`。

### 3.4 `bf16x2` 四元素 nibble `hit_mask` 打包与稀疏遍历

筛选阶段如果扫描两遍（第一遍计数、第二遍写缓冲），CUDA Core 开销会卡住整体带宽 `[B]`。`DeepSelect` 在第一遍比较的同时直接生成一个 32-bit `hit_mask`（第 `j` 个 bit 表示该线程第 `j` 个元素命中阈值），其中 `bf16` 版本用 5 条内联 PTX 一次打包 4 个 `bfloat16` `[A]`（`common_parts.cuh#L1416-L1431`）：
1. `set.gtu.s32.bf16x2`：每 lane 输出 `0xFFFF`（命中或 NaN）或 `0x0000`；
2. `prmt.b32 ind, r0, r1, 0x7531`：抽取 4 个元素各自最高字节拼成一个 `uint32_t`（每字节为 `0xFF` 或 `0x00`）；
3. `dp4a.s32.s32 nib, ind, 0xF8FCFEFF, 0`：利用有符号字节点积，权重为 `{-8, -4, -2, -1}`，与 `0xFF (-1)` 相乘后恰为 `{8, 4, 2, 1}`！一条 `dp4a` 直接把 4 个布尔值压缩为 4-bit nibble；
4. `mad.lo.u32 hit_mask, hit_mask, 16, nib`：左移 4 位并并入 `hit_mask`。

第二阶段只遍历 `hit_mask` 中为 1 的比特：`__ffs(mask) - 1u` 定位最低置位，`mask &= mask - 1u` 清除它，完全跳过未命中元素 `[A]`。并且源码在 warp 前缀和计算**之前**就预先发射了第一个命中元素的 `ld.shared.u16` / `ld.shared.u32`，将共享内存读取延迟隐藏在 `__ballot_sync` 延迟之下 `[A]`。

### 3.5 `red.shared.add.u32` 与 Sink 槽优化

在 `fp32` 4-pass 以及 `bf16` 第 2 pass 的 LSB 直方图中，只有前缀等于 `pivot_prefix` 的元素需要计入对应桶。若用条件分支跳过不匹配元素，PTXAS 无法生成最快的统一原子指令。因此 `common_parts.cuh#L369, L944` 与 `v3_fp32/topk_select.cuh#L171-L179` 为每行直方图额外分配了下标为 `256` 的 **sink 槽**（总槽数 `260` 以保持 16B 对齐），不匹配的元素无分支地被重定向至 `sink` 槽执行 `red.shared.add.u32`，让 PTXAS 得以生成高吞吐的 `ATOMS.INC` 指令 `[A]`。

---

## 4. 数学公式与张量维度演进

### 4.1 期望压缩处理元素数上界推导

沿用 `DeepSelect/docs/DeepSelect-deep-dive.zh.md` `[B]` 的记号，固定输入且各元素互异，随机性仅来自均匀随机块排列 $p$。设输入长度 $N$，块大小 $B$，触发压缩增量 $B_2$，定义：

$$m = \left\lceil \frac{N}{B} \right\rceil, \qquad L = k + B + B_2, \qquad H_m = \sum_{i=1}^{m} \frac{1}{i}$$

记 $\mathcal{B}_i$ 为第 $i$ 个被访问的块，$C_i$ 为处理前的候选集合（$|C_i| < k + B_2$），$A_i$ 为该块中被追加进候选缓冲区的元素个数。

1. **排名上界**：由于此前未进入 $C_i$ 的元素均 $\le T$，因此从 $\mathcal{B}_i$ 新加入的任意元素在前 $i$ 个已访问块 $U_i = \{\mathcal{B}_1, \dots, \mathcal{B}_i\}$ 中的排名至多为 $|C_i| + |\mathcal{B}_i| \le |C_i| + B < L$。
2. **条件期望**：给定集合 $U_i$ 时，$\mathcal{B}_i$ 在 $U_i$ 中均匀分布。记 $T_i$ 为 $U_i$ 中前 $L$ 大元素（不足则全取），则：

$$\mathbb{E}[A_i \mid U_i] \le \frac{1}{i}\sum_{b \in U_i} |b \cap T_i| = \frac{|T_i|}{i} \le \frac{L}{i}$$

3. **总追加数与压缩次数**：由期望线性性得 $\mathbb{E}[A] = \sum_{i=1}^m \mathbb{E}[A_i] \le L H_m$。每次循环内 `reconstruct` 至少淘汰 $B_2$ 个元素，故压缩次数 $R$ 满足 $R B_2 \le A$。
4. **总处理元素数 $W$**：每个追加元素被处理 1 次，每次循环内压缩保留的 $k$ 个 survivor 后续再被处理 1 次，因此 $W = A + kR$，代入得：

$$\mathbb{E}[W] \le \left(1 + \frac{k}{B_2}\right) L H_m = \left(1 + \frac{k}{B_2}\right) (k + B + B_2) \bigl(\ln m + O(1)\bigr)$$

当 $B, B_2 = \Theta(k)$ 时，片上 Radix-Select 的期望总工作量仅为 $O\!\left(k \log\frac{N}{k}\right)$，远低于全量扫描的 $O(N)$ `[B]`。

> **工程上的微调差异 `[A]`**：理论伪代码使用均匀全排列，实际 CUDA 核为了零额外显存与低指令开销，采用仿射模线性同余排列 `((linear_id % perm_len) * (PERM_MUL_PRIME % perm_len) + PERM_ADD_BASE) % perm_len`（常数见 `common_parts.cuh#L347-L348`），并将最后 `4096` 元素作为 `tail` 固定最先扫描。此外，对于长行 `bf16`（`num_main_rounds > 16`），代码将触发压缩阈值降至 `RECONSTRUCT_THRESHOLD / 4`（`common_parts.cuh#L1393`）以尽早收紧初始 pivot、压低主循环追加率。

### 4.2 字节对齐与 Shared Memory 布局公式

- **CUDA 输入行步长对齐**：`INPUT_STRIDE_ALIGNMENT_REQUIREMENT = 1024` 字节（即 `bf16` 为 512 元素倍数，`fp32` 为 256 元素倍数），输出行步长对齐 `OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT = 32` 字节 `[A]`（`structs.h#L17-L18`）。
- **TMA 3D 描述符维度拆分**：因 128B swizzle 对最内层 box dim 的硬件限制，逻辑形状 `[batch_size, vocab_size]` 被拆分为 3D `[NUM_ELEMS_PER_TMA_ROW, ceil(vocab_size / NUM_ELEMS_PER_TMA_ROW), batch_size]`，其中 `NUM_BYTES_PER_TMA_ROW = 128` 字节（`bf16`: 64 元素，`fp32`: 32 元素），`NUM_TMA_ROWS_PER_SEG = 512 / NUM_ELEMS_PER_TMA_ROW` `[A]`（`common_parts.cuh#L395-L437`）。
- **最大 `vocab_size` 上界**：CUDA 为 $2^{23} = 8{,}388{,}608$（受限于 FP32 非规格化整数加法精度上限），Ascend 为 $2 \times 1024 \times 1024 = 2\text{M}$ `[A]`（`structs.h#L20-L22, L42`）。

### 4.3 `DeepInfer` 各调用场景张量维度演进表

| 调用场景 | 调用位置 | 输入张量与 `dtype` | `topk` | `sorted` / `sorted_index` / `return_value` | 输出张量 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DSA 候选块粗筛** | `index_attn.py: _topk_candidate_block` (`#L213-L223`) | `block_scores: [M, aligned_num_blocks]`, `bf16`（1024B 行对齐） | `candidate_topk_blocks` ($\le 4096$, 4 的倍数) | `False` / `True` / `False` | `output_idx: [M, topk_blocks]`, `int32` (`-1` 填充) |
| **DSA Prefill/Decode 精筛** | `index_attn.py: _topk_prefill` (`#L358-L369`), `_topk_decode` (`#L491-L500`) | `p_sum: [chunk_q, max_kv_len 或 candidate_tokens]`, `bf16` | `self.topk_tokens`（典型 `512`） | `False` / `True` / `False` | `topk_index: [chunk_q, topk_tokens]`, `int32` (`-1` 填充，Prefill 可直接带 `output_idx_offset=ks`) |
| **Sampler `force_topk` 预筛** | `sampler_utils.py: process_sampling` (`#L166`), `_compute_prompt_logprobs_chunk` (`#L83`) | `logits: [total_q, vocab_size]`, `fp32` | `force_topk` | `False` / `False` / `True` | `logits: [total_q, force_topk]` (`fp32`), `token_index: [total_q, force_topk]` (`int32`) |
| **Top Logprobs 排序导出** | `sampler_utils.py: prepare_top_info` (`#L41`) | `logprobs: [Q, vocab_or_force_topk]`, `fp32` | `max_top_logprobs`（典型 16/32/64） | `True` / `False` / `True` | `top_logprobs` (`fp32`), `top_token_ids` (`int32`, 按值降序) |
| **DSpark 草稿 Top-K 采样** | `dflash.py: sample_drafts` (`#L327-L333`) | `logits: [req_cnt, vocab_size]`, `fp32` | `self.force_topk` | `False` / `False` / `True` | 原地写入 `next_n_token_logprobs_index[:, step_i]` (`int32`) |

---

## 5. 真实源码定位

### 5.1 `DeepSelect` 目录结构与核心文件

| 路径 | 行数 | 职责说明 | 证据 |
| :--- | ---: | :--- | :--- |
| [`deep_select/interface.py`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/deep_select/interface.py) | 111 | Python 入口、平台探测（`/dev/davinci_manager`）、32B 对齐输出分配 | `[A]` |
| [`csrc/api.cpp`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/api.cpp) | 296 | PyBind11 导出、严格校验与 CUDA/Ascend 分档 Dispatch | `[A]` |
| [`csrc/structs.h`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/structs.h) | 83 | `TopkSelectArgs`、对齐常量与 `MAX_VOCAB_SIZE` 编译期断言 | `[A]` |
| [`csrc/dispatch_utils.h`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/dispatch_utils.h) | 66 | `BOOL_SWITCH` / `INTEGER_TYPE_SWITCH` 模板分发宏 | `[A]` |
| [`csrc/cuda_kernels/config.h`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/config.h) | 27 | `TopkSelectConfig` 12 维编译期超参模板 | `[A]` |
| [`csrc/cuda_kernels/bit_utils.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/bit_utils.cuh) | 90 | `distort` / `distort_x2` / `un_distort` IEEE-754 保序双射 | `[A]` |
| [`csrc/cuda_kernels/utils.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/utils.cuh) | 54 | `shfl.sync.{up,down}.b32` Warp 级前后缀和 | `[A]` |
| [`csrc/cuda_kernels/common_parts.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh) | 1520 | `EpilogueRunner`、`TopkSelectKernelBase`、`TopkSelectKernelBF16Base` 核心实现 | `[A]` |
| [`csrc/cuda_kernels/v3/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3/topk_select.cuh) | 149 | CUDA BF16 常规核（40 个预实例化 `.cu`） | `[A]` |
| [`csrc/cuda_kernels/v3_cluster/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh) | 307 | CUDA BF16 16-CTA Cluster 核（8 个预实例化 `.cu`） | `[A]` |
| [`csrc/cuda_kernels/v3_fp32/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_fp32/topk_select.cuh) | 603 | CUDA FP32 4-pass Radix 核（40 个预实例化 `.cu`） | `[A]` |
| [`csrc/ascend_kernels/bf16/kernel_body.h`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/ascend_kernels/bf16/kernel_body.h) | 962 | AscendC BF16 累计直方图 SIMD 核（仅 `int32` 索引，无 `sorted`） | `[A]` |
| [`csrc/ascend_kernels/fp32/kernel_body.h`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/ascend_kernels/fp32/kernel_body.h) | 1152 | AscendC FP32 4-pass Radix + `MERGE_SORT` 降序核 | `[A]` |
| [`setup.py`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py) | 304 | NVCC 12.9+ `sm_100a`/`sm_103a` 编译、`--ftz=false`、零 spill 编译检查 | `[A]` |

### 5.2 CUDA 分档调度参数表（`csrc/api.cpp#L154-L234`）

| 路径 | 触发条件 | `MAX_TOPK` | `THREADS` | `OCC` | `B` (elems/round) | `B2/RT` | `TMA_DEPTH` | `CLUSTER` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3_cluster` (bf16) | `B<=6 && V>=512K && k<=1024` | 1024 | 256 | 1 | 4096 | 4096 | 16 | 16 |
| `v3` (bf16) | `num_waves == 1 && k<=512` | 512 | 512 | 1 | 8192 | 4096 | 5 | 1 |
| `v3` (bf16) | `num_waves == 1 && k<=1024` | 1024 | 512 | 1 | 8192 | 4096 | 5 | 1 |
| `v3` (bf16) | `num_waves > 1 && k<=512` | 512 | 256 | 2 | 4096 | 4096 | 4 | 1 |
| `v3` (bf16) | `num_waves > 1 && k<=1024` | 1024 | 256 | 2 | 4096 | 4096 | 3 | 1 |
| `v3` (bf16) | `k in (1024, 4096]`（覆盖档） | 4096 | 512 | 1 | 8192 | 4096 | 3 | 1 |
| `v3_fp32` (fp32) | `k<=128` (`sorted_value` 或默认) | 256 | 256 | 2 | 4096 | 768 | 4 | 1 |
| `v3_fp32` (fp32) | `k<=128 && sorted_index` | 256 | 256 | 2 | 4096 | 4096 | 2 | 1 |
| `v3_fp32` (fp32) | `k in (128, 512]` | 512 | 512 | 1 | 8192 | 4096 | 3 | 1 |
| `v3_fp32` (fp32) | `k in (512, 1024]` | 1024 | 512 | 1 | 8192 | 4096 | 3 | 1 |
| `v3_fp32` (fp32) | `k in (1024, 4096]`（覆盖档） | 4096 | 256 | 1 | 4096 | 4096 | 3 | 1 |

> **重要平台与编译说明 `[A][D]`**：`setup.py#L129-L137` 中 `sm_80` 与 `sm_90a` 编译目标目前处于注释状态，默认仅编译 `compute_100a/sm_100a` 与 `compute_103a/sm_103a`（要求 NVCC 12.9+）。这反映 DeepSelect v1.1.0 面向 Blackwell 世代与昇腾 3510 NPU（`ASCEND_NPU_ARCH` 默认 `dav-3510`）深度定制。

### 5.3 Mega-\* 与其他融合算子开源定位与状态矩阵

| 算子名称 | 模型调用点 (`DeepInfer`) | CUDA 实现仓库 / 文件 | Ascend 实现仓库 / 文件 | 开源状态与说明 |
| :--- | :--- | :--- | :--- | :--- |
| **`Mega-mHC`** | `v4_modules/hc.py#L220-L280` (`deep_gemm.mega_mhc`) | `DeepGEMM`: [`sm100_mega_mhc_inference.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh) (666 行) | `DeepGEMM-Ascend`: [`mega_mhc.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_mhc.hpp) (792 行) | **`[A]` 已开源**（双平台），6-WG 持久化拓扑融合 Post+Pre+RMSNorm(+FP8 Cast) |
| **`Mega-Gate`** | `v4_modules/mlp.py#L402` (`deep_gemm.bf16_mega_gate`) | `DeepGEMM`: [`sm100_bf16_mega_gate.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_gate.cuh) (447 行) | `DeepGEMM-Ascend`: [`mega_gate.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_gate.hpp) (433 行) | **`[A]` 已开源**（双平台），融合 Router GEMM + 偏置 + 分组 Top-K + EPLB 物理映射 |
| **`Mega-MoE`** | `v4_modules/mlp.py#L262, L528-L563` (`fp8_fp4_mega_moe` / `bf16_mega_moe`) | `DeepGEMM`: [`sm100_fp8_fp4_mega_moe_inference.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh) (1629 行) + `sm100_bf16_mega_moe_inference.cuh` (1409 行) | `DeepGEMM-Ascend`: [`mega_moe.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_moe.hpp) (1301 行) | **`[A]` 已开源**（双平台），单核融合 EP Dispatch + L1/L2 专家与共享专家 GEMM + Combine (`SymBuffer`) |
| **`v41f_wv_o_proj`** | `v4_modules/attn.py#L215-L216`, `v41f_projections.py#L35-L105` | `DeepGEMM`: [`experimental/sm100_v41f_wv_o_proj.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/experimental/sm100_v41f_wv_o_proj.cuh) (351 行) | `DeepGEMM-Ascend`: [`experimental/v41f_wv_o_proj.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/experimental/v41f_wv_o_proj.hpp) | **`[A]` 已开源 `[D]` 实验接口**（`deep_gemm.experimental`，仅 Decode 且硬编码 V4.1-Flash 形状 `(8, 4096, 1024, 5120)` 及 SM100 偶数 SM / Ascend 32 AI Core） |
| **`v41f_qkv_lora`** | `v41f_projections.py#L53-L86, L108-L120` | `DeepGEMM`: [`experimental/sm100_v41f_qkv_lora.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/experimental/sm100_v41f_qkv_lora.cuh) (585 行) | `DeepGEMM-Ascend`: [`experimental/v41f_qkv_lora.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/experimental/v41f_qkv_lora.hpp) | **`[A]` 已开源 `[D]` 实验接口**（硬编码 `H=5120, q_lora=1280, heads=64, qk=512, rope=64`，融合 QKV/Q_B/Norm/RoPE/KV 写入） |
| **`kv_quant` / `quant`** | `tilelang_ops/{cuda,asc}/fused_transform.py`, `store_kv_cache.py` | `DeepInfer`: [`tilelang_ops/cuda/quant.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/quant.py) (9 行，`ue8m0_exp_scale`) | `DeepInfer`: [`tilelang_ops/asc/kv_quant.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/kv_quant.py) (272 行，寄存器级查表倒数与 FP4/FP8 打包宏) | **`[A]` 已开源**（注意：`kv_quant.py` 仅在 `asc/` 目录，CUDA 侧量化逻辑内联于 `cuda/quant.py`、`fused_transform.py` 与 `store_kv_cache.py`） |
| **`fused_sample`** | `sampler_utils.py#L84, L185`, `dflash.py#L334` | `DeepInfer`: [`tilelang_ops/cuda/fused_sample.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py) (540 行) | `DeepInfer`: [`tilelang_ops/asc/fused_sample.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/fused_sample.py) | **`[A]` 已开源**（TileLang JIT 编写，融合温度缩放/Top-P/Top-K/Log-Softmax/定点数 CDF/拒绝采样） |
| **`begin` / `hint` 参数** | `deep_select/interface.py#L38, L42, L96-L97` | 未实现（断言必须为 `None`） | 未实现 | **`[U]` 仅保留接口签名** |
| **SM80/SM90 `DeepSelect`** | `DeepSelect/setup.py#L130-L132` | 预编译 target 被注释 | — | **`[D]` 默认不编译** |

---

## 6. 逐行中文源码注释与深度解剖

### 6.1 `distort` 与 `distort_x2`（`csrc/cuda_kernels/bit_utils.cuh#L32-L70`）`[A]`

```cpp
template<typename UIntValueT>
__device__ __forceinline__
UIntValueT distort(const UIntValueT &x) {
    static_assert(sizeof(UIntValueT) == 2 || sizeof(UIntValueT) == 4);
    if constexpr (sizeof(UIntValueT) == 2) {
        // bf16: 负数(MSB=1)全翻转 0xFFFF -> 映射至 [0x0000, 0x7FFF]
        //       正数(MSB=0)仅翻符号位 0x8000 -> 映射至 [0x8000, 0xFFFF]
        UIntValueT mask = (x&0x8000) ? 0xFFFF : 0x8000;
        return x ^ mask;
    } else {
        // fp32: shr.s32 算术右移 31 位得 0x00000000(正) 或 0xFFFFFFFF(负)
        //       lop3.b32 lut=0x1e 计算 x ^ (t | 0x80000000)
        uint32_t t, d;
        asm ("shr.s32 %0, %2, 31;\n"
             "lop3.b32 %1, %2, %0, 0x80000000, 0x1e;\n"
             : "=r"(t), "=r"(d)
             : "r"((uint32_t)x));
        return (UIntValueT)d;
    }
}

template<typename UIntValueT>
__device__ __forceinline__
void distort_x2(UIntValueT result[2], const UIntValueT input[2]) {
    if constexpr (sizeof(UIntValueT) == 2) {
        asm volatile (
            "{"
            ".reg .u32 mask;"
            // 0xbb99: 提取 input 字节 1 和字节 3 的符号位扩展结果(prmt 自动做符号扩展)
            //         若原 bf16 为负，对应 16 位变为 0xFFFF；为正则为 0x0000
            "prmt.b32 mask, %1, 0, 0xbb99;"
            "or.b32 mask, mask, 0x80008000;"  // 保证正数的符号位也被翻转
            "xor.b32 %0, mask, %1;"           // 同时完成两个 bf16 的保序映射
            "}"
            : "=r"(*(uint32_t*)(result))
            : "r"(*(uint32_t*)(input))
        );
    } else {
        result[0] = distort(input[0]);
        result[1] = distort(input[1]);
    }
}
```
> **硬件细节**：`prmt.b32` 选择字节索引 `0x9`（字节 1 的最高位符号扩展）和 `0xb`（字节 3 的最高位符号扩展）——一条指令完成了两个符号位提取 + 掩码广播，无任何分支。

### 6.2 `bf16` 主循环：TMA 等待 → 4-elem nibble `hit_mask` → 并行前缀 → 稀疏追加（`common_parts.cuh#L1410-L1488`）`[A]`

```cpp
uint32_t hit_mask = 0;
if (is_warp_active) {
    // 等待当前槽位 TMA 3D 搬运完成（phase 奇偶翻转实现无重置流水线屏障）
    smem.tma_load_full_bar[tma_buf_idx].wait(tma_buf_phase);
    ValueT values[NUM_ELEMS_PER_THREAD_PER_ROUND]; // 固定 16 个 bf16
    // 按 128B swizzle 逆映射加载 2 个 128-bit 向量（共 16 个 bf16）到寄存器
    Base::template load_swizzled_slice<NUM_128b_PER_THREAD_PER_ROUND>(
        values, buf, smem_read_offset, chunk_swizzle_mask);
    CUTE_UNROLL
    for (int32_t j = NUM_ELEMS_PER_THREAD_PER_ROUND - 4; j >= 0; j -= 4) {
        asm volatile (
            "{\n"
            ".reg .b32 r0, r1, ind, nib;\n"
            // .gtu = unordered greater-than: 命中阈值或任一操作数为 NaN 均置 0xFFFF
            // 从而确保所有 NaN 必定流入 incoming 缓冲区并在后续 census 中被精确捕获！
            "set.gtu.s32.bf16x2 r0, %1, %3;\n"
            "set.gtu.s32.bf16x2 r1, %2, %3;\n"
            // 抽取 4 个结果的低/高字节 {r0.b1, r0.b3, r1.b1, r1.b3} -> 0x00 或 0xFF
            "prmt.b32 ind, r0, r1, 0x7531;\n"
            // 有符号字节点积: (-1)*(-1)=1, (-1)*(-2)=2, (-1)*(-4)=4, (-1)*(-8)=8
            "dp4a.s32.s32 nib, ind, 0xF8FCFEFF, 0;\n"
            // 移位拼入 32-bit hit_mask（低位对应小下标元素）
            "mad.lo.u32 %0, %0, 16, nib;\n"
            "}\n"
            : "+r"(hit_mask)
            : "r"(*(const uint32_t*)(values + j)),
              "r"(*(const uint32_t*)(values + j + 2)),
              "r"(threshold_x2_bits)
        );
    }
}
uint32_t num_new_incomers = __popc(hit_mask);                  // 本线程命中数 (0..16)
uint32_t warp_total_hits = __reduce_add_sync(0xFFFFFFFF, num_new_incomers);
if (lane_idx == 0) smem.warp_cnt[warp_idx] = warp_total_hits;
__syncthreads();

// 关键延迟隐藏：在跨 warp 汇总与前缀和之前，先发起首个命中元素的 SMEM 读取
uint32_t first_hit_e = hit_mask != 0 ? __ffs(hit_mask) - 1u : 0u;
uint32_t first_hit_val = 0;
if (is_warp_active && warp_total_hits != 0) {
    asm volatile ("ld.shared.u16 %0, [%1];"
                  : "=r"(first_hit_val)
                  : "r"(elem_addr_base + ((first_hit_e ^ chunk_swizzle_mask) << 1)));
}

// 5 条彼此独立的 __ballot_sync 计算 warp 内排他前缀和，关键路径远短于 5 步依赖的 shfl.up
uint32_t lane_prefix = 0;
CUTE_UNROLL
for (uint32_t k = 0; k < 5; ++k) {
    uint32_t bit = __ballot_sync(0xFFFFFFFF, (num_new_incomers >> k) & 1u)
                 & ((1u << lane_idx) - 1u);
    lane_prefix += (uint32_t)__popc(bit) << k;
}
```
> **对比 `v3_fp32`**：在 `v3_fp32/topk_select.cuh#L515` 中，由于每个线程 16 个元素使用逐元素 `setp.gtu.f32` + `@p or.b32`，lane 前缀使用 `warp_level_exclusive_prefix_sum`（`shfl.sync.up.b32` 5 步迭代）；而 `bf16` 核进一步利用 5 个相互独立的 `__ballot_sync` 压平了关键路径 `[A]`。

#### 6.2.1 位级数据流：`bf16x2` → `set.gtu` → `prmt 0x7531` → `dp4a 0xF8FCFEFF` 生成 4-elem nibble `hit_mask`

下图逐 bit 还原 `common_parts.cuh#L1416-L1431` 中单次迭代（以 4 个 `bf16` 元素 `{e0, e1, e2, e3}` 为例，假设 `e0=命中, e1=未命中, e2=NaN, e3=命中`）的 5 条 PTX 指令变换过程 `[A]`：

```text
输入寄存器 (per thread, values[j..j+3], 与 threshold_x2_bits = {T, T} 比较)
┌─────────────────────────────────┬─────────────────────────────────┐
│ %1 = { e1 (hi16) , e0 (lo16) }  │ %2 = { e3 (hi16) , e2 (lo16) }  │
│        miss        hit (>T)     │        hit (>T)    NaN (hit!)   │
└──────────────┬──────────────────┴──────────────┬──────────────────┘
               │ set.gtu.s32.bf16x2              │ set.gtu.s32.bf16x2
               │ (.gtu: >T 或 NaN 均置 0xFFFF)   │
               ▼                                 ▼
┌──────┬──────┬──────┬──────┐     ┌──────┬──────┬──────┬──────┐
│r0.B3 │r0.B2 │r0.B1 │r0.B0 │     │r1.B3 │r1.B2 │r1.B1 │r1.B0 │
│ 0x00 │ 0x00 │ 0xFF │ 0xFF │     │ 0xFF │ 0xFF │ 0xFF │ 0xFF │
└──┬───┴──────┴──┬───┴──────┘     └──┬───┴──────┴──┬───┴──────┘
   │ idx=3       │ idx=1             │ idx=7       │ idx=5
   └─────────────┴─────────┬─────────┴─────────────┘
                           │ prmt.b32 ind, r0, r1, 0x7531
                           │ 拼接 {r1, r0} 共 8B，按索引 [7,5,3,1] 抽取高字节
                           ▼
        ┌──────────┬──────────┬──────────┬──────────┐
ind =   │  B3(e3)  │  B2(e2)  │  B1(e1)  │  B0(e0)  │   (每字节仅 0xFF=-1 或 0x00=0)
        │  0xFF    │  0xFF    │  0x00    │  0xFF    │
        │  (-1)    │  (-1)    │  ( 0)    │  (-1)    │
        └────┬─────┴────┬─────┴────┬─────┴────┬─────┘
             │ ×        │ ×        │ ×        │ ×
        ┌────┴─────┬────┴─────┬────┴─────┬────┴─────┐
weight= │  0xF8    │  0xFC    │  0xFE    │  0xFF    │   = 0xF8FCFEFF (signed int8)
        │  (-8)    │  (-4)    │  (-2)    │  (-1)    │
        └────┬─────┴────┬─────┴────┬─────┴────┬─────┘
             │ (+8)     │ (+4)     │ ( 0)     │ (+1)   dp4a.s32.s32 nib, ind, 0xF8FCFEFF, 0
             └──────────┴────┬─────┴──────────┘
                             ▼
nib = (-1)*(-8) + (-1)*(-4) + 0*(-2) + (-1)*(-1) = 13 = 0b1101 (4-bit nibble)
                             │
                             │ 循环 j = 12 → 8 → 4 → 0 (倒序!)
                             │ mad.lo.u32 hit_mask, hit_mask, 16, nib  (左移 4 位 + 并入低 nibble)
                             ▼
bit:   31         16 15     12 11      8 7       4 3  2  1  0
      ┌─────────────┬─────────┬─────────┬─────────┬──┬──┬──┬──┐
mask= │ 0000...0000 │e15..e12 │e11..e8  │ e7..e4  │e3│e2│e1│e0│
      │  (16b unused│ nibble3 │ nibble2 │ nibble1 │ 1│ 1│ 0│ 1│
      └─────────────┴─────────┴─────────┴─────────┴──┴──┴──┴──┘
       └─ __popc(mask) = 命中数     └─ __ffs(mask)-1 定位最低置位，mask &= mask-1 稀疏弹出
```

> **精妙之处**：`dp4a` 本是 Tensor/INT8 点积指令，此处将 `0xFF (-1)` 与负数 2 的幂权重 `{-8,-4,-2,-1}` 相乘，**无进位、无分支、1 条指令**同时完成 4 个 lane 的布尔值→bitmask 压缩；且循环按 `j = 12, 8, 4, 0` 倒序执行，使得最终 `e0` 落在 bit 0，`__ffs(hit_mask)-1` 直接对应最小下标元素 `[A]`。

### 6.3 `bf16` `histogram_radix_lsb_for_pivot_msb`（`common_parts.cuh#L934-L967`）`[A]`

```cpp
bool bucket_negative = pivot_hi8 < 0x80;
uint32_t orig_pivot_hi8 = bucket_negative ? 0xFF - pivot_hi8 : pivot_hi8 - 0x80; // 反 distort
uint32_t raw_hi8_x2 = (orig_pivot_hi8 << 16) | orig_pivot_hi8;
uint32_t low_byte_xor = bucket_negative ? 0xFFFFFFFFu : 0u;
uint32_t scratch_bucket_idx_x2 = 0x01000100; // 双路均指向 sink 槽 256
// 内联 PTX：
//   prmt.b32 hi, raw, 0, 0x5341;              // 取出两个原始高字节 -> 0x00hh00hh
//   set.eq.s32.bf16x2 sel, hi, raw_hi8_x2;    // 高字节匹配 pivot 桶的 lane 置 0xFFFF
//   lop3.b32 lo, raw, low_byte_xor, 0x00ff00ff, 0x28; // lo = (raw ^ xor) & 0x00ff00ff
//   lop3.b32 t, sel, lo, 0x01000100, 0xca;    // 匹配则取低字节桶号，否则进 sink 槽 256
//   red.shared.add.u32 [a0], 1; red.shared.add.u32 [a1], 1;
```

### 6.4 `find_pivot_in_histogram`（`common_parts.cuh#L532-L585`）`[A]`

由 warp 0 的 32 条 lane 协作完成 256 桶的后缀和查找：每 lane 一次加载 8 个 `uint32_t` 桶计数（两次 `ld.shared.v4`），先求本 lane 局部和 `local_sum`，再通过 `warp_level_exclusive_suffix_sum(local_sum, lane_idx)` 得到大于当前 lane 所有桶的总元素数，随后在寄存器内展开 8 桶后缀和 `suffix_count[0..8]`，满足 `suffix_count[8] < topk <= suffix_count[0]` 的唯一拥有者 lane 使用无分支的 3 层 `SEL` 树直接选出 `pivot_bucket` 和 `num_should_select = topk - suffix_count[j+1]` `[A]`。在 `fp32` 4-pass 路径中，还启用 `CHECK_IF_SHOULD_SELECT_WHOLE_BUCKET = true`：若 `topk == suffix_count[j]`，说明整个桶都应被选中，立刻通过 `__reduce_or_sync` 通知全 warp 提前终止后续字节轮次 `[A]`。

### 6.5 `sorted_index` 窗口偏移重排（`common_parts.cuh#L747-L802`）`[A]`

因为主循环以 512 元素段（window）为单位原子访问且段内线程按索引升序写出，同一 window 内的幸存者**在局部已经有序且连续**，只是整个 window 组之间处于伪随机访问顺序。因此当 `SORT_BY_INDEX = true` 且 `end_vocab_idx > NUM_ELEMS_IN_INIT_WINDOW` 时，只需复用 `incoming_topk_pairs` 作为 `window_scatter_delta` 数组：
1. `atomicAdd_block` 统计每个 window 被选中的元素个数（`#L760-L762`）；
2. 对 window 计数做排他前缀和，得到每个 window 在最终输出中的起始偏移（`#L766-L786`）；
3. 对每个 window 的**首个元素** `i`（即 `window_idx != prev_elem_window_id`），执行 `window_scatter_delta[window_idx] -= i`（`#L791-L799`）；
4. 拷贝时直接写至 `dst_pos = (i + window_scatter_delta[idx / 512]) & (MAX_TOPK - 1)`（`#L816`）。

该算法完全避免了 $O(k \log k)$ 的排序，代价仅是一次 $O(k + W)$ 的共享内存计数与前缀和 `[A][C]`。

### 6.6 `v3_cluster` 跨 CTA 发送与提前 Pivot（`v3_cluster/topk_select.cuh#L162-L255`）`[A]`

- 先在 `ku::barrier_cluster_arrive_relaxed()` / `barrier_cluster_wait_acquire()` 处做全 Cluster 同步，防止快结束的 CTA 提前覆写慢 CTA（尤其是 CTA0）仍在扫描的 `tma_load_buf` 和 `incoming_topk_pairs`（`#L159-L160`）`[A]`。
- 每个 CTA 使用 `cute::set_block_rank(..., 0)` 获取 CTA0 的 DSMEM 远端地址，第一波 `ku::st_async` 仅发纯 16-bit 数值数组至 CTA0 的 `incoming_topk_pairs` 并绑定 `gather_val_bar`（同时通过 `st_async_32b` 上报 `nan_seen`）；第二波发完整的 64-bit `(val, idx)` 对至 CTA0 的 `tma_load_buf` 并绑定 `gather_bar` `[A]`。
- CTA0 在 `gather_val_bar.wait(0)` 后立刻执行 `histogram_radix_msb` + `compute_pivot_and_quota<true>`，直到需要把最终选中对拷回 `surviving_topk_pairs` 前才执行 `gather_bar.wait(0)`，完美隐藏跨 SM 传输延迟 `[A]`。

---

## 7. 执行流程与内存布局

### 7.1 `SharedMemoryPlanBase` 生命周期与三级复用（`common_parts.cuh#L439-L453`）`[A]`

| 字段 | 类型与大小 | Init 阶段 | Main 扫描阶段 | Epilogue 阶段 |
| :--- | :--- | :--- | :--- | :--- |
| `surviving_topk_pairs[2][MAX_TOPK]` | `uint64_t` (A/B 双缓冲) | 填充 `-INF` 哨兵并写入初始 Top-K | `reconstruct` 乒乓切换存 `(val, idx)` | 另一缓冲拆分为 `smem_value_buf` 与 `smem_index_buf` |
| `incoming_topk_pairs[NUM_EXTRA_SLOTS]` | `uint64_t` (`RT + B`) | **复用 1**：作 `init_buf` 接 TMA `init_window` (32 KiB) | **复用 2**：存阈值命中新增 `(val, idx)` | **复用 3**：存 `window_scatter_delta` 或 `cub::BlockRadixSort::TempStorage` |
| `tma_load_buf[NUM_TMA_LOAD_BUFS][B]` | `ValueT` (`TMA_DEPTH × B`) | 预取前 `TMA_DEPTH-1` 轮 main 数据 | TMA 环形流水线加载（128B swizzle） | `v3_cluster` 阶段复用为 `gather_pairs` 接收区 |
| `reconstruct_bucket_counter[2][260]` | `uint32_t` (2080B) | 两 pass Radix 直方图（含 sink 槽） | 同左；亦临时借作 `eq_pass_warp_cnt` | 闲置 |

> **注意**：`common_parts.cuh#L377-L385` 通过 `static_assert` 严格保障上述复用不越界：例如 `sizeof(BlockRadixSortTempStorageT) <= NUM_EXTRA_SLOTS * 8` 且启用 `sorted_index` 时 `NUM_EXTRA_SLOTS * 8 / 4 >= MAX_VOCAB_SIZE / 512` `[A]`。

#### 7.1.1 字节级内存布局图：32 KiB `init_window`、仿射模 512-elem 段遍历与 `sink` 槽直方图

基于 `common_parts.cuh#L313-L370, L439-L459, L944`，下图展示单行逻辑序列如何被切分为 **Perm 前缀（伪随机段序）+ Tail 后缀（原序 4096 elems）**，以及 `incoming_topk_pairs`（Init 阶段作 32 KiB `init_buf`）与 `reconstruct_bucket_counter[2][260]` 的字节布局 `[A]`：

```text
逻辑输入行 [0 .. end_vocab_idx)  (段粒度 NUM_ELEMS_PER_SEG = 512 elems; bf16=1024B/seg, fp32=2048B/seg)
┌──────────────────────────────────────────────────────────┬───────────────────────────────┐
│        perm 前缀: num_perm_segs 个 512-elem 段           │ tail 后缀: 末尾 4096 elems     │
│   (对齐至 NUM_TAIL_SEGS=8 的倍数; 仿射模置换遍历)         │ (NUM_TAIL_SEGS = 8 segs)      │
│   seg_id = ((lin%L)*(0xB559EB75%L)+0x22262226) % L       │ 始终按原序最先加载并扫入       │
└───────────────────┬──────────────────────────────────────┴───────────────┬───────────────┘
                    │ 前 24 segs (bf16) / 8 segs (fp32)                    │ 8 segs (4096 elems)
                    ▼                                                      ▼
init_buf (复用 incoming_topk_pairs 前 32 KiB = 32,768 B; common_parts.cuh#L320,L1192)
┌──────────────────────────────────────┬───────────────────────────────────────────────────┐
│  tail 8 segs = 4096 elems            │  perm 首窗段 (装满 32 KiB 余量; 不足补 -INF)       │
│  bf16: 8 KiB  | fp32: 16 KiB         │  bf16: 24 segs = 12,288 elems (24 KiB, 总 16,384) │
│  (未满 512 的末段尾部填 PLACEHOLDER)  │  fp32:  8 segs =  4,096 elems (16 KiB, 总  8,192) │
└──────────────────────────────────────┴───────────────────────────────────────────────────┘
  └──> 主循环继续按 advance_perm_state(state += stride) 遍历剩余 perm 段 (每轮 B=4096/8192 elems)

SharedMemoryPlanBase 关键区字节布局 (1024B / 16B 对齐)
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ surviving_topk_pairs[2][MAX_TOPK]   (CUTE_ALIGNAS(1024))                                 │
│   uint64_t: bf16=[unused(16b)|val(16b)|idx(32b)], fp32=[val(32b)|idx(32b)]               │
│   例 MAX_TOPK=512: 2 × 512 × 8B = 8 KiB (A/B 双缓冲乒乓切换)                              │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│ incoming_topk_pairs[NUM_EXTRA_SLOTS] (NUM_EXTRA_SLOTS = RT + B, CUTE_ALIGNAS(1024))      │
│   例 RT=4096,B=4096: 8192 × 8B = 64 KiB (>=32KiB init_buf; >=64KiB sorted_index delta表) │
│   三阶段复用: [Init] 32KiB init_buf → [Main] 新增命中对 → [Epi] window_scatter_delta/CUB │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│ tma_load_buf[TMA_DEPTH][B]           (CUTE_ALIGNAS(1024), 128B swizzle 环形流水线)        │
│   例 bf16 v3_cluster: 16 × 4096 × 2B = 128 KiB (Epi 复用为 gather_pairs 接收区)          │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│ reconstruct_bucket_counter[2][260]   (CUTE_ALIGNAS(16), 每行 260×4B = 1040B = 65×16B)    │
│   Row 0 (MSB/Pass0..3) & Row 1 (LSB):                                                    │
│   ┌───────────────────────────────────────────────┬──────────┬────────────────────────┐  │
│   │ slots [0 .. 255] : 256 个 Radix 桶 (1024 B)   │ slot 256 │ slots [257..259]       │  │
│   │ 128-bit ld.shared.v4 读取要求 16B 对齐         │  sink 槽 │ 12 B 填充对齐至 16B    │  │
│   │                                               │  (4 B)   │ (0x01000100 写入 256)  │  │
│   └───────────────────────────────────────────────┴──────────┴────────────────────────┘  │
│   total = 2 × 1040 B = 2,080 B                                                           │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

### 7.2 变长序列（`end`）、Shortcut 与 NaN 契约

- **Shortcut 路径（`end_vocab_idx <= args.topk`）**：跳过一切 TMA 扫描与直方图，直接由 `EpilogueRunner::topk_select_epilogue<true>` 生成 `0..end-1` 索引（加 `output_idx_offset`），其余位置填 `idx_oob_fill_value` / `value_oob_fill_value` `[A]`（`v3/topk_select.cuh#L58-L67`）。**注意**：CUDA 后端在 shortcut 路径下**不做 NaN 检查** `[A][B]`。
- **NaN 处理契约差异**：NaN 检测在非 shortcut 路径下常开，通过 `min.NaN.{bf16x2,f32}` 聚合与 `set.nan` 判别 `[A]`。当 `abort_when_nan_found=True`（默认）时调用 `ku::trap()` 中止 kernel；为 `False` 时，**CUDA 仅将 `output_idx[batch_idx][0]` 写为 `0x3F3F3F3F`**（`common_parts.cuh#L848`），而 **Ascend 将整行 `output_idx[batch_idx]` 填充为 `0x3F3F3F3F` 且短行也会检查** `[A][B]`（`interface.py#L68-L70`）。

### 7.3 Ascend NPU 后端实现差异概要

Ascend 后端（`csrc/ascend_kernels/{bf16,fp32}/kernel_body.h`）复用相同的总体算法思想与 `TopkSelectArgs` 结构体，但使用昇腾 `asc_simd.h` 的向量硬件原语实现：`asc_loadalign_deintlv_postupdate` 拆解高低字节平面，`asc_cumulative_histogram_bin0` / `bin1` 直接在两个 128-lane `vector_uint16_t` 寄存器内构建 256 桶**累计直方图**，`find_bucket` 通过向量比较 `asc_ge` 与 `asc_reduce_min` 定位 pivot 桶；在 `fp32` `sorted=True` 分支下使用 `SortType::MERGE_SORT` 降序排列 `[A]`。

---

## 8. 性能数据与瓶颈分析

### 8.1 性能结论与证据边界

- **官方宣称加速比 `[B]`**：`DeepSelect/README.md#L3-L5` 报告相比原生 `torch.topk`，在 Lightning Indexer（`bf16`, `topk=512`）与 Sampling（`fp32`, `vocab_size=129280`, `topk=512`）场景下可实现 **2～20× 加速**。
- **原始基准数据缺失说明 `[U]`**：仓库内 `assets/perf_bf16_cuda.png`、`perf_bf16_ascend.png`、`perf_fp32_cuda.png`、`perf_fp32_ascend.png` 为图片图表，不含文本表格或原始 CSV 数值；因此本章不编造任何具体带宽数字（GB/s）或精确倍率，读者可在目标设备上直接运行 `python3 tests/test.py --perf-only` 获取实测有效显存带宽比值 `[B]`。

### 8.2 五大核心性能瓶颈与工程权衡

| 瓶颈维度 | 根因分析 | `DeepSelect` 对应解法 | 证据 |
| :--- | :--- | :--- | :--- |
| **1. HBM 带宽与重复读取** | TopK 无 FLOP，理论上限取决于有效 HBM 带宽 | 单遍 `SM90_TMA_LOAD_3D` + `EVICT_FIRST` 缓存提示 + `sm100` `LDG.256`/`STG.256` | `[A]` |
| **2. 整数流水线拥塞** | 大量位运算/比较/地址自增抢占整数管线 | FP32 非规格化加法替代部分整数加法；`bf16x2` `dp4a` 打包；`bf16x2`/`f32` FP 管线累加 GT/EQ 计数 | `[A][B]` |
| **3. Wave Quantization** | 小 `batch_size` 时活跃 SM 严重不足 | `v3_cluster` 启用 `CLUSTER_SIZE=16` 跨 SM 切分单条长序列；`num_waves==1` 切 `512t/occ1/B=8192/TMA=5` 提升单 CTA 吞吐 | `[A][B]` |
| **4. 寄存器溢写（Spill）** | 寄存器内缓存大量 `init_values` 与直方图缓冲 | `setup.py#L178-L191` 注册 `SpillCheckBuildExtension`，构建后反汇编扫描栈帧，超过基线 `8` 字节直接失败 | `[A]` |
| **5. 输出与排序开销** | `return_value=True` 与 `sorted_index=True` 增加写回与重排 | `DeepInfer` Indexer 全链路置 `return_value=False`（`README.md#L28` 注明约快 10% `[B]`）；`sorted_index` 采用 $O(k+W)$ window-delta 重排 | `[A][B]` |

---

## 9. 关键结论与模块关系

### 9.1 第二主线：Mega-\* 与 V4.1-Flash 融合算子协同边界

在 DeepSeek-V4.1-Flash 的单个 Decoder Layer 内，除了 `DeepSelect` 负责的稀疏索引筛选外，其余高开销算子已全面演进为**跨算子边界的持久化 Mega Kernel**，并通过严格的**内存契约与硬件拓扑**协同 `[A]`：

1. **`Mega-mHC`（`sm100_mega_mhc_inference.cuh` / `mega_mhc.hpp`）**：
   - 将上一子层的 `post` 残差合并、本子层的 `pre` 动态混合（含 Sinkhorn-Knopp 双随机迭代）以及 `RMSNorm (+FP8 Cast)` 三步融合进**单次 launch** `[A]`（`hc.py#L227-L228`）。
   - **CUDA 6-WG 持久化拓扑**：WG0 控制、WG1~2 做 Post（每 WG 136 reg）、WG3 做 Workspace Epilogue（40 reg）、WG4 做 Mix（40 reg）、WG5 做 Norm（96 reg），通过动态寄存器重配严格满足 `kRegisterBudget * 128 <= 64512` `[A]`（`sm100_mega_mhc_inference.cuh#L70-L88`）。
   - **与 `Mega-MoE` 的零拷贝契约**：当下游为 `Mega-MoE` 且启用 FP8 激活时，`hc.py#L250-L254` 将 `sym_buffer.x` / `x_sf` 指针直接传入 `mega_mhc` 作为输出目标，省去整层中间激活写出与二次拷贝 `[A]`。

2. **`Mega-Gate`（`sm100_bf16_mega_gate.cuh` / `mega_gate.hpp`）**：
   - 在 `mlp.py#L402` 直接输出 `(topk_idx, topk_weights)`，同样支持直接写入 `sym_buffer.topk_idx` / `topk_weights` `[A]`。内部使用 `tcgen05` 1SM/2SM MMA 计算专家打分，并在 Epilogue 内融合分组 Top-K、偏置修正（含多模态 `image_bias`）以及 EPLB `logical_to_physical_map` 重映射 `[A]`。

3. **`Mega-MoE`（`sm100_fp8_fp4_mega_moe_inference.cuh` / `mega_moe.hpp`）**：
   - 取代传统的 `DeepEP.dispatch → Grouped GEMM × 2 → DeepEP.combine` 多阶段调用，在单核内以 Dispatch / Non-Epilogue MMA / Epilogue+Combine 三类 Warp 分工完成跨卡 `SymBuffer` 拉取、路由专家与共享专家的 L1/L2 GEMM（含 SwiGLU Clamp）及回写 `[A]`。常规多核路径仍保留 `DeepEP` 独立 `dispatch`/`combine` 内核作为互补 `[A]`。

4. **`v41f_wv_o_proj` 与 `v41f_qkv_lora`（`DeepGEMM/experimental`）**：
   - 为 V4.1-Flash Decode 阶段量身定制的两个实验级超级融合核：前者融合 Grouped `Wv`（8×1024）与 `O_proj`（4096→5120），以 `ready` 计数器细粒度衔接两段 GEMM，并利用 `__cluster_dims__(2,1,1)` 共享 `mid` 激活 `[A]`；后者融合 `QKV`、`Q_B`、`Q/KV RMSNorm`、`RoPE` 与 KV Cache 写入 `[A]`。
   - **限制边界 `[D]`**：二者均要求非 `batch_invariant`、Decode 模式（`not is_prompt`）、硬编码 V4.1-Flash 维度，且 CUDA 要求 `sm_100` 偶数 SM 数、Ascend 要求 32 AI Core（`v41f_projections.py#L23-L86`）。

5. **`kv_quant`/`quant` 与 `fused_sample`（`DeepInfer/tilelang_ops`）**：
   - 这类非 GEMM 访存密集型算子不再手写大量 `.cu` 模板，而是采用 **TileLang** 在 `cuda/` 与 `asc/` 分目录实现；其中 `asc/kv_quant.py` 封装了精确的 E4M3 尾数倒数查表与 FP4/FP8 打包宏供 `store_kv_cache` 与 `fused_transform` 复用，而 CUDA 侧仅用 `cuda/quant.py` 提供 `ue8m0_exp_scale` 位操作宏 `[A]`。

### 9.2 核心设计哲学总结

- **以统一内存契约消除搬运**：从 `DeepSelect` 的 1024B/32B 对齐契约、`candidate_blocks` 的 `1024B` 填充，到 `Mega-mHC → SymBuffer → Mega-MoE` 的直写契约，全栈围绕**零中间拷贝**设计 `[A]`。
- **硬件原语按瓶颈分工**：Tensor Core / Cube 专攻矩阵（`DeepGEMM`、`FlashMLA`）；CUDA Core PTX / AIV SIMD 专攻直方图与位掩码筛选（`DeepSelect`、`TileKernels`）；NVLink/RDMA 专攻对称内存通信（`DeepEP`、`Mega-MoE`）；`DeepJIT` 统一收口编译缓存 `[A]`。

### 9.3 线上排障、性能剖析与源码精读路线（Debug, Profiling & Reading Playbook）

#### 9.3.1 四大典型线上排障场景

| 场景 | 典型症状 | 根因与源码锚点 | 排查与修复动作 |
| :--- | :--- | :--- | :--- |
| **1. 误开 `--ftz=true` 破坏非规格化加法** | 编译通过但运行时输出索引大面积错乱/越界（偏移固定不变），小词表也复现 | `--use_fast_math` 隐式开启 FTZ，若丢失显式 `--ftz=false`（[`setup.py#L158`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py#L158)），FP32 非规格化数被 flush 为 `0.0`，导致 `add.f32 %0, %0, 0f00000008`（`common_parts.cuh#L1044,L1089`）与索引偏移（`#L1303-L1304`、`v3_fp32/topk_select.cuh#L69-L72`）全部归零 | 1. 检查构建日志中 `nvcc` 命令行是否同时保留 `--ftz=false` 且在 `--use_fast_math` 之后；<br/>2. 用 `cuobjdump --dump-sass` 确认存在 `FADD` 针对 subnormal 常量且未设置 FTZ 修饰符；<br/>3. 同步确认 `vocab_size < (1 << 23)`（`structs.h#L20-L22`） |
| **2. `SpillCheckBuildExtension` 构建拦截** | `pip install` 报错 `RuntimeError: Register spilling detected. Build failed!` | 改模板超参（如扩大 `B`、`RT`、循环展开度）或升级编译器导致寄存器溢出到 local memory，栈帧超过 `STACK_BASELINE = 8` 字节（[`setup.py#L178-L191`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py#L178-L191)） | 1. 查看 `--ptxas-options=-v,--warn-on-spills` 打印的具体 kernel 实例化名与 `lmem/spill` 字节数；<br/>2. 降低 `NUM_128b_PER_THREAD_PER_ROUND` / `TMA_DEPTH` 或 `occ`；<br/>3. 仅在定位中间版本时临时设 `DEEP_SELECT_DISABLE_REG_SPILL_CHECK=1`，**合入前必须清零 spill** |
| **3. 小 batch 长行未命中 `v3_cluster` 退化** | `batch_size ∈ [7, 16]` 或 `vocab_size = 500K` / `topk = 1025` 时延迟突增数倍，HBM 带宽利用率暴跌 | 未满足 `csrc/api.cpp#L157` 硬门槛 `batch_size <= 6 && vocab_size >= 512K && topk <= 1024`，回退至 `v3` 单 CTA 核，造成严重 Wave Quantization（SM 大量空置） | 1. 用 Nsight Systems 检查实际 launch 的 kernel 符号是否含 `v3_cluster`（`gridDim.x = 16 * B`）；<br/>2. 若业务集中于 `B=7..16` 且长上下文，需评估放宽阈值（并重跑 `tests/test.py --perf-only` 对比 `v3` `num_waves==1` 拐点）；<br/>3. `topk=1025` 会跌入 correctness-only 4096 覆盖档（`api.cpp#L185-L188`），尽量对齐 `<=1024` |
| **4. 并列值 / `sorted_index=True` 窗口溢出与契约误用** | 开启 `sorted_index=True` 后自定义配置编不过 `static_assert`，或并列值场景与 `torch.topk` 索引集合不一致 | 1. `window_scatter_delta` 复用 `incoming_topk_pairs`，需满足 `NUM_EXTRA_SLOTS * 8 / 4 >= MAX_VOCAB_SIZE / 512`（即 64 KiB，`common_parts.cuh#L383-L385`）；若缩减 `RT`（如 `fp32` 小 `k` 档 `RT=768`）会溢出 delta 表，因此 `api.cpp#L213` 强制 `sorted_index` 切 `RT=4096`；<br/>2. `v3` 显式声明**不保证并列值选最小下标**（`v3/topk_select.cuh#L6`），且 `end <= topk` shortcut 路径跳过 NaN 检查；<br/>3. 若某段在幸存区被非连续拆开（改写 `reconstruct`），`window_scatter_delta[w] -= i` 会被执行两次并被 `& (MAX_TOPK - 1)` 静默回绕（`common_parts.cuh#L791-L816`） | 1. 对齐校验测试时对比 **value 集合/多重集**而非强制与 `torch.topk` 逐位比并列下标；<br/>2. 修改 `Config` 的 `RT` 时保留 `static_assert`，确保 `end_vocab_idx < MAX_VOCAB_SIZE`；<br/>3. 需要确定性 NaN 保护时关注 CUDA 仅写 `output_idx[b][0] = 0x3F3F3F3F` 与 Ascend 整行填充差异 |

> **Nsight Compute 剖析速查**：优先看四项指标——(1) `dram__throughput.avg.pct_of_peak_sustained_elapsed`（目标尽量贴近峰值带宽，远低于峰值说明卡在 ALU/屏障/Wave）；(2) `sm__warps_active` 与 `launch__cluster_size`（确认是否命中 `v3_cluster`）；(3) `l1tex__data_bank_conflicts_pipe_lsu_mem_shared`（确认 `reconstruct` 的 odd stride `| 1u` 与 128B TMA swizzle 是否生效）；(4) `smsp__stall_long_scoreboard` / `barrier`（评估 `TMA_DEPTH` 与 `gather_val_bar` 提前 pivot 的隐藏效果）。

#### 9.3.2 三阶段源码精读路线（建议总计 2～3 小时）

1. **阶段 1（30 min）：入口契约与分档路由** — 通读 [`deep_select/interface.py`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/deep_select/interface.py) → [`csrc/structs.h`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/structs.h) → [`csrc/api.cpp`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/api.cpp) → [`setup.py`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py)，重点掌握 1024B/32B 对齐契约、`--ftz=false`、`SpillCheckBuildExtension` 与 CUDA/Ascend 分档矩阵。
2. **阶段 2（60 min）：核心单核 Scan / Filter / Compact 闭环** — 精读 [`bit_utils.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/bit_utils.cuh) 与 [`common_parts.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh)（按 `#L310-L470` 内存/置换 → `#L1145-L1312` Init → `#L1395-L1488` 主循环 `hit_mask` → `#L934-L967` LSB+sink → `#L532-L585` pivot 查找 → `#L740-L824` `sorted_index` 偏移重排的顺序阅读），结合 `v3/topk_select.cuh` 看完整控制流。
3. **阶段 3（60 min）：高级变体与全栈上下游** — 对比 [`v3_cluster/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh)（DSMEM 双屏障重叠）、[`v3_fp32/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_fp32/topk_select.cuh)（4-pass 提前退出）与 Ascend SIMD 核；最后跳回 `DeepInfer/index_attn.py` 与 `sampler_utils.py`，将第 2.3 节五层全栈图与实际调用点一一对应。

---

## 10. 参考文献与跨章索引

### 10.1 一手源码永久链接

1. DeepSelect `README.md`: https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/README.md
2. DeepSelect `docs/DeepSelect-deep-dive.zh.md`: https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/docs/DeepSelect-deep-dive.zh.md
3. DeepSelect `deep_select/interface.py`: https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/deep_select/interface.py
4. DeepSelect `csrc/api.cpp`: https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/api.cpp
5. DeepSelect `csrc/cuda_kernels/common_parts.cuh`: https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh
6. DeepSelect `csrc/cuda_kernels/v3/topk_select.cuh`: https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3/topk_select.cuh
7. DeepSelect `csrc/cuda_kernels/v3_cluster/topk_select.cuh`: https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh
8. DeepSelect `csrc/cuda_kernels/v3_fp32/topk_select.cuh`: https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_fp32/topk_select.cuh
9. DeepInfer `index_attn.py`: https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py
10. DeepInfer `sampler_utils.py`: https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/sampler_utils.py
11. DeepInfer `dflash.py`: https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py
12. DeepInfer `v41f_projections.py`: https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py
13. DeepInfer `hc.py`: https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py
14. DeepInfer `mlp.py`: https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py
15. DeepGEMM `sm100_mega_mhc_inference.cuh`: https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh
16. DeepGEMM `sm100_bf16_mega_gate.cuh`: https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_gate.cuh
17. DeepGEMM `sm100_fp8_fp4_mega_moe_inference.cuh`: https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh
18. DeepGEMM `experimental/sm100_v41f_wv_o_proj.cuh`: https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/experimental/sm100_v41f_wv_o_proj.cuh
19. DeepGEMM-Ascend `mega_mhc.hpp`: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_mhc.hpp

### 10.2 跨章索引

- 第 1 章：[DeepSeek 模型架构](./01_DeepSeek模型架构.md) — 整网拓扑与 V4.1-Flash 核心超参。
- 第 2 章：[CED 与 Attention](./02_CED与Attention.md) — DSA / CSA2 Lightning Indexer 与候选块粗细两级筛选语义。
- 第 3 章：[MoE 与专家路由](./03_MoE与专家路由.md) — `Mega-Gate` 与 `Mega-MoE` 路由数学与 EPLB 负载均衡。
- 第 4 章：[Engram 与 mHC](./04_Engram与mHC.md) — `Mega-mHC` Sinkhorn-Knopp 双随机约束与残差混合原理。
- 第 5 章：[DSpark 推测解码](./05_DSpark推测解码.md) — `dflash.py` 草稿采样对 `DeepSelect` 与 `fused_sample` 的调用。
