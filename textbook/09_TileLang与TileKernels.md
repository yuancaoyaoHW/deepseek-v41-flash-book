# 第 09 章：TileLang 编译器与 TileKernels 跨平台算子库

> **证据分级约定**（本章全程严格执行）：
> - **`[A]`**：直接来自本机核验的开源代码、Pass 实现或 Kernel 源码（附带 `sources/commits.json` 中真实 commit SHA 永久链接与精确 `#Lstart-Lend` 行号）。
> - **`[B]`**：直接来自官方技术报告说明。
> - **`[C]`**：来自官方文档 / 仓库 `README.md`（如 `deepseek-ai/TileKernels` README）。
> - **`[D]`**：基于 `[A]` 源码事实的第一性原理数学推导、线程/内存布局验算、访存下界或架构分析（非实测数据）。
> - **`[U]`**：未开源或仓库未披露的实测性能/内部细节（严禁臆测补全）。

---

> **系统定位锚（Macro ↔ Micro）**  
> - **全栈坐标与上下游**：`L2 · 底层算子与编译` · 上游 [02](./02_CED与Attention.md) / [03](./03_MoE与专家路由.md) / [04](./04_Engram与mHC.md) → **本章** → 下游 [11 DeepInfer](./11_DeepInfer推理引擎.md) · [14 分布式](./14_分布式推理与通信.md)  
> - **服务的因果主链**：`C5`（`pre_big_fuse_cuda` 96 线程异构融合）· `C8`（低开销私有融合）· `C10`（CUDA/Ascend 双后端）  
> - **128K 统一标本账单**：支撑 `S7`（SWA 索引）、`S8`（KV 量化落盘）、`S11`（变长 MTP 排序）、`S14`（`sqrt_softplus`/Gate）与 `S15`（mHC/RoPE/块量化）全套胶水核 `[A]`。  
> - **反事实雪崩（缺省/写坏后果）**：若将众多记忆带宽型小算子拆回 PyTorch 逐个发射，Launch 气泡与 HBM 重复往返会迅速蚕食 `11.52 ms` 单步 Decode 预算。

## 1. 本章技术目标

在 DeepSeek-V4.1-Flash 的底层算子栈中，重计算密度的核心 GEMM 与 Attention 交由原生 CUDA/PTX 模板库（`DeepGEMM`、`FlashMLA`）承载，而大量**访存密集、融合逻辑复杂、需要快速迭代且同时支持 NVIDIA CUDA 与华为昇腾 Ascend 双后端**的非 GEMM 算子（量化、SwiGLU、MoE 路由、Engram 门控/哈希、mHC/Sinkhorn、RoPE 以及推理引擎私有调度算子），则统一收束到 **TileLang DSL + `TileKernels` 通用算子库 + `DeepInfer/tilelang_ops` 引擎私有算子**这一技术体系中 `[A][C]`。

学完本章后，读者将能够：

1. **打通 TileLang 编译器全栈管线**：追踪 Python DSL（`T.Kernel`、`T.alloc_shared`、`T.alloc_fragment`、`T.copy`、`T.gemm`、`T.Pipelined`、`T.Parallel`、`T.annotate_layout`）如何经过 `tilelang/engine/lower.py`、`CUDAPassPipelineBody` 与 `AscendPassPipelineBody` 的多阶段 TIR（`tvm.tirx`）变换，最终生成含 TMA / WGMMA / TCGEN05 (UMMA) / `cp.async` 的 CUDA C++ 代码（或 CuTeDSL / AscendC / PTO 代码）`[A]`。
2. **理解 GPU 编译器核心 Pass 的协同契约**：掌握 `ProducerConsumerWarpSpecialized`、`LowerBlackwell2SM`、`PipelinePlanning`、`InjectSoftwarePipeline`、`LayoutInference`、`LowerTileOp`、`SwizzleMode`、`LowerHopperIntrin`、`InjectTcgen05Fence` 与 `AnnotateWarpGroupRegAlloc` 的精确执行顺序与设计意图 `[A]`。
3. **全景掌握 `TileKernels` 双后端组织方式**：理清 `engram/`、`mhc/`、`moe/`、`quant/`、`rand/`、`transform/` 等真实子目录与 `*_kernel.py` + `*_cuda.py` + `*_asc.py` 分层约定，并精读 4 个代表性 CUDA 算子（`per_block_cast_cuda.py`、`moe_topk_gate_forward_cuda.py`、`pre_big_fuse_cuda.py`、`rope_cuda.py`）的布局注解、Warp 专职化、向量化访存与寄存器/SMEM 技巧 `[A]`。
4. **衔接 `DeepInfer` 私有 TileLang 算子层**：理解 `deepinfer/model_executor/layers/tilelang_ops/ops.py` 的动态后端分发机制，以及 `candidate_blocks.py`、`swa_index.py`、`fused_sample.py`、`asc/kv_quant.py`（对比 `cuda/quant.py`）等引擎私有算子的分工 `[A]`。
5. **建立 DSL 与底层 CUDA 选型直觉**：通过 TileLang vs 原生 CUDA vs Triton 的深度架构对比表与决策矩阵，准确判断何时使用 TileLang、何时必须下沉到 `DeepGEMM` / `FlashMLA` / 原生 CUDA `[D]`。

### 1.1 Infra 工程师 60 秒速查卡（Architecture Cheat Sheet）

> [!TIP]
> **一页纸抓手**：本卡浓缩 `TileLang` 编译架构、`TileKernels` 双后端组织、`DeepInfer/tilelang_ops` 分发层及排障锚点；全部路径与 SHA 锁定自 `sources/commits.json` `[A]`。

| 维度 | 核心事实与工程速记 |
| --- | --- |
| **TileLang 两阶段 Lowering** `[A]` | `_lower_with_context_impl` 先经 `lower_to_host_device_ir` 拆分出 `host_mod` 与 `device_mod`（默认 `enable_host_codegen=False`、`enable_device_compile=False`），仅输出 `kernel_source` 文本，将 `nvcc`/NVRTC 编译与 Host 胶水交由 JIT Adapter；CUDA 管线中 `ProducerConsumerWarpSpecialized` / `LowerBlackwell2SM` / `PipelinePlanning` / `InjectSoftwarePipeline` 全部跑在 `LayoutInference` **之前**。 |
| **TileKernels 9 大子目录双后端** `[A]` | `tile_kernels/` 含 9 个子目录：`engram/`(20)、`mhc/`(29)、`moe/`(14)、`quant/`(42)、`rand/`(4)、`transform/`(4)、`modeling/`(3)、`torch/`(10)、`testing/`(15) + 顶层 `config.py`（`is_ascend()` 检测 `/dev/davinci_manager`）；通用算子遵循 **`*_kernel.py`（路由）+ `*_cuda.py`（SIMT/SM90–SM100）+ `*_asc.py`（Ascend SIMD）** 三件套。 |
| **DeepInfer/tilelang_ops** `[A]` | 推理引擎私有 TileLang 算子目录：`cuda/`（**35** 模块）+ `asc/`（**34** 模块，含独有寄存器级 `asc/kv_quant.py`），由 `ops.py` 在导入期按 `PLATFORM.tilelang_ops_backend` 动态扫描并重导出全部 `*_tl` 工厂函数，配合 `lazy.py` 延迟 JIT 编译。 |
| **选型黄金法则** `[D]` | **Triton**：简单逐元素/归约、单 NVIDIA 后端快速验证；**TileLang**：访存密集融合算子、需显式 `T.annotate_layout`/非对称 Warp/PDL、或须 **CUDA+Ascend 双后端**同步交付；**原生 CUDA/PTX**（`DeepGEMM`/`FlashMLA`/`DeepEP`）：决定 MFU 天花板的极限计算核、GPU 发起的 RDMA/NVLink 硬件协议、极端寄存器/SASS 排布。 |
| **主瓶颈象限** `[D]` | ① **HBM 带宽受限**：`per_block_cast_cuda`、`rope_cuda`（拼 16B/32B 向量化与 PDL 隐藏）；② **延迟/小包启动受限**：`moe_topk_gate_forward_cuda`（Warp-per-Token + 关 CTA Sync + 早退）；③ **带宽 + 延迟耦合**：`mhc_pre_big_fuse_cuda`（96 线程异构 Warp 重叠 Sinkhorn 与双缓冲残差扫描）。 |
| **Top-3 锁定 SHA 源码永久链接** `[A]` | ① `tilelang` @ `66134e0`：[tilelang/engine/lower.py#L109-L250](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/engine/lower.py#L109-L250)<br/>② `TileKernels` @ `370fc7f`：[tile_kernels/quant/per_block_cast_cuda.py#L1-L141](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/per_block_cast_cuda.py#L1-L141)<br/>③ `DeepInfer` @ `cdd32f0`：[deepinfer/model_executor/layers/tilelang_ops/ops.py#L1-L35](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/ops.py#L1-L35) |

---

## 2. 架构图与文字解读

### 图 1：TileLang DSL → TVM TIR(`tirx`) → Pass 管线 → 多后端 Codegen 全景图

```mermaid
flowchart TB
    subgraph FRONT["① DSL 前端与降低入口 · engine/lower.py"]
        direction LR
        DSL["@T.prim_func<br/>T.copy · T.gemm · T.Pipelined"]:::model --> PRE["语义校验<br/>PreLowerSemanticCheck"] --> CTX["create_backend_context<br/>按 target 选管线"]:::engine
    end

    subgraph CUDA["② CUDA Pass 管线 · cuda/pipeline.py"]
        direction TB
        C1["Prologue<br/>绑定 target · 合法化"] --> C2["Warp 专职化<br/>含 Blackwell 2-CTA"]:::key --> C3["软件流水<br/>PipelinePlanning"] --> C4["布局推理<br/>+ Tile Op 降低"]:::key --> C5["内存合法化<br/>TMEM · mbarrier"] --> C6["展平 + 向量化<br/>硬件内建指令"] --> C7["Host / Device 分离<br/>插入同步与 fence"]
    end

    subgraph ASC["② Ascend / PTO Pass 管线 · ascend/pipeline.py"]
        direction TB
        A1["Kernel 启动物化<br/>1D core grid"] --> A2["Ascend 布局推理<br/>分形存储 · Nd2Nz"]:::key --> A3["AutoSchedule（可选）<br/>分核 · 多缓冲 · 插同步"] --> A4["Vector / Tile 降低<br/>UB 合并"]
    end

    subgraph CG["③ 代码生成"]
        direction LR
        SPLIT["拆分<br/>host_mod / device_mod"] --> CGC["CUDA C++<br/>TMA · WGMMA · TCGEN05"]:::kernel
        SPLIT --> CGT["CuTeDSL 后端"]:::kernel
        SPLIT --> CGA["AscendC / PTO"]:::kernel
    end

    FRONT -->|"target = cuda"| CUDA
    FRONT -->|"target = ascend / pto"| ASC
    CUDA --> CG
    ASC --> CG

    classDef model fill:#3b82f622,stroke:#3b82f6
    classDef kernel fill:#a855f722,stroke:#a855f7
    classDef engine fill:#06b6d422,stroke:#06b6d4
    classDef key fill:#ef444422,stroke:#ef4444,stroke-width:2px
```

**图 1 核心解读**：

1. **为什么 `ProducerConsumerWarpSpecialized` 和 `PipelinePlanning` 都跑在 `LayoutInference` 之前？**
   在 `tilelang/cuda/pipeline.py` `[A]` 中，`CUDAPassPipelineBodyPrologue` 明确将 Warp 专职化（L120–L123）、Blackwell `LowerBlackwell2SM`（L128）以及 `PipelinePlanning` + `InjectSoftwarePipeline`（L143–L144）全部放在 `LayoutInference`（L148）之前。原因非常工程化：
   - 生产者/消费者切分发生在高层 Tile Op IR 上，此时 `T.copy` 还未展开为逐线程循环，易于识别 TMA/`cp.async`/同步拷贝；
   - `LowerBlackwell2SM` 必须先暴露 `use_2cta` 标注，后续 `LayoutInference` 才能为 2CTA `tcgen05` 选择正确的分片布局；
   - 多级缓冲（Multi-stage）重写后的最终流水结构直接暴露给 `LayoutInference`，避免先推导单级布局再因缓冲升维而失效 `[A]`。
2. **两阶段 Lowering 与 `CompiledArtifact` 解耦**：
   `tilelang/engine/lower.py` 的 `_lower_with_context_impl`（L180–L219）先通过 `lower_to_host_device_ir` 拆分出 `host_mod` 和 `device_mod`，默认 `enable_host_codegen=False`、`enable_device_compile=False`——只生成 `kernel_source` 字符串（如 CUDA C++ 文本），把真正的 `nvcc`/NVRTC 编译与 Host 胶水代码交给 JIT Adapter 管理 `[A]`。
3. **CUDA 与 Ascend 共享前端语义但分叉底层调度**：
   CUDA 后端面向 SIMT 线程块（`lower_thread_binding=True, default_threads=128`），重点解决 SMEM Swizzle、mbarrier 融合、Warp Group 寄存器配额与 `tcgen05` 栅栏；Ascend 后端面向 1D AI Core 网格（`lower_thread_binding=False`, `cthread` 子核维度），重点解决 ND→NZ 分形转换（`InsertNd2Nz`）、核内流水自动调度（`AutoSchedule`）、UB（Unified Buffer）内存复用（`MergeUBAllocations`）以及 8 槽硬件同步事件压缩（`RewriteFlagToBuf`）`[A]`。

---

### 图 2：`TileKernels` 双后端三件套与 `DeepInfer/tilelang_ops` 调度架构

```mermaid
flowchart TB
    subgraph CALLERS["上层调用方"]
        direction LR
        TRAIN["训练 / 验证框架"]:::model ~~~ DI["DeepInfer 推理引擎"]:::model
    end

    subgraph TK["TileKernels 通用算子库<br/>engram · mhc · moe · quant · rand · transform"]
        direction TB
        TK_API["*_kernel.py<br/>公共 Python API"] --> TK_CFG{"config.py<br/>is_ascend()?"}
        TK_CFG -->|"CUDA"| TK_CUDA["*_cuda.py<br/>SM90 / SM100"]:::kernel
        TK_CFG -->|"NPU"| TK_ASC["*_asc.py<br/>Ascend 950"]:::kernel
    end

    subgraph DIOPS["DeepInfer 私有算子 · tilelang_ops/"]
        direction TB
        OPS{"ops.py<br/>按平台动态加载"} -->|"cuda"| DI_CUDA["cuda/<br/>35 个模块"]:::kernel
        OPS -->|"asc"| DI_ASC["asc/<br/>34 个模块"]:::kernel
    end

    CALLERS -->|"训练框架与 DeepInfer 都调用"| TK
    CALLERS -->|"仅 DeepInfer 调用"| DIOPS

    classDef model fill:#3b82f622,stroke:#3b82f6
    classDef kernel fill:#a855f722,stroke:#a855f7
```

**图 2 核心解读**：

- `TileKernels` 面向**跨模型/跨训练推理复用的通用原语**，通过 `tile_kernels/config.py` 中的 `is_ascend()` 检测 `/dev/davinci_manager` 实现运行时自动后端选择 `[A]`。每个算子普遍采用 **`<op>_kernel.py`（入口调度）+ `<op>_cuda.py`（CUDA TileLang 实现）+ `<op>_asc.py`（Ascend SIMD TileLang 实现）** 三件套结构 `[A]`。
- `DeepInfer/deepinfer/model_executor/layers/tilelang_ops/` 则存放**紧耦合推理引擎运行时元数据与缓存布局的私有算子**（如 Paged KV Cache、SWA 索引展开、投机解码验证输入、Radix 融合采样等），通过 `ops.py` 在导入期按 `PLATFORM.tilelang_ops_backend` 动态扫描并重导出所有以 `_tl` 结尾的工厂函数，并通过 `lazy.py` 延迟 JIT 编译以加速模块导入 `[A]`。

---

## 3. 原理解释

### 3.1 TileLang 核心编程原语剖析

在 `tilelang.language` 默认门面（`tilelang/language/__init__.py`）中，TileLang 导出了 CUDA 方言与公共 Tile 原语集合 `[A]`。其核心设计哲学是：**在 TVM `tirx` 上提供显式的三层存储抽象（Global / Shared / Register Fragment）与结构化协作原语，让开发者掌控 Tile 切分与关键布局，同时将繁琐的 Swizzle 地址变换、异步拷贝指令选择与屏障插入交给编译器 Pass** `[A][D]`。

| 原语 | 定义文件与行号 | 内存/执行语义 | Lowering 关键去向 |
| --- | --- | --- | --- |
| `T.Kernel(...)` | `tilelang/language/kernel.py`（`_normalize_bindings` L89–L97）`[A]` | 声明 Grid 维度与每 Block 线程数，绑定 `blockIdx`；单维时直接解包为裸 `Var` | `MaterializeKernelLaunch` 展开为 `blockIdx`/`threadIdx` 绑定（CUDA）或 1D `blockIdx.x` + `cthread`（Ascend）`[A]` |
| `T.alloc_shared(shape, dtype, scope="shared.dyn")` | `tilelang/language/allocate.py` L49–L64 `[A]` | 分配动态共享内存（若 `dtype == "bool"` 则回退 `"shared"` 以规避 MergeSMEM 限制） | `MergeSharedMemoryAllocations` 统一复用偏移，按 `SwizzleMode::SmemAlignment()` 对齐 `[A]` |
| `T.alloc_fragment(shape, dtype, scope="local.fragment")` | `tilelang/language/allocate.py` L81–L92 `[A]` | 分配跨线程协作分片的寄存器逻辑张量（非单线程私有数组） | `LayoutInference` 推导/验证线程→元素映射，`LowerTileOp`（`makeBufferWithLayout`）改写为 `"local"` 物理数组 `[A]` |
| `T.alloc_local` / `T.alloc_var` | `tilelang/language/allocate.py` L67–L120 `[A]` | 线程私有数组（`"local"`）与单元素寄存器标量（`"local.var"`） | 直接映射到线程寄存器/局部栈，常用于手动 `T.vectorized` 与标量归约变量 `[A]` |
| `T.copy(src, dst, ...)` | `tilelang/language/copy_op.py` L59–L100 `[A]` | 跨存储层级张量区域搬运；两侧均为标量 `BufferLoad` 时退化为直接赋值 | `cuda/op/copy_analysis.cc` 依条件在 TMA (`kBulkLoad`)、`cp.async` (`kCPAsync`) 与同步/SIMT 拷贝间选择 `[A]` |
| `T.gemm(A, B, C, ...)` | `tilelang/language/gemm_op.py` L38–L120 `[A]` | 校验静态 Tile 维度 `(M, N, K)` 及 `use_2cta` 下 `N_B * 2 == N` 契约，封装 `tl.region` 参数槽 | `cuda/op/gemm.cc` 的 `SelectInst` 按优先级选 `cuda.tcgen05` / `cuda.wgmma` / `cuda.mma` / `cuda.fma` `[A]` |
| `T.Parallel(*extents, coalesced_width, loop_layout)` | `tilelang/language/loop.py` L13–L80 `[A]` | 构建可并行化的多维循环巢，标注 `parallel_loop_layout`（仅挂最外层循环） | `LayoutInference` 校验 `InputDim == k`（`ParallelLoopLayoutValidator`），后续向量化并绑定线程 `[A]` |
| `T.Pipelined(start, stop, num_stages, ...)` | `tilelang/language/loop.py` L113–L120 `[A]` | 声明多级软件流水循环（生产者预取与消费者计算重叠） | `PipelinePlanning` + `InjectSoftwarePipeline` 插入多缓冲阶段与异步等待/到达 `[A]` |
| `T.Persistent(domain, wave_size, index, ...)` | `tilelang/language/loop.py` L83–L110 `[A]` | 声明持久化线程块循环（波次调度 + L2 Group Swizzle） | 与 `PersistThreadblock` Pass 配合生成 SM 常驻循环 `[A]` |
| `T.annotate_layout(layout_map)` | `tilelang/language/annotations.py` L69–L71 `[A]` | 显式绑定 Buffer 到 `Layout` / `Fragment` / `PartialFragment`（reducer 专用） | 挂载 `sblock_attr({"layout_map": ...})`，约束 `LayoutInference` 不偏离预期映射 `[A]` |
| `T.use_swizzle(panel_size, order)` | `tilelang/language/annotations.py` L31–L43 `[A]` | 标注 2D Threadblock Rasterization（`row` / `column` / `mlx`）以提升 L2 命中率 | 生成 `threadblock_swizzle_pattern` 属性供 `threadblock_swizzle.h` 模板消费 `[A]` |

### 3.2 TileLang CUDA 编译器关键 Pass 与硬件指令降低机制

在 `tilelang/src/cuda/` 与 `tilelang/src/transform/` 中，高层 Tile 语义经过以下关键机制下沉到 Hopper（SM90）与 Blackwell（SM100）硬件指令：

1. **拷贝指令选择（`src/cuda/op/copy_analysis.cc`）** `[A]`
   `SelectCopyInstForLowering`（L740–L813）与 `ClassifyWarpSpecializedCopy`（L815–L870）构成双路径决策器：
   - 若指定 `cluster_mask != 0`，强制要求基于描述符的 TMA（`CopyInst::kBulkLoad`），不满足直接报错；
   - 若用户显式设置 `explicit_tma`、`explicit_cp_async` 或 `prefer_instruction`（`"tma"` / `"cp_async"` / `"sync"`），严格校验冲突（如 `disable_tma=true`、`tl.disable_tma_lower=true`、`tl.enable_async_copy=false`）；
   - 未显式指定时，SMEM→Global 回写优先尝试 TMA Store（`allow_store=true`），否则退化为 `SelectSyncLikeInst`；
   - 底层 PTX 模板位于 `src/tl_templates/cuda/copy_sm90.h`（L17–L50），发射 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint`（CUDA ≥ 12.8）或 `shared::cluster` 变体及 `multicast::cluster` `[A]`。

2. **GEMM 指令选择优先级（`src/cuda/op/gemm.cc`）** `[A]`
   `Gemm::SelectInst`（L392–L439）按架构能力逐级探测，严格避免静默降级误编译：
   - 显式 `isWgmma_` / `isTcgen05_` / `use_2cta`：不满足硬件条件直接 `LOG(FATAL)`；
   - 自动选择顺序：**`cuda.tcgen05`（Blackwell SM100, `op.c_` 必须在 TMEM） > `cuda.wgmma`（Hopper SM90, `op.b_` 必须在 SMEM, 如 FP8 要求 `!transA && transB && K%32==0`） > `cuda.fma`（Volta/Turing 不满足 MMA 时） > `cuda.mma`（Ampere/Ada, FP8 MMA 要求 SM89+）** `[A]`。

3. **Shared Memory Swizzle 与硬件描述符编码（`src/layout/swizzle_mode.h`）** `[A]`
   TileLang 将 Swizzle 统一枚举为 `NONE (0)`、`SWIZZLE_32B (1)`、`SWIZZLE_64B (2)`、`SWIZZLE_128B (3)`，并与 TMA / WGMMA / TCGEN05 硬件描述符一一对应：
   - `ByteWidth()`：`o == 0 ? 1 : (16 << o)` → `1 / 32 / 64 / 128` 字节；
   - `WgmmaLayoutType()`：`o == 0 ? 0 : 4 - o` → `0 / 3 / 2 / 1`；
   - `Tcgen05LayoutType()`：`o == 0 ? 0 : 2 * (4 - o)` → `0 / 6 / 4 / 2`；
   - `SmemAlignment()`：`128 << o` → **`128 / 256 / 512 / 1024` 字节基地址对齐**（注释明确警示：若基地址未落在「Swizzle 字节宽 × 8 行」周期边界上，硬件会带相位偏移做异或，导致**静默数据错误**）`[A]`。

4. **Layout 推理与 Tile Op 物理化（`layout_inference.cc` / `lower_tile_op.cc`）** `[A]`
   - `src/transform/layout_inference/layout_inference.cc`（结合 `layout_cost_model.cc` 与 `parallel_loop_layout_validator.h`）在闭合作用域内推理各 `Fragment` 与 `shared` Buffer 的分布映射，注释特别强调**按逻辑存储比特数（`dtype.bits() * dtype.lanes()`）而非字节数**计算别名关系，以正确处理 sub-byte 类型（如 FP4 `float4_e2m1fn`）`[A]`；
   - `src/transform/lower_tile_op.cc` 的 `makeBufferWithLayout`（L43–L104）把 `"local.fragment"` 重写为普通 `"local"` 物理数组；若目标为 Shared Buffer，则要求编译期常量 extent，并在缓冲体积大于 layout 输出体积时自动在前置维度插入 `replicate_extent = buffer_extent / layout_extent` `[A]`。

5. **Hopper/Blackwell 同步与代码生成（`lower_hopper_intrin.cc` / `codegen_cuda.h`）** `[A]`
   - `src/cuda/transform/lower_hopper_intrin.cc` 收集 TMA 描述符初始化（写入 `tma_descriptor_args` 属性），并将 `l2_persistent_map` 编译为 Host 侧 `tvm_cuda_stream_set_access_policy_window` / `reset` 调用；
   - `CodeGenTileLangCUDA`（`src/cuda/codegen/codegen_cuda.h` L23–L50）继承自 `CodeGenTileLangCBase`，负责发射 `__launch_bounds__`（配合 `T.annotate_min_blocks_per_sm`）、向量化加载/存储（`GetVecLoad` / `PrintVecStore`）、`CastFromTo` 以及内联 `tl_templates/cuda/*.h` 模板；
   - 尾部通过 `InjectFenceProxy`（async proxy 可见性）、`ThreadSync(["shared", "shared.dyn"])`、`InjectTcgen05Fence`（SM100 TMEM 同步）、`AnnotateWarpGroupRegAlloc`（`setmaxnreg`）与 `PersistThreadblock` 完成最终合法化 `[A]`。

### 3.3 TileLang vs 原生 CUDA vs Triton 深度架构对比与选型决策矩阵

| 对比维度 | **TileLang (`tile-ai/tilelang`)** | **原生 CUDA / PTX / CUTLASS**（如 `DeepGEMM`、`FlashMLA`） | **Triton** |
| --- | --- | --- | --- |
| **抽象层级** | 显式 3 层存储（Global / SMEM / Fragment）+ Tile 算子原语 + 可选显式 `T.annotate_layout` `[A]` | 完全贴近硬件：Warp / Lane / 寄存器 / `asm volatile` PTX / TMA 描述符 / `wgmma`/`tcgen05` | 隐式 2D Block 级 tensor，寄存器与 SMEM 布局基本由编译器全自动托管 |
| **布局控制力** | **高**：可手写 `forward_fn`（如 `per_block_cast_cuda.py` 的 `amax_forward_fn`），也可交给 `LayoutInference` `[A]` | **极限**：每条 `ldmatrix`、Bank 偏移、寄存器分配与 SASS 排布均可精确雕琢 | **低**：难以显式指定 per-thread 归约布局或非对称 Warp 角色分工 |
| **Warp 专职化 & 异构 Warp** | **原生支持**：既支持编译器自动 WS，也支持 `if tid < 32:` 显式切分（如 `mhc/pre_big_fuse_cuda.py` 96 线程非对称分工）`[A]` | **完全自由**：支持任意精细的 Producer/Consumer、Issue/SF Warp 专职化 | 较弱：通常假设同构 CTA，难以直接表达异构 Warp 分工 |
| **跨硬件后端** | **强**：同一套生态原生支持 CUDA (SM80–SM100)、CuTeDSL、Ascend (AscendC/PTO)、ROCm、Metal、WebGPU、CPU `[A]` | **无**：CUDA 与 Ascend/CANN 需完全重写 | 主流集中于 NVIDIA/AMD，Ascend 生态适配较弱 |
| **底层指令/特性** | 支持 TMA、WGMMA、TCGEN05 (2CTA)、`cp.async`、PDL (`pdl_sync`/`pdl_trigger`)、FP8/FP4 `[A]` | 可使用最新未封装 PTX（如自定义 `cluster` 同步、GDAKI doorbell、特定 SASS 调度） | 主要依赖标准 LLVM/PTX lower，新硬件特性接入滞后 |
| **编译/调试/迭代成本** | **低–中**：Python 撰写，支持输出可读 CUDA C++ 源码（`kernel_source`）与 `LayoutVisual`，易于对照 `nvcc` 调优 `[A]` | **极高**：模板元编程复杂、编译慢、调优周期长，但极致场景收益无可替代 | **最低**：上手最快，适合常规 elementwise / softmax / 简单融合 |
| **典型适用边界 `[D]`** | 访存密集/中等复杂度融合算子、需要**精细布局或非对称 Warp**、或需 **CUDA+Ascend 双后端同步维护** | 算力受限且决定系统天花板的核心算子（FP8/FP4 Grouped GEMM、FlashMLA / CSA2 Attention、NCCL GIN RDMA 通信核） | 早期原型验证、简单标准算子、无需跨昇腾/无需异构 Warp 的通用业务算子 |

**工程选型决策矩阵 `[D]`**：

- **选 Triton**：快速验证数学正确性、常规逐元素/归约算子、单 NVIDIA 后端、无极致延迟或非对称 Warp 诉求。
- **选 TileLang（`TileKernels` / `tilelang_ops`）**：
  1. 访存密集型融合算子（量化、SwiGLU、RoPE、mHC、Engram Gate/Hash、MoE TopK Gate、Sampling）；
  2. 需要显式控制向量化宽度、SMEM/Register 分配、PDL 早触发、或小规模异构 Warp 协作；
  3. 必须在 **NVIDIA SM90/SM100 与 Huawei Ascend 950** 双后端同步交付且共享工程规范。
- **必须下沉到原生 CUDA / PTX（`DeepGEMM` / `FlashMLA` / `DeepEP`）**：
  1. 决定模型端到端 MFUs 的极限计算核（需精准排布 `tcgen05`/`wgmma`、2CTA multicast、微秒级 Persistent Scheduler 与自定义 SASS 指令顺序）；
  2. 涉及 GPU 发起的 RDMA/NVLink 硬件协议（如 `DeepEP` 的 NCCL GIN / GDAKI doorbell）；
  3. 高度依赖运行时变长异步硬件协作、DSL 无法表达无死锁控制流或特殊寄存器分配的极端算子。

---

## 4. 数学公式与张量维度演进

以下 4 个公式对应第 6 节逐行精读的 4 个 `TileKernels` CUDA 算子 `[A][D]`。

### 4.1 `per_block_cast_cuda`：块级量化与 `amax_forward_fn` 映射

给定输入 $X \in \mathbb{R}^{T \times H}$ 与块大小 $(B_m, B_k) = (32, 32)$：

$$a_{r,c} = \max_{\substack{0 \le u < B_m \\ 0 \le v < B_k}} \left| X_{r B_m + u,\, c B_k + v} \right|, \quad s_{r,c} = \text{EncodeSF}(a_{r,c}), \quad \hat{X}_{r B_m + u,\, c B_k + v} = \text{Cast}\!\left(X_{r B_m + u,\, c B_k + v} \cdot s_{r,c}^{-1}\right)$$

在单个 Threadblock（`num_threads = 256`, `num_elements_per_block = 8192`）中：
- `block_m = 32`，`block_k = max(32, 8192 // 32) = 256`，即每个 CTA 处理 **1 行 × 8 个量化块**（`num_sf_rows_per_block = 1`, `num_sf_cols_per_block = 8`, `num_sf_per_block = 8`）`[A]`；
- 向量化宽度 $V = \text{get\_best\_vectorize\_size}(\text{dtype}) = (16\text{ if SM<10 else }32) / \text{bytes}$：对 BF16（2 B）而言，SM90 上 $V = 8$（128-bit `ld.global.v4.u32`），SM100 上 $V = 16$（256-bit 宽加载）`[A]`；
- 每个 SF 块沿列方向的线程数 $t_{\text{tok}} = B_k / V$（SM90 BF16 下为 $32 / 8 = 4$）；`amax_forward_fn(i, j, k)` 将第 $(i, j)$ 个 SF 块内的 32 个逻辑归约槽映射到持有该量化块数据的 32 个物理线程（`k // 4` 跨 8 个 Warp，`k % 4` 选定 Warp 内连续 4 个 lane），使 `x_fragment` 加载与 `amax_reducer` 局部归约完全对齐，随后由 TileLang 的 `T.reduce_max` 自动插入跨线程归约与广播 `[A][D]`。

### 4.2 `moe_topk_gate_forward_cuda`：`sqrt_softplus` 与 Warp-per-Token 路由

对每个 Token 的专家 logits $\mathbf{z} \in \mathbb{R}^{E}$（$E = \text{num\_routed\_experts}$）：

$$s_e = \sqrt{\operatorname{softplus}(z_e)} = \begin{cases} \sqrt{z_e}, & z_e > 20 \\ \sqrt{\ln(1 + e^{z_e})}, & z_e \le 20 \end{cases}$$

$$I_K = \operatorname{TopK}_{e \in [0,E)}\!\left(s_e + b_e\right), \quad w_k = \frac{s_{I_k}}{\left(\sum_{j=0}^{K-1} s_{I_j}\right) + 10^{-20}} \cdot \gamma_{\text{route}}$$

- 每个 Block 含 `num_warps = 2`（64 线程），每 Warp（32 线程）独占 1 个 Token；
- 向量化加载 `num_vectorize = 4`（128-bit FP32），每线程持有的专家槽位为 `align(ceil_div(E, 32), 4)`；
- 选出的 Top-K 索引若存在冗余专家映射表 `to_physical_map`，则按确定性哈希选取物理副本：`duplicate_idx = (ep_rank + global_token_idx * 23333) % logical_count[e]` `[A]`。

### 4.3 `mhc_pre_big_fuse_cuda`：Partial 归约 + Sinkhorn + `pre_mix` 流式融合

设残差流数 $n = \text{mhc\_mult}$（DeepSeek-V4.1-Flash 中 $n = 4$），拼接参数维 $3n_{\text{all}} = \text{mhc\_mult3}$（典型 $n + n + n^2 = 4 + 4 + 16 = 24$），Split-K 份数 $S = \text{n\_splits} = 16$：

$$r = \left(\frac{1}{n H} \sum_{s=0}^{S-1} \text{sqrsum}_{s,t} + \epsilon_{\text{rms}}\right)^{-1/2}, \quad \mathbf{m} = r \cdot \sum_{s=0}^{S-1} \text{mul}_{s,t,:}$$

- **Pre/Post 混合向量**：$\mathbf{h}_{\text{pre}} = \sigma(\mathbf{m}_{0:n} \cdot \alpha_0 + \mathbf{b}_0) + \epsilon_{\text{pre}}$，$\mathbf{h}_{\text{post}} = \sigma(\mathbf{m}_{n:2n} \cdot \alpha_1 + \mathbf{b}_1) \cdot \gamma_{\text{post}}$；
- **Comb 矩阵 Sinkhorn-Knopp**：初始行 Softmax + $\epsilon_{\text{sk}}$，随后交替执行列归一与行归一（首轮后迭代 `sinkhorn_repeat - 1` 次）`[A]`；
- **流式加权输入**：$Y_{t,h} = \sum_{m=0}^{n-1} h_{\text{pre}, m} \cdot R_{t, m, h}$，按 `hidden_block` 分块双缓冲（`num_stages=2`）计算 `[A]`。

### 4.4 `rope_cuda`：复数旋转与双布局变换

对位置 $p$、头 $h$ 的第 $d \in [0, D/2)$ 对分量 $(x_1, x_2)$：

$$\begin{pmatrix} x'_1 \\ x'_2 \end{pmatrix} = \begin{cases} \begin{pmatrix} x_1 \cos\theta - x_2 \sin\theta \\ x_1 \sin\theta + x_2 \cos\theta \end{pmatrix}, & \text{conjugate} = \text{False} \\ \begin{pmatrix} x_1 \cos\theta + x_2 \sin\theta \\ -x_1 \sin\theta + x_2 \cos\theta \end{pmatrix}, & \text{conjugate} = \text{True} \end{cases}$$

其中：
- 若 `interleaved=True`，一对分量相邻存储于 $(2d, 2d+1)$，向量化加载宽度为 `2 * vec = 8`；
- 若 `interleaved=False`，一对分量位于 $(d, d + D/2)$，两段各自做宽度 `vec = 4` 的向量化加载；
- **线程-头-Token 自适应映射**：`threads_per_head = (D/2) // 4`，`pairs_per_step = threads * 4`，`heads_per_thread = ceil(nheads * D/2 / pairs_per_step)` 与 `tokens_per_cta = max(1, pairs_per_step // (nheads * D/2))` 严格互斥，兼顾大头数与小头数场景 `[A]`。

---

## 5. 真实源码定位

本章引用的三个上游仓库固定 Commit SHA（均取自 `sources/commits.json`）`[A]`：
- **`tilelang`**：`tile-ai/tilelang` @ `66134e0e2dd8b3b03f62b454f4d98403036c3dcf`
- **`TileKernels`**：`deepseek-ai/TileKernels` @ `370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18`
- **`DeepInfer`**：`deepseek-ai/DeepInfer` @ `cdd32f0ce5827ccdb817745d961d27c5353ec61e`

### 表 1：`tilelang` 编译器核心源码定位 `[A]`

| 模块 | 文件路径与永久链接 | 关键内容 |
| --- | --- | --- |
| 编译入口 | [tilelang/engine/lower.py#L109-L250](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/engine/lower.py#L109-L250) | `lower_to_host_device_ir`、`host_codegen`、`device_codegen`、`_lower_with_context_impl` |
| CUDA 管线 | [tilelang/cuda/pipeline.py#L68-L297](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/cuda/pipeline.py#L68-L297) | `CUDAPassPipelineBodyPrologue`、`CUDAPassPipelineBody`、`CUDA_PIPELINE` |
| Ascend 管线 | [tilelang/ascend/pipeline.py#L37-L219](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/ascend/pipeline.py#L37-L219) | `AscendPassPipelineBody`、`ascend_pipeline`（含 AscendC/PTO 分支） |
| 语言门面 | [tilelang/language/\_\_init\_\_.py](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/language/__init__.py) | 默认重导出 `tilelang.cuda.language` 作为 `T` |
| 内存分配 | [tilelang/language/allocate.py#L49-L120](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/language/allocate.py#L49-L120) | `alloc_shared`、`alloc_local`、`alloc_fragment`、`alloc_var` |
| 循环原语 | [tilelang/language/loop.py#L13-L120](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/language/loop.py#L13-L120) | `Parallel`、`Persistent`、`Pipelined` |
| 注解原语 | [tilelang/language/annotations.py#L31-L120](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/language/annotations.py#L31-L120) | `use_swizzle`、`annotate_layout`、`annotate_min_blocks_per_sm` |
| Copy / GEMM | [copy_op.py#L59-L100](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/language/copy_op.py#L59-L100) / [gemm_op.py#L38-L120](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/language/gemm_op.py#L38-L120) | `T.copy`、`T.gemm` 区域校验与 `tl.region` 封装 |
| Swizzle 模式 | [src/layout/swizzle_mode.h#L26-L90](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/layout/swizzle_mode.h#L26-L90) | `WgmmaLayoutType`、`Tcgen05LayoutType`、`SmemAlignment` |
| 流水线规划 | [src/transform/pipeline_planning.cc#L37-L100](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/transform/pipeline_planning.cc#L37-L100) | `BufferRegionCollector` 收集读写区域与 TMA 拷贝特征 |
| 布局推理 | [src/transform/layout_inference/layout_inference.cc#L53-L100](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/transform/layout_inference/layout_inference.cc#L53-L100) | bit 级别名计算、`FragmentReferencesForeignVars` |
| Tile Op 降低 | [src/transform/lower_tile_op.cc#L43-L111](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/transform/lower_tile_op.cc#L43-L111) | `makeBufferWithLayout` 将 Fragment 转 `local` 并处理 SMEM 复制维度 |
| Copy 指令选择 | [src/cuda/op/copy_analysis.cc#L740-L870](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/cuda/op/copy_analysis.cc#L740-L870) | `SelectCopyInstForLowering` / `ClassifyWarpSpecializedCopy` |
| GEMM 指令选择 | [src/cuda/op/gemm.cc#L391-L445](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/cuda/op/gemm.cc#L391-L445) | `tcgen05` > `wgmma` > `fma` > `mma` 选择与 Warp 划分 |
| Hopper 内建降低 | [src/cuda/transform/lower_hopper_intrin.cc#L29-L100](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/cuda/transform/lower_hopper_intrin.cc#L29-L100) | TMA 描述符收集、`l2_persistent_map` 策略窗口注入 |
| CUDA Codegen | [src/cuda/codegen/codegen_cuda.h#L23-L50](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/cuda/codegen/codegen_cuda.h#L23-L50) | `CodeGenTileLangCUDA` 接口定义 |
| TMA 模板 | [src/tl_templates/cuda/copy_sm90.h#L11-L50](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/tl_templates/cuda/copy_sm90.h#L11-L50) | `CacheHintSm90`、`tma_load`、`tma_load_multicast` PTX |

此外，本机目录核实的 `src/cuda/transform/` 重要 Pass 还包括：`annotate_device_bound_tma_copies.cc`、`auto_schedule.cc`、`materialize_ws_schedule.cc`、`producer_consumer_ws.cc`、`lower_blackwell_2sm.cc`、`lower_shared_tmem.cc`、`lower_shared_barrier.cc`、`fuse_mbarrier_arrive_expect_tx.cc`、`lower_ldg_stg.cc`、`lower_pdl.cc`、`inject_fence_proxy.cc`、`inject_tcgen05_fence.cc`、`annotate_warp_group_reg_alloc.cc`、`persist_threadblock.cc`；`src/tl_templates/cuda/instruction/` 含 `mma.h`、`mma_block_scale.h`、`mma_sm70.h`、`mma_sp.h`、`wgmma.h`、`wgmma_sp.h`、`tcgen05mma.h`；`src/cuda/codegen/` 同时提供 `codegen_cuda.cc` 与 `codegen_cutedsl.cc` `[A]`。

### 表 2：`TileKernels/tile_kernels/` 完整子目录与双后端组织 `[A]`

仓库根目录 `tile_kernels/` 共包含 9 个功能子目录与顶层配置（`config.py`、`utils.py`）：

| 子目录 | 文件数 | 代表算子与双后端结构（`*_kernel.py` / `*_cuda.py` / `*_asc.py`） |
| --- | :---: | --- |
| `engram/` | 20 | `engram_fused_weight`、`engram_gate_fwd`、`engram_gate_bwd`、`engram_grad_w_reduce`、`engram_hash`、`engram_sinkhorn`（各含三件套）+ `utils.py` |
| `mhc/` | 29 | `expand`、`head_compute_mix`、`multilayer_recompute`、`norm_fn`、`post`、`pre_apply_mix`、`pre_big_fuse`、`pre_split_mixes`、`sinkhorn`（各含三件套）+ `common_asc.py` |
| `moe/` | 14 | `moe_topk_gate_forward`、`moe_topk_gate_backward`、`normalize_weight`、`topk_gate`（各含三件套）+ 跨后端共享 `sqrt_softplus.py` |
| `quant/` | 42 | `per_block_cast`、`per_block_cast_lossless`、`per_token_cast`、`per_token_cast_and_cast_back`、`per_channel_cast`、`cast`、`cast_back`、`batched_transpose_weight_sf`、`norm_forward`/`norm_backward`、`swiglu_forward`/`swiglu_backward` + `common.py`、`rstd.py`、`stochastic_rounding.py`、`templates_cuda.py`、`types.py` |
| `rand/` | 4 | `randn_kernel.py`、`randn_asc.py`、`seed.py`、`__init__.py` |
| `transform/` | 4 | `rope_kernel.py`、`rope_cuda.py`、`rope_asc.py`、`__init__.py` |
| `modeling/` | 3 | `engram/engram_gate.py`（高层 `torch.autograd.Function` 封装） |
| `torch/` | 10 | 纯 PyTorch 参考实现：`cast.py`、`engram.py`、`mhc.py`、`moe.py`、`norm.py`、`reduce_fused.py`、`rope.py`、`swiglu.py`、`topk.py` |
| `testing/` | 15 | `bench.py`、`generator.py`、`moe.py`、`numeric.py`、`precompile.py`、`quant.py` 及 `pytest/` 插件集 |

### 表 3：`DeepInfer/deepinfer/model_executor/layers/tilelang_ops/` 私有算子简述 `[A]`

`DeepInfer` 在 `tilelang_ops/` 下维护了两套镜像后端目录：**`cuda/`（35 个文件）** 与 **`asc/`（34 个文件）**，由 [ops.py#L1-L35](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/ops.py#L1-L35) 根据 `PLATFORM.tilelang_ops_backend` 自动导入并导出所有 `*_tl` 工厂函数。代表性私有算子包括：

- **`asc/kv_quant.py`**（[L1-L70](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/kv_quant.py#L1-L70)）：**仅存在于 `asc/` 后端**，提供纯寄存器级 Ascend SIMD BF16→FP4/FP8 量化原语（如 `build_reciprocal_table` 单向量寄存器倒数查表、`make_kv_scale_impl`），由 `store_kv_cache` 与 `fused_transform` 复用；CUDA 侧对应极简的 [cuda/quant.py#L1-L9](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/quant.py#L1-L9)（`ue8m0_exp_scale` 位操作宏）。
- **`cuda/candidate_blocks.py`**（[L1-L70](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/candidate_blocks.py#L1-L70)）：面向稀疏注意力（CSA2/MLA）块级筛选的 `candidate_block_max_tl`，启用 `TL_ENABLE_LOWER_LDGSTG`、PDL 以及 `T.alloc_reducer(..., op="sum", replication="all")` 计算跨请求组的任务前缀偏移。
- **`cuda/swa_index.py`**（[L1-L70](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/swa_index.py#L1-L70)）：将压缩后的滑动窗口四元组 `pivots [n, 4]` 展开为稠密索引矩阵（`expand_swa_index_tl`），或单核融合 Context Parallel 地址重映射（`expand_swa_index_remap_tl`）。
- **`cuda/fused_sample.py`**（[L1-L70](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py#L1-L70)）：融合 LSE、Top-K/Radix 直方图（`RADIX_BITS = 8` 或 `11`）与投机解码拒绝采样的 `fused_sample_tl`；显式关闭 Warp 专职化与 TMA 降低（`TL_DISABLE_WARP_SPECIALIZED`、`TL_DISABLE_TMA_LOWER`），当 `vocab_size <= 1024` 时走单次启动（`single_launch`）避免额外 Launch 开销。
- 其余引擎专用模块涵盖 KV Cache 读写（`store_kv_cache`、`load_paged_kv_cache`、`get_kv_index`、`kv_index_cat`、`state_cache`）、投机解码与 Engram ZOS 元数据（`prepare_v4_decode_metadata`、`prepare_verification_input`、`gather_engram_tokens_zos`、`gather_input_ids_zos`、`store_mtp_info`、`schedule_mtp_varlen`）及 EPLB 调度（`eplb_schedule`、`update_eplb_step`）`[A]`。

---

## 6. 逐行中文源码注释与深度解剖

### 6.1 块级量化：[quant/per_block_cast_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/per_block_cast_cuda.py#L1-L141) `[A]`

```python
# 关闭 Warp 专职化与数据竞争检查：纯 Register-only 归约核，无需 TMA/Producer-Consumer 拆分
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def get_per_block_cast_kernel_cuda(
    hidden: int, in_config: CastInputConfig, out_config: CastOutputConfig,
    sf_only: bool = False, cast_only: bool = False, use_pdl: bool = False,
):
    num_threads = 256
    num_elements_per_block = 8192

    # SM90: 16B / dtype.bytes (BF16->8); SM100: 32B / dtype.bytes (BF16->16)
    num_vectorize = get_best_vectorize_size(in_config.dtype)
    num_per_tokens, num_per_channels = out_config.sf_block  # 当前实现断言为 (32, 32)
    block_k = max(num_per_channels, num_elements_per_block // num_per_tokens)  # 256
    block_m = num_per_tokens                                                   # 32
    num_repeat_rows = num_threads * num_vectorize // block_k  # SM90: 8行; SM100: 16行
    num_sf_rows_per_block = block_m // num_per_tokens         # 1
    num_sf_cols_per_block = block_k // num_per_channels       # 8
    num_sf_per_block = num_sf_rows_per_block * num_sf_cols_per_block  # 8

    # 关键映射函数：把逻辑 (i, j, k) 映射到 (thread_id, local_idx)
    # 使同一个 32x32 量化块内的元素在 x_fragment 与 amax_reducer 间零重排对齐（跨 8 个 Warp × 每 Warp 4 线程）
    def amax_forward_fn(i: int, j: int, k: int):
        num_threads_per_token = num_per_channels // num_vectorize
        return (
            j * num_threads_per_token
            + k // num_threads_per_token * (block_k // num_vectorize)
            + k % num_threads_per_token,
            i,
        )

    @T.macro
    def transform_fragment(x_fragment, out_sf, pid_x, pid_y, sf_inv_fragment):
        if not cast_only:
            # amax_reducer 按 (1, 8, 32) 分配，replicate=1 -> 每线程保留 1 个局部 max
            amax_reducer = T.alloc_fragment((num_sf_rows_per_block, num_sf_cols_per_block, num_threads // num_sf_per_block), in_config.dtype)
            # amax_fragment 按 replicate=32 复制 -> 归约结果广播到该量化块的全部 32 个线程
            amax_fragment = T.alloc_fragment((num_sf_rows_per_block, num_sf_cols_per_block), T.float32)
            T.annotate_layout({
                amax_reducer: T.Fragment(..., replicate=1, forward_fn=amax_forward_fn),
                amax_fragment: T.Fragment(..., replicate=num_threads // num_sf_per_block, forward_fn=amax_forward_fn),
            })
            T.clear(amax_reducer)
            for i, j in T.Parallel(block_m, block_k):
                block_offset = (i % (num_threads * num_vectorize // block_k) * num_per_channels + j % num_per_channels) // num_vectorize
                amax_reducer[i // num_per_tokens, j // num_per_channels, block_offset] = T.max(
                    amax_reducer[i // num_per_tokens, j // num_per_channels, block_offset],
                    T.abs(x_fragment[i, j]),
                )
            # 沿 dim=2 (32 个线程槽) 归约 max 并按 replicate=32 广播回所有相关线程；
            # SM90 BF16 下跨 8 个 Warp，由 TileLang 自动 Lower 为 Warp Shuffle + 轻量级 SMEM 归约
            T.reduce_max(amax_reducer, amax_fragment, dim=2)
            for i, j in T.Parallel(num_sf_rows_per_block, num_sf_cols_per_block):
                sf, sf_inv = get_sf_and_inv(amax_fragment[i, j], out_config, sf_inv_dtype)
                store_sf(out_sf, sf, pid_x * num_sf_rows_per_block + i, pid_y * num_sf_cols_per_block + j, out_config)
                sf_inv_fragment[i, j] = sf_inv
```

**深度解剖**：
1. **为何源码层完全不写 `T.alloc_shared`？** 通过 `x_fragment` 的行主序连续向量化 `forward_fn`（L107–L113）与 `amax_forward_fn`（L47–L49）精确对齐，每个量化块的元素在加载进寄存器时即完成与 `amax_reducer` 的一一对应，源码无需手工搬运 SMEM；跨 Warp 的 `dim=2` 归约与广播完全交给 TileLang 的 `T.reduce_max` Lowering 自动生成（SM90 BF16 下需 4-lane Warp 归约 + 8-Warp SMEM 交换）`[A][D]`。
2. **看似重复的 `if/else`（L122–L136）绝非笔误**：源码注释明确指出——*"Move the `if` statements to the top level to improve SASS code generation."*（将边界判断提升至最外层以改善 SASS 代码生成）。满 Tile（`if` 分支）中编译器可完全静态消除所有越界谓词，生成紧凑的无分支向量化 LDG/STG 指令流，而尾部 Tile（`else` 分支）独立保留边界保护 `[A]`。
3. **PDL（Programmatic Dependent Launch）支持**：开启 `use_pdl` 时在核首 `T.pdl_sync()`、核尾 `T.pdl_trigger()`，允许 Hopper/Blackwell 硬件把前后核的重叠启动延迟压到极低 `[A]`。

---

### 6.2 MoE Top-K 门控：[moe/moe_topk_gate_forward_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/moe_topk_gate_forward_cuda.py#L1-L293) `[A]`

```python
@T.macro
def warp_reduce_sum(x: T.Ref):
    for i in T.unroll(0, 5):
        x += T.shfl_xor(x, 1 << (4 - i))  # 5 步蝴蝶归约，覆写全 32 lane

@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_OUT_OF_BOUND_WARNING: True,
        # 关键！因为 scores_wo_bias_shared 按 token_idx(即 warp_id) 隔离，跨 warp 无数据共享，
        # 关闭 ThreadSync 避免发射多余的 __syncthreads()
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
```

核心执行段（L82–L289）的 4 个关键工程设计：

1. **Warp 独占 Token 与早退**：`threads=64`（2 Warps），`token_idx = thread_idx // 32`，`lane_idx = thread_idx % 32`。对越界 Token（L87–L90）与 `mask=0` 的 Padding Token（L109–L120）立即执行 `T.pdl_trigger()` + `T.thread_return()`，避免无意义访存；若开启 `force_random`（L136–L187），利用 TileLang 内建 `T.rng_init` / `T.rng_rand()` 生成无重复 Top-K 索引，并用 `T.match_any_sync` 做设备端唯一性断言 `[A]`。
2. **向量化加载 + `sqrt_softplus` 双后端差异**：L190–L219 使用 `T.vectorized(4)` 连续读取 `logits` 与 `bias`/`image_bias`（按 `is_image_token` 区分视觉偏置），做 `T.isfinite` 断言后调用 `sqrt_softplus_forward_cuda`（`T.sqrt(T.Select(x > 20.0, x, T.log1p(T.exp(x))))`，见 [sqrt_softplus.py#L23-L25](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/sqrt_softplus.py#L23-L25)）。对比 Ascend 后端 `sqrt_softplus_forward_asc`（[L29-L100](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/sqrt_softplus.py#L29-L100)），昇腾版因 SIMD 指令集差异手写了 8 阶 Horner 多项式 `_horner_Pt` 与 Newton-Raphson + FMA 残差精化 `_vsqrt_rne`，体现了「统一算法语义、因地制宜特化微内核」的跨平台哲学 `[A]`。
3. **为何保留 `scores_wo_bias_shared`？**：Top-K 选择使用**加偏置**分数 `scores_local`（在寄存器中逐轮取最大并用 `previous_winner_idx` 屏蔽已选专家），但最终归一化权重必须使用**无偏置**原始分数 `scores_wo_bias`。若把 `scores_wo_bias` 放在寄存器局部数组并按动态 `topk_idx_var` 读取，会触发严重的 **local memory spill**；因此该核只把它写入本 Warp 独占的 SMEM 行 `scores_wo_bias_shared[token_idx, expert_idx]`，执行轻量级 `T.sync_warp()`（而非 CTA 级 `__syncthreads()`），最后仅由 `lane_idx < num_topk` 从 SMEM 查回各自 winner 的原始分数 `[A]`。
4. **Tie-break 确定性归约与物理专家映射**：L239–L244 的 5 步 `T.shfl_xor` 比较规则为 `other_score > winner_score or (other_score == winner_score and other_idx < winner_idx)`，确保并列最高分时严格选下标更小的专家；L249–L250 只让 `lane_idx == k` 的线程保存自己的 `topk_idx_var`（源码注释明确指出：避免动态索引的 per-thread 数组落入 local memory）；最后通过 `warp_reduce_sum` 求和并乘 `routed_scaling_factor`，若有 `to_physical_map` 则完成冗余副本哈希映射 `[A]`。

---

### 6.3 异构 Warp 融合：[mhc/pre_big_fuse_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_big_fuse_cuda.py#L1-L138) `[A]`

```python
_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,  # 激进寄存器分配提示
    tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: True,     # 避免过度宽加载拉高寄存器压力
}

with T.Kernel(num_tokens, threads=96) as pid:  # 1 Token / Block，非对称 3 Warps!
    mixes_shared = T.alloc_shared(mhc_mult3, T.float32)

    # 阶段 1：仅 Warp 0 (tid < 32) 规约 Split-K partials 并做 RMSNorm，写入 mixes_shared
    if T.get_thread_binding() < 32:
        ...
        for i_split in T.serial(n_splits):
            rms[0] += gemm_out_sqrsum[i_split, pid]
        rms[0] = T.rsqrt(rms[0] / (mhc_mult * hidden_size) + rms_eps)
        for j in T.Parallel(mhc_mult3):
            ...
            mixes[j] *= rms[0]
        T.copy(mixes, mixes_shared, disable_tma=True)

    # 阶段 2（并发分叉！）：
    if T.get_thread_binding() < 32:
        # Warp 0 独占：计算 post_mix 与 comb_mix，并运行 Sinkhorn-Knopp (首轮 softmax + repeat-1 轮交替归一)
        cm = T.alloc_fragment((mhc_mult, mhc_mult), T.float32)
        ...
        for _ in T.serial(sinkhorn_repeat - 1):
            T.reduce_sum(cm, row_sum, dim=1)
            ...
            T.reduce_sum(cm, col_sum, dim=0)
            ...
        for j, k in T.Parallel(mhc_mult, mhc_mult):
            comb_mix[pid, j * mhc_mult + k] = cm[j, k]
    else:
        # Warp 1 & 2 (64 线程) 并行：计算 pre_mix_shared，然后双缓冲流水线扫描整个 residual hidden 维！
        pre_mix_shared = T.alloc_shared(mhc_mult, T.float32)
        ...
        for i0_h in T.Pipelined(hidden_size // hidden_block, num_stages=2):
            xs = T.alloc_shared((mhc_mult, hidden_block), x_dtype)
            xl = T.alloc_fragment((mhc_mult, hidden_block), T.float32)
            T.copy(residual[pid, 0, i0_h * hidden_block], xs, disable_tma=True)
            T.copy(xs, xl, disable_tma=True)
            ...
            T.copy(ol, layer_input[pid, i0_h * hidden_block], disable_tma=True)
```

**深度解剖**：这是一个极具教科书意义的**手工异构 Warp 专职化**范例。相比 Sinkhorn 迭代（20 轮 4×4 小矩阵串行归约，纯 **latency-bound**），对 $n \times H$ 残差流的线性混合（纯 **bandwidth-bound**）只需要 `pre_mix`（4 个标量）即可开跑，根本不需要等 `post_mix` 和 `comb_mix` 算完！于是作者只开 **3 个 Warp（96 线程）**：
- **Warp 0** 在算完 `mixes_shared` 后（TileLang `ThreadSync` 自动插入 CTA 级同步确保 Warp 1/2 可见 `mixes_shared` `[D]`），立刻独自跑完 `post_mix` 与 `sinkhorn_repeat` 次迭代；
- **Warp 1 & 2（64 线程）** 同时并行以 `T.Pipelined(num_stages=2)` 双缓冲把 `residual` 搬入 `xs`→`xl`，流式输出 `layer_input`。两条关键路径彻底重叠！`disable_tma=True` 则因为单 Token 切片较小，直接走 `cp.async`/SIMT 向量搬运比建立 TMA 描述符更划算 `[A][D]`。

---

### 6.4 旋转位置编码：[transform/rope_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/transform/rope_cuda.py#L1-L132) `[A]`

```python
vec = 4
threads_per_head = half_dim // vec                          # D=64->8, D=128->16
threads = max(nheads, half_dim) // threads_per_head * threads_per_head
pairs_per_step = threads * vec
heads_per_thread = max(1, (total_pairs + pairs_per_step - 1) // pairs_per_step)
tokens_per_cta = max(1, pairs_per_step // total_pairs)      # 与 heads_per_thread 互斥
can_early_trigger_pdl = total_pairs >= 1024                 # 大头数时写回前提前 trigger 下一个核！
```

核心亮点（L59–L130）：
1. **零 Shared Memory + `T.assume` 对齐提示**：L60 的 `T.assume(x_stride_b % (vec * 2) == 0)` 让编译器放心生成 128-bit/64-bit 向量化访存；所有中间数据全在 `T.alloc_local` 寄存器中（`x_local`、`first_local`、`second_local`、`cos_sin_local`）`[A]`。
2. **延迟隐藏顺序**：在 L82–L84 先向量化预取 `cos_sin_cache` 到寄存器，**之后**才调用 `T.pdl_sync()`（L86–L87）等待前驱核完成对 `x` 的写入——这意味着**与前驱核无依赖的 `cos_sin_cache` 读取被完全提前并隐藏在了 PDL 同步窗口内** `[A][D]`！
3. **精度保持与早触发 PDL**：旋转计算使用 `T.ieee_fmaf`（防止 BF16/FP32 融合误差），并且在 `total_pairs >= 1024` 时于**全局写回之前**提前 `T.pdl_trigger()`（L116–L117），让后继核的 Prologue 与本核 Epilogue 重叠 `[A]`。

---

## 7. 执行流程与内存布局

### 7.1 四大代表算子 GPU 资源与访存特征汇总 `[A][D]`

| 算子 | Block 线程数 | SMEM 使用 | 关键寄存器 / Fragment | 向量化宽度 | 同步原语 | PDL 支持 |
| --- | :---: | --- | --- | --- | --- | :---: |
| `per_block_cast_cuda` | 256 (8 Warps) | 源码层 0 B（`T.reduce_max` 跨 Warp 归约由编译器按需生成） | `x_fragment (32×256)`, `amax_reducer`, `amax_fragment`, `sf_inv_fragment` | BF16: 8 (SM90) / 16 (SM100) | 编译器生成（`T.reduce_max` 自动插入归约与同步） | 是（核首/核尾） |
| `moe_topk_gate_forward_cuda` | 64 (2 Warps) | `2 × E × 4 B`（如 E=256→2 KB） | `scores_local`, `bias_local`, `idx_local`（`align(ceil(E/32), 4)`） | FP32: 4 (128-bit) | `T.sync_warp()` + `T.shfl_xor`（关闭 CTA Sync） | 是（含早退路径） |
| `mhc_pre_big_fuse_cuda` | 96 (3 Warps) | `mixes_shared` + `pre_mix_shared` + 2×`xs (n×B_h)` | Warp0: `cm (n×n)`; Warp1-2: `xl`, `ol` | 受 `TL_DISABLE_VECTORIZE_256` 限制（≤128-bit） | `mixes_shared` 处 CTA 同步 + 2-stage 流水同步 | 是（核首/核尾） |
| `rope_cuda` | 自适应（`threads_per_head` 整数倍） | **0 B**（纯寄存器） | `x_local`, `first_local`, `second_local`, `cos_sin_local` | `vec=4`（交错路径 `vec*2=8`） | 无（纯独立线程） | 是（`cos_sin` 后 sync，大核提前 trigger） |

### 7.2 `mhc_pre_big_fuse_cuda` 96 线程异构协作时间轴 `[A][D]`

```mermaid
sequenceDiagram
    participant W0 as Warp 0
    participant S as SMEM
    participant W12 as Warp 1–2
    participant G as 全局内存

    Note over W0,G: 可选 T.pdl_sync()
    W0->>G: 读 GEMM 输出（平方和 + 乘积）
    W0->>W0: RMSNorm 得到 mixes
    W0->>S: 写 mixes_shared
    Note over W0,W12: CTA Barrier：mixes 对 Warp 1–2 可见
    par Warp 0：延迟敏感
        W0->>G: 写 post_mix
        W0->>W0: Sinkhorn-Knopp 归一化
        W0->>G: 写 comb_mix
    and Warp 1–2：带宽密集
        W12->>S: 写 pre_mix_shared
        loop 沿 hidden 维分块，2 级流水
            G-->>S: 异步加载 residual tile
            S->>W12: 读出并转 fp32
            W12->>W12: 按 pre_mix 加权累加
            W12->>G: 写 layer_input
        end
    end
    Note over W0,G: 可选 T.pdl_trigger()
```

### 7.3 `per_block_cast_cuda`（`block_m=32, block_k=256`, BF16, SM90 `V=8`）映射验算 `[D]`

- 每行宽度 `block_k = 256` 元素，按 `V = 8` 个 BF16（16 B）切为 **32 个向量槽**；
- `256` 线程正好覆盖 `256 / 32 = 8` 行/轮，整块 `32` 行需 `32 / 8 = 4` 轮循环；
- 沿列方向 `8` 个量化块（每块宽 32 = 4 个线程）：在每一轮 `8` 行中，恰好是 **4 个列线程 × 8 行 = 32 线程（1 个完整 Warp 的规模）** 对应同一个量化块！
- 注意：`amax_forward_fn`（L47–L49）通过 `j * num_threads_per_token + k // num_threads_per_token * (block_k // num_vectorize) + k % num_threads_per_token` 将这 32 个逻辑归约槽精确绑到实际持有对应 BF16 元素的那 32 个物理线程上；虽然它们在物理 Warp 号上跨了不同行（strided warp lanes），但 TileLang 会按该 `Fragment` 布局自动生成正确的 SMEM/归约代码并完成 `amax` 广播 `[A][D]`。

### 7.4 位/字节级线程与分块映射图：`per_block_cast_cuda.py`（SM90 BF16） `[A][D]`

以下盒绘图按源码 `block_m=32, block_k=256, sf_block=(32,32), num_threads=256, V=8`（BF16 = 2 B，单线程单次向量加载 `8 × 2 B = 16 B` = 128-bit `ld.global.v4.u32`）精确核对生成：

```text
╔════════════════════════════════════════════════════════════════════════════════════════════════╗
║ TileKernels / per_block_cast_cuda.py — 32×256 CTA 分块 (1×8 个 32×32 SF 块) & 8 Warp×4 线程网格║
╚════════════════════════════════════════════════════════════════════════════════════════════════╝

输入 X Tile: shape=(block_m=32, block_k=256), dtype=BF16 (2 B/elem)  =>  单 CTA 负荷 = 8192 elem = 16 KB
单行 256 BF16 = 512 B = 32 个向量槽 (每槽 V=8 BF16 = 16 B) = 恰好 1 个完整 Warp (32 lanes)!

  列坐标:  [  0..31  ] [ 32..63  ] [ 64..95  ] ... [224..255]    <-- 共 8 个 SF 块 (j = 0..7)
  字节偏移: 0B    63B   64B  127B   128B 191B       448B 511B        每块宽 32 BF16 = 64 B = 4 线程
           ┌─────────┬─────────┬─────────┬─────┬─────────┐
  SF j =   │  j = 0  │  j = 1  │  j = 2  │ ... │  j = 7  │   num_threads_per_token = 32 // 8 = 4
  Row 0    │ t0..t3  │ t4..t7  │ t8..t11 │ ... │ t28..31 │   <-- Warp 0 (tid   0.. 31)   local[0..7]
  Row 1    │ t32..35 │ t36..39 │ t40..43 │ ... │ t60..63 │   <-- Warp 1 (tid  32.. 63)   local[0..7]
  Row 2    │ t64..67 │ t68..71 │ t72..75 │ ... │ t92..95 │   <-- Warp 2 (tid  64.. 95)   local[0..7]
  Row 3    │ t96..99 │ t100..  │ ...     │ ... │ t124..  │   <-- Warp 3 (tid  96..127)   local[0..7]
  Row 4    │ t128..  │ ...     │ ...     │ ... │ t156..  │   <-- Warp 4 (tid 128..159)   local[0..7]
  Row 5    │ t160..  │ ...     │ ...     │ ... │ t188..  │   <-- Warp 5 (tid 160..191)   local[0..7]
  Row 6    │ t192..  │ ...     │ ...     │ ... │ t220..  │   <-- Warp 6 (tid 192..223)   local[0..7]
  Row 7    │ t224..  │ t228..  │ ...     │ ... │ t252..  │   <-- Warp 7 (tid 224..255)   local[0..7]
           ├─────────┼─────────┼─────────┼─────┼─────────┤   ─────────────────────────────
  Row 8..15│ 复用同组 tid (num_repeat_rows = 8)           │   Pass 1 -> 寄存器 local[8..15]  (16 B)
  Row 16..23│ 复用同组 tid                                │   Pass 2 -> 寄存器 local[16..23] (16 B)
  Row 24..31│ 复用同组 tid                                │   Pass 3 -> 寄存器 local[24..31] (16 B)
           └─────────┴─────────┴─────────┴─────┴─────────┘
           * 1 个 32×32 SF 块 (2048 B) 恰好由 8 Warp × 4 thread = 32 线程独占!
             每线程持有: 4 行 × 8 BF16 = 32 BF16 (64 B 私有寄存器, local[0..31])

【局部归约 & amax_forward_fn(i=0, j, k) 精确坐标映射 (k = 0..31)】
  tid = j * 4 + (k // 4) * 32 + (k % 4)        [k // 4 ∈ 0..7 选 Warp; k % 4 ∈ 0..3 选 Lane]

  以 SF(0, 0) 为例 (32 个线程跨越 8 个 Warp 的 Lane 0..3，对应 1×32 逻辑归约槽 amax_reducer[0,0,0..31]):
  ┌──────────────────┬──────────────────┬──────────────────┬─────┬──────────────────┐
  │ k= 0.. 3 (Warp0) │ k= 4.. 7 (Warp1) │ k= 8..11 (Warp2) │ ... │ k=28..31 (Warp7) │
  │ tid = 0,1,2,3    │ tid = 32,33,34,35│ tid = 64,65,66,67│ ... │ tid = 224..227   │
  │ 各自 max(|r0,8,  │ 各自 max(|r1,9,  │ 各自 max(|r2,10, │ ... │ 各自 max(|r7,15, │
  │ 16,24| 8 elems)  │ 17,25| 8 elems)  │ 18,26| 8 elems)  │     │ 23,31| 8 elems)  │
  └────────┬─────────┴────────┬─────────┴────────┬─────────┴─────┴────────┬─────────┘
           ▼                  ▼                  ▼                        ▼
   T.reduce_max(amax_reducer, amax_fragment, dim=2)
   [1] Warp 内 4-lane Shuffle 归约 (offset=2,1)  +  [2] 跨 8 Warp 轻量 SMEM 归约与广播
           │
           ▼
   amax_fragment[0, j] (FP32, replicate=32)  ──►  store_sf(out_sf[pid_x, pid_y*8 + j])
   sf_inv_fragment[0, j] (replicate=32)      ──►  x_fragment[i,j] * sf_inv_fragment -> out[...] (零重排!)

注 (SM100 BF16 对照): V=16 (32 B/load) => num_threads_per_token=2, cols_per_row_t=16 (每 Warp 覆盖 2 行),
   num_repeat_rows=16 (仅需 2 轮扫描完 32 行; 每 SF 块仍为 32 线程 = 8 Warp × 4 线程, 每线程 64 B)。
```

### 7.5 非对称 Warp 专职化与双缓冲 SMEM 布局图：`pre_big_fuse_cuda.py`（96 线程） `[A][D]`

以下盒绘图按源码 `threads=96, n_splits=16, T.Pipelined(hidden_size // hidden_block, num_stages=2)` 及典型 DeepSeek-V4.1-Flash 参数 `mhc_mult=4, mhc_mult3=24, x_dtype=BF16 (2 B)` 精确核对（`hidden_block` 记为 `B_h`，以 `B_h=256` 为字节算例 `[D]`）：

```text
╔════════════════════════════════════════════════════════════════════════════════════════════════╗
║ TileKernels / mhc/pre_big_fuse_cuda.py — 96 线程非对称 Warp 专职化 & 双缓冲 SMEM 字节布局图    ║
╚════════════════════════════════════════════════════════════════════════════════════════════════╝

【1. 线程块非对称角色切分与双路径重叠 (with T.Kernel(num_tokens, threads=96) as pid)】

  时间轴 ──►   Phase 1 (串行归约)     Sync          Phase 2 (真·并发异构分叉!)                尾声
             ┌──────────────────────┬──────┬───────────────────────────────────────────────┬───────┐
  Warp 0     │ tid 0..31            │ CTA  │ [延迟敏感路径 / Latency-Bound]                 │       │
  (32 线程)  │ • 累加 sqrsum[0..15] │ Bar- │ • 读 mixes_shared[4..23]                      │       │
             │ • 累加 mul[0..15,24] │ rier │ • 写 post_mix[pid, 0..3] (FP32)               │  pdl  │
             │ • rsqrt -> mixes[24] │ (自动│ • Sinkhorn-Knopp: 4×4 cm Fragment             │trigger│
             │ • copy ->mixes_shared│ 插入)│   首轮 softmax+col + (repeat-1) 轮行列交替归一│ (可选)│
             ├──────────────────────┤      │ • 写 comb_mix[pid, 0..15] (FP32)              │       │
  Warp 1     │                      │ 可见 │ [带宽密集路径 / Bandwidth-Bound] (64 线程协作) │       │
  (32..63)   │      (空闲等待)      │ 保证 │ • 读 mixes_shared[0..3] -> pre_mix_shared[4]  │       │
  Warp 2     │                      │      │ • T.Pipelined(H // B_h, num_stages=2):        │       │
  (64..95)   │                      │      │   GMEM residual ─► xs[stage] ─► xl ─► ol ─► G │       │
             └──────────────────────┴──────┴───────────────────────────────────────────────┴───────┘

【2. Shared Memory 逻辑分区与字节级布局 (典型 mhc_mult=4, mhc_mult3=24, x_dtype=BF16)】

  偏移(示意)  Buffer 名称          Shape & DType            字节大小        读写归属 / 同步说明
  ┌──────────┬────────────────────┬────────────────────────┬───────────────┬──────────────────────┐
  │ +0 B     │ mixes_shared[0..3] │ (4,)   FP32  [pre]     │    16 B       │ W0 写 -> W1/W2 读    │
  │ +16 B    │ mixes_shared[4..7] │ (4,)   FP32  [post]    │    16 B       │ W0 写 -> W0 读       │
  │ +32 B    │ mixes_shared[8..23]│ (16,)  FP32  [comb]    │    64 B       │ W0 写 -> W0 读       │
  │          │  (小计 mixes_shared│  = (24,) FP32          │  = 96 B)      │ (disable_tma=True)   │
  ├──────────┼────────────────────┼────────────────────────┼───────────────┼──────────────────────┤
  │ +96 B    │ pre_mix_shared     │ (4,)   FP32            │    16 B       │ W1/W2 写 -> W1/W2 读 │
  ├──────────┼────────────────────┼────────────────────────┼───────────────┼──────────────────────┤
  │ 对齐边界 │ xs[stage = 0]      │ (4, B_h) BF16 (2 B)    │  8 × B_h B    │ B_h=256 => 2048 B    │
  │          │  row 0..3 连续存放 │ 4 残差流 × B_h 维      │ (4 行×512 B)  │ 奇数轮/偶数轮交替复用│
  ├──────────┼────────────────────┼────────────────────────┼───────────────┼──────────────────────┤
  │ +8×B_h B │ xs[stage = 1]      │ (4, B_h) BF16 (2 B)    │  8 × B_h B    │ B_h=256 => 2048 B    │
  │          │  row 0..3 连续存放 │ 4 残差流 × B_h 维      │ (4 行×512 B)  │ (总 SMEM 仅 ~4.1 KB) │
  └──────────┴────────────────────┴────────────────────────┴───────────────┴──────────────────────┘
  * 注: 实际偏移与复用由 MergeSharedMemoryAllocations Pass 按对齐要求决定；上表为逻辑字节下界 [D]。
  * 为什么显式加 TL_DISABLE_VECTORIZE_256=True + TL_PTXAS_REGISTER_USAGE_LEVEL=10 ?
    64 线程同时维护 xs[2] 搬运 + xl(FP32, 4×B_h) + ol(FP32, B_h)，若放开 256-bit 宽加载会陡增活跃寄存器!

【3. Warp 1 & 2 双缓冲流水线 (T.Pipelined, num_stages=2) 重叠节奏】

  iter:      0              1              2              3
  GMEM->SMEM [Fill xs[0]]   [Fill xs[1]]   [Fill xs[0]]   [Fill xs[1]]   (disable_tma=True)
  Compute                   [Drain xs[0]]  [Drain xs[1]]  [Drain xs[0]]  [Drain xs[1]]
  SMEM->Reg->GMEM           xs[0]->xl->ol  xs[1]->xl->ol  xs[0]->xl->ol  xs[1]->xl->ol -> layer_input
```

### 7.6 核心算子补遗与 SM100 CUDA（34）vs Ascend 950DT（33）双端并排解剖 `[A]`

在 `DeepInfer/deepinfer/model_executor/layers/tilelang_ops/` 下，CUDA 与 Ascend 后端高度对称：**CUDA 共 34 个算子文件、Ascend 共 33 个算子文件、双端共有 31 个**（统计排除 `__init__.py`）`[A]`：
- **CUDA 独有（3 个）**：`outlier_detection.py`、`prepare_decode_metadata.py`、`quant.py`；
- **Ascend 独有（2 个）**：`kv_quant.py`、`prepare_v4_decode_metadata.py`。

此前正文未单独索引的 3 个高频 CUDA 核心胶水算子职责如下 `[A]`：

| 算子文件 | 行数 | 关键函数签名 | 核心职责与上下游衔接 |
| :--- | :---: | :--- | :--- |
| [`cuda/fused_transform.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_transform.py#L17-L578) | 578 | `fused_norm_rope_cast_store_kvcache_tl` | 融合 RMSNorm + RoPE + FP8/FP4 量化 + Paged KV Cache 写入，减少多核往返 HBM |
| [`cuda/compress.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/compress.py#L31-L323) | 323 | `compress_and_update_state_{prefill,decode}_tl` | 驱动 Encoder `L2/L8/L14` 的 `m=2` 压缩并同步维护 `ca_state`/`ica_state` |
| [`cuda/candidate_blocks.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/candidate_blocks.py#L16-L225) | 225 | `candidate_block_max_tl` / `get_candidate_compact_lens_tl` / `restore_candidate_indices_inplace_tl` | 为 `L20` 生成与还原 `2048×8` 分层候选池，保障 `L24/28/32/36` Reindex 退化为 $O(1)$ |

#### 3 组代表算子 SM100 CUDA vs Ascend 950DT 编程范式并排对比 `[A]`

| 对比维度 | **`structure_output.py`**（43L vs 78L） | **`compress.py`**（323L vs 432L） | **`fused_sample.py`**（540L vs 708L） |
| :--- | :--- | :--- | :--- |
| **CUDA (`target="cuda"`)** | `threads=128`, `T.pdl_sync()`, `T.Parallel(8192)`；仅 `bit==0` 稀疏写 `-inf`（[`L18-L43`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/structure_output.py#L18-L43)） | 动态 `_num_threads` / `_compute_dim_block`，依赖 SIMT 线程束并发掩盖延迟（[`L7-L323`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/compress.py#L7-L323)） | 单核 `fused_sample_tl` 融合 logits 归一化、Top-K/P 截断与采样（[`L29-L540`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py#L29-L540)） |
| **Ascend (`tilelang.ascend`)** | `T.Persistent` + `T.Pipelined(num_stages=7)` + `T.assume_no_conflict` + `T.SimdVF()` 无分支向量写回（[`L17-L78`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/structure_output.py#L17-L78)） | 显式管理 Vector Core 持久化循环与 UB 分块搬运（[`L12-L432`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/compress.py#L12-L432)） | 拆分 `_get_lse_block_size` + `accumulate_search_chunk` 多段 UB 分块归约（[`L22-L708`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/fused_sample.py#L22-L708)） |

---

## 8. 性能数据与瓶颈分析

> **证据声明 `[U]`**：本机 `TileKernels`、`tilelang` 与 `DeepInfer` 仓库均未附带 DeepSeek-V4.1-Flash 在 H200 / B200 / Ascend 950 上的公开基准测试实测表格（延迟 μs、有效带宽 TB/s、占用率等）。`TileKernels/README.md` 仅定性声明 *"Most kernels achieve performance close to the hardware's compute or memory bandwidth limits."* `[C]`。因此本节不虚构任何实测数字，仅给出基于 `[A]` 源码的第一性原理访存下界与编译调优剖析 `[D]`。

### 8.1 第一性原理 Roofline 瓶颈定性 `[D]`

| 算子 | 单 Token 理论最小 DRAM 读写量（典型参数） | 算术强度特征 | 瓶颈类型 | 关键优化手段（源自 `[A]` 源码） |
| --- | --- | --- | --- | --- |
| `per_block_cast_cuda`（BF16→FP8 E4M3, 32×32） | 读 $2H$ B + 写 $H$ B + SF $\approx H/32$ B（含 padding） | 极低（~1–2 FLOP/B） | **HBM 带宽受限** | SM90/SM100 自适应 16B/32B 向量化、对齐 `Fragment` 零重排、top-level `if/else` 去谓词 |
| `moe_topk_gate_forward_cuda`（FP32, $E=256, K=8$） | 读 logits $4E = 1024$ B + bias（L2 命中）+ 写索引/权重 | 低 + 串行 `K` 轮 Shuffle | **延迟 / 小包启动受限** | Warp-per-Token、关闭 CTA Sync、`T.thread_return()` 早退、`T.pdl_trigger()` |
| `mhc_pre_big_fuse_cuda`（BF16, $n=4, H=5120, S=16$） | 读 residual $2nH = 40$ KB + 写 $2H = 10$ KB + partials | 极低（~1 FLOP/B）+ 串行 Sinkhorn | **带宽 + Warp 0 延迟耦合** | 96 线程异构重叠、双缓冲 `T.Pipelined`、`TL_PTXAS_REGISTER_USAGE_LEVEL=10` |
| `rope_cuda`（BF16, 原地更新） | 读 $2NH D$ B + 写 $2NH D$ B + `cos_sin`（高度 L2 复用） | 低（6 FLOP/pair） | **HBM 带宽受限** | 零 SMEM、提前读 `cos_sin` 掩盖 `pdl_sync`、大核早触发 `pdl_trigger` |

### 8.2 源码中暴露的 4 个高频编译器性能陷阱 `[A]`

1. **盲目开启 `ThreadSync` 或 `WarpSpecialized` 反而拖慢轻核**：
   `moe_topk_gate_forward_cuda.py` 显式关闭了 `TL_DISABLE_THREAD_STORAGE_SYNC` 与 `TL_DISABLE_WARP_SPECIALIZED`；`fused_sample.py` 显式关闭了 `TL_DISABLE_WARP_SPECIALIZED` 与 `TL_DISABLE_TMA_LOWER`。原因是这些核单 CTA 数据小、或 SMEM 按 Warp 隔离，强行插 `__syncthreads()` 或生成 TMA 描述符只会引入额外同步和启动延迟 `[A]`。
2. **256-bit 向量化在 Blackwell 上不一定总是更快**：
   `mhc/pre_big_fuse_cuda.py` 显式配置 `TL_DISABLE_VECTORIZE_256: True` 并把 `TL_PTXAS_REGISTER_USAGE_LEVEL` 设为 `10`——在带流水线双缓冲和寄存器归约的核里，过宽的向量加载会急剧拉高活跃寄存器压力，抵消访存指令减少的收益 `[A][D]`。
3. **动态下标访问 per-thread 局部数组会 Spill 到 Local Memory**：
   `moe_topk_gate_forward_cuda.py` 中作者专门解释了两个避坑点：用 `scores_wo_bias_shared` 替代局部数组存放无偏置分数，以及仅在 `lane_idx == k` 时写入标量 `topk_idx_var` 而非按 `k` 索引局部数组 `[A]`。
4. **循环内边界 `if` 破坏 SASS 调度**：
   `per_block_cast_cuda.py` 在顶层复制了两份代码体（完整 Tile vs 边界 Tile），用微小的代码体积换取满 Tile 分支完全无谓词的紧凑 SASS `[A]`。

### 8.3 线上排障、性能剖析与源码精读路线（Debug, Profiling & Reading Playbook）

#### 1) 4 个高频 TileLang / TileKernels 排障场景 `[A][D]`

| 故障现象 / 症状 | 根因定位方向 | 关键 Pass / 源码锚点与诊断工具 | 推荐修复策略 |
| --- | --- | --- | --- |
| **场景 1：`LayoutInference` 失败，或生成额外 SMEM Bank Conflict / 多余 Shuffle** | ① 自定义 `T.Fragment` 的 `forward_fn` 维度不匹配 `ParallelLoopLayoutValidator`（`InputDim == k`）；② sub-byte 类型（如 FP4）别名按字节而非**逻辑比特数** (`dtype.bits() * dtype.lanes()`) 对齐；③ 归约 `Fragment` 与输入 `Fragment` 线程归属错位，迫使编译器插入额外 SMEM 中转。 | • `src/transform/layout_inference/layout_inference.cc`<br/>• 开关：`TL_LAYOUT_VISUALIZATION_ENABLE=True`、`TL_LAYOUT_VISUALIZATION_FORMATS`、`TL_LAYOUT_COST_MODEL`、`TL_ENABLE_REDUCER_PLAN_VERBOSE=True`、`TL_ENABLE_DUMP_IR=True`（配 `TL_DUMP_IR_DIR`） | 对齐加载与归约的 `forward_fn`（参考 `per_block_cast_cuda.py` 的 `amax_forward_fn`）；用 `ncu` 查 `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_*` 确认 Bank 冲突是否清零。 |
| **场景 2：Swizzle 模式不匹配触发标量 Copy（带宽腰斩）或静默数据错误** | ① `T.copy` 的形状/stride 未满足 TMA 或 `SwizzleMode` 连续性要求，导致 `SelectCopyInstForLowering` 悄悄退化为 `SelectSyncLikeInst` 标量/逐元素拷贝；② SMEM 基地址未落在 `SwizzleMode::SmemAlignment()`（**128 / 256 / 512 / 1024 B**）周期边界，硬件带相位偏移异或造成**静默算错**。 | • `src/layout/swizzle_mode.h`（`SmemAlignment()` / `WgmmaLayoutType()` / `Tcgen05LayoutType()`）<br/>• `src/cuda/op/copy_analysis.cc`<br/>• 开关：`TL_ENABLE_VECTORIZE_PLANNER_VERBOSE=True`，直接检视 Lowered `kernel_source` | 补齐 `T.assume(stride % align == 0)`（参考 `rope_cuda.py`）；核对生成的 PTX 是否包含 `cp.async.bulk` / `ldmatrix` 而非标量 `ld.global`；小切片核显式设 `T.copy(..., disable_tma=True)`（注：`TL_DISABLE_TMA_LOWER` 在 `pass_config.py` 已标注弃用，优先用 per-copy 参数 `[A]`）。 |
| **场景 3：`T.Pipelined` 的 `num_stages` 过大挤爆 SMEM 或压垮 Occupancy** | `InjectSoftwarePipeline` 会按 `num_stages` 倍增共享内存槽位，若叠加 `TL_DISABLE_SHARED_MEMORY_REUSE` 或缓冲生命周期跨阶段重叠，会直接触发 `cudaErrorInvalidValue`（SMEM 超限）或 SMEM/寄存器双挤压导致 Occupancy 跌至 1 Block/SM。 | • `tilelang/cuda/pipeline.py`、`src/transform/pipeline_planning.cc`<br/>• 开关：`TL_DEBUG_MERGE_SHARED_MEMORY_ALLOCATIONS=True`、`TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE=True`、`TL_DISABLE_SHARED_MEMORY_REUSE` | 下调 `num_stages` 或缩小 `hidden_block`（如 `pre_big_fuse_cuda.py` 用 `num_stages=2`）；配合 `TL_DISABLE_VECTORIZE_256=True`、`TL_PTXAS_REGISTER_USAGE_LEVEL` 与 `T.annotate_min_blocks_per_sm` 平衡寄存器与 SMEM；用 `ncu` 校验 `Launch Statistics` 与 `Occupancy`。 |
| **场景 4：CUDA / Ascend 双后端语义漂移（以 `sqrt_softplus` 尾支误差为例）** | `sqrt_softplus_forward_cuda` 走 1 行 `T.sqrt(T.Select(x > 20.0, x, T.log1p(T.exp(x))))` `[A]`；而 `sqrt_softplus_forward_asc` 因 SIMD 指令差异改写为 `_exp_neg_half_abs`（显式 **`precision='ftz_false'`** 保留负尾支 subnormal 输出）+ 8 阶 Horner 多项式 `_horner_Pt` + `_vsqrt_rne`（`ftz_true` 倒数初值 + Newton-Raphson + FMA 残差精化）`[A]`。若误将负尾支改为 `ftz_true`、或改变 `x > 0` / `x > 20` 切换阈值与 FMA 舍入顺序，会放大极负 logit 误差并翻转 Top-K tie-break。 | • `tile_kernels/moe/sqrt_softplus.py#L23-L100`<br/>• 参考基准：`tile_kernels/torch/`、`tile_kernels/testing/numeric.py` | 跨平台算子**严禁只测正态随机输入**；必须加测极值/尾支用例（负尾支 subnormal 区间、`0`、`log(2)`、`20.0` 切换点及 tie-break 并列分），并以 `tile_kernels/torch/` FP32/FP64 参考作为双后端对齐锚点。 |

> **编译耗时剖析小技巧 `[A]`**：排查 JIT 编译慢或某个 Pass 卡顿时，打开 `PassConfigKey.TL_PASS_PROFILE=True`（配合 `TL_PASS_PROFILE_THRESHOLD_MS`）直接打印慢 Pass 列表；对比 `kernel_source` 差异时，建议固化 `TL_EMIT_LINE_DIRECTIVES=True` 以便把异常 SASS/寄存器膨胀回溯到具体 Python 行号。

#### 2) 3 阶段源码精读路线（建议总计 ~2.5 小时） `[A][D]`

```text
Stage 1 (30–45 min) · DSL 门面与 Lowering 主干
  └─ tilelang/engine/lower.py (两阶段拆 IR)
       → tilelang/cuda/pipeline.py & tilelang/ascend/pipeline.py (Pass 顺序总图)
       → tilelang/language/{allocate,loop,copy_op,gemm_op,annotations}.py

Stage 2 (60 min) · 关键 Pass 与硬件指令降低契约
  └─ src/layout/swizzle_mode.h (对齐与描述符编码)
       → src/cuda/op/copy_analysis.cc (TMA vs cp.async vs sync)
       → src/cuda/op/gemm.cc (tcgen05 > wgmma > fma > mma)
       → src/transform/layout_inference/layout_inference.cc (bit 级映射推理)
       → src/transform/lower_tile_op.cc & src/cuda/transform/lower_hopper_intrin.cc

Stage 3 (60 min) · TileKernels & DeepInfer 实战对照
  └─ quant/per_block_cast_cuda.py (手工 Fragment 对齐与顶层 if/else 去谓词)
       → moe/moe_topk_gate_forward_cuda.py + moe/sqrt_softplus.py (Warp-per-Token 与双后端数值精化)
       → mhc/pre_big_fuse_cuda.py (96 线程非对称 Warp + 2-stage 双缓冲)
       → transform/rope_cuda.py (零 SMEM + 提前预取掩盖 PDL)
       → DeepInfer/tilelang_ops/{ops.py, cuda/candidate_blocks.py, cuda/swa_index.py, cuda/fused_sample.py, asc/kv_quant.py}
```

---

## 9. 关键结论与模块关系

1. **三层协同的算子生态**：
   - **`tilelang`**（基础设施层）：基于 TVM `tirx` 构建的统一 Tile 编译器，提供从 `T.Kernel`/`T.copy`/`T.gemm`/`T.annotate_layout` 到 TMA/WGMMA/TCGEN05/CuTeDSL 与 AscendC/PTO 的端到端降低管线 `[A]`。
   - **`TileKernels`**（通用算子库层）：用「`_kernel.py` + `_cuda.py` + `_asc.py`」三件套承载 Engram、mHC、MoE 路由、FP8/FP4 量化、SwiGLU、RoPE 等跨模型复用的内存密集型算子 `[A]`。
   - **`DeepInfer/tilelang_ops`**（推理引擎私有层）：通过 `ops.py` 动态分发 CUDA（35 模块）与 Ascend（34 模块）后端，补齐引擎紧耦合的 KV Cache 量化/索引展开、稀疏候选块筛选、投机解码元数据与融合采样 `[A]`。
2. **与核心手写 CUDA 库的清晰边界**：
   TileLang 并非要取代 `DeepGEMM`、`FlashMLA` 或 `DeepEP`——它把工程师从重复的 Swizzle 地址、mbarrier 状态机与双后端维护中解放出来，让人力集中去打磨决定算力天花板的少数核心 GEMM/Attention/RDMA 核 `[D]`。
3. **双后端同构不等于代码逐字相同**：
   同一个 `sqrt_softplus` 在 CUDA 下仅需 1 行 `T.sqrt(T.Select(...))`，而在 Ascend SIMD 下则使用 8 阶 Horner 多项式 + Newton-Raphson FMA 精化；`per_block_cast` 在 CUDA 下用 `T.Fragment` 纯寄存器归约，在 Ascend 下则切为 `T.uint16` 打包与双缓冲 UB 流水 `[A]`。

---

## 10. 参考文献与跨章索引

### 一手仓库与源码索引 `[A][C]`
- `tile-ai/tilelang`（Commit `66134e0e2dd8b3b03f62b454f4d98403036c3dcf`）：[lower.py](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/engine/lower.py)、[cuda/pipeline.py](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/cuda/pipeline.py)、[ascend/pipeline.py](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/ascend/pipeline.py)、[swizzle_mode.h](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/layout/swizzle_mode.h)、[copy_analysis.cc](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/cuda/op/copy_analysis.cc)、[cuda/op/gemm.cc](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/cuda/op/gemm.cc)、[lower_tile_op.cc](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/transform/lower_tile_op.cc)、[layout_inference.cc](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/transform/layout_inference/layout_inference.cc)
- `deepseek-ai/TileKernels`（Commit `370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18`）：[README.md](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/README.md)、[config.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/config.py)、[per_block_cast_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/per_block_cast_cuda.py)、[moe_topk_gate_forward_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/moe_topk_gate_forward_cuda.py)、[pre_big_fuse_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_big_fuse_cuda.py)、[rope_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/transform/rope_cuda.py)
- `deepseek-ai/DeepInfer`（Commit `cdd32f0ce5827ccdb817745d961d27c5353ec61e`）：[tilelang_ops/ops.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/ops.py)、[asc/kv_quant.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/kv_quant.py)、[cuda/candidate_blocks.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/candidate_blocks.py)、[cuda/swa_index.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/swa_index.py)、[cuda/fused_sample.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py)

### 跨章索引
- [第 01 章：DeepSeek 模型架构](./01_DeepSeek模型架构.md) — 全局模块与量化/mHC/Engram 架构全景
- [第 02 章：CED 与 Attention](./02_CED与Attention.md) — 与 `swa_index`、`candidate_blocks` 及 FlashMLA 的衔接
- [第 03 章：MoE 与专家路由](./03_MoE与专家路由.md) — `moe_topk_gate_forward_cuda` 所服务的路由与冗余专家机制
- [第 04 章：Engram 与 mHC](./04_Engram与mHC.md) — `engram_hash`、`engram_gate` 与 Single-Pass mHC / Mega-mHC 对比
- [第 05 章：DSpark 投机解码](./05_DSpark推测解码.md) — `fused_sample` 与 ZOS 元数据算子的上层消费者
- 后续章节：`DeepGEMM` / `FlashMLA` / `DeepEP` 原生 CUDA 算子与 `DeepInfer` 端到端调度（详见教材后续章节）
