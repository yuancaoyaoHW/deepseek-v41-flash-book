# 第 07 章 DeepGEMM 源码导读

> **本章定位**：从 GPU Kernel 工程师与 CUDA/PTX 底层视角，完整拆解 DeepSeek 统一张量核计算库 **DeepGEMM**（`09e7d8e7edfb`）、其轻量级 C++20 运行时编译底座 **DeepJIT**（`735b46b40a03`），以及面向昇腾平台的 API 兼容移植 **DeepGEMM-Ascend**（`fd5d22d85e17`）。本章覆盖从 Python API → C++ 绑定与启发式调度 → DeepJIT 动态模板特化与分布式缓存 → Hopper WGMMA / Blackwell `tcgen05` UMMA + TMEM 累加 → **Mega-MoE（Dispatch + L1/L2 Grouped GEMM + SwiGLU + Combine + 可选 RMSNorm）** / **Mega-Gate** / **Mega-mHC** 的完整代码与数据流。
>
> **证据分级约定**：`[A]` 源码直证（含固定 Commit 永久链接与精确行号）；`[B]` 官方 README / docs / 技术报告原文；`[C]` 基于已证实公式或硬件模型的解析推导；`[D]` 参考硬件假设下的性能估算；`[U]` 公开资料未披露或仓内未附带数据（例如具体 SM100 机型实测 TFLOPS 数字若 README 未列出则标 `[U]`）。

---

## 1. 本章技术目标

在 DeepSeek-V4.1-Flash 底层推理与训练栈中，几乎所有计算密集型算子（Dense/Grouped FP8×FP8、FP8×FP4、FP4×FP4、BF16 GEMM、Lightning Indexer 的 MQA Logits、mHC 投影与混合、MoE 路由器与融合 Expert-EP 执行）都收敛到 **DeepGEMM** 这一套无重型模板依赖、仅在运行时通过 **DeepJIT** 编译的 CUDA/PTX 内核库 `[A][B]`（[README.md#L3-L7](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md#L3-L7)）。

读完本章后，读者将能够：

1. **建立 DeepGEMM × DeepJIT 全栈调用链心智模型**：追踪一次 Python 函数调用如何穿过 pybind11、启发式选择器（SM90/SM100）、DeepJIT 动态生成 `std::format` CUDA 包装代码、`nvcc --cubin` 编译、双状态 FNV-1a 哈希与分布式原子重命名缓存，最终经 `cuLaunchKernelEx` 提交 GPU 执行。
2. **掌握 Hopper (`sm_90a`) 与 Blackwell (`sm_100f`) 两代 Tensor Core 编程范式**：对比 Warp-Group 级异步 `wgmma`（寄存器累加、FP32 scaling factor、`1×128`/`128×128` 1D2D 提升）与 5th-gen `tcgen05` UMMA（单/双 CTA 协同、`TMEM` 片上累加、packed `UE8M0`、`UTCCP` 缩放因子搬运、1D1D 块缩放指令级融合）。
3. **精读四大关键生产内核**：
   - `sm100_fp8_fp4_gemm_1d1d.cuh`（SM100 统一 FP8/FP4 1D1D 块缩放 Persistent GEMM）
   - `sm90_fp8_gemm_1d2d.cuh`（SM90 FP8 1D2D WGMMA GEMM）
   - `sm100_fp8_fp4_mega_moe_inference.cuh`（计算与 NVLink All-to-All 深度重叠的 Mega-MoE 单 Kernel）
   - `sm100_bf16_mega_gate.cuh` 与 `sm100_mega_mhc_inference.cuh`（融合路由与融合 mHC）
4. **理解缩放因子契约与布局变换**：严格掌握 `docs/scaling-factor-format.md` 定义的 `recipe = (gran_m, gran_n, gran_k)`、2 的整数次幂约束、小端 `UE8M0` 四元打包、MN-major TMA 对齐与 UTCCP 4×32 核内转置。
5. **理解调度启发式与多平台移植边界**：从 Wave Quantization、SMEM 容量、Swap-AB、Cluster Multicast 出发解释为何“不能一个 Kernel 打天下”，并对照 `DeepGEMM-Ascend` 看清 NVIDIA GPU 与昇腾 AI Core（Cube/Vector/L1/L0/UB/FIX-pipe）的架构差异（昇腾深度剖析留待第 15 章）。

### 1.1 Infra 工程师 60 秒速查卡（Architecture Cheat Sheet）

| 维度 | 核心结论 / 硬约束 / 关键参数 |
| :--- | :--- |
| **核心计算代际对比** | **SM90 (`sm_90a`)**：`wgmma`（1D2D, `float32` SF, CUDA Core 在 `wgmma_wait<0>` 后乘加晋升至 `final_accum` 寄存器）；**SM100 (`sm_100f`)**：`tcgen05` UMMA（1D1D, `int32` packed `UE8M0` SF, **UTCCP** 搬运入 **512 列片上 TMEM** 硬件原生块缩放 + 2-CTA Cluster + Swap-AB 动态 `UMMA_N`）`[A]` |
| **DeepJIT 编译与缓存** | Header-only C++20 运行时；**5 元组双状态 FNV-1a Cache Key**：(1) `extra_signature`（`"cutlass-" + CUTLASS_VERSION`）+ (2) `nvcc --version` 输出 + (3) `CompilerOptions::get_flags()` + (4) `post_hook` 路径与内容 + (5) 源码及 `deep_gemm/` 递归头；两级缓存 = 进程内 `MemCache` → 多根目录 `<root>/cache/<tag>.<digest>/.committed`（`tmp/<uuid>` 编译后原子 `rename`）`[A]` |
| **编译器版本门槛** | CUDA 后端强制 **`NVCC >= 12.9`**（支持 arch-family 与自动 FFMA 交错；`backend.hpp#L72` 硬断言）；Ascend 后端切换至 `bisheng` + `ld.lld` `[A]` |
| **关键环境变量 / 开关** | `DG_JIT_CACHE_DIR`（冒号分隔多根目录，默认 `$HOME/.dj`，回退读 `DJ_JIT_CACHE_DIR`）· `DG_JIT_NVCC_COMPILER`（显式指定 nvcc）· `DG_JIT_DEBUG` / `DG_JIT_PRINT_COMPILER_COMMAND` / `DG_JIT_PTXAS_VERBOSE` · `DG_JIT_DUMP_PTX` / `DG_JIT_DUMP_SASS` · `DG_JIT_WITH_LINEINFO` · `DG_JIT_CHECK_NO_SPILLS` / `DG_JIT_CHECK_NO_LOCAL_MEMORY` · `DG_JIT_DRY_RUN` + `DG_JIT_COMPILE_THREADS` · `DG_PRINT_CONFIGS`（打印启发式选型）· `DG_USE_PYTORCH_CUBLASLT_HANDLE` / `DG_USE_TEMP_CUBLASLT_WORKSPACE` `[A]` |
| **主瓶颈象限** | **小 Batch Decode**（如 Ascend 950DT Mega-MoE `T=64`: 1850.0 GB/s, 228.5 TFLOPS）→ **Weight-BW & EP Comm Latency Bound**；**大 Batch Prefill / Dense**（H800 `1550 TFLOPS`; Ascend 950DT `T=16384`: 831.0 / 865 TFLOPS = 96.1%）→ **Compute / Tensor Core Bound**；**Ascend MQA Logits** → **FIX-pipe Bound (99%)** `[B][C]` |
| **Top-3 锁定 SHA 源码** | 1. [sm100_fp8_fp4_gemm_1d1d.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh#L1-L584)（SM100 统一 1D1D Persistent GEMM）<br/>2. [sm100_fp8_fp4_mega_moe_inference.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L1-L1629)（2-CTA Mega-MoE 全融合核）<br/>3. [DeepJIT runtime.hpp](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/runtime/runtime.hpp#L1-L149)（5 元组 FNV-1a 缓存编排） |

---

## 2. 架构图与文字解读

下图（**图 6**）完整呈现 DeepGEMM 在 SM90（Hopper）与 SM100（Blackwell）上的 Tensor Core 计算图，覆盖 **Matrix / Block / Warp Tiling**、**TMA 异步搬运与 Multicast**、**Producer/Consumer Warp Specialization**、**SMEM 多级环形流水线**、**`UE8M0` 缩放因子同步与 UTCCP**、**WGMMA vs `tcgen05` UMMA + TMEM 累加**，以及 **Epilogue 写出与 Mega-MoE / All-to-All 重叠**。

```mermaid
flowchart TB
    subgraph Host["Host / DeepJIT 运行时层"]
        PY["Python API: fp8_fp4_gemm_nt / fp8_fp4_mega_moe_inference / bf16_mega_gate"]
        HEUR["启发式选择器 (SM90ArchSpec / SM100ArchSpec / MegaMoEInferenceConfig)<br/>选择 block_m/n/k, cluster, swap_ab, num_stages, store_stages"]
        JIT["DeepJIT Runtime (C++20 Header-Only)<br/>双状态 FNV-1a 哈希 -> MemCache / 原子目录 rename 磁盘缓存 -> nvcc --cubin"]
        PY --> HEUR --> JIT
    end

    subgraph Global["Global Memory & NVLink 对称缓冲区 (SymBuffer)"]
        GM_A["A / L1 Acts (FP8 / FP4 / BF16)<br/>+ 预打包 SFA (UE8M0 int32, MN-major)"]
        GM_B["B / Routed Weights (FP8 / MXFP4)<br/>+ 预打包 SFB (UE8M0 int32, UTCCP 布局)"]
        SYM["NVLink SymBuffer (Mega-MoE)<br/>input_token_buffer / l1_ring / l2_ring / combine_token_buffer"]
    end

    subgraph Cluster["CTA / 2-CTA Cluster (Persistent Kernel, Warp Specialization)"]
        direction TB
        subgraph Prod["Producer Warps (低寄存器 32-48 regs)"]
            DISP["Dispatch Warps (仅 Mega-MoE: 4 warps)<br/>统计 count -> 原子分配槽位 -> Min-Peeling 轮询 -> 1D TMA Pull/Store 写入 L1 Ring"]
            TMA_LOAD["TMA Load Warp(s)<br/>等待 empty_barrier -> 异步 cp.async.bulk.tensor (可选 2-CTA Multicast)"]
            UTCCP_T["UTCCP Transposer Warp (仅 SM100 常规 1D1D GEMM)<br/>SMEM 内 4x32 SF 重排 + fence_view_async_shared"]
            SCHED["Scheduler Warp (仅 Mega-MoE leader CTA)<br/>动态派发 L1/L2/Shared 任务至双缓冲 task_infos"]
        end

        subgraph SMEM["Shared Memory 多级环形 Pipeline (232,448 B 上限)"]
            S_AB["smem_a[s], smem_b[s]<br/>(64B/128B Swizzle)"]
            S_SF["smem_sfa[s], smem_sfb[s]<br/>(SM90: FP32; SM100: packed UE8M0)"]
            MBAR["ClusterTransactionBarrier<br/>full_barriers / empty_barriers / sf_full_barriers / tmem_*"]
        end

        subgraph Compute["Tensor Core 执行路径对比"]
            SM90_TC["Hopper SM90 路径 (sm90_fp8_gemm_1d2d)<br/>2 Math WarpGroups (232-248 regs)<br/>wgmma 异步批处理 -> 寄存器 FP32 accum -> 逐 tile 乘 SFA*SFB 晋升到 final_accum"]
            SM100_TC["Blackwell SM100 路径 (sm100_fp8_fp4_gemm_1d1d / Mega-MoE)<br/>单 Leader Warp 发射 UTCCP (SMEM->TMEM) + tcgen05.mma.cta_group::{1,2}<br/>硬件原生消费 block_scale UE8M0 -> 512 列片上 TMEM 双缓冲累加"]
        end

        subgraph Epi["Consumer / Epilogue Warpgroups (高寄存器 160-208 regs)"]
            TMEM_LD["常规 GEMM: TMEM Load -> 寄存器缩放/Bias/FP8 Cast -> STSM -> TMA Store 2D/3D"]
            L1_EPI["Mega-MoE L1 Epilogue:<br/>TMEM Load -> 交错 gate/up SwiGLU + clamp + *topk_w -> per-32 amax -> UE8M0 + FP8 -> TMA Store L2 Ring"]
            L2_EPI["Mega-MoE L2 Epilogue:<br/>TMEM Load -> BF16 STSM -> 直接经 NVLink 写入远端 combine_token_buffer"]
            COMB["Mega-MoE Combine (复用 SMEM):<br/>等待 peer_ready -> 2-stage 1D TMA 预取 top-k+shared -> FP32 归约 -> 可选融合 RMSNorm -> st_evict_first"]
        end
    end

    JIT -- "cuLaunchKernelEx (PDL / Cluster / Dynamic SMEM)" --> Cluster
    GM_A --> TMA_LOAD
    GM_B --> TMA_LOAD
    SYM <--> DISP
    DISP -- "l1_full_count" --> TMA_LOAD
    SCHED -- "task_infos" --> TMA_LOAD
    SCHED -- "task_infos" --> SM100_TC
    SCHED -- "task_infos" --> L1_EPI
    TMA_LOAD --> S_AB
    TMA_LOAD --> S_SF
    S_SF --> UTCCP_T
    UTCCP_T -. "full_barrier arrive" .-> MBAR
    TMA_LOAD -. "expect_tx / arrive" .-> MBAR
    S_AB --> SM90_TC
    S_SF --> SM90_TC
    S_AB --> SM100_TC
    S_SF --> SM100_TC
    SM90_TC --> TMEM_LD
    SM100_TC -- "tmem_full_barrier" --> TMEM_LD
    SM100_TC -- "tmem_full_barrier" --> L1_EPI
    SM100_TC -- "tmem_full_barrier" --> L2_EPI
    L1_EPI -- "l2_full_mask (bitmask 唤醒)" --> TMA_LOAD
    L2_EPI -- "NVLink 直接写出" --> SYM
    SYM -- "combine_ready_count" --> COMB
```

**图 6 解读要点**：
1. **Warp Specialization 彻底解耦访存、调度与计算**：在 SM90 常规 GEMM 中使用 128 个 TMA 线程（仅 1 个 warp 实际发射 TMA）+ 128/256 个 Math 线程，并用 `warpgroup_reg_dealloc<40>` / `warpgroup_reg_alloc<232或248>` 重配寄存器 `[A]`（[sm90_fp8_gemm_1d2d.cuh#L145-L146](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh#L145-L146)）。在 SM100 上，由于 `tcgen05` 的发射和累加均已异步化至 Tensor Core 与 TMEM，常规 1D1D GEMM 仅需 **256 个线程**（32 TMA + 128 MMA/UTCCP 非尾声线程 + 128 Epilogue 线程，实际发射 MMA 的是 `warp_idx == 1` 的单个 Leader Warp）`[A]`（[sm100.hpp#L264-L271](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm100.hpp#L264-L271)）。
2. **SM90 vs SM100 缩放同步的代际飞跃**：Hopper `wgmma` 不原生支持块缩放，必须由 CUDA Core 在每次 `wgmma_wait<0>` 后把寄存器 `accum` 乘以 `scale_a * scale_b` 累加到另一组 `final_accum` 寄存器（双倍累加器寄存器压力）`[A]`（[sm90_fp8_gemm_1d2d.cuh#L331-L345](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh#L331-L345)）；而 Blackwell `tcgen05.mma...block_scale` 直接从 TMEM 的 `[tmem_sfa]`/`[tmem_sfb]` 读取打包好的 `UE8M0` 指数，由 Tensor Core 硬件完成缩放并写入片上 TMEM，CUDA Core 在主循环 K 维度上**完全零介入** `[A]`（[tcgen05.cuh#L46-L86](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tcgen05.cuh#L46-L86)）。
3. **Mega-MoE 将通信变成 Warp 级流水**：同一 Persistent 2-CTA Cluster 内同时驻留 Dispatch、Acts/SF Load、Weights/SF Load、MMA Issue、Scheduler 和 Epilogue/Combine 角色。L1 依赖 `l1_full_count` 逐 M-block 解锁，L2 通过 `L2KBlockDependency` 位掩码在**部分 L1 N-block 刚写完时就提前启动对应的 L2 K-block**，无需全局屏障等待整层 L1 结束 `[A]`（[inference.cuh#L150-L178](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh#L150-L178)）。

---

## 3. 原理解释

### 3.1 为什么 DeepGEMM 需要轻量级运行时 JIT（DeepJIT）？

相比传统 C++/CUDA 算子库（如 cuBLAS 或重度依赖模板全特化组合的 CUTLASS 预编译轮子），DeepGEMM 明确选择“**安装时零 CUDA 编译，全部内核由 DeepJIT 在运行时按需编译**” `[B]`（[README.md#L3](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md#L3)）：

1. **避免模板爆炸与冗长安装**：DeepGEMM 的核函数参数空间涵盖 `SHAPE_M/N/K`（按 `compiled_dims` 决定是否折叠为编译期常量）、`BLOCK_M/N/K`、`kSwizzle*Mode`、`kNumStages`、`kNumTMAStoreStages`、`kSwapAB`、`kNumMulticast`、`kGranKA/B`、`kGemmType`、dtype 与自定义 `epilogue_operator_t`。静态预编译所有组合将带来数小时构建时间和 GB 级 `.so` 体积 `[C]`。
2. **最大化常量折叠与寄存器分配收益**：通过将 `SHAPE_M/N/K`、`BLOCK_*`、`kNumStages` 与 `kNumSMs` 注入模板实参，NVCC 可把循环上界、地址偏移、除法取模与 SMEM 描述符基址完全折叠为立即数或编译期移位，降低动态分支与寄存器压力，并允许通过 `DG_JIT_CHECK_NO_SPILLS=1` 强制断言零寄存器溢出 `[A][B]`（[sm100_fp8_fp4_gemm_1d1d.hpp#L40-L79](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp#L40-L79)、[DeepJIT README.md#L378](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/README.md#L378)）。
3. **无 C++ 包装开销的极低 CPU Launch 延迟**：`DeepJIT` 是 **header-only C++20** 运行时（支持 CUDA 和 Ascend 双后端），直接通过 CUDA Driver API（`cuLibraryLoadData` + `cuLaunchKernelEx`）加载并启动唯一核函数，绕过 Python 运行时分发与 `torch.compile` 图开销 `[A]`（[DeepJIT kernel.hpp#L70-L176](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/backend/cuda/kernel.hpp#L70-L176)）。

#### DeepJIT 核心工程机制剖析

- **5 元组 Cache Key 与双状态 FNV-1a 哈希**：`Runtime::cache_key` 按顺序将 (1) `Config::extra_signature`（DeepGEMM 传入 `"cutlass-" + CUTLASS_VERSION`）、(2) `nvcc --version` 完整输出哈希、(3) `CompilerOptions::get_flags()` 有效编译参数、(4) `post_hook` 相对路径及文件内容哈希、(5) 源码及受追踪头文件递归哈希送入双 64-bit 状态 `FNV1a`（每段数据前先混入 8 字节长度前缀以消除边界歧义），最终通过 `split_mix` 输出 32 位十六进制 digest `[A]`（[DeepJIT runtime.hpp#L49-L103](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/runtime/runtime.hpp#L49-L103)、[hash.hpp#L10-L38](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/utils/hash.hpp#L10-L38)）。
- **受控 `#include` 行扫描器（非完整预处理器）**：`Parser` 仅递归追踪匹配 `include_prefixes`（DeepGEMM 设为 `{"deep_gemm/"}`）的尖括号 `#include <...>`，拒绝双引号 include 并检测循环依赖，而 `<cutlass/...>` 等三方头则不逐文件扫描，改由 `extra_signature` 代表版本变化 `[A]`（[DeepJIT parser.hpp#L37-L120](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/utils/parser.hpp#L37-L120)、[DeepGEMM jit.hpp#L17-L22](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/runtime/jit.hpp#L17-L22)）。
- **两级缓存与分布式原子发布**：先查进程内 `MemCache<std::string, Kernel>`；未命中则释放 GIL，在 `DG_JIT_CACHE_DIR`（冒号分隔多路径列表，默认 `$HOME/.dj`，回退读 `DJ_JIT_CACHE_DIR`）按序查询 `<root>/cache/<tag>.<digest>/.committed`；编译在 `<root>/tmp/<uuid>` 私有目录进行，产物齐备后写入 `.committed`、`fsync_dir` 并执行**整目录原子 `rename`** 到目标位置 `[A]`（[DeepJIT disk.hpp#L47-L185](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/cache/disk.hpp#L47-L185)）。多用户共享根目录若设置了 SGID 位（`chmod 2775`），DeepJIT 自动赋予目录 `0775`、文件 `0664` 权限，且对 IO 线程设 10 秒超时（连续 3 次超时熔断该根目录并自动 fallback 到下一根目录）`[A][B]`（[DeepJIT disk.hpp#L102-L105](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/cache/disk.hpp#L102-L105)、[DeepJIT README.md#L44-L64](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/README.md#L44-L64)）。
- **版本门槛与调试能力**：CUDA 后端强制校验 NVCC `>= 12.9`（支持 arch-family 与 NVCC 自动 FFMA 交错，因此 DeepGEMM 不再需要早期的 SASS 后处理脚本）`[A][B]`（[DeepJIT backend.hpp#L68-L72](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/backend/cuda/backend.hpp#L68-L72)、[DeepGEMM README.md#L24](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md#L24)）。同时内置 `JIT_DRY_RUN` 预编译线程池、`post_hook`（CUBIN 落盘后就地修改钩子）、`dump_ptx` / `dump_sass` 与 `check_no_spills` / `check_no_local_memory` 正则断言 `[A]`（[DeepJIT backend.hpp#L118-L154](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/backend/cuda/backend.hpp#L118-L154)）。

### 3.2 精度与缩放因子（Scaling Factor）格式

DeepGEMM 支持 BF16、FP8 (`float8_e4m3fn`)、FP4 (`float4_e2m1fn_x2` / MXFP4) 以及混合精度 **FP8×FP4**（A 为 FP8、B 为 FP4 或任意组合）`[A][B]`（[sm100_fp8_fp4_gemm_1d1d.cuh#L51-L55](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh#L51-L55)、[config.hpp#L35-L43](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/config.hpp#L35-L43)）。

- **两种 SM100 块缩放 MMA 模式**：
  - `MmaKind::MXF4`（仅 FP4×FP4）：使用 `tcgen05.mma...kind::mxf4.block_scale.block32`，操作数在 SMEM 保持 4-bit 压缩（`kPackFactor = 2`），仅支持 K-major、`gran_k = 32`、`BLOCK_K = 256`、`UMMA_K = 64` `[A]`（[sm100_fp8_fp4_gemm_1d1d.cuh#L69-L86](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh#L69-L86)）。
  - `MmaKind::MXFP8FP4`（FP8×FP8 或 FP8×FP4 混合）：使用 `tcgen05.mma...kind::mxf8f6f4.block_scale`，FP4 操作数在进入 SMEM 时解压为 8-bit（`float_e2m1_unpacksmem_t`，`kPackFactor = 1`），支持 `gran_k ∈ {32, 128}`、`BLOCK_K = 128`、`UMMA_K = 32` `[A]`（[sm100_fp8_fp4_gemm_1d1d.cuh#L51-L96](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh#L51-L96)）。
- **缩放粒度 `recipe = (gran_m, gran_n, gran_k)` 对比**（源自 [docs/scaling-factor-format.md#L15-L95](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/docs/scaling-factor-format.md#L15-L95)）：

| 架构 | 典型 Recipe（存储粒度） | SF 数据类型 | 内存布局 | 核内消费方式 |
| :--- | :--- | :--- | :--- | :--- |
| **SM90 (Hopper)** | A: `1×128`, B: `128×128` (1D2D) 或 `1×128` (1D1D) | `float32` | SFA 转置为 MN-major、16B TMA 对齐；SFB (`128×128`) 仅校验无需转置 | CUDA Core 读取 FP32 SF，在每次 `wgmma_wait<0>` 后乘加晋升 |
| **SM100 (Blackwell)** | A/B: `1×128` 或 `1×32`（支持 `recipe_a`/`recipe_b` 独立 K 粒度，如 FP8 `1×128` × FP4 `1×32`） | `int32`（4 个 `UE8M0` 小端打包） | MN-major（`stride(-2)=1`, `stride(-1)=align(mn, 4)`），形状 `[·, mn, ceil_div(k, gran_k*4)]` | UTCCP 搬运进 TMEM，`tcgen05.mma...block_scale` 硬件原生消费 |
| **SM100 Mega-MoE** | 强制固定 `(1, 1, 32)`（**禁止 float32 回退**） | 必为 `int32` packed `UE8M0` | 在 Section 3 基础上额外做 L1 gate/up 8-row 交错 + **UTCCP 4×32 预转置** | 跳过核内转置，直接由 TMA 载入并 UTCCP 入 TMEM |
| **Ascend 950 (对比)** | MXFP8 / MXFP4 | `int16`（沿 K 每 **2** 个 `UE8M0` 打包） | MN-major `[mn, ceil_div(k, 64)]` `[B]` | 经 `gm -> l1_sfa/l1_sfb` 送入 Cube MAD 原语 |

- **严格 2 的整数次幂约束**：SM100 要求输入 `float32` SF 的符号位与 23 位尾数全为 0，仅保留 8-bit 指数（Device 端硬断言 `DG_TRAP_ONLY_DEVICE_ASSERT((values[j] & 0x807fffffu) == 0)`）`[A]`（[smxx_layout.cuh#L178](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/smxx_layout.cuh#L178)）。4 个连续 K 位置的指数小端打包到同一个 `uint32_t`：

```cpp
// smxx_layout.cuh:182-186
uint32_t packed = 0;
packed |= (values[0] >> 23u);   // exp(sf[4k+0]) -> bits [7:0]
packed |= (values[1] >> 15u);   // exp(sf[4k+1]) -> bits [15:8]
packed |= (values[2] >>  7u);   // exp(sf[4k+2]) -> bits [23:16]
packed |= (values[3] <<  1u);   // exp(sf[4k+3]) -> bits [31:24]
```

> [!NOTE]
> 对于 **PSUM 布局** 的 M-grouped GEMM，相邻专家组之间存在对齐 gap 行。传入 `psum_layout` 后，转换核跳过这些 gap 行并写入 `0`（因为 `UE8M0` 编码 `0xff` 代表 NaN，写 `0` 可保持有限安全值）`[B]`（[docs/scaling-factor-format.md#L450-L463](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/docs/scaling-factor-format.md#L450-L463)）。

#### 位/字节级内存布局图：小端 4-slice `int32` UE8M0 与 UTCCP `4×32` 转置

下图依据 [docs/scaling-factor-format.md#L39-L63](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/docs/scaling-factor-format.md#L39-L63)、[L423-L448](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/docs/scaling-factor-format.md#L423-L448)、[smxx_layout.cuh#L178-L186](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/smxx_layout.cuh#L178-L186)、[deep_gemm/mega_moe/utils.py#L4-L18](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/mega_moe/utils.py#L4-L18) 及 [sm100_fp8_fp4_mega_moe_inference.cuh#L152-L155](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L152-L155) 精确绘制 `[A]`：

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ (1) 单元素 int32 packed UE8M0 位域布局（小端，4 个连续 K 指数打包为 1 个 u32） │
├──────────────────────────────────────────────────────────────────────────────┤
│ Bit:   31 ──────── 24 │ 23 ──────── 16 │ 15 ───────── 8 │  7 ────────── 0   │
│ Byte:      Byte 3     │     Byte 2     │     Byte 1     │      Byte 0       │
│ Field: exp(sf[4k+3])  │ exp(sf[4k+2])  │ exp(sf[4k+1])  │  exp(sf[4k+0])    │
│ Shift: values[3] << 1 │ values[2] >> 7 │ values[1] >>15 │  values[0] >> 23  │
│ Note:  每个原始 float32 SF 必须满足 (val & 0x807fffffu) == 0（符号=0,尾数=0）  │
│        编码 0x00..0xFE = 2^(e-127) 有限值；0xFF = NaN（gap 行统一填 0x00）    │
└──────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────────────┐
│ (2) Section 3 预转换 SF 内存布局（MN-major, 16B TMA 对齐，单位: int32 = 4B） │
│     Shape: [·, mn, packed_sf_k]   packed_sf_k = ceil_div(k, gran_k * 4)      │
│     Stride: (align(mn,4)*packed_sf_k,  1,  align(mn,4))   (ALIGN_MN = 4)     │
├──────────────────────────────────────────────────────────────────────────────┤
│ 例: mn=6, packed_sf_k=3, align(6,4)=8 -> 每 K-slice 占 8*4B = 32B (16B 对齐)  │
│ Elem#:   0  1  2  3  4  5  6  7 │  8  9 10 11 12 13 14 15 │ 16 17 18 19 ... │
│ Data:   m0 m1 m2 m3 m4 m5 __ __ │ m0 m1 m2 m3 m4 m5 __ __ │ m0 m1 m2 m3 ... │
│         └──── K-slice 0 (4×gK) ─┘ └──── K-slice 1 (4×gK) ─┘ └── K-slice 2 ──  │
│         (__ 为 TMA 16B 对齐填充槽，永不作为有效缩放因子读取)                  │
└──────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────────────┐
│ (3) UTCCP 4×32 缩放因子转置（单个 128-row MN 块，单个 packed K-slice）        │
│     要求 mn % 128 == 0；每次覆盖 128 个 int32 = 512 B，送入 4 列 TMEM         │
├──────────────────────────────────────────────────────────────────────────────┤
│ 转置前（Section 3 线性 MN-major）: reshape(num_groups, -1, 4, 32, packed_sf_k)│
│        col 0  col 1  col 2  ...  col 31  (每个元素 = 1 个 uint32 packed SF)   │
│ row 0: [  0 ][  1 ][  2 ]  ...  [  31 ]   ← t ∈ [  0,  31], q=0 (t>>5 = 0)  │
│ row 1: [ 32 ][ 33 ][ 34 ]  ...  [  63 ]   ← t ∈ [ 32,  63], q=1 (t>>5 = 1)  │
│ row 2: [ 64 ][ 65 ][ 66 ]  ...  [  95 ]   ← t ∈ [ 64,  95], q=2 (t>>5 = 2)  │
│ row 3: [ 96 ][ 97 ][ 98 ]  ...  [ 127 ]   ← t ∈ [ 96, 127], q=3 (t>>5 = 3)  │
│                                                                              │
│ ──► .transpose(2, 3) ──► / 核内 utccp_required_smem_warp_transpose ──►       │
│        (lane_idx 跨步 32 读 values[0..3]，再以 16B 向量写回 lane_idx * 4)     │
│                                                                              │
│ 转置后（UTCCP 4×32 硬件直读布局，32 行 × 4 列 = 32×16B，TMEM DP lane 对应）   │
│           +0      +1      +2      +3       offset (int32)                    │
│ lane  0: [  0 ]  [ 32 ]  [ 64 ]  [ 96 ]    @ base +   0  (16B 连续)           │
│ lane  1: [  1 ]  [ 33 ]  [ 65 ]  [ 97 ]    @ base +   4  (16B 连续)           │
│   ...      ...     ...     ...     ...       ...                             │
│ lane 31: [ 31 ]  [ 63 ]  [ 95 ]  [127 ]    @ base + 124  (16B 连续)           │
│                                                                              │
│ 映射公式（Mega-MoE 核内激活 SF 直写，跳过 Transposer Warp）:                  │
│   dst = (t & ~127u) + (t & 31u) * 4 + ((t >> 5) & 3u)                        │
│ ──► SM100_UTCCP_4x32dp128bit_{1,2}cta::copy(sf_desc, tmem_col + i * 4) ──►   │
│     写入 TMEM 的 4 个连续列（配合 umma instr_desc.sf_id 选择 4 个子块之一）    │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 3.3 调度启发式：为何不能一个 Kernel 打天下？

在不同形状 `(M, N, K)`、Batch Size 和 dtype 下，GEMM 会遭遇完全不同的硬件瓶颈：
1. **Wave Quantization（波次量化）**：当总 Tile 数 `num_blocks` 略大于 `num_sms` 的整数倍时，最后一波只有少量 SM 工作，SM 利用率暴跌。因此 SM90 使用基于 L1/L2 带宽周期的代价模型除以 `wave_efficiency` `[A]`（[sm90.hpp#L202-L239](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm90.hpp#L202-L239)）；SM100 `compare()` 优先单波（`num_waves == 1`）、其次优先 2-CTA Cluster Multicast（`cluster_size = 2`）、再最小化波次数、再最大化末波利用率 `last_wave_util`、最后选择更小的 `block_m + block_n` 以塞入更多流水级数 `[A]`（[sm100.hpp#L286-L311](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm100.hpp#L286-L311)）。
2. **SMEM 容量与 TMEM 列预算（512 列）**：两代 GPU 的动态 SMEM 上限均为 `smem_capacity = 232448` 字节（~227 KiB）`[A]`（[sm90.hpp#L14](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm90.hpp#L14)、[sm100.hpp#L16](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm100.hpp#L16)）。SM100 额外受限于每 SM 512 列 TMEM（`umma_n + tmem_sf_cols <= 512`），甚至在 `kNumAccumTmemCols + kNumSFTmemCols > 512` 时启用 **TMEM 列重叠**（`kNumOverlappedTmemCols` + `tmem_overlap_barriers` + `reverse_store_order`），允许下一块先写入 SF 而不必等前一尾声完全排空 `[A]`（[sm100_fp8_fp4_gemm_1d1d.cuh#L118-L129](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh#L118-L129)）。
3. **Swap-AB 与动态 `UMMA_N`**：SM100 `tcgen05` 的 Layout A/D 要求 `UMMA_M = 128`（2-CTA 时为 `256`），但 MoE Decode/M-grouped 场景每专家 Token 数（即 M 维）往往远小于 128（如 16、32、64）。通过 **Swap-AB**（逻辑计算改为 $D^T = B \cdot A^T$），将固定的权重 N 维（`BLOCK_N = 128`）放到 `UMMA_M`，而把变长 Token 数 `BLOCK_M` 放到 `UMMA_N`（仅需 16 对齐），并在运行时动态调用 `update_instr_desc_with_umma_n` 裁剪无效计算 `[A]`（[sm100.hpp#L35-L46](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm100.hpp#L35-L46)、[sm100_fp8_fp4_gemm_1d1d.cuh#L352-L355](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh#L352-L355)）。
4. **单/双缓冲 TMA Store 权衡**：SM100 在多波且 K 块适中时，允许把 `num_tma_store_stages` 从 2 降为 1，释放宝贵 SMEM 换取更深的输入 A/B 预取流水级数 `[A]`（[sm100.hpp#L193-L213](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm100.hpp#L193-L213)）。
5. **Mega-MoE 候选 `BLOCK_M` 选择（1-sigma 路由裕度）**：计算期望每专家 Token 数 $\mu = \frac{T \cdot R \cdot K}{E}$，加上一个标准差裕度 $\mu + \sqrt{\mu}$ 在候选集合 `{16, 32, 64, 128, 192, 240}` 中选最小覆盖 Tile（减少每多切一个 M-block 重复加载权重的代价）`[A]`（[mega_moe_inference.hpp#L92-L128](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/mega_moe_inference.hpp#L92-L128)、[layout/mega_moe_inference.cuh#L15-L16](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/layout/mega_moe_inference.cuh#L15-L16)）。

---

## 4. 数学公式与张量维度演进

### 4.1 块缩放矩阵乘（Block-Scaled GEMM）

对于逻辑矩阵 $A \in \mathbb{R}^{M \times K}$、$B \in \mathbb{R}^{N \times K}$、$D = C + A B^\top \in \mathbb{R}^{M \times N}$，在 `(1, 1, g_K)` 块缩放语义（SM100，`g_K ∈ {32, 128}`）下，设 $k_g = \lfloor k / g_K \rfloor$，则：

$$D_{m,n} = C_{m,n} + \sum_{k=0}^{K-1} \left( A_{m,k} \cdot 2^{e^A_{m, \lfloor k/g_{K,A}\rfloor} - 127} \right) \left( B_{n,k} \cdot 2^{e^B_{n, \lfloor k/g_{K,B}\rfloor} - 127} \right)$$

其中 $e^A, e^B \in \{0, \dots, 254\}$ 为无偏 `UE8M0` 指数（4 个相邻指数打包为一个 `uint32_t`）。SM90 1D2D 模式下，B 的缩放因子以 `128×128` 分块共享，因此每个 `BLOCK_K = 128` 子块在寄存器中先执行无缩放 `wgmma` 得到 $\tilde{P}_{m,n}^{(b)}$，再由 CUDA Core 执行：

$$F_{m,n} \leftarrow F_{m,n} + \left( s^A_{m,b} \cdot s^B_{\lfloor n/128 \rfloor, b} \right) \cdot \tilde{P}_{m,n}^{(b)}$$

若 `BLOCK_N` 不能整除 `128`（即跨越 B 的两个 128-N 缩放块边界），`sm90_fp8_gemm_1d2d.cuh` 通过 `dispatch_num_former_iters` 将分界列 `num_former_iters` 编译期常量化，以谓词选择 `scale_0_0 / scale_0_1` `[A]`（[sm90_fp8_gemm_1d2d.cuh#L27-L35](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh#L27-L35)、[L338-L345](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh#L338-L345)）。

### 4.2 Mega-MoE Inference 张量维度演进（以 V4.1-Flash 典型维度为例）

设单卡 Token 数 $T$，隐藏维度 $H = 5120$，中间维度 $I = 2304$，总路由专家 $E = 384$，共享专家 $E_s = 1$，Top-$K = 6$，EP 卡数 $R$（每卡专家 $E/R$），`BLOCK_N = 128`、`BLOCK_K = 128`、`kGranK = 32`：

| 阶段 | 数据张量形状 / Dtype | 缩放因子（SF）形状 / Dtype | 存储位置与布局 |
| :--- | :--- | :--- | :--- |
| **输入准备** | `x: [T, H]` FP8 (`e4m3`) | `x_sf: [T, H/128]` `int32` | `SymBuffer`（K-major，外部写入） |
| **L1 Routed/Shared 权重** | `l1_w: [E/R, 2I, H]` FP4/FP8 | `l1_sf: [E/R, 2I, H/128]` `int32` | 离线经 `transform_weights` 做 8-row gate/up 交错 + UTCCP 转置 |
| **Dispatch Pull -> L1 Ring** | `l1_acts: [RingTokens, H]` FP8 | `l1_acts_sf: [H/128, RingBlocks*SF_BM]` `int32` | 本地 Ring Buffer（SF 按 `transform_sf_token_idx_in_block` 写入） |
| **L1 GEMM (Swap-AB, 2-CTA)** | `UMMA_M = 256 (L1 N)`, `UMMA_N = valid_m` | UTCCP 拷入 `TMEM[kTmemStartColOfSFA/B]` | 2-CTA 累加于 `TMEM[0..2*UMMA_N)` |
| **L1 Epilogue (SwiGLU+Quant)** | `l2_acts: [RingTokens, I]` FP8 | `l2_acts_sf: [I/128, RingBlocks*SF_BM]` `int32` | 2-row 交错 `silu(clamp(gate)) * clamp(up) * topk_w` → per-32 amax → TMA 写入 L2 Ring（每 L1 N-block 输出 `BLOCK_N/2 = 64` 列） |
| **L2 GEMM (Swap-AB, 2-CTA)** | `l2_w: [E/R, H, I]` FP4/FP8 | `l2_sf: [E/R, H, I/128]` `int32` | 消费 `l2_acts` + `l2_full_mask` 按 K-block 提前解锁 |
| **L2 Epilogue (NVLink Push)** | `combine_buf: [K+E_s, T, H]` BF16 | 无 | 查 `TokenSrcMetadata(rank, tok, k)` 直写源卡对称槽位 |
| **Combine (+ 可选 RMSNorm)** | `y: [T, H]` BF16 或 FP32 | 无 | 复用 SMEM 双缓冲 1D TMA 预取并归约，可选 FP32 RMSNorm，`st_evict_first` 写出 |

### 4.3 Mega-Gate 与 Mega-mHC 维度与约束

- **Mega-Gate (`sm100_bf16_mega_gate.cuh`)**：权重 $W \in \text{BF16}^{E \times H}$ 作为 UMMA 操作数 A，激活 $X \in \text{BF16}^{T \times H}$ 作为 B，沿专家组 `kNumExpertGroups` 与 `kNumSplitK` 切分；当 `kNumSplitK == 1` 且有 bias 时，直接在 TMEM 写出阶段融合 `sqrt_softplus`；当 `kNumSplitK > 1` 时，先通过跨 CTA 的 `ScoreBarrier` 归约 partial logits，再执行非线性的 `sqrt_softplus(x) = sqrt(log(1 + exp(x)))`、`+ bias` / `+ image_bias`、Warp 内 Top-$K$ 排序与可选物理专家映射 `[A]`（[sm100_bf16_mega_gate.cuh#L283-L428](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_gate.cuh#L283-L428)）。
- **Mega-mHC (`sm100_mega_mhc_inference.cuh`)**：6 个静态分工 WarpGroup（`WG0` TMA/MMA，`WG1-2` Post，`WG3` workspace epilogue，`WG4` Mix，`WG5` Norm）在一个 Persistent Kernel 内完成残差流与 `X` 的 TF32 `SM100_MMA_TF32_TS` 矩阵乘、RMSNorm 与跨 split 屏障同步，总寄存器预算严格断言 `kRegisterBudget * 128 <= 64512` `[A]`（[sm100_mega_mhc_inference.cuh#L70-L88](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L70-L88)、[L165-L219](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L165-L219)）。

---

## 5. 真实源码定位

### 5.1 完整目录结构与调用链

```text
Python API: deep_gemm/__init__.py
  ├── 导出: fp8_fp4_gemm_{nt,nn,tn,tt}, m_grouped_*, k_grouped_*, bf16_mega_gate, mega_mhc, ...
  └── MegaMoE Python 封装: deep_gemm/mega_moe/inference.py (get_symm_buffer, transform_weights, fp8_fp4_mega_moe_inference)
         │
         ▼ pybind11 (csrc/python_api.cpp)
C++ API 校验与分发: csrc/apis/{gemm,attention,einsum,mega_moe_inference,mega_gate,mega_mhc_inference,layout}.hpp
         │
         ▼ 启发式配置生成
Heuristics: csrc/jit_kernels/heuristics/{config,sm90,sm100,mega_moe_inference,mega_gate}.hpp
         │
         ▼ 构造 CUtensorMap + 生成模板实例化源码 (std::format)
JIT Launchers: csrc/jit_kernels/impls/{sm100_fp8_fp4_gemm_1d1d,sm90_fp8_gemm_1d2d,sm100_fp8_fp4_mega_moe_inference,...}.hpp
         │
         ▼ DeepJIT (repos/DeepJIT/include/deep_jit/)
  ├── runtime/runtime.hpp (MemCache + cache_key + GilScopedRelease)
  ├── utils/{parser,hash}.hpp (受控 #include 扫描 + 双状态 FNV-1a)
  ├── cache/disk.hpp (多根目录查询 + tmp/<uuid> 原子 rename 发布 + SGID)
  └── backend/cuda/{backend,kernel,options}.hpp (nvcc --cubin + cuLibraryLoadData + cuLaunchKernelEx)
         │
         ▼ Device Kernel (deep_gemm/include/deep_gemm/)
  ├── impls/sm100_fp8_fp4_gemm_1d1d.cuh (584 L)
  ├── impls/sm90_fp8_gemm_1d2d.cuh (452 L)
  ├── impls/sm100_fp8_fp4_mega_moe_inference.cuh (1629 L)
  ├── impls/sm100_bf16_mega_gate.cuh (447 L)
  ├── impls/sm100_mega_mhc_inference.cuh (666 L)
  ├── impls/smxx_layout.cuh (295 L)
  ├── scheduler/mega_moe/inference.cuh (509 L)
  ├── layout/mega_moe_inference.cuh (462 L)
  └── ptx/{tcgen05,wgmma,tma,ld_st,math,utils}.cuh
```

### 5.2 核心文件与固定 Commit 永久链接索引

| 仓库 / 模块 | 文件路径 | 行数 | 核心职责 |
| :--- | :--- | :---: | :--- |
| DeepGEMM | [deep_gemm/__init__.py](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/__init__.py#L1-L100) | 132 | 顶层 Python 导出与环境初始化 |
| DeepGEMM | [csrc/python_api.cpp](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/python_api.cpp#L1-L53) | 53 | 注册 `get_jit()` 与所有算子模块 |
| DeepGEMM | [csrc/runtime/jit.hpp](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/runtime/jit.hpp#L1-L34) | 34 | 绑定 `"DG"` 前缀、`CUTLASS_VERSION` 签名与 `"deep_gemm/"` 追踪前缀 |
| DeepGEMM | [csrc/jit_kernels/heuristics/sm90.hpp](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm90.hpp#L1-L247) | 247 | Hopper Tile 候选、SMEM 流水线与 L1/L2 周期建模 |
| DeepGEMM | [csrc/jit_kernels/heuristics/sm100.hpp](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm100.hpp#L1-L314) | 314 | Blackwell Swap-AB、TMEM 检查、单/双 TMA Store 权衡 |
| DeepGEMM | [csrc/jit_kernels/heuristics/mega_moe_inference.hpp](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/mega_moe_inference.hpp#L1-L261) | 261 | 1-sigma 路由裕度选 `BLOCK_M` 与 SMEM 布局估算 |
| DeepGEMM | [deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh#L1-L584) | 584 | SM100 统一 FP8/FP4 1D1D Persistent GEMM |
| DeepGEMM | [deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh#L1-L452) | 452 | SM90 Hopper FP8 1D2D WGMMA GEMM |
| DeepGEMM | [deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L1-L1629) | 1629 | SM100 Mega-MoE 单 Kernel（Dispatch+L1+SwiGLU+L2+Combine+RMSNorm） |
| DeepGEMM | [deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_gate.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_gate.cuh#L1-L447) | 447 | SM100 BF16 Mega-Gate（融合 Split-K、sqrtsoftplus 与 Top-K） |
| DeepGEMM | [deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L1-L666) | 666 | SM100 6-WG 融合 mHC 推理 Kernel |
| DeepGEMM | [deep_gemm/include/deep_gemm/ptx/tcgen05.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tcgen05.cuh#L1-L219) | 219 | Blackwell `tcgen05.mma` / `tmem_load` / `fence` 内联 PTX |
| DeepGEMM | [deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh#L1-L220) | 509 | L1 warmup 波次防死锁、`L2KBlockDependency` 与任务调度器 |
| DeepGEMM | [deep_gemm/mega_moe/inference.py](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/mega_moe/inference.py#L1-L201) | 201 | SymBuffer 视图、gate/up 交错与 UTCCP 权重转换 |
| DeepGEMM | [docs/scaling-factor-format.md](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/docs/scaling-factor-format.md#L1-L473) | 473 | 全算子 SF 格式契约与示例 |
| DeepJIT | [include/deep_jit/runtime/runtime.hpp](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/runtime/runtime.hpp#L1-L149) | 149 | 泛型 `Runtime<Backend>` 与两级缓存编排 |
| DeepJIT | [include/deep_jit/backend/cuda/backend.hpp](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/backend/cuda/backend.hpp#L1-L228) | 228 | NVCC 版本校验、CUBIN 编译、spill 检查、PTX/SASS dump |
| DeepJIT | [include/deep_jit/backend/cuda/kernel.hpp](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/backend/cuda/kernel.hpp#L1-L191) | 191 | `cuLibraryLoadData`、`cuLaunchKernelEx`（Cluster/PDL） |
| DeepJIT | [include/deep_jit/cache/disk.hpp](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/cache/disk.hpp#L1-L188) | 188 | 分布式共享磁盘缓存与原子 rename 发布 |
| DeepJIT | [include/deep_jit/utils/parser.hpp](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/utils/parser.hpp#L1-L123) | 123 | 轻量级 `#include` 行扫描器与环检测 |
| DeepGEMM-Ascend | [deep_gemm/include/deep_gemm/fp8_gemm.hpp](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/fp8_gemm.hpp#L1-L120) | 290 | Ascend AI Core FP8/FP4 MX GEMM（`__mix__(1, 2)`） |
| DeepGEMM-Ascend | [csrc/jit/jit.hpp](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/csrc/jit/jit.hpp#L1-L114) | 114 | `Runtime<Ascend>` 封装与 96-core 参数副本 `launch_replicated` |

---

## 6. 逐行中文源码注释与深度解剖

### 6.1 SM100 统一 FP8/FP4 1D1D 核心主循环（`sm100_fp8_fp4_gemm_1d1d.cuh`）

下面摘录 `warp_idx == 1`（Leader CTA 专属 MMA Issue Warp）与 `warp_idx == 2`（UTCCP 转置 Warp）最关键的硬件协同片段 `[A]`（[sm100_fp8_fp4_gemm_1d1d.cuh#L364-L494](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh#L364-L494)）：

```cpp
// ===== 片段 1: Leader CTA 的 MMA Issue Warp (sm100_fp8_fp4_gemm_1d1d.cuh#L364-L449) =====
// 1) 等待 A/B 的 TMA 传输和 UTCCP Transposer Warp 的 SMEM 重排全部抵达 full_barriers[stage_idx]
smem.full_barriers[stage_idx].wait(phase);
ptx::tcgen05_after_thread_sync(); // 确保线程同步后之前的 SMEM 写入对 tcgen05 异步单元可见

const uint32_t sfa_stage_in_group_idx = k_block_idx % kNumSFAStagesPerLoad;
const uint32_t sfb_stage_in_group_idx = k_block_idx % kNumSFBStagesPerLoad;
if (cute::elect_one_sync()) {
    // 2) 通过 UTCCP 指令将转置后的 UE8M0 缩放因子从 SMEM 拷入 TMEM (1-CTA 或 2-CTA 协同)
    using cute_utccp_t = cute::conditional_t<kNumMulticast == 1,
        cute::SM100_UTCCP_4x32dp128bit_1cta, cute::SM100_UTCCP_4x32dp128bit_2cta>;
    if (sfa_stage_in_group_idx == 0) {
        #pragma unroll
        for (uint32_t i = 0; i < SF_BLOCK_K * SF_BLOCK_M / kNumUTCCPAlignedElems; ++ i) {
            auto smem_ptr = smem.sfa[stage_idx] + i * kNumUTCCPAlignedElems;
            mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
            cute_utccp_t::copy(sf_desc, kTmemStartColOfSFA + i * 4);
        }
    }
    if (sfb_stage_in_group_idx == 0) {
        #pragma unroll
        for (uint32_t i = 0; i < SF_BLOCK_K * SF_BLOCK_N / kNumUTCCPAlignedElems; ++ i) {
            auto smem_ptr = smem.sfb[stage_idx] + i * kNumUTCCPAlignedElems;
            mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
            cute_utccp_t::copy(sf_desc, kTmemStartColOfSFB + i * 4);
        }
    }
}
__syncwarp();

// 3) 若开启 TMEM 列重叠（kNumOverlappedTmemCols > 0），延迟到首 K 块且 UTCCP 发射之后再等前一尾声释放
if constexpr (kNumOverlappedTmemCols > 0) {
    if (k_block_idx == 0 and scheduler.current_iter > 0) {
        ptx::tcgen05_before_thread_sync();
        const auto preceding_iter_idx = scheduler.current_iter - 1;
        smem.tmem_overlap_barriers[preceding_iter_idx % kNumEpilogueStages]
            .wait((preceding_iter_idx / kNumEpilogueStages) & 1);
        ptx::tcgen05_after_thread_sync();
    }
}

// 4) 仅由 elected 单线程连续发射 BLOCK_K / UMMA_K 条 block-scaled UMMA 指令
if (cute::elect_one_sync()) {
    using mma_t = cute::conditional_t<kIsMXF4,
        cute::conditional_t<kNumMulticast == 1, ptx::SM100_MMA_MXF4_SS, ptx::SM100_MMA_MXF4_2x1SM_SS>,
        cute::conditional_t<kNumMulticast == 1, ptx::SM100_MMA_MXF8F6F4_SS, ptx::SM100_MMA_MXF8F6F4_2x1SM_SS>>;
    #pragma unroll
    for (uint32_t umma_k_idx = 0; umma_k_idx < BLOCK_K / UMMA_K; ++ umma_k_idx) {
        const uint32_t offset = umma_k_idx * UMMA_K;
        const uint32_t subblock_idx = offset / kNumUTCCPAlignedElems;       // 每 128-K 一个 TMEM 子块
        const uint32_t sf_id_in_subblock = (offset % kNumUTCCPAlignedElems) / 32;
        const uint32_t tmem_col_sfa = kTmemStartColOfSFA + subblock_idx * SF_BLOCK_M / 32;
        const uint32_t tmem_col_sfb = kTmemStartColOfSFB + subblock_idx * SF_BLOCK_N / 32;
        // gran-32 用当前子块内的 32-element sf_id；gran-128 复用同一份 512-K SF 的 stage id
        const uint32_t sfa_id = (kGranKA == 32 ? sf_id_in_subblock : sfa_stage_in_group_idx);
        const uint32_t sfb_id = (kGranKB == 32 ? sf_id_in_subblock : sfb_stage_in_group_idx);
        const auto runtime_instr_desc = kSwapAB ?
            mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, sfb_id, sfa_id):
            mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, sfa_id, sfb_id);
        // 更新 SMEM 描述符低 32 位地址（无重型 CuTe Tensor 切片开销）
        a_desc.lo = mma::sm100::advance_umma_desc_lo<kMajorA, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(a_desc_base_lo, 0, offset);
        b_desc.lo = mma::sm100::advance_umma_desc_lo<kMajorB, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t>(b_desc_base_lo, 0, offset);
        // Swap-AB 时把 B 放左操作数、A 放右操作数，累加至当前双缓冲 TMEM 起始列
        if constexpr (kSwapAB) {
            mma_t::fma(b_desc, a_desc, accum_stage_idx * (UMMA_N - kNumOverlappedTmemCols),
                       umma_k_idx > 0 or k_block_idx > 0, runtime_instr_desc,
                       tmem_col_sfb, tmem_col_sfa);
        } else {
            mma_t::fma(a_desc, b_desc, accum_stage_idx * (UMMA_N - kNumOverlappedTmemCols),
                       umma_k_idx > 0 or k_block_idx > 0, runtime_instr_desc,
                       tmem_col_sfa, tmem_col_sfb);
        }
    }
}
__syncwarp();
// tcgen05.commit 隐式包含 fence::before_thread_sync，通知 TMA producer stage 空闲（及末 K 块通知 epilogue）
empty_barrier_arrive(k_block_idx == num_total_k_blocks - 1);
```

```cpp
// ===== 片段 2: UTCCP Transposer Warp (sm100_fp8_fp4_gemm_1d1d.cuh#L463-L493) =====
// UTCCP 要求每 128 个 MN 行在 SMEM 中呈 4×32 转置排布；1 个 warp 一次原地搬移 128×uint32
auto utccp_required_smem_warp_transpose = [&](const uint32_t* smem_ptr) {
    uint32_t values[4];
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++ i)
        values[i] = ptx::ld_shared(smem_ptr + i * 32 + lane_idx); // 跨步 32 读 4 列
    __syncwarp();
    ptx::st_shared(smem_ptr + lane_idx * 4, values[0], values[1], values[2], values[3]); // 向量化连续 16B 写回
};
// 完成转置后 fence_view_async_shared 使新 SMEM 视图对 async UTCCP 代理可见，再 arrive full_barrier
cutlass::arch::fence_view_async_shared();
smem.full_barriers[stage_idx].arrive(0u);
```

> **为什么 Mega-MoE 里没有这个 Transposer Warp？** 因为在 Mega-MoE 中，权重 SF 已在离线阶段经 `deep_gemm/mega_moe/utils.py` 的 `_transpose_sf_for_utccp` 预先转置，激活 SF 则由 Dispatch Warp 和 L1 Epilogue 直接按 `transform_sf_token_idx_in_block` 映射写入 `[A]`（[sm100_fp8_fp4_mega_moe_inference.cuh#L153-L155](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L153-L155)）！这省掉了 1–2 个专职 Warp 和整段 K-loop 的 `sf_full_barrier` 等待延迟。

### 6.2 Mega-MoE 端到端单 Kernel 解剖（`sm100_fp8_fp4_mega_moe_inference.cuh`）

`sm100_fp8_fp4_mega_moe_inference_impl` 是整个 DeepGEMM 仓库最精妙的内核（1629 行），在 **2-CTA Cluster** 持久化网格中将 Dispatch、L1 GEMM、SwiGLU+FP8 量化、L2 GEMM、Combine 归约与可选 RMSNorm 融为单一核函数。其 Warp 分工严格对齐 `[A]`（[sm100_fp8_fp4_mega_moe_inference.cuh#L340-L1622](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L340-L1622)）：

| Warp 编号 | 角色 | 寄存器预算（`E/R<=64` / `>64`） | 核心工作 |
| :--- | :--- | :---: | :--- |
| `0 .. 3` (`kNumDispatchWarps=4`) | **Dispatch & Pull Warps** | `48` / `96` | 统计路由 count → 原子发布到专家 owner rank → 写 `src_token_topk_idx` → Iterative Min-Peeling 均衡跨卡拉取 → 1D TMA 写入本地 L1 Ring → 末尾负责清零 Workspace 并执行 `nvlink_barrier` |
| `4` | **Acts + SFA TMA Warp** | `40` / `88` | 轮询 `l1_full_count`（L1）、`l2_full_mask`（L2）或 `shared_l2_full_count`（Shared L2），发射 2-CTA Multicast 激活与 SFA TMA（部分行动态切换 `partial_act_maps`） |
| `5` | **Weights + SFB TMA Warp** | `40` / `88` | 根据 `local_expert_idx` 与 `half_idx`（gate/up 两半）发射 4D TMA 搬运 FP4/FP8 权重及预转置 SFB |
| `6` | **MMA Issue Warp (Leader)** | `40` / `88` | 固定 `swap_ab=true`、`UMMA_M=256`、动态 `UMMA_N=valid_m`，发射 2-CTA UTCCP + `SM100_MMA_MXF8F6F4_2x1SM_SS` |
| `7` | **Scheduler Warp (Leader)** | `40` / `88` | 运行 `scheduler.mainloop`，按 Locality Domain 交错派发 L1/L2/Shared 任务到 2 级 `task_infos` |
| `8 .. 15` (2 个 Warpgroup) | **Epilogue + Combine Warps** | `208` / `160` | L1：TMEM Load → 交错 SwiGLU+clamp×topk_w → per-32 amax → UE8M0+FP8 TMA 存 L2 Ring；L2：BF16 STSM → **直写远端 NVLink `combine_token_buffer`**；收尾复用 SMEM 做 Combine 归约 + 可选 RMSNorm |

下面逐行剖析其中 **4 个最具工程含金量的代码段**：

#### (a) Dispatch 阶段的跨卡计数发布与 Iterative Min-Peeling 负载均衡

```cpp
// sm100_fp8_fp4_mega_moe_inference.cuh#L387-L402
// 高 32 位存已到达的 SM 数，低 32 位存本地该专家累计 token 数；单条 64-bit 原子加完成归约
const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(shared_storage.expert_token_count[expert_idx]);
const auto old_status = ptx::atomic_add(workspace.get_expert_send_count_ptr(expert_idx), send_value);
shared_storage.expert_token_count[expert_idx] = static_cast<uint32_t>(old_status); // 保存本 SM 的起始槽位偏移
if (static_cast<uint32_t>(old_status >> 32) == kNumSMs - 1) {
    // 最后一个 SM 负责将该专家总 token 数通过 NVLink relaxed sys store 推送到专家所属 rank
    const auto dst_rank_idx = expert_idx / kNumExpertsPerRank, dst_local_expert_idx = expert_idx % kNumExpertsPerRank;
    const auto expert_status = (1ull << 32) | static_cast<uint32_t>(old_status + send_value);
    ptx::st_relaxed_sys(sym_buffer.map(workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx), dst_rank_idx), expert_status);
    // 同步原子累加到专家接收计数总和，高 32 位指示已有多少个 source rank 报到
    ptx::red_add_relaxed_sys(sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx), expert_status);
}
```

而在拉取远端 token 时，若按 rank 顺序拉取会导致 NVLink 端口瞬间热点拥塞。DeepGEMM 采用 **Iterative Min-Peeling** 轮询算法 `[A]`（[sm100_fp8_fp4_mega_moe_inference.cuh#L625-L673](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L625-L673)）：每一轮用 `__reduce_add_sync` 与 `__reduce_min_sync` 求当前非空 rank 数 `num_active_ranks` 与最小剩余量 `length`，再通过 `__ballot_sync` + `__popc` + `__fns` 在寄存器内 $O(1)$ 算出当前 `slot_idx` 对应的 `current_rank_in_expert_idx`，从而把远端 NVLink 读流量均匀打散到所有源卡！

#### (b) L1 Epilogue：2-Atom 预取、截断 SwiGLU、Per-32 UE8M0 动态量化与细粒度唤醒 L2

```cpp
// sm100_fp8_fp4_mega_moe_inference.cuh#L1146-L1196（L1 Epilogue 核心）
// 每次合并发起 2 个 16dp256b 原子 TMEM 读取，隐藏 TMEM load 延迟；并在最后 atom 立即释放 tmem_empty_barrier
if (i % 2 == 0) {
    cute::SM100_TMEM_LOAD_16dp256b2x::copy(tmem_addr | (half_idx << 20), ...);
    cutlass::arch::fence_view_async_tmem_load();
}
// 由于权重离线已按 8-row 交错 [gate:0..7, up:0..7]，寄存器内无需跨线程 shuffle 即成对拿到 gate 和 up
auto bf16_gate = __float22bfloat162_rn(fp32_values[k * 2 + 0]);
auto bf16_up   = __float22bfloat162_rn(fp32_values[k * 2 + 1]);
if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity()) {
    bf16_gate = __hmin2(bf16_gate, {kActivationClamp, kActivationClamp});       // gate 上界截断
    bf16_up   = ptx::clamp_bf16x2_no_nan(bf16_up, {kActivationClamp, kActivationClamp}); // up 双边截断
}
// silu(gate) * up * topk_weight（kFastMath 下用 fast_exp_ftz + fast_rcp）
activation_values[i][k] = __fmul2_rn(__fmul2_rn(gate, up), weights);
```

随后 4-lane warp reduce + warp-pair SMEM 归约完成 **per-32 通道 amax**，`get_ue8m0_sf_exp` / `get_ue8m0_sf_inv` 直接量化为 `float8_e4m3` 并用 `SM100_U8x4_STSM_T` 配合 64B swizzle 写入 SMEM，由 `warp_idx_in_wg == 0` 发起 `SM90_TMA_STORE_2D` 写 L2 Ring 激活，`warp_idx_in_wg == 1` 写打包 `uint16_t`（2 个 UE8M0）SF `[A]`（[sm100_fp8_fp4_mega_moe_inference.cuh#L1207-L1290](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L1207-L1290)）。最后调用 `L2KBlockDependency::arrive` 以原子 XOR 翻转 `l2_full_mask` 的第 `n_block_idx` 位，**立刻放行依赖该片中间通道的 L2 K-block** `[A]`（[L1302](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L1302)）。

#### (c) L2 Epilogue：绕过中间落盘，经 NVLink 直推源卡 Combine 缓冲区

L2 Epilogue 在读取 TMEM 前提前拉取 `cached_src_metadata[j]`（`(dst_rank_idx, dst_token_idx, dst_topk_idx)`）掩盖元数据访存延迟，经 `SM90_U32x4_STSM_T` 转置并 BF16 打包进 SMEM 后，直接通过 `sym_buffer.map(dst_ptr, dst_rank_idx)` 以 `float4`（16B）粒度写入源卡 `combine_token_buffer` 的对应 top-k 槽位，**彻底消灭独立 Combine Dispatch/All-to-All 写阶段** `[A]`（[sm100_fp8_fp4_mega_moe_inference.cuh#L1331-L1417](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L1331-L1417)）。

#### (d) Combine 与可选融合 RMSNorm：复用 SMEM + `grid_sync` 与 Dispatch Cleanup 重叠

所有本地 L2 写入完成后，Epilogue 执行 `grid_sync` 并在 `sm_idx == 0` 通知所有远端 rank `combine_ready_count`；随后立刻与 Dispatch Warp 在 `kDispatchWithEpilogueBarrierIdx` 汇合——**Dispatch Warp 去并发清理 Workspace 并执行 `nvlink_barrier`，同时 Epilogue 复用 `smem_buffer` 前部（直到 `offsetof(SharedStorage, reduction)`）开启 2-stage `tma_load_1d` 流水预取各 top-k（以及 shared expert，优先加载 shared 槽位）的 16B 数据**，在 FP32 寄存器中累加，可选就地执行 FP32 RMSNorm（注意 BF16 输出模式先将归约结果四舍五入回 BF16 再算平方和，保证数值语义一致！），最终以 `ptx::st_evict_first` 流式写回 `y` 避免污染 L2 `[A]`（[sm100_fp8_fp4_mega_moe_inference.cuh#L1430-L1620](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L1430-L1620)）。

---

## 7. 执行流程与内存布局

### 7.1 SM100 Mega-MoE SMEM 生命周期复用

在 `232,448 B` 硬上限内，`SharedStorage` 通过两阶段复用最大化了 `kNumStages` `[A]`（[sm100_fp8_fp4_mega_moe_inference.cuh#L201-L231](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L201-L231)、[L1430-L1456](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L1430-L1456)）：

1. **计算期（Dispatch + L1/L2 GEMM）**：`expert_token_count[kNumExperts]` → `dispatch_send_buffer` → `union { smem_d.l1 (2-stage FP8 + packed_sf); smem_d.l2 (1-stage BF16) }` → `smem_a[kNumStages]` / `smem_b[kNumStages]` / `smem_sfa` / `smem_sfb` → `union { amax; sum_sq }` → `task_infos[2]` → 各类 `ClusterTransactionBarrier`。
2. **Combine 期**：`offsetof(SharedStorage, reduction)` 之前的所有区域被重新映射为每 Epilogue Warp 双缓冲的 `combine_load_buffer[2]` 与共享的 `smem_rms_weights[kHidden]`（FP32），在隐藏维度过大时自动切换为 `kNumChunks = 2`（由同 CTA 相邻两个 warp 协同计算并经 `reduction.sum_sq[2]` 交换平方和）`[A]`（[L1438-L1441](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L1438-L1441)、[L1581-L1589](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L1581-L1589)）。

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ Mega-MoE SharedStorage 两阶段 SMEM 复用图（硬上限 232,448 B ≈ 227 KiB）       │
│ 对齐粒度: kSharedMemoryAlignment = 1024 B                                    │
│ 关键分界: kNumReusableSmemBytes = offsetof(SharedStorage, reduction)         │
├──────────────────────────────────────┬───────────────────────────────────────┤
│ 阶段 1: 计算期 (Dispatch + L1/L2)     │ 阶段 2: Combine 期 (复用前部区域)       │
├──────────────────────────────────────┼───────────────────────────────────────┤
│ [0] expert_token_count[kNumExperts]  │ combine_load_buffer[stage 0]          │
│     (uint32, alignas 1024)           │   w=0..kNumEpilogueWarps-1            │
│ dispatch_send_buffer                 │   每 warp 占 kNumChunkBytes           │
│   [kNumDispatchWarps][kNumPullTokens]│   (1D TMA 从 sym_buffer 异步拉取)      │
│   [kNumBytesPerPull] (alignas 1024)  │ ───────────────────────────────────── │
│ union smem_d (alignas 1024):         │ combine_load_buffer[stage 1]          │
│   ├─ l1.data[WG][2][STORE_BM*BN/2]   │   w=0..kNumEpilogueWarps-1            │
│   │  + l1.packed_sf[WG][STORE_BM]    │   (与 stage 0 双缓冲重叠 TMA/归约)     │
│   └─ l2[WG][STORE_BM*BN] (BF16)      │ ───────────────────────────────────── │
│ smem_a[kNumStages][LOAD_BM*BK]       │ smem_rms_weights[kHidden] (FP32)      │
│ smem_b[kNumStages][LOAD_BN*BK]       │   (仅 kWithRMSNorm=true 时占用         │
│ smem_sfa[kNumStages][SF_BM*(BK/128)] │    kHidden * 4B；若超上限则            │
│ smem_sfb[kNumStages][SF_BN*(BK/128)] │    kNumChunks 自动切换为 2)            │
╞══════════════════════════════════════╪═══════════════════════════════════════╡
│ ▲ offset == kNumReusableSmemBytes = offsetof(SharedStorage, reduction) ▲     │
│ ▼ 以下区域全程常驻，两阶段不覆写 ▼                                            │
├──────────────────────────────────────┴───────────────────────────────────────┤
│ union reduction:                                                             │
│   ├─ 计算期 L1 Epilogue: float2 amax[kNumEpilogueWarps][STORE_BM/2]          │
│   └─ Combine 期 RMSNorm: float  sum_sq[2][kNumEpilogueWarps]                 │
│ task_infos[kNumScheduleStages=2]                                             │
│ Barriers: dispatch_barriers[4] | full_barriers[S] | empty_barriers[S]        │
│           tmem_full_barriers[2] | tmem_empty_barriers[2]                     │
│           combine_barriers[2*W_epi] | task_info_{full,empty}_barriers[2]     │
│ uint32_t tmem_ptr_in_smem                                                    │
└──────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────────────┐
│ Mega-MoE 2-CTA Cluster 固定 Warp 分工槽与寄存器预算图                         │
│ 布局: Dispatch(4w) + NonEpilogue(4w) + Epilogue(8w = 2 WG) = 16 Warps (512T) │
│ 约束: reg_disp*128 + reg_non_epi*128 + reg_epi*256 <= 64,512 (per SM)        │
├──────────────────────────────────────────────────────────────────────────────┤
│ 寄存器配额:  E/R <= 64 → 48 / 40 / 208 (总=64,512)                           │
│              E/R >  64 → 96 / 88 / 160 (总=64,512, 给 Scheduler 防溢出)       │
├──────────────┬───────────────────────────────┬───────────────────────────────┤
│ Warp 槽位    │ CTA 0 (is_leader_cta == true) │ CTA 1 (block_rank == 1)       │
├──────────────┼───────────────────────────────┼───────────────────────────────┤
│ Warp 0..3    │ Dispatch & Pull (4 warps)     │ Dispatch & Pull (4 warps)     │
│ (128 T)      │ • Init: W0 清零/W1-2 mbarrier │ • Init: 同构初始化本 CTA      │
│              │   W3 Allocator().allocate     │   W3 参与 2-CTA TMEM allocate │
│              │ • Run: 路由计数/Min-Peeling   │ • Run: 并发拉取 -> L1 Ring    │
│              │ • End: 并发清理+nvlink_barrier│ • End: 并发清理+nvlink_barrier│
├──────────────┼───────────────────────────────┼───────────────────────────────┤
│ Warp 4       │ Acts + SFA TMA (2-CTA mcast)  │ Acts + SFA TMA (2-CTA mcast)  │
│ Warp 5       │ Weights + SFB TMA (4D load)   │ Weights + SFB TMA (4D load)   │
│ Warp 6 ★     │ MMA Issue: UTCCP + 2x1SM UMMA │ (非 Leader, 此角色空转等待)   │
│ Warp 7 ★     │ Scheduler: mainloop -> task   │ (非 Leader, 此角色空转等待)   │
│ (128 T)      │   └─ 写入双缓冲 task_infos[2] │ ◄── ClusterTransactionBarrier │
├──────────────┼───────────────────────────────┼───────────────────────────────┤
│ Warp 8..11   │ Epilogue WG0 (128 T)          │ Epilogue WG0 (128 T)          │
│ Warp 12..15  │ Epilogue WG1 (128 T)          │ Epilogue WG1 (128 T)          │
│ (256 T)      │ • L1: TMEM->SwiGLU->UE8M0+FP8 │ • L1: TMEM->SwiGLU->UE8M0+FP8 │
│              │ • L2: TMEM->BF16->NVLink Push │ • L2: TMEM->BF16->NVLink Push │
│              │ • Combine: 复用 SMEM+RMSNorm  │ • Combine: 复用 SMEM+RMSNorm  │
└──────────────┴───────────────────────────────┴───────────────────────────────┘
```

### 7.2 为什么 `l1_full_count` 与 `l2_full_mask` 能保证无死锁复用 Ring？

`get_num_max_live_pool_blocks` 在 Host 侧给出保守闭合上界，确保同时活跃的 M-block 数量不超过 `kNumRingBlocks` `[A]`（[scheduler/mega_moe/inference.cuh#L50-L88](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh#L50-L88)）：
- 当 `num_l1_n_clusters > num_l2_n_clusters`（例如 V4.1-Flash 中 `L1_N = 2×2304 = 4608` vs `L2_N = 5120` 接近，或一般模型 `2I > H`）时，先发射足够的 L1 warmup wave 防止后继 L2 堵死；
- `l2_full_mask` 利用 **代际奇偶翻转（XOR）**：偶数代期待全 1，奇数代期待全 0，因此无需每次清零即可区分相邻 Ring 复用代际 `[A]`（[inference.cuh#L161-L176](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh#L161-L176)）。

### 7.3 `DeepGEMM` vs `DeepGEMM-Ascend` 架构移植对比（简述，详情见第 15 章）

`DeepGEMM-Ascend`（`fd5d22d85e17`）保持与 `DeepGEMM` **完全一致的 Python 包名与 API 签名**，同样复用 **DeepJIT**（切换到 `deep_jit::Runtime<deep_jit::Ascend>`，由 `bisheng` + `ld.lld` 编译），但底层微架构差异显著 `[A][B]`（[DeepGEMM-Ascend README.md#L3-L58](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/README.md#L3-L58)、[csrc/jit/jit.hpp#L18-L112](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/csrc/jit/jit.hpp#L18-L112)）：

| 维度 | NVIDIA DeepGEMM (SM90 / SM100) | HUAWEI DeepGEMM-Ascend (Ascend 950DT) |
| :--- | :--- | :--- |
| **编译器与运行时** | `DeepJIT<CUDA>` → `nvcc --cubin` → `cuLaunchKernelEx` | `DeepJIT<Ascend>` → `bisheng` + `ld.lld` → ACL (`__mix__(1, 2)` 1 Cube : 2 Vector) |
| **核心计算原语** | Hopper `wgmma` / Blackwell `tcgen05` UMMA | Cube 单元 `MAD` 原语（要求 `MAD_K % 64 == 0`）+ 分形 NZ 矩阵格式 (`nd2nz`) |
| **片上存储层次** | SMEM（227 KiB）+ 寄存器 / TMEM（512 列） | `L1` → `L0A` / `L0B` → `L0C`（Cube 累加）+ `UB`（Vector 尾声，由 FIX-pipe 衔接） |
| **SF 打包格式** | SM90: `float32`；SM100: **4 个** `UE8M0` 打包为 `int32` | **2 个** `UE8M0`（沿 K）打包为 `int16`，MN-major `[B]` |
| **参数分发优化** | `__grid_constant__` + 常量内存 / TMA 描述符预取 | `launch_replicated` 复制多份参数切片，避免 96-core cold-L2 争用 `[A]` |
| **通信后端 (MegaMoE)** | NVLink 对称内存 + 1D TMA / PTX `st_relaxed_sys` | `backends/hccl.hpp` + `backends/urma.hpp` + `comm/mega_moe.hpp` |
| **特殊算子实现** | 全手写 CUDA/PTX | MQA Logits 呈 FIX-pipe 瓶颈（99% 利用率）；HC prenorm 借助 `tilelang` `[B]` |

---

## 8. 性能数据与瓶颈分析

### 8.1 官方已披露实测数据

- **NVIDIA H800（SM90）**：DeepGEMM 官方 README 披露在 H800 上最高达到 **1550 TFLOPS** `[B]`（[README.md#L27](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md#L27)）。注：本仓库固定 Commit（`09e7d8e7edfb`）的 `README.md` 未直接列出 B200/SM100 与 Mega-MoE 的数值表（仅引用了 PR `#316` 链接），因此 SM100 绝对 TFLOPS/延迟数字标为 `[U]`，不作主观编造。
- **HUAWEI Ascend 950DT（CANN 9.20, cold L2）**（直接引自 [DeepGEMM-Ascend README.md#L104-L188](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/README.md#L104-L188) `[B]`）：

**Dense GEMM（`M=4096, N=7168, K=16384`）**：

| Type | Latency (μs) | 实测算力 (TFLOPS) | 硬件上限 (TFLOPS) | 利用率 (%) |
| :---: | :---: | :---: | :---: | :---: |
| FP4×FP4 | 565.6 | 1701 | 1730 | 98.3 |
| FP8×FP4 | 1117.8 | 861 | 865 | 99.5 |
| FP8×FP8 | 1117.6 | 861 | 865 | 99.5 |
| BF16×BF16 | 2229.9 | 431 | 432 | 99.8 |

**MegaMoE（EP8, Top-6, 1 Shared Expert，8 卡平均，V4.1-Flash 规格 `H=5120, I=2304` 摘录）**：

| #Experts | Hidden | Intermediate | Tokens | Latency (μs) | Compute (TFLOPS) | Mem BW (GB/s) | Comm BW (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 96 | 5120 | 2304 | 64 | 138.7 | 228.5 | 1850.0 | 37.5 |
| 96 | 5120 | 2304 | 256 | 225.5 | 562.5 | 1257.4 | 91.6 |
| 384 | 5120 | 2304 | 4096 | 2567.7 | 790.3 | 567.5 | 128.8 |
| 384 | 5120 | 2304 | 16384 | 9768.6 | 831.0 | 325.0 | 135.2 |

### 8.2 瓶颈画像与优化杠杆分析 `[C]`

1. **小 Batch Decode（`T=64`）vs 大 Batch Prefill（`T=16384`）**：对比上表 `H=5120, I=2304` 两端，小 Batch 下显存带宽高达 `1850.0 GB/s` 而算力仅 `228.5 TFLOPS`（受权重加载与 EP 通信启动延迟主导）；大 Batch 下算力爬升至 `831.0 TFLOPS`（逼近 `865 TFLOPS` 硬件上限，达到 **96.1%** 端到端含通信效率！），充分印证了 Mega-MoE 将通信/计算/量化/归约全部流水重叠的威力。
2. **SM100 常见瓶颈与对应源码对策**：
   - **TMA/L2 延迟**：通过 2-CTA Multicast、单/双缓冲 Store 自适应切换和 `kNumStages` 填满 227 KiB SMEM 隐藏。
   - **Register Spills 与 Occupancy**：通过 `DG_JIT_CHECK_NO_SPILLS=1` + 静态 `warpgroup_reg_dealloc`/`alloc` 精确控制各角色寄存器配额（Mega-MoE 中 `E/R <= 64` 时将 Epilogue 提至 208 寄存器，`> 64` 时给 Dispatch/Scheduler 让渡至 96/88 寄存器防止溢出）。
   - **跨 Rank 通信尾延迟**：Dispatch 使用 Min-Peeling 均衡多源拉取，L2 Epilogue 跳过本地落盘直推远端 Combine Buffer，Workspace 清零与 Combine 归约在时间轴上完全并行。

---

## 9. 关键结论与模块关系

1. **极简高效的“模板 + DeepJIT”路线**：DeepGEMM 证明了无需 CUTLASS 全量模板代数也能在 SM90、SM100 与 Ascend 950 三代/跨厂架构上逼近 Tensor Core / Cube 理论峰值；DeepJIT 则把运行时编译的工程隐患（并发竞争、NFS/分布式共享缓存、头文件依赖失效、NVCC spillover）收束在一个 header-only C++20 模块内。
2. **硬件演进驱动算法-内核协同设计**：从 SM90 的 FP32 1D2D 寄存器晋升，到 SM100 的 `UE8M0` + `UTCCP` + `TMEM` + 2-CTA `tcgen05` Swap-AB，缩放格式与数据布局本身已经成为内核性能的第一决定因素（尤其是 Mega-MoE 对预转置/8-row 交错的硬约束）。
3. **Mega 算子消除 Kernel Launch 与全局显存往返**：`Mega-MoE`（替代 Dispatch + L1 + SwiGLU/Quant + L2 + Combine + RMSNorm）、`Mega-Gate` 与 `Mega-mHC` 共同构成了 DeepSeek-V4.1-Flash 超低延迟推理的算子基石，通过 Warp Specialization 把跨卡同步也内嵌进了 SM 级流水线。
4. **上下游模块衔接**：
   - 上游接收 [第 03 章](./03_MoE与专家路由.md) 的路由 `topk_idx` / `topk_weights` 与 [第 04 章](./04_Engram与mHC.md) 的 mHC 系数；
   - 与 [第 08 章 DeepEP](./08_DeepEP源码.md) 共享 `SymBuffer` 与 EP 通信范式（Unfused 路径走 `DeepEP` + `m_grouped_*`，极致低延迟 Fusion 路径走 `Mega-MoE`）；
   - 为 [第 02 章](./02_CED与Attention.md) 的 Lightning Indexer 提供 `fp8_fp4_mqa_logits` / `paged_mqa_logits`；
   - 完整的多卡调度与推理引擎调用关系见 DeepInfer 相关章节。

---

## 10. 线上排障、性能剖析与源码精读路线（Debug, Profiling & Reading Playbook）

### 10.1 典型线上排障剧本（4 大高频故障）

| 场景 | 典型报错 / 症状 | 根因与源码锚点 | 定位命令与修复动作 |
| :--- | :--- | :--- | :--- |
| **1. `NVCC < 12.9` JIT 编译失败** | `DJ_HOST_ASSERT`: `NVCC version must be at least 12.9` 或 `sm_100f` arch-family 不识别 | DeepJIT CUDA 后端启动时正则解析 `nvcc --version`，强制要求 `major > 12 \|\| (major == 12 && minor >= 9)`（[DeepJIT backend.hpp#L63-L73](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/backend/cuda/backend.hpp#L63-L73)） | 1. 执行 `nvcc --version` 与 `echo $CUDA_HOME` 核查实际命中路径（多版本共存时易被系统默认 `/usr/local/cuda` 覆盖）；<br/>2. 升级 Toolkit 至 CUDA `>= 12.9`，或用 `DG_JIT_NVCC_COMPILER=/path/to/cuda-12.9/bin/nvcc` 显式指向；<br/>3. 打开 `DG_JIT_PRINT_COMPILER_COMMAND=1` 确认实际编译命令与 arch flags |
| **2. SGID 共享盘缓存权限 / IO 超时熔断** | stderr 持续打印 `DeepJIT cache warning: <root>: ... trying next root` 或 `disabled after 3 IO timeouts`；多卡冷启动重复编译导致超时 | 共享盘（NFS/GPFS）卡顿触发单次 **10 s** `IOTimeoutError`（[executor.hpp#L95](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/utils/executor.hpp#L95)），连续 **3 次**熔断该 root（[disk.hpp#L102-L104](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/cache/disk.hpp#L102-L104)）；共享目录若未设 SGID 或跨组无写权，新建目录无法自动维持 `0775`/`0664`（[filesystem.hpp#L54-L60](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/utils/filesystem.hpp#L54-L60)） | 1. 给共享根目录执行 `chmod 2775 <shared_dir>` 并确保业务组一致；<br/>2. 配置多级缓存 `DG_JIT_CACHE_DIR=/local/nvme_dj:/shared/nfs_dj`（本地 NVMe 优先，共享盘兜底）；<br/>3. 排查挂起的 `tmp/<uuid>` 残留目录；<br/>4. 预上线前用 `DG_JIT_DRY_RUN=1 DG_JIT_COMPILE_THREADS=<N>` 批量预编译热缓存 |
| **3. UTCCP SF 未预转置导致精度错乱** | Mega-MoE 输出数值严重偏差/随机噪声但无 CUDA 报错；或普通 GEMM 传 `int32` SF 却触发 `DG_HOST_ASSERT` / `check_sf_layout` 失败 | (a) Mega-MoE **强制要求**离线调用 `transform_weights_for_mega_moe_inference`（gate/up 8-row 交错 + `_transpose_sf_for_utccp` 的 `4×32` 预转置，且 `mn % 128 == 0`），因为核内已移除 Transposer Warp；(b) 非 Mega-MoE 场景未满足 Section 3 的 MN-major、`stride(-1) == align(mn, 4)` 或 `float32` 非 2 的幂次触发 `(val & 0x807fffffu) == 0` 断言 | 1. Mega-MoE 检查权重预处理是否严格走完两步：`transform_sf_into_required_layout(..., (1, 32))` → `transform_weights_for_mega_moe_inference(...)`（[docs/scaling-factor-format.md#L395-L417](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/docs/scaling-factor-format.md#L395-L417)）；<br/>2. 量化核务必传 `round_sf=True`；<br/>3. 若为 `fp8_einsum`，按 post-permute 坐标做 transform 再 `permute` 回原序，禁止对 MN-major 结果直接 `reshape` |
| **4. TMEM 超 512 列 / SMEM 或寄存器溢出** | 编译期 `DG_STATIC_ASSERT`: `Invalid tensor memory columns` / `Combine buffers exceed reusable shared memory` / `Too many registers`；或运行期 `ptxas` 报 `lmem`/spill 导致吞吐腰斩 | 每 SM 硬上限为 **512 列 TMEM**（`kNumAccumTmemCols + kNumSFTmemCols - kNumOverlappedTmemCols <= 512`，[sm100_fp8_fp4_gemm_1d1d.cuh#L122-L129](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh#L122-L129)）、**232,448 B 动态 SMEM**、以及 Mega-MoE 寄存器总预算 **`<= 64,512`**（[sm100_fp8_fp4_mega_moe_inference.cuh#L344-L347](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L344-L347)） | 1. 设置 `DG_PRINT_CONFIGS=1` 检查启发式选出的 `BLOCK_M/N/K`、`num_stages` 与 `num_tma_store_stages`；<br/>2. 开启 `DG_JIT_PTXAS_VERBOSE=1 DG_JIT_CHECK_NO_SPILLS=1 DG_JIT_CHECK_NO_LOCAL_MEMORY=1` 抓出溢出核；<br/>3. 需降级 `kNumStages`、把 `num_tma_store_stages` 从 2 降为 1，或确认 `kNumOverlappedTmemCols <= UMMA_N`；<br/>4. Mega-MoE 若 `E/R > 64`，确认已切至 `96/88/160` 寄存器档位 |

### 10.2 性能剖析推荐清单

- **编译与选型透明化**：先跑 `DG_PRINT_CONFIGS=1 DG_JIT_PTXAS_VERBOSE=1` 核查 Tile 尺寸、Cluster 大小、Swap-AB、波次利用率与每线程寄存器数（目标：0 spill / 0 local memory）。
- **指令与微架构核验**：对热点核设置 `DG_JIT_DUMP_PTX=1 DG_JIT_DUMP_SASS=1 DG_JIT_WITH_LINEINFO=1`，检查主循环是否真正发射 `tcgen05.mma...block_scale`、UTCCP 指令密度以及 `st_evict_first` 流出提示，配合 Nsight Compute 对比 `sm__pipe_tensor_cycles_active`（Compute Bound）vs TMA/L2/NVLink stall（Memory/Comm Bound）。
- **Mega-MoE 分段瓶颈定位**：利用 `DG_JIT_DEBUG=1` + 时间戳/CUDA Event 对比小 Batch（`T=64`）与大 Batch（`T=16384`）的算力/显存带宽/通信带宽拐点，排查是否存在局部专家热点（Min-Peeling）或 `l1_full_count` / `l2_full_mask` warmup 不足导致的流水线气泡。

### 10.3 三阶段源码精读路线

1. **第一阶段（半天 · 运行时与格式契约）**：从 [csrc/runtime/jit.hpp](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/runtime/jit.hpp#L1-L34) 与 [DeepJIT runtime.hpp](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/runtime/runtime.hpp#L1-L149) 入手，理清 5 元组 FNV-1a、受控 `#include` 扫描与 `disk.hpp` 原子发布；随后通读 [docs/scaling-factor-format.md](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/docs/scaling-factor-format.md#L1-L473) 与 [deep_gemm/mega_moe/utils.py](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/mega_moe/utils.py#L1-L18)，彻底吃透 `UE8M0` 打包与 `4×32` UTCCP 布局。
2. **第二阶段（1 天 · 常规 Persistent GEMM 与启发式）**：对照精读 [sm90_fp8_gemm_1d2d.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh#L1-L452) 与 [sm100_fp8_fp4_gemm_1d1d.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh#L1-L584)，重点跟踪 `TMEM` 列重叠、`Swap-AB`、`ClusterTransactionBarrier` 相位翻转及 `sm100.hpp` 的 `compare()` 启发式打分规则。
3. **第三阶段（1.5–2 天 · Mega 融合核与跨平台对照）**：精读 [sm100_fp8_fp4_mega_moe_inference.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L1-L1629) 与配套 [scheduler/mega_moe/inference.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh#L1-L220)（按 `warp_idx` 分块读：Dispatch Min-Peeling → TMA → MMA → Scheduler → L1/L2 Epilogue → Combine SMEM 复用），最后浏览 [sm100_bf16_mega_gate.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_gate.cuh#L1-L447)、[sm100_mega_mhc_inference.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L1-L666) 与 `DeepGEMM-Ascend` 完成横向迁移映射。

---

## 11. 参考文献与跨章索引

### 一手仓库与官方文档
1. **DeepGEMM (`09e7d8e7edfb`)**：[README.md](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md) · [docs/scaling-factor-format.md](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/docs/scaling-factor-format.md) `[B]`
2. **DeepJIT (`735b46b40a03`)**：[README.md](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/README.md) `[B]`
3. **DeepGEMM-Ascend (`fd5d22d85e17`)**：[README.md](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/README.md) `[B]`
4. **PTX ISA Reference**：`tcgen05.mma` / `UE8M0`（[DeepGEMM README.md#L70](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md#L70) 引用之 NVIDIA 官方规范）`[B]`

### 跨章索引
- [第 01 章 DeepSeek 模型架构](./01_DeepSeek模型架构.md) —— V4.1-Flash 全局形状与精度总览。
- [第 02 章 CED 与 Attention](./02_CED与Attention.md) —— Lightning Indexer 与 `fp8_fp4_mqa_logits` 调用场景。
- [第 03 章 MoE 与专家路由](./03_MoE与专家路由.md) —— `sqrtsoftplus` + `noaux_tc`、MXFP4 专家与 Mega-MoE/Unfused 双路径。
- [第 04 章 Engram 与 mHC](./04_Engram与mHC.md) —— Hyper-Connections 数学与 `sm100_mega_mhc_inference` 对应层。
- [第 05 章 DSpark 推测解码](./05_DSpark推测解码.md) —— 小 Batch Decode 验证阶段对 Swap-AB 与 Mega-MoE 延迟的极致诉求。
- 后续章节：`06`（FlashMLA 源码）、`08`（DeepEP 源码与通信对比）、`15`（Ascend 平台深度移植专题）。
