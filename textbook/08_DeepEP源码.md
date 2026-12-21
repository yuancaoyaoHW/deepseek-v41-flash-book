# 第 08 章 DeepEP 通信引擎源码剖析

> **本章定位**：从 GPU Kernel 工程师与分布式通信架构师的视角，深度拆解 DeepEP **V2.6**（`commit 009ee50ae7f0`）的完整实现——包括从 V1（NVSHMEM / 独立低延迟 API）到 V2（**NCCL GIN** 统一设备端通信 + **DeepJIT** 运行时编译 + 统一 `EPBuffer`）的架构跃迁、`Hybrid` 两级转发与 `Direct` 单跳直连两条数据通路、`do_cpu_sync=True`（高吞吐训练/Prefill）与 `do_cpu_sync=False`（低延迟 Decode）双语义机制、**Engram 单边 RDMA GET** 内核、基于 `EventOverlap` / Deferred Epilogue / PDL 的通信计算重叠、动态冗余专家负载均衡原语（`lb_*`），以及 `DeepEP-Ascend`（`commit f5ea3045ba7f`）基于 HCOMM/UBMEM/URMA 的昇腾 NPU 对照。
>
> **证据分级约定**：`[A]` 源码直证（含固定 Commit 永久链接与精确行号）；`[B]` 官方 README / 技术报告原文；`[C]` 基于已证实公式或代码结构的解析推导；`[D]` 参考硬件假设下的估算；`[U]` 公开资料未披露或当前版本已移除的内容。

---

## 1. 本章技术目标

在 DeepSeek-V4.1-Flash 的大规模专家并行（Wide-EP）推理与训练系统中，MoE 层的 All-to-All（`Dispatch` 与 `Combine`）以及 Engram 远端记忆查表是直接决定端到端延迟与集群算力利用率的通信命脉。然而，如果仅凭早期社区文章记忆 DeepEP V1，极易产生**版本错位误解**——在本文所依据的官方主分支快照 **DeepEP V2.6**（`009ee50ae7f0`）中，底层已发生彻底重构 `[A][B]`：

1. **NVSHMEM 与 V1 独立接口已彻底移除**：官方 README 明确声明 V2.5 已完全删除 V1 API、NVSHMEM 后端及旧版文档，NVSHMEM 不再是依赖 `[B]` [README.md#L24](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L24)。全库源码搜索 `nvshmem` / `ibgda` 命中数为 `0` `[A]`。
2. **全面切换至 NCCL GIN（GPU-Initiated Networking）设备端通信栈**：包括 `GDAKI`（NVIDIA 官方演进的 GPU-Direct Async Kernel-Initiated 后端）、`PROXY`、`GPI` 与 `EFA_GDA` 四种后端，并在运行时通过 DeepJIT 按实际探测到的 `ginType` 单后端特化编译 `[A]` [jit.hpp#L20-L47](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/runtime/jit.hpp#L20-L47)。
3. **高吞吐与低延迟 API 统一**：早期独立的 normal/low-latency buffer 已合并为统一的 `EPBuffer`，通过 `allow_hybrid_mode`（两级转发 vs 直连）、`do_cpu_sync`（CPU 精确尺寸同步 vs 纯 GPU 前缀和容量执行）、`defer_epilogue`（延迟 epilogue 与 PDL 重叠）以及 Cached `EPHandle` 实现场景切换 `[A][B]` [README.md#L34-L38](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L34-L38)。
4. **`ElasticBuffer` 拆分为 4 个专职 Buffer**：`EPBuffer`（专家并行）、`EngramBuffer`（远端单边 RDMA GET 记忆查表）、`PPBuffer`（纯 RDMA 流水线点对点）与 `BucketBuffer`（CP/DP 批量集合通信），共享 `BufferBase` 生命周期与 `BufferAllocator` 对称内存规划器 `[A][B]` [README.md#L18-L21](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L18-L21)。

读完本章后，读者将能够：

1. **理清 DeepEP V2.6 的分层架构与完整调用链**：掌握 Python → pybind11 `_C` → C++ `EPBuffer`/`EngramBuffer` → `comm::Context` (NCCL DevComm + Symmetric Windows) → DeepJIT → CUDA PTX/TMA/NCCL GIN Kernel 的全链路。
2. **精确剖析两级路由与缓冲区内存布局**：推导 `TokenLayout`、`BufferLayout`、`EPSignals` 与 `EngramLayout` 的字节对齐与地址映射公式。
3. **区分两条通信路径与两种同步语义**：理解 `Hybrid Mode`（3 类 Warp 角色 + 节点间/节点内两级转发）与 `Direct Mode`（单跳 LSA/GIN 直连），以及 `do_cpu_sync=True/False` 对 Decode 低延迟的关键影响。
4. **读懂 Engram 单边 RDMA GET 内核**：掌握 `__ballot_sync` + `__popc` 双缓冲环形请求聚合、Doorbell 批处理、`issue_counters` 跨 Warp 同步、`flush_async` 与 `engram_fetch_wait` 的异步完成契约，以及 `NCCL_WIN_GIN_ONLY` 对 CPU/GPU 远端内存的支持。
5. **完成单 Token 跨 GPU 搬运逐行源码追踪**：对照 `dispatch.cuh`、`combine.cuh`、`hybrid_dispatch.cuh` 与 `engram_fetch.cuh` 的真实代码，看清每一条 TMA / `cp.async` / `mbarrier` / `gin.put_data` / `gin.get` 指令。
6. **了解 Ascend NPU 移植形态**：对比 `DeepEP-Ascend`（`f5ea3045ba7f`）如何使用 HCOMM/UBMEM/URMA 与 AICPU 实现同等 API 与高达 375 GB/s（EP8 Dispatch）的实测性能。

### DeepEP V2.6 核心参数与对齐约束一览

| 常量 / 特性 | 源码定义 / 数值 | 作用说明 | 证据 |
| :--- | :--- | :--- | :--- |
| `kNumTMAAlignmentBytes` | `32` bytes | TMA 1D 搬运及 `hidden`/`sf`/`metadata` 字段对齐粒度 | `[A]` [compiled.cuh#L67](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/common/compiled.cuh#L67) |
| `kNumRDMAAlignmentBytes` | `64` bytes | 单个 Token 报文载荷与 `EPSignals`/`EngramWorkspace` 对齐粒度 | `[A]` [compiled.cuh#L68](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/common/compiled.cuh#L68) |
| `kNumAllocationAlignmentBytes` | `2 * 1024 * 1024` (2 MB) | 对称内存池、Workspace、LB 区与 CUDA VMM 分配对齐粒度 | `[A]` [compiled.cuh#L69](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/common/compiled.cuh#L69) |
| `kNumMaxRanks` | `1024` | 单个通信组最大 Rank 数上限（Scale-out / Scale-up 均受限于此） | `[A]` [compiled.cuh#L74-L78](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/common/compiled.cuh#L74-L78) |
| `kNumMaxQPs` / `kDefaultQPDepth` | `1024` / `1024` | 最大分配 GIN Context（QP）数与默认队列深度 | `[A]` [compiled.cuh#L80-L82](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/common/compiled.cuh#L80-L82) |
| `kNumMaxSignalBytes` | `32 * 1024 * 1024` (32 MB) | 信号窗口静态上限校验（`EPSignals` 与 `EngramWorkspace`） | `[A]` [compiled.cuh#L83](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/common/compiled.cuh#L83) |
| `EP_NUM_TOPK_IDX_BITS` | 默认 `64`（可选 `32`） | 编译期 Top-K 索引位宽；报文内部始终压缩为 32-bit `int` | `[A]` [compiled.cuh#L45-L57](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/common/compiled.cuh#L45-L57), [token.cuh#L12](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/layout/ep/token.cuh#L12) |
| `sf_pack_t` | `union { float fp32; int ue8m0x4; }` | 4 字节量化缩放因子打包单元，兼容 FP32 与 4×UE8M0 | `[A]` [compiled.cuh#L59-L62](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/common/compiled.cuh#L59-L62) |
| 最低软件栈要求 | CUDA 13.1+ / PyTorch 2.10+ / NCCL 2.32.3+ / Hopper+ / C++20 | 运行时需保留 CUDA Toolkit 与宿主编译器以支持 DeepJIT | `[B]` [README.md#L53-L63](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L53-L63) |

### Infra 工程师 60 秒速查卡（Architecture Cheat Sheet）

| 维度 | 核心结论（DeepEP V2.6 / DeepEP-Ascend 对照） |
| :--- | :--- |
| **设备端通信底座** | **NVSHMEM 已完全移除** `[A][B]`；全面切换为 **NCCL GIN**，运行时通过 DeepJIT（`jit.hpp#L20-L47`）单后端宏特化编译：`GDAKI`（核心默认）/ `PROXY` / `GPI` / `EFA_GDA`（全库 `nvshmem` 命中为 `0`）。 |
| **单 `EPBuffer` 正交组合** | 统一 `EPBuffer` 取代 V1 normal/low-latency 双库：`allow_hybrid_mode`（两级转发 vs 单跳直连）× `do_cpu_sync`（`True` Host 精确分配 vs `False` 纯 GPU 前缀和零同步）× `defer_epilogue`（延迟 epilogue + PDL 重叠）× Cached `EPHandle`（反向跳过 Notify 与槽位原子申请）。 |
| **`EngramBuffer` 硬约束** | 构造期强制 `NCCL_GIN_TYPE=3`（仅 GDAKI，`engram.py#L86`），远端表注册为 `NCCL_WIN_GIN_ONLY`（支持 GPU 或 NUMA 锁页 CPU 内存）；单核一次发射 `L` 层 `gin.get` + `gin.flush_async`，消费前逐层 `engram_fetch_wait`；FP8 Scale 经 NVLink LSA 独立分流。 |
| **`DeepEP-Ascend` 通信栈** | API 对齐 V2.5，底层为 **HCCL/HCOMM + UBMEM（Scale-up）+ URMA（UBC_CTP/UB_RTP）**，AI Core 按 64 B **WQEBB** 直写 Jetty SQE 并敲 `sq_doorbell_addr`；支持 **AICPU** 协处理（显式 `dc cvac`/`civac`），**不含 SDMA**；暂不支持 EP Hybrid、CPU Engram 与 Graph Capture `[A][B]`。 |
| **关键环境变量** | • 诊断/建链：`EP_GIN_GDAKI_DEBUG=1`（编译期注入 `-DNCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG=1`）、`EP_BUFFER_DEBUG=1`、`EP_JIT_DEBUG=1`、`EP_SUPPRESS_NCCL_CHECK=0`、`EP_DISABLE_GIN=0`<br>• 后端/窗口：`NCCL_GIN_TYPE=3`（Engram 强制）、`NCCL_WIN_STRIDE`、`EP_NUM_MAX_LOCAL_RANKS=16`<br>• 网络/QoS：`EP_OVERRIDE_RDMA_SL` > `sl_idx` > `EP_DEFAULT_RDMA_SL`；网卡建议 `PCI_ATOMIC_MODE=4`<br>• 运行/剖析：`EP_REUSE_NCCL_COMM=1`、`EP_AVOID_RECORD_STREAM=0`、`EP_USE_NVIDIA_TOOLS=1`、`EP_DISABLE_BARRIER_PROFILING=0` |

**主瓶颈象限（快速定位决策表）**：

```text
                        低延迟 / 控制面敏感（小 Batch）
                                      ▲
          [象限 II: Doorbell/同步受限] │ [象限 I: 原子/建链/尾延迟受限]
          • Direct Decode / 小 EP     │ • Hybrid 小包 / Engram 稀疏查表
          • 特征: Host 轮询/GIL/QP 锁  │ • 特征: NIC Atomic 限流、tail 滞后
          • 抓手: do_cpu_sync=False,  │ • 抓手: PCI_ATOMIC_MODE=4,
                  num_qps=min(SM,9),  │         doorbell_threshold,
                  Cached EPHandle     │         SL/VL 隔离 + AR
     计算/HBM ◄───────────────────────┼───────────────────────► 跨机网络/RDMA
     (Scale-up NVLink)                │                         (Scale-out IB/RoCE)
          [象限 III: HBM/SM 争用受限]  │ [象限 IV: 跨节点带宽/Incast 受限]
          • 单机 EP / Combine 归约     │ • Prefill / 训练 Wide-EP64+
          • 特征: epilogue 读写与      │ • 特征: RDMA 饱和或热点 straggler
                  计算抢占 SM/HBM      │ • 抓手: allow_hybrid_mode=True,
          • 抓手: defer_epilogue+PDL, │         prefer_overlap_with_compute,
                  或切 Mega-MoE       │         EPLB / lb_* 动态冗余副本
                                      ▼
                        高吞吐 / 数据面饱和（大 Batch）
```

**Top-3 锁定 SHA 源码永久链接（建议第一优先级直达）**：
1. **Direct / Hybrid 核心数据面**：[dispatch.cuh#L279-L390](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/dispatch.cuh#L279-L390) 与 [hybrid_dispatch.cuh#L338-L646](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L338-L646)（`009ee50ae7f0`）
2. **Engram 单边 RDMA GET**：[engram_fetch.cuh#L109-L207](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L109-L207)（`009ee50ae7f0`）
3. **Ascend Jetty 64 B WQEBB 组包**：[DeepEP-Ascend/handle.hpp#L660-L721](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/include/deep_ep/comm/handle.hpp#L660-L721)（`f5ea3045ba7f`）

---

## 2. 架构图与文字解读

### 图 7：DeepEP V2.6 通信全路径架构图

下图完整展示了 DeepEP V2.6 在 **节点内 NVLink P2P（`ncclTeamTagLsa`）** 与 **节点间 InfiniBand/RDMA（`NCCL GIN` / `GDAKI`）** 上的三条核心数据通路：
1. **High-Throughput Hybrid 引擎**（多节点两级转发：`hybrid_dispatch.cuh` / `hybrid_combine.cuh`，默认配合 `do_cpu_sync=True` 与 `defer_epilogue=True` 用于训练与 Prefill）；
2. **Low-Latency / Direct 引擎**（单跳直连：`dispatch.cuh` / `combine.cuh`，配合 `do_cpu_sync=False` 与纯 GPU 前缀和消除 Host 同步气泡用于 Decode 与单机 EP）；
3. **Single-sided Engram RDMA Fetch**（单边 `gin.get` 直读远端 CPU/GPU `NCCL_WIN_GIN_ONLY` 存储分片，并行经 LSA 拉取 FP8 Scaling Factor）。

```mermaid
flowchart TB
    subgraph API["Python API 层 (deep_ep/buffers/)"]
        EPBuf["EPBuffer (统一高吞吐 & 低延迟 EP 接口)"]
        EngBuf["EngramBuffer (多层级远端 N-gram 表拉取)"]
        OtherBuf["BucketBuffer (CP/DP) & PPBuffer (流水线)"]
        EventObj["EventOverlap + Deferred Epilogue Hook"]
        EPBuf --> EventObj
    end

    subgraph Runtime["C++ Runtime & NCCL GIN 抽象层 (csrc/ & comm/handle.cuh)"]
        Ctx["comm::Context (ncclDevComm_t + DeepJIT 单后端特化)"]
        WinSig["signal_window (NCCL_WIN_STRICT_ORDERING, EPSignals / EngramWorkspace)"]
        WinData["data_window (NCCL_WIN_DEFAULT, 对称收发 Buffer + LB Region)"]
        WinGin["rdma_storage_windows (NCCL_WIN_GIN_ONLY, GPU 或 NUMA CPU 内存)"]
        GinBackends["NCCL GIN 运行时后端: GDAKI / PROXY / GPI / EFA_GDA"]
        Ctx --> WinSig
        Ctx --> WinData
        Ctx --> WinGin
        Ctx --> GinBackends
    end

    API --> Runtime

    subgraph HybridPath["引擎 1: High-Throughput Hybrid 两级路由 (allow_hybrid_mode=True, num_scaleout_ranks > 1)"]
        direction TB
        H_Notify["Notify Warps (4 warps): 统计 rank/expert -> put_signal(Rail) -> put_value/red_add_rel(LSA)"]
        H_SO["Scale-out Warps (1 warp/ch): TMA preload -> 节点级去重 -> gin.put_data(ncclTeamTagRail)"]
        H_NIC["IB/RoCE 网络 (Rail-optimized 跨节点 RDMA, 每目标节点仅发 1 份)"]
        H_Fwd["Forward Warps (1 warp/ch): 轮询 signaled_tail -> TMA load -> NVLink 级去重 -> TMA store(LSA)"]
        H_Epi["dispatch_copy_epilogue / combine_reduce_epilogue (PDL 重叠, zero_padding / bias / FP32)"]
        H_Notify -.->|"do_cpu_sync=True 写 mapped_host_workspace"| H_Epi
        H_SO --> H_NIC --> H_Fwd --> H_Epi
    end

    subgraph DirectPath["引擎 2: Low-Latency / Direct 单跳直连 (num_scaleout_ranks == 1 或 do_cpu_sync=False Decode)"]
        direction TB
        D_Notify["Notify Warps (Cached Handle 可设为 0): SM0 汇总并直写对端计数器"]
        D_Disp["Dispatch/Combine Warps: TMA load + cp.async SF -> Rank 去重"]
        D_NVL["同节点 NVLink P2P (ncclGetLsaPointer + ptx::tma_store_1d)"]
        D_RDMA["跨节点单跳 RDMA (gin.put_data<ncclTeamTagWorld> via GDAKI)"]
        D_NoSync["do_cpu_sync=False: 无 Host 等待, 下游 GEMM 读 GPU 端 psum_num_recv_tokens_per_expert"]
        D_Notify --> D_Disp
        D_Disp -->|"is_nvlink_accessible == true"| D_NVL
        D_Disp -->|"is_nvlink_accessible == false"| D_RDMA
        D_NVL --> D_NoSync
        D_RDMA --> D_NoSync
    end

    subgraph EngramPath["引擎 3: Single-sided Engram RDMA Fetch (engram_fetch.cuh)"]
        direction TB
        E_Issue["Issue Warps: __ballot_sync/__popc 双缓冲聚合 -> gin.get(ncclGin_SegmentMixed)"]
        E_Remote["远端 CPU/GPU RDMA Storage Shard (NCCL_WIN_GIN_ONLY, 单边读无远端 SM 参与)"]
        E_SF["SF Warps (4 warps/SM): NVLink LSA 直读 sf_shards -> 列主序 TMA 对齐写入"]
        E_Flush["issue_counters 多 Warp Barrier -> gin.flush_async -> last_gin_requests[L][peer_ctx]"]
        E_Wait["每层独立 Hook: engram_fetch_wait_impl -> gin.wait(last_gin_req)"]
        E_Issue --> E_Remote
        E_Issue --> E_Flush --> E_Wait
        E_SF --> E_Wait
    end

    subgraph LBPath["NVLink 动态冗余专家负载均衡 (EPBuffer.lb_*)"]
        LB_Map["lb_get_redundancy_mapping -> remapped_topk_idx & redundancy_mapping"]
        LB_Pref["lb_prefetch_weights (NVLink 推送权重与 Scale 到 LB Region)"]
        LB_Red["lb_reduce_grads (NVLink 拉取并原地累加 FP32 梯度)"]
        LB_Map --> LB_Pref --> LB_Red
    end

    Runtime --> HybridPath
    Runtime --> DirectPath
    Runtime --> EngramPath
    Runtime --> LBPath
```

**图 7 关键架构解读**：

1. **三类对称内存窗口隔离** `[A]` [context.cpp#L204-L229](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/kernels/comm/context.cpp#L204-L229)：
   - `signal_window` 注册为 `NCCL_WIN_STRICT_ORDERING`，专门存放屏障与计数信号（`EPSignals` / `EngramWorkspace`），确保跨节点原子信号与状态翻转具有严格序语义；
   - `data_window` 注册为 `NCCL_WIN_DEFAULT`，允许宽松序（Relaxed Ordering）以最大化 Token 载荷吞吐，同时在启用 `enable_lsa_multimem` 时可映射为 NVLink Multimem 多播指针；
   - `rdma_storage_windows` 仅在 `EngramBuffer`（`num_rdma_storage_bytes > 0`）下注册为 `NCCL_WIN_GIN_ONLY`，可将巨大 N-gram 查找表放在 **NUMA 绑定 CPU 锁页内存**或独立 GPU 分片中，仅暴露给网卡 NIC 做单边 RDMA GET。
2. **为什么 Hybrid Mode 能大幅削减跨节点 RDMA 流量？**
   在多节点场景（例如 8 机 64 卡），一个 Token 的 Top-6 专家若分散在远端同一节点的 3 张 GPU 上：
   - **Direct 模式**：发送端需要向这 3 张 GPU 各自发起 1 次跨机 RDMA `put_data`（共 3 份 RDMA 流量）；
   - **Hybrid 模式**：Scale-out Warp 按 `dst_expert_idx / kNumExpertsPerScaleout` 对**目标节点（Rail）去重**，通过同 Rail 网卡仅发 **1 份**到远端节点对应序号的 GPU（如本卡 `scaleup_rank_idx=k` 发往远端节点 `scaleup_rank_idx=k`），再由远端该 GPU 的 **Forward Warp** 经高带宽 NVLink 扇出转发给目标节点内的 3 张卡 `[A]` [hybrid_dispatch.cuh#L395-L418](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L395-L418), [hybrid_dispatch.cuh#L552-L596](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L552-L596)。
3. **为什么 Engram Fetch 选择单边 `gin.get` 而非双边 `put`？**
   Engram 查表属于典型的“读稀疏大表”模式：远端节点存储只读的 N-gram Embedding 分片（甚至驻留在 CPU Host DRAM 上），无需远端 GPU 消耗 SM 参与打包发送；本地 Issue Warp 只需直接向网卡投递 RDMA READ（`gin.get`）描述符即可完成零远端算力介入的跨机拉取 `[A]` [engram_fetch.cuh#L124-L129](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L124-L129)。

---

## 3. 原理解释

### 3.1 完整目录结构与 Python → C++ → CUDA/GIN 调用链

DeepEP V2.6 共收录 **128 个文件**，采用“薄 Python 包装 + C++20 宿主扩展 + DeepJIT 运行时编译 Header-only CUDA 内核”的三层解耦设计 `[A]`：

```text
repos/DeepEP/
├── deep_ep/
│   ├── __init__.py                     # 包导出与 NCCL 兼容性检查
│   ├── buffers/
│   │   ├── allocator.py                # BufferAllocator：构造前对称张量规划器
│   │   ├── base.py                     # BufferBase：统一生命周期/destroy 管理
│   │   ├── ep.py                       # EPBuffer, EPHandle（dispatch/combine/lb_*）
│   │   ├── engram.py                   # EngramBuffer（GPU/CPU 存储与逐层 fetch hook）
│   │   ├── bucket.py                   # BucketBuffer（CP/DP 集合通信与 session）
│   │   └── pp.py                       # PPBuffer（RDMA-only 流水线 send/recv）
│   ├── comm/                           # handle.py, barrier.py, stream.py
│   ├── utils/                          # event.py(EventOverlap), envs.py, gate.py, math.py, testing.py
│   └── include/deep_ep/                # ★ DeepJIT 编译追踪的设备端 Header-only 内核树
│       ├── common/                     # compiled.cuh, ptx.cuh(632L), math.cuh, exception.cuh
│       ├── comm/                       # handle.cuh(NCCLGin), barrier.cuh(get_qp_mode/gpu_barrier)
│       ├── layout/                     # ep/{token,workspace,eplb}.cuh, engram/workspace.cuh, bucket/*
│       └── impls/
│           ├── ep/                     # dispatch.cuh, combine.cuh, hybrid_dispatch.cuh,
│           │                           # hybrid_combine.cuh, dispatch_copy_epilogue.cuh,
│           │                           # combine_reduce_epilogue.cuh, combine_utils.cuh,
│           │                           # lb_get_redundancy_mapping.cuh, prefetch_weights.cuh, reduce_grads.cuh
│           ├── engram/                 # engram_fetch.cuh, engram_fetch_wait.cuh
│           ├── bucket/                 # all_gather, reduce_scatter, all_reduce, send_recv, ring_send_recv
│           └── pp/                     # pp_send_recv.cuh
└── csrc/
    ├── python_api.cpp                  # pybind11 _C 模块入口（注册 6 组 API）
    ├── runtime/jit.hpp                 # DeepJIT 懒初始化与 NCCL_GIN_* 编译宏注入
    ├── buffers/{base,ep,engram,bucket,pp}.hpp
    ├── comm/{api,barrier,handle,stream}.hpp
    └── kernels/
        ├── comm/{context.cpp,symmetric.hpp,barrier.hpp,api.hpp}
        ├── ep/{dispatch,combine,lb_get_redundancy_mapping,prefetch_weights,reduce_grads}.hpp
        ├── engram/engram.hpp
        ├── bucket/*.hpp
        └── pp/pp_send_recv.hpp
```

一次 `EPBuffer.dispatch()` 的精确调用链如下 `[A]`：

1. **Python 入口**：`EPBuffer.dispatch()`（[ep.py#L594-L789](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/ep.py#L594-L789)）解析 `handle`（是否 Cached 模式）、通过 `get_theoretical_num_sms()` 和 `get_theoretical_num_qps()` 估算 SM 与 QP 数，并调用 `self.runtime.dispatch(...)`。
2. **pybind11 绑定位**：`csrc/python_api.cpp`（[python_api.cpp#L19-L51](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/python_api.cpp#L19-L51)）将 `EPBuffer`、`EngramBuffer`、`EventHandle`、`comm` 等暴露至 `deep_ep._C`。
3. **C++ 编排层**：`ep::EPBuffer::dispatch()`（[ep.hpp#L332-L812](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/buffers/ep.hpp#L332-L812)）完成流控制序曲（`stream_control_prologue`）、调用 `launch_dispatch()`，并将 CPU 计数等待 + `launch_dispatch_copy_epilogue()` 封装为 `epilogue` lambda：若 `defer_epilogue=True`，则直接返回 `(None, event, epilogue_hook)`；否则立刻在 `comm_stream` 执行。
4. **JIT 特化与启动层**：`launch_dispatch()`（[dispatch.hpp#L31-L166](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/kernels/ep/dispatch.hpp#L31-L166)）根据 `num_scaleout_ranks == 1` 选择 `dispatch_impl`（Direct）或 `hybrid_dispatch_impl`（Hybrid），通过 `jit->compile(...)` 按模板参数即时编译并启动**协作网格内核**（`cooperative = true`，`cluster_dim = dim3(2 - (num_sms % 2), 1, 1)`）。
5. **设备端通信层**：内核内部调用 `comm::NCCLGin`（[handle.cuh#L11-L304](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/comm/handle.cuh#L11-L304)）统一封装 `ncclGetLsaPointer`（NVLink P2P）与 `ncclGin`（`put`/`get`/`signal`/`putValue`/`flushAsync`/`wait`）。

---

### 3.2 NCCL GIN、GDAKI、NVSHMEM 与 IBGDA 真实使用情况核查

在 DeepSeek 生态的历史演进中，不同阶段对底层通信库的依赖常被混淆。基于本仓库 `009ee50ae7f0` 的全文检索结果，真实状态如下 `[A][B]`：

| 通信技术名词 | 当前 DeepEP V2.6 是否使用 | 源码实证与准确描述 |
| :--- | :---: | :--- |
| **NVSHMEM** | **否（已完全移除）** | V2.5 移除 V1 API 与 NVSHMEM 后端 `[B]` [README.md#L24](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L24)；源码 `nvshmem` 命中 0 处 `[A]`。 |
| **自研 IBGDA** | **否（由 NCCL GIN GDAKI 承接）** | 仅在注释中保留历史习惯称呼（如 `hybrid_dispatch.cuh#L441` 注释 `"overlapping with the IBGDA issues"` `[A]`）；实际全部经 `ncclGin` 调用。 |
| **NCCL GIN** | **是（唯一设备端通信抽象）** | 通过 `ncclDevCommCreate` 分配 `ginContextCount = num_allocated_qps` 且 `ginExclusiveContexts = true` `[A]` [context.cpp#L139-L140](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/kernels/comm/context.cpp#L139-L140)。 |
| **GDAKI** | **是（核心默认/Engram 强制后端）** | `jit.hpp` 注入 `-DNCCL_GIN_GDAKI_ENABLE=1` `[A]` [jit.hpp#L25](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/runtime/jit.hpp#L25)；`EngramBuffer` 强制设 `NCCL_GIN_TYPE=3`（仅 GDAKI）`[A]` [engram.py#L84-L88](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/engram.py#L84-L88)；支持环境变量 `EP_GIN_GDAKI_DEBUG=1` `[A]` [jit.hpp#L71-L72](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/runtime/jit.hpp#L71-L72)。 |
| **PROXY / GPI / EFA_GDA** | **是（由运行时 NCCL 属性探测）** | `jit.hpp` 同样支持 `-DNCCL_GIN_PROXY_ENABLE`、`NCCL_GIN_GPI_ENABLE`、`NCCL_GIN_EFA_GDA_ENABLE` 单后端编译 `[A]` [jit.hpp#L26-L28](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/runtime/jit.hpp#L26-L28)。 |
| **NVLink Multimem** | **仅 `BucketBuffer` 归约使用** | `context.cpp` 通过 `enable_lsa_multimem` 请求 `ncclGetLsaMultimemDevicePointer` `[A]` [context.cpp#L118-L123](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/kernels/comm/context.cpp#L118-L123), [context.cpp#L208-L209](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/kernels/comm/context.cpp#L208-L209)。 |

---

### 3.3 High-Throughput（Prefill/Training）vs Low-Latency（Decode）实现差异

在 DeepEP V2.6 中，“高吞吐”和“低延迟”不再是两套割裂的库，而是由 **`allow_hybrid_mode`、`do_cpu_sync`、`defer_epilogue` 与 `Cached EPHandle`** 正交组合出的运行模式 `[A][B]`：

| 对比维度 | High-Throughput（Training / Prefill 典型配置） | Low-Latency（Decode / 小 Batch 典型配置） | 源码证据 |
| :--- | :--- | :--- | :--- |
| **路由拓扑开关** | `allow_hybrid_mode=True` → 多机走 `hybrid_dispatch_impl` / `hybrid_combine_impl` | 单机 NVLink 或小规模多机可走 `dispatch_impl` / `combine_impl`（`num_scaleout_ranks == 1`），跳过两级转发缓冲与节点间轮询 | `[A]` [dispatch.hpp#L89-L114](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/kernels/ep/dispatch.hpp#L89-L114) |
| **CPU 同步 (`do_cpu_sync`)** | `True`：GPU SM0 将对齐后的计数编码写入 `mapped_host_workspace`，CPU 侧释放 GIL 轮询并按**精确尺寸**分配输出张量 | `False`：完全跳过 `mapped_host_workspace` 写入与 CPU 轮询，按 `num_max_tokens_per_rank` 容量分配，下游 GEMM 直接消费 GPU 端 `psum_num_recv_tokens_per_expert` | `[A]` [dispatch.cuh#L223-L229](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/dispatch.cuh#L223-L229), [ep.hpp#L635-L665](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/buffers/ep.hpp#L635-L665) |
| **RDMA 启动路径** | 全部由 GPU Warp 绕过 CPU 直接投递 `gin.put_data`（底层为 GDAKI 时零 CPU 介入）；Scale-out Warp 按节点去重并每 6 个 Token 聚合更新 Tail | 同样纯 GPU-initiated `gin.put_data<ncclTeamTagWorld>`；可配合 `num_qps = min(num_sms, 9)` 减少 Doorbell 开销 | `[A]` [ep.py#L585-L592](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/ep.py#L585-L592), [hybrid_dispatch.cuh#L27](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L27) |
| **QP 分配策略** | Hybrid 默认分配 `65` 个（快 RDMA Atomic）或 `129` 个（含 1 个 Notify 专用 QP），尽量让每个 Channel 独享 QP | Direct 默认分配 `17` 个 QP（1 个 Notify + 16 个数据）；`get_qp_mode` 在 `num_sms <= num_qps` 时退化为 `NCCL_GIN_RESOURCE_SHARING_CTA` 降低锁竞争 | `[A]` [ep.py#L332-L339](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/ep.py#L332-L339), [barrier.cuh#L53-L83](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/comm/barrier.cuh#L53-L83) |
| **反向/重放优化** | 训练保存 `EPHandle` 后，`combine_backward` 调用 `dispatch(handle=handle)` 走 **Cached Mode**：`num_notify_warps = 0`、`kReuseSlotIndices = true`，完全跳过 Notify 计数与槽位原子申请 | 推理每次路由决策更新均需 fresh dispatch；`do_cpu_sync=False` 避免同步停顿，并可通过 `do_zero_padding=True` 清理对齐间隙 | `[A]` [dispatch.hpp#L64-L66](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/kernels/ep/dispatch.hpp#L64-L66), [README.md#L173](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L173) |
| **重叠与 Epilogue** | `defer_epilogue=True` + `async_with_compute_stream=True`：主通信核在 `comm_stream` 执行并调用 `cudaTriggerProgrammaticLaunchCompletion()`，延迟的 CPU 计数等待与 `copy/reduce_epilogue` 在用户调用 `.wait()` 时于 `current_stream` 触发 | 无独立计算可重叠时立即 `.wait()`；也可在 NVLink 域内直接改用 DeepGEMM Mega-MoE（见 [第 03 章](./03_MoE与专家路由.md)）将 Dispatch+GEMM+Combine 融为单核 | `[A]` [dispatch.cuh#L399](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/dispatch.cuh#L399), [ep.hpp#L797-L805](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/buffers/ep.hpp#L797-L805) |

---

### 3.4 `EventOverlap`、Hook 机制与 GPUDirect RDMA

1. **`EventOverlap` 与 Deferred Epilogue** `[A]` [event.py#L8-L106](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/utils/event.py#L8-L106)：
   - `EventOverlap` 封装底层 CUDA `EventHandle` 与一个可选的 `hook_after_wait` 回调；
   - 当调用 `buffer.dispatch(..., async_with_compute_stream=True, defer_epilogue=True)` 或 `buffer.combine(...)` 时，C++ 层先在 `comm_stream` 上等待 `previous_event`（如有），发射通信核，随后直接将后续 epilogue 包装成 `epilogue_hook` 注册进 `event_overlap.register_hook_after_wait(...)`；
   - 主计算流可在通信后台执行期间继续运行独立算子（例如 Shared Expert 或 Attention 投影）；直到用户调用 `event.current_stream_wait()`（或 `.wait()` / 退出 `with event:` 上下文），才同步事件并在当前流执行 `dispatch_copy_epilogue_impl` 或 `combine_reduce_epilogue_impl`（甚至可直接消费中间计算刚刚产出的 `bias` 张量 `[B]` [README.md#L300](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L300)）。
   - 如果启用了 `deterministic=True`，`EPHandle.deterministic_sort` 也会作为 `hook_after_wait` 挂载，在 `.wait()` 后按 `src_token_global_idx` 重排接收结果（Expand 模式下为两级排序：先按专家 ID，再按源全局 Token 索引）`[A]` [ep.py#L113-L206](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/ep.py#L113-L206)。
2. **GPUDirect RDMA 与 CUDA VMM 对称内存分配** `[A]` [symmetric.hpp#L43-L77](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/kernels/comm/symmetric.hpp#L43-L77)：
   - `symmetric::DeviceContext::build_alloc_prop` 为 GPU 显存分配设置 `CU_MEM_ALLOCATION_TYPE_PINNED` 与 `prop.allocFlags.gpuDirectRDMACapable = 1`，在 CUDA 13+ 下校验 `CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED`；
   - 同时请求 `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR` 以及（若硬件支持）`CU_MEM_HANDLE_TYPE_FABRIC` 句柄，实现跨进程与多机 NVLink Fabric（GB200/NVL72 等大 Scale-up 域）对称映射；
   - 对 CPU-backed Engram 存储，则使用 `CU_MEM_LOCATION_TYPE_HOST_NUMA` 绑定 GPU 最近的 NUMA 节点，并跳过 Fabric 句柄。

---

### 3.5 动态冗余专家负载均衡（`lb_*` 原语）

为应对专家热点（Hotspot Experts）导致的 straggler 慢卡与通信倾斜，DeepEP V2.5/V2.6 借鉴 MoonEP 与 UltraEP 思想，在 `EPBuffer` 中内置了独立 `LB Region`（不占用 dispatch/combine 缓冲）与三项原语 `[A][B]` [README.md#L343-L394](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L343-L394)：

- `lb_get_redundancy_mapping(topk_idx, num_experts, num_redundant_experts_per_rank, token_alignment=128)`：跨 EP 组统计路由分布，在每个 **NVLink 域内**均衡对齐后的专家负载，返回重定向后的 `remapped_topk_idx` 与域内共享的 `redundancy_mapping`（形状 `[num_nvlink_ranks, Q]`，`int32`）；
- `lb_prefetch_weights(redundant_expert_weights, expert_weights, redundancy_mapping)`：前向专家 GEMM 之前，按 `redundancy_mapping` 将热点原始专家的权重及量化 Scale 经 NVLink 推送到副本槽位（支持张量序列打包传输，要求每专家字节数为 32B 对齐）；
- `lb_reduce_grads(redundant_expert_grads, expert_grads, redundancy_mapping)`：反向传播时，经 NVLink 拉取副本专家的 FP32 梯度并**原地累加**到原始专家梯度上。

注意这与 DeepInfer 推理期离线/周期性 EPLB（见 [第 03 章](./03_MoE与专家路由.md)）形成互补：后者在重排周期内搬运权重，而 `lb_*` 原语允许在单批/逐层粒度上做动态 NVLink 副本切换。

---

## 4. 数学公式与张量维度演进

### 4.1 `TokenLayout` 字节对齐与单报文大小

在 `deep_ep/include/deep_ep/layout/ep/token.cuh` 中，每个跨 GPU 搬运的 Token 报文由 `hidden`、`sf`（量化缩放因子）和 `metadata` 顺序拼接，并在可选尾部附加一个 `mbarrier`（仅 Shared Memory 临时缓冲启用 `kWithMBarrier=true`）`[A]` [token.cuh#L10-L41](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/layout/ep/token.cuh#L10-L41)：

$$
B_{\text{meta}} = K \cdot (\text{sizeof(int)} + \text{sizeof(float)}) + \mathbb{I}[\text{with\_meta}] \cdot (1 + K) \cdot \text{sizeof(int)} = \begin{cases} 12K + 4 & \text{Dispatch (with\_meta=true)} \\ 8K & \text{Combine (with\_meta=false)} \end{cases}
$$

$$
B_{\text{token}}(\text{kWithMBarrier}) = \text{align}_{64}\!\Big(\text{align}_{32}(B_{\text{hidden}}) + \text{align}_{32}(B_{\text{sf}}) + \text{align}_{32}(B_{\text{meta}})\Big) + \mathbb{I}[\text{kWithMBarrier}] \cdot \text{align}_{32}(\text{sizeof(mbarrier)})
$$

**代入 DeepSeek-V4.1-Flash 参数验算** `[C]`（$d = 5120$, $K = 6$, per-32 `ue8m0` 缩放因子每 4 个打包为 1 个 `sf_pack_t`）：
- **FP8 Dispatch 报文**：
  - $B_{\text{hidden}} = 5120 \times 1 = 5120\text{ B}$（已是 32B 倍数）；
  - 每 Token 有 $5120 / 32 = 160$ 个 `ue8m0`（160 B），对应 `num_sf_packs = 160 / 4 = 40`，即 $B_{\text{sf}} = 40 \times 4 = 160\text{ B}$；
  - $B_{\text{meta}} = 12 \times 6 + 4 = 76\text{ B}$，对齐到 32B 为 $96\text{ B}$；
  - 总报文：$B_{\text{token}}^{\text{disp}} = \text{align}_{64}(5120 + 160 + 96) = \text{align}_{64}(5376) = \mathbf{5376\text{ B}}$（Metadata 仅占 **1.78%** 开销，TMA/RDMA 双重满对齐）。
- **BF16 Combine 报文**：
  - $B_{\text{hidden}} = 5120 \times 2 = 10240\text{ B}$；$B_{\text{sf}} = 0$；
  - $B_{\text{meta}} = 8 \times 6 = 48\text{ B}$，对齐到 32B 为 $64\text{ B}$；
  - 总报文：$B_{\text{token}}^{\text{comb}} = \text{align}_{64}(10240 + 0 + 64) = \mathbf{10304\text{ B}}$。
  - 若开启 `allow_multiple_reduction=False` 的 `kDoExpandedSend` 反向发包模式，则无需回传 `topk_weights`，每条活跃专家槽位直接搬运 10240 B 激活载荷。

### 4.2 两级通信期望流量与解析 SM 估算模型

`EPBuffer.get_theoretical_num_sms()`（[ep.py#L463-L573](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/ep.py#L463-L573)）在均匀随机路由假设下，给出了**无需 auto-tuning 的解析通信量与 SM 数估算公式** `[A][C]`：

将 $N_e$ 个专家均匀划分到 $G$ 个组（当 $G = R_{\text{so}}$ 为节点数，当 $G = R = R_{\text{so}} \cdot R_{\text{su}}$ 为总卡数），每个 Token 在 Top-$K$ 路由下**命中的不同组数的期望值**为：

$$
E[G_{\text{hit}}] = G \cdot \left(1 - \frac{\binom{N_e - N_e/G}{K}}{\binom{N_e}{K}}\right)
$$

记 $k_{\text{so}} = E[R_{\text{so,hit}}]$（节点命中期望），$k_{\text{all}} = E[R_{\text{hit}}]$（卡命中期望）。归一化到**每 1 份 Scale-up 接收流量**（即 `dispatch_copy_epilogue` 的 HBM 读量），两种模式的每 Token 物理链路流量为：

- **Hybrid 模式**（$R_{\text{so}} > 1$）：
  $$
  T_{\text{RDMA}}^{\text{hybrid}} = \frac{k_{\text{so}}}{k_{\text{all}}} \left(1 - \frac{1}{R_{\text{so}}}\right), \qquad T_{\text{NVLink}}^{\text{hybrid}} = 1 - \frac{1}{R_{\text{su}}}
  $$
- **Direct 模式**（$R_{\text{so}} = 1$）：
  $$
  T_{\text{RDMA}}^{\text{direct}} = \frac{R - R_{\text{nvl}}}{R}, \qquad T_{\text{NVLink}}^{\text{direct}} = \frac{R_{\text{nvl}}}{R}\left(1 - \frac{1}{R_{\text{nvl}}}\right)
  $$

**数值直觉（以 V4.1-Flash $N_e=384, K=6$, 8 机 × 8 卡 = EP64 为例）** `[C]`：
- $k_{\text{so}} = 8 \cdot (1 - \binom{336}{6}/\binom{384}{6}) \approx \mathbf{4.42}$ 个节点；
- $k_{\text{all}} = 64 \cdot (1 - \binom{378}{6}/\binom{384}{6}) \approx \mathbf{5.77}$ 张卡；
- Hybrid 下跨节点 RDMA 流量相对 Direct 降低约 $1 - \frac{4.42}{5.77} \approx \mathbf{23.4\%}$（且节点越少、单机卡数越多或 Top-$K$ 越大，节流比越高；例如 4 机 × 16 卡下 $k_{\text{so}} \approx 3.29$，RDMA 流量降低 **43%**！）。

最终瓶颈链路选为 $\max(T_{\text{RDMA}}/B_{\text{RDMA}},\, T_{\text{NVLink}}/B_{\text{NVLink}})$，按 Dispatch 与 Combine 四项 HBM 读写带宽约束取最大值，乘以 `1.3` 安全余量并向上对齐到 4 的倍数 `[A]` [ep.py#L544-L564](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/ep.py#L544-L564)：

$$
N_{\text{SM}} = \text{align}_4\!\left(\max\!\left(4,\; \left\lceil 1.3 \cdot \frac{B_{\text{bnd}}}{T_{\text{bnd}}} \cdot \max\!\left(\frac{W_{\text{r}}^{\text{disp}}}{B_{\text{SM,r}}},\; \frac{W_{\text{w}}^{\text{disp}}}{B_{\text{SM,w}}},\; \frac{W_{\text{r}}^{\text{comb}}}{B_{\text{SM,r}}},\; \frac{W_{\text{w}}^{\text{comb}}}{B_{\text{SM,w}}}\right) \right\rceil\right)\right)
$$

其中 $W_{\text{r}}^{\text{comb}} = W_{\text{w}}^{\text{disp}} - T_{\text{NVLink}}$、$W_{\text{w}}^{\text{comb}} = W_{\text{r}}^{\text{disp}} + T_{\text{NVLink}}$。若 `prefer_overlap_with_compute=False`，则取 $\max(N_{\text{SM}}, 64)$ 以牺牲计算 SM 换取极致纯通信吞吐。

### 4.3 张量维度演进（以 `do_expand=True`, BF16/FP8 为例）

| 阶段 | 张量名称 | 形状 | Dtype | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| Dispatch 输入 | `x` / `(x, sf)` | `[T, d]` / `([T, d], [T, d/32/4])` | `bf16` / `(fp8_e4m3fn, int32)` | 本卡 Token 与可选缩放因子 |
| Dispatch 输入 | `topk_idx` / `topk_weights` | `[T, K]` / `[T, K]` | `topk_idx_t` / `fp32` | 路由专家 ID（`-1` 表示丢弃）与权重 |
| Dispatch 输出 | `recv_x`（Expand） | `[T_exp, d]` | 同输入 | `do_cpu_sync=True` 时为精确对齐总行数；`False` 时为容量上限 |
| Dispatch 输出 | `recv_topk_weights`（Expand） | `[T_exp]` | `fp32` | 展平为 1D，每专家槽位对应 1 个权重 `[B]` |
| Handle 元数据 | `psum_num_recv_tokens_per_scaleup_rank` | `[R_su]` | `int32` | 去重后的 Scale-up 接收 Token **包容前缀和** |
| Handle 元数据 | `psum_num_recv_tokens_per_expert` | `[N_e/R]`（Expand）或 `[N_e/R + 1]` | `int32` | 本地专家对齐后的接收前缀和（供 Grouped GEMM 定位） |
| Combine 输入 | `x` | `[T_exp, d]` | `bf16` | 专家输出（必须 BF16；已乘 `recv_topk_weights`）`[B]` |
| Combine 输出 | `combined_x` | `[T, d]` | `bf16` 或 `fp32` | 归约并融合可选 `bias_0`、`bias_1`（如 Shared Expert） |
| Engram Fetch 输入 | `indices` | `[L, T, E_tok]` | `int32` | 多层一次性投递，返回 `L` 个逐层 wait hook `[B]` |

---

## 5. 真实源码定位

以下全部永久链接均锁定于 `sources/commits.json` 记录的真实 Commit SHA：
- `DeepEP`：`009ee50ae7f076c2e73a15318a4429a442971c5f`
- `DeepEP-Ascend`：`f5ea3045ba7f5c181b10f804f1eabd572db7b431`

| 模块 | 文件路径（相对仓库根） | 关键符号 / 行号 | 职责 |
| :--- | :--- | :--- | :--- |
| Python EP 接口 | `deep_ep/buffers/ep.py` | `EPHandle` `#L27-L206`, `get_theoretical_num_sms` `#L463-L573`, `dispatch` `#L594-L789`, `combine` `#L802-L879` | 统一 EP API、SM/QP 解析估算、确定性排序与 `lb_*` |
| Python Engram 接口 | `deep_ep/buffers/engram.py` | `__init__` `#L45-L109`, `fetch` `#L161-L173` | 强制 `NCCL_GIN_TYPE=3`（GDAKI）、`NCCL_WIN_STRIDE`、逐层 hook |
| EventOverlap | `deep_ep/utils/event.py` | `EventOverlap` `#L8-L106` | `current_stream_wait` + `hook_after_wait` 延迟执行 |
| C++ 绑定与 JIT | `csrc/python_api.cpp`, `csrc/runtime/jit.hpp` | `PYBIND11_MODULE` `#L19-L51`, `apply_gin_nvcc_flags` `#L20-L29` | 导出 `_C`、单后端 `NCCL_GIN_*_ENABLE` 宏特化 |
| NCCL 通信上下文 | `csrc/kernels/comm/context.cpp` | `Context::Context` `#L75-L230` | `ncclDevCommCreate` 与三类 Window 注册 |
| CUDA VMM 分配 | `csrc/kernels/comm/symmetric.hpp` | `build_alloc_prop` `#L43-L77` | GPUDirect RDMA VMM、Fabric / HOST_NUMA 句柄 |
| 设备端 GIN 封装 | `deep_ep/include/deep_ep/comm/handle.cuh` | `struct NCCLGin` `#L11-L304` | LSA 指针翻译、`red_add_rel`、`put_data`、`get`、`flush_async` |
| 屏障与 QP 映射 | `deep_ep/include/deep_ep/comm/barrier.cuh` | `get_qp_mode` `#L53-L83`, `nvlink_barrier_wo_local_sync` `#L85-L120` | SM/Warp→QP 映射（CTA vs GPU sharing）与相位翻转屏障 |
| 报文与工作区布局 | `deep_ep/include/deep_ep/layout/ep/{token,workspace}.cuh` | `TokenLayout` `#L10-L82`, `BufferLayout` `#L84-L144`, `EPSignals` `#L10-L24` | 32B/64B 对齐 Token 布局与防 NIC 原子退化紧密排布 |
| Direct Dispatch | `deep_ep/include/deep_ep/impls/ep/dispatch.cuh` | `dispatch_impl` `#L32-L405` | 单跳 LSA TMA + GIN RDMA Dispatch |
| Direct Combine | `deep_ep/include/deep_ep/impls/ep/combine.cuh` | `combine_impl` `#L30-L244` | 本地规约/展开 + NVLink 旁路/RDMA 发包 |
| Hybrid Dispatch | `deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh` | `hybrid_dispatch_impl` `#L35-L672` | 3 角色 Warp 两级转发（Rail RDMA + LSA TMA） |
| Hybrid Combine | `deep_ep/include/deep_ep/impls/ep/hybrid_combine.cuh` | `hybrid_combine_impl` `#L34-L627` | 反向两级聚合（依赖 `channel_linked_list`） |
| Epilogue 内核 | `deep_ep/include/deep_ep/impls/ep/{dispatch_copy_epilogue,combine_reduce_epilogue}.cuh` | `cudaGridDependencySynchronize()` `#L61`/`#L62` | PDL 重叠、Zero-padding、Bias 融合、可选 FP32 输出 |
| Engram Fetch/Wait | `deep_ep/include/deep_ep/impls/engram/{engram_fetch,engram_fetch_wait}.cuh` | `engram_fetch_impl` `#L54-L255`, `engram_fetch_wait_impl` `#L11-L28` | 单边 RDMA GET 聚合、Doorbell 批处理与异步等待 |
| Ascend 对照 | `repos/DeepEP-Ascend/deep_ep/include/deep_ep/comm/handle.hpp`, `csrc/kernels/comm/hcomm.hpp`, `common/aicpu.hpp` | `HcommPeerInfo` `#L42-L83`, `HcommJettyInfo` `#L87-L120`, `publish_gm` `#L19-L44` | HCOMM/UBMEM/URMA Jetty SQE 与 AICPU 缓存一致性 |

---

## 6. 逐行中文源码注释与深度解剖

本节选取三段最核心的设备端通信内核进行**单 Token 跨 GPU 搬运逐行解剖**，并辅以 Hybrid 两级转发核心对比。

### 6.1 核心内核一：Direct Dispatch 单 Token 搬运主循环（`dispatch.cuh#L279-L390`）

永久链接：[dispatch.cuh#L279-L390](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/dispatch.cuh#L279-L390) `[A]`

```cuda
// 跨所有 SMs × Dispatch Warps 以步长 token_stride 轮询本卡输入 Token
for (int token_idx = token_start; token_idx < num_tokens; token_idx += token_stride) {
    const auto token_i64_idx = static_cast<int64_t>(token_idx);

    // [1] 等待上一轮从共享内存 tma_buffer 发出的异步 TMA store 释放缓冲，避免写后读覆盖
    ptx::tma_store_wait();
    __syncwarp();

    // [2] 仅选举 Warp 中 1 个线程发起 1D TMA Load，将隐藏状态从 HBM 异步搬入 SMEM
    if (ptx::elect_one_sync()) {
        ptx::tma_load_1d(tma_buffer.get_hidden_ptr(), math::advance_ptr(x, token_i64_idx * kNumHiddenBytes),
                         mbarrier_ptr, kNumHiddenBytes);
    }
    __syncwarp();

    // [3] FP8 模式：使用 cp.async 将分散/带步长的 Scaling Factor 并行搬入 SMEM，与 TMA Load 共享同一个 mbarrier
    if constexpr (kNumSFPacks > 0) {
        EP_STATIC_ASSERT(sizeof(sf_pack_t) % 4 == 0, "Unaligned SF element type");
        const auto gmem_src_ptr = math::advance_ptr<sf_pack_t>(sf, token_i64_idx * sf_token_stride * sizeof(sf_pack_t));
        const auto smem_dst_ptr = tma_buffer.get_sf_ptr();

        constexpr auto kNumFullIters = kNumSFPacks / 32;
        #pragma unroll
        for (int k = 0; k < kNumFullIters; ++ k) {
            ptx::cp_async_ca(gmem_src_ptr + (k * 32 + lane_idx) * sf_hidden_stride,
                             smem_dst_ptr + k * 32 + lane_idx);
        }
        if (kNumFullIters * 32 + lane_idx < kNumSFPacks) {
            ptx::cp_async_ca(gmem_src_ptr + (kNumFullIters * 32 + lane_idx) * sf_hidden_stride,
                             smem_dst_ptr + kNumFullIters * 32 + lane_idx);
        }
        // 将本 Warp 的 cp.async 事务绑定到 mbarrier_ptr
        ptx::cp_async_mbarrier_arrive(mbarrier_ptr);
        __syncwarp();
    }

    // [4] 在等待 TMA/cp.async 的窗口期内，前 kNumTopk 个 lane 并行读取路由专家 ID 与权重（__ldg 走只读缓存）
    EP_STATIC_ASSERT(kNumTopk <= 32, "Insufficient lanes for loading top-k indices");
    int stored_dst_rank_idx = -1;
    if (lane_idx < kNumTopk) {
        const auto dst_expert_idx = static_cast<int>(__ldg(topk_idx + token_idx * kNumTopk + lane_idx));
        stored_dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
        tma_buffer.get_topk_idx_ptr()[lane_idx] = dst_expert_idx;
        if (topk_weights != nullptr)
            tma_buffer.get_topk_weights_ptr()[lane_idx] = __ldg(topk_weights + token_idx * kNumTopk + lane_idx);
    }
    __syncwarp();

    // [5] 写入源全局 Token 编号 (rank_idx * max_tokens + token_idx) 供 Combine 与 Deterministic Sort 使用
    //     随后插入 tma_store_fence() 保证上述 SMEM 普通写入对后续异步 TMA Engine 可见
    if (ptx::elect_one_sync())
        *tma_buffer.get_src_token_global_idx_ptr() = rank_idx * kNumMaxTokensPerRank + token_idx;
    ptx::tma_store_fence();
    __syncwarp();

    // [6] 按目标 Rank 去重并分配接收端槽位：
    //     - Cached 模式直接复用前向保存的 dst_buffer_slot_idx（消除全局 atomicAdd 竞争）
    //     - 首次模式：每个去重后的目标 Rank 仅由 1 个 lane 对 scaleup_atomic_sender_counter 执行 atomicAdd
    int stored_dst_slot_idx = -1;
    if constexpr (kReuseSlotIndices) {
        if (lane_idx < kNumTopk)
            stored_dst_slot_idx = __ldg(dst_buffer_slot_idx + token_idx * kNumTopk + lane_idx);
        stored_dst_slot_idx = stored_dst_slot_idx >= 0 ?
            (stored_dst_slot_idx - rank_idx * kNumMaxTokensPerRank) : -1;
    } else {
        if (ptx::deduplicate(stored_dst_rank_idx, lane_idx) and stored_dst_rank_idx >= 0)
            stored_dst_slot_idx = atomicAdd(workspace_layout.get_scaleup_atomic_sender_counter() + stored_dst_rank_idx, 1);
        if (lane_idx < kNumTopk) {
            const auto value = stored_dst_slot_idx >= 0 ?
                rank_idx * kNumMaxTokensPerRank + stored_dst_slot_idx : -1;
            dst_buffer_slot_idx[token_idx * kNumTopk + lane_idx] = value;
        }
    }
    __syncwarp();

    // [7] 等待 TMA Load 与 cp.async 全部落入 SMEM（mbarrier_arrive_and_set_tx 须位于 cp_async_mbarrier_arrive 之后）
    if (ptx::elect_one_sync()) {
        ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
        ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
    }
    __syncwarp();

    // [8] 若存在跨节点 RDMA 路径（非纯 NVLink 组），先用 1D TMA Store 将整包写入本地 NIC 可读的 send_buffer
    auto send_buffer_ptr = send_buffer.get_token_buffer(token_idx).get_base_ptr();
    if constexpr (not kIsScaleupNVLink) {
        if (ptx::elect_one_sync())
            ptx::tma_store_1d(send_buffer_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
        ptx::tma_store_commit();
        __syncwarp();
    }

    // [9] 对 NVLink 可达的对端 Rank：经 ncclGetLsaPointer 翻译为对端显存地址，直接发起 1D TMA P2P Store
    EP_STATIC_ASSERT(kNumTopk <= 32, "Invalid top-k selection");
    const auto dst_ptr = stored_dst_slot_idx >= 0 ?
        gin.get_data_ptr<team_t>(recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(), stored_dst_rank_idx) :
        nullptr;
    if (dst_ptr != nullptr)
        ptx::tma_store_1d(dst_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
    ptx::tma_store_commit();
    __syncwarp();

    // [10] 对不可经 NVLink 直达的远端 Rank（dst_ptr == nullptr）：
    //      先 tma_store_wait<1>() 仅等待 [8] 的 send_buffer 写入完成（不阻塞 [9] 的 NVLink TMA Store！），
    //      随即由对应 lane 调用 gin.put_data 直接向网卡投递单边 RDMA Write
    if constexpr (not kIsScaleupNVLink) {
        ptx::tma_store_wait<1>();
        __syncwarp();

        if (stored_dst_slot_idx >= 0 and dst_ptr == nullptr) {
            gin.put_data<team_t>(recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
                            send_buffer_ptr, tma_buffer.get_num_bytes<false>(), stored_dst_rank_idx);
        }
        __syncwarp();
    }
}
```

**工程亮点解剖**：
- **`tma_store_wait<1>()` 的精妙流水**：在 `[8]` 提交 send_buffer 写入、`[9]` 提交 NVLink P2P 写入后，`[10]` 仅等待剩余在途批次数 `<= 1`，这意味着 **send_buffer 刚写完便立刻触发网卡 RDMA Put**，完全不必等较远的 NVLink P2P Store 全部落盘！
- **多事务共享 `mbarrier`**：Hidden（连续大块）走 `tma_load_1d`，SF（可能带非单位 `sf_hidden_stride`）走 `cp_async_ca`，二者汇合于同一个 `mbarrier_ptr`，把延迟隐藏做到极致。

---

### 6.2 核心内核二：Direct Combine 归约发包路径（`combine.cuh#L87-L238` 精选）

永久链接：[combine.cuh#L87-L238](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/combine.cuh#L87-L238) `[A]`

```cuda
// 每个 Warp 连续分担 num_reduced_tokens / (kNumSMs * kNumWarps) 个去重后的源 Token
for (int i = token_start_idx; i < token_end_idx; ++ i) {
    // [1] 读取 Dispatch 阶段写入的元数据：源 Token 槽位、源 (rank, topk) 编码
    constexpr int kMetadataStride = 2 + kNumTopk;
    const int src_token_idx = __ldg(src_metadata + i * kMetadataStride) % kNumMaxTokensPerRank;
    const int src_rank_topk_idx = __ldg(src_metadata + i * kMetadataStride + 1);
    const int src_rank_idx = src_rank_topk_idx / kNumTopk;
    const int src_topk_idx = src_rank_topk_idx % kNumTopk;

    // [2] 动态路由发送目标：NVLink 可达直接写对端 recv_buffer（零拷贝旁路），否则先写本地 RDMA send_buffer
    const bool nvlink_bypass = gin.is_nvlink_accessible<team_t>(src_rank_idx);
    layout::TokenLayout master_token_buffer = [=]() {
        if (nvlink_bypass) {
            auto token_buffer = recv_buffer.get_rank_buffer(kUseRankLayout ? rank_idx : src_topk_idx).get_token_buffer(src_token_idx);
            token_buffer.set_base_ptr(gin.get_data_ptr<team_t>(token_buffer.get_base_ptr(), src_rank_idx));
            return token_buffer;
        }
        return send_buffer.get_rank_buffer(src_rank_idx).get_token_buffer(src_token_idx);
    }();

    // [3] 在 Expand 模式下读取本卡各专家对应的展开槽位 stored_topk_slot_idx
    int stored_topk_slot_idx = -1;
    if constexpr (kUseExpandedLayout) {
        if (lane_idx < kNumTopk)
            stored_topk_slot_idx = __ldg(src_metadata + i * kMetadataStride + (2 + lane_idx));
        __syncwarp();
    }

    // [4] 三种执行分支：
    //     分支 A：无需本地归约（非 Expand 或本卡仅命中 1 个专家）-> 纯 TMA Load->Store 零算术搬运
    auto reduce_valid_mask = ptx::gather(stored_topk_slot_idx >= 0);
    auto no_local_reduce = not kUseExpandedLayout or (kAllowMultipleReduction and __popc(reduce_valid_mask) == 1);
    if (no_local_reduce) {
        int token_idx_in_tensor = i;
        if constexpr (kUseExpandedLayout)
            token_idx_in_tensor = ptx::exchange(stored_topk_slot_idx, ptx::get_master_lane_idx(reduce_valid_mask));
        if (ptx::elect_one_sync()) {
            const auto load_ptr = math::advance_ptr(x, static_cast<int64_t>(token_idx_in_tensor) * kNumHiddenBytes);
            ptx::tma_store_wait();
            ptx::tma_load_1d(tma_buffer.get_base_ptr(), load_ptr, mbarrier_ptr, kNumHiddenBytes);
            ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
            ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
            ptx::tma_store_1d(master_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), kNumHiddenBytes);
            ptx::tma_store_commit();
        }
        __syncwarp();
    } else if constexpr (kAllowMultipleReduction) {
        // 分支 B：本卡有多个专家命中该 Token 且允许提前归约 -> Warp 内向量化先归约进 SMEM，再发 1 份 TMA Store（大幅减流量）
        int topk_slot_idx[kNumTopk];
        compute_topk_slots(topk_slot_idx, reduce_valid_mask, [=](const int& idx) {
            return ptx::exchange(stored_topk_slot_idx, idx);
        });
        constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
        combine_reduce<kHiddenVec, kUnrollFactor, math::constexpr_ceil_div(kNumTopk, kNumRanks), false>(
            lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()),
            [=](const int& slot_idx) {
                return math::advance_ptr<combine_vec_t>(x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
            },
            [=]() { ptx::tma_store_wait(); __syncwarp(); }
        );
        ptx::tma_store_fence();
        __syncwarp();
        if (ptx::elect_one_sync()) {
            ptx::tma_store_1d(master_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), kNumHiddenBytes);
            ptx::tma_store_commit();
        }
        __syncwarp();
    } else {
        // 分支 C (kDoExpandedSend)：高精度模式不提前归约，逐个专家槽位原样回传到目标 rank 各自的槽位
        // （详见 combine.cuh#L178-L214）
        ...
    }

    // [5] 可选回写 topk_weights（训练反向传播 dispatch_backward 归约权重梯度）
    if (not kDoExpandedSend and topk_weights != nullptr and lane_idx < kNumTopk) {
        float value = 0;
        if constexpr (kUseExpandedLayout) {
            if (stored_topk_slot_idx >= 0) value = __ldg(topk_weights + stored_topk_slot_idx);
        } else {
            value = __ldg(topk_weights + (i * kNumTopk + lane_idx));
        }
        master_token_buffer.get_topk_weights_ptr()[lane_idx] = value;
    }
    __syncwarp();

    // [6] 若目标为远端 RDMA 节点：等待 send_buffer TMA Store 落盘后，发射 gin.put_data 送回源卡
    if (not kDoExpandedSend and not nvlink_bypass and ptx::elect_one_sync()) {
        ptx::tma_store_wait();
        const auto dst_ptr = recv_buffer.get_rank_buffer(kUseRankLayout ? rank_idx : src_topk_idx)
            .get_token_buffer(src_token_idx).get_base_ptr();
        gin.put_data<team_t>(dst_ptr, master_token_buffer.get_base_ptr(),
                        master_token_buffer.get_num_bytes<false>(), src_rank_idx);
    }
}
```

> 注：以上代码为完整摘录并在分支 C 略去展开循环重复部分；完整逐行定义见 [combine.cuh#L178-L214](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/combine.cuh#L178-L214)。

**`hybrid_dispatch.cuh` 两级转发与本段的差异要点** `[A]`：
- `hybrid_dispatch_impl` 将非 Notify Warps 拆成**成对的 Scale-out Warps（生产者）与 Forward Warps（消费者）**，每对构成 1 个 Channel。
- Scale-out Warp 每发满 `kScaleoutUpdateInterval = 6` 个 Token（或收尾 `finish_flag=true`），用 `gin.red_add_rel<ncclTeamTagRail>` 将打包的 `(finish_flag, tail)` 原子增量推给远端节点对应 Channel 的 `scaleout_channel_signaled_tail` `[A]` [hybrid_dispatch.cuh#L338-L351](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L338-L351)。
- Forward Warp 以 Round-Robin 方式轮询各源节点的 `signaled_tail`（`ld_acquire_sys`），每次拉取最多 `kNumSlotsPerForwardChunk = 6` 个 Token，经 TMA 扇出到本节点各目标 GPU 的 `scaleup_buffer`，同时在 `token_metadata_at_forward` 与 `channel_linked_list` 中构建**反向链表**供 `hybrid_combine_impl` 原路聚合回传 `[A]` [hybrid_dispatch.cuh#L490-L630](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L490-L630)。

---

### 6.3 核心内核三：Engram 单边 RDMA GET Fetch（`engram_fetch.cuh#L109-L207`）

永久链接：[engram_fetch.cuh#L109-L207](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L109-L207) `[A]`

```cuda
// 定义单批 RDMA GET 发射闭包：控制 Doorbell 聚合频率以平衡 PCIe 写入开销与首包延迟
const auto issue_batch = [&](const int batch_size, const bool is_last_batch = false) {
    // 仅在最后一批或跨过 doorbell_threshold 时敲响网卡 Doorbell；其余使用 AggregateRequests 延迟合并
    const auto rings_doorbell = is_last_batch or num_issued_requests % doorbell_threshold + batch_size >= doorbell_threshold;
    num_issued_requests += batch_size;
    const auto options = rings_doorbell ? ncclGinOptFlagsDefault : ncclGinOptFlagsAggregateRequests;

    if (lane_idx < batch_size) {
        // 从双缓冲环形队列解包 (global_idx, entry_idx)
        const auto request = warp_pending_requests[pending_head + lane_idx];
        const auto entry_idx = static_cast<int>(request);
        const auto global_idx = static_cast<int>(request >> 32);
        // 定位该远端节点内的具体 Rank 分片 (intra_peer_rank_idx) 与表内本地偏移
        const auto peer_local_idx = global_idx - peer_global_idx_begin;
        const auto intra_peer_rank_idx = peer_local_idx / num_entries_per_rank;
        const auto local_entry_idx = peer_local_idx % num_entries_per_rank;
        const auto src_byte_offset = engram_layout_t::get_storage_byte_offset(layer_idx, local_entry_idx);
        const auto dst_byte_offset = engram_layout_t::get_recv_byte_offset(
            layer_idx, entry_idx, kNumMaxTokens);
        // 关键原语：单边 RDMA READ (GET)！
        //   源窗口: storage_windows[intra_peer_rank_idx] (NCCL_WIN_GIN_ONLY，可位于远端 CPU DRAM 或 GPU)
        //   目的窗口: nccl_window (本地 GPU 接收区)
        //   ncclGin_SegmentMixed: 声明源/目的可位于异构存储域
        gin.get<ncclTeamTagWorld, ncclCoopThread, ncclGin_SegmentMixed>(
            storage_windows[intra_peer_rank_idx], src_byte_offset,
            nccl_window, gin.get_data_offset(math::advance_ptr(fetched, dst_byte_offset)),
            engram_layout_t::kNumHiddenBytes,
            rdma_peer_rank,
            options);
    }
};

// 按 Token Tile 扫描本层索引表，使用 Warp 投票压缩稀疏命中
for (int token_tile_idx = issue_layout.peer_warp_idx;
     token_tile_idx < num_token_tiles;
     token_tile_idx += issue_layout.num_peer_warps) {
    const auto first_entry_idx = token_tile_idx * kWarpSize * kNumEntriesPerToken;

    for (int round_idx = 0; round_idx < kNumEntriesPerToken; ++round_idx) {
        const auto entry_idx = first_entry_idx + round_idx * kWarpSize + lane_idx;
        const auto global_idx = entry_idx < num_entries
            ? __ldg(indices + layer_idx * num_entries + entry_idx)
            : -1;
        // 过滤：当前 Warp 仅负责发射目标落在自己绑定 rdma_peer_idx 的查询
        const auto belongs_to_peer =
            global_idx >= peer_global_idx_begin && global_idx < peer_global_idx_end;
        // __ballot_sync + __popc 将稀疏命中紧凑压入 64 槽位双缓冲共享内存队列
        const auto peer_mask = __ballot_sync(0xffffffffu, belongs_to_peer);

        if (belongs_to_peer) {
            const auto lower_lanes_mask = (1u << lane_idx) - 1;
            const auto pending_idx =
                (pending_head + num_pending_requests +
                 __popc(peer_mask & lower_lanes_mask)) &
                (2 * kWarpSize - 1);
            warp_pending_requests[pending_idx] =
                (static_cast<int64_t>(global_idx) << 32) | entry_idx;
        }
        __syncwarp();
        num_pending_requests += __popc(peer_mask);

        // 攒够超过 32 条（保留尾批用于 flush_async 前敲 Doorbell）即满 Warp 并发发射
        if (num_pending_requests > kWarpSize) {
            issue_batch(kWarpSize);
            pending_head ^= kWarpSize;
            num_pending_requests -= kWarpSize;
        }
    }
}

// 发射本层该 Warp 剩余不足 32 条的尾批，并强制敲响 Doorbell
if (num_pending_requests > 0) {
    issue_batch(num_pending_requests, true);
    __syncwarp();
}

// 逐层完成跟踪：同一 (rdma_peer, gin_context) 的多个 Issue Warp 在 workspace.issue_counters 汇合
// 仅最后一个到达的 Warp 发起 gin.flush_async，产出 1 个 ncclGinRequest_t 写入 last_gin_requests[layer][peer_ctx]
if (ptx::elect_one_sync()) {
    auto* issue_counter = workspace.get_issue_counter_ptr(
        layer_idx, issue_layout.peer_context_idx);
    const auto request_ptr =
        last_gin_requests + layer_idx * kNumPeerContexts + issue_layout.peer_context_idx;
    if (num_active_peer_context_warps == 1) {
        gin.flush_async<ncclTeamTagWorld, ncclCoopThread>(rdma_peer_rank, request_ptr);
    } else {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> num_arrivals(*issue_counter);

        // Release 语义发布本 Warp 已提交的 GET；最后一个 Warp Acquire 后统一 Flush QP 并清零计数器
        const auto arrival_idx = num_arrivals.fetch_add(1, cuda::memory_order_release);
        if (arrival_idx + 1 == num_active_peer_context_warps) {
            ptx::fence_acquire_gpu();
            gin.flush_async<ncclTeamTagWorld, ncclCoopThread>(
                rdma_peer_rank, request_ptr);
            ptx::st_relaxed_gpu(issue_counter, 0u);
        } else if (layer_idx + 1 < kNumLayers) {
            // 仅在还有后续层时等待计数器清零，防止跨层误覆写同一 counter
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                if (ptx::ld_volatile<uint32_t>(issue_counter) == 0)
                    return true;
                if (is_last_check) {
                    printf("DeepEP Engram issue barrier timeout, peer: %d, "
                           "gin context: %d, layer: %d\n",
                           issue_layout.rdma_peer_idx, issue_layout.gin_context_idx, layer_idx);
                }
                return false;
            });
        }
    }
}
__syncwarp();
```

**为什么这段代码堪称 GPU 单边网络编程教科书？**
1. **消除 Warp 分支发散**：由于 N-gram 哈希索引随机指向各节点，如果直接按索引发 RDMA GET，单个 Warp 32 个 lane 大部分处于空闲；通过 `__ballot_sync` + `__popc` 紧凑化到 `2 * 32` 环形队列，几乎每次都以**满 32-lane 并发**发射 WQE！
2. **Doorbell 聚合 + `flush_async` 逐层流水**：一次 `engram_fetch_impl` 启动即可将**全部 `L` 层**的异步 RDMA READ 一次性发往网卡，随后每层仅需在真正消费前调用对应 hook（`engram_fetch_wait_impl` 仅 1 个 Block 执行 `gin.wait(last_gin_req, relaxed)` `[A]` [engram_fetch_wait.cuh#L19-L27](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch_wait.cuh#L19-L27)），实现多层跨网络预取与前层计算的完美重叠！
3. **数据/Scale 异构分流**：当使用 FP8 Engram 表时，同 SM 内的另外 4 个 `SF Warps`（`warp_idx >= kNumIssueWarpsPerSM`）并行经 **NVLink LSA** 读取本地节点驻留的 `sf_shards`，无需把极小的 Scale 混入 RDMA READ 小包中浪费 IOPS `[A]` [engram_fetch.cuh#L208-L254](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L208-L254)。

---

## 7. 执行流程与内存布局

### 7.1 `EPBuffer` 对称内存与 `EPSignals` 布局

`EPBuffer` 创建时将显存划分为独立的两块对称窗口（均按 **2 MB** 对齐）`[A]` [ep.hpp#L24-L96](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/buffers/ep.hpp#L24-L96)：

1. **`signal_window`（`NCCL_WIN_STRICT_ORDERING`，≤ 32 MB）**：映射 `EPSignals` 结构体 `[A]` [workspace.cuh#L10-L24](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/layout/ep/workspace.cuh#L10-L24)：
   - `barrier_signals`：NVLink 与 RDMA 双层相位翻转屏障计数器；
   - `notify_reduction[kNumMaxRanks + kNumMaxExperts]`：SM 间 `(1ll << 32) | count` 打包归约区；
   - `scaleup_rank_expert_count[2][...]` / `scaleout_rank_expert_count[2][...]`：双缓冲发送/接收计数表；
   - `scaleout_channel_signaled_tail[1280][kNumMaxRanks]`：按**运行时** `num_scaleout_ranks` 紧凑排布（源码注释特别指出：稀疏 `kNumMaxRanks` 步长会降低网卡 Responder 的 RDMA Atomic 吞吐 `[A]` [workspace.cuh#L103](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/layout/ep/workspace.cuh#L103)）；
   - `channel_scaleup_tail[1280][kNumMaxRanks]` 与 `lb_prepare_signals`。
2. **`data_window`（`NCCL_WIN_DEFAULT`）**：依次切分为 `[Dispatch/Combine Buffer, LB Region]`：
   - **Direct 模式切分**：`recv_buffer[num_ranks, max_tokens_per_rank]` → `send_buffer[1, max_tokens_per_rank]`（Combine 时反转复用，按 `kNumTokensInLayout` 排布）；
   - **Hybrid 模式切分**（[hybrid_dispatch.cuh#L92-L97](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L92-L97)）：`scaleup_buffer[R_su, R_so * T_max]` → `scaleout_send_buffer[1, T_max]` → `scaleout_recv_buffer[R_so, C * T_ch]`。
   - **Host 映射区**：额外 `cudaMallocHost(..., cudaHostAllocMapped)` 分配 `mapped_host_workspace`，仅在 `do_cpu_sync=True` 时接收 SM0 写回的对齐计数。

### 7.2 典型 Prefill / Decode / Training 执行时序

```text
[Prefill / Training (高吞吐 + 重叠)]
  Stream A (compute):  ──[Attention / Gate]──┬─[Shared Expert / 独立计算]──► wait() ─► [copy_epilogue(PDL)] ─► [Grouped GEMM] ─┐
  Stream B (comm):                           └─[dispatch_impl (defer=True)]─▲                                                     ▼
                                                                                                         [combine_impl (defer=True, bias=shared)]

[Decode (低延迟 + 无 Host 同步)]
  do_cpu_sync=False: 跳过 mapped_host_workspace 与 CPU GIL 轮询;
  GPU 端 Grouped GEMM 直接读取 handle.psum_num_recv_tokens_per_expert 确定有效专家行范围。

[Engram (跨层预取)]
  Layer 0 前: hooks = engram_buf.fetch(indices[0..L-1])  # 单核将 L 层 RDMA GET 全部发射
  Layer k 前: hooks[k]()                                 # 仅等待第 k 层对应的 last_gin_requests[k]
```

### 7.3 位/字节级内存布局图（ASCII 盒绘）

#### (1) DeepEP V2.6 `TokenLayout`（5,376 B / 5,408 B 含可选 `mbarrier`）

依据真实源码 [token.cuh#L10-L82](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/layout/ep/token.cuh#L10-L82) 与 [ptx.cuh#L12](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/common/ptx.cuh#L12)（代入 V4.1-Flash FP8 Dispatch：`d = 5120`, `K = 6`, `per-32 ue8m0`, `with_metadata = true`）：

```text
Byte Offset   Size     Field                                Alignment / Notes
────────────  ───────  ───────────────────────────────────  ─────────────────────────────────
0x0000 (   0) 5,120 B  ┌─────────────────────────────────┐  base = get_hidden_ptr()
                       │ hidden[0..5119] (FP8 E4M3FN)    │  align_32(5120) = 5120 (TMA 1D)
0x1400 (5120)   160 B  ├─────────────────────────────────┤  get_sf_ptr()
                       │ sf[0..39] (sf_pack_t = 4 B ×40) │  4×UE8M0 packed; align_32(160)=160
0x14A0 (5280)    24 B  ├─────────────────────────────────┤  get_metadata_ptr() / get_topk_idx_ptr()
                       │ topk_idx[0..5] (int32 × 6)      │  注: 报文内恒为 32-bit int
0x14B8 (5304)    24 B  ├─────────────────────────────────┤  get_topk_weights_ptr()
                       │ topk_weights[0..5] (fp32 × 6)   │
0x14D0 (5328)     4 B  ├─────────────────────────────────┤  get_src_token_global_idx_ptr()
                       │ src_token_global_idx (int32)    │  rank_idx * max_tokens + token_idx
0x14D4 (5332)    24 B  ├─────────────────────────────────┤  get_linked_list_idx_ptr()
                       │ linked_list_idx[0..5] (int32×6) │  Hybrid 反向链表槽位 (仅 with_meta)
0x14EC (5356)    20 B  ├─────────────────────────────────┤  align_32(76 B raw meta) = 96 B
                       │ metadata pad (zero/unused)      │  → data 区总长 align_64(5376) = 5376 B
0x1500 (5376) ───────  └─────────────────────────────────┘  kWithMBarrier=false 总长 = 5,376 B (84×64 B)
                       ┌ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┐
0x1500 (5376)     8 B  │ ptx::mbarrier (cuda::barrier)   │  get_mbarrier_ptr() — 仅 SMEM 临时缓冲
0x1508 (5384)    24 B  │ mbarrier pad (align_32 = 32 B)  │  token.cuh#L39: align(sizeof(mbarrier), 32)
0x1520 (5408) ───────  └ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┘  kWithMBarrier=true  总长 = 5,408 B
```

> **BF16 Combine 对照**（`d=5120`, `K=6`, `sf=0`, `with_metadata=false`）：`hidden` 10,240 B (`0..10239`) + `topk_idx` 24 B (`10240..10263`) + `topk_weights` 24 B (`10264..10287`) + 16 B metadata pad (`10288..10303`) = **10,304 B**（`161 × 64 B`）。

#### (2) Hybrid `channel_linked_list` 节点与 `token_metadata_at_forward` 布局

依据真实源码 [ep.hpp#L528-L564](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/buffers/ep.hpp#L528-L564)、[hybrid_dispatch.cuh#L467-L479](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L467-L479)、[dispatch_copy_epilogue.cuh#L132-L225](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.cuh#L132-L225) 与 [hybrid_combine.cuh#L151-L166](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/hybrid_combine.cuh#L151-L166)：

```text
channel_linked_list: int32[kNumChannels, L, R_su]    (L = R_so * T_ch + 1; 4 B/元素)
  扁平下标 (hybrid_dispatch.cuh#L475-L479):
    flat_idx = channel_idx * (L * R_su) + seq_idx * R_su + scaleup_rank_idx

  Channel c 切片（每个 seq_idx 行跨 R_su 个节点内发送卡连续存放，利于 Warp 合并 __ldg）:
  ┌────────────┬────────────┬────────────┬─────┬────────────────┐
  │ seq_idx=0  │ peer 0     │ peer 1     │ ... │ peer (R_su-1)  │  ← 每个槽位为 Combine 输入的 token_idx
  │   (4 B ea) │ int32 (i0) │ int32 (j0) │     │ int32 (k0)     │     (由 dispatch_copy_epilogue#L134 写入)
  ├────────────┼────────────┼────────────┼─────┼────────────────┤
  │ seq_idx=1  │ peer 0     │ peer 1     │ ... │ peer (R_su-1)  │
  │            │ int32 (i1) │ int32 (j1) │     │ int32 (k1)     │
  ├────────────┼────────────┼────────────┼─────┼────────────────┤
  │    ...     │    ...     │    ...     │ ... │      ...       │
  ├────────────┼────────────┼────────────┼─────┼────────────────┤
  │ tail 行    │    -1      │    -1      │ ... │      -1        │  ← epilogue#L220-L225 按 channel_scaleup_tail
  │  (<= L-1)  │ (哨兵结束) │ (哨兵结束) │     │  (哨兵结束)    │     写入 -1 并清零计数器供 Combine 读取
  └────────────┴────────────┴────────────┴─────┴────────────────┘

  配套正向转发元数据 token_metadata_at_forward: int32[C, L, 2 + 2*K]  (V4.1-Flash K=6 → 56 B/行)
  ┌───────────────┬──────────────────────┬───────────────────────┬─────────────────────────┐
  │ +0 (4 B)      │ +4 (4 B)             │ +8 .. +(8+4K-1)       │ +(8+4K) .. +(8+8K-1)    │
  │ src_token_    │ is_token_last_       │ dst_scaleup_rank_idx  │ dst_slot_idx[0..K-1]    │
  │ global_idx    │ in_chunk (0/1)       │ [0..K-1] (int32×K)    │ (int32×K)               │
  │ (-1 = 结束)   │                      │                       │                         │
  └───────────────┴──────────────────────┴───────────────────────┴─────────────────────────┘
```

> **源码核验勘误提示**：`hybrid_combine.cuh#L151` 的注释简写为 `[kNumChannels, kNumMaxTokensPerChannel + 1, kNumScaleupRanks]`，但实际分配（`ep.hpp#L560`）、写入（`hybrid_dispatch.cuh#L476`）与读取步长（`hybrid_combine.cuh#L165`）均为 **`kNumScaleoutRanks * kNumMaxTokensPerChannel + 1`**，切勿按注释误算显存。同时 `EPSignals::scaleout_channel_signaled_tail`（`workspace.cuh#L103`）按运行时 `num_scaleout_ranks` 紧凑排布，避免稀疏 `kNumMaxRanks` 步长拖垮网卡原子吞吐。

#### (3) `DeepEP-Ascend` 64 B WQEBB / Jetty SQE 包布局（URMA）

依据真实源码 [DeepEP-Ascend/handle.hpp#L25-L39](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/include/deep_ep/comm/handle.hpp#L25-L39)、[#L281-L342](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/include/deep_ep/comm/handle.hpp#L281-L342)、[#L676-L706](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/include/deep_ep/comm/handle.hpp#L676-L706) 与 [dispatch.hpp#L357-L376](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L357-L376)（`EP_STATIC_ASSERT(sizeof(HcommUrmaSqeCtx)==48 && sizeof(HcommUrmaSgeCtx)==16)`）：

```text
标准 READ / WRITE: 1 × WQEBB = 64 B (8 × uint64_t, sqe[0..7])
  写入顺序 (handle.hpp#L712-L714): 先写 word[1..7], 最后提交 word[0] (含 owner 翻转位)

Byte   Word     Bit Layout (Little-Endian, 高位在左)
─────  ───────  ─────────────────────────────────────────────────────────────────────────────
00-07  sqe[0]  ┌──────────┬──────┬────────┬───┬───┬────┬───┬───┬───┬───┬───┬───┬───┬─────────┐
               │inlineLen │ rsv1 │ opcode │tH │own│rJT │tEn│nf │r0 │udf│inl│cqe│se │fnc│ odr  │sqeBbIdx
               │ [63:54]  │[53:48│[47:40] │39:│31 │30: │28 │27 │26:│23 │22 │21 │20 │19 │[18:16]│[15:0]
               │ (10b)    │ (6b) │0x3/0x11│32 │(1)│29=1│=1 │=0 │24 │(1)│(1)│(1)│=0 │=1 │ 5 / 6 │ (16b)
               └──────────┴──────┴────────┴───┴───┴────┴───┴───┴───┴───┴───┴───┴───┴─────────┘
08-15  sqe[1]  ┌──────────────────┬────────────────────────┬───────────┬─────────────────────┐
               │      rsv2        │    rmtJettyOrSegId     │  sgeNum   │        tpId         │
               │     [63:52]      │   [51:32] (token_id)   │  [31:24]  │       [23:0]        │
               └──────────────────┴────────────────────────┴───────────┴─────────────────────┘
16-23  sqe[2]  │                         rmtEidL [63:0]  (Remote EID 低 8 B)                 │
24-31  sqe[3]  │                         rmtEidH [63:0]  (Remote EID 高 8 B)                 │
32-39  sqe[4]  ┌──────────────────┬─────────┬─────────┬─────────┬────────────────────────────┐
               │       rsv3       │ redOp   │ redDT   │ udfType │       rmtTokenValue        │
               │     [63:48]      │[47:44]  │[43:40]  │[39:32]  │          [31:0]            │
               │                  │ 0xA=SUM │ 0x7=FP32│   =0    │                            │
               └──────────────────┴─────────┴─────────┴─────────┴────────────────────────────┘
40-47  sqe[5]  │  rmtAddrHOrTokenValue [63:32]  │  rmtAddrLOrTokenId [31:0]  (Remote 64b VA) │
               ╞════════════════════ 48 B HcommUrmaSqeCtx 结束 ══════════════════════════════╡
48-55  sqe[6]  │        tokenId = 0 [63:32]     │           len (uint32) [31:0]              │
56-63  sqe[7]  │                         va [63:0]  (Local 64b VA)                           │
               └──────────────────── 16 B HcommUrmaSgeCtx 结束 (总计 64 B) ──────────────────┘

变体 A — WRITE_WITH_NOTIFY (2 × WQEBB = 128 B, sqe[0..15], handle.hpp#L691-L706):
  [00..47] sqe[0..5]   : 48 B HcommUrmaSqeCtx (同上)
  [48..79] sqe[6..9]   : 32 B HcommUrmaNotifyCtx
                         sqe[6]={notifyTokenValue[63:32], notifyTokenId[31:0]}
                         sqe[7]=remote_notify_addr (64b)
                         sqe[8]=notify_value (64b),  sqe[9]=rsv2[0..1] (0)
  [80..95] sqe[10..11] : 16 B HcommUrmaSgeCtx (len / tokenId / local_va)
  [96..127]sqe[12..15] : 未使用尾填充（凑齐第 2 个 64 B WQEBB；sq_head += 2）

变体 B — Dispatch 多 SGEP 聚合 (≤ 4 × WQEBB = 256 B, dispatch.hpp#L358-L376):
  [00..47]  : 48 B HcommUrmaSqeCtx (最多 6 个 SGE Pair = 12 个 SGE)
  [48..239] : 12 × 16 B = 192 B (偶数 SGE = token hidden data; 奇数 SGE = token meta)
  [240..255]: 16 B 尾对齐至 256 B (4 × 64 B WQEBB)
```

---

## 8. 性能数据与瓶颈分析

### 8.1 官方性能数据现状说明

> [!IMPORTANT]
> **关于 NVIDIA H800 / SM100 官方带宽表格**：在当前快照 **DeepEP V2.6**（`009ee50ae7f0`）的 [README.md](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md) 中，官方移除了早期 V1 文档里的 H800 实测带宽表 `[U]`，仅保留了 `tests/ep/test_ep.py` 的带宽测量公式 `[A]` [test_ep.py#L276-L372](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/tests/ep/test_ep.py#L276-L372)。为严守零编造原则，本章不凭记忆填入 V1 的 H800 数字，而改为引用 **DeepEP-Ascend 官方 README 公布的 Ascend 950DT 实测数据**作为量级参考 `[B]`。

**官方实测基准（DeepEP-Ascend `f5ea3045ba7f`，Ascend 950DT + CANN 9.2.0 + 手动配置 PoC HDK）** `[B]` [DeepEP-Ascend/README.md#L9-L21](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/README.md#L9-L21)：
- **测试条件**：`16,384 tokens/rank` 容量、`hidden=7168`、`top-6 / 256 专家`、`32 AI cores / 64 AIVs`、`expert_alignment=128`、无 bias、netlayer 1（Clos 外网）；Dispatch 为 **FP8（row-major scales）**，Combine 为 **BF16**；10 warmup + 50 采样（含 cache flush），计时含 issue 与 drain 但不含最终 epilogue。

| EP 规模 | Dispatch 带宽范围 (GB/s) | Combine 带宽范围 (GB/s) | 官方备注 |
| :--- | :---: | :---: | :--- |
| EP8 | 373–375 | 345–347 | Dispatch 达物理载荷带宽上限约 90–95% |
| EP16 | 348–352 | 338–341 | 同上 |
| EP32 | 335–340 | 320–324 | 同上 |
| EP64 | 323–327 | 294–298 | 仍持续优化中 |
| EP128 | 313–320 | 272–278 | Combine 受本地规约及 HBM/URMA 争用影响 |

### 8.2 四大核心通信瓶颈与专家热点影响

1. **Responder NIC Atomic 吞吐与 PCI Atomic Mode**：Hybrid 模式下大量 Channel 并发向远端写 `scaleout_channel_signaled_tail` 原子增量；官方 README 强烈建议配置 Mellanox/NVIDIA 网卡 `PCI_ATOMIC_MODE=4` `[B]` [README.md#L487-L494](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L487-L494)，且源码中将 Tail 表按运行时 `num_scaleout_ranks` 紧凑排布以防缓存行/NIC 队列抖动 `[A]` [workspace.cuh#L103](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/layout/ep/workspace.cuh#L103)。
2. **专家热点（Hotspot）引发的木桶效应**：`Dispatch` 与 `Combine` 均以全组 `gpu_barrier` 收尾。若某个热专家集中驻留在单一 Rank 上，即使平均流量不高，该 Rank 的**入站 NVLink/RDMA 拥塞**、**`dispatch_copy_epilogue` 展开搬运量**以及下游 **Grouped GEMM 时延**都会成为全组瓶颈。应对手段包括：无辅助损失偏置路由（[第 03 章](./03_MoE与专家路由.md)）、周期性 EPLB 与逐批 NVLink `lb_prefetch_weights` / `lb_reduce_grads` 动态副本。
3. **流量隔离与拥塞控制**：EP All-to-All 具有强突发（Incast）特征。官方建议通过 InfiniBand Virtual Lane（`sl_idx` / `EP_DEFAULT_RDMA_SL` / `EP_OVERRIDE_RDMA_SL`）将 EP 流量与 DP/CP/Engram 隔离，开启 **Adaptive Routing**，并在验证拓扑后关闭常规拥塞控制（CC）以跑满峰值带宽 `[B]` [README.md#L468-L485](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L468-L485)。
4. **SM 占用 vs 计算重叠权衡**：DeepEP V2.6 的 EP Dispatch/Combine **必须占用 GPU SM**（官方明确说明不支持 zero-SM RDMA EP `[B]` [README.md#L45](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L45)）。`prefer_overlap_with_compute=True` 通过解析模型仅分配刚好跑满瓶颈链路所需的最小 SM 数（余下 SM 留给 Shared Expert / Attention）；若在纯串行场景则需关闭该选项以释放更多 SM。

### 8.3 `DeepEP-Ascend`（HCCL/HCOMM/UBMEM/URMA）差异简述

`repos/DeepEP-Ascend`（`f5ea3045ba7f`）在 Python 公开 API 上完全对齐 NVIDIA 版 V2.5 `EPBuffer` / `EngramBuffer` / `PPBuffer` / `BucketBuffer`，但底层通信栈彻底替换为昇腾生态（*注：经全文检索，当前 `DeepEP-Ascend` 源码中**不含 SDMA 调用*** `[A]`）：

| 维度 | NVIDIA DeepEP V2.6 (`009ee50ae7f0`) | Huawei DeepEP-Ascend (`f5ea3045ba7f`) |
| :--- | :--- | :--- |
| **集合建链与设备通信栈** | NCCL 2.32+ + **NCCL GIN**（GDAKI/PROXY/GPI/EFA_GDA） | **HCCL / HCOMM** + **UBMEM**（Scale-up）+ **URMA**（UBC_CTP / UB_RTP）`[A][B]` |
| **设备端发包原语** | CUDA Warp 调用 `ncclGin::put` / `get` / `signal` + TMA 1D | Ascend C AI Core（SIMT/Vector）直接读取 `ChannelEntity` / `SqContext` / `HcommJettyInfo`，按 64B **WQEBB** 组装 SQE 并敲响 `sq_doorbell_addr` `[A]` [handle.hpp#L26-L120](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/include/deep_ep/comm/handle.hpp#L26-L120) |
| **辅助控制与一致性** | GPU SM0 Notify Warp + `mapped_host_workspace` | 支持 **AICPU** 协处理与显式 Cache Line 刷回（`dc cvac` / `dc civac` + `dmb sy`）`[A]` [aicpu.hpp#L13-L59](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/include/deep_ep/common/aicpu.hpp#L13-L59) |
| **Engram 实现差异** | 跨机 RDMA GET（支持 CPU/GPU 远端表）+ 逐层 `engram_fetch_wait` | 当前仅支持 NPU-backed 表（`__vector__` 核内 MTE2/MTE3 流水搬运）`[A][B]` [engram_fetch.hpp#L19-L59](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/include/deep_ep/impls/engram/engram_fetch.hpp#L19-L59) |
| **功能边界** | 支持 Hybrid、CPU Engram、CUDA Graph（部分 copy-engine） | EP Hybrid 模式、CPU Engram 与 Graph Capture 暂未支持 `[B]` [DeepEP-Ascend/README.md#L83](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/README.md#L83) |

> *关于 NVIDIA NVLink/IB 与 Ascend 950DT UBMEM/URMA 的微架构级硬件性能对比，将在后续 Ascend 专题章（第 15 章）完整展开。*

### 8.4 线上排障、性能剖析与源码精读路线（Debug, Profiling & Reading Playbook）

#### 四大生产排障场景速查

| 场景 | 典型症状 | 根因与源码位置 | 排查命令 / 修复抓手 |
| :--- | :--- | :--- | :--- |
| **1. GDAKI Doorbell / RDMA Atomic 限流** | Hybrid Dispatch 带宽在 EP32+ 平台期剧降、尾延迟飙高，或 Engram GET 偶发 IOPS 触顶 | • Responder 网卡原子吞吐不足，大量 Channel 并发向 `scaleout_channel_signaled_tail` 发 `red_add_rel`（`hybrid_dispatch.cuh#L340`, `workspace.cuh#L103`）<br>• Engram `doorbell_threshold` 过小触发频繁 PCIe MMIO Doorbell（`engram_fetch.cuh#L604`） | • `ibstat` 确认网卡型号是否 `MT4131+`（`envs.py#L237-L256` `check_fast_rdma_atomic_support`）<br>• 配置 `sudo mlxconfig -y -d mlx5_0 set PCI_ATOMIC_MODE=4` 并重启主机（[README.md#L487-L494](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L487-L494)）<br>• 适当增大 Engram `doorbell_threshold` 聚合批次；确认未退回稀疏 stride 排布 |
| **2. `EP_GIN_GDAKI_DEBUG` 排查建链失败** | 初始化阶段触发 `NCCL GIN is unavailable`、`Selected NCCL GIN backend is unavailable` 断言，或设备端建链/WQE 超时挂死 | • 多平面/轨道网络误设 `allow_hybrid_mode=0` 导致 `props.ginType == NONE`（`context.cpp#L125-L133`）<br>• `EngramBuffer` 强制 `NCCL_GIN_TYPE=3`（仅 GDAKI，`engram.py#L86`），与不支持 GDAKI 的环境冲突<br>• PyTorch 与 DeepEP 加载了不同版本的 `libnccl.so` | • 启用 `EP_GIN_GDAKI_DEBUG=1`（向 nvcc 注入 `-DNCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG=1`，[jit.hpp#L71-L72](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/runtime/jit.hpp#L71-L72)）+ `EP_BUFFER_DEBUG=1` + `EP_JIT_DEBUG=1` 打印拓扑、GIN 类型与 PTXAS 信息<br>• **注意**：开关 `EP_GIN_GDAKI_DEBUG` 后需更换/清理 `EP_JIT_CACHE_DIR` 确保重编<br>• 保持 `EP_SUPPRESS_NCCL_CHECK=0` 捕获重复 NCCL 库 |
| **3. Hybrid `kScaleoutUpdateInterval` 拥塞与热点 Straggler** | Nsight Systems 中个别 Rank 的 `hybrid_dispatch_impl` / `gpu_barrier` 长尾拉满整组，或小 Batch 下 Forward Warp 空转等待 | • `kScaleoutUpdateInterval = 6`（`hybrid_dispatch.cuh#L27-L28,L340`）在小 Batch 下推迟了 chunk tail 发布；反之在重度突发下多个节点并发向热点卡发包造成 Incast<br>• 单卡命中过多热专家拖慢 `dispatch_copy_epilogue` 展开与下游 Grouped GEMM | • 使用 `EP_USE_NVIDIA_TOOLS=1` + Nsight Systems 抓 timeline，检查 `psum_num_recv_tokens_per_expert` 方差与各 Rank barrier 等待占比<br>• 通过 `EP_OVERRIDE_RDMA_SL` 将 EP 流量隔离到独立 IB Virtual Lane，开启交换机 Adaptive Routing<br>• 启用 `lb_get_redundancy_mapping` + `lb_prefetch_weights` / `lb_reduce_grads` 分摊热点专家 |
| **4. `EventOverlap` 忘记 sync 导致缓冲覆盖** | 输出出现静默 NaN/乱码/串 Token，偶发崩溃或 CUDA Graph 重放数据错乱，且仅在高并发重叠时复现 | • `defer_epilogue=True` 将 `epilogue_hook` 挂在 `EventOverlap.hook_after_wait`（`event.py#L37-L60`），未调用 `.wait()` / `current_stream_wait()` 或未退出 `with event:` 上下文即读取张量或发起下一轮通信覆写对称窗口<br>• `EP_AVOID_RECORD_STREAM=1` 时提前释放 `event` 导致通信未完张量即被 GC（`README.md#L416`）<br>• 开启 PyTorch `deterministic` + `fill_uninitialized_memory` 时 `torch.empty()` 会发射填充核与 `comm_stream` 竞态（`envs.py#L183-L189`） | • 统一用 `with event_overlap:` 或显式 `out = event.wait()` 消费异步结果，严禁在 wait 前复用同一 `EPBuffer` 对称窗口<br>• `EP_AVOID_RECORD_STREAM=1` 时必须保活 `EventOverlap` 实例直至完成（可用 `release_handle=True` 显式移交）<br>• 启动前执行 `check_torch_deterministic()` 并禁用 `fill_uninitialized_memory` |

> **性能剖析黄金开关**：运行 `bench_kineto` 配合 `nsys` / `ncu` / `compute-sanitizer` 时，务必设置 `EP_USE_NVIDIA_TOOLS=1`（关闭内部计时器避免干扰）并按需设置 `EP_DISABLE_BARRIER_PROFILING=1` 消除测试脚本额外插入的预同步气泡 `[B]` [README.md#L457-L462](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L457-L462)。

#### 3 阶段源码精读路线

1. **阶段一 · 骨架与生命周期（约 0.5–1 天）**：
   - 通读 `deep_ep/buffers/ep.py`（重点 `EPHandle`、`get_theoretical_num_sms`）→ `csrc/runtime/jit.hpp`（DeepJIT 单后端 `NCCL_GIN_*_ENABLE` 注入）→ `csrc/kernels/comm/context.cpp`（三类对称 Window 与 `ncclDevCommCreate`）→ `deep_ep/include/deep_ep/layout/ep/{token,workspace}.cuh`（对照第 7.3 节字节布局图手算偏移）。
   - **自检标准**：能画出一台 8 卡机器上 `signal_window` / `data_window` / `mapped_host_workspace` 的切分边界，并说清 `EP_GIN_GDAKI_DEBUG=1` 到底改了哪条编译宏。
2. **阶段二 · 三大核心内核逐行精读（约 2–3 天）**：
   - 先读 `dispatch.cuh` + `combine.cuh`（Direct 单跳，理解 `tma_store_wait<1>()` 与 `mbarrier` 汇合）；再读 `hybrid_dispatch.cuh` + `dispatch_copy_epilogue.cuh` + `hybrid_combine.cuh`（三角色 Warp、`kScaleoutUpdateInterval=6`、`channel_linked_list` 反向回传）；最后读 `engram_fetch.cuh` + `engram_fetch_wait.cuh`（`__ballot_sync`/`__popc` 双缓冲聚合、`flush_async` 与 `SF Warps` 分流）。
   - **自检标准**：能跟踪单个 Token 从 `x[t]` 出发，在 Hybrid 模式下经历的每一次 SMEM/RDMA/NVLink 搬运与 `channel_linked_list` 下标转换。
3. **阶段三 · 进阶扩展与跨硬件对照（约 1–2 天）**：
   - 对比 `DeepEP-Ascend/deep_ep/include/deep_ep/comm/handle.hpp`（64 B WQEBB / SQE 组装与 Doorbell）+ `impls/ep/dispatch.hpp`（多 SGEP 聚合）+ `common/aicpu.hpp`；再结合 `lb_get_redundancy_mapping.cuh` / `prefetch_weights.cuh` / `reduce_grads.cuh` 理解动态冗余专家负载均衡，并与第 09 章 DeepGEMM Mega-MoE 做融合边界对比。

---

## 9. 关键结论与模块关系

### 关键结论

1. **DeepEP V2.6 是完全重构的现代 GPU 通信框架**：已彻底告别 V1 的 NVSHMEM 依赖，全面建立在 **NCCL GIN**（核心为 `GDAKI`）+ **DeepJIT** 运行时单后端特化编译 + 统一 `EPBuffer` 之上 `[A][B]`。
2. **两级路由 + 去重发包是 Wide-EP 带宽核心**：`Hybrid Mode` 以 `kScaleoutUpdateInterval=6` 与节点级去重削减跨机 RDMA 流量（V4.1-Flash EP64 理论降幅约 23.4% `[C]`），并通过 `tma_store_wait<1>()` 实现 send_buffer 与 NVLink P2P 流水重叠 `[A]`。
3. **Decode 低延迟依赖“零 CPU 同步 + Deferred Epilogue + PDL”**：`do_cpu_sync=False` 避免 GIL/Host 等待，`defer_epilogue=True` 与 `cudaTriggerProgrammaticLaunchCompletion` 让 epilogue 与主计算流无缝重叠 `[A]`。
4. **Engram Fetch 开创了“单边异构 RDMA GET + 多层一次性发射 + 逐层 Hook 等待”范式**：通过 `__ballot_sync`/`__popc` 聚合稀疏哈希查表、Doorbell 批处理和 `NCCL_WIN_GIN_ONLY` 将超大只读 N-gram 表卸载到 CPU DRAM 或远端分片 `[A]`。
5. **动态副本原语将负载均衡下沉到通信层**：`lb_get_redundancy_mapping` / `lb_prefetch_weights` / `lb_reduce_grads` 在 NVLink 域内以独立 `LB Region` 化解热点专家瓶颈 `[A][B]`。

### 与前后章节的模块协作关系

- **上游 MoE 路由**：[第 03 章 MoE 与专家路由](./03_MoE与专家路由.md) 产生的 `topk_idx` / `topk_weights` 与 FP8 激活是 `EPBuffer.dispatch` 的直接输入，而 `dispatch_copy_epilogue` 输出的 `psum_num_recv_tokens_per_expert` 则驱动下游 Grouped GEMM。
- **上游 Engram 语义**：[第 04 章 Engram 与 mHC](./04_Engram与mHC.md) 中的 N-gram Hash 查找表在多机部署时，正是通过本章剖析的 `EngramBuffer.fetch`（`engram_fetch.cuh`）跨节点单边拉取。
- **投机解码与系统协同**：[第 05 章 DSpark 推测解码](./05_DSpark推测解码.md) 的草稿层 MoE 同样复用低延迟 EP 通信路径；在 NVLink 域内追求极致单批延迟时，DeepInfer 还可切换到 DeepGEMM Mega-MoE（见第 09 章）将通信与矩阵乘融为单个持久内核。

---

## 10. 参考文献与跨章索引

### 参考文献与一手资料

1. `[A]` **DeepEP (`commit 009ee50ae7f076c2e73a15318a4429a442971c5f`)**: `deep_ep/buffers/{ep,engram}.py`, `deep_ep/utils/event.py`, `csrc/python_api.cpp`, `csrc/runtime/jit.hpp`, `csrc/buffers/ep.hpp`, `csrc/kernels/comm/{context.cpp,symmetric.hpp}`, `csrc/kernels/ep/{dispatch,combine}.hpp`, `csrc/kernels/engram/engram.hpp`, `deep_ep/include/deep_ep/common/compiled.cuh`, `comm/{handle,barrier}.cuh`, `layout/ep/{token,workspace}.cuh`, `layout/engram/workspace.cuh`, `impls/ep/{dispatch,combine,hybrid_dispatch,hybrid_combine,dispatch_copy_epilogue,combine_reduce_epilogue}.cuh`, `impls/engram/{engram_fetch,engram_fetch_wait}.cuh`, `tests/ep/test_ep.py`.
2. `[B]` **DeepEP Official README**: [README.md](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md)（V2/V2.5/V2.6 变更说明、环境与网络配置建议、动态冗余专家与 Engram 接口规范）。
3. `[A][B]` **DeepEP-Ascend (`commit f5ea3045ba7f5c181b10f804f1eabd572db7b431`)**: [README.md](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/README.md)（Ascend 950DT 官方 EP8–EP128 实测数据），以及 `deep_ep/include/deep_ep/comm/handle.hpp`, `common/aicpu.hpp`, `impls/engram/engram_fetch.hpp`, `csrc/kernels/comm/hcomm.hpp`.
4. `[B]` **关联研究引用（见 DeepEP README）**: Zhao et al., *DeepEP: an efficient expert-parallel communication library* (2025); *MoonEP* (MoonshotAI); *UltraEP* (arXiv:2606.04101).

### 跨章索引

- ← 模型全景：[01_DeepSeek模型架构.md](./01_DeepSeek模型架构.md)
- ← MoE 路由与 EPLB：[03_MoE与专家路由.md](./03_MoE与专家路由.md)
- ← Engram 算法与残差流：[04_Engram与mHC.md](./04_Engram与mHC.md)
- ← DSpark 投机解码：[05_DSpark推测解码.md](./05_DSpark推测解码.md)
- → 后续专题：第 09 章（DeepGEMM 与 Mega-MoE）、第 10 章（DeepInfer 端到端调度）、第 15 章（NVIDIA vs Ascend 950DT 硬件与通信栈深度对比）。
