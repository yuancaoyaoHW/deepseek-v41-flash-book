# 第 12 章：KV Cache 与分布式存储系统

> **核心主题**：DeepSeek-V4.1-Flash 多级 KV Cache 物理布局（Global FP4 `890 B/tok` + SWA FP8 `528 B/tok`）、DeepInfer 块分配器与 `StateBlock` 源码、3FS `vnext` KV Cache 引擎与 GC 策略、1M 长上下文容量模型，以及**未完全开源的生产级分布式 KV Cache 管理系统边界还原**。
>
> **证据分级约定**：
> - **`[A]`**：直接核实自当前仓库真实开源源码或配置文件（固定 Commit SHA 与 `#Lstart-Lend` 行号）
> - **`[B]`**：官方技术报告（`DeepSeek_V41_Tech_Report.txt`）或官方文档（`inference_deployment_qa.md`、`3FS/README.md`）的明确陈述
> - **`[C]`**：跨文档/实测数据交叉比对推导的定量结论（注明前提）
> - **`[D]`**：基于 `[A]/[B]` 公开信息作出的工程合理推断（**绝不冒充真实内部源码**）
> - **`[U]`**：未开源、无法从公开材料验证的内部实现细节
>
> **源码基准 Commit（来源：[`sources/commits.json`](../sources/commits.json)）**：
> - `DeepInfer` (`main`)：[`cdd32f0ce5827ccdb817745d961d27c5353ec61e`](https://github.com/deepseek-ai/DeepInfer/tree/cdd32f0ce5827ccdb817745d961d27c5353ec61e)
> - `3FS` (`vnext`)：[`1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03`](https://github.com/deepseek-ai/3FS/tree/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03)
> - `HF:DeepSeek-V4.1-Flash` (`main`)：[`314113f8a7dadb388215396ba5fbee2c610a04d6`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6)

---

## 1. 本章技术目标

在 1M（1,048,576 tokens）长上下文 Agent 与多轮对话场景中，KV Cache 早已超越单机显存管理范畴，演化为横跨 **GPU HBM ↔ Host DRAM ↔ RDMA 网络 ↔ 分布式 SSD 存储集群（3FS）** 的端到端系统工程。DeepSeek-V4.1-Flash 将其推理存储系统锚定在三个核心目标之上 `[B]`（[`inference_deployment_qa.md#L7-L13`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L7-L13)）：支持多厂商加速器（NVIDIA GPU / Huawei Ascend NPU）、在通用 8 卡 Prefill 与 64–128 卡 Decode 超节点上解耦部署、以及 **将 KV Cache 保留时间拉长至 72 小时以上**（Agent 流量 3 天，Chatbot 流量 7 天）。

读完本章后，读者将能够：

1. **完整追踪 KV Cache 生命周期**（图 13）：从请求到达的元数据前缀哈希查询（`CHECK`）、异步拉取到 Host 共享内存、GDR（GPUDirect RDMA）按层换入 HBM，到 Prefill/Decode 写入、128-token 边界拷贝、SWA Bounded Replay 重建，以及最终写回 3FS 与 GC Worker 淘汰回收。
2. **逐字节核验物理布局与显存/磁盘账本**：理解 `V41_FP4_FORMAT`（`288 B/entry`）、`FP4_INDEX_KV_FORMAT`（`68 B/entry`）、`V41_FORMAT`（`528 B/tok`）、CSA2 `2.5 entry/tok = 890 B/tok` 以及 `state_size_to_disk = 1,415,040 B` 的精确推导。
3. **读懂 DeepInfer 内存与块管理真实源码**：剖析 `FifoBlockAllocator`、`BuddyBlockAllocator`、`BlockManager` 引用计数与锁序、`StateBlock` 的 `[stored | dropped]` 双区设计，以及 **Ascend NPU 1 GiB 大页**、**CUDA `cuMemAlloc`**、**Host DRAM 2 MiB THP（`MADV_HUGEPAGE` + `MADV_COLLAPSE`）+ Pinned 注册** 的平台差异。
4. **掌握 3FS `vnext` KV Cache 存储引擎原理**：区分 `main` 分支基于文件的 FUSE/USRBIO 路径与 `vnext` 分支直连 Chunk API 的 `KvCacheClient`（`KvDataChunk`/`KvMetaChunk`/`KvGcChunk`/`KvECFragmentChunk`）、`10+2` 纠删码法定人数读（ReadQuorum）、RocksDB `ChunkEngine` 与 `gc_worker_main` 多维淘汰规则。
5. **严守开源与未开源边界**：依据技术报告 §3.2 与官方 Q&A 尽可能还原未完全开源的 `kvcache-store` / Entrypoint 目录 / GDR swap-in 生产体系，并以 `[A]/[B]/[D]/[U]` 逐项划清证据边界。

### 1.1 Infra 工程师 60 秒速查卡（Architecture Cheat Sheet）

| 维度 | 核心指标 / 策略（DeepSeek-V4.1-Flash） | 证据 |
| :--- | :--- | :---: |
| **Global KV 单 Token / 单 Block** | **`890 B/tok`**（Main FP4 `288 B` + Indexer MXFP4 `68 B` = `356 B/entry` × `2.5 entry/tok`）；128-tok block 有效载荷 **`113,920 B`**（`111.25 KiB`），按 `lcm(128, 288) = 1,152 B` 对齐后 **`114,048 B`**（pad `128 B`，`0.11%`） | `[A][B]` |
| **SWA KV / StateBlock 落盘大小** | **`528 B/tok`**（`512 B` FP8 E4M3 + `16 B` UE8M0）；Enc 20L × `134 tok`（`128` 窗 + `6` 回退）= **`1,415,040 B/seq`**（`1.349 MiB`，**仅驻留本机 10% Host DRAM 池，不落 3FS**）；全 40L 推理态 SWA = `2,830,080 B/seq`；FP32 压缩边界累加器 = `107,520 B/seq`（示例 `backtracking=6`） | `[A][B][C]` |
| **3FS `vnext` EC 与集群配比** | **`10+2` EC**（读并发 `11` 选 `10`、`ec_read_extra_fragments=1` `[D]`）、**`32 GPU : 1 存储机`**（`20×30.73 TB = 614.6 TB raw`，`14.4 TB 逻辑/GPU`）；生产集群 `~300` 节点 / `~100 PiB` 逻辑容量；`gc_watermark_ratio = 0.9`，TTL 目标 Agent `3d` / Chatbot `7d` | `[A][B][C]` |
| **大页与异构内存策略** | **Ascend NPU**：KV 专用 `ACL_MEM_MALLOC_HUGE1G_ONLY`（**1 GiB 大页**，IPC 导出要求 2 MiB 对齐）；**CUDA GPU**：`cuMemAlloc` 按 `4096 B` 对齐（忽略 `is_kvcache`）；**Host DRAM**：`2 MiB` THP（`_MADV_HUGEPAGE` + `_MADV_COLLAPSE`）+ `cudaHostRegister` / `aclrtHostRegisterV2` Pinned | `[A]` |
| **关键环境变量（DeepInfer）** | `DEEPINFER_NUM_STATE_SLOTS_RATIO`（状态槽位配比）、`DEEPINFER_MAX_BACKTRACKING_TOKENS`（推理回退槽位）、`DEEPINFER_PREFILL_STORE_EXTRA_STATE` / `DEEPINFER_PREFILL_STORE_EXTRA_SIZE`（跨 128 边界额外 ring）、`DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` / `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS`（YOCO 截断保留）、`DEEPINFER_USE_NEXTN_DECODE`（推测解码层数）、`DEEPINFER_USE_MULTIMODAL_POOL` / `DEEPINFER_MULTIMODAL_POOL_SIZE_GB`（共享内存 THP 池） | `[A]` |
| **主瓶颈象限** | ① **PCIe 小块 H2D 发射开销**：CUDA Copy Engine 吃不满带宽 → **RDMA NIC GDR** 零 SM 逐层换入；② **关键路径元数据延迟**：Entrypoint `CHECK` 无法被计算掩盖；③ **存储后台争用**：`SYNCING` 盘上 GC `listBlobs` 抢占读 IOPS；④ **EC 尾延迟**：`10+2` 读 11 选 10 削峰 | `[A][B]` |
| **Top-3 锁定 SHA 源码永久链接** | 1. [`DeepInfer/deepinfer/worker/cache_engine.py#L160-L437`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L160-L437)（`StateBlock` + `KVCacheManager.finalize`）<br>2. [`DeepInfer/csrc/engine/block_manager.hpp#L29-L229`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_manager.hpp#L29-L229)（引用计数、锁序与原子分配）<br>3. [`3FS/src/client/kvcache/KvCacheBlobMeta.h#L46-L260`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/KvCacheBlobMeta.h#L46-L260)（`0x10..0x13` 前缀与 `KvCacheBlobMeta`） | `[A]` |

---

## 2. 架构图与文字解读

### 2.1 图 13：DeepSeek-V4.1-Flash KV Cache 全生命周期图

```mermaid
flowchart LR
    REQ["请求到达 Entrypoint (Tokenized Prompt, len=L)"] --> CHECK["Prefix Hash 链式查询 (CHECK, 仅元数据, 上限 L-134)"]
    CHECK --> DECISION{"Global KV 命中 L1 (128B 对齐)? / SWA 命中 [L1-128, L1]?"}

    DECISION -- "Global Hit & SWA Hit" --> FETCH_BOTH["异步拉取: 3FS Global KV -> Host shm; Host/VLAN SWA -> 本地"]
    DECISION -- "Global Hit & SWA Miss" --> FETCH_G_ONLY["异步拉取 Global KV; 命中长度回退 L1-128"]
    DECISION -- "Global Miss (L1=0)" --> ALLOC["Prefill 引擎分配 HBM Block & StateBlock"]

    FETCH_BOTH --> GDR["GDR 换入 (RDMA NIC 经 PCIe 逐层 H2D, 零 SM 占用)"]
    FETCH_G_ONLY --> GDR
    GDR --> ALLOC

    ALLOC --> ENC_REPLAY{"Encoder SWA 缺失?"}
    ENC_REPLAY -- "是" --> ER["Encoder SWA Bounded Replay (仅重算末尾 128 tok, 不覆写 Global KV)"]
    ENC_REPLAY -- "否" --> PREFILL["Encoder Prefill 计算未缓存后缀"]
    ER --> PREFILL

    PREFILL --> WRITE_HBM["写入 HBM: Global FP4 (890 B/tok) + SWA FP8 (528 B/tok)"]
    WRITE_HBM --> DEC_REPLAY["Decoder SWA Bounded Replay (仅重算最后 128 tok, 绝不入缓存)"]
    DEC_REPLAY --> P2D["P->D 传输 (Global KV + 完整 inference StateBlock)"]

    P2D --> DECODE["Decode 增量追加 (跨层 Reuse, 128-tok 边界拷贝 SWA 至 Replica 区)"]
    DECODE --> FINISH["请求结束 / 分片完成"]

    FINISH --> WB_G["Write-Back 持久化 Global KV -> 3FS (10+2 EC / CR)"]
    FINISH --> WB_S["SWA 仅留存本机 Host DRAM 10% 池 (1,415,040 B/seq, 不落 3FS)"]
    FINISH --> FREE["BlockManager ref_count-- -> 归零回收入 Freelist/Buddy"]

    WB_G --> GC["3FS gc_worker LRU/TTL/水位淘汰 (Agent 3d / Chatbot 7d)"]
    WB_S --> SWA_EXP["DRAM 分钟级 TTL 过期回收"]
```

**图 13 核心路径解读**：

1. **命中判定解耦（`[B]`）**：与 DeepSeek-V4 将 Global KV 和 SWA KV 共同持久化在 SSD 上不同，V4.1-Flash 的前缀命中长度**完全由 Global KV 决定**。Entrypoint 先在 `L - 134`（128 窗口 + 6 推测回退）上限内查询 Global KV 得到 128 对齐的 `L1`；再查 SWA 内存目录——若 `[L1-128, L1]` 区间存在 SWA KV，直接从 `L1` 恢复；否则**仅回退 1 个块（128 tokens）**并触发 Encoder SWA Bounded Replay `[B]`（[`inference_deployment_qa.md#L243-L245`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L243-L245)）。
2. **异步拉取与零 SM 换入（`[B]`）**：`CHECK` 位于路由前关键路径（无法隐藏）；随后独立进程将命中的 Global KV 从 3FS 异步拉入 Host 共享内存；引擎进程内的 swap-in 线程通过 **GDR（使用 RDMA NIC 直接走 PCIe）** 逐层将细粒度块搬运至 GPU HBM，与前向计算重叠，规避 CUDA copy engine 在细粒度拷贝上的性能劣化 `[B]`（[`inference_deployment_qa.md#L189-L191`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L189-L191)）。
3. **写路径严格区分“长寿命”与“短寿命”（`[A][B]`）**：Decode 虽不开启 KV offload，但其新产生的 Global KV 仍以 **write-back** 策略异步刷盘 3FS 以抬升未来命中率；写失败不向推理引擎报错，改由读路径严格校验（checksum/etag）兜底正确性 `[B]`（[`inference_deployment_qa.md#L181-L195`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L181-L195)）。而 SWA KV **永不进入 3FS**，仅以 `state_size_to_disk = 1,415,040 B` 的紧凑形态驻留本机 DRAM 池。
4. **生命周期终点双轨回收（`[A][B]`）**：HBM 侧由 `BlockManager` 引用计数归零后立即归还 `FreeBlockAllocator`（`freelist` 或 `buddy`）；DRAM SWA 池靠分钟级高周转率回收；3FS 侧由每台存储节点部署的 `gc_worker_main` 周期扫描并按 LRU / 水位 / 优先级策略清理。

### 2.2 多级存储层级与 3FS `vnext` 系统拓扑

```mermaid
flowchart TB
    subgraph Compute["计算集群 (EPD 分离: Prefill 8xGPU / Decode 64-128xGPU)"]
        HBM["L0: GPU/NPU HBM — In-flight Global Block KV + 完整 StateBlock (SWA + CA/ICA FP32)"]
        DRAM["L1: Local Host DRAM — 10% 内存作 SWA 短期池 + SHM 异步拉取缓冲 (THP 2MB + Pinned)"]
        HBM <-->|"GDR / PCIe 逐层 H2D & D2H"| DRAM
        EP["Entrypoint — 分片内存目录 (SWA 定位) + kvcache-store CHECK 角色"]
        DRAM <-->|"400G VLAN 跨机拉取 SWA (单副本)"| EP
    end

    subgraph Net["RDMA / RoCE 网络 (跨相邻 DC 约 400 Gbps / 8 GPUs)"]
        NIC["RDMA NIC / RoCE"]
    end

    subgraph Storage["专用 3FS 存储集群 (vnext 分支, ~300 节点 / ~100 PiB 逻辑容量)"]
        KVC["KvCacheClient SDK (libhf3fs_kvcache.so, 直连 Chunk API)"]
        MGMTD["mgmtd + FoundationDB (路由/链状态/配置发布)"]
        SS["storage_main (20x30.73TB SSD, ChunkEngine + RocksDB MetaStore, io_uring + O_DIRECT)"]
        GC["gc_worker_main (每存储节点 1 实例, LRU/Watermark/Rule 淘汰)"]
        KVC -->|"10+2 EC (大块) / CR (小块)"| SS
        KVC -.->|"路由/配置会话"| MGMTD
        GC -->|"ListBlobs + 条件 CAS Remove"| SS
    end

    DRAM <-->|"异步 Fetch / Write-Back"| NIC
    NIC <--> KVC
```

**为什么采用“专用 3FS 集群”而非每台计算节点本地分层缓存？** `[B]`（[`inference_deployment_qa.md#L173-L175`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L173-L175)）：
- **消除前缀亲和与负载均衡的冲突**：任何 Prefill 引擎均可命中任意前缀，调度器可纯粹基于剩余计算配额拉取任务（pull 模式）；
- **算存弹性解耦**：存储节点与计算节点独立扩缩容；
- **故障域隔离**：计算节点故障率比存储节点高一个数量级以上，集中式存储保证计算节点宕机不会丢失已缓存的 Global KV。

---

## 3. 原理解释

### 3.1 为什么将 Global KV 与 SWA KV 拆分成两种存储哲学？

在 DeepSeek-V4 中，SWA KV 与 Global KV 一并写入 SSD 持久化缓存，尽管 SWA 仅保存提示词末尾与输出末尾两个位置的 `n_win` 窗口条目，但在短轮次多轮对话中，SWA KV 依然吞噬了**近一半**的持久化存储容量 `[B]`（Tech Report §3.2.1, p.19）。两者访问模式存在根本冲突：

| 维度 | Global KV Cache（Main + Indexer K） | SWA KV Cache（前 20 层 Encoder） |
| :--- | :--- | :--- |
| **物理格式** | Main: `FP4 E2M1 + E4M3/16` (`288 B/entry`)；Index K: `MXFP4` (`68 B/entry`) `[A][B]` | `MXFP8`：`512 B FP8 + 16 B UE8M0` (`528 B/tok`) `[A][B]` |
| **是否压缩时间维** | 源层 `L2/L8/L14` `m=2`，`L20` `m=1`，跨层共享 → **`2.5 entry/tok = 890 B/tok`** `[A][B]` | 每层独立存储，窗口 `W=128` + 回退 `6` = `134 tok/seq` `[A][B]` |
| **复用时间尺度** | **长尾复用**（72h–7d），跨会话/跨用户/跨工作日 `[B]` | **窄窗口复用**（分钟级），仅限活跃会话内，会话结束即失效 `[B]` |
| **持久化介质** | **专用 3FS SSD 集群**（10+2 EC，无应用层副本） `[B]` | **本机 Host DRAM 10% 池**（单副本，跨机经 400G VLAN 拉取，**永不落 3FS**） `[B]` |
| **缺失代价** | 全量重算命中前缀（高昂） | **Encoder SWA Bounded Replay**（恒定重算 `128` tokens，极廉价） `[B]` |

**核心洞察**：**SWA Bounded Replay** 是把 SWA 踢出 SSD 的理论基石 `[B]`（Tech Report §3.2.1–3.2.2, p.19–20）。由于 SWA 依赖跨层累积，精确重建 `L` 层 SWA 状态需要重放 `L × n_win`（如 `20 × 128 = 2,560`）个 tokens；而 Bounded Replay 只重放最近 `n_win = 128` 个 tokens，并把注意力窗口截断在重放段内部：

$$\text{VisibleKeys}(i) = \left[\max(s,\, i - W + 1),\, i\right]$$

其中 $s$ 为重放起点，$W = 128$ 为窗口大小。该近似机制在两处同时生效 `[B]`：
1. **Encoder SWA Bounded Replay**：DRAM 中 SWA 缺失时，将已命中 Global 前缀的末尾 128 tokens 与未缓存后缀拼接前向计算；重放段**只重建 SWA KV，不重算也不覆写 Global KV**。虽然未缓存后缀生成的 KV 会轻微依赖命中位置（数学上非严格等价），但报告确认质量退化可忽略。
2. **Decoder SWA Bounded Replay**：CED 架构下 Decoder 的 Global KV 由 Encoder 最终 hidden state 直接投影得出，只有 Decoder 20 层的 SWA KV 需要逐层前向。每次 Prefill 时仅用最后 128 tokens 过 Decoder 层重建近似 SWA KV（仅服务于 Decode，**绝不写入前缀缓存**），将总 Prefill 计算量近乎减半（后训练阶段已模拟此行为做 train-aware 适配）。

### 3.2 `BlockAllocator` 与 `StateBlock`：单机 HBM 的双轨管理

在 DeepInfer 中，**Global KV** 与 **SWA/压缩边界状态** 使用两个独立的 `BlockManager` 实例管理，并通过 `BlockManagerMutexAcquire` 按固定锁序（先 `state_manager` 后 `block_manager`）原子分配 `[A]`（[`block_manager.hpp#L175-L228`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_manager.hpp#L175-L228)）：

1. **Global KV（分页块池）**：
   - `Block 0` 为保留哨兵块（空前驱/无效标识），可用块编号范围 `[1, num_blocks)`。
   - 提供两种 `FreeBlockAllocator` 策略 `[A]`（[`block_allocator.cpp#L16-L199`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_allocator.cpp#L16-L199)）：
     - **`FifoBlockAllocator`（`"freelist"`）**：基于数组单链表的 $O(1)$ FIFO 队列，无外部碎片管理，适合普通分页注意力。
     - **`BuddyBlockAllocator`（`"buddy"`）**：二进制伙伴系统，`allocate_batch` 尽量取连续块，`allocate_next(last)` 优先延续 `last + 1` 物理相邻块，`free_batch` 先合并连续升序区间再按最大 `2^order` 归并伙伴节点，降低 KV 块物理碎片并提升访存/DMA 连续性。
   - **引用计数与 Prefix Fork**：`ref_counts_` 支持 `pin_single_nolock`（`++ref_counts_`）和 `free_blocks_nolock`（从尾部向前批量递减，遇共享块 `ref_counts_ > 0` 即中断，避免误释放父序列块）。`scheduler.hpp` 中的 Fork 分支路径对有尾块的最后半满 block 执行 copy-on-write 拷贝 `[A]`（[`scheduler.hpp#L444-L484`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L444-L484)）。
2. **State Cache（定长槽位池）**：
   - 每条序列独占 1 个定长 `StateBlock` 槽位（`state_id`）。
   - **分区原则**：低地址为 `stored region`（前 20 层 Encoder SWA，落盘/入 DRAM 池）；高地址为 `dropped region`（后 20 层 YOCO consumer SWA + FP32 压缩边界累加器 `ca_state`/`ica_state`） `[A]`（[`cache_engine.py#L160-L180`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L160-L180)）。
   - 压缩窗口边界天然对齐 128-token 落盘粒度 `KVSTORE_GRAIN = 128`，因此 `ca_state`/`ica_state` 无跨边界依赖，无需持久化。
   - 开启 `DEEPINFER_PREFILL_STORE_EXTRA_STATE` 时，环形缓冲区额外扩大以跨过 128 边界，写回/PE→CE 前调用 TileLang 核函数 `select_state_slice` 重排为标准 inference 窗口 `[A]`（[`cache_engine.py#L708-L764`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L708-L764)）。

### 3.3 3FS `vnext` 存储引擎演进：从文件/USRBIO 到直连 Chunk API

阅读 `repos/3FS`（`vnext` 分支）可发现一项极为关键的系统演进 `[A]`（[`3FS/README.md#L6-L7`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/README.md#L6-L7)）：
- 早期 `main` 分支中，KVCache 以**普通文件**方式通过 FUSE + **USRBIO**（用户态环缓冲 I/O，基于 `io_uring` 风格的 SQE/CQE 共享内存环，消除 POSIX VFS/FUSE 内核往返）访问 3FS；
- **`vnext` 分支新增了纠删码（EC）与专用 `KvCacheClient` SDK（`libhf3fs_kvcache.so`）**，完全绕过元数据服务（FoundationDB 文件树）与 FUSE 挂载点，**直接通过 Chunk API 访问 `storage_main`**！

核心机制如下 `[A]`：
1. **4 类 Chunk 前缀隔离**：在 `KvCacheBlobMeta.h` 中定义了与 BlobKV（`0x00~0x03`）隔离的 `0x10~0x13` 字节前缀：`KvDataChunk (0x10)`（小对象 CR 链复制）、`KvMetaChunk (0x11)`（始终存在的元数据，含 `length`、`checksum`、`root`、`depth`、`parentKey`、`userAttrs`、`ec_groups`）、`KvGcChunk (0x12)`（EC 切换/清理时的 GC 跟踪记录）、`KvECFragmentChunk (0x13)`（EC 数据与校验分片）。
2. **CRAQ 强一致性与 `10+2` EC 并发降尾**：元数据与小块数据走 CRAQ（Chain Replication with Apportioned Queries）；大块（≥ `direct_write_ec_threshold`，demo 中为 `64KB`）走 EC。写时使用 ISA-L（静态链接）编码为 `k+m`（生产为 `10+2`）分片并按 `ecOffset` 旋转分散到 `k+m` 条链。读时通过 `ReadQuorum(k, expectedEtag)` 并发请求 `k + ec_read_extra_fragments` 个分片；一旦凑齐 `k` 个 ETag 匹配分片，存储客户端立即停止重试其余分片，若缺数据分片则做 EC 解码，并执行 CRC32C combine 校验 `[A]`（[`KvCacheRead.cc#L747-L820`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/KvCacheRead.cc#L747-L820)）。
3. **Chunk Engine 存储引擎（Rust + RocksDB）**：每块 30 TB 盘按 11 种标准 Chunk 尺寸（如 64KB / 512KB / 4MB）划分为 256 个文件，每 Group 含 256 个 Chunk（位图用 4 个 `uint64_t` + `__builtin_ctz` 分配）。写入遵循 **先分配新位置写数据 → 再 RocksDB `WriteBatch` 原子提交 MetaStore**，结合 `Arc<Chunk>` 引用计数实现读写无锁冲突，通过 `io_uring` + `O_DIRECT` 直写 SSD `[A]`（[`chunk_engine/README.md#L20-L81`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/storage/chunk_engine/README.md#L20-L81)）。
4. **独立 `gc_worker_main` 淘汰服务**：每台存储节点部署 1 个实例，默认扫描周期 `300s`，全局隐式水位 `gc_watermark_ratio = 0.9`，支持按表/用户类型配额（`TableRule`）、按单个热点 `root` 配额（`RootRule`）、按 `access_count`/`depth`/`evict_age` 的低复用优先淘汰（`PriorityCalculator`）、大块年龄加权（`large_blob_age_boost`）、检查操作次级时间戳延寿（`secondary_ts_valid_duration`）、时段批量放大（`GcDeleteBatchWindowConfig`）以及积压提速（`GcDeleteBoostConfig`） `[A]`（[`GcWorkerConfig.h#L167-L313`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/gc_worker/service/GcWorkerConfig.h#L167-L313)）。

---

## 4. 数学公式与张量维度演进

### 4.1 逐字节推导：Global KV `890 B/tok` 与 SWA KV `528 B/tok`

根据 [`config.json#L27-L124`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L27-L124) 与 [`cache_common.py#L95-L120`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L95-L120)：

- **模型参数**：`num_hidden_layers = 40`（L0–L19 为 Encoder，L20–L39 为 Decoder），`num_key_value_heads = 1`，`head_dim = 512`（含 `qk_rope_head_dim = 64`），`index_head_dim = 128`，`sliding_window = 128`。
- **CSA2 共享拓扑**：
  - `kv_source_layer_ids = [2, 8, 14, 20]`（4 个 KV 源层）
  - `index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`（注意：**L24/L28/L32/L36 为 Reindex 模式，复用 L20 的 Main KV 与 Indexer K**，仅使用自身 `wq_b`/`weights_proj` 重新打分，因此不额外产生 Indexer K 存储 `[A][B]`）
  - `compress_ratios`：L0–L1 为 `0`（纯 SWA）；L2–L19 为 `2`；L20–L39 为 `1`；L40–L42（DSpark）为 `0`。

**每 Token 等效条目数（Entries per Token）**：

$$\alpha = \sum_{l \in \{2, 8, 14, 20\}} \frac{1}{m_l} = \frac{1}{2} + \frac{1}{2} + \frac{1}{2} + \frac{1}{1} = 2.5\ \text{entry/tok}$$

**单 Entry 字节数与每 Token Global KV 字节数**：

| 分量 | 维度 | 量化格式 | 数据字节 | Scale 格式与粒度 | Scale 字节 | 单 Entry | × 2.5 entry/tok | 源码定义 |
| :--- | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Main KV** | 512 | FP4 E2M1（0.5 B/elem） | $512 \times 0.5 = 256\text{ B}$ | E4M3（1 B），per-16 | $512 / 16 = 32\text{ B}$ | **288 B** | **720 B** | `V41_FP4_FORMAT` `[A]` |
| **Indexer K** | 128 | FP4 E2M1（0.5 B/elem） | $128 \times 0.5 = 64\text{ B}$ | UE8M0（1 B），per-32 | $128 / 32 = 4\text{ B}$ | **68 B** | **170 B** | `FP4_INDEX_KV_FORMAT` `[A]` |
| **Global KV 合计** | — | — | **320 B** | — | **36 B** | **356 B** | **890 B/tok** | 与报告逐字节一致 `[A][B]` |

**SWA KV 与 StateBlock 精确字节数**：
- **单 Token SWA KV**（`V41_FORMAT`）：$512 \times 1\text{ B (FP8 E4M3)} + (512 / 32) \times 1\text{ B (UE8M0)} = 512 + 16 = \mathbf{528\ B/tok}$ `[A]`。
- **推理态单层 SWA 槽位**（窗口 $128 + 6$ 回退余量 = $134$ tokens）：
  $$134 \times 528 = 70{,}752\ \text{B}\quad (70{,}752 \bmod 32 = 0\text{，天然 32B 对齐})$$
- **落盘/入 DRAM 短期池大小 `state_size_to_disk`**（仅前 20 层 Encoder SWA `[A][B]`）：
  $$S_{\text{disk}} = 20 \times 134 \times 528 = \mathbf{1{,}415{,}040\ B} \approx 1.349\ \text{MiB/seq}$$
- **全部 40 层推理态 SWA**（含 Decoder 20 层 dropped SWA，不含 extra state）：$40 \times 70{,}752 = 2{,}830{,}080\ \text{B} \approx 2.699\ \text{MiB/seq}$ `[C]`。
- **压缩边界累加器（`ca_state` + `ica_state`，FP32）** `[A][C]`：按 `StateBlock` 公式 `num_tokens = ratio + backtracking_tokens - 1`（以 `ratio=2, backtracking=6` 为例，`num_tokens = 7`），3 个 Encoder 源层（L2/L8/L14）：
  $$S_{\text{comp}} = 3 \times \left(7 \times 2 \times 512 \times 4 + 7 \times 2 \times 128 \times 4\right) = 3 \times (28{,}672 + 7{,}168) = 107{,}520\ \text{B}\ (105\ \text{KiB/seq})$$
  *注：`inference_deployment_qa.md#L219` 中提及 `extra` 缓冲与 `6` 个回退位；实际部署的 `backtracking_tokens` 取自运行时配置 `get_runtime_backtracking_tokens(get_max_nextn(cfg))`，此处按 6 演示。*

### 4.2 128-Token 分页块张量维度与对齐损耗

按落盘粒度 `KVSTORE_GRAIN = 128` tokens 核算单个 Global Block `[A][C]`：
- `ratio = 2` 层（L2/L8/L14）：每块 64 entries → `ica_cache`: `[num_blocks, 64, 1, 68]` = `4,352 B`（32B 对齐）；`ca_cache`: `[num_blocks, 64, 1, 288]` = `18,432 B`（32B 对齐）；单层合计 `22,784 B`。
- `ratio = 1` 层（L20）：每块 128 entries → `ica_cache`: `[num_blocks, 128, 1, 68]` = `8,704 B`（32B 对齐）；`ca_cache`: `[num_blocks, 128, 1, 288]` = `36,864 B`（32B 对齐）；单层合计 `45,568 B`。
- **有效载荷总计**：$3 \times 22{,}784 + 45{,}568 = 113{,}920\ \text{B} = \mathbf{111.25\ \text{KiB/block}}$（恰好等于 $128 \times 890$）。
- **`finalize()` 块步长对齐**：`block_alignment = lcm(kvcache_align_to, bytes_per_token)`，若 `kvcache_align_to = 128`、`bytes_per_token = 288`，则 $\operatorname{lcm}(128, 288) = 1{,}152\ \text{B}$，向上对齐后为 `114,048 B`，**对齐填充仅 `128 B`（`0.11%`）**！

### 4.3 1M 长上下文与多代模型容量对比（含 4× / 437× / 1/8 缩减）

| 上下文长度 $L$ | Global Block 数 (128 tok/blk) | **V4.1-Flash Global KV** (`890 B/tok`) `[A][B]` | V4-Flash 估算 (~4×) `[B][C]` | DeepSeek-V1 估算 (~437×) `[B][C]` | 单条 V4.1 `SWA` DRAM 槽 `[B]` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **64K** (`65,536`) | 512 | **55.62 MiB** (`0.054 GiB`) | ~0.22 GiB | ~23.7 GiB | 1.349 MiB |
| **128K** (`131,072`) | 1,024 | **111.25 MiB** (`0.109 GiB`) | ~0.43 GiB | ~47.5 GiB | 1.349 MiB |
| **1M** (`1,000,000`) | 7,813 | **848.77 MiB** (`0.829 GiB`) | ~3.32 GiB | ~362.2 GiB | 1.349 MiB |
| **1M** (`1,048,576`, $2^{20}$) | 8,192 | **890.00 MiB** (`0.869 GiB`) | ~3.48 GiB | ~379.8 GiB | 1.349 MiB |

> **4× / 437× 与持久化 1/8 缩减公式 `[B]`**：
> - Global KV（HBM 常驻）：V4.1-Flash 相对 DeepSeek-V4-Flash 缩减约 **$4\times$**（CSA2 跨层复用 + FP4 量化），相对 DeepSeek-V1 缩减约 **$437\times$**（Tech Report p.1–2, p.4–5）。
> - Persistent KV（SSD 持久化）：$\frac{1}{2}\text{（移除 SWA KV）} \times \frac{1}{4}\text{（Global KV 压缩）} = \mathbf{\frac{1}{8}}$ 相对 DeepSeek-V4-Flash（Tech Report §3.2.1, p.19）。

**单卡 HBM 并发容量模型**（仅计 Global KV 池，忽略少量 `StateBlock` 与碎片）：

$$N_{\text{conc}}(M_{\text{pool}}, L) = \left\lfloor \frac{M_{\text{pool}}}{890 \cdot L} \right\rfloor$$

| 单卡 KV Pool 容量 | 并发 **1M (`2^20`)** 请求数 | 并发 **64K** 请求数 | 1M 请求跨网传输耗时 (@400 Gbps = 50 GB/s) |
| :---: | :---: | :---: | :---: |
| **40 GiB** | **46 条** | 736 条 | **18.66 ms** |
| **80 GiB** | **92 条** | 1,473 条 | **18.66 ms** |
| **120 GiB** | **138 条** | 2,209 条 | **18.66 ms** |

*注：即便单机 DRAM 仅划出 10% 作 SWA 短期池，以常见 `12 × 96 GB = 1,152 GiB` Host RAM（3FS 节点同款内存规格）计，10% 池 = `115.2 GiB`，可容纳 **87,414 个并发活跃 SWA 槽位**（按 `1,415,040 B/seq`）；即便是 `512 GiB` 主机，10%（`51.2 GiB`）也可容纳 **38,850 个**活跃槽位 `[C]`。*

### 4.4 集群级容量、命中率、TTL 与 IOPS 数学模型

设集群日处理总 token 数为 $T_{\text{day}}$，平均 Global KV 缓存命中率为 $h$，保留时间（TTL）为 $D$ 天，EC 编码参数为 $(k, m)$，GC 水位上限为 $w$：

1. **每日净新增写入逻辑字节量（Write Ingress）**：
   $$W_{\text{day}} = T_{\text{day}} \cdot (1 - h) \cdot 890\ \text{B}$$
   以单集群 `155T tok/day` `[B]`（[`inference_deployment_qa.md#L17`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L17)）代入：
   - 若命中率 $h = 0\%$（理论最坏全量写）：$155 \times 10^{12} \times 890\text{ B} = \mathbf{122.52\ \text{PiB/day}}$。
   - 若命中率 $h = 95\%$（参考 V4-Flash 线上命中率量级）：净新写仅 **$6.13\ \text{PiB/day}$**，保留 3 天仅需 **$18.38\ \text{PiB}$** 逻辑容量（这正是 V4.1-Flash 极大缓解 SSD 写磨损与容量的数学原因 `[C]`）。
2. **物理裸容量与 GPU 配比校验**：
   $$C_{\text{raw}} = \frac{C_{\text{logical}} \cdot (k + m) / k}{w}$$
   - 对官方推荐存储机配置 `20 × 30.73 TB = 614.6 TB raw`、10+2 EC（$12/10 = 1.2$）、水位 $w = 0.9$、单卡逻辑配额 `14.4 TB/GPU` `[A][B]`：
     $$\text{GPUs / 存储节点} = \frac{614.6 \times 0.9 / 1.2}{14.4} = \mathbf{32.01\ \text{GPUs}}$$
     恰好精确对应 **4 台 8 卡推理机配 1 台 20 盘存储节点** `[C]`！
   - 对 3FS README 中 `300 节点 × 20 × 30.72 TB = 184.32 PB ≈ 163.71 PiB raw`，扣除 EC `10/12` 与 `0.9` 水位后，理论最大可用逻辑容量为 `122.78 PiB`，再扣除 RocksDB/元数据/预留空间即对应 **约 `100 PiB` 逻辑 KV 容量** `[A][C]`。
3. **命中长度上限与回退公式 `[B]`**：
   $$L_{\text{hit\_max}} = L - 134, \quad L_1 = \left\lfloor \frac{L_{\text{global\_hit}}}{128} \right\rfloor \times 128$$
   $$L_{\text{final}} = \begin{cases} L_1, & \text{若 SWA 命中区间 } [L_1 - 128,\, L_1] \\ L_1 - 128, & \text{若 SWA 未命中（触发 Encoder Bounded Replay）} \end{cases}$$

---

## 5. 真实源码定位

| 子系统 / 模块 | 仓库 | 永久链接（含精确行号） | 证据 | 核心职责 |
| :--- | :--- | :--- | :---: | :--- |
| 块分配器接口 | DeepInfer | [`csrc/engine/block_allocator.hpp#L1-L17`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_allocator.hpp#L1-L17) | `[A]` | 定义 `FreeBlockAllocator` 与工厂函数 |
| FIFO / Buddy 分配器 | DeepInfer | [`csrc/engine/block_allocator.cpp#L16-L199`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_allocator.cpp#L16-L199) | `[A]` | 连续块分配、伙伴合并、$O(1)$ 释放 |
| 块管理器与锁序 | DeepInfer | [`csrc/engine/block_manager.hpp#L29-L229`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_manager.hpp#L29-L229) | `[A]` | 引用计数、`pin`/`free`、`BlockManagerMutexAcquire` |
| 序列 KV 状态 | DeepInfer | [`csrc/engine/sequence.hpp#L201-L229`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/sequence.hpp#L201-L229) | `[A]` | `KvCacheState` 与乐观推进/回滚状态 |
| 前缀命中与 Fork | DeepInfer | [`csrc/engine/scheduler.hpp#L419-L484`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L419-L484) | `[A]` | `prefix_caching_hit` 与 tail block COW 拷贝 |
| KV 量化格式定义 | DeepInfer | [`deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L24-L125`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L24-L125) | `[A]` | `V41_FORMAT` / `V41_FP4_FORMAT` / `FP4_INDEX_KV_FORMAT` |
| 共享层拓扑 | DeepInfer | [`deepinfer/model_executor/models/v4_modules/cross_layer.py#L12-L93`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/cross_layer.py#L12-L93) | `[A]` | `index-topk ⊆ index-K ⊆ KV` 跨层映射校验 |
| StateBlock 与引擎 | DeepInfer | [`deepinfer/worker/cache_engine.py#L160-L437`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L160-L437) | `[A]` | `StateBlock` 分区、`KVCacheManager` 与 `finalize` 对齐 |
| State 落盘切片 | DeepInfer | [`deepinfer/worker/cache_engine.py#L708-L795`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L708-L795) | `[A]` | `select_state_slice_to_store` 与 ring 重排 |
| NPU 1G 大页分配 | DeepInfer | [`csrc/asc_utils.cpp#L83-L103`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/asc_utils.cpp#L83-L103) | `[A]` | `ACL_MEM_MALLOC_HUGE1G_ONLY`（KV 专用 1G 大页） |
| CUDA 显存分配 | DeepInfer | [`csrc/cuda_utils.cpp#L80-L92`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/cuda_utils.cpp#L80-L92) | `[A]` | `cuMemAlloc` 按 4096B 对齐（忽略 `is_kvcache`） |
| Host THP 与 Pin | DeepInfer | [`deepinfer/shared_memory.py#L60-L117`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/shared_memory.py#L60-L117) / [`platform.py#L71-L75`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/platform.py#L71-L75) | `[A]` | 2 MiB THP + `MADV_COLLAPSE` + CUDA/ACL Host Pin |
| 3FS KV 键定义 | 3FS | [`src/client/kvcache/KvCacheKey.h#L51-L129`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/KvCacheKey.h#L51-L129) | `[A]` | `KvBlobKey {key, root, depth, etag}` 与 ChunkId 映射 |
| 3FS Chunk 元数据 | 3FS | [`src/client/kvcache/KvCacheBlobMeta.h#L46-L260`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/KvCacheBlobMeta.h#L46-L260) | `[A]` | `0x10~0x13` 前缀、`KvCacheEcGroup`、`KvCacheBlobMeta` |
| 3FS EC 法定人数读 | 3FS | [`src/client/kvcache/KvCacheRead.cc#L715-L820`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/KvCacheRead.cc#L715-L820) | `[A]` | `ReadQuorum` 并发读取、ISA-L 解码与 CRC combine |
| 3FS GC 规则与配置 | 3FS | [`src/gc_worker/service/GcWorkerConfig.h#L167-L313`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/gc_worker/service/GcWorkerConfig.h#L167-L313) / [`GcRules.h#L37-L190`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/gc_worker/service/GcRules.h#L37-L190) | `[A]` | `TableRule` / `RootRule` / `PriorityCalculator` |
| 3FS Chunk 引擎 | 3FS | [`src/storage/chunk_engine/README.md#L20-L81`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/storage/chunk_engine/README.md#L20-L81) | `[A]` | 位图分配器、RocksDB MetaStore、无锁引用 |
| 3FS 部署演示配置 | 3FS | [`deploy/demo/kvcache/kvcache.toml#L16-L27`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/deploy/demo/kvcache/kvcache.toml#L16-L27) | `[A]` | `direct_write_ec_threshold = '64KB'` 与表配置 |

---

## 6. 逐行中文源码注释与深度解剖

### 6.1 DeepInfer：3 种量化 KV Cache 格式定义

来源：[`deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L95-L120`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L95-L120) `[A]`

```python
V41_FORMAT = KVCacheFormat(
    quantized_dtype="e4m3",      # FP8 E4M3 数据（1B/elem），512 elem = 512 B
    quantized_elements=512,      # head_dim = 448 (nope) + 64 (rope) = 512
    elements_per_sf=32,          # 每 32 个通道共享 1 个 scale -> 16 个 scale
    do_cast=True,                # 读取时反量化为 BF16（用于 Main FP8 / SWA）
    sf_format="ue8m0",           # MXFP8 指数格式 scale（1B/scale -> 16 B）
    note="V41, main/swa kv.",    # 合计 bytes_per_token = 512 + 16 = 528 B
    token_interleaved=True,      # 单 token 记录为 [data | scales] 交错紧排，无 token 间 pad
)
V41_FP4_FORMAT = KVCacheFormat(
    quantized_dtype="e2m1",      # FP4 E2M1 数据（0.5B/elem），512 elem = 256 B
    quantized_elements=512,
    elements_per_sf=16,          # 每 16 通道 1 个 scale -> 32 个 scale（类 NVFP4 无全局 scale）
    do_cast=True,                # 读取时反量化为 BF16，兼容多厂商硬件免 FP4 MMA 依赖
    sf_format="e4m3",            # FP8 E4M3 scale（1B/scale -> 32 B）
    note="V41, FP4 main kv.",    # 合计 bytes_per_token = 256 + 32 = 288 B
    token_interleaved=True,
)
FP4_INDEX_KV_FORMAT = KVCacheFormat(
    quantized_dtype="e2m1",      # FP4 E2M1 数据，128 elem = 64 B
    quantized_elements=128,      # index_head_dim = 128
    elements_per_sf=32,          # OCP MXFP4 标准粒度：每 32 通道 1 个 scale -> 4 个 scale
    do_cast=False,               # 硬件直接消费 FP4 索引（不反量化回 BF16）
    sf_format="ue8m0",           # UE8M0 scale（1B/scale -> 4 B）
    note="V4/V41, index kv.",    # 合计 bytes_per_token = 64 + 4 = 68 B
)
```

**解剖要点**：注意 `token_interleaved` 的差异——`Main`/`SWA` 强制 `token_interleaved=True`（每个 token 为 `[data | scale]`，便于单 token 追加与 32B 步长对齐），而 `Index` 缓存保持 `token_interleaved=False`（block 级先放完整个 block 的 `data` 段再放整个 block 的 `scale` 段，见 `cache_common.py#L266-L270`，便于 DeepGEMM/Indexer 向量化连续加载）。

### 6.2 DeepInfer：`BuddyBlockAllocator` 连续分配与 `BlockManager` 引用计数

来源：[`csrc/engine/block_allocator.cpp#L72-L126`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_allocator.cpp#L72-L126) `[A]`

```cpp
void allocate_batch(int *result, int count) override {
    int start = 0;
    while (count > 0) {
        // 尽量从上次取完的位置紧接向后连续分配；若已越界或被占用，则跳到最大空闲块
        if (start >= _num_blocks || _blocks[start].order < 0) {
            start = _largest_free_block();
        }
        int taken = std::min(count, 1 << _blocks[start].order);
        _take_prefix(start, taken);       // 从头部切走 taken 个块，余下部分按 buddy 分解回链
        for (int i = 0; i < taken; ++i) {
            result[i] = start + i;
        }
        start += taken;
        result += taken;
        count -= taken;
    }
}

int allocate_next(int last) override {
    // Decode 扩容时优先拿物理紧邻的 last + 1，提升局部性；否则拆最大空闲块
    int start = (last > 0 && last < _num_blocks - 1 && _blocks[last + 1].order >= 0) ? (last + 1) : _largest_free_block();
    _take_prefix(start, 1);
    return start;
}

void free_batch(const int *block_ids, int count) override {
    for (int i = 0; i < count; ++i) {
        int start = block_ids[i];
        // 先合并输入数组中的最长连续升序区间，减少逐块向上合并次数
        while (i + 1 < count && block_ids[i + 1] == block_ids[i] + 1) {
            ++i;
        }
        int end = block_ids[i] + 1;
        while (start < end) {
            int order = std::min(count_trailing_zeros(start), ilog2(end - start));
            _free(start, order);           // 按 buddy = block_id ^ (1 << order) 逐级合并
            start += 1 << order;
        }
    }
}
```

来源：[`csrc/engine/block_manager.hpp#L66-L83`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_manager.hpp#L66-L83) `[A]`

```cpp
void free_blocks_nolock(const std::vector<int> &block_ids) {
    // 从尾部倒序扫：前缀共享块通常集中在数组前段，尾段大概率为独占块
    for (int end = static_cast<int>(block_ids.size()); end > 0;) {
        int start = end;
        while (start > 0) {
            int block_id = block_ids[start - 1];
            check_live(block_id);
            if (--ref_counts_[block_id] != 0) {
                break;                    // 遇到仍被其他序列共享的块，立即截断本段
            }
            --start;
        }
        if (start < end) {
            allocator_->free_batch(block_ids.data() + start, end - start); // 整段批量归还
            num_free_blocks_ += end - start;
        }
        end = start - 1;                  // 跳过上面已经递减过一次 ref_count 的共享块
    }
}
```

**解剖要点**：倒序批量释放与 `BuddyBlockAllocator` 的“连续升序区间归并”是黄金搭档——一个长序列释放时，末尾数千个连续独占块仅触发极少数次 `free_batch` 与 buddy 合并，同时保证共享前缀块绝不会被重复递减（`end = start - 1`）。

### 6.3 DeepInfer：`StateBlock` 双区布局与落盘对齐

来源：[`deepinfer/worker/cache_engine.py#L204-L246`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L204-L246) `[A]`

```python
self.swa_num_layer = sum(int(GPUCacheInterface._has_SWA(attn_module)) for attn_module in runtime_attn_modules)
self.swa_store_num_layer = sum(
    int(GPUCacheInterface._has_SWA(attn_module))
    for layer_id, _, attn_module in iter_runtime_attn_modules(attn_module_list, cfg.num_hidden_layers)
    if not _is_dropped_swa_layer(cfg, layer_id)   # YOCO 截断开启时仅前 n_prefill_layer(20) 层落入 stored 区
)
self.swa_drop_num_layer = self.swa_num_layer - self.swa_store_num_layer
self.swa_block_size_kvstore = get_kvstore_swa_block_size(cfg)       # inference 窗口 + 落盘余量
self.swa_block_size_inference = get_inference_swa_block_size(cfg)   # window_size(128) + backtracking(6) = 134
self.swa_bytes_per_layer_inference = self.swa_block_size_inference * swa_size_per_token
self.swa_bytes_per_layer_inference_pad = _align_to_multiple(self.swa_bytes_per_layer_inference, 1, 32)
...
backtracking_tokens = get_runtime_backtracking_tokens(get_max_nextn(cfg))
self.all_compress_block_size = {ratio: ratio + backtracking_tokens - 1 for ratio in ratios}
...
if self.swa_num_layer:
    # swa_cache.stride(0) 跨越整个 state slot（含 compression state），需对齐到 lcm(32, 528)
    align_to = math.lcm(32, swa_size_per_token)
self.total_bytes_kvstore = _align_to_multiple(self.swa_total_bytes_kvstore_pad + compress_bytes, 1, align_to)
self.total_bytes_inference = _align_to_multiple(self.swa_total_bytes_inference_pad + compress_bytes, 1, align_to)
# 关键：按长度截断即可一次性排除全部 YOCO consumer SWA 与 compression state！
self.state_size_to_disk = self.swa_store_total_bytes_inference_pad
```

**解剖要点**：`_has_SWA` 有意不检查 `use_swa`，确保即便是不读写 SWA 的槽位也保持统一布局；而 `total_bytes_inference` 用于 PE→CE 传输（携带完整状态），`state_size_to_disk` 仅取低地址连续前缀（`20 × 134 × 528 = 1,415,040 B`），实现零拷贝长度截断。

### 6.4 异构内存分配：Ascend 1G 大页、CUDA `cuMemAlloc` 与 Host 2M THP + Pin

来源：[`csrc/asc_utils.cpp#L83-L103`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/asc_utils.cpp#L83-L103) `[A]`

```cpp
static constexpr size_t kRequestAlignUnit = 4096;     // 普通请求按 4 KiB 补齐
static constexpr size_t kHuge1GPageSize = 1ULL << 30; // KV Cache 专用 1 GiB 大页粒度

std::optional<torch::Tensor> alloc_tensor(ssize_t size, bool is_kvcache) {
    void *ptr = nullptr;
    // Ascend NPU: KV Cache 强制使用 1G 大页减少 TLB miss；其他大块优先大页回退普通页
    const aclrtMemMallocPolicy policy = is_kvcache ? ACL_MEM_MALLOC_HUGE1G_ONLY : ACL_MEM_MALLOC_HUGE_FIRST;
    const size_t request = round_up_page_size(size, is_kvcache ? kHuge1GPageSize : kRequestAlignUnit);
    const aclError ret = aclrtMalloc(&ptr, request, policy);
    ...
}
```

对比 CUDA 路径 [`csrc/cuda_utils.cpp#L80-L92`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/cuda_utils.cpp#L80-L92) `[A]`：

```cpp
std::optional<torch::Tensor> alloc_tensor(ssize_t size, bool /*is_kvcache*/) {
    void *ptr = NULL;
    // 绕过 PyTorch CachingAllocator 直接调用 cuMemAlloc（4096B 对齐），is_kvcache 参数被忽略
    CUresult result = cuMemAlloc((CUdeviceptr *)&ptr, round_up_page_size(size));
    ...
}
```

而 **Host DRAM** 侧（`SharedTorchMemoryPool`，当前开源仓库用于多模态池），[`deepinfer/shared_memory.py#L108-L115`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/shared_memory.py#L108-L115) 采用 **2 MiB 虚拟地址对齐 + `_MADV_HUGEPAGE` + `_MADV_COLLAPSE`（order-9 folio 强制折叠为透明大页）**，随后经 [`platform.py#L71-L75`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/platform.py#L71-L75)（`cudaHostRegister`）或 [`platform.py#L243-L250`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/platform.py#L243-L250)（`aclrtHostRegisterV2(..., ACL_HOST_REG_PINNED)`）锁定为 DMA Pinned 内存。此外，`asc_utils.cpp#L56-L64` 显式校验 NPU IPC 导出地址 2 MB 对齐并使用 `ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION` 以支持跨进程/跨卡共享。

### 6.5 3FS `vnext`：`KvCacheRead` 法定人数读与 `GcRules` 淘汰判定

来源：[`src/client/kvcache/KvCacheRead.cc#L747-L780`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/KvCacheRead.cc#L747-L780) `[A]`

```cpp
  // 从路由表中筛选可用 EC 链，挑选 k + ec_read_extra_fragments 个分片（支持优先数据分片或随机洗牌）
  auto routing = txnClient_->getCurrentRoutingInfo();
  auto selectedResult = selectFragmentsToRead(*routing->raw(),
                                              ecChains,
                                              k, m,
                                              config.ec_read_extra_fragments,
                                              folly::Random::randBool(config.ec_read_prefer_data_fragments),
                                              context.randomSeed);
  CO_RETURN_ON_ERROR(selectedResult);
  auto &selectedIndices = *selectedResult;

  std::vector<ReadIO> reads;
  reads.reserve(selectedIndices.size());
  IOBuffer sharedBuffer(buffer);                   // 共享单个 IOBuffer，避免 N 次 shared_ptr 拷贝
  auto ecChunkId = getKvChunkId(blobId, KvECFragmentChunk);

  // 仅需 k 个 ETag 匹配分片即可解码；一旦 quorum 达标，存储客户端立即放弃重试慢/故障分片！
  ReadQuorum readQuorum(k, ecGroup.group.etag);
  for (auto idx : selectedIndices) {
    uint8_t *data = buffer.ptr() + idx * fragmentLen;
    reads.push_back(context.createGet(ecChains[idx], ecChunkId, fragmentLen, data, &sharedBuffer));
    reads.back().quorum = &readQuorum;
  }

  co_await context.batchRead({reads.begin(), reads.end()},
                             true /*failFastIfChainUnavailable*/,
                             context.ioTagCache.readEC,
                             /*failFastIfBandwidthThrottled=*/true);
```

*注：官方 Q&A（[`inference_deployment_qa.md#L111-L113`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L111-L113)）说明生产 10+2 EC 读取时会向 11 个存储节点同时发起请求，任意 10 个响应即可解码返回——这与上述代码中将 `ec_read_extra_fragments` 设为 `1`（$k=10, m=2, k+\text{extra}=11$）的机制完全对应 `[A][B]`！*

来源：[`src/gc_worker/service/GcRules.h#L55-L65`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/gc_worker/service/GcRules.h#L55-L65) `[A]`

```cpp
  bool canRetain(const BlobEntry &entry) const override {
    if (!matchesTable(entry)) return true;
    if (!userTypeMatchs(entry.userType)) return true;
    // STATE 类型 blob 额外受空闲时间上限约束（独立于容量水位）；结合次级时间戳防止误删刚被 CHECK 过的热块
    if (stateAccessCutoff_ && entry.blobType == BlobType::STATE &&
        latestAccessTime(entry.accessTimestamp, now_, secondaryTsValidDuration_) < *stateAccessCutoff_) {
      return false;
    }
    return remaining_ >= entry.size;      // 容量配额检查：剩余预算足够才保留
  }
```

---

## 7. 执行流程与内存布局（含特别专题：未完全开源系统还原与边界表）

### 7.1 四层物理内存布局总览

1. **GPU HBM — Global KV Block**（`128` tok/block，`113,920 B` 有效载荷 → 1152B 对齐后 `114,048 B`）：
   `[L2_idx(4352B) | L2_main(18432B) | L8_idx | L8_main | L14_idx | L14_main | L20_idx(8704B) | L20_main(36864B) | pad(128B)]`
2. **GPU HBM — `StateBlock`**（按 `state_id` 索引，低地址连续前缀可整段截断）：
   `[Stored Region: L0..L19 Encoder SWA (20×134×528 = 1,415,040 B)] [Dropped Region: L20..L39 Decoder SWA | L2/L8/L14 ca_state & ica_state (FP32)]`
3. **Host DRAM 短期池与共享内存**：
   - SWA 短期池（占节点内存 10%）：存放刚完成的 `1,415,040 B` `state_size_to_disk` 片段，由本机管理，跨机经 400G VLAN 拉取；
   - 异步拉取共享内存缓冲区：3FS `KvCacheClient` 经 `register_io_buf()` 注册为 RDMA 内存区域，供 NIC 零拷贝直写，再由 GDR 线程按层推入 GPU HBM。
4. **3FS SSD 存储布局（`vnext`）**：
   - 逻辑块按 `KvBlobKey(key, root, depth, etag)` 组织为前缀树；
   - 元数据写入 CR 链 `KvMetaChunk (0x11)`，小块写入 `KvDataChunk (0x10)`，大块（≥ 64KB demo 阈值）经 `10+2` EC 编码分散为 `KvECFragmentChunk (0x13)`（若以单 128-tok block 为对象，`113,920 B` 每分片约 `11,392 B`，总含校验 `136,704 B` `[C]`；生产是否多块聚合打包未开源 `[U]`）。

#### 7.1.1 字节级布局图 A：128-Token Paged Global KV Block（`113,920 B → 114,048 B`） `[A]`

```text
Global KV Block (block_size = 128 tokens, KVSTORE_GRAIN = 128, 跨 4 个源层合计 320 entries)
有效载荷: Main FP4 (320 × 288 B = 92,160 B) + Indexer MXFP4 (320 × 68 B = 21,760 B) = 113,920 B (111.25 KiB)
步长对齐: block_alignment = lcm(kvcache_align_to=128, bytes_per_token=288) = 1,152 B
          ceil(113,920 / 1,152) × 1,152 = 99 × 1,152 = 114,048 B   (尾部 align pad = 128 B, 0.11%)

偏移(B)  0       4,352        22,784  27,136       45,568  49,920       68,352  77,056        113,920 114,048
         +--------+------------+--------+------------+--------+------------+--------+--------------+---+
         | L2 idx |  L2 main   | L8 idx |  L8 main   |L14 idx |  L14 main  |L20 idx |   L20 main   |pad|
         | 4,352B |  18,432 B  | 4,352B |  18,432 B  | 4,352B |  18,432 B  | 8,704B |   36,864 B   |128|
         +--------+------------+--------+------------+--------+------------+--------+--------------+---+
         |<-- ratio=2 (64e) -->|<-- ratio=2 (64e) -->|<-- ratio=2 (64e) -->|<--- ratio=1 (128e) --->|
         |      22,784 B       |      22,784 B       |      22,784 B       |        45,568 B          |
         └─────────────── 32B 对齐校验: 4352%32=0, 18432%32=0, 8704%32=0, 36864%32=0 ─────────────────┘

单层内部字节排布差异（来源: cache_common.py#L95-L120, #L261-L270）:
  • Main KV — V41_FP4_FORMAT (token_interleaved=True, 288 B/entry, 逐 entry 交错紧排):
    ┌───────────────────────────────────────────────────┬────────────────────────────────┐
    │  FP4 E2M1 data: 512 elem × 0.5 B = 256 B          │  E4M3 scale (per-16): 32 B     │  = 288 B/entry
    └───────────────────────────────────────────────────┴────────────────────────────────┘
  • Indexer K — FP4_INDEX_KV_FORMAT (token_interleaved=False, 68 B/entry, block 级先 data 后 scale):
    ┌───────────────────────────────────────────────────┬────────────────────────────────┐
    │  ratio=2 (64e):  data  64 × 64 B = 4,096 B        │  UE8M0 scales: 64 × 4 B = 256B │  = 4,352 B
    │  ratio=1 (128e): data 128 × 64 B = 8,192 B        │  UE8M0 scales: 128× 4 B = 512B │  = 8,704 B
    └───────────────────────────────────────────────────┴────────────────────────────────┘
```

#### 7.1.2 字节级布局图 B：`StateBlock` 双区布局（Stored 134 tok vs Dropped） `[A][C]`

```text
StateBlock (按 state_id 索引, 单序列独占槽位; 示例 backtracking_tokens = 6, 无 EXTRA_STATE)
来源: cache_engine.py#L204-L246, #L293-L319   对齐粒度: lcm(32, swa_size_per_token=528) = 1,056 B

偏移(B)  0                                   1,415,040                              2,830,080       2,937,600  2,937,792
         +--------------------------------------+--------------------------------------+---------------+----+
         |   Stored Region (L0..L19 Enc SWA)    |   Dropped Region (L20..L39 Dec SWA)  | CompressState |pad |
         |   20 层 × 134 tok × 528 B            |   20 层 × 134 tok × 528 B            | L2/L8/L14 FP32|192B|
         |   = 1,415,040 B (1.349 MiB)          |   = 1,415,040 B (1.349 MiB)          | = 107,520 B   |    |
         +--------------------------------------+--------------------------------------+---------------+----+
         |<-------- state_size_to_disk -------->|<----------- _state_res (绝不写回 3FS / DRAM 池) ---------->|
         |   按长度截断零拷贝落 DRAM 10% SWA 池  |       仅 PE→CE 迁移时随 total_bytes_inference 一并传输       |

单层 SWA 槽位内部 (70,752 B = 134 × 528 B, 70,752 % 32 == 0, V41_FORMAT token_interleaved=True):
  ┌──────────────┬──────────────┬───┬──────────────┬──────────────┐
  │ tok 0 (528B) │ tok 1 (528B) │...│ tok 127 (win)│ tok 128..133 │  <- 128 window + 6 backtracking
  └──────────────┴──────────────┴───┴──────────────┴──────────────┘
  每 tok (528 B) = [ FP8 E4M3 data: 512 B | UE8M0 scale (per-32): 16 B ]

CompressState 内部 (ratio=2, num_state_token = ratio + backtracking - 1 = 7, FP32 = 4 B):
  每个源层 (L2 / L8 / L14): ca_state [7 × 2 × 512 × 4 = 28,672 B] + ica_state [7 × 2 × 128 × 4 = 7,168 B]
                           = 35,840 B/层   × 3 层 = 107,520 B (105 KiB)
```

#### 7.1.3 字节级布局图 C：`3FS vnext` Chunk Key `0x10..0x13` 与 `ChunkEngine` 存储布局 `[A][D][U]`

```text
1) KvCacheClient 物理 Key 与 ChunkId 编码（3FS/vnext, 隔离 BlobKV 0x00..0x03） [A]
   physicalKey = <table> + ':' + <logicalKey>          (KvCacheKey.h#L101)
   ChunkId     = [ prefix: 1 B | key_bytes: N B ]      (KvCacheKey.h#L123, KvCacheBlobMeta.h#L46-L50)
   ┌──────────┬──────────────────────────────────────────────────────────────────────────┐
   │ 1B Pref. │ 用途与写入策略                                                             │
   ├──────────┼──────────────────────────────────────────────────────────────────────────┤
   │  0x10    │ KvDataChunk       — 小对象 (< direct_write_ec_threshold, demo 64KB), CR 链│
   │  0x11    │ KvMetaChunk       — 必存元数据 (length/checksum/storageType/root/depth/    │
   │          │                     parentKey/parentEtag/userAttrs/ec_groups[]) + 非序列化 │
   │          │                     (etag, createTime, accessTimestamp, accessCount)       │
   │  0x12    │ KvGcChunk         — EC 切换/清理期间的 GC 跟踪记录 (KvCacheGcInfo)          │
   │  0x13    │ KvECFragmentChunk — 大对象 10+2 EC 分片 (ISA-L 编码, ReadQuorum 11 选 10)  │
   └──────────┴──────────────────────────────────────────────────────────────────────────┘
   * [C] 若单 128-tok block 独立成对象: 113,920 B / 10 = 11,392 B/shard (12 shard = 136,704 B)
   * [U] 生产是否多 block 聚合打包、以及 kvcache-store 内部哈希表/盐值/限流协议均未开源

2) ChunkEngine 单机盘内布局与 RocksDB MetaStore（Rust + io_uring + O_DIRECT） [A]
   Node (10–20 × 30 TB SSD)
    └─ Disk (30 TB) ─ 256 Files / chunk_size (11 种标准尺寸, 如 64KB / 512KB / 4MB)
        └─ File (例: 512KB 档 ≈ 120 GB, ~960 Groups)
            └─ Group (256 Chunks: 16MB / 128MB / 1GB)
                └─ Allocation Bitmap: [ u64 | u64 | u64 | u64 ] (256-bit, __builtin_ctz 分配)

   RocksDB MetaStore 三大映射 (WriteBatch 原子提交: 先写新物理位 → 再提交 MetaStore):
   ┌──────────────────────────┬──────────────────────────────────────────────────────────┐
   │ Key -> Value             │ 作用                                                      │
   ├──────────────────────────┼──────────────────────────────────────────────────────────┤
   │ chunk_id  -> chunk_meta  │ location/length/hash/version (derse 序列化)               │
   │ group_id  -> group_state │ 组内 chunk 分配位图 (RocksDB MergeOp 原子更新)             │
   │ chunk_pos -> chunk_id    │ 反向索引, 供 compact_thread 搬迁回收整个 group             │
   └──────────────────────────┴──────────────────────────────────────────────────────────┘
   无锁并发: MetaCache (chunk_id -> Arc<Chunk>) 保证读 I/O 期间底层 extent 不被覆盖/回收
   * [D]/[U] 线上 table_configs / gc_rules 实参及 SWA 10% DRAM 目录淘汰数据结构未开源
```

### 7.2 特别专题：未完全开源的生产级分布式 KV Cache 管理系统还原

`inference_deployment_qa.md#L21` 明确指出：“KV cache 管理与负载均衡组件与内部基础设施紧耦合，因此该部分代码**尚未完全开源**。”基于技术报告 §3.2、`inference_deployment_qa.md` 及 `3FS/vnext` 开源代码，我们可以高保真还原其架构轮廓，同时**严守证据边界，绝不伪造任何未开源的类名、函数签名或伪代码**。

#### 完整端到端时序还原 `[B][D]`

1. **版本兼容性校验**：以三元组 `(deployment configuration, model weights, user group)` 唯一标识缓存命名空间；权重、块字节布局、分词器或影响 KV 数值的框架变更都会直接使旧缓存失效（生产从不做在线格式迁移）。
2. **Entrypoint `CHECK` 阶段（同步、关键路径）**：调用本地 `kvcache-store`（CHECK 角色）对 prompt 前缀块做链式哈希元数据查询（不读 data chunk，上限 `L - 134`）；同时查 Entrypoint 分片内存目录确认 SWA KV 位置，按需将命中长度回退 128 tokens。
3. **异步 Fetch 进程**：独立进程通过 `libhf3fs_kvcache.so` 从 3FS 拉取命中 Global KV 写入 Host 共享内存（若 SWA 在远端机器，则通过 400G VLAN 拉取）；这一步与引擎正在执行的其他 batch 计算重叠。
4. **引擎内 GDR Swap-in 线程**：当请求进入 Prefill 计算时，使用 **RDMA NIC 做 GDR** 将 Host 共享内存中的细粒度块逐层 H2D 换入 GPU HBM，**不占用任何 SM**，且与前向计算重叠。
5. **Prefill 与 Decode 异步写回**：Prefill 末尾（仅最后一个 chunk，预留 1 token 向下对齐 128）记录 SWA 落盘点；Decode 每跨过 128 边界将当前窗口拷入设备端 Replica 区（最多超调 5 tokens，被 6 个额外 ring 槽吸收），请求结束时取最近一次完整拷贝存回 Host DRAM。Global KV 则在 Prefill/Decode 后异步 write-back 至 3FS。

#### 开源 vs 未开源严格边界矩阵（必读）

| 系统组件 / 机制 | 证据等级 | 真实开源位置 / 依据来源 | 已知信息与未验证边界说明 |
| :--- | :---: | :--- | :--- |
| **KV 量化格式与单 token 布局**（`288B` / `68B` / `528B`） | **`[A]`** | `DeepInfer/.../cache_common.py#L95-L120` | 完整开源，代码与报告逐字节一致 |
| **单机 HBM Block 分配、引用计数、Buddy/FIFO、COW** | **`[A]`** | `DeepInfer/csrc/engine/block_{allocator,manager}.*` | 完整开源 |
| **`StateBlock` 双区布局与 TileLang Ring 重排** | **`[A]`** | `DeepInfer/.../cache_engine.py`, `state_cache.py` | 完整开源 |
| **Ascend 1G 大页 / CUDA `cuMemAlloc` / Host THP + Pin** | **`[A]`** | `DeepInfer/csrc/{asc,cuda}_utils.cpp`, `shared_memory.py`, `platform.py` | 完整开源（注意开源仓库中 `shared_memory.py` 仅挂接多模态池，KV 异步 shm 是否复用同款封装为 `[U]`） |
| **3FS `vnext` KV Chunk API、`ReadQuorum`、EC、GC Worker** | **`[A]`** | `3FS/src/client/kvcache/*`, `src/gc_worker/*`, `chunk_engine/*` | 完整开源（含 `KvBlobKey`、`TableRule`、`RootRule`、`PriorityCalculator`） |
| **`kvcache-store` 整体架构与 CHECK / 异步 Fetch 角色** | **`[B]`** | `inference_deployment_qa.md#L165-L202` | 官方明确说明架构与职责；**源码未开源** |
| **GDR Swap-in 线程（RDMA NIC 经 PCIe 零 SM H2D）** | **`[B]`** | `inference_deployment_qa.md#L191` | 官方确认实现思路与动因；**线程调度与 QP/MR 管理源码未开源** |
| **Entrypoint 内存目录与 SWA 10% DRAM 池 + 400G VLAN** | **`[B]`** | Tech Report §3.2.1; `inference_deployment_qa.md#L223-L231` | 官方说明分片内存目录、1,415,040 B 单副本存储与跨机拉取；**目录协议与淘汰器源码未开源** |
| **Decode 128 边界 Replica 拷贝与 Write-Back 容错** | **`[B]`** | `inference_deployment_qa.md#L193-L195, L219` | 官方说明策略（写失败不报引擎、读路径强校验）；**部分引擎胶水逻辑未开源** |
| **版本兼容性三元组 `(deploy cfg, weights, user group)`** | **`[B]`** | `inference_deployment_qa.md#L199-L201` | 官方明确；**哈希算法细节（SHA256/XXH3 等）与盐值构造为 `[U]`** |
| **生产 `ec_read_extra_fragments = 1` 映射“11 选 10”** | **`[D]`** | 交叉比对 `KvCacheRead.cc#L752` 与 QA `#L113` | 逻辑高度一致，但生产实际运行配置 TOML 未公开 |
| **KV Cache 在 3FS 中按单 block 还是多 block 打包** | **`[U]`** | 公开材料均未披露 | 无法验证（单 128-tok block 已达 `111.25 KiB > 64 KiB`，但也可能聚合为更大对象以摊薄 `MetaChunk` 开销） |
| **线上 `kvcache-store` 内部哈希表、一致性协议与限流器** | **`[U]`** | 明确未开源（QA `#L21`） | 绝不编造内部类名或实现代码 |
| **SWA DRAM 池内部淘汰算法（纯 TTL / LRU / 二次机会）** | **`[U]`** | 报告仅提“分钟级 TTL 立即回收” | 具体驱逐数据结构与水位阈值无法验证 |
| **线上 `table_configs` 的 `gc_rules` / `priority_calc_rules` 实参** | **`[U]`** | `GcWorkerConfig.h` 开源了能力，未公开线上 TOML | 仅知 TTL 经验值（Agent 3d / Chatbot 7d） |

---

## 8. 性能数据与瓶颈分析

### 8.1 官方公开性能与容量数据总表

| 指标 | 实测 / 配置数值 | 适用范围与模型口径 | 证据 / 来源 |
| :--- | :--- | :--- | :--- |
| **单集群日吞吐** | **155 trillion tok/day** | DeepSeek-V4.1-Flash 线上集群 | `[B]` QA `#L17` |
| **3FS 存储集群规模** | **~300 节点 / ~100 PiB 逻辑容量** | 专用 KV Cache 3FS 集群 | `[B]` `3FS/README.md#L58`, QA `#L187` |
| **聚合读带宽** | 均值 **6.3 TiB/s**，峰值 **10.8 TiB/s** | 300 节点生产混部（含 V4-Flash / V4-Pro） | `[B]` `3FS/README.md#L58` |
| **聚合写带宽** | 均值 **530 GiB/s**，峰值 **858 GiB/s** | 同上（单日统计） | `[B]` `3FS/README.md#L58` |
| **单请求读延迟中位数** | **14.7 ms** | 同上 | `[B]` `3FS/README.md#L58` |
| **线上 KV 命中率** | **~95.0%**（V4-Flash）/ **97.6%**（V4-Pro） | 一周观测（注：非单独 V4.1-Flash 数据） | `[B]` `3FS/README.md#L58` |
| **观测 TTL 下界 / 目标** | API **≥2.7d**、Chatbot **≥7.7d**；目标 Agent **3d** / Chatbot **7d** | 3FS README 实测 vs V4.1 QA 配置 | `[B]` `3FS/README.md#L58`, QA `#L187` |
| **Chatbot 短 TTL 损失** | TTL 降到 ~3d 会损失 **0.5%–1%** 命中率 | Chatbot 长尾热点明显重于 Agent | `[B]` QA `#L187` |
| **推荐单台存储机规格** | **20 × 30.73 TB SSD**，≥ **40 GB/s** 读、≥ **5 GB/s** 写 | V4.1 推荐规格，覆盖 24h 数据 | `[B]` QA `#L101` |
| **存储/GPU 逻辑配比** | **~14.4 TB 逻辑容量 / GPU** | 线上实践（物理裸容量更高） | `[B]` QA `#L105` |
| **跨 DC P/D 带宽预算** | **~400 Gbps / 8 GPUs** | 相邻机房部署参考 | `[B]` QA `#L97` |

### 8.2 七大系统瓶颈与工程权衡

1. **细粒度 H2D 拷贝的 CUDA Copy Engine 瓶颈 `[B]`**：Paged KV 块体积小且分散（单块 `~111 KiB`），CUDA copy engine 发射开销大、带宽吃不满；V4.1 改用 **RDMA NIC 做 GDR**，无需消耗 SM 即可打满 PCIe 带宽。
2. **`CHECK` 前缀查询处于关键路径 `[B]`**：必须先确定命中长度才能路由至合适负载tier的 Prefill 引擎，因此元数据 `CHECK` 延迟无法被计算隐藏，高度依赖 `KvMetaChunk` 的纯元数据快速路径与低延迟 RDMA 网络。
3. **SSD 写寿命 vs CXL L2 缓存的经济学权衡 `[B]`**：官方明确评估过 CXL L2 缓存（[`inference_deployment_qa.md#L203-L207`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L203-L207)）：由于 V4.1 KV 足够小且读操作已被排队/计算充分掩盖，CXL 对 TTFT 提升有限且 DRAM 成本远高于 SSD；唯一潜在价值在于吸收单次写/热数据以减少 SSD 擦写，但目前生产**未采用**。
4. **EC 恢复与同步期 GC 扫描争用 `[A]`**：`gc_worker_main` 大规模 `listBlobs` 与正在进行副本恢复（`SYNCING`）的盘竞争 SSD IOPS，为此 3FS 提供 `skip_list_on_syncing_disk` 与 `abort_on_merge_failure` 保护读延迟。
5. **10+2 EC 读取尾延迟与放大 `[A][B]`**：每次读并发向 11 个节点发请求以容忍单节点抖动（仅 `10%` 额外读放大换取尾延迟削峰），配合 `ReadQuorum` 提前结束慢请求重试。
6. **跨机 SWA 拉取与 Decode 优雅缩容迁移 `[B]`**：虽然 SWA 仅 `1.349 MiB/seq`，但跨机高并发拉取依赖 `400G VLAN`；大 EP Decode 实例收到停机信号后有 **1 分钟宽限期**，需将未完成请求连同 KV Cache 一次性迁移给其他 CE，否则长尾请求会拖住整组 64–128 张卡。
7. **SWA Bounded Replay 的精度鲁棒性边界 `[B]`**：技术报告 Conclusion（p.24）坦诚指出，CSA2 稀疏选择误差与 SWA Bounded Replay 的近似状态重建，在未覆盖的极端边界输入下仍可能引发能力退化，需持续通过长上下文检索与缓存恢复边界压测监控。

---

## 9. 关键结论与模块关系

1. **算法-系统联合设计的终极范例**：Global KV **`890 B/tok`**（4× vs V4-Flash / 437× vs V1）来自 **CSA2 跨层共享（`2.5 entry/tok`）+ FP4 量化（`356 B/entry`）**；持久化 **`1/8`** 缩减则来自再叠加 **SWA Bounded Replay** 将 SWA KV 彻底逐出 SSD。
2. **两级存储生命周期完美匹配访问规律**：长尾 Global KV 落入低成本、高耐久、强一致的 **3FS `vnext`（10+2 EC + Chunk API + `gc_worker`）**，算存彻底解耦；短寿命 SWA KV 留在 **本机 10% Host DRAM 池 + 400G VLAN**，缺失时用恒定 `128 tok` 重算优雅兜底。
3. **跨模块依赖关系**：
   - 上游依赖 [01_DeepSeek模型架构.md](./01_DeepSeek模型架构.md) 与 [02_CED与Attention.md](./02_CED与Attention.md) 的 CED、CSA2（Full/Reindex/Reuse）与 FP4 量化定义；
   - 算子层对接 [06_FlashMLA源码.md](./06_FlashMLA源码.md)（读取 FP4 KV 并反量化做稀疏注意力）、[07_DeepGEMM源码.md](./07_DeepGEMM源码.md)（Indexer Consume `FP4_INDEX_KV_FORMAT`）与 [09_TileLang与TileKernels.md](./09_TileLang与TileKernels.md)（`select_state_slice` / `load_state_to_cache` / `store_kv_cache` / `load_paged_kv_cache`）；
   - 调度层为 Prefill 零亲和配额拉取、Decode 双维均衡与 [05_DSpark推测解码.md](./05_DSpark推测解码.md)（回退窗口 `6` tokens、`get_num_blocks` 计入 `total_inflight_tokens + nextn`）提供统一资源语义。

### 9.2 线上排障与源码精读路线（Playbook）

#### 4 大高频线上排障场景

| 故障场景 | 典型症状 / 报错信号 | 根因排查要点与检查命令/配置 | 源码 / 文档锚点 | 止血与根治动作 | 证据 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **1. Block / StateBlock 碎片与泄漏** | `try_allocate_seq` 持续返回 `false`；`num_free_blocks_` 随时间单调下跌；长序列报 `can never allocate N blocks`；或 `state_id` 先于 KV block 耗尽 | 1. 核对 `BlockManagerMutexAcquire` 异常退出/未配对 `free_blocks_nolock` 导致的 `ref_counts_` 泄漏（注意 `Block 0` 为哨兵不可释放）；<br>2. 对比 `"freelist"` vs `"buddy"` 策略下连续块碎片率；<br>3. 检查 `DEEPINFER_NUM_STATE_SLOTS_RATIO` 是否低于实际并发序列数（含 inflight + waiting） | `block_manager.hpp#L66-L83, #L175-L229`<br>`block_allocator.cpp#L72-L126`<br>`cache_engine.py#L141` | 止血：摘流排空后滚动重启受影响引擎实例；根治：审计 Fork/COW 与抢占回滚路径的 `ref_count` 平衡，按峰值并发上调 `DEEPINFER_NUM_STATE_SLOTS_RATIO`，高碎片场景切换/校验 `BuddyBlockAllocator` | `[A][D]` |
| **2. Prefix Hash 误命中 / 三元组不兼容** | 命中率骤降为 `0%`，或命中后输出乱码/精度显著退化、3FS 读路径触发 ETag / CRC32C 校验失败 | 1. 核对兼容性三元组 `(deployment configuration, model weights, user group)` 是否漏改版本/表名（权重、块布局、tokenizer 或数值行为变更必须隔离命名空间）；<br>2. 确认最大命中上限 `L - 134` 与 SWA `[L1-128, L1]` 检查/回退逻辑未越界；<br>3. 若为 YOCO 截断模式，核对 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` 与 `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS` 在 P/D 两侧一致 | `inference_deployment_qa.md#L199-L201, #L243-L245`<br>`KvCacheRead.cc#L747-L820`<br>`cache_engine.py#L98-L115` | 止血：切换新的命名空间/表前缀或清空不兼容 `root`；根治：在发布流水线将 `(config hash, weights sha, tokenizer/layout version)` 强绑定为缓存键盐值（生产具体哈希实现为 `[U]`），依赖读路径 ETag/CRC32C 严格拒收坏块 | `[A][B][U]` |
| **3. Host THP / Ascend 1G 大页分配失败** | 启动报 `aclrtMalloc: failed`（`ACL_MEM_MALLOC_HUGE1G_ONLY`）、`NPU IPC export requires a 2MB-aligned address`，或 Host shm 初始化后 GDR H2D 带宽/延迟劣化 | 1. **Ascend**：检查主机预留 1G 大页数量与连续性（`alloc_tensor(size, is_kvcache=true)` 强制 1G 大页且无回退），校验 IPC 导出地址 `ptr % (2*1024*1024) == 0`；<br>2. **Host DRAM**：检查 `/sys/kernel/mm/transparent_hugepage/enabled` 与 `shmem_huge_force` 对应 `_MADV_COLLAPSE`（syscall `25`）是否因内存碎片静默失败回退 4K 页；<br>3. **CUDA**：确认 `cuMemAlloc` 仅按 `4096 B` 对齐（忽略 `is_kvcache`），避免按 NPU 1G 策略误调 | `asc_utils.cpp#L57-L60, #L83-L103`<br>`cuda_utils.cpp#L80-L92`<br>`shared_memory.py#L36-L37, #L108-L115`<br>`platform.py#L71-L75` | 止血：释放碎片内存/重启节点恢复 1G 大页池；或临时关闭 `shmem_huge_force` 验证是否为折叠阻塞；根治：开机预留大页、按 `2 MiB` / `1 GiB` 粒度对齐池容量并监控 `THP` 实际折叠比例与 Pin 内存上限 | `[A][D]` |
| **4. 3FS GC 水位 `0.9` 触发驱逐毛刺** | 读 P99 延迟周期性飙升、命中率突然下跌（如 Chatbot TTL 压至 ~3d 掉 `0.5%–1%`），或盘替换/恢复期业务读毛刺加剧 | 1. 查看存储节点容量使用率是否逼近 `gc_watermark_ratio = 0.9` 及 `gc_evict_size_limit_per_chain`（默认 `100_GB`）是否触发 `gc_delete_boost` 放大删批；<br>2. 检查是否存在 `SYNCING` 盘且 `skip_list_on_syncing_disk = false`（GC `listBlobs` 与恢复 I/O 争用）；<br>3. 核对 `secondary_ts_valid_duration`（防误删刚被 `CHECK` 的热块）、`hotspot_evict_threshold` 与 `abort_on_merge_failure` | `GcWorkerConfig.h#L188-L250`<br>`GcRules.h#L55-L65`<br>`inference_deployment_qa.md#L187` | 止血：热更新 `enable_evict` / 调小 `gc_delete_batch_size` 或在错峰窗口放大 `gc_delete_batch_window`，恢复期开启 `skip_list_on_syncing_disk = true`；根治：按 `32 GPU : 1 存储机`（`14.4 TB 逻辑/GPU`）扩容，并对 Chatbot 与 Agent 分表配额（`TableRule`）与 `RootRule` 隔离热点 | `[A][B]` |

#### 3 阶段源码精读路线

1. **阶段一：字节账本与布局契约（1–2 小时）**
   - [`cache_common.py#L24-L125`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L24-L125) → 掌握 `V41_FORMAT` / `V41_FP4_FORMAT` / `FP4_INDEX_KV_FORMAT` 与 `token_interleaved` 差异；
   - [`cross_layer.py#L12-L93`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/cross_layer.py#L12-L93) → 理解 CSA2 `2.5 entry/tok` 共享拓扑校验；
   - [`cache_engine.py#L160-L437`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L160-L437) → 亲手验算 `113,920 → 114,048 B` 与 `state_size_to_disk = 1,415,040 B`。
2. **阶段二：单机块管理、锁序与异构大页（2–3 小时）**
   - [`block_allocator.cpp#L16-L199`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_allocator.cpp#L16-L199) + [`block_manager.hpp#L29-L229`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_manager.hpp#L29-L229) → 追通倒序批量释放与双管理器加锁顺序；
   - [`scheduler.hpp#L419-L484`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L419-L484) → 看懂 `prefix_caching_hit` 与 tail block COW；
   - [`asc_utils.cpp#L83-L103`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/asc_utils.cpp#L83-L103) / [`cuda_utils.cpp#L80-L92`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/cuda_utils.cpp#L80-L92) / [`shared_memory.py#L60-L117`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/shared_memory.py#L60-L117) → 对比三套内存分配路径。
3. **阶段三：3FS `vnext` 分布式存储与 GC（3–4 小时）**
   - [`KvCacheKey.h#L51-L129`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/KvCacheKey.h#L51-L129) + [`KvCacheBlobMeta.h#L46-L260`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/KvCacheBlobMeta.h#L46-L260) → 理解 `0x10..0x13` 键空间与树形元数据；
   - [`KvCacheRead.cc#L715-L820`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/KvCacheRead.cc#L715-L820) → 跟踪 `ReadQuorum` 与 ISA-L 解码削尾延迟；
   - [`chunk_engine/README.md#L20-L81`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/storage/chunk_engine/README.md#L20-L81) + [`GcWorkerConfig.h#L167-L313`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/gc_worker/service/GcWorkerConfig.h#L167-L313) + [`GcRules.h#L37-L190`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/gc_worker/service/GcRules.h#L37-L190) → 收束存储引擎原子性与集群级淘汰控制面。

---

## 10. 参考文献与跨章索引

### 一手文献与开源仓库
1. DeepSeek-AI, *DeepSeek-V4.1-Flash Technical Report*（[`sources/DeepSeek_V41_Tech_Report.txt`](../sources/DeepSeek_V41_Tech_Report.txt)）：Abstract (p.1–2)、§2.4.4 FP4 Main KV Cache (p.14)、§3.2.1 Persistent KV Cache Management (p.19)、§3.2.2 SWA Bounded Replay (p.20)、Conclusion (p.24)。
2. DeepInfer 官方部署 Q&A：[`doc/inference_deployment_qa.md`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md)（commit `cdd32f0ce5827ccdb817745d961d27c5353ec61e`）。
3. 3FS (`vnext`) 仓库与文档：[`README.md`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/README.md)、[`src/client/kvcache/lib/README.md`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/lib/README.md)、[`src/storage/chunk_engine/README.md`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/storage/chunk_engine/README.md)、`docs/3fs_paper.pdf`（commit `1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03`）。
4. HuggingFace 模型配置：[`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json)（commit `314113f8a7dadb388215396ba5fbee2c610a04d6`）。

### 跨章索引
- [第 01 章：DeepSeek 模型架构总览](./01_DeepSeek模型架构.md) —— 全局参数账本与 `890 B/tok` 概要
- [第 02 章：CED 与 Attention](./02_CED与Attention.md) —— CSA2 共享拓扑、FP4 主 KV 量化理论与 SWA Bounded Replay
- [第 05 章：DSpark 推测解码](./05_DSpark推测解码.md) —— `backtracking_tokens` 与 KV 预留边界的交互
- [第 06 章：FlashMLA 源码](./06_FlashMLA源码.md) —— 分页 FP4 KV 的反量化与稀疏注意力访存
- [第 09 章：TileLang 与 TileKernels](./09_TileLang与TileKernels.md) —— `state_cache`、`store_kv_cache` 与 `load_paged_kv_cache` 算子实现
- [第 10 章：DeepSelect 源码](./10_DeepSelect源码.md) —— Top-K 索引选择与 Indexer K 缓存协作
