# 附录：AI Infra 工程实战手册——源码精读路线、全量环境变量与 18 道硬核推演题

> **所属教材**：《DeepSeek-V4.1-Flash 架构与底层推理系统源码导读教材》（v5.0 收官附录）  
> **阅读定位**：面向一线 **AI Infra / 推理引擎调度 / GPU Kernel / 分布式通信与存储 / 训练与后训练工程师** 的可落地实战手册、检查表与自测推演题库  
> **证据分级约定**：`[A]` 官方源码/配置直接证实（附锁定 Commit SHA 永久链接与精确行号） · `[B]` 官方技术报告/模型卡/README 原文 · `[C]` 第三方实测或社区公开资料 · `[D]` 基于一手参数与硬件模型的解析推导/工程估算 · `[U]` 当前公开资料无法验证（绝不编造）。  
> **版本基线**：全部永久链接严格锁定于 `sources/commits.json`（21 仓核心锚点：`DeepInfer@cdd32f0c`、`FlashMLA@98cea922`、`DeepGEMM@09e7d8e7`、`DeepEP@009ee50a`、`DeepEP-Ascend@f5ea3045`、`DeepSelect@e90f1130`、`TileKernels@370fc7fc`、`tilelang@66134e0e`、`DeepJIT@735b46b4`、`EPLB@d52c72d5`、`LPLB@0490f794`、`3FS@1ef19c8e` (`vnext`)、`deepseek-recipe@935817c6`、`DualPipe@030ce432`、`smallpond@52ecc5e4`、`HF:DeepSeek-V4.1-Flash@314113f8`）`[A]`。

---

## 1. 本章定位、使用说明与全局导航

### 1.1 本附录定位与四种使用姿势

前 20 章（[00](./00_总览与技术地图.md)–[19](./19_训练架构与异步后训练基础设施.md)）系统拆解了 DeepSeek-V4.1-Flash 从模型数学恒等式、PTX / RDMA / 3FS 存储到协议层、多模态零拷贝、约束解码与异步后训练的全栈设计；本附录将其浓缩为**可直接带入工位与评审会**的工程作战包：

1. **新人入职 / 源码突击**：按 §2 的 **7 天冲刺 + 30 天深入 Checklist** 切入本角色最核心的代码路径，避免迷失在 21 个仓库与数十万行源码中。
2. **线上调优 / 故障排查**：在 §3 **全量 62 个 `DEEPINFER_*` 环境变量全景速查表**中一键查清默认值、类型、生效边界与硬约束（含 0 遗漏校验与 5 处 `BATCH_INVARIANT` 生效点）。
3. **架构评审 / 面试自测**：用 §4 **18 道硬核 AI Infra 推演题**（从 `890 B/tok` 块对齐、SM100 vs 950DT Ridge Point 一路推到 `ImageTokenSpec` 零拷贝、`Sinkhorn-Balanced`、`DualPipeV`、`1–100` 指数惩罚与异步 RL 批不变性）检验是否真正吃透“数字背后的源码根因”。
4. **上线前红线门禁**：发布前逐条核对 §3.1 生产硬约束与 §5 上线检查表，重点拦截 `ZERO_OVERHEAD_SCHEDULING` 默认关闭、`KEEP_TOKENS` 越界、`MTP_VARLEN` 破坏确定性采样与 `XGrammar` 无界缓存 DoS 等高发事故。

### 1.2 全角色学习路径总图（Mermaid）

```mermaid
flowchart TB
    START["第 00 章<br/>总览与参数账本"]:::key --> MODEL["模型底座速通 · 01–05<br/>CED / CSA2 · MoE · Engram / mHC · DSpark"]:::model

    subgraph RA["A · 推理引擎与调度"]
        direction TB
        A1["7 天<br/>llm_engine.py · scheduler.hpp · zos.cpp"] --> A2["7 天<br/>三段 CUDA Graph · block_manager.hpp"] --> A3["30 天<br/>prepare_sample.cpp · mtp_varlen.hpp · yoco.py"]
    end

    subgraph RB["B · GPU Kernel 与 PTX"]
        direction TB
        B1["7 天<br/>FlashMLA head64 · dequant_utils.cuh"] --> B2["7 天<br/>DeepGEMM Mega-MoE · tcgen05.cuh"] --> B3["30 天<br/>DeepSelect · TileKernels · DeepJIT"]
    end

    subgraph RC["C · 分布式通信与存储"]
        direction TB
        C1["7 天<br/>DeepEP V2.6 dispatch / combine"] --> C2["7 天<br/>engram_fetch.cuh · EPLB / LPLB"] --> C3["30 天<br/>deep_cluster · 3FS ChunkEngine"]
    end

    MODEL --> RA
    MODEL --> RB
    MODEL --> RC
    RA --> ENV["§3 · 62 个 DEEPINFER_* 环境变量"]
    RB --> ENV
    RC --> ENV
    ENV --> QUIZ["§4 · 18 道 AI Infra 推演题"] --> CAP["全栈打通<br/>15–17 收口 · 18 协议多模态 · 19 训练与异步 RL"]:::key

    classDef model fill:#3b82f622,stroke:#3b82f6
    classDef key fill:#ef444422,stroke:#ef4444,stroke-width:2px
```

### 1.3 全书 00–19 章跨章速查索引

| 篇目 | 章节链接 | 核心工程主题 | 对应角色重点 |
| :--- | :--- | :--- | :---: |
| **总纲** | [00_总览与技术地图.md](./00_总览与技术地图.md) · [00B_全栈因果地图与单请求解剖标本.md](./00B_全栈因果地图与单请求解剖标本.md) | 整体拓扑、551.88B 参数账本、10 条因果链、128K 标本与 10 条 ADR | 全员必读 |
| **架构篇** | [01_DeepSeek模型架构.md](./01_DeepSeek模型架构.md) · [02_CED与Attention.md](./02_CED与Attention.md) | 40 层 CED、CSA2 压缩、SWA Bounded Replay、Two-Level Indexer | A / B / C |
| **架构篇** | [03_MoE与专家路由.md](./03_MoE与专家路由.md) · [04_Engram与mHC.md](./04_Engram与mHC.md) · [05_DSpark推测解码.md](./05_DSpark推测解码.md) | `384+1` Top-6、Engram 48 素数、Single-Pass mHC、DSpark 3L `block_size=5` | A / B / C |
| **算子篇** | [06_FlashMLA源码.md](./06_FlashMLA源码.md) · [07_DeepGEMM源码.md](./07_DeepGEMM源码.md) | SM100 FP8/FP4 解量化、TMEM `512` 列、Mega-MoE、`tcgen05` PTX | **角色 B** |
| **算子篇** | [08_DeepEP源码.md](./08_DeepEP源码.md) · [09_TileLang与TileKernels.md](./09_TileLang与TileKernels.md) · [10_DeepSelect源码.md](./10_DeepSelect源码.md) | NCCL GIN `GDAKI`、Hybrid Dispatch、TileLang 双端算子、DeepSelect Top-K | **角色 B / C** |
| **系统篇** | [11_DeepInfer推理引擎.md](./11_DeepInfer推理引擎.md) · [12_KVCache与存储系统.md](./12_KVCache与存储系统.md) | ZOS、三段 CUDA Graph、块分配器、`890 B/tok`、3FS `vnext` `10+2` EC | **角色 A / C** |
| **系统篇** | [13_GPU硬件执行原理.md](./13_GPU硬件执行原理.md) · [14_分布式推理与通信.md](./14_分布式推理与通信.md) | Blackwell SM100 执行模型、EP64/TP64 通信比、双栈对照、DualPipe/smallpond | **角色 B / C** |
| **收口篇** | [15_性能分析与Benchmark.md](./15_性能分析与Benchmark.md) · [16_技术演进与横向比较.md](./16_技术演进与横向比较.md) · [17_源码索引与参考资料.md](./17_源码索引与参考资料.md) | SM100 vs 950DT Roofline、`P:D` 配比、V3→V4.1 演进、21 仓总索引 | 全员必读 |
| **协议与训练** | [18_协议层多模态与约束解码全链路.md](./18_协议层多模态与约束解码全链路.md) · [19_训练架构与异步后训练基础设施.md](./19_训练架构与异步后训练基础设施.md) | `deepseek-recipe`、8 GiB 共享池、XGrammar、三优化器、DSec、1–100 控长、OPD | 全员进阶 |

---

## 2. 三大角色源码精读路线图（7 天冲刺 + 30 天深入 Checklist）

> **说明**：下方所有源码链接均基于 `sources/commits.json` 锁定的精确 40 位 Commit SHA，且 `#Lstart-Lend` 行号已对照本地仓库实测核验 `[A]`。

### 2.1 角色 A：推理引擎与调度工程师

**核心能力目标**：能独立定位 Prefill/Decode 调度卡顿、修改 CUDA Graph 捕获拓扑、推导 ZOS 双缓冲流水线竞态、审查 YoCo 截断边界与 MTP 确定性互斥。

#### 7 天冲刺 Checklist（建立主干控制流直觉）

- [ ] **Day 1**：精读 [./00_总览与技术地图.md](./00_总览与技术地图.md) 与 [./11_DeepInfer推理引擎.md](./11_DeepInfer推理引擎.md) §1–§3，画出 `LLMEngine.step()` 到 Worker Replay 的时序图。
- [ ] **Day 2**：追踪主引擎循环：[llm_engine.py#L131-L160](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L131-L160)、[llm_engine.py#L889-L1005](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L889-L1005)（`step()` 与 `_execute_model_async_step()`）。
- [ ] **Day 3**：精读 C++ 核心调度器：[scheduler.hpp#L44-L85](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L44-L85)、[scheduler.hpp#L316-L396](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L316-L396)（ALL/ANY 集体 prefill 决策）与 `_append_slot` [scheduler.hpp#L863-L920](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L863-L920)。
- [ ] **Day 4**：对照开关 `DEEPINFER_ZERO_OVERHEAD_SCHEDULING`，精读 [zos.cpp#L200-L307](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/zos.cpp#L200-L307)，弄清为何 CPU 必须提前为 `num_cached_tokens + total_inflight_tokens + nextn + 1` 预留槽位。
- [ ] **Day 5**：精读三段式共享显存池 CUDA Graph 捕获与重放：[worker/base.py#L298-L315](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/base.py#L298-L315)、[cuda_graph_runner.py#L75-L169](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cuda_graph_runner.py#L75-L169)、[model_runner.py#L551-L603](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L551-L603)。
- [ ] **Day 6**：核对采样输入与 `slot 0 dummy` 不变量：[prepare_sample.cpp#L1-L60](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/prepare_sample.cpp#L1-L60) 与 [model_runner.py#L397-L410](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L397-L410)。
- [ ] **Day 7**：完成 §4 推演题 **Q2、Q5、Q10**，并对照 [./12_KVCache与存储系统.md](./12_KVCache与存储系统.md) 手算一次 128-tok block 对齐。

#### 30 天深入 Checklist（吃透边界条件、竞态与变长投机）

- [ ] **Week 2 — 块管理与碎片治理**：精读 [block_manager.hpp#L16-L90](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_manager.hpp#L16-L90)，对比 `freelist` 与 `buddy` 分配器（`DEEPINFER_KV_BLOCK_ALLOCATOR`），并理解为何 `num_free_blocks_ = _num_blocks - 1`（预留 block 0 给 placeholder）。
- [ ] **Week 2 — 结构化输出与事件同步竞态**：精读 [target_sampling_cuda_graph_runner.py#L50-L138](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/target_sampling_cuda_graph_runner.py#L50-L138)，解释 `self.replay_done.record()` 为何必须在 `with torch.cuda.graph(...)` 之外执行。
- [ ] **Week 3 — DSpark 草稿图与动态验证**：精读 [dflash_cuda_graph_runner.py#L45-L99](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/dflash_cuda_graph_runner.py#L45-L99) 与 [mtp_varlen.hpp#L24-L220](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L24-L220)（`SamplerRuntimeEstimator`、`ForwardRuntimeEstimator` 中位数跟踪与 `MTPVarlen::schedule`），对应 [./05_DSpark推测解码.md](./05_DSpark推测解码.md)。
- [ ] **Week 3 — YoCo 截断与 Bounded Replay**：精读 [input_metadata/yoco.py#L70-L160](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/input_metadata/yoco.py#L70-L160) 与 [v4_modules/yoco.py#L14-L80](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L14-L80)，对应 [./02_CED与Attention.md](./02_CED与Attention.md)。
- [ ] **Week 4 — 全链路确定性与回归门禁**：逐一审阅 `DEEPINFER_BATCH_INVARIANT` 的 5 处生效代码（见 §3.1），理解为何 `DEEPINFER_BATCH_INVARIANT=1` 必须配 `DEEPINFER_ENABLE_MTP_VARLEN=0`。

#### 角色 A 源码锚点速查表

| 核心文件 | 对应章节 | 锁定 Commit 永久链接 | 核心关注点 |
| :--- | :--- | :--- | :--- |
| `llm_engine.py` | [./11_DeepInfer推理引擎.md](./11_DeepInfer推理引擎.md) | [llm_engine.py#L889-L1005](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L889-L1005) | 主循环、`step()`、ZOS 异步步 |
| `scheduler.hpp` | [./11_DeepInfer推理引擎.md](./11_DeepInfer推理引擎.md) | [scheduler.hpp#L316-L396](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L316-L396) | ALL/ANY 集体 prefill 调度 |
| `zos.cpp` | [./11_DeepInfer推理引擎.md](./11_DeepInfer推理引擎.md) | [zos.cpp#L200-L307](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/zos.cpp#L200-L307) | 无同步元数据预留与采样更新 |
| `prepare_sample.cpp` | [./11_DeepInfer推理引擎.md](./11_DeepInfer推理引擎.md) | [prepare_sample.cpp#L1-L60](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/prepare_sample.cpp#L1-L60) | 采样输入构建与首 token 判别 |
| `mtp_varlen.hpp` | [./05_DSpark推测解码.md](./05_DSpark推测解码.md) | [mtp_varlen.hpp#L137-L220](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L137-L220) | 变长 MTP DP 同步与收益估算 |
| `cuda_graph_runner.py` | [./11_DeepInfer推理引擎.md](./11_DeepInfer推理引擎.md) | [cuda_graph_runner.py#L75-L169](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cuda_graph_runner.py#L75-L169) | 主图显存池创建与复用 |
| `target_sampling_cuda_graph_runner.py` | [./11_DeepInfer推理引擎.md](./11_DeepInfer推理引擎.md) | [target_sampling_cuda_graph_runner.py#L90-L138](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/target_sampling_cuda_graph_runner.py#L90-L138) | `replay_done` 与 `so_mask_buffer` 竞态防线 |
| `dflash_cuda_graph_runner.py` | [./05_DSpark推测解码.md](./05_DSpark推测解码.md) | [dflash_cuda_graph_runner.py#L45-L99](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/dflash_cuda_graph_runner.py#L45-L99) | DSpark 草稿图复用主图显存池 |
| `block_manager.hpp` | [./12_KVCache与存储系统.md](./12_KVCache与存储系统.md) | [block_manager.hpp#L29-L90](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_manager.hpp#L29-L90) | `freelist` / `buddy` 与 block 0 预留 |
| `input_metadata/yoco.py` | [./02_CED与Attention.md](./02_CED与Attention.md) | [input_metadata/yoco.py#L71-L155](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/input_metadata/yoco.py#L71-L155) | `mask`/`compact` 视图与 `clip_prefix` 偏移 |
| `v4_modules/yoco.py` | [./02_CED与Attention.md](./02_CED与Attention.md) | [v4_modules/yoco.py#L14-L80](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L14-L80) | YoCo 消费层判定与共享隐藏态路由 |

---

### 2.2 角色 B：GPU Kernel 与 PTX 工程师

**核心能力目标**：能手算 Blackwell SM100 SMEM Bank Conflict 步长、TMEM 512 列分配、`UTCCP 4×32` 缩放因子布局，读懂 `tcgen05` / `dp4a` 内联 PTX，并理解 TileLang 与 DeepJIT 编译缓存管线。

#### 7 天冲刺 Checklist（抓住 SM100 四大核武器）

- [ ] **Day 1**：精读 [./13_GPU硬件执行原理.md](./13_GPU硬件执行原理.md) 与 [./06_FlashMLA源码.md](./06_FlashMLA源码.md) §4.1–4.3，搞清 SM100 `tcgen05`、TMEM（`512` 列/SM）与 Warp 专职化角色划分。
- [ ] **Day 2**：精读 `FlashMLA` 解码核主干与共享内存计划：[head64/config.h#L54-L165](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L54-L165)、[head64/kernel.cuh#L75-L190](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L75-L190) 及 [head64/kernel.cuh#L725-L744](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L725-L744)。
- [ ] **Day 3**：手推无 Bank Conflict 步长：`576 B`（FP8）与 `288 B`（FP4），精读 [dequant_utils.cuh#L27-L85](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L27-L85)。
- [ ] **Day 4**：精读 `DeepGEMM` PTX 封装：[tcgen05.cuh#L17-L110](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tcgen05.cuh#L17-L110)，对照 [./07_DeepGEMM源码.md](./07_DeepGEMM源码.md) 理解 `cta_group::1/2` 与 `kind::mxf8f6f4.block_scale`。
- [ ] **Day 5**：精读 Mega-MoE 单核融合实现：[sm100_fp8_fp4_mega_moe_inference.cuh#L201-L232](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L201-L232)（`offsetof(SharedStorage, reduction)`）及 `UTCCP` / `L2KBlockDependency` 调用点 [#L980-L1005](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L980-L1005)。
- [ ] **Day 6**：精读 `DeepSelect` 无排序 Top-K 核心技巧：[common_parts.cuh#L360-L372](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L360-L372)、[common_parts.cuh#L455-L475](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L455-L475)、[common_parts.cuh#L938-L948](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L938-L948) 与 `dp4a` nibble [#L1408-L1436](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L1408-L1436)。
- [ ] **Day 7**：完成 §4 推演题 **Q6、Q7、Q9**，能白板写出 `0xF8FCFEFF` 补码点积推导。

#### 30 天深入 Checklist（从手写 PTX 到 DSL 编译与 JIT 缓存）

- [ ] **Week 2 — FlashMLA 双路 GEMM 与 PDL 禁忌**：精读 [head64/kernel.cuh#L400-L565](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L400-L565)，结合 [csrc/api/api.cpp#L1-L14](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/api.cpp#L1-L14) 理解其 SM100 专化策略。
- [ ] **Week 2 — DeepSelect Cluster 协作与 `--ftz=false`**：精读 [v3_cluster/topk_select.cuh#L1-L150](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh#L1-L150) 与 [DeepSelect/setup.py#L150-L165](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py#L150-L165)，对应 [./10_DeepSelect源码.md](./10_DeepSelect源码.md)。
- [ ] **Week 3 — TileKernels 与 TileLang 编译器**：精读 [pre_big_fuse_kernel.py#L1-L82](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_big_fuse_kernel.py#L1-L82)、[sinkhorn_kernel.py#L1-L21](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/sinkhorn_kernel.py#L1-L21) 与 `tilelang` fence 注入 Pass [inject_tcgen05_fence.cc#L1-L120](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/cuda/transform/inject_tcgen05_fence.cc#L1-L120)，对应 [./09_TileLang与TileKernels.md](./09_TileLang与TileKernels.md)。
- [ ] **Week 4 — DeepJIT 运行时编译与磁盘缓存**：精读 [runtime.hpp#L1-L149](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/runtime/runtime.hpp#L1-L149) 与 [disk.hpp#L1-L120](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/cache/disk.hpp#L1-L120)，核对 `DEEPINFER_JIT_CACHE_DIR` 对冷启动时延的影响。

#### 角色 B 源码锚点速查表

| 核心文件 | 对应章节 | 锁定 Commit 永久链接 | 核心关注点 |
| :--- | :--- | :--- | :--- |
| `head64/config.h` | [./06_FlashMLA源码.md](./06_FlashMLA源码.md) | [config.h#L54-L165](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L54-L165) | `576/288 B` 步长、TMEM 切分、SMEM union |
| `head64/kernel.cuh` | [./06_FlashMLA源码.md](./06_FlashMLA源码.md) | [kernel.cuh#L75-L190](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L75-L190) | TMEM `allocate(512)` 与 `__ldg` |
| `dequant_utils.cuh` | [./06_FlashMLA源码.md](./06_FlashMLA源码.md) | [dequant_utils.cuh#L27-L85](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L27-L85) | FP8/FP4 反量化 Bank 映射 |
| `sm100_fp8_fp4_mega_moe_inference.cuh` | [./07_DeepGEMM源码.md](./07_DeepGEMM源码.md) | [mega_moe#L201-L232](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L201-L232) | `offsetof(SharedStorage, reduction)` 与流水 |
| `tcgen05.cuh` | [./07_DeepGEMM源码.md](./07_DeepGEMM源码.md) | [tcgen05.cuh#L51-L105](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tcgen05.cuh#L51-L105) | `mxf8f6f4.block_scale` PTX 封装 |
| `common_parts.cuh` | [./10_DeepSelect源码.md](./10_DeepSelect源码.md) | [common_parts.cuh#L1408-L1436](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L1408-L1436) | `dp4a.s32.s32` nibble `hit_mask` |
| `v3_cluster/topk_select.cuh` | [./10_DeepSelect源码.md](./10_DeepSelect源码.md) | [topk_select.cuh#L1-L150](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh#L1-L150) | Cluster DSMEM 协作 Top-K |
| `pre_big_fuse_kernel.py` | [./09_TileLang与TileKernels.md](./09_TileLang与TileKernels.md) | [pre_big_fuse_kernel.py#L1-L82](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_big_fuse_kernel.py#L1-L82) | TileLang 版 mHC 大融合算子 |
| `inject_tcgen05_fence.cc` | [./09_TileLang与TileKernels.md](./09_TileLang与TileKernels.md) | [inject_tcgen05_fence.cc#L1-L120](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/cuda/transform/inject_tcgen05_fence.cc#L1-L120) | 编译器级 TMEM/SMEM 同步插入 |
| `deep_jit/runtime/runtime.hpp` | [./07_DeepGEMM源码.md](./07_DeepGEMM源码.md) | [runtime.hpp#L1-L149](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/runtime/runtime.hpp#L1-L149) | 运行时按硬件与宏特化编译 |

---

### 2.3 角色 C：分布式通信与存储架构师

**核心能力目标**：能规划 `DP+EP+EPLB+ENP` 与 EPD 分离拓扑，读懂 DeepEP V2.6 NCCL GIN `GDAKI` 与 Hybrid Dispatch 两级路由，掌握 Engram CPU DRAM 异构预取与 3FS `vnext` `10+2` EC 存储容量设计。

#### 7 天冲刺 Checklist（打通跨机通信与存储底座）

- [ ] **Day 1**：精读 [./08_DeepEP源码.md](./08_DeepEP源码.md) §1–§3 与 [DeepEP/README.md#L17-L27](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L17-L27)，确认 V2.5+ 已完全移除 NVSHMEM/V1 API，切换至 NCCL GIN。
- [ ] **Day 2**：逐字节核验 `TokenLayout`：[token.cuh#L10-L82](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/layout/ep/token.cuh#L10-L82)，手推 `5,376 B` / `5,408 B`。
- [ ] **Day 3**：精读常规与混合通信核：[dispatch.cuh#L1-L140](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/dispatch.cuh#L1-L140)、[combine.cuh#L1-L140](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/combine.cuh#L1-L140)、[hybrid_dispatch.cuh#L430-L515](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L430-L515)（RDMA 预取与转发去重）。
- [ ] **Day 4**：精读 Engram 异步单边 GET 预取：[engram_fetch.cuh#L53-L135](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L53-L135)，对比 Ascend 仓 [DeepEP-Ascend/engram.py#L1-L147](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/buffers/engram.py#L1-L147) 与 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE`。
- [ ] **Day 5**：精读专家负载均衡双仓：[eplb.py#L1-L164](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py#L1-L164) 与 [lplb/planner.py#L1-L160](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/planner.py#L1-L160)，对应 [./03_MoE与专家路由.md](./03_MoE与专家路由.md)。
- [ ] **Day 6**：精读 `3FS vnext` 存储底座与 GC：[ChunkEngine.h#L1-L160](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/storage/store/ChunkEngine.h#L1-L160)、[gc_worker_main.toml#L1-L120](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/configs/gc_worker_main.toml#L1-L120) 与 [GcChainProcessor.cc#L1-L120](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/gc_worker/service/GcChainProcessor.cc#L1-L120)。
- [ ] **Day 7**：完成 §4 推演题 **Q3、Q8、Q11、Q12**，建立从字节到集群配比的全栈量化能力。

#### 30 天深入 Checklist（拓扑亲和、异构迁徙与容灾容量）

- [ ] **Week 2 — 拓扑绑核与多平台抽象**：精读 `deep_cluster`：[bind.py#L1-L132](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deep_cluster/topology/bind.py#L1-L132)、[nvidia.py#L1-L135](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deep_cluster/hardware/nvidia.py#L1-L135) 与 [ascend.py#L1-L187](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deep_cluster/hardware/ascend.py#L1-L187)。
- [ ] **Week 3 — Ascend 950DT 通信适配**：精读 [DeepEP-Ascend/ep.py#L1-L150](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/buffers/ep.py#L1-L150)，对比 SM100 vs Ascend 950DT 在 [./14_分布式推理与通信.md](./14_分布式推理与通信.md) 与 [./15_性能分析与Benchmark.md](./15_性能分析与Benchmark.md) 的 P:D 与 Roofline 差异。
- [ ] **Week 4 — 3FS 10+2 EC 与 GC 治理**：精读 [ChunkEngine.cc#L1-L150](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/storage/store/ChunkEngine.cc#L1-L150) 与 [src/gc_worker/main.cpp#L1-L8](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/gc_worker/main.cpp#L1-L8)，复核 `32 GPU : 1 存储机` 配比与 72h TTL 策略，对应 [./12_KVCache与存储系统.md](./12_KVCache与存储系统.md)。

#### 角色 C 源码锚点速查表

| 核心文件 | 对应章节 | 锁定 Commit 永久链接 | 核心关注点 |
| :--- | :--- | :--- | :--- |
| `ep/dispatch.cuh` | [./08_DeepEP源码.md](./08_DeepEP源码.md) | [dispatch.cuh#L1-L140](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/dispatch.cuh#L1-L140) | NCCL GIN 派发主核 |
| `ep/combine.cuh` | [./08_DeepEP源码.md](./08_DeepEP源码.md) | [combine.cuh#L1-L140](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/combine.cuh#L1-L140) | 加权归约回传主核 |
| `ep/hybrid_dispatch.cuh` | [./08_DeepEP源码.md](./08_DeepEP源码.md) | [hybrid_dispatch.cuh#L430-L515](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L430-L515) | 机间去重 RDMA + 机内 LSA 转发 |
| `engram/engram_fetch.cuh` | [./04_Engram与mHC.md](./04_Engram与mHC.md) | [engram_fetch.cuh#L53-L135](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L53-L135) | `gin.get` CPU DRAM 异步预取 |
| `DeepEP-Ascend/engram.py` | [./08_DeepEP源码.md](./08_DeepEP源码.md) | [engram.py#L1-L147](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/buffers/engram.py#L1-L147) | Ascend 端 Engram 缓冲接口 |
| `EPLB/eplb.py` | [./03_MoE与专家路由.md](./03_MoE与专家路由.md) | [eplb.py#L1-L164](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py#L1-L164) | 静态/周期专家复制与重排 |
| `LPLB/lplb/planner.py` | [./03_MoE与专家路由.md](./03_MoE与专家路由.md) | [planner.py#L1-L160](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/planner.py#L1-L160) | 线性规划动态负载均衡 |
| `deep_cluster/topology/bind.py` | [./14_分布式推理与通信.md](./14_分布式推理与通信.md) | [bind.py#L1-L132](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deep_cluster/topology/bind.py#L1-L132) | NUMA / CPU / GPU 亲和绑定 |
| `3FS/ChunkEngine.h` | [./12_KVCache与存储系统.md](./12_KVCache与存储系统.md) | [ChunkEngine.h#L1-L160](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/storage/store/ChunkEngine.h#L1-L160) | `vnext` 直连 Chunk 引擎 |
| `3FS/configs/gc_worker_main.toml` | [./12_KVCache与存储系统.md](./12_KVCache与存储系统.md) | [gc_worker_main.toml#L1-L120](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/configs/gc_worker_main.toml#L1-L120) | KV Cache GC worker 生产配置 |

---

## 3. 全量 `DEEPINFER_*` 环境变量全景速查表（62 / 62，0 遗漏）

本节使用 Python 直接解析 [deepinfer/environ.py#L100-L236](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L100-L236)，按源码原生的 **16 个分组**完整收录全部 **62 个** `DEEPINFER_*` 环境变量（**0 遗漏**）`[A]`。所有行号永久链接锁定 `DeepInfer@cdd32f0ce5827ccdb817745d961d27c5353ec61e`。

> **注**：`DEEPINFER_KV_BLOCK_ALLOCATOR` 在源码第 178 行位于 `# -- CUDA Graph --` 区块末尾、`# -- KV Cache Store --` 注释之前，下表忠实保持源码行序并单独注明语义归属。

### 3.1 Platform / Runtime / Distributed Communication（7 项）

| 环境变量名 | 类型 | 默认值 | 源码行号永久链接 | 工程含义与生产调优提示 |
| :--- | :--- | :--- | :--- | :--- |
| `DEEPINFER_ACCELERATOR` | `str` | `"nvidia"` | [environ.py#L104](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L104) | 硬件后端标识；置为 `"ascend"` 时会联动强制开启 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE`（见 L155）。 |
| `DEEPINFER_COMPUTE_SUM_SMALLER_PROBS` | `bool` | `False` | [environ.py#L107](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L107) | 采样诊断开关：额外计算概率小于当前采样 token 的累计概率和（非必要不建议线上常开）。 |
| `DEEPINFER_JIT_CACHE_DIR` | `str \| None` | `None` | [environ.py#L108](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L108) | 自定义 DeepJIT/算子编译产物缓存目录；集群部署建议挂共享持久化盘以消除重复编译冷启动。 |
| `DEEPINFER_NCCL_NUM_SMS` | `int` | `32` | [environ.py#L111](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L111) | NCCL 通信 Kernel 占用的 SM 数量；过高挤占计算 SM，过低拖慢 All-to-All / All-Reduce。 |
| `DEEPINFER_USERBUFFER_COMM_SMS` | `int` | `0` | [environ.py#L112](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L112) | UserBuffer（DeepEP/对称显存池）通信专用 SM 数；`0` 表示走库默认策略。 |
| `DEEPINFER_GLOO_TIMEOUT` | `timedelta` | `14400s` (4h) | [environ.py#L113](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L113) | 控制面 Gloo 组超时（单位秒）；大模型加载/JIT 编译较慢时避免误触发超时。 |
| `DEEPINFER_REARRANGE_P2P_GROUPS` | `int` | `1` | [environ.py#L114](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L114) | EPLB 在线重排专家权重时并发 P2P 通信组数量；带宽充裕时可适度调大加速重排。 |

### 3.2 MoE & Expert Parallelism / Attention（9 项）

| 环境变量名 | 类型 | 默认值 | 源码行号永久链接 | 工程含义与生产调优提示 |
| :--- | :--- | :--- | :--- | :--- |
| `DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS` | `int` | `0` | [environ.py#L117](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L117) | 覆盖每卡额外冗余专家槽位数（EPLB 副本预算）；`0` 使用默认配置。 |
| `DEEPINFER_EXPERT_COUNT_WINDOW_SIZE` | `int` | `100` | [environ.py#L118](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L118) | EPLB 统计热点专家路由频次的滑动窗口步数；窗口过大响应滞后，过小易抖动。 |
| `DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL` | `int` | `0` | [environ.py#L119](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L119) | 每隔多少步执行一次 EPLB 专家重排；`>0` 且开启 `BATCH_INVARIANT` 时会关闭 EP `allow_multiple_reduction`。 |
| `DEEPINFER_REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE` | `bool` | `False` | [environ.py#L120](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L120) | NORMAL（混部）引擎是否在集体 Prefill 结束后触发专家重排。 |
| `DEEPINFER_MOE_LB_STAT_INTERVAL` | `int` | `128` | [environ.py#L121](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L121) | MoE 负载均衡统计打点间隔（步数）。 |
| `DEEPINFER_FORCE_LOAD_BALANCE` | `bool` | `False` | [environ.py#L122](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L122) | **仅限压测/调试**：强制均匀路由以测量理论算力上限，**严禁用于精度评测或线上流量**。 |
| `DEEPINFER_SHOW_EPLB_DETAIL` | `bool` | `False` | [environ.py#L123](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L123) | 打印逐层 EPLB 专家复制与均衡度详情日志，排查热卡长尾时开启。 |
| `DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K` | `int` | `2097152` (`2<<20`) | [environ.py#L126](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L126) | 单次 Prefill 批次允许的累计 `seqlen_k` 上限（2M tokens），防超大上下文打爆工作区显存。 |
| `DEEPINFER_INDEX_ATTN_MEMORY_LIMIT` | `int` | `10 GiB` (`10*2**30`) | [environ.py#L127](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L127) | Sparse Indexer 注意力临时显存上限（10 GiB）；超限时会切分计算以防 OOM。 |

### 3.3 MTP / Model Loading / Sampling（10 项）

| 环境变量名 | 类型 | 默认值 | 源码行号永久链接 | 工程含义与生产调优提示 |
| :--- | :--- | :--- | :--- | :--- |
| `DEEPINFER_USE_NEXTN_DECODE` | `int` | `5` | [environ.py#L130](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L130) | DSpark/MTP 投机宽度，受限于 `dflash_cfg.dspark_block_size`；置 `0` 完全关闭推测解码。 |
| `DEEPINFER_ENABLE_MTP_VARLEN` | `bool` | `False` | [environ.py#L132](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L132) | 启用基于置信度的变长 MTP 验证；**硬约束：与 `DEEPINFER_BATCH_INVARIANT=1` 互斥**（见 Q5）。 |
| `DEEPINFER_MTP_DP_SYNC_ALGORITHM` | `choice` | `"auto"` | [environ.py#L133](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L133) | 可选 `("disable","auto","simple","complex")`；`auto`/`disable` 保留 rank 本地 Q；`simple` 取上中位数；`complex` 进一步归约收益与耗时。**所有 rank 必须一致**。 |
| `DEEPINFER_MAX_BACKTRACKING_TOKENS` | `int` | `0` | [environ.py#L138](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L138) | 业务回滚上限（CP C2 尾保留该值 +1）；运行时实际回退预算取 `get_runtime_backtracking_tokens(max_nextn) = max(cfg, 3*max_nextn+1)`（L232-L235）。 |
| `DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE` | `float \| tuple[float,...]` | `1.0` | [environ.py#L143](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L143) | DSpark 置信度头温度校准；支持逗号分隔元组，**硬约束：元素个数必须严格等于 `DEEPINFER_USE_NEXTN_DECODE`**（L148-L149）。 |
| `DEEPINFER_ENGRAM_PAD_TOKEN` | `int` | `2` | [environ.py#L154](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L154) | Engram N-gram 序列左填充所使用的 Token ID（默认 `2`）。 |
| `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE` | `bool` | `False`（**Ascend 强为 `True`**） | [environ.py#L155](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L155) | 强制将 `183.11 GiB` FP8 Engram 表驻留设备 HBM 而非 Host DRAM；源码显式逻辑为 `_bool(v) or envs.DEEPINFER_ACCELERATOR == "ascend"`。 |
| `DEEPINFER_SAMPLER_FORCE_TOPK` | `int` | `0` | [environ.py#L158](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L158) | 强制采样器只做 Top-K 截断（`0` 表示跟随请求自身参数）。 |
| `DEEPINFER_MAX_TOP_LOGPROBS` | `int` | `1024` | [environ.py#L161](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L161) | 采样器静态 `top_logprobs` 容量；`>0` 时自动向上取整到 **8 的倍数**（`(k+7)//8*8`，L164）。 |
| `DEEPINFER_DECODE_TOKEN_BLACKLIST` | `str` | `""` | [environ.py#L166](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L166) | Decode 阶段屏蔽的 Token ID 列表（黑名单，生产过滤特殊控制符用）。 |

### 3.4 CUDA Graph / KV Cache Store / Structured Output（17 项）

| 环境变量名 | 类型 | 默认值 | 源码行号永久链接 | 工程含义与生产调优提示 |
| :--- | :--- | :--- | :--- | :--- |
| `DEEPINFER_ENFORCE_EAGER` | `bool` | `False` | [environ.py#L169](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L169) | 全局禁用主模型 CUDA Graph 退回 Eager 模式；仅用于 Debug / Profiling，线上开启会导致严重的 CPU Launch 墙。 |
| `DEEPINFER_ENABLE_CUDAGRAPH_TIMER` | `bool` | `False` | [environ.py#L170](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L170) | 在 CUDA Graph 重放路径插入 Event 计时器，供 `MTPVarlen` 或性能剖析采集单步时长。 |
| `DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL` | `int` | `8` | [environ.py#L171](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L171) | 主模型 CUDA Graph 档位步长；步长越细 padding 浪费越少，但捕获耗时与图节点显存越高。 |
| `DEEPINFER_TARGET_SAMPLING_ENFORCE_EAGER` | `bool` | `False` | [environ.py#L172](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L172) | 单独禁用第二段 `TargetSamplingCudaGraphRunner` 图捕获（不影响主图与草稿图）。 |
| `DEEPINFER_DFLASH_ENFORCE_EAGER` | `bool` | `False` | [environ.py#L173](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L173) | 单独禁用第三段 `DFlashCudaGraphRunner`（DSpark 草稿头）图捕获。 |
| `DEEPINFER_DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL` | `int` | `8` | [environ.py#L174](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L174) | DSpark 草稿图档位步长；与主图档位解耦调优。 |
| `DEEPINFER_DECODE_PERF_CACHE_DIR` | `str \| None` | `None` | [environ.py#L175](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L175) | Decode 性能曲线（`profile_decode_perf`）磁盘缓存目录，加快多节点重启预热。 |
| `DEEPINFER_DECODE_PERF_CACHE_TTL_SEC` | `int` | `3600` (1h) | [environ.py#L176](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L176) | Decode 性能曲线缓存过期时间（秒）。 |
| `DEEPINFER_KV_BLOCK_ALLOCATOR` | `choice` | `"freelist"` | [environ.py#L178](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L178) | **（KV 块分配策略，源码位于 L178）** 可选 `("freelist","buddy")`；注意 state slots **始终**使用 `freelist`（L179）。 |
| `DEEPINFER_NUM_STATE_SLOTS_RATIO` | `float` | `1.2` | [environ.py#L182](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L182) | SWA/状态槽位相对于最大并发请求数的过量系数（1.2 倍），为预填充/交接留缓冲。 |
| `DEEPINFER_PREFILL_STORE_EXTRA_STATE` | `bool` | `False` | [environ.py#L183](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L183) | Prefill 完成后额外持久化一份尾部 SWA 状态切片，用于 EPD 分离/回退恢复。 |
| `DEEPINFER_PREFILL_STORE_EXTRA_SIZE` | `int` | `128` | [environ.py#L184](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L184) | `PREFILL_STORE_EXTRA_STATE` 启用时额外存储的状态窗口 token 数（默认 128）。 |
| `DEEPINFER_XGRAMMAR_DEBUG` | `bool` | `False` | [environ.py#L187](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L187) | 打印 XGrammar 结构化输出（JSON Schema/FSM）编译与掩码生成调试日志。 |
| `DEEPINFER_XGRAMMAR_TIMEOUT` | `int` | `20` | [environ.py#L188](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L188) | 单个请求结构化语法编译超时时间（秒），防恶意复杂正则拖死 worker。 |
| `DEEPINFER_XGRAMMAR_DISABLE_CACHE` | `bool` | `False` | [environ.py#L189](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L189) | 禁用已编译 XGrammar FSM 的内存缓存（压测冷编译时开启）。 |
| `DEEPINFER_XGRAMMAR_CACHE_LIMIT_BYTES` | `int` | `10 GiB` | [environ.py#L190](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L190) | XGrammar FSM 缓存字节上限（`10 * 1024^3`）。 |
| `DEEPINFER_SO_BUILDER_CPUS` | `int` | `4` | [environ.py#L191](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L191) | 结构化输出后台编译线程池的 CPU 核数。 |

### 3.5 Scheduling / Logging / YoCo / Profiling & Debug / Multi-Modal（19 项）

| 环境变量名 | 类型 | 默认值 | 源码行号永久链接 | 工程含义与生产调优提示 |
| :--- | :--- | :--- | :--- | :--- |
| `DEEPINFER_PREFILL_ATTEMPT_INTERVAL` | `int` | `70` | [environ.py#L194](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L194) | NORMAL 引擎 ALL 点间隔：全员 rank 均有待处理 prompt 时才触发集体 prefill（见 `scheduler.hpp`）。 |
| `DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL` | `int` | `100` | [environ.py#L197](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L197) | ANY 保底间隔：任一 rank 有活即集体 prefill，限制孤立请求最长饥饿步数（建议 `≥ ATTEMPT_INTERVAL`）。 |
| `DEEPINFER_ZERO_OVERHEAD_SCHEDULING` | `bool` | **`False`** | [environ.py#L199](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L199) | **高危默认坑！** 源码默认 `False`（关闭），生产追求极致 Decode 吞吐与消除 CPU 气泡时需**显式置 `1`**；同时切换 CPU DP 组与 `prepare_decode_v4_zos`。 |
| `DEEPINFER_LOGGING_INTERVAL_STEP` | `int` | `100` | [environ.py#L202](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L202) | 吞吐/显存/接受率统计日志打印步长间隔。 |
| `DEEPINFER_NCCL_MEMORY_SAMPLE_INTERVAL_STEPS` | `int` | `1000` | [environ.py#L203](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L203) | NCCL 显存占用采样步长间隔，用于发现通信池慢泄漏。 |
| `DEEPINFER_GC_INTERVAL_STEP` | `int` | `1000` | [environ.py#L204](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L204) | Python `gc.collect()` 周期步数；过高涨内存，过低引入 STW 抖动。 |
| `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` | `choice` | `"off"` | [environ.py#L207](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L207) | 可选 `("off","mask","compact")`；`mask` 保留全部 query 仅收窄 SWA 可见域；`compact` 真正裁剪截断区 query 以省 Decoder 算力。 |
| `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS` | `int` | `0` | [environ.py#L210](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L210) | **硬约束**：启用截断时必须显式设置且满足 `>= window_size + DEEPINFER_MAX_BACKTRACKING_TOKENS`（L212-L213；生产推荐 `140`）。 |
| `DEEPINFER_BATCH_INVARIANT` | `bool` | `False` | [environ.py#L216](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L216) | 批无关确定性开关（5 处生效点详见 §3.6）；开启后需同步置 `DEEPINFER_ENABLE_MTP_VARLEN=0`。 |
| `DEEPINFER_DISABLE_SYNC_GUARD` | `bool` | `False` | [environ.py#L217](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L217) | Debug 专用：关闭前向/采样发射期的 `forbid_cuda_sync` 守卫（禁用后会隐藏隐式 CPU-GPU 同步）。 |
| `DEEPINFER_PROFILE_TORCH_CUDA_MEMORY` | `str \| None` | `None` | [environ.py#L219](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L219) | 指定输出路径时记录 PyTorch CUDA allocator 显存快照（排查 OOM/碎片）。 |
| `DEEPINFER_ENABLE_MEMORY_TRACING` | `bool` | `False` | [environ.py#L220](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L220) | 启用细粒度显存分配追踪，有一定运行时开销。 |
| `DEEPINFER_PROFILE_HTTP_ENABLE` | `bool` | `False` | [environ.py#L221](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L221) | 启动进程内 HTTP Profile 触发端点，支持线上按需抓 trace。 |
| `DEEPINFER_PROFILE_HTTP_PORT_BASE` | `int` | `6070` | [environ.py#L222](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L222) | HTTP Profile 服务起始端口（通常按 local rank 递增）。 |
| `DEEPINFER_TORCH_PROFILER_DIR` | `str` | `"/tmp"` | [environ.py#L223](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L223) | `torch.profiler` trace 文件落盘目录。 |
| `DEEPINFER_USE_MULTIMODAL_POOL` | `bool` | `False` | [environ.py#L226](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L226) | 启用独立多模态共享内存/特征缓冲池（VLM 图像输入解耦）。 |
| `DEEPINFER_MULTIMODAL_POOL_SIZE_GB` | `int` | `8` | [environ.py#L227](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L227) | 多模态缓冲池容量（GiB）。 |
| `DEEPINFER_MULTI_MODAL_BUFFER_SIZE` | `int` | `512` | [environ.py#L228](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L228) | 多模态队列槽位上限（默认 512 项）。 |
| `DEEPINFER_MULTI_MODAL_WORKER_TIMEOUT` | `float` | `1800.0` | [environ.py#L229](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L229) | 多模态预处理/编码 Worker 超时（秒，默认 30 分钟）。 |

### 3.6 `DEEPINFER_BATCH_INVARIANT` 五处生效点与跨变量硬约束 `[A]`

开启 `DEEPINFER_BATCH_INVARIANT=1` 并非单点开关，而是在以下 **5 处执行点**协同关闭非确定性融合与归约路径：

| # | 生效点源码位置 | 具体行为 |
| :-: | :--- | :--- |
| 1 | [runtime_config.py#L61-L63](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/runtime_config.py#L61-L63) | 调用 `deep_gemm.use_deterministic_algorithms(True)` 与 `tile_kernels.use_deterministic_algorithms(True)`。 |
| 2 | [attn.py#L91-L95](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L91-L95) | 在 `PROMPT` 引擎且非稀疏/含 packed KV 路径下禁用 `use_fused_norm_rope_attn_rope_cast`（同时也在 L725/L1117 透传 `batch_invariant` 给注意力核）。 |
| 3 | [v41f_projections.py#L39-L50](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L39-L50) | 禁用实验性融合核 `deep_gemm.experimental.v41f_wv_o_proj`。 |
| 4 | [v41f_projections.py#L61-L70](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L61-L70) | 禁用实验性融合核 `deep_gemm.experimental.v41f_qkv_lora`。 |
| 5 | [userbuffer.py#L80](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/parallel_utils/userbuffer.py#L80) | 当 `DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL > 0` 时，强制将 DeepEP `EPBuffer` 的 `allow_multiple_reduction` 置为 `False`，消除冗余专家多路归约浮点结合律漂移。 |

**其他核心硬约束清单**：
1. **`DEEPINFER_YOCO_PREFILL_KEEP_TOKENS`**：开启 `mask`/`compact` 时必须显式配置且 `>= window_size(128) + DEEPINFER_MAX_BACKTRACKING_TOKENS`（[environ.py#L210-L213](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L210-L213)）。
2. **`DEEPINFER_ZERO_OVERHEAD_SCHEDULING`**：**默认 `False`**！未显式设 `1` 时会退回同步调度并失去 ZOS 流水重叠（[environ.py#L199](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L199)）。
3. **`DEEPINFER_ENGRAM_FORCE_GPU_STORAGE`**：`ascend` 平台**强制为 `True`**，即便用户传 `0` 也会被 `or envs.DEEPINFER_ACCELERATOR == "ascend"` 覆写（[environ.py#L155](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L155)）。
4. **`DEEPINFER_BATCH_INVARIANT=1` × `DEEPINFER_ENABLE_MTP_VARLEN=0`**：[README.md#L28](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L28) 明确要求互斥。
5. **`get_runtime_backtracking_tokens(max_nextn)`**：当 `DEEPINFER_USE_NEXTN_DECODE > 0` 时，实际回退窗口至少为 `3 * max_nextn + 1`（预留 2 轮目标验证 + 1 轮草稿），而非仅看 `DEEPINFER_MAX_BACKTRACKING_TOKENS`（[environ.py#L232-L235](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L232-L235)）。

---

## 4. 18 道硬核 AI Infra 工程推演与架构实战题（含源码锚点与数学推导解答）

> 建议先独立纸笔推演，再展开核对答案。每题均同时给出 **源码锚点** + **定量公式推导** + **工程踩坑结论**。

### Q1. 精确推算 `Global KV = 890 B/tok` 与 128-tok Paged Block `114,048 B` 对齐开销

**题目**：给定 DeepSeek-V4.1-Flash 的 `kv_source_layer_ids = [2, 8, 14, 20]`、对应压缩率 `[2, 2, 2, 1]`、主 KV `V41_FP4_FORMAT = 288 B/entry`、Indexer K `FP4_INDEX_KV_FORMAT = 68 B/entry`、分页块大小 `128 tok` 与对齐步长 `1,152 B`，推导单 token Global KV 字节数、单 block 有效载荷、物理分配字节数与对齐浪费率。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./12_KVCache与存储系统.md](./12_KVCache与存储系统.md) §4.1 & §7.1.1 · [HF config.json#L22-L169](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L22-L169) `[A][D]`。
- **数学推导**：
  1. 槽位密度（entry/token）：$\sum_l r_l^{-1} = \frac{1}{2} + \frac{1}{2} + \frac{1}{2} + \frac{1}{1} = 2.5\ \text{entry/tok}$。
  2. 单槽位字节数：$288\ \text{B (Main FP4)} + 68\ \text{B (Indexer MXFP4)} = 356\ \text{B/entry}$。
  3. 单 Token Global KV：$2.5 \times 356 = \mathbf{890\ \text{B/tok}}$（1M ctx 恰好 $890.00\ \text{MiB} = 933.23\ \text{MB}$）。
  4. 128-tok Paged Block 有效载荷：$128 \times 890 = \mathbf{113,920\ \text{B}}$。
  5. 对齐到 `block_alignment = 1,152 B`（注：`lcm(128, 288) = 1,152`）：
     $$\left\lceil \frac{113,920}{1,152} \right\rceil \times 1,152 = 99 \times 1,152 = \mathbf{114,048\ \text{B}}$$
  6. 尾部对齐填充：`114,048 - 113,920 = 128 B`，仅占 **0.11%**。
- **工程结论**：SWA（`528 B/tok/layer`）独立按窗口存储，不与 Global KV 混装，从而让 3FS 持久化单元保持极高密度且对齐开销近乎可忽略 `[A][D]`。

</details>

---

### Q2. 推导 `SWA Bounded Replay` 下 `KEEP_TOKENS` 下界与 `clip_prefix` 保证至少 1 行可采样的边界条件

**题目**：启用 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` 后，Decoder（`L20..39`）只重放末尾 `KEEP_TOKENS` 个 query。推导 `KEEP_TOKENS` 的安全下界公式，并解释为何 `input_metadata/yoco.py` 中出现 `sk - sq_c = q_start + clip_prefix` 的偏移关系，以及至少保留 1 行可采样的边界条件。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./02_CED与Attention.md](./02_CED与Attention.md) §1.1 & §7 · [environ.py#L207-L213](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L207-L213) · [environ.py#L232-L235](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L232-L235) · [input_metadata/yoco.py#L140-L150](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/input_metadata/yoco.py#L140-L150) `[A]`。
- **数学推导**：
  1. 设 SWA 窗口大小为 $W=128$，投机解码/业务回滚最大需回退 $B_{\text{rt}}$ 个 token。若某请求回退后需要以位置 $t - B_{\text{rt}}$ 为锚点重算 SWA 注意力，其完整的滑动窗口历史覆盖 $[t - B_{\text{rt}} - W + 1,\ t - B_{\text{rt}}]$；为了在当前 prefill 一次性填满可能回退到的所有 SWA 槽位，末尾必须保留：
     $$\text{KEEP\_TOKENS} \ge W + \text{DEEPINFER\_MAX\_BACKTRACKING\_TOKENS}$$
     若开启 MTP（`USE_NEXTN_DECODE > 0`），运行时实际回退预算为 `get_runtime_backtracking_tokens(max_nextn) = max(DEEPINFER_MAX_BACKTRACKING_TOKENS, 3 * max_nextn + 1)`；例如 `max_nextn=3` 时 `3*3+1=10`，加 `W=128` 至少 `138`，生产常取 `140`。
  2. 设该请求总 `seqlen_k = sk`，原始待计算 query 长度为 `sq`，起始绝对位置 `q_start = sk - sq`。若截断掉前 `clip_prefix` 个 query，则 `compact` 后的 query 长度 `sq_c = sq - clip_prefix`；此时：
     $$sk - sq_c = sk - (sq - \text{clip\_prefix}) = q_{\text{start}} + \text{clip\_prefix}$$
     这使得 Attention Kernel 按相对位置计算的压缩 key 边界 `ke` 恰好对齐 compact 行**原来的绝对位置** `[A]`。
  3. **至少 1 行可采样边界**：`clip_prefix <= sq - 1`（等价于 `sq_c >= 1`），否则最后一个待预测 token 的 query 行会被裁掉，导致 Prefill 无法产出 logits / 采样输入 `[A]`。

</details>

---

### Q3. 推算 `Engram` 48 素数、196.61B 表 + 0.31B 投影、`183.11 GiB DRAM + 5.72 GiB HBM SF` 与 `264 B/row` 查表流量

**题目**：给定 `engram_layer_ids=[1, 14]`、`engram_num_embeddings=[384006168, 384016682]`、3 阶 `{2,3,4}`-gram、`engram_n_heads=8`、`head_dim=256`，FP8 E4M3 权重配 block-32 UE8M0 缩放因子，完整验算素数桶数、表参数量、非嵌入投影参数量、DRAM/HBM 容量切分与单 token 查表字节数。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./04_Engram与mHC.md](./04_Engram与mHC.md) §1.1 & §7 · [HF config.json#L131-L144](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L131-L144) · [engram_fetch.cuh#L53-L135](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L53-L135) `[A][D]`。
- **数学推导**：
  1. **素数桶总数**：$2\ \text{层} \times 3\ \text{阶 }\{2,3,4\}\text{-gram} \times 8\ \text{heads} = \mathbf{48\ \text{个素数桶}}$。
  2. **嵌入表参数量**：
     $$N_{\text{table}} = (384,006,168 + 384,016,682) \times 256 = 768,022,850 \times 256 = \mathbf{196,613,849,600 \approx 196.61\text{B}}$$
  3. **非嵌入投影参数量**：两层合计 $2 \times (157,286,400 + 40,960) = \mathbf{314,654,720 \approx 0.31\text{B}}$，总计 **196.93B**（对齐技术报告 `196B` `[B]`）。
  4. **双轨内存切分**（按二进制 $\text{GiB}=1024^3$）：
     - FP8 E4M3 查表权重（1 B/elem）常驻 CPU Host DRAM：$\frac{196,613,849,600}{1024^3} = \mathbf{183.11\ \text{GiB}}$；
     - Block-32 UE8M0 SF（1 B / 32 elem，占比 $3.125\%$）常驻 GPU HBM：$\frac{183.11}{32} = \mathbf{5.72\ \text{GiB}}$。
  5. **查表流量**：单行记录 `256 B (FP8) + 8 B (256/32 UE8M0) = 264 B/row`；单层 24 路（3 阶 × 8 头）= `24 × 264 = 6,336 B`，两层合计 **`12,672 B/token`** `[D]`。
- **工程结论**：Ascend 平台下 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE` 被源码强制为 `True`，直接全放设备 HBM `[A]`。

</details>

---

### Q4. 分析 `Single-Pass mHC` 为何能将访存减半以及 Layer 1/14 绕过 `mega_mhc` 的源码原因

**题目**：设 `hc_mult=4`、隐藏维 `d=5120`，解释为何 Single-Pass mHC 可将残差流访存从约 $20d$ 压降至 $10d$ 级别；并在 `DeepInfer` 源码中定位 Layer 1 与 Layer 14 为何不能走 `deep_gemm.mega_mhc` 融合路径。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./04_Engram与mHC.md](./04_Engram与mHC.md) §1.1 & §5 · [hc.py#L173-L210](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L173-L210) · [hc.py#L220-L265](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L220-L265) `[A][D]`。
- **分析与推导**：
  1. **访存减半根因**：传统拆分实现需在子层 `post` 阶段把 4 路残差写回 HBM（读 $4d$ 残差 + 读 $d$ 子层输出 + 写 $4d$ 新残差），又在下一子层 `pre` 阶段重新读出 $4d$ 残差做混合与 RMSNorm（再读 $4d$ + 写 $d$ 等，合计近 $20d$ 元素往返）。`Single-Pass / mega_mhc` 将**上一子层的 `post` + 当前子层的 `pre` + `RMSNorm` (+ 可选 FP8 cast)** 融合进单次 Kernel 驻留片上寄存器/SMEM，使 4 路残差主干只需 **1 次读 + 1 次写**，访存逼近 $10d$ 理论下界（元素级减半）`[A][D]`。
  2. **Layer 1 / Layer 14 绕过 `mega_mhc` 的源码原因**：见 [hc.py#L175-L195](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L175-L195)：
     - Layer 1 与 Layer 14 挂载了 **Engram** 模块，会在 `post` 之后、`pre` 之前对主干残差施加 **`hc_post_intervention` 回调钩子**；
     - 源码显式注释：*"no hook can be inserted inside the kernel"*，判断条件 `if hc_post_intervention is None and self.use_mega_mhc ...` 直接短路绕过 `_mega_mhc`，回退至分离的 `self.hc_post(...)` → `hc_post_intervention(...)` → `mhc_pre_big_fuse(...)` 路径 `[A]`。
     - 另注：第 0 层首个子层因为 `prev_lazy_data is None`（刚经 embedding `expand_to_mhc`）同样不走 `_mega_mhc`（[hc.py#L186-L200](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L186-L200)）。

</details>

---

### Q5. 推算 `DSpark` (`block_size=5`, Markov `rank=256`) 的压缩比、接受率加速比公式与 `MTP_VARLEN` 对确定性采样的破坏

**题目**：给定词表 $V=129,280$、一阶低秩 Markov 转移头 `rank=256`、`block_size=5`，推导 Markov 头的参数压缩比、端到端推测解码加速比公式（解释低并发 vs 高并发拐点），并说明为何开启 `DEEPINFER_ENABLE_MTP_VARLEN=1` 会破坏确定性采样。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./05_DSpark推测解码.md](./05_DSpark推测解码.md) §3–§4 & §7.3 · [mtp_varlen.hpp#L137-L220](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L137-L220) · [README.md#L28](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L28) `[A][B][D]`。
- **数学推导**：
  1. **Markov 头参数压缩比**：
     - 全秩 bigram 偏置矩阵 $V \times V$：$129,280^2 = \mathbf{16.71\text{B}}$ 参数；
     - 低秩分解 $\mathbf{W}_1 \in \mathbb{R}^{V \times r},\ \mathbf{W}_2 \in \mathbb{R}^{r \times V}$（$r=256$）：$2 \times 129,280 \times 256 = \mathbf{66.19\text{M}}$ 参数；
     - 压缩比：$\frac{V}{2r} = \frac{129,280}{512} = \mathbf{252.5\times}$。
  2. **端到端加速比公式**：设目标模型单步自回归耗时 $T_{\text{target}}(1)$，草稿相对开销 $c_{\text{draft}}(K) = \frac{T_{\text{draft}}(K)}{T_{\text{target}}(1)}$，验证相对开销 $c_{\text{verify}}(K) = \frac{T_{\text{verify}}(K)}{T_{\text{target}}(1)}$，期望接受步长 $\tau(K) = 1 + \sum_{i=1}^{K} \prod_{j=1}^{i}\alpha_j$（均匀 $\alpha$ 时为 $\frac{1-\alpha^{K+1}}{1-\alpha}$），则：
     $$S(K) = \frac{\tau(K)}{c_{\text{draft}}(K) + c_{\text{verify}}(K) + c_{\text{overhead}}}$$
     - **低并发（Memory-Bound）**：$c_{\text{verify}}(K)\approx 1$，拉满 $K=5$ 收益最大；
     - **高并发（Compute-Bound）**：$c_{\text{verify}}(K)$ 随 $K$ 近似线性增长，盲目验证低置信度草稿会拉低 $S(K)$，必须靠置信度变长调度裁剪 $K$。
  3. **为何 `MTP_VARLEN` 破坏确定性采样**：`MTPVarlen::schedule` 会根据**同批其他请求**的置信度以及动态更新的 `ForwardRuntimeEstimator` / `SamplerRuntimeEstimator` 耗时估计，动态改变每条请求的 `seqlens_q`（验证长度）与命中的 CUDA Graph 档位，进而改变批内 token 排序与 GEMM/归约分块形状，造成浮点舍入顺序漂移（相同 seed + prompt 结果不一致）。因此 [README.md#L28](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L28) 要求 `DEEPINFER_BATCH_INVARIANT=1 DEEPINFER_ENABLE_MTP_VARLEN=0` `[A]`。

</details>

---

### Q6. 解剖 `FlashMLA` SM100 上 `576 B` / `288 B` 无 Bank Conflict 步长、TMEM `512` 列切分与 PDL 禁用 `__ldg` 的根因

**题目**：在 `FlashMLA` SM100 `head64` 稀疏解码核中，说明为何 FP8 行步长为 `576 B`、FP4 行步长为 `288 B`；写出 TMEM `512` 列的精确分配表；并引用源码解释为何在 PDL 路径需谨慎避开/禁用 PDL。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./06_FlashMLA源码.md](./06_FlashMLA源码.md) §7.4、§8.1、§8.4 · [head64/config.h#L54-L85](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L54-L85) · [dequant_utils.cuh#L43-L63](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L43-L63) · [head64/kernel.cuh#L83](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L83) · [head64/kernel.cuh#L734](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L734) `[A]`。
- **解析与推导**：
  1. **无 Bank Conflict 步长**（32 个 4-Byte SMEM Bank = 128 B 周期）：
     - **FP8**：`512 raw + 16 scales = 528 B`，按 `QUANT_BYTES + 64` 补 48 B padding 得 **`576 B`**；`576 mod 128 = 64 B`（错开半个周期 = 16 banks），且 `4 × 576 mod 128 = 0`（满足 `static_assert` 对 TMA 4 行对齐的要求）；
     - **FP4**：`256 raw + 32 scales = 288 B`；验证 `dequant_utils.cuh#L44` 断言 `(288 / 4) % 16 = 72 % 16 = 8`！即相邻 4 行的 `LDS.32` 起始地址分别落在 **4 个不同的 bank quarter（错开 8 个 bank = 32 B）**，天然零 Bank Conflict！
  2. **TMEM `512` 列精确切分**（`cute::TMEM::Allocator1Sm().allocate(512, ...)`，[config.h#L78-L85](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L78-L85)）：
     - `0 ~ 255`：输出累加矩阵 `O`；
     - `256 ~ 256 + 64*D_Q/256`（`D_Q=512` 时为 `256 ~ 383`）：常驻 `Q`（双轨 GEMM）；
     - `400 ~ 463`：注意力概率 `P`（宽度 64 列）。
  3. **PDL 与 `__ldg` 的根因**：在 [head64/kernel.cuh#L734](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L734) 中官方明确注释 `// NOTE Don't use PDL because of potential compiler bugs!`——因核内大量通过 `__ldg`（只读纹理/常量缓存路径，如 L123/125/131/185/555/557）读取前序依赖元数据与索引，启用 PDL（Programmatic Dependent Launch）提前发射次级 kernel 时，编译器对 `__ldg` 跨内核只读缓存可见性/依赖屏障存在潜在错乱风险，故显式禁用 PDL 保正确性 `[A]`。

</details>

---

### Q7. 解剖 `DeepGEMM` SM100 `UTCCP 4×32` 缩放因子预转置、`L2KBlockDependency` 与 `offsetof(SharedStorage, reduction)` 复用

**题目**：在 `DeepGEMM` `sm100_fp8_fp4_mega_moe_inference.cuh` 中，解释这三项 SM100 专属优化各自解决什么硬件/并发瓶颈，并给出精确源码行号。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./07_DeepGEMM源码.md](./07_DeepGEMM源码.md) §4–§5 · [mega_moe#L144](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L144) · [mega_moe#L201-L231](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L201-L231) · [mega_moe#L815](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L815) · [mega_moe#L988-L1000](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L988-L1000) · [mega_moe#L1302](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L1302) `[A]`。
- **逐项解剖**：
  1. **`UTCCP 4×32`（`cute::SM100_UTCCP_4x32dp128bit_2cta`）缩放因子搬运**：SM100 的块缩放 `tcgen05.mma.kind::mxf8f6f4.block_scale` 要求 SF 必须以特定 `4×32` 排布驻留 TMEM。通过在加载/准备期预转置 SF 并用 `UTCCP_4x32dp128bit_2cta` 单指令从 SMEM 直接异步拷入 `kTmemStartColOfSFA/SFB + i*4`，彻底免去运行期逐线程 `sts/lds` 重排开销 `[A]`。
  2. **`L2KBlockDependency`**：Mega-MoE 将 L1（up/gate + SwiGLU）与 L2（down）融合进同一持久化 Kernel。由于 L2 的 K 维恰好等于 L1 的输出 N 维，使用环形缓冲 `ring_block_idx` + 位掩码 `workspace.get_l2_full_mask_ptr(ring_block_idx)`：L1 epilogue 算完一个 `n_block_idx` 即 `arrive` 置位，L2 消费前等待对应 K-block 位就绪，实现**跨 CTA 无全局 grid sync 的细粒度生产者-消费者流水** `[A]`。
  3. **`kNumReusableSmemBytes = offsetof(SharedStorage, reduction)`**：`SharedStorage` 将可阶段性覆写的大数组（`expert_token_count`、`dispatch_send_buffer`、`smem_d` union、`smem_a/b/sfa/sfb`）严格排列在 `reduction` 之前，把跨阶段持久存活的 `reduction`、`task_infos` 与所有 `Barrier` 放在结构体尾部。如此只需对 `[0, offsetof(SharedStorage, reduction))` 清零/复用，**零风险保护尾部 mbarrier 状态不被破坏** `[A]`。

</details>

---

### Q8. 推算 `DeepEP V2.6` `TokenLayout` `5,376 B / 5,408 B` 与 `Hybrid Dispatch` 减少 RDMA 流量的原理（及为何 V2.5 移除 NVSHMEM/IBGDA）

**题目**：给定 `hidden=5120`（FP8，1 B/elem）、`sf_bytes=160 B`、`num_topk=6`、`with_metadata=true`、`kNumTMAAlignmentBytes=32`、`kNumRDMAAlignmentBytes=64`，逐字段推导 `TokenLayout::get_num_bytes<false>()` 与 `<true>()`；解释 `Hybrid Dispatch` 如何削减跨机 RDMA 流量；并说明 V2.5 移除 NVSHMEM 的原因。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./08_DeepEP源码.md](./08_DeepEP源码.md) §1 & §3.2 & §7 · [token.cuh#L17-L41](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/layout/ep/token.cuh#L17-L41) · [hybrid_dispatch.cuh#L430-L515](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L430-L515) · [DeepEP/README.md#L24](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L24) `[A][B]`。
- **逐字节推导**：
  1. `num_hidden_bytes = 5,120` → `align_32 = 5,120 B`
  2. `num_sf_bytes = (5120 / 128) × 4 = 160` → `align_32 = 160 B`
  3. `num_metadata_bytes = 6 × (4 + 4) + (1 + 6) × 4 = 48 + 28 = 76 B` → `align_32 = 96 B`（20 B pad）
  4. `num_data_bytes = align_64(5,120 + 160 + 96) = align_64(5,376) = ` **`5,376 B`**（`84 × 64 B`，`kWithMBarrier=false`）
  5. 若 `kWithMBarrier=true`：加 `align_32(sizeof(ptx::mbarrier)=8) = 32 B` → `5,376 + 32 = ` **`5,408 B`**。
- **Hybrid Dispatch 减流原理**：当同一 token 的多个 Top-K 专家落在**同一远端节点的多张卡**时，朴素 All-to-All 会对同一 token 发起多次跨机 RDMA 发送；`Hybrid Dispatch` 改为**每台远端目标节点仅通过 RDMA 发送 1 次**，再由接收节点内的“代理 rank”借助高带宽 NVLink/LSA 与 `channel_linked_list` 节点内转发给本机其余目标卡，跨机 RDMA 流量最高可下降数倍 `[A]`。
- **V2.5 移除 NVSHMEM 根因**：官方 [README.md#L24](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L24) 明确记载 V2.5 完全移除 V1 API 与 NVSHMEM 后端依赖，全面统一至轻量级 **NCCL GIN**（通过 DeepJIT 单后端宏特化 `GDAKI` / `PROXY` / `GPI` / `EFA_GDA`），消除了重型对称堆依赖与跨版本维护包袱 `[A][B]`。

</details>

---

### Q9. 解剖 `DeepSelect` 仿射模伪随机段遍历、`--ftz=false` 非规格化加法卸载、`dp4a` nibble `hit_mask` 与 `sink` 槽 256

**题目**：在 `DeepSelect` 无排序 Top-K 核中，逐一解释上述 4 项极具巧思的底层 Trick 的数学原理与对应的源码位置。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./10_DeepSelect源码.md](./10_DeepSelect源码.md) §4 · [setup.py#L158](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py#L158) · [common_parts.cuh#L365-L370](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L365-L370) · [common_parts.cuh#L457-L465](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L457-L465) · [common_parts.cuh#L943-L944](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L943-L944) · [common_parts.cuh#L1423-L1424](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L1423-L1424) `[A]`。
- **四项核心 Trick 解析**：
  1. **仿射模伪随机段遍历**：`((linear_id % perm_len) * perm_mul + PERM_ADD_BASE) % perm_len`（配合互质乘子与无除法步进 `state += stride; if (state >= perm_len) state -= perm_len`），用极低成本打散有序/周期性输入分布，防止初始采样窗口严重偏斜 `[A]`。
  2. **`--ftz=false` 非规格化加法卸载**：[setup.py#L158](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py#L158) 明确注明：*利用浮点非规格化数（subnormal）加法模拟整数计数加法*，从而把直方图累加卸到 FP 流水线；若默认开启 `--ftz=true`，subnormal 会被刷零导致计数彻底丢失 `[A]`。
  3. **`dp4a.s32.s32` nibble `hit_mask`**：比较掩码 `ind` 的每个字节为 `0x00`（未命中）或 `0xFF`（补码 `-1`，命中）；常量权重 `0xF8FCFEFF` 按有符号字节拆开为 `(-8, -4, -2, -1)`。点积结果：
     $$\text{nib} = \sum_{k=0}^{3} (-h_k)(-2^k) = 8h_3 + 4h_2 + 2h_1 + h_0 \in [0, 15]$$
     随后 `mad.lo.u32 hit_mask, hit_mask, 16, nib` 左移 4 位并拼接，**仅用 2 条指令就把 4 次比较压入 4-bit 位掩码** `[A]`。
  4. **`sink` 槽 256（`0x01000100`）**：LSB 8-bit 细化直方图有 `0..255` 共 256 桶；对不属于 pivot 桶的元素无需 `if` 分支跳过，直接将其桶索引写成 `256`（`0x0100`）统一丢进垃圾桶槽 `NUM_RECONSTRUCT_BUCKETS`，再按 `+4` 补齐至 `260` 槽以满足 16B 对齐（支持 128-bit SMEM 读取）`[A]`。

</details>

---

### Q10. 分析 `DeepInfer` 三段顺序 CUDA Graph 共享 `graph_memory_pool`、`replay_done` 竞态与 `slot 0 dummy` 不变量

**题目**：解释为何 DeepInfer 不把整个 Decode 捕获成一张巨型 CUDA Graph，而是拆分三段顺序图并共享 `graph_memory_pool`；定位 `replay_done.record()` 为何必须在图捕获之外执行；并说明 `slot 0 dummy` 保护了什么。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./11_DeepInfer推理引擎.md](./11_DeepInfer推理引擎.md) §2 & §6 · [worker/base.py#L298-L315](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/base.py#L298-L315) · [cuda_graph_runner.py#L127-L142](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cuda_graph_runner.py#L127-L142) · [model_runner.py#L397-L410](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L397-L410) · [model_runner.py#L551-L603](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L551-L603) · [target_sampling_cuda_graph_runner.py#L96-L132](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/target_sampling_cuda_graph_runner.py#L96-L132) `[A]`。
- **三点核心解析**：
  1. **三段顺序图共享显存池**：按 `CudaGraphRunner`（主干前向）→ `TargetSamplingCudaGraphRunner`（目标采样）→ `DFlashCudaGraphRunner`（DSpark 草稿）顺序在同一 `graph_stream` 执行；三段之间生命周期互不重叠且各有独立开关（`ENFORCE_EAGER` / `TARGET_SAMPLING_ENFORCE_EAGER` / `DFLASH_ENFORCE_EAGER`）与档位步长。先**从大到小**捕获主图确立最大 `graph_memory_pool`，后两段传入同一个 `pool=main_graph_runner.graph_memory_pool`，**激活临时显存峰值只保留一份** `[A]`。
  2. **`replay_done` 竞态防线**：[target_sampling_cuda_graph_runner.py#L102-L105](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/target_sampling_cuda_graph_runner.py#L102-L105) 与 `#L130-L131` 在**图捕获块外部**与每次 `replay()` 之后显式执行 `self.replay_done.record(current_stream)` 并赋给 `so_mask_buffer.pending_read`。这样 CPU 在复用/覆写结构化输出 host mask 缓冲前等待的是**真实重放完成事件**，而不是图内部某个失效的静态节点 `[A]`。
  3. **`slot 0 dummy` 不变量**：[block_manager.hpp#L32](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_manager.hpp#L32) 永久保留 block 0（`num_free_blocks_ = _num_blocks - 1`）；[model_runner.py#L399-L408](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L399-L408) 将占位请求绑定至 `block_table=[0]` 与 `mtp_info_write_slot=0`。CUDA Graph 补齐 batch 时写入 pad 行全部指向安全的哑槽 0，Store/Attention Kernel 跳过该槽位，**彻底避免越界写踩踏真实用户的 KV 与 MTP 状态** `[A]`。

</details>

---

### Q11. 推导 `EP64` 相对 `TP64` 通信量占比 `≤ 2.25/p` 与 `3FS 10+2 EC` `32 GPU : 1 存储机` 配比

**题目**：解释 V4.1-Flash 线上选择 `DP + EP + EPLB + ENP`（而非 `TP`）的数学依据，验算 `EP64/TP64` 通信比；并基于官方存储机 `20 × 30.73 TB = 614.6 TB raw`、10+2 EC、水位 `0.9` 与单卡 `14.4 TB` 逻辑配额推导 `GPU : 存储机` 配比。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./14_分布式推理与通信.md](./14_分布式推理与通信.md) §1.1 & §4 · [./12_KVCache与存储系统.md](./12_KVCache与存储系统.md) §1.1 & §4 `[A][B][D]`。
- **数学推导**：
  1. **`EP / TP` 通信比**：按相同全局批 $T$ 做无去重保守上界估算（详见 [./14_分布式推理与通信.md](./14_分布式推理与通信.md) 第 247 行附近）：单层 TP-$p$ 的张量切分通信量正比于 $8$，而 EP-$p$ 分摊至单卡后的通信量上界为 $18 / p$（因 V4.1-Flash `num_key_value_heads=1`，TP 还会造成 $p\times$ KV 重复）：
     $$\frac{S_{\text{EP}}^{\text{layer}}}{S_{\text{TP}}^{\text{layer}}} \le \frac{18/p}{8} = \mathbf{\frac{2.25}{p}}$$
     当 `p=64`（EP64 vs TP64）时，占比上界仅为 $\frac{2.25}{64} = \mathbf{3.52\%}$！DP+EP 通信量压至 TP 的约 1/28，且零 KV 重复 `[D]`。
  2. **`3FS 10+2 EC` 配比计算**：
     - 10+2 纠删码存储放大系数：$\frac{10 + 2}{10} = 1.2$；
     - 单存储节点可用逻辑容量：$\frac{614.6\ \text{TB} \times 0.9}{1.2} = 460.95\ \text{TB}$；
     - 支撑 GPU 数：$\frac{460.95}{14.4} = \mathbf{32.01 \approx 32\ \text{GPUs / 存储机}}$（官方推荐 `32 GPU : 1 存储机` `[B][D]`）。

</details>

---

### Q12. 对比 `NVIDIA SM100` vs `Huawei Ascend 950DT` 的 FP8 Ridge Point（`562.5` vs `216.3 FLOP/B`）、Prefill MFU 反差与 P:D 最优卡数配比

**题目**：给定 `SM100`（FP8 Dense `4,500 TF`、`HBM3e 8.0 TB/s`）与 `Ascend 950DT`（FP8 有效上限 `865 TF`、`HBM 4.0 TB/s`），计算两者的 FP8 Ridge Point，解释为何 `B_d=32 → 64` 吞吐曲线显著分化，并对照 `I/O=10:1` 与 `4:1` 不同 KV 命中率场景给出 P:D 卡数配比决策原则。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./15_性能分析与Benchmark.md](./15_性能分析与Benchmark.md) §1.1 & §2.4 & §4 `[B][C][D]`。
- **数学推导与分析**：
  1. **FP8 Ridge Point（算力墙与带宽墙拐点）**：
     - `SM100`：$\frac{4,500\ \text{TFLOPS}}{8.0\ \text{TB/s}} = \mathbf{562.5\ \text{FLOP/B}}$；
     - `Ascend 950DT`（按实测硬件上限 `865 TF`）：$\frac{865\ \text{TFLOPS}}{4.0\ \text{TB/s}} = \mathbf{216.3\ \text{FLOP/B}}$。
  2. **Decode 曲线分化与 Prefill MFU 反差**：
     - Decode `B_d` 增长时，Ascend 950DT 在 **`B_d ≈ 18~20`** 即越过 `216.3 FLOP/B` 提前进入 Compute-Bound 平台期，故 `B_d: 32 → 64` 吞吐仅增长 **`+23.4%`**（`6,795 → 8,383`）；而 SM100 直到 **`B_d ≈ 52`** 才越过 `562.5 FLOP/B`，同一区间仍近线性拉升 **`+72.8%`**（`10,421 → 18,003`）`[C][D]`。
     - 反过来在 Prefill 阶段，Ascend 950DT 因算力/带宽比更均衡、算子更易吃满有效算力（`EP8, B_p=32,768` 实测 `592 TF/NPU`，相对 865 TF 达 **68.5%** MFU）`[C]`。
  3. **P:D 最优卡数配比速查（`B_d=64`，引用 [./15_性能分析与Benchmark.md](./15_性能分析与Benchmark.md) §2.4）**`[D]`：

| 业务 I/O 比 | KV 命中率 | SM100 P:D | Ascend 950DT P:D | 典型场景 |
| :---: | :---: | :---: | :---: | :--- |
| `10:1` | `0%` | `2.05:1` | `2.69:1` | 一次性长文档总结 / RAG |
| `10:1` | `50%` | `1.02:1` | `1.35:1` | 轻度复用 Agent |
| `10:1` | `80%` | `0.41:1` | `0.54:1` | 高命中多轮 Agent（72h TTL） |
| `4:1` | `0%` | `0.82:1` | `1.08:1` | 常规对话 / 中等代码生成 |
| `4:1` | `50%` | `0.41:1` | `0.54:1` | 常规多轮对话 |
| `1:1` | `0%` | `0.20:1` | `0.27:1` | 长思维链推理（Reasoning） |

- **工程结论**：线上常见经验线 **`1:1`（`64P + 64D`）** 恰好落在中等 I/O 比与中等命中率区间；KV 命中率每提高到 `80%`，Prefill 卡需求按 `(1 - hit)` 骤降，必须动态重平衡 P:D 池配比 `[D]`。

</details>

---

### Q13. 估算 `SharedTorchMemoryPool (8 GiB)` 多图帧容量与 `XGrammar` `16,160 B/row` 位图开销

**题目**：给定 `deepseek-recipe` 的 `ImageTokenSpec`（`patch_size=14`、`downsample_ratio=3`、单图 `max_token_count=1024`）及 V4.1-Flash 词表 `vocab_size=129,280`，求单帧正方形最大像素边长、裸 RGB uint8 字节数、`8 GiB` 共享内存池约可并发驻留的帧数；再算 `XGrammar` 每行位图字节数及其相对 FP32 logits 的比例，并说明如何防 `CVE-2025-32381` DoS。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./18_协议层多模态与约束解码全链路.md](./18_协议层多模态与约束解码全链路.md) §1.5 · [`token_spec.rs#L50-L92`](https://github.com/deepseek-ai/deepseek-recipe/blob/935817c66f5d6e64838f419692545f06787e485f/deepseek-recipe-core/src/multimodal/token_spec.rs#L50-L92) · [`compiler.py#L17-L29`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/structure_output/compiler.py#L17-L29) `[A][C][D]`。
- **数学推导**：
  1. **单图视觉网格上限**：$1024$ token 若取正方形为 $32 \times 32$ 合并后 token，按 `downsample_ratio=3` 还原为 $96 \times 96$ patch；按 `patch_size=14` 计得 $96 \times 14 = 1344$（考虑到 1D/边界对齐取 `31×31` 网格 → $31 \times 3 \times 14 = \mathbf{1,302\times 1,302\ \text{px}}$，对齐单图模板）。
  2. **裸 RGB 帧大小与 8 GiB 池容量**：
     $$1302 \times 1302 \times 3\ \text{B} = 5,085,612\ \text{B} \approx 4.85\ \text{MiB/帧}$$
     $$\frac{8 \times 1024\ \text{MiB}}{4.85\ \text{MiB/帧}} \approx \mathbf{1,689\ \text{帧（工程约 1,680 帧，含元信息对齐）}}$$
  3. **`XGrammar` 位图字节与占比**：
     $$\left\lceil \frac{129,280}{32} \right\rceil \times 4\ \text{B} = 4,040 \times 4 = \mathbf{16,160\ \text{B/row}}$$
     相对 FP32 logits（$129,280 \times 4 = 517,120\ \text{B/row}$）占比仅为 $\frac{1}{32} = \mathbf{3.125\%}$ `[D]`。
- **工程结论**：`SharedTorchMemoryPool` 传句柄而非裸张量消除 Pickle/IPC 拷贝；线上启用 XGrammar 缓存时必须设 `DEEPINFER_XGRAMMAR_CACHE_LIMIT_BYTES` 正数上限（并保留 `DEEPINFER_XGRAMMAR_DISABLE_CACHE` 作为 kill switch）防止异构 Schema 打爆内存（`CVE-2025-32381`）`[A][C]`。

</details>

---

### Q14. 对比 SM100 CUDA 与 Ascend 950DT 在 `TileKernels` 算子实现及 `DeepEP` 栈上的双端范式差异

**题目**：以 `apply_token_bitmask_tl` 与 `engram_sinkhorn` 为例，从访存模型、流水原语与分支控制三方面对比 `SM100 CUDA` vs `Ascend 950DT` 实现策略，并解释为何 `DeepEP` 与 `DeepEP-Ascend` 在底层通信底座上分化。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./09_TileLang与TileKernels.md](./09_TileLang与TileKernels.md) · [./14_分布式推理与通信.md](./14_分布式推理与通信.md) · [./18_协议层多模态与约束解码全链路.md](./18_协议层多模态与约束解码全链路.md) · [`engram_sinkhorn_asc.py#L7-L86`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_asc.py#L7-L86) `[A][B]`。
- **双端范式对照**：
  1. **CUDA（SIMT + 稀疏条件写）**：高并发线程束配合 `T.pdl_sync()` 与上游 kernel 重叠；在 `apply_token_bitmask_tl` 中采用 `if (word & bit) == 0: logits = -inf` 稀疏写，宽松约束下合法 token **零 HBM 写回**以压低写带宽；同时在 `engram_sinkhorn` 实测发现 `use_pdl=True` 反而慢 `≥2 μs`，故显式关掉 `[A]`。
  2. **Ascend 950DT（显式 UB 流水 + 无分支 SIMD）**：采用 `T.Persistent` + 多级 UB 缓冲（`4-stage` / `7-stage`）隐藏 GM DMA 延迟，配合 `with T.SimdVF():` 64-lane 向量指令做无分支 `vsel(vals, -inf, allowed)` 整块写回，最大化跑满 Vector Core 吞吐 `[A]`。
  3. **通信双栈**：NVIDIA 侧 `DeepEP V2.6` 依托 NCCL `≥ 2.32.3` GIN `GDAKI` 支持单边 RDMA GET（Engram 放 Host DRAM）；Ascend 侧 `DeepEP-Ascend` 基于 UB/HCOMM，且 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE` 在 `ascend` 平台被强制置 `True` `[A]`。
- **工程结论**：跨平台算子库切忌「一行 IR 盲目通吃」，必须在统一 Python 分发契约下按硬件微架构分别设计稀疏条件写 vs 无分支 UB 向量流水 `[A]`。

</details>

---

### Q15. 定量推导 `Sinkhorn-Balanced`（Algorithm 1）为 `196.61B` Engram 表节省的优化器显存，并说明 Head-wise Muon 动机

**题目**：给定 Engram 总参数 `196,613,849,600`，对比标准 FP32 AdamW（维护 FP32 `m_t` 与 `v_t`）与 Sinkhorn-Balanced Momentum（无 `v_t`，动量可存 BF16）的优化器状态显存差异；并说明为何 Attention 的 Query/Key 权重采用 **Head-wise Muon** 而非全局 Muon。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./19_训练架构与异步后训练基础设施.md](./19_训练架构与异步后训练基础设施.md) §3.1 & §4.1 & §6.1 · [`engram_sinkhorn_cuda.py#L71-L143`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_cuda.py#L71-L143) `[A][B][D]`。
- **数学推导**：
  1. **标准 AdamW 优化器状态**：
     - FP32 `m_t`：$196.61\text{B} \times 4\ \text{B} \approx 732.45\ \text{GiB}$；
     - FP32 `v_t`：$196.61\text{B} \times 4\ \text{B} \approx \mathbf{732.45\ \text{GiB}}$；
     - 合计 **`1,464.90 GiB`**（还不计主权重副本）。
  2. **Sinkhorn-Balanced Momentum**：
     - **彻底省去二阶矩 `v_t`（立省 `732.45 GiB`）**；若 `M_t` 以 BF16 存储，仅占 **`366.22 GiB`**，相对 FP32 AdamW 优化器状态骤降 **75%**；
     - 工程上 `engram_sinkhorn_step_kernel_cuda` 仅维护一维 `row_scale` 与 `col_scale` 向量并把行归一化与 per-CTA 列平方和融合为一趟访存，免去 `K=11` 次全矩阵写回；通过固定形状 `col_sumsq_partial[pid, :]` 替代 `atomicAdd` 保证确定性 `[A][B]`。
  3. **Head-wise Muon 动机**：不同注意力头（如局部 SWA 头 vs 全局检索头）梯度尺度与奇异值谱高度异构；若把整个 Q/K 投影拼成单一矩阵做 Muon 正交化，主头会支配预条件器方向，按 head 独立预条件化才能保护小头更新 `[B]`。

</details>

---

### Q16. 推导 `DualPipe` vs `DualPipeV` 气泡公式，并解释 CSA2 Shadow Indexers 跨阶段梯度聚合

**题目**：给定偶数流水阶段数 $PP = 8$、前向 chunk 耗时 $F$、完整反向耗时 $B$、权重反向耗时 $W$、重叠组合 chunk 耗时 $F\&B$，比较 `1F1B`、`ZB1P`、`DualPipe` 与 `DualPipeV` 的气泡、参数倍数、激活倍数与所需设备数；当 CSA2 的源层（`L20`）与消费层（`L24/28/32/36`）跨 PP stage 时，训练引擎如何保持梯度与语义无损？

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./19_训练架构与异步后训练基础设施.md](./19_训练架构与异步后训练基础设施.md) §3.3 & §6.2 · [`DualPipe/README.md#L24-L36`](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/README.md#L24-L36) · [`dualpipev.py#L288-L345`](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/dualpipev.py#L288-L345) `[A][B]`。
- **定量对比（$PP=8$ 代入）**：
  - `1F1B`：气泡 $7(F+B)$，参数 `1×`，激活 $8$，设备 `8`；
  - `ZB1P`：气泡 $7(F+B-2W)$，参数 `1×`，激活 $8$，设备 `8`；
  - `DualPipe`：气泡 $\mathbf{3(F\&B+B-3W)}$，参数 `2×`，激活 $9$，设备 `8`；
  - `DualPipeV`（切半 V 型）：气泡同为 $\mathbf{3(F\&B+B-3W)}$，参数 `2×`，激活 $9$，但仅需 **`4` 台设备（$PP/2$）** `[A]`。
- **CSA2 跨阶段训练三件套**（Tech Report `§3.1.2`）：
  1. **Shadow Indexers**：每个参与共享的 PP stage 持有轻量可执行副本，**单一逻辑 owner** 负责优化与 checkpointing，副本间通过参数同步与梯度聚合维持一致；
  2. **Pipeline Payload Extensions**：把共享的 Main KV、Indexer K 与稀疏路由索引挂进既有 P2P 通道并按 CP 一致分片；
  3. **Micro-batch 级共享状态生命期**：跨前向、重计算与反向追踪状态，直到最后消费层结束立刻释放 `[B]`。

</details>

---

### Q17. 从 `Appendix C` Eqs. 9–17 严格推导 `1–100` 可控推理强度的仿射最优长度律

**题目**：给定奖励惩罚 $r_{\text{len}}(\ell, b) = -\min(C_{\max},\, k(b)\ell/L_{\text{norm}})$，其中 $k(b)=k_0 \exp(-(b-b_{\min})/\tau)$。在未触发截断 $C_{\max}$ 且题目 $x$ 的边际解题概率增益局部满足 $p'_x(\ell) \approx a_x e^{-\ell/s_x}$ 的假设下，推导最优推理长度 $\ell^*_x(b)$ 对努力度 $b$ 的函数关系，并说明为何不采用线性衰减惩罚 $k(b)$。

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./19_训练架构与异步后训练基础设施.md](./19_训练架构与异步后训练基础设施.md) §4.4 · [`dsv41.rs#L21-L30`](https://github.com/deepseek-ai/deepseek-recipe/blob/935817c66f5d6e64838f419692545f06787e485f/deepseek-recipe-encoding/src/v4/dsv41.rs#L21-L30) `[A][B]`。
- **数学推导**：
  1. 最大化期望回报 $J_x(\ell, b) = p_x(\ell) - k(b)\frac{\ell}{L_{\text{norm}}}$，求导得一阶最优性条件：
     $$p'_x(\ell^*) = \frac{k(b)}{L_{\text{norm}}} = \frac{k_0}{L_{\text{norm}}} \exp\!\left(-\frac{b - b_{\min}}{\tau}\right)$$
  2. 代入局部指数边际收益 $p'_x(\ell^*) \approx a_x e^{-\ell^*/s_x}$ 并两边取自然对数：
     $$-\frac{\ell^*}{s_x} + \log a_x = \log\frac{k_0}{L_{\text{norm}}} - \frac{b - b_{\min}}{\tau}$$
  3. 整理得**仿射最优推理长度**：
     $$\ell^*_x(b) \approx s_x \log(a_x L_{\text{norm}}) - s_x \log k_0 + \frac{s_x}{\tau}(b - b_{\min})$$
     故 $\ell^*_x(b_2) - \ell^*_x(b_1) \approx \frac{s_x}{\tau}(b_2 - b_1)$ `[B]`。
- **工程结论**：若 $k(b)$ 改用线性衰减，取对数后出现 $-\log(1 - c b)$ 非线性陡坡，会导致高努力度区间失控拉长而低努力度区间过于钝化；指数惩罚配合 `(x, b)` 同努力度子组 GRPO 优势归一化，使 `1..100` 均匀刻度与 `low=50 / high=75 / max=100` 预设天然呈现平滑、题目难度自适应（正比于 $s_x$）的长度伸缩 `[B]`。

</details>

---

### Q18. 梳理异步 RL / `>40` 教师 OPD 与 `DEEPINFER_BATCH_INVARIANT=1` 的端到端因果闭环

**题目**：在 Colocated 异步 RL 与 `>40` 异构教师全词表 OPD 中，系统面临哪四大稳定性威胁（组尾长尾、路由跳变、长度偏置、策略陈旧）？分别用什么机制化解？为什么必须同时打开 `DEEPINFER_BATCH_INVARIANT=1` 并关闭 `DEEPINFER_ENABLE_MTP_VARLEN=0`？

<details>
<summary>点击查看完整推导与源码锚点</summary>

- **跨章与源码锚点**：[./19_训练架构与异步后训练基础设施.md](./19_训练架构与异步后训练基础设施.md) §7.2 & §9.2 · 本附录 §3.6 · [`DeepInfer/README.md#L27-L28`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L27-L28) `[A][B][D]`。
- **四大威胁与解法闭环**：
  1. **指标振荡与组尾长尾**：放弃 Batch-level（剧烈振荡）和 Prompt-level（等最慢样本），改用 **Sample-level Dispatch**——凑满 GRPO 组大小立即派发下一题 `[B]`。
  2. **跨 checkpoint 专家路由跳变**：Rollout 在任意 Token 边界挂起并持久化 KV + 路由（零重 Prefill），Trainer 直接使用 **Concatenated Routing-Replay** 拼接历史分段路由，绝不在新 checkpoint 下重算 `[B]`。
  3. **Length Bias（短样本偏置）**：施加 **per-dataset 并发上限**，并在 warmup 至稳态分布期间**主动丢弃早返回的一批短样本** `[B]`。
  4. **Off-Policy Staleness（策略陈旧）**：调度层限制最大 off-policy 比例 + 损失层 **Token-level Staleness Loss Masking**；终阶段 OPD 在不排空在途样本前提下热更配方与 `>40` 教师集合 `[B]`。
- **批不变性五处护栏作用**：异步 Rollout 的 batch 组合高度动态随机，若不开启 `DEEPINFER_BATCH_INVARIANT=1`（协同锁住 `runtime_config.py`、`attn.py`、`v41f_projections.py`×2 与 `userbuffer.py` `allow_multiple_reduction=False`）并互斥关闭 `MTP_VARLEN=0`，动态合批导致的浮点归约漂移会叠加成伪 off-policy 噪声，严重污染重要性采样比与 KL 估算 `[A][D]`。

</details>

---

## 5. 生产上线检查表与证据分级速查

### 5.1 上线前红线 Gate（12 项必检）

- [ ] **调度流水**：确认已显式设置 `DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1`（默认 `False` 会白丢 ZOS 收益）。
- [ ] **YoCo 安全下界**：开启 `mask`/`compact` 时确认 `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS >= 128 + DEEPINFER_MAX_BACKTRACKING_TOKENS`（推荐 `140`）。
- [ ] **确定性回归**：执行评测/回归对比时强制 `DEEPINFER_BATCH_INVARIANT=1 DEEPINFER_ENABLE_MTP_VARLEN=0`；确认未误开 `DEEPINFER_FORCE_LOAD_BALANCE=1`。
- [ ] **MTP DP 同步一致性**：全集群所有 rank 必须配置相同的 `DEEPINFER_MTP_DP_SYNC_ALGORITHM`，且 `DFLASH_CONFIDENCE_HEAD_TEMPERATURE` 元组长度与 `USE_NEXTN_DECODE` 严格相等。
- [ ] **异构存储平台检查**：Ascend 950DT 环境知悉 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE` 会被强制置 `True`，显存预算须额外预留 `183.11 + 5.72 GiB`。
- [ ] **CUDA Graph 卫生**：确认 `ENFORCE_EAGER=0`、`DISABLE_SYNC_GUARD=0`（线上严禁关同步守卫）。
- [ ] **通信底座基线**：确认 DeepEP V2.6 部署环境基于 NCCL GIN（不再寻找已移除的 NVSHMEM 配置）。
- [ ] **冷启动加速**：为集群挂载持久化 `DEEPINFER_JIT_CACHE_DIR` 与 `DEEPINFER_DECODE_PERF_CACHE_DIR`。
- [ ] **3FS 存储配比**：确认 `10+2 EC` 存储集群按 `32 GPU : 1 存储机`（`20×30.73 TB`）以上规格预留余量并开启 `gc_worker`。
- [ ] **P:D 弹性配比**：监控实时 `I/O 比` 与 `KV Cache 命中率`，按 §4 Q12 配比表动态伸缩 Prefill/Decode 池。
- [ ] **协议与 XGrammar 安全**：确认 `DEEPINFER_XGRAMMAR_CACHE_LIMIT_BYTES` 已设正数上限防 `CVE-2025-32381` DoS，多模态高并发场景开启 `DEEPINFER_USE_MULTIMODAL_POOL=1`。
- [ ] **异步 RL 驻留与确定性**：RL Rollout 期确认 Engram 常驻 GPU HBM（防 Host 内存碎片 OOM）并同时锁死 `DEEPINFER_BATCH_INVARIANT=1 DEEPINFER_ENABLE_MTP_VARLEN=0`。

### 5.2 证据分级定义表（与全书对齐）

| 标签 | 含义 | 本附录典型来源 |
| :---: | :--- | :--- |
| `[A]` | 官方源码 / 配置直接证实（附锁定 SHA 永久链接与行号） | `environ.py` 62 项变量、`hc.py`、`token.cuh`、`common_parts.cuh`、`config.h` |
| `[B]` | 官方技术报告 / 模型卡 / README 原文 | DeepEP V2.5 移除 NVSHMEM 说明、3FS `10+2` EC 配比、技术报告硬件参数 |
| `[C]` | 第三方实测或社区公开资料 | Ascend 950DT / SM100 实测吞吐拐点与 Prefill MFU 对比 |
| `[D]` | 基于一手参数与硬件模型的数学推导 / 解析估算 | `890 B/tok`、`183.11 GiB`、`EP/TP ≤ 2.25/p`、`562.5` vs `216.3 FLOP/B`、P:D 表 |
| `[U]` | 当前公开资料无法核验（绝不编造） | 闭源线上完整 EPD 控制面、特定数据集 DSpark 实测接受率明细等 |

---

> **全书结语**：至此，《DeepSeek-V4.1-Flash 架构与底层推理系统源码导读教材》（[00](./00_总览与技术地图.md)–[19](./19_训练架构与异步后训练基础设施.md) + [00B](./00B_全栈因果地图与单请求解剖标本.md) + 本附录，共 22 篇、21 仓锁仓）全部完成。愿每位读者都能从**一行公式、一个字节对齐、一条 PTX 指令、一张 CUDA Graph、一次异步抢占**出发，亲手驾驭现代大规模训练与推理系统。
