# 第 01 章：DeepSeek-V4.1-Flash 模型架构全景与源码导读

> **证据分级约定**：本章所有关键论断、超参数与源码行为均附来源等级标注——`[A]` 官方源码/配置证实（附带锁定 Commit SHA 的永久链接与行号）；`[B]` 官方技术报告/模型卡证实（附页码/节号）；`[C]` 第三方资料；`[D]` 基于一手的工程推导或解析估算；`[U]` 当前快照无法直接验证。
>
> **一手代码基准（源自 `sources/commits.json`）**：
> - `HF:DeepSeek-V4.1-Flash`：`314113f8a7dadb388215396ba5fbee2c610a04d6`
> - `DeepInfer`：`cdd32f0ce5827ccdb817745d961d27c5353ec61e`
> - 官方技术报告：`DeepSeek_V41_Tech_Report.txt`（*DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*, 2026）

---

> **系统定位锚（Macro ↔ Micro）**  
> - **全栈坐标与上下游**：`L1 · 模型算法架构` · 上游 [00 总览与技术地图](./00_总览与技术地图.md) / [00B 因果地图](./00B_全栈因果地图与单请求解剖标本.md) → **本章** → 下游 [02 CED 与 Attention](./02_CED与Attention.md) · [03 MoE](./03_MoE与专家路由.md) · [04 Engram/mHC](./04_Engram与mHC.md) · [05 DSpark](./05_DSpark推测解码.md)  
> - **服务的因果主链**：`C1` / `C3` / `C7`（详参 [00B §3](./00B_全栈因果地图与单请求解剖标本.md)）  
> - **128K 统一标本账单**：贯穿 `S3`（ViT 1,024 图 token）与 `S5`（Causal Encoder `L0–L19` 8B 激活）及 `S10–S16`（Decode 40L 16B + DSpark 3L）；精确账本为 **551.88B 骨干 + 196.61B Engram 表 + 14.23B DSpark + 0.49B ViT** `[A][B]`。  
> - **反事实雪崩（缺省/写坏后果）**：若错把 40L CED 当成传统 40L Decoder-Only 或混用 V3（671B/256 专家）参数，整本书的 KV 字节、EP 显存切分与 Prefill 算力估算会全盘错位。

## 1. 本章技术目标

读完本章后，你应能够从**模型架构师**、**算子/内核工程师**和**推理系统工程师**三个视角，精确回答以下问题：

1. **全景拓扑**：DeepSeek-V4.1-Flash 的 40 层 Causal Encoder-Decoder（CED）如何与 DeepSeek-ViT、Engram 条件记忆（层 `[1, 14]`）、Single-Pass mHC（4 路残差流）、CSA2 三模式（Full / Reindex / Reuse）、层级稀疏索引器（Hierarchical Sparse Indexer）和 DSpark（3 层草稿头）拼装成一个支持 **1M tokens** 上下文的原生多模态 MoE 系统？
2. **参数与算力账本**：如何从 `config.json` 与源码出发，**精确核对** 552B 骨干参数、196B Engram 参数、Prefill 8B 激活 vs Decode 16B 激活，以及 **890 bytes/token** Global KV Cache 的每一字节来源？
3. **张量与量化契约**：模型从像素/Token ID 到最终 Logits 的每一步张量形状、dtype 与量化格式是什么（`fp8` 32×32 `ue8m0`、路由专家 `fp4`、主 KV `fp4` E2M1 + `e4m3`/16、Indexer K `fp4` + `ue8m0`/32、`wo_a` 在参考实现与生产引擎间的精度差异）？
4. **多模态链路**：DeepSeek-ViT（32 层、hidden=1024、2D-RoPE、线性 PatchEmbed）与 3×3 pixel-unshuffle + 两层 MLP Projector 如何将变分辨率图像编码为 LLM 序列中的 visual spans？
5. **参考实现 vs 生产引擎**：Hugging Face `inference/model.py` 极简参考实现与 `DeepInfer` 生产引擎（`deepseek.py`、`deepseek_vl.py`、`decoder_layer.py`、`v4_modules/*`）之间有哪些关键工程差异（YOCO prefill 截断、Mirror CP、Mega-mHC、Engram Host/GPU 放置与异步预取、融合投影算子、DFlash CUDA Graph）？
6. **源码与论文核对**：明确区分技术报告表述与源码真实实现之间的细微差异，杜绝与 DeepSeek-V3/V4 参数或结构混淆。

---

### 1.2 Infra 工程师 60 秒速查卡（Architecture Cheat Sheet）

| 维度 | 核心内容（锁定快照实证 `[A][B][D]`） |
| :--- | :--- |
| **核心不变量（Invariants）** | • 主干固定 **`40` 层**（`L0..L19` Encoder / `L20..L39` Decoder）+ **`3` 层** DSpark（`L40..L42`, `mtp.*` 命名空间），全部 `43` 层均为 **MoE + Single-Pass mHC（`hc_mult=4`）**，无独立 Dense MLP 层 `[A]`。<br>• Global KV **仅 `4` 层持久化**：`kv_source_layer_ids = [2, 8, 14, 20]`（Encoder `m=2`, Decoder `m=1`），有效槽位系数 `α = 3×0.5 + 1 = 2.5` `[A]`。<br>• Indexer **仅 `8` 层**：`[2, 8, 14, 20]` Full + `[24, 28, 32, 36]` Reindex（在 `L20` 产出的 `2048×8 = 16,384` 候选池内重选 Top-512）；其余 **`30/40 = 75%`** 为极简 Reuse 层 `[A][B]`。<br>• Engram 固定插在 **`L1, L14` 前**，哈希只依赖 `input_ids`，图像 span 标 `DEAD = -1` 且门控强制清零 `[A]`。<br>• DSpark 输入必须是 **`L37, L38, L39` 进入 Block 前的 4 路残差均值** `h.mean(dim=2)`（非层输出）[A]。 |
| **参数 / 激活 / 字节速查** | • **参数账本**：Backbone **`551.88B`**（含路由专家 `543.58B` + 非路由/Embed/Head/`engram_proj` `8.30B`）+ Engram 表 **`196.61B`**（`183.11 GiB` FP8 Host DRAM + `5.72 GiB` UE8M0/32 SF HBM）+ DSpark **`14.23B`** + ViT/Aligner **`0.485B`** = **`763.21B`** `[A][D]`。<br>• **单 Token 激活**：Prefill **`7.89B ≈ 8B`**（含 Embed `8.55B`）；Decode **`16.13B ≈ 16B`**（含 Embed `16.79B`）[A][D]。<br>• **KV 字节账本**：Global KV = **`890 B/tok`**（`2.5 × (288 B Main FP4/e4m3-16 + 68 B Indexer MXFP4/ue8m0-32)`）；SWA KV = **`528 B/tok/layer`**（FP8 + ue8m0/32，`40L × 128 = 2.58 MiB/seq` 定长）[A][B][D]。<br>• **算力账本**：线性层 Prefill `15.79` / Decode `32.26` GFLOPs/tok；核心稀疏注意力恒定 `3.22` GFLOPs/tok；Indexer 在 64K / 1M 下分别为 `1.88` / `22.01` GFLOPs/tok `[D]`。 |
| **关键配置键与环境变量** | • **`config.json`**：`compress_ratios` (len=43)、`kv_source_layer_ids=[2,8,14,20]`、`index_source_layer_ids=[2,8,14,20,24,28,32,36]`、`candidate_source_layer_id=20`、`engram_layer_ids=[1,14]`、`scoring_func="sqrtsoftplus"`、`swiglu_limit=10.0`、`dspark_block_size=5`、`max_image_tokens=1024` `[A]`。<br>• **`DeepInfer` (`environ.py`)**：`DEEPINFER_ENGRAM_FORCE_GPU_STORAGE`（NVIDIA 默认 `False` 放 Host DRAM；`DEEPINFER_ACCELERATOR=ascend` 自动置 `True`）、`DEEPINFER_ENGRAM_PAD_TOKEN`（默认 `2`）、`DEEPINFER_INDEX_ATTN_MEMORY_LIMIT`（默认 `10 GiB`）、`DEEPINFER_USE_NEXTN_DECODE`（默认 `5`，`0` 关闭投机）、`DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE`（默认 `1.0`）、`DEEPINFER_ENFORCE_EAGER` / `DEEPINFER_DFLASH_ENFORCE_EAGER` `[A]`。<br>• **拓扑陷阱键**：`yoco_swa_share_hidden`（`yoco.py#L39` 默认 `True`，部署 V4.1F 需按配置核验）`[A]`。 |
| **主瓶颈象限** | • **短/中上下文 Decode（≤ 64K）**：**Memory-Bound（MoE 权重带宽）** → 靠 MXFP4 专家 + Single-Pass mHC（`10d`）+ DSpark 投机摊薄。<br>• **超长上下文 Decode（256K–1M）**：**Indexer 线性项抬升** → `L2,8,14,20` 4 个 Full Indexer 在 1M 下达 `21.47 GFLOPs/tok`（~38% 总算力），`L24..36` 靠层级候选池锁在 `0.54G`。<br>• **长程多轮 Prefill**：**未命中后缀算力 + SSD→HBM KV 传输** → CED 减半计算 + `890 B/tok` 4× 瘦身 + SWA Bounded Replay。<br>• **多模态高分图**：**动态网格缩放与前缀缓存** → `1344×1344` 含分隔符超 1024 tokens，实际缩至 `1302×1302`；`DeepInfer` 走 GPU `rgb_pad_to_patches` + `_split_cached_prefix`。 |
| **必读 Top-3 源码永久链接** | 1. **全局拓扑与超参**：[HF config.json#L60-L169](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L60-L169)<br>2. **参考全模型前向**：[HF inference/model.py#L1244-L1285](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1244-L1285)（`Transformer.forward`）<br>3. **生产主干与 YOCO**：[DeepInfer deepseek.py#L119-L272](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L119-L272)（搭配 `FlashMLA` SM100/SM103 + `dav-3510` 与 `DeepEP` V2.6 NCCL GIN `GDAKI`） |

---

## 2. 架构图与文字解读

### 2.1 图 1：DeepSeek-V4.1-Flash 整体架构图

```mermaid
%% arch: architecture-ced
flowchart TB
    subgraph IN["① 输入与嵌入"]
        direction LR
        TXT["文本 Token IDs"] --> TOK["ParallelEmbedding<br/>129,280 × 5120"]:::model --> MERGE["合并图像嵌入"] --> HC["扩展为 4 路残差流"]
        IMGE["图像嵌入<br/>（见下图）"]:::muted --> MERGE
        TXT --> NG["N-gram 哈希<br/>供 Engram 查表"]:::mem
    end

    subgraph ENC["② Causal Encoder · L0–L19 · Prefill 激活约 8B"]
        direction LR
        L01["L0–L1<br/>纯 SWA"]:::model --> G1["L2–L7<br/>CSA2 · m=2"]:::model --> G2["L8–L13<br/>CSA2 · m=2"]:::model --> G3["L14–L19<br/>CSA2 · m=2"]:::model
        E0["Engram #0"]:::mem -.-> L01
        E1["Engram #1"]:::mem -.-> G3
    end

    subgraph BRIDGE["③ CED 桥接"]
        direction LR
        H20["Encoder 输出 H_20"] --> DKV["L20 Global KV<br/>FP4 Main KV + Indexer K"]:::key --> CAND["候选池<br/>2048 块 × 8 = 16,384"]:::mem
        H20 --> REP["Prefill：只重放<br/>最近 128 tok"]:::key
    end

    subgraph DEC["④ Decoder · L20–L39 · Decode 激活约 16B"]
        direction LR
        D0["L20–L23<br/>Full + Reuse"]:::model --> D1["L24–L39<br/>4 组 Reindex + Reuse"]:::model
        CP["在候选池内<br/>重选 Top-512"]:::muted -.-> D1
    end

    subgraph OUT["⑤ 输出头"]
        direction LR
        COL["折叠 4 路残差流"] --> NORM["Final RMSNorm"] --> HEAD["LM Head<br/>5120 → 129,280"]:::model --> SAMP["采样"]
    end

    IN --> ENC --> BRIDGE --> DEC --> OUT

    classDef model fill:#3b82f622,stroke:#3b82f6
    classDef mem fill:#10b98122,stroke:#10b981
    classDef key fill:#ef444422,stroke:#ef4444,stroke-width:2px
    classDef muted fill:#64748b14,stroke:#64748b,stroke-dasharray:4 3
```

视觉分支与 DSpark 草稿头（上图之外的两条旁路）：

```mermaid
%% arch: architecture-branches

flowchart TB
    subgraph VIS["视觉分支 · DeepSeek-ViT（独立于 LLM 主干）"]
        direction LR
        IMG["图像 RGB"] --> PATCH["PatchEmbed<br/>patch = 14"] --> VIT["32 层 ViT<br/>hidden = 1024"]:::model --> UNSHUF["3×3 Pixel-Unshuffle"] --> PROJ["2 层 MLP<br/>→ 5120"]:::model
    end

    subgraph DSP["DSpark 草稿头 · L40–L42"]
        direction LR
        TGT["取 L37–L39<br/>注意力输入"] --> DPROJ["main_proj<br/>15,360 → 5120"] --> DBLK["3 层 DSparkBlock<br/>纯 SWA + MoE Top-3"]:::engine --> DHEAD["Markov 头<br/>+ 置信度头"]:::engine --> DOUT["5 个草稿 Token<br/>交主模型验证"]:::key
    end

    VIS ~~~ DSP

    classDef model fill:#3b82f622,stroke:#3b82f6
    classDef engine fill:#06b6d422,stroke:#06b6d4
    classDef key fill:#ef444422,stroke:#ef4444,stroke-width:2px
```

### 2.2 逐层拓扑展开与文字解读

DeepSeek-V4.1-Flash 的语言主干固定为 **40 层**（零基索引 `L0..L39`），后接 **3 层 DSpark**（逻辑索引 `L40..L42`，检查点命名空间仍沿用 `mtp.*`），所有 43 层均采用 `DeepSeekMoE` 作为 FFN、均启用 4 路 `Single-Pass mHC` 残差流 `[A][B]`。其注意力配置由 `compress_ratios`（长度 43）、`kv_source_layer_ids = [2, 8, 14, 20]`、`index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]` 和 `candidate_source_layer_id = 20` 唯一决定 `[A]`（[config.json#L60-L127](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L60-L127)）：

| 区域 | 层索引 | 层数 | `compress_ratio` | CSA2 静态模式 | 挂载模块 / 特殊职责 | 局部注意力 |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **Encoder（前 2 层）** | `L0, L1` | 2 | `0` | 纯 SWA | **L1 前挂载 Engram #0**（98.31B 参数表） `[A]` | SWA `win=128`（base `rope_theta=10000`, 无 YaRN） |
| **Encoder 组 1** | `L2` / `L3..L7` | 1 + 5 | `2` | `Full` / `Reuse` | `L2` 产出 2:1 压缩 Main KV + Indexer K + Top-512 索引；`L3..L7` 全部复用 `[A]` | SWA `win=128`（`compress_rope_theta=160000`, YaRN `16×`） |
| **Encoder 组 2** | `L8` / `L9..L13` | 1 + 5 | `2` | `Full` / `Reuse` | `L8` 产出新一批 2:1 压缩 Main KV + Indexer K + Top-512 索引 `[A]` | 同上 |
| **Encoder 组 3** | `L14` / `L15..L19` | 1 + 5 | `2` | `Full` / `Reuse` | **L14 前挂载 Engram #1**（98.31B 参数表）；`L14` 产出最后一批 Encoder 压缩 KV/索引 `[A]` | 同上 |
| **Decoder 组 0** | `L20` / `L21..L23` | 1 + 3 | `1` | **`Full (CandidateSrc)`** / `Reuse` | **唯一** Decoder KV 源层，从 `H_20` 投影未压缩（`m=1`）Main KV + Indexer K；同时构建 `2048×8=16384` 共享候选块池 `[A][B]` | SWA `win=128`（`compress_rope_theta=160000`, YaRN `16×`） |
| **Decoder 组 1** | `L24` / `L25..L27` | 1 + 3 | `1` | `Reindex` / `Reuse` | `L24` 复用 `L20` 的 Main KV 与 Indexer K，仅在 16,384 候选池内重算 Top-512 `[A][B]` | 同上 |
| **Decoder 组 2** | `L28` / `L29..L31` | 1 + 3 | `1` | `Reindex` / `Reuse` | 同 `L24..L27` `[A]` | 同上 |
| **Decoder 组 3** | `L32` / `L33..L35` | 1 + 3 | `1` | `Reindex` / `Reuse` | 同 `L24..L27` `[A]` | 同上 |
| **Decoder 组 4** | `L36` / `L37..L39` | 1 + 3 | `1` | `Reindex` / `Reuse` | 同 `L24..L27`；同时提取 `L37, L38, L39` 的 **Attention 输入均值** 喂给 DSpark `[A]` | 同上 |
| **DSpark 草稿头** | `L40..L42` | 3 | `0` | 纯 SWA | 每层 128 路由专家（激活 3）+ 1 共享专家；`L42` 接 Markov Head (`rank=256`) + Confidence Head `[A]` | SWA `win=128`（无全局分支） |

> **关键设计直觉**：整个 40 层主干里，**只有 4 层真正存储 Global KV**（Encoder 的 `L2, L8, L14` 压缩率 2，Decoder 的 `L20` 压缩率 1），**只有 4 层做全序列 Indexing**，**4 层只在 16,384 候选池内做常数成本 Reindex**，其余 **30 层（占 40 层的 75%）处于极简 Reuse 模式**（仅计算本层 `Q`、本层 `SWA KV` 与稀疏核心注意力）`[A][B]`（报告 p.18–19 §3.2 指出 Reuse 层在融合后仅需 Prefill **15 个 kernel**、Decode **11 个 kernel** `[B]`）。

---

## 3. 原理解释

### 3.1 40 层 Causal Encoder-Decoder（CED）：非对称设计的动机与职责划分

长程智能体（long-horizon agent）工作负载的典型特征是**极重输入（input-heavy）、高频工具调用与前缀复用** `[B]`（报告 p.1, p.9 §2.2）。传统对称 Decoder-only Transformer 在 Prefill 阶段必须为全部 `N` 个 Prompt token 跑完所有 `L` 层；即使 KV Cache 命中率高，未命中后缀或工具输出仍消耗大量 Prefill 算力。

CED 受 YoCo（Sun et al., 2024）启发，将 40 层主干硬性切分为职责不对等的两半 `[B]`（报告 p.9 §2.2）：

- **Causal Encoder（`L0..L19`，20 层）**：负责对输入序列进行完整的逐层因果语义编码，维护自身的 3 组压缩率 `m=2` 的 Global KV（`L2, L8, L14`）与逐层 SWA KV；同时在 `L1`、`L14` 处接入两大 Engram 静态记忆模块。在 Prefill 时，**绝大多数 Prompt token 的计算到此终止**。
- **Decoder（`L20..L39`，20 层）**：**Global KV 不再取自各自层隐状态 `H_l`，而是直接从 Encoder 末层隐状态 `H_{L/2}`（即 `H_20`）投影得到** `[B]`（报告 p.9 Eq. (1)）。同时，V4.1-Flash 在 Decoder 全部 20 层间更进一步共享 `L20` 这一份未压缩（`m=1`）Global KV，并在 `L24/28/32/36` 用层级稀疏索引器（Hierarchical Sparse Indexer）在 `L20` 产出的候选池内重排 Top-512 `[A][B]`。
- **局部 SWA KV 的刻意保留与 Bounded Replay**：Decoder 仍保留**逐层**从当前层隐状态 `H_l` 计算 `window_size=128` 的 SWA KV，以维持局部注意力的计算深度 `[B]`（报告 p.9 §2.2）。但若精确重构 20 层 Decoder 的 SWA KV，Prefill 需要额外前向 `20 × 128 = 2560` 个 token，在多轮短追问场景下不可忽视。为此 V4.1-Flash 引入 **Decoder SWA Bounded Replay**：每次 Prefill 只将 Prompt 最末尾的 `n_win = 128` 个 token 送入 Decoder，在截断窗口 `max(s, i - W + 1) .. i` 上近似重建 Decoder SWA KV（仅供紧随其后的 Decode 使用，不持久化到 prefix cache）`[B]`（报告 p.20 §3.2.2）。

**非对称收益**：对于 `N >> n_win` 的 Prefill 序列，计算复杂度从 `O(N · L)` 降至 `O(N · L/2 + n_win · L/2) ≈ O(N · L/2)`——**激活参数从 16B 砍半至 8B**，而 Decode 阶段每个新生成 token 仍完整通过 40 层（激活 16B），几乎不牺牲模型容量与生成深度 `[B]`（报告 p.9 §2.2）。

### 3.2 CSA2 与层级稀疏索引器（概述）

DeepSeek-V4 曾采用 CSA–HCA 混合注意力；DeepSeek-V4.1-Flash 则统一为纯 **CSA2（Compressed Sparse Attention 2）** `[B]`（报告 p.4 §1），同时沿三个正交乘法维度压缩 KV：
1. **单槽位维度（Entry Size）**：MLA 风格单一共享 latent `head_dim = 512`（含 `qk_rope_head_dim = 64`，`num_key_value_heads = 1`），配合 **FP4 E2M1 + 每 16 通道 1 个 E4M3 scale** 的主 KV 缓存（不加 NVFP4 的第二级全局 scale，因 RMSNorm 权重约 1 使 512 维向量模长/元素上界约 `√512 ≈ 22.6`，训练观测最大约 `10`，远低于 `448 × 6 = 2688` 的表示上限）`[A][B]`（报告 p.14 §2.4.4）。
2. **序列维度（Sequence Length）**：Encoder 的 CSA2 将相邻 `m=2` 个 token **无重叠、无绝对位置编码**地通过可学习 softmax gate 池化为 1 个 latent；Decoder 为 `m=1` 退化为纯线性投影 `[A][B]`（报告 p.10 §2.3）。
3. **跨层维度（Layer Dimension）**：静态划分为 `Full` / `Reindex` / `Reuse` 三模式，且将 **KV 共享**与 **Index 复用**解耦 `[A][B]`。此外 **Indexer K 直接从 Main KV（RoPE 之前）线性投影得出**，省去 CSA 旧版独立压缩路径，并在量化时采用 OCP **MXFP4（E2M1 + 每 32 通道 1 个 UE8M0 scale）**`[A][B]`（报告 p.10 §2.3, p.14 §2.4.4）。

> 跨层注意力、压缩器、层级索引器与 SWA Bounded Replay 的内核级细节将在 [02_CED与Attention.md](./02_CED与Attention.md) 与 [12_KVCache与存储系统.md](./12_KVCache与存储系统.md) 中展开。

### 3.3 Single-Pass mHC（单遍超连接残差流）

模型维护 `hc_mult = 4` 条并行残差流 `X_l ∈ ℝ^{4 × 5120}` `[A][B]`。传统 mHC 在第 `l` 块用当前 `X_l` 计算 `(A_l, B_l, C_l) = H(X_l)`，再用 `A_l` 折叠出本块输入 `X̂_l = A_l X_l`，因数据依赖必须执行多遍读写，激活访存高达 `(4n + 4)d`（`n=4` 时为 `20d`）`[B]`（报告 p.12 §2.4.1）。

**Single-Pass mHC** 将输入混合系数 `A` **向后移位一层**（每个子层使用上一个子层产出的 `pre_mix` 折叠残差流）：
- 这样一来，残差更新、`A_{l-1} X_l` 折叠、pre-norm 与 `H(X_l)` 投影累积在沿隐藏维分块（tile）的单次遍历内即可同时完成，理论下界访存降至 `(2n + 2)d`（`n=4` 时为 `10d`），访存减半 `[B]`（报告 p.13 §2.4.1）。
- 参考实现 `Block.forward` 中清晰展示了这种“**返回本子层算出的 `ffn_pre` 交给下一个子层/主干尾部**”的错位机制 `[A]`（[model.py#L970-L996](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L970-L996)）。详见 [04_Engram与mHC.md](./04_Engram与mHC.md)。

### 3.4 Engram 条件记忆（196B 静态查找表）

Engram 将“事实记忆”从 MoE 参数计算中解耦，放置在 `L1` 与 `L14` 两层之前以均衡训练流水线显存 `[A][B]`（报告 p.13 §2.4.2）。相对早期 Engram，V4.1-Flash 做了两项简化/改进：
1. **移除短因果卷积（short causal conv）**：因其收益不足以抵消推理栈复杂度 `[B]`（报告 p.13 §2.4.2）；
2. **使用 Sinkhorn 平衡动量更新**优化嵌入表 `[B]`（报告 p.13 §2.4.2, p.15–16 Algorithm 1）。

每个 Engram 模块对压缩词表（`engram_compressed_vocab_size = 99092`，由 NFKC/NFD/去重音/小写/空白归一化合并，如 `" The"`, `"the"`, `"THE"` 共享 ID）上的 `2/3/4-gram`（`engram_max_ngram_size = 4`）做 `8` 头素数分桶哈希（`3 × 8 = 24` 列），每桶维度 `256`（即每阶 `8×256 = 2048` 维，总查表拼接 `6144` 维），随后经 `wkv` 投影成 4 路 `key` 与 1 路共享 `value`，通过 RMS 归一化点积 + signed-sqrt + sigmoid 门控注入 4 路残差流 `[A]`（[engram.py#L17-L184](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L17-L184), [model.py#L328-L365](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L328-L365)）。**图像跨度位置被标为 `DEAD = -1`，既不参与 n-gram 回溯也不触发门控写入** `[A]`。

### 3.5 DeepSeekMoE 与模态感知无辅助损失负载均衡

所有 40 层主干均使用 **1 个共享专家 + 384 个路由专家（Top-6 激活）**，`moe_intermediate_size = 2304`，SwiGLU 带训练期截断钳位 `swiglu_limit = 10.0`（`up` 双边钳位 `[-10, 10]`，`gate` 仅上界钳位 `≤ 10`）`[A][B]`。评分函数已由 V3 的 sigmoid 改为 **`sqrtsoftplus`**（`sqrt(softplus(x))`），并采用 **`noaux_tc_for_vl`**——为文本 token（`self.bias`）与图像 token（`self.bias_vl`）分别维护独立的路由修正偏置，偏置仅参与 Top-K 专家选择，权重仍取自无偏原始分数，归一化后乘以 `routed_scaling_factor = 1.5` `[A][B]`（[model.py#L794-L829](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L794-L829), 报告 p.8 §2.1.1）。

### 3.6 DeepSeek-ViT 原生多模态编码器

DeepSeek-ViT 从零训练（先在约 47B 图文对上以 SigLIP `224×224` 对比学习预训练，再接 4B MoE LLM 在 236B tokens 上以 `544×544`–`1344×1344` 分辨率做自回归微调，随后丢弃 4B LLM 仅保留 ViT 接入主干预训练）`[B]`（报告 p.22–23 §4.2.2）。其关键结构改动包括 `[A][B]`：
- 用**线性投影**（`PatchEmbed`：`3×14×14 = 588 → 1024`）替代传统 `Conv2d`，以兼容 **Muon** 优化器 `[B]`（报告 p.8 §2.1.1）；
- 用 **2D-RoPE** 替代绝对位置编码，原生支持任意长宽比与分辨率 `[A][B]`；
- 使用 **RMSNorm（`eps=1e-6`）** 与 **SwiGLU（`intermediate_size=2816`）** 对齐 LLM 组件设计 `[A][B]`；
- **3×3 pixel-unshuffle（`F.unfold`）** 将视觉 token 数压缩 **9 倍**，再经两层 MLP（`9216 → GELU → 5120 → 5120`）投影至 LLM 维度，最后以 `[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]` 排布嵌入序列 `[A]`。

### 3.7 DSpark 半自回归投机解码（3 层）

V4.1-Flash 在骨干预训练期间**不包含 MTP**，预训练结束后单独训练 **DSpark**（检查点仍挂在 `mtp.*` 命名空间）`[A][B]`（报告 p.8 §2.1, p.13–14 §2.4.3）。3 层 `DSparkBlock` 为纯 SWA（`window_size = 128`），采用更轻量的 MoE（128 路由专家，Top-3 激活 + 1 共享专家）。每次 Decode 步骤，DSpark 读取主模型 `L37, L38, L39` 的 **Attention 输入 4 路残差均值** 拼成 `15360` 维，投影后并行预测 **`dspark_block_size = 5`** 个草稿位置的基础 Logits，再以秩 `256` 的轻量 **Markov Head** 逐位串行注入相邻 token 依赖并采样，最后用 **Confidence Head** 预测逐位接受概率供调度验证 `[A][B]`。详见 [05_DSpark推测解码.md](./05_DSpark推测解码.md)。

---

## 4. 数学公式与张量维度演进

### 4.1 关键核心公式

1. **CED 全局 KV 解耦投影** `[B]`（报告 p.9 Eq. (1)）：
   $$C_l = H_{L/2} W_l^{KV}, \qquad Z_l = H_{L/2} W_l^{Z}, \qquad l > L/2$$
   在 V4.1-Flash 中，$L = 40$，Decoder 侧仅有 $l = 20$（`compress_ratio = 1`，无需门控压缩 $Z$）执行 $W_{20}^{KV}$ 投影，其余 $l \in [21, 39]$ 直接复用该缓存 `[A]`。

2. **CSA2 门控压缩（Encoder, $r = 2$）** `[A]`（[model.py#L464-L485](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L464-L485)）：
   对于第 $j$ 组连续 $r=2$ 个 token $\{x_{jr}, \dots, x_{jr+r-1}\}$（FP32 计算）：
   $$k_t = x_t W_{KV}, \quad s_t = x_t W_{\text{gate}}, \quad c_j = \text{RMSNorm}\!\left(\sum_{t=jr}^{jr+r-1} \operatorname{softmax}_t(s_t) \odot k_t\right)$$

3. **Single-Pass mHC 移位残差更新** `[B]`（报告 p.13 Eq. (6)）与源码映射 `[A]`（[model.py#L970-L996](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L970-L996)）：
   $$X_{l+1} = B_l X_l + C_l \mathcal{F}_l(A_{l-1} X_l), \qquad (A_l, B_l, C_l) = \mathcal{H}(X_l)$$
   其中 $A_l \in \mathbb{R}^{1 \times 4}$、$C_l \in \mathbb{R}^{4 \times 1}$，$B_l \in \mathbb{R}^{4 \times 4}$ 经 20 步 Sinkhorn-Knopp 投影为双随机矩阵（doubly stochastic）。

4. **Engram 门控注入** `[A]`（[model.py#L353-L365](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L353-L365)）：
   对每个残差副本 $c \in \{0,1,2,3\}$：
   $$[K, V] = \operatorname{Concat}(\{e_{h,n}\}) W_{kv}, \quad \text{dot}_c = \frac{\sum_j h_{c,j} (w^q_{c,j} w^k_{c,j}) k_{c,j}}{\sqrt{\text{RMS}(h_c)^2+\varepsilon}\sqrt{\text{RMS}(k_c)^2+\varepsilon}\sqrt{d}}$$
   $$g_c = \sigma\!\left(\operatorname{sign}(\text{dot}_c)\sqrt{\max(|\text{dot}_c|, 10^{-6})}\right), \qquad h'_c = h_c + \mathbb{I}[\text{is\_text}] \cdot g_c \cdot V$$

5. **MoE `sqrtsoftplus` 门控与 SwiGLU 钳位** `[A]`（[model.py#L813-L853](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L813-L853)）：
   $$p_i = \sqrt{\operatorname{softplus}(x w_i^{\top})}, \quad \mathcal{I} = \operatorname{TopK}_6(p_i + b_i^{\text{modality}}), \quad \tilde{w}_i = 1.5 \cdot \frac{p_i}{\sum_{j\in \mathcal{I}} p_j + 10^{-20}}$$
   $$\text{Expert}(x) = W_2\!\left(\operatorname{SiLU}(\min(x W_1, 10)) \odot \operatorname{clamp}(x W_3, -10, 10)\right)$$

6. **Global KV Cache 单 Token 字节数解析推导** `[A][D]`：
   - 只有 4 个 `kv_source_layer_ids = [2, 8, 14, 20]` 持久化 Global KV，有效槽位系数：
     $$\alpha = \frac{1}{2} + \frac{1}{2} + \frac{1}{2} + \frac{1}{1} = 2.5\text{ slots/token}$$
   - 每个槽位含：
     - Main KV（`head_dim=512`，FP4 E2M1 + 每 16 通道 1 个 E4M3 scale）：$512 \times 0.5 + 512 / 16 = 256 + 32 = 288\text{ B}$
     - Indexer K（`index_head_dim=128`，FP4 E2M1 + 每 32 通道 1 个 UE8M0 scale）：$128 \times 0.5 + 128 / 32 = 64 + 4 = 68\text{ B}$
   - 合计：**$2.5 \times (288 + 68) = 2.5 \times 356 = \mathbf{890\text{ B/token}}$**（与技术报告 Abstract / README 的 `890 bytes per token` **逐字节吻合**！`[A][B]`）。

---

### 4.2 552B 骨干 / 196B Engram / Prefill 8B / Decode 16B 精确参数量核对表

下表严格基于 `config.json`（[config.json#L22-L169](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L22-L169)）通过脚本逐层累加得出（`[A][D]`，已剔除任何推测）：

| 模块 | 单层/单模块参数公式 | 数量 | 总参数量 | 单 Token 激活参数 | 备注 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Token Embedding** | $129280 \times 5120$ | 1 | **0.6619 B** | 0.6619 B（查表，无 GEMM） | `tie_word_embeddings=false` |
| **LM Head** | $129280 \times 5120$ | 1 | **0.6619 B** | 0.6619 B（仅 Decode/末位） | 独立权重，fp32 输出 |
| **Attention 基础部分** | `wq_a` (6.55M) + `wq_b` (41.94M) + `wkv` (2.62M) + `wo_a` (33.55M) + `wo_b` (41.94M) + norm/sink | 40 | **5.0648 B** | 5.0648 B（Decode） | 126.62M / 层 |
| **Compressor（KV 源层）** | `wkv` (2.62M) + `wgate` (仅 r>1, 2.62M) + `norm` | 4 (`L2,8,14,20`) | **0.0184 B** | 0.0184 B | 含 Decoder `L20` 的 $W_{20}^{KV}$ |
| **Indexer（索引源层）** | `wq_b` (5.24M) + `weights_proj` (0.16M) + `wk/norm` (仅 KV 源) | 8 | **0.0435 B** | 0.0435 B | 8 个 `index_source_layer_ids` |
| **MoE Gate + Bias** | $384 \times 5120 + 2 \times 384$（含 `bias` 与 `bias_vl`） | 40 | **0.0787 B** | 0.0787 B | 1.97M / 层 |
| **MoE 路由专家（384）** | $384 \times (3 \times 5120 \times 2304)$ | 40 | **543.5818 B** | **8.4935 B**（Top-6） | 单专家 35.39M |
| **MoE 共享专家（1）** | $1 \times (3 \times 5120 \times 2304)$ | 40 | **1.4156 B** | **1.4156 B** | 每层常驻激活 |
| **Single-Pass mHC + Norms** | $2 \times (24 \times 20480 + 24 + 3) + 2 \times 5120$ | 40 | **0.0397 B** | 0.0397 B | 0.993M / 层（含 FinalNorm） |
| **Engram 投影层（非表）** | $6144 \times 25600 + 2 \times 4 \times 5120$ | 2 (`L1,14`) | **0.3147 B** | 0.3147 B | 157.33M / 层 |
| **Encoder（`L0..L19`）小计** | 20 层全量 | 20 | **275.1224 B** | **7.5782 B**（纯层内） | 含 `engram_proj` 为 **7.8929 B** |
| **Decoder（`L20..L39`）小计** | 20 层全量 | 20 | **275.1200 B** | **7.5758 B** | 比 Encoder 少 3 个 `wgate` |
| **骨干合计（报告口径）** | 40L + Embed + LM Head + `engram_proj` | — | **551.8808 B** | — | **≈ 552B**（报告 p.7/p.22 吻合） |
| **Engram 条件记忆表** | $(384006168 + 384016682) \times 256$ | 2 | **196.6138 B** | 12.29K scalars/tok | L1: 98.31B, L14: 98.31B（**≈ 196B**） |
| **DSpark 草稿头（`L40..L42`）** | 3L 纯 SWA + 128/3 MoE + `main_proj` + Markov/Conf | 3 | **14.2254 B** | **0.9543 B** | 预训练外挂，不计入 552B |
| **DeepSeek-ViT + Aligner** | 32L ViT (411.84M) + 2L Aligner (73.43M) | 1 | **0.4853 B** | 0.4853 B（每图像 patch） | 独立多模态编码器 |
| **全模型检查点总参数** | 骨干 + Engram 表 + DSpark + Vision | — | **763.2053 B** | — | 未去重统计（均不 tie） |

**精确口径对齐核验（Prefill 8B vs Decode 16B）** `[A][D]`：
- **Prefill 单 token 激活**：
  - 仅 Encoder 20 层（不含 Embed / `engram_proj`）= `7.5782 B`
  - Encoder 20 层 + `engram_proj`（不含 Embed 查表）= **`7.8929 B ≈ 8B`**
  - Encoder 20 层 + `engram_proj` + Embed 查表 = `8.5548 B`（报告取整为 **8B**）
  - 严格意义上，Prefill 还需在边界对 `H_20` 做 1 次 `L20` `wkv`（2.62M），可忽略不计。
- **Decode 单 token 激活**：
  - 40 层主干（不含 Embed / LM Head / `engram_proj`）= `15.1540 B`
  - 40 层主干 + `engram_proj` = `15.4687 B`
  - 40 层主干 + `engram_proj` + LM Head = **`16.1306 B ≈ 16B`**（含 Embed 查表为 `16.7925 B`）
- **Engram 查表核验**：脚本按 `engram.py` 的连续素数查找算法重算，得到 L1 桶和 = **`384,006,168`**（24 个素数落在 `[16,000,057, 16,000,463]`），L14 桶和 = **`384,016,682`**（24 个素数落在 `[16,000,477, 16,000,889]`），与 `config.json` **逐位完全相等** `[A]`！

---

### 4.3 FLOPs 解析推导（Prefill vs Decode）

对于线性层为主的激活参数量 $P_{\text{lin}}$（每参数 1 次 MAC = 2 FLOPs）：

1. **Prefill 单 token 线性层 FLOPs**（走 Encoder 20 层 + `engram_proj` + `L20` global KV 投影）：
   $$F_{\text{prefill, lin}} \approx 2 \times (7.5782 + 0.3147 + 0.0026)\text{ B} \approx \mathbf{15.79\text{ GFLOPs/token}}$$
2. **Decode 单 token 线性层 FLOPs**（走完整 40 层 + `engram_proj` + LM Head）：
   $$F_{\text{decode, lin}} \approx 2 \times (15.1540 + 0.3147 + 0.6619)\text{ B} \approx \mathbf{32.26\text{ GFLOPs/token}}$$
3. **Decode 单 token 核心稀疏注意力 FLOPs**（38 个 CSA2 层各看 `128 + 512 = 640` 个 KV，2 个纯 SWA 层各看 `128` 个 KV，64 heads，`head_dim=512`，`QKᵀ + PV`）：
   $$F_{\text{core attn}} = (38 \times 640 + 2 \times 128) \times 64 \times 512 \times 4 = \mathbf{3.22\text{ GFLOPs/token}}$$
   可见核心注意力**完全独立于上下文长度 $S$**（`O(1)` 复杂度）`[D]`！
4. **Decode 单 token Indexer FLOPs**（3 个 Encoder Full 层看 $S/2$，1 个 Decoder Full 层看 $S$，4 个 Decoder Reindex 层各看 $\min(16384, S)$，`32` heads × `128` dim × `2`）：
   $$F_{\text{indexer}}(S) = \left(2.5 S + 4 \min(16384, S)\right) \times 32 \times 128 \times 2$$
   - 当 $S = 64\text{K} = 65536$ 时：$F_{\text{indexer}} = \mathbf{1.88\text{ GFLOPs/token}}$（仅占总计算量约 5%）；
   - 当 $S = 1\text{M} = 1048576$ 时：$F_{\text{indexer}} = \mathbf{22.01\text{ GFLOPs/token}}$（其中 Encoder Full 占 12.88G，Decoder Full 占 8.59G，**4 个层级 Reindex 层合计仅 0.54G！**）`[D]`。

这从数学上直接证明了为何 V4.1-Flash 在 1M 超长上下文下必须依赖 **FP4 Indexer** 和 **Hierarchical Sparse Indexer**！

---

### 4.4 全模型张量维度与量化格式演进表

设批大小为 `B`，序列长度为 `S`（Prefill 阶段）或 `1`（Decode 阶段），图像 patch 数为 `N_p = n_vit_h × n_vit_w`，下采样后视觉特征数为 `N_v = n_llm_h × n_llm_w`（`N_v ≤ 1022` 且含边界符总 token 数 `n_llm_h × (n_llm_w + 1) + 2 ≤ 1024`）`[A]`：

| 阶段 / 模块 | 输入张量形状 | 输出张量形状 | 运行期 Dtype | 权重存储 / 量化格式 | 关键源码依据 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **图像预处理 (`load_image`)** | 原始 RGB 图片 | `[N_p, 3, 14, 14]` | `bf16` | 无权重（像素 `(x/255-0.5)/0.5`） | `image_processor.py#L126-L128` |
| **ViT `PatchEmbed`** | `[N_p, 3, 14, 14]` | `[N_p, 1024]` | `bf16` | `bf16` Linear (`588→1024`) | `vision.py#L37-L43` |
| **ViT 32× `Block`** | `[N_p, 1024]` | `[N_p, 1024]` | `bf16`（RoPE/Norm fp32） | `bf16`（`wqkv` 3072, `wo` 1024, SwiGLU 2816） | `vision.py#L46-L103` |
| **Aligner 3×3 Unshuffle** | `[N_p, 1024]` | `[N_v, 9216]` | `bf16` | 无参数（padding 至 `3` 的倍数） | `vision.py#L114-L118` |
| **Aligner 2L MLP** | `[N_v, 9216]` | `[N_v, 5120]` | `bf16` | `bf16` Linear (`9216→5120→5120`, GELU) | `vision.py#L106-L119` |
| **`ParallelEmbedding`** | `[B, S]` (int64) | `[B, S, 5120]` | `bf16` | `bf16` 词表分片 (`129280/mp × 5120`) | `model.py#L152-L178` |
| **扩展 HC 残差流** | `[B, S, 5120]` | `[B, S, 4, 5120]` | `bf16` | —（`pre_mix`: `[B, S, 4]` fp32） | `model.py#L1261-L1263` |
| **`NgramHashState`** | `[B, S]` | `[B, S, 2, 24]` (int64) | `int64` | 无权重（buffer `token_map`, `primes` 等） | `engram.py#L160-L184` |
| **`Engram` (`L1, L14`)** | `h:[B,S,4,5120]`, `ids:[B,S,24]` | `[B, S, 4, 5120]` | 查表反量化 `bf16`, 门控 `fp32` | 表: **`fp8_e4m3fn` + `ue8m0`/32**; `wkv`: **`fp8` 32×32 `ue8m0`** | `model.py#L296-L365` |
| **`Block.hc_mixes`** | `[B, S, 4, 5120]` | `pre:[B,S,4]`, `post:[B,S,4]`, `comb:[B,S,4,4]` | **`fp32`** | `hc_*_fn/base/scale`: **`fp32`** | `model.py#L942-L957` |
| **`Attention` Q 路径** | `[B, S, 5120]` | `qr:[B,S,1280]`, `q:[B,S,64/mp,512]` | `bf16` (GEMM 内动态 `fp8`/32) | `wq_a, wq_b`: **`fp8` 32×32 `ue8m0`** | `model.py#L641-L643, L771-L773` |
| **`Attention` SWA KV** | `[B, S, 5120]` | `[B, min(S,128)/128, 512]` | **`fp8` 动态伪量化** | `wkv`: **`fp8` 32×32 `ue8m0`**; Cache: **`fp8` + `ue8m0`/32** | `model.py#L701-L721` |
| **`Compressor` (`L2,8,14,20`)** | `[B, S, 5120]` | `[B, S/r, 512]` (`r=2` 或 `1`) | `r=2`: **`fp32`**; `r=1`: `bf16` | `r=2`: **`fp32`**; `r=1`: **`bf16`** | `model.py#L446-L485` |
| **Main KV Cache** | latent `[B, S/r, 512]` | `[B, S/r, 512]` | **FP4 E2M1 + `e4m3`/16**（伪量化） | Cache 288 B/slot（RoPE 后量化） | `model.py#L759-L762` |
| **`Indexer` Q/K & Score** | `qr:[B,S,1280]`, `latent` | `idxs:[B, S, min(512, S/r)]` (int32) | **MXFP4 E2M1 + `ue8m0`/32** | `wq_b`: **`fp8`**; `wk, weights_proj`: **`bf16`** | `model.py#L514-L581` |
| **`Attention` 输出投影** | `o:[B, S, 64/mp, 512]` | `[B, S, 5120]` | `o` 动态 `fp8` 伪量化 | `wo_a`: **HF=`bf16`**, **DeepInfer=`fp8`**; `wo_b`: **`fp8` 32×32** | `model.py#L646-L651, L786-L790` |
| **`MoE.gate`** | `[B·S, 5120]` | `w, idx: [B·S, 6]` | **`fp32`** | `weight`: `bf16`/转 `fp32`; `bias, bias_vl`: `fp32` | `model.py#L807-L829` |
| **`MoE.experts` (384)** | `[n_i, 5120]` | `[n_i, 5120]` | 激活 **`fp8`**/32 动态量化 | 权重: **`float4_e2m1fn_x2` + `ue8m0`/32**（混合精度 GEMM） | `model.py#L186-L195, L219-L224, L874` |
| **`MoE.shared_experts` (1)** | `[B·S, 5120]` | `[B·S, 5120]` | 激活 `fp8`/32 动态量化 | 权重: **`fp8` 32×32 `ue8m0`** | `model.py#L889` |
| **`ParallelHead` (LM Head)** | `[B, 1, 5120]` (默认末位) | `[B, 129280]` | **`fp32`** | ckpt `bf16`，加载转 **`fp32`** | `model.py#L1008-L1019` |
| **DSpark `forward_embed`** | `main_h:[B,1,15360]`, `ids:[B,1]` | `x:[B,5,4,5120]`, `main_x:[B,1,5120]` | `bf16` | `main_proj`: **`fp8` 32×32 `ue8m0`**; 共享 `embed` | `model.py#L1116, L1131-L1138` |
| **DSpark `forward_head`** | `x:[B,5,4,5120]` | `out_ids:[B,6]`, `logits:[B,5,129280]`, `conf:[B,5]` | `fp32` | `markov`: rank=256; `conf_proj`: ckpt `bf16` 加载 **`fp32`** | `model.py#L1080-L1101, L1140-L1159` |

> **重要量化细节**：`config.json` 顶部 `quantization_config` 声明了全局 `quant_method: "fp8"`, `weight_block_size: [32, 32]`, `scale_fmt: "ue8m0"`, `expert_dtype: "fp4"` `[A]`；但需要注意 `fp4` 实际上覆盖了**两类不同 scale 粒度的格式**：(1) 路由专家权重与 Indexer Q/K 使用 **block=32 + `ue8m0`**（MXFP4 风格）；(2) Main KV Cache 使用 **block=16 + `e4m3fn`**（无全局 scale 的 NVFP4 简化版）`[A][B]`。

---

## 5. 真实源码定位

### 5.1 锁定 Commit 永久链接索引

| 职责 | 仓库 | 精确永久链接（含行号） |
| :--- | :--- | :--- |
| 全局配置与超参数 | HF | [config.json#L1-L170](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L1-L170) |
| 最小推理配置 | HF | [inference/config.json#L1-L66](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/config.json#L1-L66) |
| 主干前向 (`Transformer` / `Block` / `MoE` / `Attention` / `DSpark`) | HF | [inference/model.py#L1-L1312](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1-L1312) |
| DeepSeek-ViT 与 Aligner 参考实现 | HF | [inference/vision.py#L1-L119](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/vision.py#L1-L119) |
| 图像网格规划与 VL 输入拼接 | HF | [inference/image_processor.py#L1-L173](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/image_processor.py#L1-L173) |
| Engram 词表压缩与 N-gram 哈希 | HF | [inference/engram.py#L1-L184](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L1-L184) |
| 权重切分与 `wo_a` / FP4 转换 | HF | [inference/convert.py#L154-L183](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/convert.py#L154-L183) |
| FP4 激活伪量化内核签名 | HF | [inference/kernel.py#L184-L204](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py#L184-L204) |
| 生产主干 (`DeepseekModel` / `DeepseekForCausalLM`) | DeepInfer | [deepseek.py#L58-L570](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L58-L570) |
| 生产单层 (`DeepseekDecoderLayer` / `DFlashDecoderLayer`) | DeepInfer | [decoder_layer.py#L48-L239](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L48-L239) |
| 生产多模态封装 (`DeepseekVLForCausalLM`) | DeepInfer | [deepseek_vl.py#L27-L276](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek_vl.py#L27-L276) |
| 生产 YOCO Prefill 截断 / Compaction | DeepInfer | [v4_modules/yoco.py#L14-L144](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L14-L144) |
| 生产跨层拓扑校验 (`SharedLayerTopology`) | DeepInfer | [v4_modules/cross_layer.py#L12-L120](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/cross_layer.py#L12-L120) |
| 生产 V4.1F 融合投影 (`v41f_wv_o_proj`, `v41f_qkv_lora`) | DeepInfer | [v4_modules/v41f_projections.py#L35-L154](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L35-L154) |
| 生产 ViT (`deepseek_vit_opt`) 与下采样/对齐 | DeepInfer | [vision_encoder/vit.py#L33-L151](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/vision_encoder/vit.py#L33-L151), [vl_aligner.py#L11-L162](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/vision_encoder/vl_aligner.py#L11-L162), [downsample.py#L18-L52](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/vision_encoder/downsample.py#L18-L52) |
| 生产 DFlash 投机解码头 | DeepInfer | [mtp/dflash.py#L50-L120](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L50-L120) |

### 5.2 `config.json` 与 `inference/config.json` 字段命名对照

Hugging Face 标准嵌套配置与最小推理扁平配置的值完全一致，但键名不同 `[A]`：

| 语义 | `config.json` (`text_config` / `vision_config`) | `inference/config.json` | 实测值 |
| :--- | :--- | :--- | :--- |
| 层数 / 隐藏维 / MoE 中间维 | `num_hidden_layers` / `hidden_size` / `moe_intermediate_size` | `n_layers` / `dim` / `moe_inter_dim` | `40` / `5120` / `2304` |
| 注意力头 / 激活专家数 | `num_attention_heads` / `num_experts_per_tok` | `n_heads` / `n_activated_experts` | `64` / `6` |
| RoPE 维 / Norm eps / 窗口 | `qk_rope_head_dim` / `rms_norm_eps` / `sliding_window` | `rope_head_dim` / `norm_eps` / `window_size` | `64` / `1e-20` / `128` |
| KV / 索引 / 候选源层 | `kv_source_layer_ids` / `index_source_layer_ids` / `candidate_source_layer_id` | `kv_source_layers` / `index_source_layers` / `candidate_source_layer` | `[2,8,14,20]` / `[2,8,14,20,24,28,32,36]` / `20` |
| 路由打分 / 缩放 | `scoring_func` / `routed_scaling_factor` | `score_func` / `route_scale` | `"sqrtsoftplus"` / `1.5` |
| DSpark 层数 / 激活专家 | `num_nextn_predict_layers` / `dspark_num_experts_per_tok` | `n_mtp_layers` / `dspark_n_activated_experts` | `3` / `3` |
| 视觉配置容器 | 嵌套 `vision_config.*` | 扁平 `vision_*` | `32L, 1024d, 16h, 2816i, p=14, r=3` |

---

## 6. 逐行中文源码注释与深度解剖

### 6.1 主干前向传播：`Transformer.forward`（`inference/model.py#L1244-L1285`）

永久链接：[model.py#L1244-L1285](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1244-L1285) `[A]`：

```python
    @torch.inference_mode()
    def forward(
        self, input_ids: torch.Tensor, start_pos: int = 0, images=None, token_types: torch.Tensor | None = None
    ):
        # [1] 模态掩码推导：TEXT 为 -1，IMAGE_START/IMAGE/IMAGE_NEW_LINE/IMAGE_END 为 0..3
        #     image_mask[b, s] == True 表示图像跨度内的 token（驱动 MoE bias_vl）
        image_mask = None if token_types is None else token_types >= 0  # TEXT is -1
        # [2] Engram 只对文本 token 生效；图像跨度在哈希回溯时视为 DEAD 屏障并关闭门控
        engram_mask = None if image_mask is None else ~image_mask
        # [3] 一次性算完所有 Engram 层（L1, L14）的哈希桶 ID：[B, S, 2, 24]
        #     注：哈希只依赖 input_ids，因此生产引擎可通过 DeepEP V2.6 NCCL GIN (GDAKI) 提前异步 RDMA GET 预取！
        engram_hashes = self.engram_hash(input_ids, start_pos, engram_mask) if self.engram_hash is not None else None
        # [4] 词表并行查表：[B, S] -> [B, S, 5120]
        h = self.embed(input_ids)
        if images is not None:
            # 参考实现要求所有图像都在首块 (start_pos==0) 内一次性 Prefill
            assert start_pos == 0, "image spans must be prefilled in a single chunk"
            self.merge_image_embeddings(images, h)  # 原地覆写图像 span 对应槽位
        # [5] 扩展为 Single-Pass mHC 的 4 路并行残差流：[B, S, 4, 5120]
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        main_hiddens = []
        # [6] 第 0 层的初始 pre_mix 为 one-hot [1, 0, 0, 0]（仅取第 0 份副本）
        pre_mix = make_identity_pre_mix(h, self.hc_mult)
        for i, layer in enumerate(self.layers):
            # [7] Engram 挂载在对应 Block 的最前面（L1 与 L14 进入 Block 之前）
            if layer.engram is not None:
                h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :], engram_mask)
            # [8] DSpark 采集目标层（L37, L38, L39）的「注意力输入」4 路残差均值
            if i in self.target_layer_ids:
                main_hiddens.append(h.mean(dim=2))
            # [9] 核心注意：传入的 pre_mix 是上一子层算出的系数，返回的 pre_mix 传给下一层
            h, pre_mix = layer(h, start_pos, pre_mix, image_mask)
        # [10] 末层输出仍为 4 路 [B, S, 4, 5120]，用 L39 返回的 ffn_pre 折叠为 [B, S, 5120]
        h = layer.hc_pre(h, pre_mix)
        # [11] Final RMSNorm + LM Head（默认仅取最后 1 个位置做采样）
        logits = self.head(self.norm(h))
        output_ids = sample(logits, self.temperature)
        # [12] 拼接 L37/38/39 特征：[B, S, 15360]，供 forward_spec 使用
        main_hidden = torch.cat(main_hiddens, dim=-1) if main_hiddens else None
        return output_ids, logits, main_hidden
```

**深度解剖**：
- 第 `[1]`–`[3]` 行揭示了一个极关键的系统特性：**Engram 哈希完全独立于隐状态**，因此第 0 层刚进入前即可把 `[B, S, 2, 24]` 全部算完，为生产引擎的跨层预取提供确定性地址 `[A][B]`。
- 第 `[8]` 行是一个容易写错的细节：DSpark 的输入**不是** `L37/38/39` 的输出，也**不是**经过 `hc_pre` 折叠后的 `attn_norm` 输入，而是进入 Block 前 4 路残差流的**算术均值 `h.mean(dim=2)`**（`DeepInfer` 的 `decoder_layer.py#L144-L145` 同理提取 `residual.residual`）`[A]`！
- 第 `[9]`–`[10]` 行体现了 **Single-Pass mHC 无需额外 `HCHead`**：因为最后一层 `Block` 返回的 `ffn_pre` 系数已经预测好了，末尾只需一次 `hc_pre(h, pre_mix)` 即可折叠 `[A]`。

---

### 6.2 单层 `Block` 与 Single-Pass mHC（`inference/model.py#L970-L996`）

永久链接：[model.py#L970-L996](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L970-L996) `[A]`：

```python
    def forward(
        self,
        x: torch.Tensor,          # [B, S, 4, 5120]
        start_pos: int,
        pre_mix: torch.Tensor,    # [B, S, 4]，来自上一子层（移位系数 A_{l-1}）
        image_mask: torch.Tensor | None,
        *attn_args,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = x
        # 同时计算本注意力子层的 (attn_pre, attn_post, attn_comb)
        # 其中 attn_post/attn_comb 用于本子层结束的 hc_post，而 attn_pre 留给后面的 FFN！
        attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        # 注意力输入使用的是入参 pre_mix（来自上一层的 ffn_pre），无数据依赖！
        x = self.hc_pre(x, pre_mix)          # [B, S, 4, 5120] -> [B, S, 5120]
        x = self.attn_norm(x)
        x = self.attn(x, start_pos, *attn_args)
        x = self.hc_post(x, residual, attn_post, attn_comb)  # -> [B, S, 4, 5120]

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        # FFN 输入使用的是注意力子层刚刚产出的 attn_pre
        x = self.hc_pre(x, attn_pre)         # [B, S, 4, 5120] -> [B, S, 5120]
        x = self.ffn_norm(x)
        x = self.ffn(x, image_mask)
        x = self.hc_post(x, residual, ffn_post, ffn_comb)    # -> [B, S, 4, 5120]
        return x, ffn_pre  # 把 ffn_pre 交给下一层的 Attention（或末层 Collapse）
```

> **提示**：V4.1-Flash 没有独立 Dense `MLP` 层（`model.py` 中也不存在名为 `MLP` 的语言主干类；`MLP` 仅出现在 `vision.py#L63-L71`）。主干 40 层与 DSpark 3 层全部使用 `MoE`（由 `Expert` + `Gate` 组成）`[A]`。

---

### 6.3 `Gate`、`Expert` 与 `MoE`（`inference/model.py#L811-L906`）

永久链接：[model.py#L811-L906](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L811-L906) `[A]`：

```python
    # Gate.forward: 模态感知无辅助损失路由（noaux_tc_for_vl）
    def forward(self, x: torch.Tensor, image_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        scores = linear(x.float(), self.weight.float()) / self.gate_temp
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()      # V4.1-Flash 使用 sqrtsoftplus
        bias = self.bias
        if image_mask is not None and self.bias_vl is not None:
            # 图像 token 切换为独立偏置 bias_vl，缓解图文路由负载互相掩盖
            bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl, bias)
        # 偏置只影响 Top-K 索引选择，不参与加权系数本身
        indices = (scores + bias).topk(self.topk, dim=-1)[1]
        weights = scores.gather(1, indices)
        if self.norm_topk_prob and self.topk > 1:
            weights /= weights.sum(dim=-1, keepdim=True) + 1e-20  # 固定 1e-20，对齐训练
        weights *= self.route_scale                 # routed_scaling_factor = 1.5
        return weights, indices

    # Expert.forward: 带钳位的 SwiGLU（参考实现用 Python 逐专家循环）
    def forward(self, x: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        dtype = x.dtype
        gate = self.w1(x).float()                   # FP4/FP8 混合精度 GEMM
        up = self.w3(x).float()
        if self.swiglu_limit > 0:                   # V4.1-Flash: 10.0
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)  # 注意：gate 只钳上界！
        x = F.silu(gate) * up
        if weights is not None:
            x = weights * x                         # 在 down_proj (w2) 前乘路由权重
        return self.w2(x.to(dtype))
```

在 `MoE.forward`（[model.py#L891-L906](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L891-L906)）中，参考实现用 `torch.bincount` + Python `for` 循环逐专家调用 `expert(x[idx], weights[idx, top, None])`，最后做 `dist.all_reduce(y)` 并加上常驻的 `self.shared_experts(x)`（`fp8` 精度）。

---

### 6.4 DeepSeek-ViT 与多模态预处理导读（`vision.py` & `image_processor.py`）

永久链接：[vision.py#L8-L119](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/vision.py#L8-L119)、[image_processor.py#L35-L173](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/image_processor.py#L35-L173) `[A]`：

```python
# image_processor.py: 网格与 token 预算规划
def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    # 每行 n_llm_w 个 IMAGE + 1 个 IMAGE_NEW_LINE，外加首尾 START/END
    return n_llm_h * (n_llm_w + 1) + 2

def solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token):
    r = height / width
    # 解方程 h*(w+1)+2 <= max_n_token，其中 h = r*w
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio  # 14 * 3 = 42 px / LLM visual token
    ...

# vision.py: 2D-RoPE 频率计算（rope_dim = head_dim // 2 = 64 // 2 = 32）
@lru_cache(8)
def get_vision_cos_sin(n_h: int, n_w: int, dim: int, theta: float):
    # dim=32 -> 16 个频率；h 和 w 各自独立占用一半旋转维度 (16 + 16 = 32 对 = 64 维)
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)

# vision.py: 3x3 Pixel-Unshuffle + Two-Layer MLP Projector
class Aligner(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.downsample_ratio = args.vision_downsample_ratio  # 3
        in_dim = args.vision_dim * self.downsample_ratio**2  # 1024 * 9 = 9216
        self.w1 = nn.Linear(in_dim, args.dim)                # 9216 -> 5120 (含 bias)
        self.w2 = nn.Linear(args.dim, args.dim)              # 5120 -> 5120 (含 bias)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        r = self.downsample_ratio
        x = x.view(n_h, n_w, -1).permute(2, 0, 1)            # [1024, n_h, n_w]
        x = F.pad(x, (0, -n_w % r, 0, -n_h % r))             # 右/下零填充至 3 的倍数
        x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)  # [N_v, 9216]
        return self.w2(F.gelu(self.w1(x)))                   # [N_v, 5120]
```

**易错细节**：`1344 × 1344` 对应 `96×96` 个 ViT patches、`32×32 = 1024` 个下采样视觉块；但加上每行 `IMAGE_NEW_LINE` 及首尾分隔符后总 token 数为 `32 × 33 + 2 = 1058 > 1024`！因此在 `image_processor.py` 中，实测 `1344×1344` 正方形图片会被 `solve_resize_ratio` 缩放至 **`1302 × 1302`**（`93×93` patches → `31×31` visual grid → **`994 ≤ 1024` tokens**）；而长宽比 2:1 的 `2000×1000` 会缩放至 `1848×924`（`44×22` → `992` tokens）`[A][D]`。

---

### 6.5 生产引擎对照：DeepInfer vs vLLM vs SGLang

三大生产推理引擎在保持 DeepSeek-V4.1-Flash 数学语义一致的前提下，围绕 CED/YOCO、CSA2、MXFP4 MoE、Single-Pass mHC、Engram、ViT 与 DSpark 采取了不同的系统落地路径：`DeepInfer` 列基于锁仓源码 `[A]` 与官方报告 `[B]`，`vLLM V1` 与 `SGLang` 列基于公开架构文档与社区 V4/V4.1 适配配方 `[C]`（部分前沿并行组合与预览分支随版本快速演进 `[U]`）：

| 维度 | `DeepInfer` (`cdd32f0c`) `[A][B]` | `vLLM V1` `[C]` | `SGLang` `[C]` |
| :--- | :--- | :--- | :--- |
| **CED / YOCO 截断与 CSA2 Attention** | `DeepseekModel._init_yoco` 与 `forward`（[deepseek.py#L119-L139](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L119-L139), [#L219-L235](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L219-L235)）及 [yoco.py#L112-L144](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L112-L144) 实现 `compact`/`mask` 截断（`n_prefill_layer=20`）；原生 `FlashMLA` + `DeepSelect`；`wo_a`（`wv_weight`）保持 **`float8_e4m3fn`**，调用 `deep_gemm.experimental.v41f_wv_o_proj` 与 `v41f_qkv_lora`（[v41f_projections.py#L35-L154](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L35-L154)）`[A]` | 提供 V4.1 稀疏 MLA 后端（如 `FLASHINFER_MLA_SPARSE_DSV41` / `FlashMLA`），通过 `--kv-cache-dtype fp8`（或 `fp4` 映射）与 `--attention-config '{"indexer_kv_dtype":...}'` 适配 CSA2 压缩缓存与索引器 `[C]` | 通过 `dsv4` 专用路径集成 `FlashInfer` / `trtllm_mha`（SM100）/ `FlashMLA` 稀疏 MLA 与 CSA2 后端（部分最新特性需 preview/nightly 镜像）`[C][U]` |
| **KV Cache 与前缀缓存（Global vs SWA）** | 异构分层：Global KV（`890 B/tok`）落 **约 100 PiB 3FS**（[4+2 EC](./12B_3FS分布式存储系统.md)）；Encoder SWA 留 Host DRAM 经 400G VLAN 跨机拉取，配合 Encoder/Decoder SWA Bounded Replay `[B]` | V1 原生 PagedAttention 前缀缓存，跨节点/多级外部存储通过 **LMCache / NIXL** 连接器扩展 `[C]` | **RadixAttention**（基数树动态前缀复用）+ **HiCache / HiSparse**（GPU↔Host↔存储多级缓存），高前缀复用 Agent 场景友好 `[C]` |
| **MoE 算子与并行通信（384 MXFP4）** | `DeepGEMM Mega-MoE`（NVLink 域内单核融合）+ `DeepEP V2.6` + **Mirror CP**（[deepseek.py#L155-L176](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L155-L176), [#L269-L272](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L269-L272)）+ **EPLB**（[deepseek.py#L346-L387](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L346-L387)）/ LPLB；生产推荐 Prefill `EP2–8` / Decode Wide-EP `EP64–128` `[A][B]` | 支持 `--moe-backend deep_gemm_mega_moe`、CUTLASS / Triton FusedMoE；支持 TP / PP / DP / Wide-EP / CP 及 EPD/PD 分离 + 可选 DeepEP / NIXL `[C]` | 支持 `--moe-a2a-backend deepep` / `megamoe` 与 `--moe-runner-backend flashinfer_mxfp4`；支持 TP / DP Attention / EP / PP 与 PD 分离（注意部分 DP+CP/PP 混排在早期预览版受拓扑限制）`[C][U]` |
| **Single-Pass mHC 与算子融合** | `HCLayerMixin` 延迟 `HCLazyPostData` 并提供 `deep_gemm.mega_mhc` 单核（兼容 `hc_shifted=True/False`，[hc.py#L155-L220](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L155-L220), [deepseek.py#L253-L267](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L253-L267)），访存 `20d → 10d`；CSA2 Reuse 层 Prefill 仅 15 / Decode 仅 11 个 kernel `[A][B]` | 集成 mHC / Mega-mHC 融合算子，结合 `torch.compile` + 分段/全图 CUDA Graph 降低 launch 开销 `[C]` | 通过 TileLang / DeepGEMM / `sgl-kernel` 定制融合核支持 Single-Pass mHC，配合 CUDA Graph / ACL Graph `[C]` |
| **Engram（196.6B 条件记忆）存储与预取** | 默认将 `183.11 GiB` FP8 表驻留 **CPU Host DRAM**、`5.72 GiB` UE8M0 SF 驻留 **GPU HBM**（除非设 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE` 或 `ascend` 后端），通过 **DeepEP V2.6 NCCL GIN (`GDAKI`)** 在 `forward` 起始调用 `engram_runtime.fetch` 异步预取并在 `L1/L14` 的 `hc_post_intervention` 钩子消费（[deepseek.py#L212-L216, L518](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L212-L216), [decoder_layer.py#L111-L116](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L111-L116)）`[A]` | 支持通过 `--engram-config '{"cpu_offload":true}'` 开启 Host 内存卸载，按通用推理管线调度稀疏表查询 `[C]` | `dsv4` 模型路径内置 FP8 Engram N-gram 查表模块，按后端支持 GPU 或 Host 卸载路径 `[C]` |
| **ViT 多模态编码与 EPD 分离** | Worker 传裸 RGB uint8 bytes，GPU 端 `rgb_pad_to_patches` + `_flash_attn_fwd` varlen + `deep_gemm.bf16_gemm_nt` + `batch_downsample_tl` + `_split_cached_prefix`（[deepseek_vl.py#L42-L174](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek_vl.py#L42-L174), [vl_aligner.py#L138-L160](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/vision_encoder/vl_aligner.py#L138-L160), [vit.py#L115-L138](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/vision_encoder/vit.py#L115-L138)）；支持生产 EPD 分离 `[A][B]` | 统一多模态处理管线 + Encoder Cache，支持标准 VLM 批处理及可选 EPD/PD 分离部署 `[C]` | 原生 VLM 图像预处理与 ViT 执行，支持 RadixAttention 多模态前缀缓存及 PD 分离 `[C]` |
| **DSpark 投机解码与异步调度** | 完整的 `DFlash` 引擎集成 + CUDA Graph 捕获（`dflash_input_store` 在主模型图内写入 `DFlash main cache`，[deepseek.py#L248-L251](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L248-L251), [mtp/dflash.py#L86-L120](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L86-L120)）+ TileLang 置信度变长验证 + ZOS 零开销调度 `[A][B]` | 通过 `--speculative-config '{"method":"dspark","num_speculative_tokens":5}'` 启用 DSpark 投机验证，配合 V1 异步调度器 `[C]` | 通过 `--speculative-algorithm DSPARK` 复用同一 checkpoint 权重执行投机解码，配合 Zero-Overhead Batch Scheduler `[C]` |
| **硬件栈与定位** | **极致专精 Co-design**：开源版仅支持 V4.1-Flash，**NVIDIA SM100**（CUDA ≥ 13.2）+ **Huawei Ascend 950DT**（CANN 9.3）原生双栈对等优化 `[A][B]` | **最广生态与异构覆盖**：覆盖主流开源 LLM/VLM，支持 NVIDIA（Hopper/SM100）、AMD ROCm 与 `vllm-ascend` `[C]` | **高前缀复用与敏捷迭代**：对 DeepSeek 家族 day-0 友好，支持 NVIDIA（SM100/Hopper）、AMD ROCm 与 Ascend NPU `[C]` |

> - **HF 参考实现差异去向**：`inference/model.py` / `convert.py` 与生产引擎在 `wo_a` 精度、Prefill 全层执行、Engram GPU 同步查表及 DSpark 循环缺失等方面的语义差异已统一汇总于本章 `§9.1`（源码与论文差异说明）。
> - **完整选型矩阵**：包含 `TensorRT-LLM` 在内的 11 维横向引擎对比与选型建议见 [16_技术演进与横向比较.md §7](./16_技术演进与横向比较.md)。

---

## 7. 执行流程与内存布局

### 7.1 端到端 Prefill / Decode 数据流与 EPD 分离

1. **部署拓扑**：生产环境采用 **EPD（Encoder–Prefill–Decode）分离部署**，让 ViT 视觉编码、LLM Prefill 与 LLM Decode 独立扩缩容并流水重叠 `[B]`（报告 p.19 §3.2）。
2. **Prefill 路径**：
   - 计算并（在生产引擎中）异步预取 `L1, L14` Engram 行；
   - 仅运行 20 层 Encoder 处理未命中前缀；若发生 Encoder SWA KV 未命中，启用 **Encoder SWA Bounded Replay**（仅重放缓存前缀末尾 `128` tokens 以重建近似 SWA KV，复用已持久化 Global KV）`[B]`（报告 p.20 §3.2.2）；
   - 在 `L20` 边界从 `H_20` 投影出 Decoder Global KV 写入 HBM/持久池，并仅对最后 `n_win=128` tokens 执行 Decoder 20 层以构建 Decode 起始所需的近似 SWA KV。
3. **Decode 路径**：
   - 每个 token 完整流经 `L0..L39`（单步 40 层激活 ~16B）并输出 `L37/38/39` 目标隐状态；
   - 每逢偶数位（`(start_pos + 1) % 2 == 0`），Encoder 的 3 个 `Compressor`（`L2, L8, L14`）才弹出一个新压缩 latent 写入 `compress_kv_cache` 与 `k_cache`；Decoder 的 `L20` 每步都写入 1 个 latent `[A]`（[model.py#L476-L485](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L476-L485)）；
   - 随后 `DFlash` 并行生成 5 个 draft tokens 与置信度，交由下一轮主模型前向验证。

### 7.2 静态权重与 KV Cache 内存布局估算

| 存储对象 | 物理精度 / 量化格式 | 理论体积估算（`[D]`） | 典型放置位置 |
| :--- | :--- | :--- | :--- |
| **路由专家（40L × 384）** | FP4 E2M1 + UE8M0/32（0.53125 B/param） | `543.58B × 0.53125 ≈ 288.8 GB`（`268.9 GiB`） | GPU HBM（EP 分片） |
| **骨干非路由 FP8/BF16 部分** | FP8（1.001 B/param）+ Embed/Head/Norm BF16 | `~10–13 GB` | GPU HBM |
| **DSpark（3L, 128 专家）** | 路由 FP4 + 其余 FP8/BF16 | `~8–9 GB` | GPU HBM（开启投机时） |
| **Engram 两大哈希表** | FP8 E4M3（1 B/p）+ UE8M0/32 SF（0.03125 B/p） | **`183.11 GiB` FP8 + `5.72 GiB` SF = `188.83 GiB`**（`202.8 GB`） | FP8 → Host DRAM（DeepEP V2.6 NCCL GIN `GDAKI`）；SF → GPU HBM `[A][D]` |
| **DeepSeek-ViT + Aligner** | BF16（0.485B params） | `~0.97 GB`（`0.90 GiB`） | 独立 E 节点或随 P 节点 |
| **Global KV Cache (64K)** | FP4 Main KV + MXFP4 Indexer K（`890 B/tok`） | **`0.0543 GiB`（58.3 MB）** | HBM + 持久 SSD（TTL ≥ 72h）`[B]` |
| **Global KV Cache (1M)** | 同上（`890 B/tok`） | **`0.8691 GiB`（933.2 MB）** | HBM + 持久 SSD `[B]` |
| **SWA KV Cache (40L, 固定)** | FP8 + UE8M0/32（`528 B/tok/layer`） | **`2.58 MiB / seq`**（与上下文长度无关） | HBM 环形缓冲 + 10% Host DRAM 池（分钟级 TTL）`[B]` |

### 7.3 ASCII/Unicode 字节级内存布局图：40+3 层 CED 参数分布与异构存储切分

```layout:topology
╔══════════════════════════════════════════════════════════════════════════════╗
║  DeepSeek-V4.1-Flash (763.21B)  40+3 层 CED 拓扑 × GPU HBM / Host DRAM 切分  ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  [1] 40+3 层 CED 参数与 KV/Index 角色分布（从左至右 = 层深度 L0 → L42）      ║
║  ┌───────────────┬─────────────────────────────────────────┬───────────────┐ ║
║  │ ViT + Aligner │        Causal Encoder (L0..L19)         │ Decoder(20..39│ ║
║  │  32L + 2L MLP │  20 层 | 275.12B (含 Engram 投影 0.31B) │ 20L | 275.12B │ ║
║  │   0.485B BF16 │  Prefill 激活 ≈ 7.89B (8B)              │ Decode +≈7.6B │ ║
║  │  (~0.90 GiB)  ├─────┬─────┬────────┬────────┬───────────┼───┬───┬───┬───┤ ║
║  │  [E 节点/P节点]│ L0  │ L1  │ L2..L7 │ L8..L13│ L14..L19  │20 │24 │28 │32+│║
║  │               │ SWA │★E#0 │ m=2 F+R│ m=2 F+R│★E#1 F+R   │F+C│RI │RI │RI │ ║
║  └───────────────┴─────┴─────┴────────┴────────┴───────────┴───┴───┴───┴───┘ ║
║      ★ E#0/E#1 = Engram 挂点 (L1, L14 前)     F = Full KV+Idx   R = Reuse    ║
║      F+C = L20 Full + CandidatePool(16384)    RI = Reindex(复用 L20 KV)      ║
║                                               └─ L37..L39 输入均值 ──┐       ║
║                                                                      ▼       ║
║                                            ┌──────────────────────────────┐  ║
║                                            │ DSpark (L40..L42, mtp.*)     │  ║
║                                            │ 3L 纯 SWA | 128E top-3       │  ║
║                                            │ 14.23B (~7.4-8.5 GB MXFP4/8) │  ║
║                                            └──────────────────────────────┘  ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  [2] 集群权重与内存平面切分（全模型总计 ≈ 476–478 GiB 权重 + 动态 KV 池）    ║
║                                                                              ║
║  ┌─ GPU HBM 平面（按 EP/TP 跨卡切分；注：示例单卡视图按集群总容量 ÷ EP） ──┐ ║
║  │  ████████████████████████████████████████████████  Backbone 551.88B      │║
║  │  ├─ 路由专家 (543.58B, MXFP4 E2M1+UE8M0/32)        268.95 GiB (288.8 GB) │║
║  │  ├─ 非路由 FP8 (6.86B: Attn/Shared/EngramProj等)     ~6.59 GiB           │║
║  │  └─ Embed(BF16)+Head(FP32)+Gate/mHC(FP32) (1.44B)    ~4.14 GiB           │║
║  │  ▒▒▒▒▒▒▒▒ DSpark 草稿头 (14.23B, MXFP4/FP8/BF16)     ~7.3–8.5 GiB        │║
║  │  ▓▓ Engram UE8M0/32 Scale Factor (全量复制/LSA 域)    5.72 GiB (3.125%)  │║
║  │  ░░ ViT + Aligner (0.485B, BF16, 可独立驻留 E 节点)   0.90 GiB (0.97 GB) │║
║  │  ── 动态区: Global KV (890 B/tok) + SWA 环形缓冲 + 10 GiB Indexer 上限   │║
║  └──────────────────────────────────────────────────────────────────────────┘║
║        ▲                                             ▲                       ║
║        │ NVLink / LSA 拉取 SF                        │ DeepEP V2.6 NCCL GIN  ║
║        │ (5.72 GiB HBM)                              │ (GDAKI 单边 RDMA GET) ║
║  ┌─────┴─────────────────────────────────────────────┴──────────────────────┐║
║  │  CPU Host DRAM 平面（每机共享 fd + NCCL GIN 注册，零 GPU 常驻压力）      │║
║  │  ████████████████████████████████████████████████  Engram FP8 E4M3 表    │║
║  │  ├─ L1  表 #0: 384,006,168 × 256 (24 素数桶)        91.55 GiB            │║
║  │  └─ L14 表 #1: 384,016,682 × 256 (24 素数桶)        91.56 GiB            │║
║  │  合计 Engram FP8 权重体量                         183.11 GiB (196.61 GB) │║
║  │  ── 短期池: 10% Host DRAM 存 SWA KV (2.58 MiB/seq, 分钟级 TTL)           │║
║  └──────────────────────────────────────────────────────────────────────────┘║
╠══════════════════════════════════════════════════════════════════════════════╣
║  [3] Global KV 单 Token 字节布局（α = 0.5+0.5+0.5+1.0 = 2.5 slots/tok）      ║
║  ┌──────────────────────────────────────┬───────────────────────────┐        ║
║  │ Main KV Slot (512d) = 288 B          │ Indexer K Slot (128d)=68B │= 356 B ║
║  ├─────────────────────────┬────────────┼──────────────┬────────────┤/slot   ║
║  │ FP4 E2M1 数据 (256 B)   │ E4M3/16    │ FP4 E2M1     │ UE8M0/32   │        ║
║  │ 512 × 0.5 B             │ (32 B)     │ (64 B)       │ (4 B)      │        ║
║  └─────────────────────────┴────────────┴──────────────┴────────────┘        ║
║  总计 = 2.5 × 356 B = 890 B/tok  ==>  64K: 58.3 MB  |  1M: 933.2 MB (0.87G)  ║
╚══════════════════════════════════════════════════════════════════════════════╝
```
> **注**：单卡 HBM 实际占用 = `(Backbone ~279.7 GiB + DSpark ~7.3–8.5 GiB) / EP + Engram SF 5.72 GiB`（不含 TP 复制的 Embed/Head 与运行时激活/CUDA Graph/KV 池）；例如在 `EP=8` 下，每卡路由专家权重约 **`33.62 GiB`**，在 `EP=32` 下降至 **`8.40 GiB`** `[D]`。`183.11 GiB` FP8 表与 `5.72 GiB` UE8M0 scale 合计精确为 **`188.83 GiB`**（`202.8 GB`）`[A][D]`。

---

## 8. 性能数据与瓶颈分析

### 8.1 跨代压缩与官方基准摘要

- **Global KV Cache 压缩比**：单 token Global KV 降至 **890 B/token**，约为 DeepSeek-V4-Flash 的 **1/4**、DeepSeek-V1 的 **1/437** `[B]`（README Figure 1(b), 报告 p.1）。
- **Persistent KV Cache 压缩比**：叠加“SWA KV 不再落盘 SSD，改入每机 10% Host DRAM 短 TTL 池 + Encoder SWA Bounded Replay”，持久化总容量降至 DeepSeek-V4-Flash 的约 **1/8** `[B]`（报告 p.1, p.19 §3.2.1）。
- **Kernel 数量压缩**：占主干 75% 的 CSA2 Reuse 层在融合后仅需 **Prefill 15 个 kernel、Decode 11 个 kernel** `[B]`（报告 p.18–19 §3.2）。
- **代表性模型能力（官方报告 / README 摘录，`[B]`）**：
  - Base（552B 骨干，8B/16B 激活 vs V4-Pro-Base 1.6T / 49B）：MMLU-Pro `74.1`（vs `73.5`）、HumanEval `79.4`（vs `76.8`）、GSM8K `93.0`（vs `92.6`）、MMMU-Pro `56.5`、DocVQA `95.6`（报告 p.24 Table 1）。
  - Instruct（`reasoning_effort=100`）：Terminal-Bench 2.1 `90.6`、DeepSWE v1.1 `74.2`、Codeforces `3471`、AutomationBench `54.8`（README）。

### 8.2 瓶颈画像

1. **短/中上下文（≤ 64K）Decode**：主要受 **MoE 权重访存带宽** 主导（单 token 激活 ~16B 参数，线性层 32.26 GFLOPs vs 注意力+索引合计仅 5.10 GFLOPs）。FP4 路由专家 + Single-Pass mHC 减半激活访存 + DSpark 投机解码直接缓解这一瓶颈 `[D]`。
2. **超长上下文（256K–1M）Decode**：核心稀疏注意力仍锁定 `3.22 GFLOPs/token`，但 **4 个 Full Mode 索引器**（`L2, L8, L14, L20`）随上下文线性增长，到 1M 时达 `21.47 GFLOPs/token`（占总 FLOPs 约 38%），而 4 个层级 Reindex 层被候选池锁死在 `0.54 GFLOPs/token` `[D]`。
3. **长程 Agent 多轮 Prefill**：瓶颈在未命中后缀计算与 SSD→HBM KV 加载；CED 减半 Prefill 计算 + 890 B/tok 削减 4× 传输带宽 + SWA Bounded Replay 消除长程 SWA 回溯 `[B]`。

---

## 9. 关键结论与模块关系

### 9.1 源码与论文差异说明（必读核对表）

通过交叉比对 `DeepSeek_V41_Tech_Report.txt`、`config.json`、`hf_v41_flash/inference/*` 与 `DeepInfer`，本章共确认 **6 项值得注意的差异或容易误读之处**：

| 序号 | 维度 | 技术报告 / 模型卡表述 `[B]` | 源码 / 配置真实实现 `[A]` | 影响与解读 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **CED Prefill 截断** | Prefill 仅跑 20 层 Encoder，Decoder 从 `H_{L/2}` 投影全局 KV 并仅对末尾 `128` tokens 做 Bounded Replay（p.9, p.20） | HF `inference/model.py#L1264-L1270` Prefill 仍完整执行 **40 层**，无截断与 Bounded Replay | `L20` 的输入本身就是 `H_20`，因此**数学等价**于 Eq. (1)，但 HF 参考脚本未实现 Prefill 省算力；生产加速在 `DeepInfer` 的 `yoco.py` 实现 |
| 2 | **`yoco_swa_share_hidden` 默认值** | CED 中 Decoder 的 SWA KV 取自**各 Decoder 层自身** `H_l`（p.9 §2.2） | `DeepInfer` 通用 `v4_modules/attn.py#L264` 中 `cfg.get("yoco_swa_share_hidden", True)` 默认为 `True` | `DeepInfer` 支持可配置共享/非共享两种语义；部署 V4.1-Flash 须由运行配置显式控制 |
| 3 | **`wo_a` 权重精度** | `config.json` 顶部全局声明 `quant_method: "fp8"` 32×32 `ue8m0` | HF `convert.py#L157-L173` 将 `wo_a` **离线反量化为 `bf16`**；`DeepInfer` `v41f_projections.py#L48` 保留 **`fp8_e4m3fn`** | 属于参考实现（PyTorch `einsum` 兼容性）与生产融合内核（SM100/SM103 / Ascend `dav-3510`）的工程实现差异 |
| 4 | **Engram 参数与存储位置** | “196B 参数”、“FP8 嵌入经 RDMA 从 Host 预取并带 scale 直喂 GEMM”（p.13, p.18） | 精确表参数为 **`196.6138B`**（另有 `0.3147B` 投影权重）；HF `model.py#L309-L320` **驻留 GPU 且反量化为 `bf16`**；`DeepInfer` 默认 `cpu`（`183.11 GiB` FP8 DRAM + `5.72 GiB` SF HBM，走 DeepEP V2.6 NCCL GIN `GDAKI`） | 报告取整为 196B；HF 为简化参考代码而未实现 Host→GPU RDMA 异步预取 |
| 5 | **ViT 最大输入分辨率** | “最高约 `1344 × 1344` 像素”（p.8, p.23） | `max_image_tokens=1024` 且计入 `IMAGE_NEW_LINE`/首尾符；`1344×1344` 产生 `1058 > 1024` tokens，故 `image_processor.py` 实际缩放至 **`1302 × 1302`**（`994` tokens） | 报告用词为 “approximately 1344×1344”（对应 32×32=1024 个纯 patch，未含行尾换行符） |
| 6 | **DSpark `block_size` 与调度闭环** | 3 层草稿头一次预测 5 个位置，带置信度调度验证（p.14 §2.4.3） | `config.json` 为 `dspark_block_size=5`；HF `model.py` 未接入验证循环（仅留 `forward_spec`），且 `__main__` 自测（`L1302`）用 `6` | 完整投机解码循环与 CUDA Graph 需看 `DeepInfer` 的 `mtp/dflash.py` |

### 9.2 核心结论

- **架构主轴清晰**：DeepSeek-V4.1-Flash 不是单纯的“增大 MoE”，而是围绕 **Prefill 减半（CED）+ Global KV 极限压缩（CSA2 + FP4 = 890 B/tok）+ 持久化瘦身（1/8 + Bounded Replay）+ 单遍残差融合（Single-Pass mHC）+ 记忆解耦（196B Engram）+ 投机加速（DSpark）** 协同设计的推理友好型多模态架构。
- **模块依赖关系**：`DeepSeek-ViT` 仅在首块注入嵌入，与 `Engram` 通过 `DEAD` 掩码隔离；`CED` 的 `H_20` 边界是 `CSA2` 压缩率从 `2` 切换到 `1` 及 `Hierarchical Sparse Indexer` 候选池建立的同一分界线；`Single-Pass mHC` 贯穿全部 40+3 层，并在 `L37..L39` 处向 `DSpark` 输出 4 路残差均值。

### 9.3 线上排障、性能剖析与源码精读路线（Debug, Profiling & Reading Playbook）

#### A. 典型生产排障场景（4 大高频故障）

| 场景类别 | 现象 / 报警特征 | 根因定位（直指源码契约） | 排查与修复动作 |
| :--- | :--- | :--- | :--- |
| **1. 精度偏差 / Logits 漂移** | 与 HF 参考输出 KL 散度偏大、长对话偶发 NaN 或 DSpark 接受率骤降 | ① `wo_a` 在 HF 为 `bf16`、DeepInfer 为 `fp8_e4m3fn`；② `Expert.forward` 中 `gate` **仅钳上界** `≤10` 而 `up` 双边钳位 `[-10, 10]`；③ `yoco.py#L39` 的 `yoco_swa_share_hidden` 默认 `True`（若未显式覆写会导致 Decoder 误共享 SWA 隐状态）；④ DSpark 误取 `L37..L39` 输出而非进入 Block 前的 4 路残差均值 | 先用 `DEEPINFER_ENFORCE_EAGER=1` 关闭 CUDA Graph 复现；核对 `v41f_projections.py`、`yoco.py#L39` 与 `dflash.py` 采样点；逐层对比 `H_20` 与 `L37..39` 输入均值；检查 `sqrtsoftplus` 归一化项 `+ 1e-20` 与 `rms_norm_eps=1e-20` 未被误改为 `1e-5` |
| **2. 显存 OOM / Host-GPU 失衡** | 启动即 OOM（突然多出 ~183 GiB 占用）或 1M 超长请求 Prefill/Decode 显存爆炸 | ① 误设 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE=1`（或在 `DEEPINFER_ACCELERATOR=ascend` 下自动触发），导致 `183.11 GiB` FP8 Engram 表全量灌入 HBM；② 长序列 Indexer 临时得分矩阵超过 `DEEPINFER_INDEX_ATTN_MEMORY_LIMIT`（默认 `10 GiB`）；③ `EP` 切分不足（如 `EP=8` 单卡路由专家已达 `33.6 GiB`） | 检查 `environ.py#L155` 与运行日志 `engram_device`；NVIDIA SM100/SM103 集群保持 CPU DRAM 模式并确认 **DeepEP V2.6 NCCL GIN (`GDAKI`)** 注册内存上限充足；长上下文场景收紧并发或上调/分块 Indexer workspace |
| **3. 长程 Agent Prefill 延迟突增** | TTFT 随 Prompt 长度翻倍、未达预期的 8B 激活吞吐 | ① YOCO Prefill 截断未命中（退化为全 40L 执行，如参考实现行为）；② 前缀缓存失效且未启用 Encoder/Decoder SWA Bounded Replay；③ 256K–1M 下 4 个 Full Indexer（`L2,8,14,20`）线性项飙升（1M 达 `21.47 GFLOPs/tok`） | 验证 `deepseek.py` `_init_yoco` 生效且 `n_prefill_layer=20`；确认 `Global KV`（`890 B/tok`）命中 SSD 且仅重放末尾 `n_win=128` tokens；检查 `DeepSelect` / `FlashMLA`（SM100/SM103 + `dav-3510`）是否走了 FP4 Indexer 融合路径 |
| **4. 多模态图文混排异常** | 图像描述胡言乱语、图文混合批次专家负载尖峰或网格 shape 断言失败 | ① `token_types >= 0` / `engram_mask = ~image_mask` 缺失，图像槽位未标 `DEAD=-1` 污染 Engram n-gram 哈希且门控未清零；② MoE 路由器未切到 `bias_vl`（文本/图像负载相互掩盖）；③ 外部按 `1344×1344 → 32×32=1024` 计算 token 数，忽略 `IMAGE_NEW_LINE`（实需 `1058 > 1024`） | 断言 Prefill 图像跨度满足 `n_llm_h * (n_llm_w + 1) + 2 ≤ 1024`（`1344×1344` 应缩放至 `1302×1302` / `994` tokens）；检查 `deepseek_vl.py` 传入的 `token_types` 与 `image_mask`；开启 `DEEPINFER_SHOW_EPLB_DETAIL=1` 观察图文批次专家分布 |

#### B. 分层性能剖析 Checklist

- **Prefill（TTFT）**：核对 `L0..L19` 与 `L20..L39` 边界 `H_20` 截断耗时占比、Engram `engram_runtime.fetch` 是否与 `L0` 计算完全重叠（`DEEPINFER_ENABLE_CUDAGRAPH_TIMER=1`）、Reuse 层 kernel 数是否贴近官方融合目标（Prefill `15` / Decode `11`）。
- **Decode（TPOT / TPS）**：区分 `≤64K`（MoE MXFP4 权重带宽墙）与 `256K–1M`（4 层 Full Indexer 计算墙）；统计 `DEEPINFER_USE_NEXTN_DECODE=5` 下 DSpark 平均接受长度与 `Confidence Head` 校准温度 `DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE`。
- **多模态与存储**：观测 E 节点 GPU `rgb_pad_to_patches` + `_split_cached_prefix` 命中率、3FS/SSD 读取 `890 B/tok` 带宽利用率与 Host DRAM SWA 池 TTL 淘汰率。

#### C. 3 阶段源码精读路线

1. **阶段 1 — 配置与张量契约（~30 分钟）**：依次通读 `HF config.json#L1-L170` → `inference/config.json#L1-L66` → 本章 §4.2 / §4.4 / §7.3，手算验证 `551.88B` 骨干、`196.61B` Engram（`183.11 + 5.72 GiB`）与 `890 B/tok` Global KV。
2. **阶段 2 — 参考实现前向闭环（~1 小时）**：顺着 `inference/model.py#L1244-L1285`（`Transformer.forward`）→ `#L970-L996`（Single-Pass mHC `Block`）→ `#L811-L906`（`Gate/Expert/MoE`）→ `engram.py#L17-L184` → `vision.py` & `image_processor.py`，建立零歧义的数学心智模型。
3. **阶段 3 — 生产引擎与底层算子衔接（~2 小时）**：深入 `DeepInfer` 的 `deepseek.py` + `v4_modules/yoco.py` + `v4_modules/hc.py` + `v4_modules/v41f_projections.py` + `mtp/dflash.py` + `deepseek_vl.py`，随后按需跳读下方跨章索引中的 **FlashMLA（SM100/SM103 + `dav-3510`）**、**DeepGEMM** 与 **DeepEP V2.6（NCCL GIN `GDAKI`）**。

---

## 10. 参考文献与跨章索引

### 参考文献

1. DeepSeek-AI (2026). *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*. 本地文本：`sources/DeepSeek_V41_Tech_Report.txt`（Pages 1–24）。
2. Hugging Face 官方模型仓库（锁定 SHA `314113f8a7dadb388215396ba5fbee2c610a04d6`）：[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6)。
3. DeepInfer 生产推理引擎（锁定 SHA `cdd32f0ce5827ccdb817745d961d27c5353ec61e`）：[deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer/tree/cdd32f0ce5827ccdb817745d961d27c5353ec61e)。

### 跨章索引

- **上一章**：[00_总览与技术地图.md](./00_总览与技术地图.md) —— 全栈技术地图、15 张核心架构图索引与跨代误区纠偏。
- **下一章**：[02_CED与Attention.md](./02_CED与Attention.md) —— 深入 CED 边界切换、YOCO Prefill 截断、`Compressor`、CSA2 Full/Reindex/Reuse 与 SWA Bounded Replay 源码。
- **核心模块章节**：
  - [03_MoE与专家路由.md](./03_MoE与专家路由.md) —— `sqrtsoftplus`、模态感知 `bias_vl`、MXFP4 专家 GEMM 与 EPLB 动态负载均衡。
  - [04_Engram与mHC.md](./04_Engram与mHC.md) —— Mega-mHC 单遍融合 kernel 与 196B Engram（`183.11 GiB` DRAM + `5.72 GiB` SF HBM）异步预取。
  - [05_DSpark推测解码.md](./05_DSpark推测解码.md) —— 3 层 DSpark、Markov Head、Confidence Head 与 CUDA Graph 捕获。
- **底层算子与系统章节**：
  - [06_FlashMLA源码.md](./06_FlashMLA源码.md) —— **FlashMLA（SM100/SM103 + `dav-3510`）** 稀疏注意力与 FP4 KV 内核。
  - [07_DeepGEMM源码.md](./07_DeepGEMM源码.md) —— `v41f_wv_o_proj`、`v41f_qkv_lora` 与 FP8/MXFP4 分块 GEMM。
  - [08_DeepEP源码.md](./08_DeepEP源码.md) —— **DeepEP V2.6（NCCL GIN `GDAKI`）** EP/Engram 单边 RDMA GET 通信引擎。
  - [11_DeepInfer推理引擎.md](./11_DeepInfer推理引擎.md) —— 生产引擎调度、ZOS 与 DFlash CUDA Graph 全景。
  - [12_KVCache与存储系统.md](./12_KVCache与存储系统.md) —— FP4 `890 B/tok` Global KV 布局、10% Host DRAM SWA 池与 3FS `vnext` 持久化存储。
  - [17_源码索引与参考资料.md](./17_源码索引与参考资料.md) —— 全栈锁定 SHA 源码索引与定量恒等式速查卡。
