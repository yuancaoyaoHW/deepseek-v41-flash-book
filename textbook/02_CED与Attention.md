# 第 02 章：CED 架构与 CSA2 Attention 深度导读

> **所属教材**：《DeepSeek-V4.1-Flash 架构与底层推理系统源码导读教材》
> **核心主题**：Causal Encoder-Decoder（CED）、Compressed Sparse Attention 2（CSA2）、Hierarchical Sparse Indexer、FP4 主 KV Cache（890 B/token 精确推导）与 SWA Bounded Replay
> **版本基线**：
> - `HF:DeepSeek-V4.1-Flash` commit `314113f8a7dadb388215396ba5fbee2c610a04d6`
> - `DeepInfer` commit `cdd32f0ce5827ccdb817745d961d27c5353ec61e`
> - `DeepSeek-V3` commit `9b4e9788e4a3a731f7567338ed15d3ec549ce03b`
> - `DeepSeek-V3.2-Exp` commit `87e509a2e5a100d221c97df52c6e8be7835f0057`
>
> **证据分级约定**：
> - `[A]`：本仓/上游源码与配置直接证实（附精确永久链接与行号）
> - `[B]`：官方技术报告《DeepSeek-V4.1-Flash Technical Report》直接证实（附页码与节号）
> - `[C]`：官方部署文档（如 `DeepInfer/doc/inference_deployment_qa.md`、`README.md`）直接证实
> - `[D]`：基于 `[A]/[B]/[C]` 的严格数学推导或工程推论
> - `[U]`：公开材料未披露或存在待核实边界

---

## 1. 本章技术目标

长周期 Agent 工作负载（Agentic Workloads）呈现典型的**重输入、多轮工具调用、超长前缀复用**特征 `[B]`（Abstract, p.1; Sec. 2.2, p.9）。在这种场景下，传统 Decoder-only 架构面临双重瓶颈：

1. **Prefill 计算昂贵**：KV Cache 未命中或工具返回新内容时，需要完整重算全部 40 层；
2. **KV Cache 存储与带宽受限**：长上下文（最高 1M tokens）同时压榨 HBM（运行时 Global KV）、主机 DRAM（短期 SWA KV）与 SSD/3FS（72h–7d 持久化 KV）。

本章围绕 DeepSeek-V4.1-Flash 的两大核心架构创新——**CED** 与 **CSA2**（含 **Hierarchical Sparse Indexer** 与 **FP4 Main KV Cache**）——建立从论文公式、配置映射到生产级推理引擎源码（`DeepInfer`）的完整认知闭环。读完本章，你将能够：

1. 用数据流图讲清 20 层 Causal Encoder 与 20 层 Decoder 如何解耦 Prefill（激活 8B）与 Decode（激活 16B），以及 **SWA Bounded Replay** 如何让绝大多数 prompt token 跳过完整 Decoder 计算。
2. 完整映射 `config.json` 中 43 项 `compress_ratios` 与每一层的静态 CSA2 模式（Pure SWA / Full / Reindex / Reuse / DSpark-SWA）。
3. 推导从 **MLA（V3）→ DSA（V3.2-Exp）→ CSA2（V4.1-Flash）** 的数学演进与张量维度变化，杜绝跨代参数串代。
4. 逐字节核算 **890 bytes/token** 的 Global KV Cache（HBM 常驻 + 3FS 持久化）以及 **528 bytes/token** 的 SWA KV Cache（主机 DRAM 短期池）。
5. 精读 `hf_v41_flash/inference/model.py`、`kernel.py` 以及 `DeepInfer` 的 `attention_backend.py`、`input_metadata/yoco.py`、`v4_modules/{yoco,cross_layer,attn,index_attn,v41f_projections}.py`、`tilelang_ops/cuda/{compress,candidate_blocks,store_kv_cache,swa_index}.py` 核心实现，理解 Prefill 与 Decode 截然不同的执行路径。

---

## 1.5 Infra 工程师 60 秒速查卡（Architecture Cheat Sheet）

> [!NOTE]
> 本卡汇总 CED + CSA2 线上部署、排障与算子开发的高频硬约束，全部数值与默认项均来自 `config.json` / `DeepInfer` 源码 `[A]` 及官方报告 `[B]`/`[C]`。

### 核心不变量（Invariants）

1. **拓扑划分**：主干 `40` 层 = Encoder `L00–L19`（2 层 Pure SWA + 18 层 CSA2 `m=2`）+ Decoder `L20–L39`（20 层 CSA2 `m=1`），尾部另接 `L40–L42` 共 3 层 DSpark-SWA 草稿层（`compress_ratio=0`）`[A]`。
2. **源层解耦**：`kv_source_layer_ids = [2, 8, 14, 20]`（4 层产 Global KV & Indexer K）；`index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`（8 层做打分）；`candidate_source_layer_id = 20`（唯一候选块池生成层）`[A]`。
3. **因果与末块保护**：压缩条目仅在组内末 token 到达后可见（$\text{clen}_t = \lfloor (t+1)/m \rfloor$）；`L20` 生成 2048×8 候选池时**必须**将未满末块 `b == floor((clen_t - 1) / 8)` 分数强制置 `+inf`，防止最新 token 被历史满块挤出 `[A]`。
4. **先分叉后旋转量化**：`Indexer K` 必须从 **Pre-RoPE** Main KV latent 投影后再独立施加位置 $p_j = j\cdot m$ 的 RoPE；Main KV 采用 `group=16, E4M3`（288 B/entry），Indexer K 采用 `group=32, UE8M0`（68 B/entry，**已移除 Hadamard 旋转**）`[A]`。
5. **Replay 下界**：启用 YoCo 截断时必须满足 `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS >= window_size (128) + get_runtime_backtracking_tokens(max_nextn)`（MTP 下预留 `max(DEEPINFER_MAX_BACKTRACKING_TOKENS, 3*max_nextn+1)`）`[A]`。
6. **算子与硬件边界**：`FlashMLA` 当前版本仅限 NVIDIA **`SM100/SM103`** 与华为昇腾 **`dav-3510`**（Ascend 950 NPU，已移除 Hopper 及旧 V3/V3.2/V4.0 支持）`[A]`（[`README.md#L47-L49`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md#L47-L49)、[`setup.py#L253`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/setup.py#L253)）；`DeepSelect` 基于**随机块序阈值筛选**（无排序 `sorted_index=False`、`return_value=False` 性能最优）`[A]`（[`DeepSelect-deep-dive.zh.md#L11-L53`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/docs/DeepSelect-deep-dive.zh.md#L11-L53)）。

### CSA2 三模式与 `890 B/tok` 速查

| 模式 | 层 ID（主干 38 层 CSA2） | Main KV 来源 | Indexer 行为 | 候选域 | Kernel / 层（Prefill / Decode） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Full** (4 层) | `L02, L08, L14` (`m=2`), `L20` (`m=1`) | 自产并写 `ca_cache` | 自产 `index_k` + 全范围打分 Top-512 | 仅 `L20` 产 `2048×8` 池 | — |
| **Reindex** (4 层) | `L24, L28, L32, L36` (`m=1`) | 复用 `L20` | 复用 `L20` `index_k` + 重打分 Top-512 | 限 `L20` 池（≤16,384） | — |
| **Reuse** (30 层) | 其余 15 Enc + 15 Dec | 复用最近 Full 层 | 跳过 Indexer（复用 `topk_idxs`） | — | **15 / 11** `[B]` |

**Global KV 速算**：`3×(1/2) + 1×(1/1) = 2.5 entry/tok` × `(288 B Main KV + 68 B Indexer K) = 2.5 × 356 B =` **`890 B/tok`**（含 RoPE，**不含** SWA DRAM 短期池 `528 B/tok`）`[A][B]`。

### 关键 `DEEPINFER_YOCO_*` 与相关开关

| 开关 / 配置项 | 默认值 | 取值 / 约束 | 作用与来源 `[A]` |
| :--- | :--- | :--- | :--- |
| `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` | `"off"` | `off` / `mask` / `compact` | `compact` 真正裁剪 `L20` 后 query；`mask` 仅收窄 SWA 可见域用于等价校验（[`environ.py#L207-L209`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L207-L209)） |
| `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS` | `0` | 生产推荐 `140`（`>= 128 + backtrack`） | Decoder Bounded Replay 保留末尾 query 数（[`environ.py#L210-L213`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L210-L213)） |
| `DEEPINFER_MAX_BACKTRACKING_TOKENS` | `0` | 与 `DEEPINFER_USE_NEXTN_DECODE` (默认 `5`) 联动 | `get_runtime_backtracking_tokens()` 计算回退预留（[`environ.py#L232-L235`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L232-L235)） |
| `cfg["yoco_swa_share_hidden"]` | `True` | `bool`（模型配置项，非 env） | 开启时 `L20–L39` 的 `kv_swa` 从 `shared_hidden_bf16` 投影（[`yoco.py#L39`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L39)） |

### 主瓶颈象限与 Top-3 必读源码

- **Prefill Compute**：仅激活 Encoder **~8B** + Decoder 末尾 `≤140` token；**Decode Attention/Indexer**：`L20` Full Indexer 仍为 $\mathcal{O}(N)$，是超长上下文高并发 Decode 头号热点（`L24–L36` 已压至 $\mathcal{O}(16,384)$）。
- **HBM Capacity**：1M 上下文 Global KV 仅 **~933.2 MB/req**；**3FS Persistent KV**：仅存 Global KV，SWA 留宿主机 DRAM（`1.35 MiB/seq`）。
- **必读 Top-3 源码**：① [`HF:inference/model.py#L614-L791`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L614-L791)（CSA2 参考逻辑与量化分流）；② [`DeepInfer:cache_common.py#L95-L125`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L95-L125)（物理字节布局真值）；③ [`DeepInfer:v4_modules/attn.py#L731-L782`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L731-L782)（`_store_yoco_full_kv` 边界写入）。

---

## 2. 架构图与文字解读

### 2.1 图 2：CED 数据流图（含 Prefill 跳过与 SWA Bounded Replay）

DeepSeek-V4.1-Flash 主干共 `num_hidden_layers = 40` 层 `[A]`（[`config.json#L27`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L27)），划分为前 20 层 **Causal Encoder（L00–L19）** 与后 20 层 **Decoder（L20–L39）** `[B]`（Sec. 4.2.1, p.21–22）。

```mermaid
flowchart TD
    IN["Prompt Tokens x[0..N-1]"] --> EMB["Embedding + Engram (L01, L14) + mHC (hc_mult=4)"]
    EMB --> ENC_SWA["Encoder Pure SWA: L00-L01 (compress_ratio=0, W=128)"]
    ENC_SWA --> ENC_G1["Encoder Group 1: L02(Full) + L03-L07(Reuse) (m=2)"]
    ENC_G1 --> ENC_G2["Encoder Group 2: L08(Full) + L09-L13(Reuse) (m=2)"]
    ENC_G2 --> ENC_G3["Encoder Group 3: L14(Full) + L15-L19(Reuse) (m=2)"]

    ENC_G1 -. "写入 Global KV (m=2, FP4 E2M1+E4M3/16)" .-> GKV["Global KV Cache (HBM + 3FS, 890 B/tok)"]
    ENC_G2 -. "写入 Global KV (m=2)" .-> GKV
    ENC_G3 -. "写入 Global KV (m=2)" .-> GKV
    ENC_SWA -. "SWA State (528 B/tok, DRAM 短期池)" .-> ESWA["Encoder SWA Cache (L00-L19, 134 tok/seq)"]
    ENC_G3 -. "SWA State (仅 L00-L19 落盘 DRAM)" .-> ESWA

    ENC_G3 --> HL2["Encoder 末层隐藏状态 H_{L/2} (Layer 19 输出)"]

    subgraph DEC_PATH["Decoder 阶段 (L20-L39, m=1, 激活 8B)"]
        direction TB
        FULL_KV["Full 分支 (所有 Prompt Tokens 0..N-1): _store_yoco_full_kv()"]
        HL2 --> FULL_KV
        FULL_KV --> L20_KV["L20 投影 Global KV (m=1) & Indexer K (MXFP4)"]
        L20_KV -. "写入 Global KV (m=1, 356 B/tok)" .-> GKV

        TRUNC["YoCo 边界截断 (compact 模式, keep_tokens=140)"]
        HL2 --> TRUNC
        TRUNC --> SKIP["前 N - 140 个 Prompt Tokens 直接跳过完整 Decoder 层!"]
        TRUNC --> REPLAY["末尾 140 Tokens (覆盖 W=128 + 回退余量) 进入 SWA Bounded Replay"]
        REPLAY --> DEC_G1["Decoder Group 1: L20(Full, CandSrc) + L21-L23(Reuse)"]
        DEC_G1 --> DEC_G2["Decoder Group 2-5: L24/28/32/36(Reindex, UsesCand) + 各3 Reuse"]
        DEC_G2 --> DSWA["Decoder SWA Cache (仅 Decode 用, 不入持久化存储)"]
        DEC_G2 --> HEAD["Norm + LM Head (采样首 Token)"]
    end
```

**文字解读**：

- **Prefill 只激活 8B，Decode 激活 16B**：由于 Decoder 唯一的 KV source 是 `L20`，其 Global KV（以及 `L20` 的 Indexer K）直接从 Encoder 末层隐藏状态 $H_{L/2}$（即 `L19` 输出）投影得出，无需经过 `L20–L39` 的 MoE 与完整 Attention 层即可写满整个上下文的 Global KV Cache `[B]`（Sec. 2.2, p.9; Abstract, p.1）。
- **两处 SWA Bounded Replay** `[B]`（Sec. 3.2.2, p.20）、`[C]`（[`inference_deployment_qa.md#L235-L242`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L235-L242)）：
  1. **Encoder SWA Bounded Replay**：当持久化 3FS 命中 Global KV、但主机 DRAM 短期池中的 Encoder SWA KV（L00–L19）失效时，仅重放命中前缀末尾的 `128` 个 token（并与未命中后缀一起前向），重放段只重建 SWA KV，复用已命中的 Global KV，既不重算也不覆写。
  2. **Decoder SWA Bounded Replay**：即使命中或刚算完 Encoder，Decoder 的逐层 SWA KV（L20–L39）精确重建本需要重算 $20 \times 128 = 2560$ 个 token；改为每次 prefill 只重放 prompt 末尾受限窗口（默认 `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140`，覆盖 `window_size=128` + 回退余量），并将 SWA 注意力截断在 $[\max(s, i-W+1), i]$ 内。
- **DeepInfer 的 compact 与 mask 双模式** `[A]`（[`environ.py#L207-L213`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L207-L213)、[`yoco.py#L70-L104`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/input_metadata/yoco.py#L70-L104)）：
  - `mask` 模式保留全部 query，仅收窄 SWA 可见域 pivots（用于精度等价验证）；
  - `compact` 模式在 `L20` 边界调用 `compact_yoco_boundary()` 真正裁剪隐藏状态与残差张量，只将保留区间送入 Decoder 层，同时保留 `consumer_full_hidden` / `consumer_full_metadata` 供 `L20` 的 `_store_yoco_full_kv()` 写入全长 Global KV。

---

### 2.2 图 4：DSA / CSA2 Attention 计算图（三模式 + Hierarchical Sparse Indexer）

CSA2 将 **KV 共享（`kv_source_layer_ids=[2, 8, 14, 20]`）** 与 **Top-K 索引复用（`index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36]`）** 解耦，静态赋予每一层 **Full / Reindex / Reuse** 三种模式之一 `[B]`（Fig. 4, p.10; Sec. 2.3.1, p.10–11）、`[A]`（[`config.json#L106-L127`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L106-L127)）。

```mermaid
flowchart LR
    subgraph FULL["Full Mode (L02, L08, L14, L20)"]
        direction TB
        F_X["输入 hidden x (L20 取自 H_{L/2})"] --> F_COMP["Compressor (L02/08/14: m=2 门控池化; L20: m=1 线性投影) + RMSNorm(512)"]
        F_COMP --> F_PRE["Pre-RoPE Latent (512维)"]
        F_PRE --> F_IK["wk(512->128) + k_norm + RoPE(64) + MXFP4量化 (68 B/entry)"]
        F_PRE --> F_ROPE["RoPE(64) + FP4 E2M1/E4M3-16 量化 (288 B/entry)"]
        F_X --> F_Q["wq_a(5120->1280) + q_norm + wq_b(1280->64x512) + RoPE(64)"]
        F_Q -. "qr(1280)" .-> F_IQ["Indexer wq_b(1280->32x128) + RoPE(64) + MXFP4"]
        F_X --> F_IW["weights_proj(5120->32)"]
        F_IQ --> F_IDX["Lightning Indexer (全范围 ReLU加权打分) -> Top-512 Indices"]
        F_IK --> F_IDX
        F_IW --> F_IDX
        F_IDX --> F_CAND["仅 L20: 块内 max 聚合 (block_size=8), Top-2048 块 = 16,384 候选位置"]
        F_X --> F_SWA["wkv(5120->512) + kv_norm + RoPE(64) + MXFP8 (528 B/tok, W=128)"]
        F_SWA --> F_ATTN["Core Sparse Attn (64 heads, d=512, W=128 + Top-512, attn_sink)"]
        F_ROPE --> F_ATTN
        F_IDX --> F_ATTN
        F_Q --> F_ATTN
        F_ATTN --> F_OUT["逆 RoPE(64) + 分组 wo_a (8 groups: 4096->1024) + wo_b (8192->5120)"]
    end

    subgraph REINDEX["Reindex Mode (L24, L28, L32, L36)"]
        direction TB
        R_X["当前层 hidden x"] --> R_Q["自算 Main Q (64x512) & SWA KV (W=128, MXFP8)"]
        R_X --> R_IQ["自算 Indexer Q (32x128, MXFP4) & weights_proj (32)"]
        R_SRC_IK["复用 L20 的 Indexer K (MXFP4)"] --> R_IDX["仅在 L20 候选池 (<=16,384 位置) 内打分 -> 新 Top-512 Indices"]
        R_CAND["复用 L20 候选块索引 (2048 x 8)"] --> R_IDX
        R_IQ --> R_IDX
        R_SRC_MKV["复用 L20 的 Main KV (FP4)"] --> R_ATTN["Core Sparse Attn (W=128 + 新 Top-512)"]
        R_Q --> R_ATTN
        R_IDX --> R_ATTN
        R_ATTN --> R_OUT["逆 RoPE + 分组 wo_a / wo_b"]
    end

    subgraph REUSE["Reuse Mode (其余 30 个 CSA2 层)"]
        direction TB
        U_X["当前层 hidden x"] --> U_Q["自算 Main Q (64x512) & SWA KV (W=128, MXFP8)"]
        U_SRC_MKV["复用最近 Full 层 Main KV (FP4)"] --> U_ATTN["Core Sparse Attn (W=128 + 复用 Top-512)"]
        U_SRC_IDX["复用最近 Full/Reindex 层 Top-512 Indices"] --> U_ATTN
        U_Q --> U_ATTN
        U_ATTN --> U_OUT["逆 RoPE + 分组 wo_a / wo_b (Prefill 15 / Decode 11 Kernels)"]
    end

    F_ROPE -. "shared_attn.compress_kv" .-> R_SRC_MKV
    F_ROPE -. "shared_attn.compress_kv" .-> U_SRC_MKV
    F_IK -. "shared_attn.index_k" .-> R_SRC_IK
    F_CAND -. "shared_attn.candidates" .-> R_CAND
    F_IDX -. "shared_attn.topk_idxs" .-> U_SRC_IDX
    R_IDX -. "shared_attn.topk_idxs" .-> U_SRC_IDX
```

**关键参数核对（全部来自 `config.json` `[A]`）**：

| 模块 | 参数名 (`config.json`) | 数值 | 作用与物理意义 |
| :--- | :--- | ---: | :--- |
| **主注意力** | `num_attention_heads` | `64` | Query 头数 |
| **主注意力** | `num_key_value_heads` | `1` | 单共享 KV 头（MQA 形式，不解压回多头） |
| **主注意力** | `head_dim` | `512` | 单头总维度（含 `448` nope + `64` rope） |
| **主注意力** | `qk_rope_head_dim` | `64` | 旋转位置编码子维度（尾部 64 维） |
| **主注意力** | `q_lora_rank` | `1280` | Query 低秩瓶颈维度 |
| **输出投影** | `o_groups` / `o_lora_rank` | `8` / `1024` | 8 组块对角低秩投影：`[8×4096→8×1024→5120]` |
| **SWA 分支** | `sliding_window` | `128` | 局部滑动窗口大小 $n_{\text{win}}$ |
| **KV 共享源** | `kv_source_layer_ids` | `[2, 8, 14, 20]` | 唯一产生并存储 Global KV + Indexer K 的 4 层 |
| **索引源** | `index_source_layer_ids` | `[2, 8, 14, 20, 24, 28, 32, 36]` | 唯一执行 Indexer 打分并更新 Top-512 的 8 层 |
| **Indexer** | `index_n_heads` / `index_head_dim` / `index_topk` | `32` / `128` / `512` | 32 头、128 维、每 query 选 Top-512 压缩位置 |
| **分层候选池** | `candidate_source_layer_id` | `20` | 仅 Decoder 首层 L20 构建候选块池 |
| **分层候选池** | `candidate_topk_blocks` / `candidate_block_size` | `2048` / `8` | 最多选 2048 个 8-entry 块 = **16,384 候选位置** |
| **RoPE** | `rope_theta` / `compress_rope_theta` | `10000` / `160000` | 纯 SWA 用 10K 无 YaRN；CSA2 层用 160K + YaRN |
| **YaRN** | `original_max_position_embeddings` / `factor` | `65536` / `16` | 外推至 `max_position_embeddings = 1,048,576` |

---

### 2.3 完整 43 层 `compress_ratios` 与静态模式映射表

`config.json` 的 `compress_ratios` 数组共有 **43 项**（`40` 层主干 + `3` 层 DSpark 草稿层）`[A]`（[`config.json#L60-L104`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L60-L104)、[`config.json#L145`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L145)）：

```text
compress_ratios = [
  0, 0,                                        # L00-L01: Encoder Pure SWA (2层)
  2, 2, 2, 2, 2, 2,                            # L02-L07: Encoder Group 1 (6层, src=L02)
  2, 2, 2, 2, 2, 2,                            # L08-L13: Encoder Group 2 (6层, src=L08)
  2, 2, 2, 2, 2, 2,                            # L14-L19: Encoder Group 3 (6层, src=L14)
  1, 1, 1, 1,                                  # L20-L23: Decoder Group 1 (4层, src=L20)
  1, 1, 1, 1,                                  # L24-L27: Decoder Group 2 (4层, reidx=L24)
  1, 1, 1, 1,                                  # L28-L31: Decoder Group 3 (4层, reidx=L28)
  1, 1, 1, 1,                                  # L32-L35: Decoder Group 4 (4层, reidx=L32)
  1, 1, 1, 1,                                  # L36-L39: Decoder Group 5 (4层, reidx=L36)
  0, 0, 0                                      # L40-L42: DSpark Draft (3层, Pure SWA)
]
```

| 层号 | 角色 | `compress_ratio` | 静态 Attention 模式 | Global KV 来源 | Indexer K 来源 | Top-512 来源 | 分层候选池角色 | 备注 |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| `L00` | Encoder | `0` | Pure SWA | — | — | — | — | 无 YaRN, `rope_theta=10000` |
| `L01` | Encoder | `0` | Pure SWA | — | — | — | — | 含 **Engram** (`engram_layer_ids=[1,14]`) |
| `L02` | Encoder | `2` | **Full** | 自产 (`m=2`) | 自产 (`L02`) | 自算 (`L02`) | — | 2-to-1 门控压缩起点 |
| `L03–L07` | Encoder | `2` | Reuse (×5) | `L02` | — | `L02` | — | 复用 `L02` KV 与 Top-512 |
| `L08` | Encoder | `2` | **Full** | 自产 (`m=2`) | 自产 (`L08`) | 自算 (`L08`) | — | 2-to-1 门控压缩起点 |
| `L09–L13` | Encoder | `2` | Reuse (×5) | `L08` | — | `L08` | — | 复用 `L08` KV 与 Top-512 |
| `L14` | Encoder | `2` | **Full** | 自产 (`m=2`) | 自产 (`L14`) | 自算 (`L14`) | — | 含 **Engram** (`engram_layer_ids=[1,14]`) |
| `L15–L19` | Encoder | `2` | Reuse (×5) | `L14` | — | `L14` | — | `L19` 输出即 $H_{L/2}$ |
| `L20` | Decoder | `1` | **Full** | 自产 (`m=1`, 自 $H_{L/2}$) | 自产 (`L20`) | 自算 (`L20`) | **Candidate Source** | 唯一 Decoder KV 源；生成 2048×8 候选池 |
| `L21–L23` | Decoder | `1` | Reuse (×3) | `L20` | — | `L20` | — | 复用 `L20` KV 与 Top-512 |
| `L24` | Decoder | `1` | **Reindex** | `L20` | `L20` | 自算 (`L24`) | Uses `L20` pool | 仅在 ≤16,384 候选位置打分 |
| `L25–L27` | Decoder | `1` | Reuse (×3) | `L20` | — | `L24` | — | 复用 `L20` KV 与 `L24` Top-512 |
| `L28` | Decoder | `1` | **Reindex** | `L20` | `L20` | 自算 (`L28`) | Uses `L20` pool | 仅在 ≤16,384 候选位置打分 |
| `L29–L31` | Decoder | `1` | Reuse (×3) | `L20` | — | `L28` | — | 复用 `L20` KV 与 `L28` Top-512 |
| `L32` | Decoder | `1` | **Reindex** | `L20` | `L20` | 自算 (`L32`) | Uses `L20` pool | 仅在 ≤16,384 候选位置打分 |
| `L33–L35` | Decoder | `1` | Reuse (×3) | `L20` | — | `L32` | — | 复用 `L32` KV 与 `L32` Top-512 |
| `L36` | Decoder | `1` | **Reindex** | `L20` | `L20` | 自算 (`L36`) | Uses `L20` pool | 仅在 ≤16,384 候选位置打分 |
| `L37–L39` | Decoder | `1` | Reuse (×3) | `L20` | — | `L36` | — | **DSpark 目标层** (`[37,38,39]`) |
| `L40–L42` | Draft | `0` | DSpark-SWA (×3) | — | — | — | — | 3 层 DSpark 草稿块 (`block_size=5`, `W=128`) |

**结构统计**：40 层主干 = **2 Pure SWA** + **4 Full** + **4 Reindex** + **30 Reuse**（其中 Encoder 15 Reuse + Decoder 15 Reuse = **30 层 Reuse**！）。也就是说，全模型 **75%** 的主干层（30/40）无需任何 Indexer 运算，**90%** 的主干层（36/40）无需产生或存储自己的 Global KV Cache `[D]`。

---

## 3. 原理解释

### 3.1 为什么需要 CED（相比 YoCo 的改进）

YoCo（You Only Cache Once）让上半层直接共享下半层生成的 KV Cache，将 Prefill 降为约一半。但若简单共享一层，会出现**表示容量不足**与**局部感受野受限**两个问题。CED 的核心设计是**全局与局部双轨解耦** `[B]`（Sec. 2.2, p.9）：

- **Global Attention 轨**：Decoder 侧只需从 Encoder 末层隐藏状态 $H_{L/2}$ 投影出自己的 Global KV（`L20`, `m=1`），完全不需要逐层运行 Decoder 层的完整前向来生成 Global KV。
- **SWA（Sliding Window Attention）轨**：论文中为每一层保留独立的层内 SWA（窗口 $n_{\text{win}}=128$），保证局部建模深度与逐层细粒度语法/位置依赖。
- **复杂度跃迁**：当序列长度 $N \gg n_{\text{win}}$ 时，Prefill 主计算从 $\mathcal{O}(NL)$ 降至：
  $$\mathcal{O}\!\left(\frac{NL}{2} + n_{\text{win}} \cdot \frac{L}{2}\right) \approx \mathcal{O}\!\left(\frac{NL}{2}\right)$$
  （若不做 Bounded Replay，精确重建 Decoder SWA KV 需要 $\mathcal{O}(n_{\text{win}} \cdot (L/2)^2)$ 的额外重放，即 $128 \times 20 = 2560$ token `[C]`；Bounded Replay 将其压成常数级 $128$–$140$ token。）

### 3.2 CSA2 的三维联合压缩与三大简化

论文 Sec. 2.3 (p.9–10) 将 KV Cache 与 Attention 开销分解为三个可相乘的压缩维度 `[B]`：

1. **条目维度（Entry Size）**：继承并演进自 MLA 的单共享 latent 向量（`head_dim=512`, `num_key_value_heads=1`），配合 **FP4 E2M1 + E4M3/16** 存储量化（288 B/entry，对比 FP8 528 B/entry 近乎减半）。
2. **序列维度（Sequence Length）**：Encoder 侧每 `m=2` 个 token 门控池化为一个压缩 KV 条目（条目数直接减半）；Decoder 侧使用 `m=1` 无压缩特例保留高分辨率语义。
3. **层维度（Layer Depth）**：40 层只有 4 个 KV source（`[2, 8, 14, 20]`），只有 8 个 Indexer source（`[2, 8, 14, 20, 24, 28, 32, 36]`），**cache 共享与 Top-K 索引复用完全解耦**。

相比 DeepSeek-V4 的 CSA，CSA2 还做了两项关键简化 `[B]`（Sec. 2.3, p.10）：
- **移除重叠压缩窗口与压缩内绝对位置编码**：V4 CSA 从 $2m$ 个原始条目重叠生成 1 个压缩条目，且带有绝对位置嵌入；CSA2 改为**非重叠**的 `m` 个连续 token 门控加权池化，消除重叠与冗余位置编码。
- **Indexer K 直接从 Main KV pre-RoPE latent 投影**：取代 CSA 从隐藏状态 `x` 单独压缩一条分支的做法，既减少参数和算力，又保证 Indexer K 与 Main KV 严格对齐。

### 3.3 Hierarchical Sparse Indexer（两级筛选）

在 1M 上下文中，即便 Decoder 只剩 5 个 Indexer 层（`L20, L24, L28, L32, L36`），如果每个 Reindex 层都扫全量历史，Decode 阶段打分开销仍与上下文长度 $N$ 线性增长。**Hierarchical Sparse Indexer** 仅用于 Decoder（`candidate_source_layer_id = 20`）`[B]`（Sec. 2.3.2, p.11–12）：

- **Level 1（L20 Full Mode）**：扫描全部因果可见的 Main KV 位置（`m=1`），既选出自己的 `Top-512` 作为 Attention 索引，又按连续 `block_size = 8` 划分为块，取每块内**最大** Indexer 分数，保留分数最高的 `2048` 块，形成最多 $2048 \times 8 = 16,384$ 个候选位置。
  - **关键工程保护（未满末块强制置 $+\infty$）**：当前 query 所在的最后一个 block 可能只填入了 1–7 个 token，容易被历史满块挤出；源码将其分数强制设为 `torch.inf`（[`model.py#L605-L606`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L605-L606)、[`candidate_blocks.py#L119-L120`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/candidate_blocks.py#L119-L120)），保证最新上下文永远在候选池内。
- **Level 2（L24, L28, L32, L36 Reindex Mode）**：只在共享的 ≤16,384 个候选位置内用各自独立的 `wq_b` 和 `weights_proj` 打分并选出自己的 `Top-512`。每层打分复杂度从 $\mathcal{O}(N)$ 降为**常数 $\mathcal{O}(16,384)$**！
- **Train-aware**：该候选域限制在 Post-Training 阶段即以相同规则施加，确保深层 Reindex 层的权重适配该搜索空间 `[B]`（Sec. 2.3.2, p.12）。

### 3.4 为什么 FP4 主 KV Cache 可以省略全局 Scale（NVFP4 → per-16 E4M3）

标准 NVFP4 采用两级缩放（per-16 E4M3 局部 scale + per-tensor/row FP32 全局 scale）。V4.1-Flash 省略了第二级全局 scale `[B]`（Sec. 2.4.4, p.14），数学依据如下：

1. Main KV 经过 `kv_norm`（RMSNorm），其训练权重最大绝对值约为 `1`；
2. 归一化后 `d = 512` 维 latent 的 $L_2$ 范数上限约为 $\sqrt{512} \approx 22.6$；
3. RoPE 是正交变换，严格保持 $L_2$ 范数，因此旋转后任意单通道的绝对值上界仍为 $\sqrt{512} \approx 22.6$（训练中观测到的实际最大值约 `10`）；
4. E2M1（最大值 `6`）乘以 E4M3（最大值 `448`）可表示动态范围高达 $448 \times 6 = 2688 \gg 22.6$，且下界 `E4M3_min_normal × E2M1_max` 远低于激活幅度。省略全局 scale 后精度无损，同时大大简化了 KV Cache 物理布局与反量化 kernel。
5. **为何在 RoPE 之后量化？** 论文实验表明在 RoPE 之前量化仅带来极微弱精度提升，却会在 Decode 时引入额外的在线旋转开销，因此统一采用 **Post-RoPE 量化** `[B]`（Sec. 2.4.4, p.14）。

---

## 4. 数学公式与张量维度演进

### 4.1 跨代演进总览：MLA（V3）→ DSA（V3.2-Exp）→ CSA2（V4.1-Flash）

> [!IMPORTANT]
> **防串代警戒线**：DeepSeek-V3 与 V3.2-Exp 的 `kv_lora_rank=512`、`qk_nope_head_dim=128`、`qk_rope_head_dim=64`、`v_head_dim=128`（单头展开拼接 `512+64=576`）**绝不能**套用到 V4.1-Flash！V4.1-Flash 取消了 `wkv_b` 上投影，采用**单一 `head_dim=512` 共享向量（内含 `448` nope + `64` rope）+ 8 组低秩输出投影 `wo_a / wo_b`** `[A]`。

| 维度 / 机制 | DeepSeek-V3 (MLA) `[A]` | DeepSeek-V3.2-Exp (DSA) `[A]` | DeepSeek-V4.1-Flash (CSA2) `[A][B]` |
| :--- | :--- | :--- | :--- |
| 源码依据 | [`DeepSeek-V3/inference/model.py#L76-L79,L430-L495`](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L76-L79) | [`DeepSeek-V3.2-Exp/inference/model.py#L76-L90,L435-L487`](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/inference/model.py#L76-L90) | [`hf_v41_flash/config.json#L25-L34,L59-L127`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L25-L34) |
| 主 KV 维度构成 | `kv_lora_rank=512` + `k_pe=64` (**576**) | 同 V3 (`512 + 64 = 576`) | 单一共享 `head_dim=512` (**448 nope + 64 rope**) |
| 解码矩阵吸收 | 需要 `wkv_b` (`512 → H×(128+128)`) 吸收进 Q/O | 同 V3 | **无 `wkv_b`**：直接做 64-head × 1-KV MQA |
| 输出投影 | `wo: [H×128 → dim]` | 同 V3 | 分组低秩：`wo_a: 8×[4096→1024]`, `wo_b: [8192→5120]` |
| Indexer | 无（全量稠密因果注意力） | `64` 头, `d=128`, `topk=2048`, FP8+Hadamard 旋转 | `32` 头, `d=128`, `topk=512`, **MXFP4 无 Hadamard** |
| 分层候选池 | 无 | 无 | 有（`L20` 选 2048×8=16,384 位置） |
| 序列压缩比 `m` | `1`（无压缩） | `1`（无压缩） | Encoder `2` / Decoder `1`（非重叠门控池化） |
| 跨层复用 | 无 | 无 | 4 KV 源 / 8 Indexer 源 / 30 Reuse 层 |
| 主 KV 精度 | BF16 / FP8 | BF16 / FP8 | **FP4 E2M1 + E4M3/16**（SWA 保留 MXFP8） |
| Global KV/token | 全层独立存储 | 全层独立存储（另加每层 FP8 index K） | **890 bytes/token**（约 V4-Flash 的 1/4、V1 的 1/437 `[B]`） |

### 4.2 三代核心公式推导

#### (1) MLA（DeepSeek-V3）
$$c_t^{KV} = \text{RMSNorm}(x_t W^{DKV}) \in \mathbb{R}^{512}, \qquad k_t^{R} = \text{RoPE}(x_t W^{KR}) \in \mathbb{R}^{64}$$
Decode 矩阵吸收形式（`wkv_b` 被吸收进 $q_t^C$ 与输出）：
$$\tilde{q}_{t,h}^{C} = q_{t,h}^{C} (W_{h}^{UK})^\top \in \mathbb{R}^{512}, \qquad s_{t,h,j} = \frac{\langle \tilde{q}_{t,h}^{C}, c_j^{KV} \rangle + \langle q_{t,h}^{R}, k_j^{R} \rangle}{\sqrt{d_k}}$$
$$o_{t,h} = \left(\sum_j \alpha_{t,h,j} c_j^{KV}\right) (W_h^{UV})^\top \in \mathbb{R}^{128}$$

#### (2) DSA（DeepSeek-V3.2-Exp）
在 MLA 基础上引入 Lightning Indexer（带 Hadamard 旋转 `H` 与 FP8 量化）：
$$q_{t,h}^{I} = \text{Quant}_{\text{FP8}}\!\big(\mathcal{H}(\text{RoPE}(q_t^{r} W^{IQ}_h))\big), \qquad k_{j}^{I} = \text{Quant}_{\text{FP8}}\!\big(\mathcal{H}(\text{RoPE}(\text{LN}(x_j W^{IK})))\big)$$
$$I_{t,j} = \sum_{h=1}^{64} w_{t,h} \cdot \text{ReLU}\!\left(\langle q_{t,h}^{I}, k_j^{I} \rangle\right), \qquad \mathcal{S}_t = \text{TopK}(I_{t,:},\; k=2048)$$
其中 $w_{t,h} = (x_t W^w)_h \cdot \frac{1}{\sqrt{64 \cdot 128}}$（注：V3.2-Exp 每层仍独立保存 `c_t^{KV}`, `k_t^R` 与 `k_j^I`，不省主 KV 存储）。

#### (3) CED + CSA2（DeepSeek-V4.1-Flash）

**① CED 跨半区输入（$l \in \{20,\dots,39\}$）**：
$$x_{\text{kvsrc}}^{(20)} = \text{RMSNorm}\!\left(\text{hc\_pre}(H_{L/2})\right) \in \mathbb{R}^{B \times S \times 5120}$$
其中 Encoder（`L02, L08, L14`）使用自身层 `attn_norm(hc_pre(H_l))`。

**② 非重叠门控压缩（Compressor，`m=2` 时在 FP32 执行）**：
对于第 $j$ 个压缩组 $G_j = \{j m, \dots, (j+1)m - 1\}$（`m=1` 时退化为无门控线性投影）：
$$v_t = x_t W^{KV} \in \mathbb{R}^{512}, \qquad g_t = x_t W^{\text{gate}} \in \mathbb{R}^{512}$$
$$\bar{c}_j = \text{RMSNorm}\!\left(\sum_{t \in G_j} \text{softmax}_{t \in G_j}(g_t) \odot v_t\right) \in \mathbb{R}^{512}$$
（其中 `softmax` 沿组内时间维逐通道独立计算 `[A]`，[`model.py#L475`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L475)、[`compress.py#L151-L159`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/compress.py#L151-L159)。）

**③ 写缓存前的分叉（Pre-RoPE → Indexer K & Main KV）**：
- **Main KV**（按组首 token 位置 $p_j = j \cdot m$ 施加 `compress_rope_theta=160000` 的 RoPE，再做 per-16 E4M3 FP4 量化）：
  $$\hat{c}_j = Q_{\text{FP4,g16,E4M3}}\!\big([\bar{c}_{j,:448},\; \text{RoPE}_{p_j}(\bar{c}_{j,448:})]\big)$$
- **Indexer K**（从**旋转前**的 $\bar{c}_j$ 投影，再施加位置 $p_j$ 的 RoPE，并做 MXFP4 per-32 UE8M0 量化，**无 Hadamard 旋转**）：
  $$k_j^I = Q_{\text{MXFP4,g32,UE8M0}}\!\big(\text{RoPE}_{p_j}(\text{RMSNorm}(\bar{c}_j W^{IK}))\big) \in \mathbb{R}^{128}$$

**④ Hierarchical Lightning Indexer（32 头，候选域 $\mathcal{C}_t$）**：
$$q_{t,h}^I = Q_{\text{MXFP4,g32,UE8M0}}\!\big(\text{RoPE}_t(q_t^r W^{IQ}_h)\big) \in \mathbb{R}^{128}, \quad q_t^r = \text{RMSNorm}(x_t W^{QA}) \in \mathbb{R}^{1280}$$
$$I_{t,j} = \sum_{h=1}^{32} \underbrace{\frac{(x_t W^w)_h}{\sqrt{32 \cdot 128}}}_{\text{weight}} \cdot \text{ReLU}\!\left(\langle q_{t,h}^I, k_j^I \rangle\right)$$
- 因果可见长度：$\text{clen}_t = \lfloor (t+1) / m \rfloor$（压缩组只有在其最后一个 token 到达后才可见 `[A]`，[`model.py#L565`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L565)）。
- 仅 `L20` 生成块级候选池（`block_size=8`, `topk_blocks=2048`）：
  $$B_{t,b} = \begin{cases} +\infty & b = \lfloor (\text{clen}_t - 1)/8 \rfloor \text{（强制保留当前末块）}\\ \max_{j \in [8b, 8b+7]} I_{t,j} & \text{otherwise}\end{cases}$$
  $$\mathcal{C}_t = \bigcup_{b \in \text{Top-2048}(B_{t,:})} [8b, 8b+7] \quad (|\mathcal{C}_t| \le 16,384)$$
- `L24/28/32/36`（Reindex 层）仅在 $j \in \mathcal{C}_t$ 上计算 $\mathcal{S}_t = \text{Top-512}(I_{t,j})$；`L02/08/14/20` 在全部因果位置上选取 `Top-512`。

**⑤ 联合 Sparse Attention + Learnable Attn Sink + 逆 RoPE + 分组低秩输出**：
将局部 SWA KV（MXFP8, 窗口 $W=128$）与选中的 Global KV（FP4, Top-512）沿 KV 序列维拼接为统一池 $\mathcal{K}_t$（最多 $128+512=640$ 个 KV 槽位），对每个 head $h \in \{1,\dots,64\}$：
$$o_{t,h} = \frac{\sum_{j \in \mathcal{K}_t} \exp(s_{t,h,j} - M_{t,h})\, k_j}{\sum_{j \in \mathcal{K}_t} \exp(s_{t,h,j} - M_{t,h}) + \exp(\text{sink}_h - M_{t,h})}, \qquad s_{t,h,j} = \frac{\langle q_{t,h}, k_j \rangle}{\sqrt{512}}$$
其中 $\text{attn\_sink} \in \mathbb{R}^{64}$ 为每头可学习标量 `[A]`（[`model.py#L640`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L640)、[`kernel.py#L382-L385`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py#L382-L385)）。随后对输出尾部 64 维执行**共轭逆 RoPE**（以消除 query 的旋转，使 Value 缓存与 Key 缓存共享同一份旋转后存储！）：
$$\tilde{o}_{t,h,448:} = \text{RoPE}_t^{-1}(o_{t,h,448:})$$
最后按 `o_groups=8` 分组投影回残差流（每组 $8\times 512=4096$ 维）：
$$u_{t,g} = \tilde{o}_{t,g} W_{o,a}^{(g)} \in \mathbb{R}^{1024}\;(g=1\dots 8), \qquad y_t = [u_{t,1};\dots;u_{t,8}] W_{o,b} \in \mathbb{R}^{5120}$$

### 4.3 张量维度流转表（单步 Decode $B=b, S=1$ 与 Prefill $B=b, S=s$）

| 阶段 | 张量 | 形状（TP/world_size=1） | 精度（存储 / 计算） |
| :--- | :--- | :--- | :--- |
| 输入 | `x` | `[b, s, 5120]` | BF16 / FP8 dynamic |
| Q 压缩 | `qr = q_norm(wq_a(x))` | `[b, s, 1280]` | BF16 |
| Q 展开 | `q = wq_b(qr)` | `[b, s, 64, 512]` | BF16（DeepInfer 融合进 `32768` 或 `36864`） |
| SWA KV | `window_kv` | `[b, W=128, 512]`（或 `[b, s, 512]` prefill） | **MXFP8**（512B + 16B = 528 B/tok） |
| Main KV (m=2/1) | `compress_kv` | `[b, ⌊(p+s)/m⌋, 512]` | **FP4 E2M1**（256B + 32B E4M3 = 288 B/entry） |
| Indexer K | `index_k` | `[b, ⌊(p+s)/m⌋, 128]` | **MXFP4**（64B + 4B UE8M0 = 68 B/entry） |
| Indexer Q | `iq` | `[b, s, 32, 128]` | **MXFP4** |
| Indexer Weights | `weights` | `[b, s, 32]` | BF16 / FP32 |
| 候选块 (L20) | `block_candidate_idxs` | `[b, s, 2048]` int32 | 每块 8 位置 → ≤16,384 候选 |
| Sparse Indices | `topk_idxs` | `[b, s, 128 + 512]` int32 | SWA 槽 + Global Top-512 槽 |
| Core Attn 输出 | `o` | `[b, s, 64, 512]` → `[b, s, 8, 4096]` | BF16 / (FP8, sf) |
| 分组输出投影 | `wo_a → wo_b` | `[b, s, 8, 1024]` → `[b, s, 5120]` | BF16 / FP8 |

---

### 4.4 FP4 主 KV Cache 精确字节推导：**验证 890 bytes/token**

> [!TIP]
> 结论先行：**890 bytes/token** = **Global KV Cache**（含 Main KV 与 Indexer K 及其全部 scale，**已包含**位于 `head_dim=512` 尾部的 64 维 RoPE，**不含**独立存放在 DRAM 短期池的 SWA KV）。

下面从 `config.json` 与 `DeepInfer` 的 [`cache_common.py#L95-L120`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L95-L120) 逐项精确核算：

#### 第一步：每单个压缩条目（Entry）的字节数

| 子缓存 | 逻辑元素数 | 量化数据格式 | 数据字节 | Scale 格式与粒度 | Scale 字节 | 单 Entry 小计 | 源码确认 |
| :--- | :---: | :--- | :---: | :--- | :---: | :---: | :--- |
| **Main KV**（含 448 nope + 64 rope） | `512` | FP4 E2M1（0.5 B/elem） | $512 \times 0.5 = 256\text{ B}$ | E4M3（1 B），每 **16** 通道 1 个 | $512 / 16 \times 1 = 32\text{ B}$ | **288 B** | `V41_FP4_FORMAT` `[A]` |
| **Indexer K** | `128` | FP4 E2M1（0.5 B/elem） | $128 \times 0.5 = 64\text{ B}$ | UE8M0（1 B），每 **32** 通道 1 个 | $128 / 32 \times 1 = 4\text{ B}$ | **68 B** | `FP4_INDEX_KV_FORMAT` `[A]` |
| **单 Entry 合计** | — | — | **320 B** | — | **36 B** | **356 B** | $288 + 68 = 356$ `[D]` |

*(核验：RoPE `64` 维占 `head_dim=512` 中的 64 个通道，即 $64 \times 0.5 + 4 = 36\text{ B}$，已被包含在 Main KV 的 288 B 之内，**不额外叠加**！论文 p.14 明示 "The non-RoPE and RoPE components use the same quantization format" `[B]`。)*

#### 第二步：折算到全模型 4 个 KV source 层的每 Token 平均字节数

| 层组 | KV Source 层 ID | 层数 | `compress_ratio` | 等效 Entry / token | Main KV 数据 | Main KV Scale (E4M3) | Indexer K 数据 | Indexer K Scale (UE8M0) | 每 Token 小计 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Encoder** | `L02, L08, L14` | 3 | `2` | $3 \times \frac{1}{2} = 1.5$ | $1.5 \times 256 = 384\text{ B}$ | $1.5 \times 32 = 48\text{ B}$ | $1.5 \times 64 = 96\text{ B}$ | $1.5 \times 4 = 6\text{ B}$ | **534 B** |
| **Decoder** | `L20` | 1 | `1` | $1 \times \frac{1}{1} = 1.0$ | $1.0 \times 256 = 256\text{ B}$ | $1.0 \times 32 = 32\text{ B}$ | $1.0 \times 64 = 64\text{ B}$ | $1.0 \times 4 = 4\text{ B}$ | **356 B** |
| **Global KV 总计** | **4 层** | **4** | — | **2.5** | **640 B** | **80 B** | **160 B** | **10 B** | **890 B** |

$$\underbrace{3 \times \frac{1}{2} \times (256 + 32 + 64 + 4)}_{\text{Encoder: } 1.5 \times 356 = 534\text{ B}} + \underbrace{1 \times \frac{1}{1} \times (256 + 32 + 64 + 4)}_{\text{Decoder: } 1.0 \times 356 = 356\text{ B}} = 2.5 \times 356 = \mathbf{890\;\text{bytes/token}}$$

与官方技术报告 Abstract (p.1) 与 Conclusion (p.37) 给出的 **890 bytes per token** **分字节不差完全吻合** `[A][B]`！

#### 第三步：顺带核算 SWA KV Cache（独立状态池，不计入 890 B/token）

- 格式 `V41_FORMAT`：MXFP8（`512` B E4M3 data + `512/32 = 16` B UE8M0 scale = **528 B/token**）`[A]`（[`cache_common.py#L95-L103`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L95-L103)、[`cache_engine.py#L155-L157`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L155-L157)）。
- 持久化/DRAM 短期池大小（仅前 20 层 Encoder SWA，保留 `128` 窗口 + `6` 投机回退 = `134` token/seq）：
  $$\text{state\_size\_to\_disk} = 20 \times 134 \times 528\text{ B} = \mathbf{1,415,040\;\text{B}} \approx 1.35\;\text{MiB/seq}$$
  与 [`inference_deployment_qa.md#L223`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L223) 一致 `[C]`。

---

## 5. 真实源码定位

| 模块职责 | 仓库 / 文件路径 | 关键类 / 函数与永久链接（精确行号） |
| :--- | :--- | :--- |
| 模型完整配置 | `HF:DeepSeek-V4.1-Flash/config.json` | [`config.json#L22-L156`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L22-L156) |
| 门控压缩参考实现 | `HF:DeepSeek-V4.1-Flash/inference/model.py` | [`Compressor#L429-L485`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L429-L485) |
| 分层索引器参考实现 | `HF:DeepSeek-V4.1-Flash/inference/model.py` | [`Indexer#L488-L581`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L488-L581)、[`select_candidate_blocks#L584-L611`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L584-L611) |
| CSA2 Attention 参考实现 | `HF:DeepSeek-V4.1-Flash/inference/model.py` | [`Attention#L614-L791`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L614-L791)、[`SharedAttentionRuntime#L1169-L1183`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1169-L1183) |
| FP4 / FP8 TileLang 量化核 | `HF:DeepSeek-V4.1-Flash/inference/kernel.py` | [`fp4_quant_kernel#L128-L181`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py#L128-L181)、[`sparse_attn_kernel#L311-L389`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py#L311-L389) |
| Attention 后端分发 | `DeepInfer/.../layers/attention_backend.py` | [`prefill_attn_varlen_sparse#L25-L70`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/attention_backend.py#L25-L70)、[`decode_mla_mqa_sparse#L73-L139`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/attention_backend.py#L73-L139) |
| YoCo 截断元数据与视图 | `DeepInfer/.../input_metadata/yoco.py` | [`YocoMetadataMixin#L32-L196`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/input_metadata/yoco.py#L32-L196) |
| YoCo 边界裁剪算子 | `DeepInfer/.../models/v4_modules/yoco.py` | [`compact_yoco_boundary#L112-L144`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L112-L144) |
| 跨层共享拓扑校验 | `DeepInfer/.../models/v4_modules/cross_layer.py` | [`SharedLayerTopology#L12-L217`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/cross_layer.py#L12-L217)、[`CrossLayerRuntime#L230-L279`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/cross_layer.py#L230-L279) |
| 生产级 V4Attention | `DeepInfer/.../models/v4_modules/attn.py` | [`_compute_kv_ca_index#L558-L622`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L558-L622)、[`_store_yoco_full_kv#L731-L782`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L731-L782)、[`forward#L813-L979`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L813-L979) |
| V4.1-Flash 融合投影 | `DeepInfer/.../models/v4_modules/v41f_projections.py` | [`init_v41f_wv_o_proj#L35-L50`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L35-L50)、[`v41f_qkv_lora_decode#L125-L154`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L125-L154) |
| 分层索引器生产实现 | `DeepInfer/.../models/v4_modules/index_attn.py` | [`_topk_candidate_block#L201-L223`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L201-L223)、[`_topk_decode#L453-L511`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L453-L511) |
| KV Cache 物理格式定义 | `DeepInfer/.../tilelang_ops/cache_common.py` | [`V41_FORMAT / V41_FP4_FORMAT / FP4_INDEX_KV_FORMAT#L95-L125`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L95-L125) |
| TileLang 核心 CUDA 算子 | `DeepInfer/.../tilelang_ops/cuda/` | [`compress.py#L31-L208`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/compress.py#L31-L208)、[`candidate_blocks.py#L16-L225`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/candidate_blocks.py#L16-L225)、[`store_kv_cache.py#L29-L239`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py#L29-L239)、[`swa_index.py#L8-L73`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/swa_index.py#L8-L73) |
| YoCo 边界触发点 | `DeepInfer/.../models/{deepseek,decoder_layer}.py` | [`deepseek.py#L218-L236`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L218-L236)、[`decoder_layer.py#L134-L153`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L134-L153) |

---

## 6. 逐行中文源码注释与深度解剖

### 6.1 HF 参考实现：`Attention._compress_kv` 与 FP4 / MXFP4 量化分流

节选自 [`hf_v41_flash/inference/model.py#L740-L791`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L740-L791) `[A]`：

```python
    def _compress_kv(self, x, qr, start_pos, offset):
        bsz, seqlen, _ = x.size()
        ratio = self.compress_ratio
        # 只有完整的压缩组才会对外可见，避免半成品进入 Attention 或 Indexer
        compress_len = (start_pos + seqlen) // ratio
        latent = None
        if self.is_kv_source:
            # 仅 L02/L08/L14/L20 会运行 Compressor，并发布 cache 句柄到全局单例 shared_attn
            latent = self.compressor(x, start_pos)
            shared_attn.compress_kv = self.compress_kv_cache
        # 关键顺序！Indexer 需要的是 RoPE 之前的 latent（wk 之后再单独旋转），
        # 因此必须在下方 apply_rotary_emb 和原地量化覆写 latent 之前调用
        idxs = self._compress_topk_idxs(x, qr, latent, start_pos, offset, compress_len)
        if latent is not None:
            # 每个压缩条目代表其组的第一个 token 位置 j * ratio（Decode 时为刚凑满组的起始位置）
            freqs = (
                self.freqs_cis[: seqlen - seqlen % ratio : ratio]
                if start_pos == 0
                else self.freqs_cis[start_pos + 1 - ratio].unsqueeze(0)
            )
            apply_rotary_emb(latent[..., -self.rope_head_dim :], freqs)
            # 核心量化区别：Main KV 用 group=16 + E4M3 scale（288 B/entry）；
            # 而 Indexer K（见 Indexer.forward L546）用 group=32 + UE8M0 scale（68 B/entry）
            fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)
            self.compress_kv_cache[:bsz, start_pos // ratio : start_pos // ratio + latent.size(1)] = latent
        # 先写后读，确保返回的切片包含本步刚提交的压缩条目
        return shared_attn.compress_kv[:bsz, :compress_len], idxs
```

紧接着看 `Attention.forward` 的联合注意力与分组低秩输出投影：

```python
        kv, topk_idxs = self._window_kv(x, freqs_cis, start_pos)  # SWA: MXFP8, 528 B/tok
        if self.compress_ratio:
            compress_kv, compress_idxs = self._compress_kv(x, qr, start_pos, kv.size(1))
            # 将 SWA KV 与 Global KV 在同一张量上拼接，只需一次 sparse_attn 调用
            kv = torch.cat([kv, compress_kv], dim=1)
            topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)

        o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
        # 逆 RoPE：消除 query 位置旋转，使 Value 与 Key 共享同一份 Post-RoPE 缓存
        apply_rotary_emb(o[..., -rd:], freqs_cis, True)

        # wo_a 是 8 组块对角矩阵：每组仅投影自己的 8 个头 (8 * 512 = 4096 -> 1024)
        o = o.view(bsz, seqlen, self.n_local_groups, -1)
        act_quant(o, fp8_block_size, scale_fmt, scale_dtype, True)
        wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
        x = self.wo_b(o.flatten(2))  # [b, s, 8*1024=8192] -> [b, s, 5120]
        return x
```

### 6.2 HF 参考实现：`Indexer.forward` 与 `select_candidate_blocks`

节选自 [`hf_v41_flash/inference/model.py#L537-L611`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L537-L611) `[A]`：

```python
        # 若本层拥有 Indexer K（即 L02/L08/L14/L20）且压缩组已凑满
        if self.owns_k and latent is not None:
            freqs = (
                self.freqs_cis[: seqlen - seqlen % ratio : ratio]
                if start_pos == 0
                else self.freqs_cis[start_pos + 1 - ratio].unsqueeze(0)
            )
            k = self.k_norm(self.wk(latent))               # 512 -> 128，从 Pre-RoPE Main KV 投影
            apply_rotary_emb(k[..., -rd:], freqs)          # 尾部 64 维施加 RoPE
            fp4_act_quant(k, fp4_block_size, True)         # MXFP4: group=32, UE8M0 scale（无 Hadamard!）
            self.k_cache[:bsz, start_pos // ratio : start_pos // ratio + k.size(1)] = k
        if self.owns_k:
            shared_attn.index_k = self.k_cache

        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.index_head_dim))  # 1280 -> 32x128
        apply_rotary_emb(q[..., -rd:], self.freqs_cis[start_pos:end_pos])
        fp4_act_quant(q, fp4_block_size, True)             # 与 k 对称的 MXFP4 伪量化

        index_k = shared_attn.index_k[:bsz, : end_pos // ratio]
        # 缩放系数融合了 head 维 1/sqrt(128) 与头数平均 1/sqrt(32)
        weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads**-0.5)
        index_score = torch.einsum("bshd,btd->bsht", q, index_k)
        # ReLU 加权求和，得到每个 query 对每个压缩位置的标量相关性分数
        index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
        ...
        if self.is_candidate_source:                       # 仅 L20 触发
            shared_attn.candidates = select_candidate_blocks(
                index_score, compress_lens, self.candidate_topk_blocks, self.candidate_block_size
            )
        elif self.uses_candidates:                         # L24/L28/L32/L36 仅在候选池内选 Top-512
            index_score = index_score.masked_fill(~shared_attn.candidates, -torch.inf)
```

而在 `select_candidate_blocks` 中：

```python
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)  # 块内取 max
    num_blocks = scores.size(-1)
    # 关键工程细节：把当前 query 所在的最末块（可能未填满 8 个位置）强制置 +inf，
    # 避免最新 token 被历史满块挤出候选池
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]
```

### 6.3 生产级引擎 `DeepInfer`：Attention 后端与 YoCo 边界裁剪

#### (1) `attention_backend.py`：Prefill / Decode 双路径融合分发

节选自 [`DeepInfer/.../layers/attention_backend.py#L49-L70,L103-L139`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/attention_backend.py#L49-L70) `[A]`：

```python
    # Prefill 分支：若启用 fused_norm_rope_cast_kwargs，一次 kernel 完成
    # q norm + q RoPE + 稀疏 Attention + o 逆 RoPE + per-32 FP8 量化输出
    if fused_norm_rope_cast_kwargs is not None:
        output_fp8, output_sf, _max_logits, lse = fused_norm_rope_attn_rope_cast.prefill(
            q=query,
            kv=kv_a_with_mqa,
            indices=index_topk.unsqueeze(1),
            sm_scale=softmax_scale,
            attn_sink=attn_sink,
            topk_length=index_length,
            **fused_norm_rope_cast_kwargs,
        )
        return (output_fp8, output_sf), lse
```

而在 Decode 分支（`decode_mla_mqa_sparse`），**不把 SWA KV 与 Global KV 物理拼接**，而是利用 `FlashMLA`（当前仅支持 NVIDIA `SM100/SM103` 与华为昇腾 `dav-3510`，已移除 Hopper 支持 `[A]`）的 `k_cache`（主路径传入 `swa_cache`）与 `extra_k_cache`（传入 `ca_cache`）双指针参数直接从两块分页缓存中零拷贝读取 `[A]`（[`attn.py#L699-L706`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L699-L706)）：

```python
        if self.use_swa:
            attn_kv_args = dict(
                key_cache=kv_cache.swa_cache,                  # 528 B/tok MXFP8 state ring
                indices_in_kvcache=kv_swa_index,               # [total_q, 128]
                key_cache_extra=kv_cache.ca_cache,             # 288 B/entry FP4 paged cache
                indices_in_kvcache_extra=kv_ca_index,          # [total_q, 512]
                index_length_extra=dense_index_len,
            )
```

#### (2) `yoco.py` + `decoder_layer.py` + `attn.py`：Decoder Bounded Replay 边界

在 `L20`（`yoco_boundary_layer_idx`）处：
1. [`deepseek.py#L224-L226`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L224-L226) 将 `input_metadata` 切换为 `get_consumer_view()`（compact 布局，总行数由 `total_q` 降至 `total_q_c`），并把原始 full metadata 暂存进 `cross_layer_runtime.consumer_full_metadata`；
2. [`decoder_layer.py#L137-L141`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L137-L141) 调用 `compact_yoco_boundary()`，返回裁剪后的 `compact_inputs` 和完整 `full_inputs`，并立即对 `full_inputs` 做一次 `attn_norm_forward` 存入 `cross_layer_runtime.consumer_full_hidden`；
3. [`attn.py#L731-L782`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L731-L782) 的 `_store_yoco_full_kv()` 使用 `consumer_full_hidden` 与 `consumer_full_metadata` 把全长 `0..N-1` 的 Main KV（FP4）与 Indexer K（MXFP4）写入 paged cache；
4. 随后主干路径只处理 compact 后的末尾 `<= 140` 个 token，跳过 `L20–L39` 对前 `N-140` 个 token 的全部 Attention 与 MoE 计算！

#### (3) `v41f_projections.py`：SM100 极致融合投影

针对 V4.1-Flash 的精确几何形状，DeepInfer 启用了两项 DeepGEMM 实验融合算子 `[A]`（[`v41f_projections.py#L47,L69-L78`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L47)）：
- **`v41f_qkv_lora`**：融合 `[wq_a (1280), wkv_swa (512)] = 1792` 投影、`q_a_norm`/`kv_swa_norm`、RoPE、`swa_cache` 写入以及 `q_b_proj`（Reuse 层输出 `32768 = 64×512`，Full/Reindex 层输出 `36864 = 64×512 + 32×128`，一次 GEMM 同时算出主 Q 与 Indexer Q！）。
- **`v41f_wv_o_proj`**：融合 8 组 `wo_a`（`[8, 4096→1024]`）与 `wo_b`（`[8192→5120]`），直接吃 FlashMLA 融合核吐出的 `(context_fp8, context_sf)`。

#### (4) TileLang CUDA 算子剖析

- **`compress.py`**（[`compress_and_update_state_prefill_tl#L31-L208`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/compress.py#L31-L208)）：支持 chunked prefill 跨块状态衔接，从 `state_cache`（形状 `[num_state_slots, state_cache_size, 2, DIM]` FP32，slot `0` 存 score、slot `1` 存 latent）读取上一块末尾未凑满组的 token，在 FP32 下完成 softmax 加权池化，再写回本块尾部。
- **`store_kv_cache.py`**（[`store_kv_cache_tl#L153-L185`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py#L153-L185)）：按 `layout.sf_format` 原地分流——Main KV（`e4m3`）取 `absmax / 6.0` 并 clamp 到 `[E4M3_min_pos, 448]`；Indexer K（`ue8m0`）调用 `ue8m0_exp_scale` 做 2 的幂次取整。
- **`candidate_blocks.py`**（[`candidate_block_max_tl#L16-L123`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/candidate_blocks.py#L16-L123) 与 [`restore_candidate_indices_inplace_tl#L182-L225`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/candidate_blocks.py#L182-L225)）：先按块做 `reduce_max` 并将 `block_id == valid_blocks - 1` 置 `T.infinity`，随后调用 `DeepSelect`（基于**随机块序阈值筛选**，避免极端输入退化并保持候选缓冲在 SMEM 内 `[A]`）执行 topk 选块；Reindex 层算出的局部 compact 索引再由 `restore_candidate_indices_inplace` 映射回全局逻辑位置 `block_id * block_size + compact_idx % block_size`。
- **`swa_index.py`**（[`expand_swa_index_tl#L8-L34`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/swa_index.py#L8-L34)）：Prefill 阶段用 `[offset1, len1, offset2, len2]` 四个 pivot 紧凑描述「缓存 SWA 段 ∩ 当前段」的双区间可见域，并由 GPU kernel 在线展开成 `[n, width]` 索引表；YoCo `mask` / `compact` 模式共用同一套 C++ pivot 生成逻辑。

---

### 6.4 源码与论文差异及实现边界说明

| 差异项 | 技术报告表述 `[B]` | HF `inference/model.py` `[A]` | DeepInfer 生产引擎 `[A][C]` |
| :--- | :--- | :--- | :--- |
| **CED 跳过 Prefill 与 Bounded Replay** | Sec. 2.2 / 3.2.2 完整描述跳过 Decoder 及两处 Bounded Replay | **未实现**跳过/截断（`L20` 输入恰为 $H_{L/2}$，数学等价，但无 `compact` 裁剪与 chunked prefill） | 完整实现 `compact`/`mask` 双模式、`KEEP_TOKENS=140` 校验（`>= window + backtracking`） |
| **Decoder SWA 的隐藏状态来源** | Sec. 2.2 (p.9)：SWA KV 由各层自身 $H_l$ 计算 | 由各层自身 $x$ 计算（`model.py:706`） | 提供 `yoco_swa_share_hidden` 开关（[`yoco.py#L39`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L39) **代码默认 `True`**，`attn.py:426-428`），开启时由 `shared_hidden_bf16` 投影 `[A]`（需与具体导出 config 匹配 `[U]`） |
| **FP4 格式与字节细项** | Sec. 2.4.4 (p.14)：Main KV 为 per-16 E4M3；Indexer 为 MXFP4；SWA 为 FP8（只给总计 890 B） | 明示 `group=16, e4m3` 与 `group=32, e8m0`；但仅做伪量化（`inplace=True` 写回 BF16） | 真物理打包：`288 B` token-interleaved（Main）、`68 B` block-wide（Index）、`528 B` token-interleaved（SWA） |
| **候选池最末块强制保留** | Sec. 2.3.2 未提及该保护细节 | `model.py:605-606` 强制置 `+inf` | `candidate_blocks.py:119-120` 强制置 `+inf` |
| **Indexer Hadamard 旋转** | V3.2-Exp 采用；V4.1 报告未重点强调移除 | **已移除**（与 V3.2-Exp 源码对照确认） | **已移除** |

---

## 7. 执行流程与内存布局

### 7.1 Prefill vs Decode 执行路径对照

| 维度 | Prefill 路径（`is_prompt=True`） | Decode 路径（`is_prompt=False`） |
| :--- | :--- | :--- |
| **执行层范围** | Encoder `L00–L19` 跑全长 $N$；Decoder `L20–L39` 经 `compact` 仅跑末尾 `≤140` token（`L20` 单独用 `consumer_full_hidden` 写全长 Global KV） | 完整 40 层（`L00–L39`）+ 3 层 DSpark 草稿 |
| **激活参数** | **~8B / token** `[B]` | **~16B / token** `[B]` |
| **Reuse 层 Kernel 数** | **15 kernels / layer** `[B]`（Sec. 3.2, p.19） | **11 kernels / layer** `[B]`（Sec. 3.2, p.19） |
| **KV 读取方式** | 从 paged cache `load_paged_kv_cache` 解压为 BF16，拼接 `[cached SWA \| cur SWA \| compressed KV]`（同段 Reuse 层复用 `loaded_prefill_kv`） | **零拷贝双指针**：`FlashMLA`（SM100/SM103 + `dav-3510`）直接读 `swa_cache` + `ca_cache`（`extra_k_cache`）并在核内反量化 |
| **融合投影** | 走常规 GEMM 路径 | SM100 启用 `v41f_qkv_lora` + `v41f_wv_o_proj` |
| **CP 并行（若开启）** | 支持先 compact 再 zigzag CP 重分布（`yoco_boundary_compact`） | 生产推荐 DP/EP64–128（不开 CP/TP `[C]`） |

### 7.2 KV Cache 位/字节级物理内存布局

下列布局图严格对齐 [`cache_common.py#L95-L120,L212-L229`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L95-L120) 与 [`store_kv_cache.py#L115-L185`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py#L115-L185) `[A]`：

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ (1) Global Main KV Cache — V41_FP4_FORMAT (ca_cache, token_interleaved=True) │
│     Tensor: [num_blocks, block_size // ratio, 1, 288] uint8                  │
│     Align : stride_alignment = gcd(32, 288) = 32 B  (单 token 天然 32B 对齐)  │
└──────────────────────────────────────────────────────────────────────────────┘
  Byte Offset:
  0                                    224        256                   284   288
  ┌─────────────────────────────────────┬──────────┬─────────────────────┬─────┐
  │ 448×E2M1 NoPE Data (224 B)          │ 64×E2M1  │ 28×E4M3 SF (g=16)   │ 4 B │
  │ [ch 0 .. 447], 0.5 B/elem           │ RoPE(32B)│ for ch [0..447]     │RoPE │
  │                                     │[448..511]│ Byte [256..283]     │ SF  │
  └─────────────────────────────────────┴──────────┴─────────────────────┴─────┘
  |<------- 512 × 4-bit E2M1 Data = 256 B -------->|<--- 32 × 1B E4M3 = 32 B ->|
                                                   └─────── Byte [256..287] ───┘
  Group 细粒度映射 (每 group = 16 通道 = 8 B data → 1 B E4M3 scale, 无全局 scale):
  ┌──────────────────┬──────────────────┬─────┬──────────────────┐
  │ g0: ch[0..15]    │ g1: ch[16..31]   │ ... │ g31: ch[496..511]│  data: 8 B/grp
  │ Byte [0..7]      │ Byte [8..15]     │     │ Byte [248..255]  │
  └────────┬─────────┴────────┬─────────┴─────┴────────┬─────────┘
           ▼                  ▼                        ▼
  ┌────────┴─────────┬────────┴─────────┬─────┬────────┴─────────┐
  │ sf[0]: Byte 256  │ sf[1]: Byte 257  │ ... │ sf[31]: Byte 287 │  scale: 1 B/grp
  └──────────────────┴──────────────────┴─────┴──────────────────┘
  量化式: sf = clamp(max(absmax, E4M3_min_pos * 6) / 6, E4M3_max)  [e4m3fn]

┌──────────────────────────────────────────────────────────────────────────────┐
│ (2) Global Indexer K Cache — FP4_INDEX_KV_FORMAT (ica_cache, block-wide)     │
│     Tensor: [num_blocks, P, 1, 68] uint8,  P = block_size // ratio           │
│     Align : token_interleaved=False → block_stride = ceil(P × 68 / 32) × 32 B│
└──────────────────────────────────────────────────────────────────────────────┘
  整页 (Page) 分段布局 (利于连续向量化加载整页 E2M1 数据或整页 UE8M0 scale):
  0                              P×64                          P×68   block_stride
  ┌───────────────────────────────┬─────────────────────────────┬────────────────┐
  │ Block-wide E2M1 Data Section  │ Block-wide UE8M0 SF Section │ Align Pad(0~28)│
  │ P entries × 64 B (128×0.5 B)  │ P entries × 4 B (4×UE8M0)   │ to 32B boundary│
  └───────────────────────────────┴─────────────────────────────┴────────────────┘
  单 Entry 等价明细 (64 B + 4 B = 68 B/entry, 无 Hadamard, Post-RoPE):
  ┌──────────────┬──────────────┬──────────────┬──────────────┬───┬───┬───┬───┐
  │ g0: ch[0..31]│g1: ch[32..63]│g2: ch[64..95]│g3:ch[96..127]│s0 │s1 │s2 │s3 │
  │    16 B      │    16 B      │    16 B      │    16 B      │1B │1B │1B │1B │
  └──────────────┴──────────────┴──────────────┴──────────────┴───┴───┴───┴───┘
  |<----------------- 128 × E2M1 Data = 64 B ---------------->|<-- 4B UE8M0 ->|
  (4 B UE8M0 = 1×int32 打包视图, 见 cache_common.py:sf_data_as_int32)

┌──────────────────────────────────────────────────────────────────────────────┐
│ (3) SWA State Cache — V41_FORMAT (swa_cache, token_interleaved=True)         │
│     Tensor: [num_state_slots, swa_block_size, 1, 528] uint8                  │
│     Align : stride_alignment = gcd(32, 528) = 16 B, lcm(32, 528) = 1056 B    │
└──────────────────────────────────────────────────────────────────────────────┘
  Byte Offset:
  0                                                     512                 528
  ┌──────────────────────────────────────────────────────┬─────────────────────┐
  │ 512 × FP8 E4M3 Data (512 B, 1 B/elem)                │ 16 × UE8M0 SF (16B) │
  │ [ch 0 .. 447] NoPE + [ch 448 .. 511] RoPE            │ per-32 ch (g=32)    │
  └──────────────────────────────────────────────────────┴─────────────────────┘
  |<------------ Byte [0..511] (512 B) ----------------->|<-- [512..527] 16B ->|

  StateBlock 逻辑分区 (cache_engine.py#L168-L170):
  ┌─────────────────────────┬──────────────────────────────────────────────────┐
  │ stored region:          │ dropped region:                                  │
  │ L00–L19 SWA (驻留 DRAM) │ L20–L39 Consumer SWA | ca_state / ica_state      │
  └─────────────────────────┴──────────────────────────────────────────────────┘
  ◄── 20×134×528 = 1,415,040 B/seq (~1.35 MiB) ──►  (不写入 3FS 与跨请求目录)

┌──────────────────────────────────────────────────────────────────────────────┐
│ (4) Global KV 全模型字节对齐总图: 2.5 entry/tok × (288 + 68) = 890 B/tok     │
│     (每 2 个连续 Token 精确整除: 5 entries × 356 B = 1,780 B / 2 tokens)     │
└──────────────────────────────────────────────────────────────────────────────┘
  每 2 个连续 Token 的物理条目预算 (Total = 1,780 B):
  ┌──────────────────┬──────────────────┬──────────────────┬──────────────────┐
  │ L02 (Enc, m=2)   │ L08 (Enc, m=2)   │ L14 (Enc, m=2)   │ L20 (Dec, m=1)   │
  │ 1 entry = 356 B  │ 1 entry = 356 B  │ 1 entry = 356 B  │ 2 entries= 712 B │
  │ [288B | 68B]     │ [288B | 68B]     │ [288B | 68B]     │ 2×[288B | 68B]   │
  └──────────────────┴──────────────────┴──────────────────┴──────────────────┘
  |<-------------- Encoder: 3 entries = 1,068 B ------------->|<-- Dec: 712 B ->|
  ÷ 2 tok = 1.5 entry/tok → 534 B/tok (432B Main + 102B Idx)   1.0 entry → 356 B

  折算至单 Token 字节构成总览 (Total = 890 B/tok, 不含 SWA 528 B/tok):
  0                                      640     720            880   890
  ┌───────────────────────────────────────┬───────┬───────────────┬─────┐
  │ Main KV Data: 2.5 × 256 B = 640 B     │ Main  │ Indexer K Data│ Idx │
  │ (Enc 384 B + Dec 256 B, E2M1)         │ Scale │ 2.5×64B=160 B │ SF  │
  │                                       │ 80 B  │ (Enc96+Dec64) │ 10B │
  └───────────────────────────────────────┴───────┴───────────────┴─────┘
  |<--------- 720 B Main KV (80.9%) --------->|<-- 170 B Indexer (19.1%) -->|
  (注: 主 KV 640 B + 80 B 中已包含尾部 64 维 RoPE 的 2.5×36 B = 90 B, 不另加)
```

---

## 8. 性能数据与瓶颈分析

1. **Global KV Cache 容量压缩收益**：
   - **890 bytes/token** ≈ `DeepSeek-V4-Flash` 的 **1/4**、`DeepSeek-V1` 的 **1/437** `[B]`（Abstract, p.1; Fig. 1(b), p.1）。
   - 以 **1M（1,048,576）上下文**为例，单请求的 HBM Global KV 仅需 $1,048,576 \times 890\text{ B} \approx \mathbf{933.2\;\text{MB}}$（不足 1 GB！）`[D]`；叠加前 20 层 SWA 状态 `1.35 MiB/seq`，几乎完全消除了超长单请求的 HBM 容量墙。
2. **持久化存储（3FS）收益**：
   - SWA 不落盘（近乎砍半）× Global KV 压缩至 1/4 ≈ **Persistent KV 降至 V4-Flash 的 1/8** `[B]`（Sec. 3.2.1, p.19）。
   - 生产集群配置约 **100 PiB SSD**（3FS, 10+2 EC，Agent 流量 TTL **72h**、Chatbot 流量 TTL **7d**），每台存储机 20 × 30.73 TB SSD、至少 40 GB/s 读带宽 `[C]`（[`inference_deployment_qa.md#L101-L111,L187`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L101-L111)）。
3. **Kernel 数量与发射开销**：
   - 凭借 `FlashMLA`（仅 SM100/SM103 + `dav-3510`，提供 fused norm-rope-attn-rope-cast）、`DeepGEMM`（Mega-Gate/mHC/MoE、v41f 投影融合）与 `DeepSelect`（随机块序阈值筛选，TopK 期望线性扫描复杂度），占主干 **75%** 的 **CSA2 Reuse Mode** 层仅需 **Prefill 15 kernels / Decode 11 kernels** `[B]`（Sec. 3.2, p.18–19）。
   - 开源 `FlashMLA` 缺少一处手写 SASS 优化，Decode kernel 慢约 **5%–10%**，端到端影响 ≤ **5%** `[C]`（[`inference_deployment_qa.md#L289-L291`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L289-L291)）。
4. **残余瓶颈与取舍**：
   - **L20 Full Indexer**：Hierarchical Sparse Indexer 使 `L24/28/32/36` 成为 $\mathcal{O}(1)$ 常数成本，但 `L20` 仍需线性扫描全部历史压缩位置（`m=1`），在超长上下文高并发 Decode 下成为 Attention 侧主要计算开销 `[B]`（Sec. 2.3.2, p.12）。
   - **FP4 反量化带宽与非原生 Tensor Core**：Main KV 采用非 OCP 标准的 per-16 E4M3 FP4，Decode 时在核内反量化再做 Attention；其核心目的是压存储和 HBM/3FS 带宽而非直接加速 GEMM `[B]`（Sec. 2.4.4, p.14）。
   - **Bounded Replay 的近似性**：SWA Bounded Replay 理论上使输出依赖 cache-hit 边界，并非数学严格等价，但官方通过 post-training replay-aware 适应将其精度影响控制在可忽略范围 `[B]`（Sec. 3.2.2, p.20）。

---

## 9. 关键结论与模块关系

1. **CED 解决 Prefill 算力墙**：通过将前 20 层设为 Encoder、后 20 层 Decoder 的 Global KV 仅从 $H_{L/2}$ 投影，并辅以 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` + `KEEP_TOKENS=140`，将 Prefill 激活参数压至 **8B**、复杂度近似减半。
2. **CSA2 解决 KV 容量与索引墙**：把条目压缩（FP4 `288 B` + MXFP4 `68 B` = `356 B/entry`）、序列压缩（Encoder `m=2` / Decoder `m=1`）与层间解耦复用（`4` KV 源、`8` Indexer 源、`30` Reuse 层）三轴相乘，精确达成 **890 bytes/token** Global KV。
3. **Hierarchical Sparse Indexer 将深层索引降为常数成本**：`L20` 选出 `2048 × 8 = 16,384` 候选池（强制保留最末未满块），使 `L24/28/32/36` 的 Decode 搜索域与上下文长度解耦。
4. **SWA Bounded Replay 解耦持久化存储与运行时窗口**：让 SWA KV（`528 B/token`，`1.35 MiB/seq`）彻底退出 3FS 持久化存储，驻留宿主机 DRAM 短期池，未命中时仅重放 128–140 tokens。
5. **与上下游模块的关系**：
   - 上游接收来自 **mHC**（Single-Pass mHC 4 路残差流）与 **Engram**（`L01, L14` 条件记忆注入）的隐藏状态（见 [./04_Engram与mHC.md](./04_Engram与mHC.md)）；
   - 同层输出接入 **DeepSeekMoE**（384 路由 + 1 共享专家，MXFP4 权重）（见 [./03_MoE与专家路由.md](./03_MoE与专家路由.md)）；
   - 底层依赖 **FlashMLA / DeepGEMM / DeepSelect / TileLang** 融合算子与 **3FS** 持久化 KV 集群（见 [./06_FlashMLA源码.md](./06_FlashMLA源码.md)、[./10_DeepSelect源码.md](./10_DeepSelect源码.md)、[./11_DeepInfer推理引擎.md](./11_DeepInfer推理引擎.md)、[./12_KVCache与存储系统.md](./12_KVCache与存储系统.md)）。

---

## 10. 线上排障、性能剖析与源码精读路线（Debug, Profiling & Reading Playbook）

### 10.1 四类典型线上故障排查表

| 故障编号与症状 | 根因定位 | 快速验证手段 | 修复 / 规避措施 |
| :--- | :--- | :--- | :--- |
| **F1. YoCo Bounded Replay 启动报错或投机回退后精度突降** | `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS` 默认为 `0` 或小于 `window_size (128) + get_runtime_backtracking_tokens(max_nextn)`；开启 `DEEPINFER_USE_NEXTN_DECODE=5` 时若仍只配 `128`，DSpark 回退区落出 replay 窗口导致 Decoder SWA KV 缺失 `[A]` | 检查环境变量与 `get_runtime_backtracking_tokens()` 返回值（[`environ.py#L207-L235`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L207-L235)）；对比 `compact` 与 `mask` / `off` 模式的输出 logits 差异 | 生产环境显式设置 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` 且 `KEEP_TOKENS >= 128 + backtrack`（标准配置 `140`；若增大 `max_nextn`，按 `3 * max_nextn + 1` 同步上调） |
| **F2. 超长上下文中最新对话/工具结果“失忆”或复读** | `L20` 候选池（`block_size=8`, `topk_blocks=2048`）在**未满末块**（仅 1–7 个有效位置）未强制置 `+inf`，导致末块 max 分数不敌历史满块而被挤出候选池，使 `L24/28/32/36` Reindex 层看不到最新上下文 `[A]` | 核查 [`candidate_blocks.py#L119-L120`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/candidate_blocks.py#L119-L120) 中 `block_id == valid_blocks - 1` 是否置 `T.infinity`，并检查 `valid_blocks` 与 `compress_lens` 是否按 `m=1` 对齐 | 确保自研/魔改 kernel 保留末块 `+inf` 强制保护；核验 `restore_candidate_indices_inplace` 写回时 `block_id * block_size + compact_idx % block_size` 未越界 |
| **F3. 量化精度崩溃（PPL 爆炸 / NaN / 全乱码）** | ① 混用 Main KV（`V41_FP4_FORMAT`: `g=16, E4M3, 288 B`, token-interleaved）与 Indexer K（`FP4_INDEX_KV_FORMAT`: `g=32, UE8M0, 68 B`, block-wide）；② 误在 `apply_rotary_emb` 之前/之后把 `Indexer K` 投影顺序写反（应在 **Pre-RoPE** 投影后再各自旋转）；③ `E4M3` 分支错用 `ue8m0_exp_scale` 或丢失 `absmax / 6.0` 下界 clamp `[A]` | 调用 `get_kv_cache_format(tensor, sf_format=...)` 校验 `shape[-1]`（`288`/`68`/`528`）；逐张量核对 `store_kv_cache.py#L152-L185` 的 `sf_local` 分布；用 HF 伪量化输出做逐层 cosine 对比 | 严格区分 `sf_format` 与 `token_interleaved`；在 `store_kv_cache_tl` 调用处显式传入 `layout` 而非依赖字节数猜测；非 SM100/SM103 或非 `dav-3510` 平台禁止误跑新版 `FlashMLA` 融合核 |
| **F4. Decoder SWA 断言失败或与 HF 参考实现首 token 漂移** | `DeepInfer` 中 [`yoco.py#L39`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L39) 的 `cfg.get("yoco_swa_share_hidden", True)` **默认开启**，要求 `L20–L39` 必须收到 `shared_hidden_bf16`；若权重来自按 HF `model.py:706`（每层自身 `x`）语义导出的 config 或误关/误开开关，会触发 `assert shared_hidden_bf16 is not None`（[`attn.py#L427`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L427)）或隐式语义漂移 `[A]` | 检查运行时 `cfg.get("yoco_swa_share_hidden")` 与 `yoco_shared_hidden_required()` 返回值；对照导出权重 `kv_swa_proj` 挂载点是否位于 `shared_hidden` | 对齐训练/导出 config 的 `yoco_swa_share_hidden` 字段与 checkpoint；逐层比对时优先将 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` 临时切至 `mask` 排除 `compact` 裁剪干扰 |

### 10.2 性能剖析（Profiling）观测清单

1. **拆分 L20 vs L24–L36 Indexer 耗时**：在 Nsight Systems 中对比 `L20`（全范围 `m=1` 打分 + `candidate_block_max_tl` + `DeepSelect`）与 `L24/28/32/36`（仅 ≤16,384 候选位置打分）。长上下文（≥128K）高并发 Decode 下若 `L20` 占比飙升，说明已命中理论预期瓶颈，应核查 `DeepSelect` 是否已关闭 `sorted_index` 与 `return_value` `[A]`。
2. **核验 Kernel 发射数**：抓取单层 **Reuse Mode**（占主干 75%）的 CUDA Graph / Nsight trace，确认是否收敛到 **Prefill 15 kernels / Decode 11 kernels** `[B]`；若 Decode 远多于 11 个，排查 `v41f_qkv_lora` / `v41f_wv_o_proj` 或 `FlashMLA` 融合路径是否意外回退（`fused_norm_rope_cast_kwargs is None`）。
3. **验证显存与持久化字节数**：单请求 1M 上下文检查 `ca_cache + ica_cache` 分配总量是否接近 `933.2 MB`（`890 B/tok`），若翻倍或接近 `1.4 GB+`，排查是否错误将 `SWA`（`528 B/tok`）或 `V41_FORMAT`（FP8）用于 Global KV。
4. **守卫与 Trace 开关**：排查前可打开 `DEEPINFER_TORCH_PROFILER_DIR` 与 `DEEPINFER_PROFILE_HTTP_ENABLE=1`；定位意外 CPU-GPU 同步时保持 `DEEPINFER_DISABLE_SYNC_GUARD=0`（默认）以利用 `forbid_cuda_sync` 守卫报错栈 `[A]`（[`environ.py#L217-L223`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L217-L223)）。

### 10.3 三阶段源码精读路线

- **Stage 1 · 算法真值与张量语义（约 45 分钟）**：先读 `HF:config.json#L22-L156` 建立 43 层 `compress_ratios` 地图 → 再通读 `HF:inference/model.py` 的 `Compressor#L429-L485`、`Indexer#L488-L611` 与 `Attention#L614-L791`，重点在纸上画一遍「Pre-RoPE 分叉 → Main KV FP4(g16, E4M3) vs Indexer K MXFP4(g32, UE8M0) → 逆 RoPE → 8 组 `wo_a`」维度流。
- **Stage 2 · DeepInfer 拓扑与 YoCo 边界（约 60 分钟）**：依次读 `v4_modules/cross_layer.py`（理解 `Full/Reindex/Reuse` 拓扑）→ `input_metadata/yoco.py` + `v4_modules/yoco.py`（理解 `compact` vs `mask` 与 `yoco_swa_share_hidden`）→ `models/deepseek.py#L218-L236` + `decoder_layer.py#L134-L153` → `v4_modules/attn.py#L731-L979`（追踪 `_store_yoco_full_kv` 如何用 `consumer_full_hidden` 写满全长 Global KV，主干却只算末尾 `≤140` token）。
- **Stage 3 · 物理字节布局与高性能算子（约 60 分钟）**：从 `tilelang_ops/cache_common.py#L95-L229` 对齐本节 7.2 的 4 张内存盒图 → 精读 `tilelang_ops/cuda/{compress,store_kv_cache,candidate_blocks,swa_index}.py` → 最后跨章精读 [./06_FlashMLA源码.md](./06_FlashMLA源码.md)（SM100/SM103 & `dav-3510` 核内反量化双指针读取）与 [./10_DeepSelect源码.md](./10_DeepSelect源码.md)（随机块序阈值筛选实现）。

---

## 11. 参考文献与跨章索引

### 参考文献

1. DeepSeek-AI. *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*. Technical Report, 2026（本仓 `sources/DeepSeek_V41_Tech_Report.txt`, Abstract p.1, Sec. 2.2 p.9, Sec. 2.3 p.9–12, Sec. 2.4.4 p.14, Sec. 3.1.2 p.17–18, Sec. 3.2 p.18–20, Sec. 4.2.1 p.21–22, Conclusion p.37）.
2. `HF:DeepSeek-V4.1-Flash` (`314113f8a7dadb388215396ba5fbee2c610a04d6`): [`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json), [`inference/model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py), [`inference/kernel.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py).
3. `DeepInfer` (`cdd32f0ce5827ccdb817745d961d27c5353ec61e`): [`README.md`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md), [`doc/inference_deployment_qa.md`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md), [`attention_backend.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/attention_backend.py), [`input_metadata/yoco.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/input_metadata/yoco.py), [`v4_modules/yoco.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py), [`v4_modules/cross_layer.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/cross_layer.py), [`v4_modules/attn.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py), [`v4_modules/index_attn.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py), [`v4_modules/v41f_projections.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py), [`tilelang_ops/cache_common.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py).
4. `DeepSeek-V3` (`9b4e9788e4a3a731f7567338ed15d3ec549ce03b`): [`inference/model.py`](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py)（MLA 对照基线）。
5. `DeepSeek-V3.2-Exp` (`87e509a2e5a100d221c97df52c6e8be7835f0057`): [`inference/model.py`](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/inference/model.py)（DSA 对照基线）。

### 跨章索引

- 上一章：[./01_DeepSeek模型架构.md](./01_DeepSeek模型架构.md)（模型全景、552B/8B/16B 参数规模与跨代演进；全局导航见 [./00_总览与技术地图.md](./00_总览与技术地图.md)）
- 下一章：[./03_MoE与专家路由.md](./03_MoE与专家路由.md)（384 路由 + 1 共享专家、MXFP4 权重与负载均衡）
- 相关章节：[./04_Engram与mHC.md](./04_Engram与mHC.md)（Single-Pass mHC 残差混合与 `L01, L14` Engram 条件记忆）、[./05_DSpark推测解码.md](./05_DSpark推测解码.md)（尾部 3 层 `compress_ratio=0` 的 DSpark 草稿块）、[./06_FlashMLA源码.md](./06_FlashMLA源码.md)（SM100/SM103 + `dav-3510` 稀疏注意力内核）、[./10_DeepSelect源码.md](./10_DeepSelect源码.md)（随机块序阈值筛选 TopK）、[./11_DeepInfer推理引擎.md](./11_DeepInfer推理引擎.md)（EPD 分离与调度）、[./12_KVCache与存储系统.md](./12_KVCache与存储系统.md)（3FS 持久化 KV 与 DRAM SWA 短期池）
