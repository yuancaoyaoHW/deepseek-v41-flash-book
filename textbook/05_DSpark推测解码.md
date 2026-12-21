# 第 05 章：DSpark 推测解码与置信度调度验证

> **证据分级约定**（贯穿全书）：
> - **`[A]` 源码/配置直接证实**：来自已固定 Commit SHA 的仓库源码或 `config.json`，附带精确永久链接与行号。
> - **`[B]` 技术报告/官方文档证实**：来自 `DeepSeek_V41_Tech_Report.txt` 或官方 README/文档，附带页码与节号。
> - **`[C]` 第一性原理推导/解析估算**：基于 `[A]`、`[B]` 中的精确参数与数学定义严格推导得出，不含未证实假设。
> - **`[D]` 跨仓库/跨版本对照**：引用同类开源参考（如 DeepSpec 中 Qwen3 配置、DeepSeek-V3 671B、DeepSeek-V4-Flash-DSpark），显式标注模型差异，严禁串代。
> - **`[U]` 未公开/缺失信息**：当前公开资料未披露的实测数字或内部闭源组件，明确标注不得编造。

---

## 1. 本章技术目标

在长上下文与高并发 Decode 场景中，DeepSeek-V4.1-Flash 虽然通过 CED、CSA2、Single-Pass mHC 与 FP4 主 KV Cache 将单 Token Decode FLOPs 控制在几乎不随上下文长度增长的水平 `[B]`（技术报告 p. 5），但自回归解码本质上受限于 **Memory-Bound（显存带宽瓶颈）**：每生成一个 Token 都必须读取主干激活参数及专家权重，且串行依赖阻止了算力单元在序列维上的并行扩展。

本章围绕 **DSpark（Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation）** 展开从数学原理到生产引擎源码的完整拆解，阅读完本章后你将能够：

1. **掌握无损推测解码的数学底盘**：推导拒绝采样（Rejection Sampling）与残差重采样（Residual Resampling）为何严格保持目标分布 $p$ 无损，并建立接受率 $\alpha$、期望步长 $\tau$ 与端到端加速比 $S$ 的解析公式。
2. **厘清 DeepSeek-V4.1-Flash DSpark 的精确结构**：理解 3 层 Draft 网络如何读取目标模型 `[37, 38, 39]` 层的注意力输入特征，在单次前向中结合 `dspark_noise_token_id=128799` 并行生成 `dspark_block_size=5` 个位置的基准 logits，再经低秩 **Markov 头**（`dspark_markov_rank=256`）补齐草稿 Token 间的一阶条件依赖。
3. **理解置信度调度验证（Confidence-Scheduled Verification / 变长 MTP）**：掌握从单步条件接受率 $\hat{c}_k$ 到前缀存活概率 $\hat{S}_k = \prod_{j=0}^{k}\hat{c}_j$、再到 **CPU 吞吐曲线选档 + GPU TileLang 融合排名分配** 的双层调度架构。
4. **精准区分四代推测解码范式**：对比 DeepSeek-V3 串行 MTP、EAGLE-3、DFlash 与 DSpark 在架构、训练范式、依赖建模和调度机制上的本质差异，避免跨代混淆。
5. **贯通三套一手代码库**：对照 `HF:DeepSeek-V4.1-Flash` 最小参考实现、`DeepSpec` 训练与评估框架、以及 `DeepInfer` 生产级推理引擎（含 CUDA Graph、ZOS 零开销调度、Mapped Host Memory 回写与命名差异）完成逐行源码解剖。

### DeepSeek-V4.1-Flash DSpark 精确配置速查 `[A]`

数据来源：[`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L24-L156)（`HF:DeepSeek-V4.1-Flash` Commit `314113f8a7dadb388215396ba5fbee2c610a04d6`）。

| 配置键（`text_config`） | 取值 | 行号 | 工程含义与与主干对照 |
| :--- | :---: | :---: | :--- |
| `num_hidden_layers` | `40` | `#L27` | 主干 40 层（索引 `0..39`），20 层 Causal Encoder + 20 层 Decoder |
| `num_nextn_predict_layers` | `3` | `#L145` | DSpark 独立 Draft 层数（层索引 `40, 41, 42`），权重存于 `mtp.*` 命名空间 |
| `dspark_block_size` | `5` | `#L146` | 半自回归单块并行预测的草稿 Token 数 $B = 5$ |
| `dspark_noise_token_id` | `128799` | `#L147` | 草稿块中除锚点槽位 `0` 外其余 $B-1=4$ 个位置填充的噪声/掩码 Token ID |
| `dspark_target_layer_ids` | `[37, 38, 39]` | `#L148-L152` | 提取主干 3 个 Decoder 尾层的**注意力输入**特征并拼接（$3 \times 5120 = 15360$） |
| `dspark_markov_rank` | `256` | `#L153` | 一阶低秩 Markov 头的隐空间秩 $r = 256$ |
| `dspark_n_routed_experts` | `128` | `#L154` | 每个 DSpark 层的路由专家数（主干为 `384`，缩减至 $1/3$） |
| `dspark_num_experts_per_tok` | `3` | `#L155` | 每个 Draft Token 激活的路由专家数（主干为 `6`，缩减至 $1/2$） |
| `sliding_window` | `128` | `#L59` | DSpark 全部 3 层采用纯滑动窗口注意力（`compress_ratios[-3:] = [0, 0, 0]`，`#L101-L103`） |
| `hidden_size` / `vocab_size` | `5120` / `129280` | `#L25`, `#L24` | 与主干共享 `embed` 与 `head`（`lm_head`）维度 |
| `moe_intermediate_size` | `2304` | `#L26` | 单个专家 SwiGLU 中间维度（`n_shared_experts=1`，`#L53`） |
| `hc_mult` | `4` | `#L128` | mHC 多流副本数；提取目标层特征时对 4 流做均值规约 |

### Infra 工程师 60 秒速查卡（Architecture Cheat Sheet） `[A][B][C]`

| 维度 | 关键参数 / 结论 |
| :--- | :--- |
| **核心拓扑** | **3 层 Draft（纯 SWA $W=128$）**，`dspark_block_size=5`（1 锚点 + 4 `noise_token=128799`），**一阶低秩 Markov 头 `rank=256`**（压缩率 $252.5\times$），每层 **128 路由专家 Top-3** + 1 共享专家，目标层特征取自 **`[37, 38, 39]` 注意力输入**（4 流均值拼接 `15360` 维） |
| **关键环境变量**（[`environ.py#L130-L158, L216`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L130-L158)） | • `DEEPINFER_USE_NEXTN_DECODE`（默认 `5`，置 `0` 关闭推测）<br>• `DEEPINFER_ENABLE_MTP_VARLEN`（开启置信度变长验证；**确定性采样 `DEEPINFER_BATCH_INVARIANT=1` 时必须置 `0`**）<br>• `DEEPINFER_MTP_DP_SYNC_ALGORITHM`（`disable`/`auto`/`simple`/`complex`，默认 `auto`）<br>• `DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE`（默认 `1.0`，支持单标量或逗号分隔 5 元组逐位标定）<br>• `DEEPINFER_SAMPLER_FORCE_TOPK`（如 `1024`，压缩 `MTPInfoPool` 显存 **63.1×**） |
| **主瓶颈象限** | • **小 Batch（低并发）**：Memory-Bound —— Draft 3 层 EP 通信开销 + 5 微步 `markov_w2` 串行读权重（`~330 MB`），需拉满 $K=5$ 与双 CUDA Graph<br>• **大 Batch（高并发）**：Compute-Bound 相变 —— 盲目验证低置信度草稿推高 CUDA Graph 档位延迟，需 `MTP_VARLEN` 弹性裁剪预算<br>• **多机 DP/EP**：Rank 间高/低置信度分布不均引发最长草稿 **Straggler 拖尾**；`N ≥ 1024` 时需留意 `rank_reducer` 的 $O((N\cdot K)^2)$ 比较复杂度 |
| **Top-3 源码永久链接** | 1. 生产 DSpark 运行时：[`mtp/dflash.py#L50-L411`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L50-L411)<br>2. CPU 吞吐曲线调度器：[`csrc/engine/mtp_varlen.hpp#L24-L343`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L24-L343)<br>3. GPU TileLang 排名核：[`cuda/schedule_mtp_varlen.py#L15-L110`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py#L15-L110) |

---

## 2. 架构图与文字解读

### 图 10：DSpark 端到端执行图 `[A][B]`

```mermaid
flowchart TD
    subgraph TARGET["目标模型 Target Model (40层主干, BF16/FP8+FP4 MoE)"]
        T0["输入序列 / 上一轮已验证前缀"]
        T1["Layers 0..36"]
        T2["Target Layers 37, 38, 39\n(抽取注意力输入 h_pre, hc_mult=4 均值)"]
        T3["主干前向验证单次 Forward\n(Q = sum(seqlens_q) 打包变长验证)"]
        T0 --> T1 --> T2
    end

    subgraph FEAT["特征融合与 Main KV 写入 (主模型 CUDA Graph 内)"]
        F1["dflash_input_store\nFP32顺序归约 4 流 -> BF16 拼接\n[N, 3*5120]"]
        F2["main_proj (15360->5120) + RMSNorm\n-> main_x"]
        F3["main_kv_proj (5120->3*512)\n一次 GEMM 写入 3 层 SWA main_kv 槽位"]
        T2 --> F1 --> F2 --> F3
    end

    subgraph DRAFT["DSpark Draft 网络 (3层纯 SWA, W=128, 128专家 Top-3)"]
        D0["构造草稿输入块 [req_cnt, 5]\nslot 0 = 锚点 golden_token\nslot 1..4 = noise_token_id (128799)"]
        D1["3层 DSparkBlock 并行前向\n(读 128 窗口 main_kv + 块内 5 token 双向注意力)"]
        D2["共享 lm_head 一次算出基准 logits\n[req_cnt, 5, 129280]"]
        D0 --> D1 --> D2
        F3 -. "SWA 窗口历史 KV" .-> D1
    end

    subgraph HEAD["半自回归 Markov 头与置信度估计 (串行 5 微步)"]
        M0["for i in 0..4:\nmarkov_w1(prev_tid) -> e_i [req_cnt, 256]\nlogits_i += markov_w2(e_i)"]
        M1["confidence_head_fused (FP32):\nc_i = sigmoid(([h_i; e_i] · w) / T_i)"]
        M2["fused_sample (Gumbel/RNG):\n采样 draft_token_{i+1}, 记录 logprobs & c_i"]
        M3["store_mtp_info 写入 MTPInfoPool (GPU)\n& Mapped Host Memory (CPU 零同步)"]
        D2 --> M0 --> M1 --> M2 --> M0
        M2 --> M3
    end

    subgraph SCHED["Confidence-Scheduled Verification (变长 MTP 双层调度)"]
        S1["CPU Scheduler (mtp_varlen.hpp)\n读上一轮 N-2 accept_rates + _decode_perf_curve\n最大化 E[tokens] / (baseline + slope*G + sampler)\n选出最优 total_q (best_bsz)"]
        S2["GPU TileLang (schedule_mtp_varlen.py)\nremap 散射 -> cumprod 前缀存活概率\n全局 Top-(total_q - n_seq) 排名\n写 seqlens_q / cu_seqlens_q / seqlens_q_cpu"]
        M3 -. "上一轮置信度" .-> S1
        S1 --> S2
    end

    subgraph VERIFY["验证、拒绝采样与回滚"]
        V1["prepare_verification_input\n展开每请求采样参数 / golden / is_verify"]
        V2["fused_sample (do_reject_sampling=True)\n接受条件 u < min(1, p(x)/q(x))\n否则从 norm(max(0, p-q)) 残差重采样"]
        V3["get_accept_result\n前缀存活掩码 alive & is_verify & accept\n定位首个拒绝位 is_final + 回写 predicted_accept_rates"]
        V4["提交 accepted_draft_tokens + 1 个新 Token\n(EOS 时提前截断)\n被拒 draft 的 SWA 槽位下轮自然覆盖"]
        S2 --> V1 --> T3 --> V2 --> V3 --> V4
    end

    V4 -- "新 golden_token & last_valid_offset\n进入下一轮迭代" --> D0
    V4 -. "更新 N-1/N-2 accept_rates" .-> S1
```

### 图 10 架构解读

整个 DSpark 执行闭环由 **五段流水线** 协同完成，核心设计思想是「**重主干单次验证、轻草稿并行起草、微步 Markov 修偏、置信度弹性预算**」：

1. **目标层特征捕获与 `main_kv` 融合写入**：在主模型前向执行到层 `37, 38, 39` 时，捕获其**进入注意力前的隐状态**（`h` 为 `[N, 4, 5120]`），通过 TileLang 算子 `dflash_input_store` 在 FP32 累加下对 `hc_mult=4` 求均值并写入预分配的 `dflash_input` 槽位（`[N, 15360]`）`[A]`（[`decoder_layer.py:92-95`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L92-L95)）。主模型结束时，`dflash.update_main_cache` 一次性完成 `main_proj → RMSNorm → main_kv_proj` 并写入 3 个 Draft 层的 SWA 环形 KV Cache。由于该调用在主模型 **CUDA Graph 内**，Decode 阶段无需额外 CPU launch 开销 `[A]`（[`deepseek.py:248-251`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L248-L251)）。
2. **并行草稿主干（Block Drafting）**：每条请求构造长度为 `dspark_block_size=5` 的草稿输入块，槽位 `0` 填入上一轮最终确认的 `golden_token`，槽位 `1..4` 全部填入 `dspark_noise_token_id=128799`。3 层轻量级 `DSparkBlock`（纯 SWA 窗口 128、每层 128 路由专家 Top-3）一次性并行前向计算这 5 个位置，同时关注历史最多 128 个 `main_kv` 槽位和**块内全部 5 个草稿位置**（非因果双向注意力）`[A]`（[`model.py:1022-1077`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1022-L1077)）。
3. **串行微步 Markov 修正与置信度打分**：3 层 Transformer 只跑 1 次得到 `[req_cnt, 5, 5120]` 隐藏状态与基准 `logits_next`；随后进入一个极轻量的 `for step_i in range(5)` 循环。每步仅查表低秩嵌入 `markov_w1(prev_tid)`（维度 `256`）、做一次 `256 → 129280` 线性投影累加到 `logits[:, step_i]`，同时运行 FP32 融合算子 `confidence_head_fused` 预测位置 `step_i` 的条件接受率 $\hat{c}_i \in (0, 1)$，并采样得到下一步的 `draft_token_ids` `[A]`（[`dflash.py:311-345`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L311-L345)）。
4. **双层置信度调度验证（变长 MTP）**：若静态验证全部 5 个草稿 Token，当某条请求后续草稿置信度极低（如创意写作或逻辑转折点）时，多余的验证 Token 只会浪费 Batch 算力与推高 CUDA Graph 档位延迟。DeepInfer 启用 `DEEPINFER_ENABLE_MTP_VARLEN=1` 后，CPU 侧 `MTPVarlen::schedule` 结合性能曲线选出系统吞吐最优的总预算 `best_bsz`（`total_q`），GPU 侧 `compute_seqlens_q_by_confidence_rates` 对每条请求的前缀存活概率 `cumprod` 做全局 Top-K 排名，把预算精准分配给「最有可能被接受」的草稿前缀 `[A]`。
5. **单次前向验证与无损回滚**：目标模型对打包后的 `total_q = sum(seqlens_q)` 个 Token 做**一次**前向；`fused_sample` 完成拒绝采样与残差重采样，`get_accept_result` 计算前缀连续接受掩码并定位首个拒绝位置 `is_final`。值得注意的是，**被拒绝草稿位置写入的 `main_kv` 无需显式回滚清除**：下一轮 `forward_drafts` 会在读取它们之前直接用新草稿 KV 覆盖相同槽位 `[A]`（[`dflash.py:215-218`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L215-L218)）。

---

## 3. 原理解释

### 3.1 Speculative Decoding 目标分布无损保证

推测解码的核心约束是：**无论草稿模型质量高低，最终输出序列的联合概率分布必须与目标模型 $p$ 逐 Token 严格一致（Exact Lossless）**。

设在给定前缀 $x_{<t}$ 的条件下，草稿模型给出分布 $q(x)$，目标模型给出分布 $p(x)$：

1. **起草**：从 $q$ 中采样候选 Token $\tilde{x} \sim q(\cdot)$。
2. **接受检验**：独立采样 $u \sim \mathrm{Uniform}(0, 1)$，若 $u \le \min\left(1, \frac{p(\tilde{x})}{q(\tilde{x})}\right)$，则接受 $\tilde{x}$。
3. **拒绝修正**：否则拒绝 $\tilde{x}$，从归一化正部残差分布 $p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_{y} \max(0, p(y) - q(y))}$ 中重新采样一个 Token 替换 $\tilde{x}$，并丢弃该位置之后的所有草稿。
4. **全接受红利（Bonus Token）**：若一个块内全部 $K$ 个草稿均被接受，目标模型在单次验证前向的第 $K+1$ 个位置已免费算出 $p_{t+K}(\cdot)$，可直接采样第 $K+1$ 个 Token，因此每步至少前进 $1$ 个 Token、至多前进 $K+1$ 个 Token。

该机制在 `DeepSpec` 的参考实现 [`verify_draft_tokens`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/base_evaluator.py#L241-L286) 与 [`sample_residual`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/utils/sampling.py#L34-L44) 中有最直观的张量级实现；在 `DeepInfer` 中则被完全融合进 TileLang 算子 [`fused_sample`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py#L506-L539) 中（基于位置哈希 RNG seed 在单 kernel 内完成无同步拒绝/重采样）。

### 3.2 半自回归块生成与 Markov 低秩头

在纯并行块草稿模型（如 **DFlash**，见 §3.4）中，模型输入 `[anchor, MASK, MASK, ..., MASK]` 后一次性独立输出 $B$ 个位置的边际分布 $q_k(x_k \mid x_{<t})$。这种设计的**最大优势**是起草只需 1 次 Draft Transformer 前向（延迟极低），但存在致命的**条件独立假设缺陷**：

- 例如，假设前缀后面可以接 `"return True"` 或 `"return False"` 两个等价分支。
- 位置 1 若采样出 `"return"`，位置 2 的独立边际分布仍会对后续高频词平均分配概率；遇到 `"new_"` vs `"old_"`、多字节标识符、代码括号配对、数字进位等**强相邻相关性**场景时，纯并行模型无法根据位置 $k-1$ 已采样出的 Token $\tilde{x}_{k-1}$ 动态调整位置 $k$ 的概率分布，导致位置 2..5 的接受率断崖下跌。

**DSpark 的破局思路是半自回归（Semi-Autoregressive）解耦**：
- **昂贵的语义建模并行化**：3 层 DSpark Transformer（含 SWA 注意力、128 专家 MoE、mHC）仅执行 **1 次**前向，为全部 `block_size=5` 个位置同时计算出基准语义 logits $\mathbf{z}^{\text{base}}_k \in \mathbb{R}^V$ 和最终隐藏状态 $\mathbf{h}_k \in \mathbb{R}^D$。
- **轻量的相邻依赖序列化**：通过一阶低秩 **Markov 头**（`dspark_markov_rank=256`）建模相邻 Token 的转移偏置：
  $$\mathbf{z}_k = \mathbf{z}^{\text{base}}_k + \mathbf{W}_2 \cdot \mathbf{W}_1[\tilde{x}_{k-1}]$$
  其中 $\mathbf{W}_1 \in \mathbb{R}^{V \times r}$ 是词嵌入查表（`ParallelEmbedding` / `VocabParallelEmbedding`），$\mathbf{W}_2 \in \mathbb{R}^{r \times V}$ 是低秩输出投影（`ParallelHead` / `ReplicatedLinear`）。
- **参数压缩比惊人 `[C]`**：若使用全秩 bigram 偏置矩阵 $V \times V$，对于 $V = 129{,}280$ 将高达 **$16.71\text{B}$** 参数；而当 $r = 256$ 时，$\mathbf{W}_1 + \mathbf{W}_2$ 合计仅 **$2 \times 129{,}280 \times 256 = 66.19\text{M}$** 参数，**压缩了 $252.5\times$**，且每步的查表 + 窄 GEMV 在 GPU 上仅耗时微秒级，几乎不增加 Draft 关键路径延迟。
- **与置信度头的协同**：`DSparkConfidenceHead` 的输入不仅是当前位置的隐藏状态 $\mathbf{h}_k \in \mathbb{R}^{5120}$，还拼接了上一个已采样 Token 的 Markov 嵌入 $\mathbf{e}_k = \mathbf{W}_1[\tilde{x}_{k-1}] \in \mathbb{R}^{256}$（共 `5376` 维）`[A]`（[`model.py:1098-1100, 1121`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1098-L1100)）。这意味着置信度预测器能「看见」刚刚选中的前驱 Token 是否与草稿语义自洽，从而更准确地预测条件接受率。

> **补充 `[A]`**：`DeepSpec` 开源仓库还探索了 `GatedMarkovHead`（门控版）和 `RNNHead`（带 GRU 式隐藏态跨位置记忆的变体）`[A]`（[`markov_head.py:93-284`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/markov_head.py#L93-L284)），但 DeepSeek-V4.1-Flash 生产实现（`model.py` 与 `DeepInfer`）采用的是最简洁高效的 **Vanilla 一阶低秩 Markov 头**。

### 3.3 Confidence-Scheduled Verification 与变长 MTP

传统推测解码采用**固定验证长度**（每个请求每步固定提交 $1 + K$ 个 Token 给目标模型）。但在实际高并发服务中，不同请求、不同生成位置的草稿命中率差异极大：
- 代码补全/重复引用段：5 个草稿的前缀存活率可能均 $> 0.85$，全送验证稳赚不赔。
- 高熵发散/实体切换点：第 1 个草稿置信度可能只有 $0.25$，第 2..5 个草稿的前缀存活率 $< 0.05$，送进目标模型纯属浪费宝贵的 `total_q` 算力预算，还可能把整个 batch 的 CUDA Graph 档位从 `G=256` 顶到 `G=384`！

**DSpark 的 Confidence-Scheduled Verification（在 DeepInfer 中以 `DEEPINFER_ENABLE_MTP_VARLEN=1` 开启，`DEEPINFER_USE_NEXTN_DECODE=5` 控制最大草稿宽度）** 将验证长度转化为在线吞吐优化问题 `[B]`（技术报告 p. 14）`[A]`（[`environ.py:130-137`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L130-L137)）：

1. **离线校准 + 在线残差修正的性能模型**：`MTPVarlen` 持有严格递增的 CUDA Graph 性能曲线 `_decode_perf_curve = [(G_1, t_1), (G_2, t_2), ...]`。运行时每步用实际耗时在线更新两个滑动窗口中位数估计器：
   - `ForwardRuntimeEstimator`（双堆 `MedianTracker`，窗口 `5000`，单档门槛 `10`）：按 `(forward_ms - baseline_ms) / graph_size` 拟合上下文长度带来的斜率 `slope_ms` `[A]`（[`mtp_varlen.hpp:48-135`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L48-L135)）。
   - `SamplerRuntimeEstimator`（窗口 `9`，门槛 `5`）：按 `num_seqs`（回退全局）估计 Sampler 耗时 `sampler_ms` `[A]`（[`mtp_varlen.hpp:23-46`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L23-L46)）。
2. **避免因果泄露的 N-2 / N-1 双队列错位（Pipeline Alignment）**：为了配合零开销异步调度（ZOS），并**严格保证位置 $i+1\dots K$ 的置信度不反向影响位置 $i$ 是否被验证**，`MTPVarlen::schedule` 区分两种状态（`schedule_cnt == process_cnt` 与 `schedule_cnt == process_cnt + 1`）：
   - **选总预算 `best_bsz`（`total_q`）**：永远使用 **$N-2$ 轮**的接受率统计 `prev_accept_rates` 对所有 `(rate, seq_idx)` 降序排列，逐档评估每个 Graph 档位 $G_i$ 的期望吞吐 $\text{expected}_i / \text{times}_i$，并支持三种 DP 跨卡同步策略（`disable`/`auto` 本地决策、`simple` 取各 rank 最优 $Q$ 的上中位数、`complex` 在 `[min_q, max_q]` 区间内 `allreduce SUM(expected)` 与 `allreduce MAX(times)`）`[A]`（[`mtp_varlen.hpp:172-325`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L172-L325)）。
   - **分配每请求 `seqlens_q`**：非 ZOS 模式下直接在 CPU 端用 `accept_rates` 排序分发 `best_bsz - num_seqs` 个额外草稿槽位；ZOS 模式下则在 GPU 端调用融合 TileLang 算子 [`compute_seqlens_q_by_confidence_rates`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py#L15-L110)，基于上一轮实时算出的 `prev_confidence_rates` 执行 `remap` 散射、`cumprod` 前缀存活概率计算、全局 Top-`extra_budget` 排名，并在同一 kernel 内完成 `seqlens_q`、`cu_seqlens_q` 以及 Mapped Host Memory `seqlens_q_cpu` 的回写。
3. **停止符即时清零**：如果某请求在验证阶段已经输出了 `stop_token`（`emitted_stop_token=True`），`store_mtp_info` 会在把原始置信度写入池之后把对应设备/主机行的置信度置为 `0.0`，防止调度器给已结束的请求再分配任何无意义的草稿验证预算 `[A]`（[`store_mtp_info.py:42-44`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/store_mtp_info.py#L42-L44)）。

### 3.4 与传统 MTP（DeepSeek-V3）、EAGLE-3、DFlash 的系统对比 `[A][B][D]`

下面严格区分不同模型与算法，绝不混淆 DeepSeek-V3 的串行 MTP 与 DeepSeek-V4.1-Flash 的 DSpark：

| 对比维度 | DeepSeek-V3 串行 MTP `[B][D]` | EAGLE-3 `[D]` | DFlash `[D]` | **DSpark（V4.1-Flash）** `[A][B]` |
| :--- | :--- | :--- | :--- | :--- |
| **定位/参考来源** | DeepSeek-V3 (671B+14B MTP) README `[D]` | DeepSpec `config/eagle3/eagle3_qwen3_4b.py` `[D]` | DeepSpec `config/dflash/dflash_qwen3_4b.py` `[D]` | V4.1-Flash `config.json` & Tech Report §2.4.3 `[A][B]` |
| **起草执行方式** | **严格串行**（逐层 NextN 自回归） | **串行自回归**（1 层 Draft，TTT 多步展开 `ttt_length=7`） | **纯并行块生成**（单次前向，条件独立） | **半自回归**（3 层并行算块 + 5 微步低秩 Markov） |
| **Draft 层数与结构** | 与主干同构的顺序 NextN 模块（14B） | 1 层轻量 Decoder（`draft_num_hidden_layers=1`） | 5 层（Qwen3 实验中），无 Markov/Confidence | **3 层纯 SWA**（$W=128$，128 专家 Top-3） |
| **草稿输入特征** | 前一层的隐状态 + 下一 Token Embedding | 目标多选层（如 `[1,9,17,25,33]`）隐状态拼接 | 目标多选层隐状态拼接 + `[anchor, MASK*]` | **层 `[37,38,39]` 注意力输入** 4 流均值拼接 + `[anchor, 128799*4]` |
| **草稿 Token 间依赖** | 通过完整 Transformer 串行前向建模 | 通过完整 Draft 层串行前向建模 | **无**（`markov_rank=0`，位置间独立采样） | **一阶低秩 Markov 头**（`dspark_markov_rank=256`） |
| **置信度与动态长度** | 无（固定验证长度） | 无（依赖外部树状/静态调度） | **无**（`confidence_head_alpha=0.0`） | **内置 FP32 Confidence Head** + 吞吐曲线驱动变长验证 |
| **训练目标（DeepSpec 对照）** | 与主干联合预训练的 CE 目标 | 多步 TTT CE/蒸馏（`step_loss_decay=0.8`） | 纯 CE（`ce_loss_alpha=1.0, l1_loss_alpha=0.0`） | **`0.1*CE + 0.9*L1(prob) + 1.0*BCE(conf)`**，衰减 $\gamma=4.0$ |
| **与主干训练耦合** | **预训练全程联合训练**（主干吸收 MTP 梯度） | 独立后训练阶段（冻结主干） | 独立后训练阶段（冻结主干） | **预训练后独立阶段冻结主干训练；后训练并行微调但阻断梯度回传至主干** `[B]` |

**为什么 V4.1-Flash 取消预训练阶段的联合 MTP 而改用后置 DSpark？** `[B]`（技术报告 p. 8, p. 13-14）：
- DeepSeek-V3 的 MTP 在预训练阶段与主干联合训练，既作为辅助训练表征目标也用于推理加速；但 V4.1-Flash 的技术报告明确指出：「*We omit the MTP module during backbone pre-training and use DSpark for speculative decoding. We train DSpark separately after the backbone pre-training stage.*」
- 在后训练（SFT/RL/OPD）阶段，DSpark 与主干同步演进，但**不将 DSpark loss 的梯度反传给主干**，从而在不扰动主策略分布的前提下，始终保持高接受率，同时加速 **RL / OPD 的 rollout 生成**与**在线服务**。

> **关于 `DeepSpec` 中 DSpark 与 DFlash 的精确代码关系 `[A][D]`**：在 `DeepSpec` 仓库里，[`config/dflash/dflash_qwen3_4b.py`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/dflash/dflash_qwen3_4b.py#L10-L29) 甚至直接复用了 `Qwen3DSparkTrainer`，仅通过 `markov_rank=0`、`confidence_head_alpha=0.0`、`ce_loss_alpha=1.0`、`l1_loss_alpha=0.0` 三个消融开关将 DSpark 退化为 DFlash！反观 [`config/dspark/dspark_qwen3_4b.py`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/dspark/dspark_qwen3_4b.py#L10-L30)，DSpark 正是在 DFlash 骨架上叠加了 **Markov 低秩头 + L1 概率对齐损失 + Confidence 头** 三项核心改进。

### 3.5 源码、技术报告与跨仓库的实证差异汇总 `[A][B][D]`

严谨读源码时，我们会发现以下 6 处容易误导读者的一手细节差异：

1. **DeepInfer 的命名遗留**：虽然模型是 **DSpark**，但 DeepInfer 源码仍将 Draft 模块类命名为 `DFlash`（[`mtp/dflash.py:86`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L86)），配置块名为 `dflash_cfg`，但其内部**同时启用了 `markov_w1`/`markov_w2` 与 `confidence_head`**（读取的字段名也明确是 `dspark_block_size`、`dspark_markov_rank`、`dspark_target_layer_ids`、`dspark_noise_token_id`）。不要因文件名叫 `dflash.py` 而误认为 V4.1-Flash 没有 Markov/Confidence 头！
2. **`dspark_target_layer_ids` 包含最终层 `39` 的合法性**：V4.1-Flash 共 40 层（`0..39`），却取 `dspark_target_layer_ids=[37, 38, 39]` `[A]`（`config.json#L27, L148-L152`）；而 DeepSpec 的 [`assert_no_final_target_layer`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/base_evaluator.py#L100-L112) 严格禁止包含 `num_hidden_layers - 1`。原因在于：V4.1-Flash 抽取的是第 `39` 层**进入注意力前的未归一化输入**（`model.py:1267-1269`、`decoder_layer.py:66`），而 HF Transformers 的 `output_hidden_states[-1]` 返回的是最终 RMSNorm 之后的归一化输出，两者语义不同。
3. **V4-Flash-DSpark 与 V4.1-Flash 的块大小差异 `[D]`**：本地对照快照 `sources/hf_compare/DeepSeek-V4-Flash-DSpark/README.md`（未在 `commits.json` 固定 SHA）第 41、224 行展示的是上一代 V4-Flash 外挂 DSpark 模块（vLLM 示例参数为 `num_speculative_tokens: 7`，与 DeepSpec 开源 Qwen3 配置 `block_size=7` 一致）；而 **V4.1-Flash 的原生 DSpark 块大小为 `dspark_block_size=5`**（`config.json#L146` 与技术报告 p. 14 一致）。
4. **Confidence Head 输出激活与精度差异**：
   - HF 参考 [`DSparkConfidenceHead`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1092-L1100) 将权重存为 FP32，**仅返回原始 logit**（未做 `sigmoid` 或温度缩放）。
   - DeepInfer [`ConfidenceHead`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L50-L83) 与 [`confidence_head_fused_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/dflash.py#L13-L75) 将 checkpoint 权重转为 `bf16` 存储以节省带宽，计算时在寄存器内用 **FP32 累加**并融合 `clamp(z / T, -60, 60)` 与 `sigmoid`，支持通过 `DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE` 配置全局或逐位置温度。
5. **单步阈值截断 vs 前缀存活概率 `cumprod`**：DeepSpec 的简易评估器 [`_confident_prefix_length`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/dspark/draft_ops.py#L82-L93) 直接比较单步概率 `confidence_logits.sigmoid() < threshold`；而 DeepSpec 校准评估器 [`ConfidenceHeadRecorder.observe`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/dspark/confidence_head.py#L363-L366)、技术报告 p. 14 和 DeepInfer [`schedule_mtp_varlen.py:31-42`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py#L31-L42) 均使用**前缀存活概率** `cumprod(sigmoid(...))` 进行调度与校准。
6. **HF 参考实现不包含推测解码外层循环**：[`model.py:129-130`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L129-L130) 明文注释仅实现了前向算子 `forward_spec`，`generate.py` 与 `inference/README.md:6` 仅执行普通自回归；文末 `__main__` 自测（`#L1302`）使用的是玩具参数 `dspark_block_size=6, dspark_target_layer_ids=(3, 4)`。真正的在线验证与调度循环位于 `DeepInfer`。

---

## 4. 数学公式与张量维度演进

### 4.1 拒绝采样无损性证明 `[C]`

对任意位置 $t$、任意词表元素 $x \in \mathcal{V}$，记目标概率为 $p(x)$，草稿概率为 $q(x)$。定义单位置平均接受率 $\alpha$：

$$\alpha = \sum_{y \in \mathcal{V}} q(y) \min\left(1, \frac{p(y)}{q(y)}\right) = \sum_{y \in \mathcal{V}} \min\bigl(p(y), q(y)\bigr) = 1 - \frac{1}{2}\sum_{y \in \mathcal{V}} \bigl|p(y) - q(y)\bigr| = 1 - \mathrm{TV}(p, q)$$

注意到残差分布的归一化分母恰为：

$$\sum_{y \in \mathcal{V}} \max\bigl(0, p(y) - q(y)\bigr) = \sum_{y \in \mathcal{V}} \Bigl(p(y) - \min\bigl(p(y), q(y)\bigr)\Bigr) = 1 - \alpha$$

因此，经过「接受或拒绝后残差重采样」最终输出 Token $x$ 的边际概率为：

$$P(X = x) = \underbrace{q(x) \min\left(1, \frac{p(x)}{q(x)}\right)}_{\text{直接接受 } x} + \underbrace{(1 - \alpha) \cdot \frac{\max\bigl(0, p(x) - q(x)\bigr)}{1 - \alpha}}_{\text{拒绝后残差重采样得到 } x} = \min\bigl(p(x), q(x)\bigr) + \max\bigl(0, p(x) - q(x)\bigr) = p(x)$$

> **为何 `DeepSpec` 的 L1 损失权重高达 `0.9`？** 见 [`loss.py:60-87`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/loss.py#L60-L87)：$\|p - q\|_1 = 2\,\mathrm{TV}(p, q) = 2(1 - \alpha)$。**最小化草稿与目标分布的 L1 距离，在数学上严格等价于直接最大化理论最优接受率 $\alpha$！**

### 4.2 期望接受 Token 数与端到端加速比 `[C]`

假设单轮提出 $K$ 个草稿 Token（$K \le B = 5$），各位置在前缀存活条件下的条件接受率分别为 $\alpha_1, \alpha_2, \dots, \alpha_K$。记**前缀存活概率**为：

$$S_k = \prod_{j=1}^{k} \alpha_j \quad (k = 1, \dots, K)$$

则该轮提交后（含 1 个保底/红利 Token）的**期望生成 Token 数** $\tau(K)$ 为：

$$\tau(K) = 1 + \sum_{k=1}^{K} S_k = 1 + \sum_{k=1}^{K} \prod_{j=1}^{k} \alpha_j$$

若在独立同分布近似 $\alpha_1 = \dots = \alpha_K = \alpha$ 下，得到经典的几何级数闭式解：

$$\tau(K) = \frac{1 - \alpha^{K+1}}{1 - \alpha}$$

设纯目标模型自回归解码 1 个 Token 的耗时为 $T_{\text{target}}(1)$，DSpark 提出 $K$ 个草稿的总耗时为 $T_{\text{draft}}(K)$，目标模型单次验证 $1+K$ 个 Token 的耗时为 $T_{\text{verify}}(K)$（以及调度/采样等固定开销 $T_{\text{misc}}$），则端到端墙钟加速比 $S$ 为：

$$S(K) = \frac{\tau(K) \cdot T_{\text{target}}(1)}{T_{\text{draft}}(K) + T_{\text{verify}}(K) + T_{\text{misc}}} = \frac{1 + \sum_{k=1}^{K} \prod_{j=1}^{k} \alpha_j}{c_{\text{draft}}(K) + c_{\text{verify}}(K) + c_{\text{misc}}}$$

其中 $c_{\text{draft}}(K) = \frac{T_{\text{draft}}(K)}{T_{\text{target}}(1)}$，$c_{\text{verify}}(K) = \frac{T_{\text{verify}}(K)}{T_{\text{target}}(1)}$。

**Memory-Bound 与 Compute-Bound 的相变**：
- 低并发（小 Batch）：$c_{\text{verify}}(K) \approx 1$（读取一次权重顺便算 $K+1$ 个 Token），因此加速比近似正比于 $\frac{\tau(K)}{1 + c_{\text{draft}}(K)}$，通常尽量拉满 $K = B = 5$。
- 高并发（大 Batch）：验证 $1+K$ 个 Token 将算子推向 Compute-Bound，使 $c_{\text{verify}}(K)$ 随 $K$ 近似线性上升。此时盲目验证低置信度草稿会让分母增速超过分子增速，加速比反而回落——这正是 **Confidence-Scheduled Verification** 必须介入的物理根因！

### 4.3 半自回归 Markov 头与置信度训练目标 `[A]`

对块内位置 $k \in \{0, 1, \dots, B-1\}$（$B=5$，定义 $\tilde{x}_{-1} = x_{\text{anchor}}$ 为锚点 Token）：

1. **并行基准 logits**：
   $$\mathbf{z}^{\text{base}}_{0:B-1} = \mathrm{LMHead}\!\left(\mathrm{RMSNorm}\!\left(\mathrm{HCPre}(\mathbf{H}^{(3)}_{0:B-1})\right)\right) \in \mathbb{R}^{B \times V}$$
2. **一阶低秩 Markov 修正**（串行执行 $k = 0 \dots B-1$）：
   $$\mathbf{e}_k = \mathbf{W}_1[\tilde{x}_{k-1}] \in \mathbb{R}^r, \qquad \mathbf{z}_k = \mathbf{z}^{\text{base}}_k + \mathbf{W}_2 \mathbf{e}_k \in \mathbb{R}^V, \qquad \tilde{x}_k \sim \mathrm{Sample}(\mathbf{z}_k, T)$$
3. **条件接受率预测与前缀存活估计**：
   $$\hat{c}_k = \sigma\!\left(\frac{\operatorname{clamp}\bigl([\mathbf{h}_k \,\|\, \mathbf{e}_k] \cdot \mathbf{w}_{\text{conf}},\, -60,\, 60\bigr)}{T_{\text{conf},k}}\right) \in (0, 1), \qquad \hat{S}_k = \prod_{j=0}^{k} \hat{c}_j$$
   其中 `DeepSpec` 的 `confidence_loss` 采用带 logits 的二元交叉熵（监督目标 $\alpha_k = 1 - \frac{1}{2}\|p_k - q_k\|_1$ 已 `detach()`）：
   $$\mathcal{L}_{\text{conf}} = \mathrm{BCEWithLogits}\bigl(\ell^{\text{conf}}_k,\; \operatorname{sg}[\alpha_k]\bigr)$$
   总训练损失（含指数位置衰减权重 $w_k = e^{-k/\gamma}$，`dspark_qwen3_4b.py` 默认 $\gamma = 4.0$）：
   $$\mathcal{L} = \alpha_{\text{ce}}\,\mathcal{L}_{\text{ce}} + \alpha_{\text{l1}}\,\mathcal{L}_{\text{l1}} + \alpha_{\text{conf}}\,\mathcal{L}_{\text{conf}} \quad (\text{DeepSpec 默认 } 0.1 / 0.9 / 1.0)$$

### 4.4 在线吞吐最大化调度目标 `[A]`

在 `MTPVarlen::schedule`（[`mtp_varlen.hpp:241-279`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L241-L279)）中，记当前活跃请求数为 $N$，候选 CUDA Graph 档位集合为 $\{(G_i, t^{\text{base}}_i)\}$，将全部 $N \times B$ 个草稿位置的前缀存活率按降序排列为 $s_{(1)} \ge s_{(2)} \ge \dots \ge s_{(NB)}$。对每个可行档位 $G_i \ge N$，令 $q_i = \min(G_i, N + NB)$、对应实际落入的档位为 $G_{g(i)}$，选择最大化期望系统吞吐的档位 $i^*$：

$$i^* = \arg\max_{i:\, G_i \ge N} \frac{N + \sum_{m=1}^{q_i - N} s_{(m)}}{t^{\text{base}}_{g(i)} + \max(0, \hat{\beta}_{\text{slope}}) \cdot G_{g(i)} + \hat{t}_{\text{sampler}}}$$

其中 $\hat{\beta}_{\text{slope}}$ 是 `ForwardRuntimeEstimator` 在线维护的残差斜率中位数，$\hat{t}_{\text{sampler}}$ 是 `SamplerRuntimeEstimator` 估计的采样耗时。

### 4.5 端到端张量维度演进表（以 V4.1-Flash 生产配置为例）`[A][C]`

设单卡当前活跃请求数为 $N$（batch），主干隐藏维 $D=5120$，`hc_mult=4`，目标层数 $L_t=3$（`[37, 38, 39]`），Draft 层数 $L_d=3$，块大小 $B=5$，SWA 窗口 $W=128$，低秩 $r=256$，词表 $V=129280$，每层 KV 头维度 $d_{\text{kv}}=512$，最大验证预算 $Q = \sum_{n=1}^N \text{seqlens\_q}_n \le 6N$。

| 阶段 | 张量 / 变量名 | 形状（Shape） | 数据类型 | 说明 |
| :--- | :--- | :--- | :---: | :--- |
| 主干特征捕获 | `hidden_states` (layer 37/38/39 输入) | `[Q, 4, 5120]` | `bf16` | 注意力输入（mHC 4 条流） |
| 特征归约拼接 | `dflash_input` | `[Q, 15360]` | `bf16` | `dflash_input_store` FP32 求 4 流均值后 strided 写入 3 段 |
| 特征投影 | `main_hiddens` (`main_x`) | `[Q, 5120]` | `bf16` | `projection(15360→5120) + RMSNorm` |
| 主模型 KV 写入 | `main_k` | `[Q, 3, 512]` | `bf16` → `fp8` | `main_kv_proj` 单次 GEMM 写 3 层 Draft SWA 槽位 |
| Draft 输入块 | `draft_init_tokens` | `[N, 5]` | `int32` | 列 `0` = `golden_token`，列 `1..4` = `128799` |
| Draft 隐状态 | `draft_hiddens`（3 层后经 HC 收拢） | `[5N, 5120]` | `bf16` | 等价 `[N, 5, 5120]`（`model.py` 保留 batch/seq 维） |
| Draft 注意力索引 | `dflash_kv_index` (DeepInfer) | `[5N, pad64(133)]` | `int32` | `128 + 5 = 133`，对齐至 64 倍数；`-1` 表示无效 |
| 基准 logits | `logits_next` | `[5N, 129280]` | `fp32` | 共享 `lm_head` 单次产出 5 个位置基准 logits |
| Markov 嵌入 | `w1` (`markov_embed`) | `[N, 256]` /步 | `bf16` | 5 微步串行查表 `prev_tid` |
| Markov 偏置累加 | `markov_w2(w1, out_acc=logits)` | `[N, 129280]` /步 | `fp32` | 低秩还原并原地累加至 `logits` |
| 置信度预测 | `confidence_rates` | `[N, 5]` | `fp32` | 融合算子 `confidence_head_fused` 直接输出 $\hat{c}_i$ |
| MTP 状态池 | `MTPInfoPool.logprobs` | `[(M_{\max}+1)\cdot 5, W_p]` | `fp32` | $W_p$ 为 `force_topk` 或 `129280`；槽位 `0` 保留作 padding |
| GPU 调度输入 | `prev_confidence_rates` | `[N_{\text{prev}}, 5]` | `fp32` | 通过 `remap`（`[N_{\text{pad}}]`）映射到本轮序列 |
| GPU 调度输出 | `seqlens_q`, `cu_seqlens_q` | `[N_{\text{pad}}]` | `int32` | 同时零同步写入 mapped host `seqlens_q_cpu` |
| 验证输入展开 | `dst.row_to_req`, `dst.is_verify` | `[Q]` | `int32` / `bool` | `Q` 为本轮选中的 CUDA Graph 验证总 Token 数 |
| 验证结果回传 | `predicted_accept_rates` | `[5]` | `fp32` (pinned) | 每位置平均前缀存活率，供 CPU 下一轮决策 |

---

## 5. 真实源码定位

以下所有链接均为固定 Commit SHA 的永久链接，且已逐一核对文件行号：

| 仓库 & Commit | 文件与符号 | 永久链接 | 核心职责 |
| :--- | :--- | :--- | :--- |
| `HF:DeepSeek-V4.1-Flash` | `config.json` DSpark 配置 | [`config.json#L145-L156`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L145-L156) | 全部 7 个核心 DSpark/MTP 超参数 |
| `HF:DeepSeek-V4.1-Flash` | `get_dspark_topk_idxs` / `DSparkAttention` | [`model.py#L1022-L1077`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1022-L1077) | SWA 环形缓存预填充 + 块内双向稀疏注意力索引 |
| `HF:DeepSeek-V4.1-Flash` | `DSparkMarkovHead` / `DSparkConfidenceHead` | [`model.py#L1080-L1100`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1080-L1100) | 低秩 Markov 头与 FP32 置信度头参考实现 |
| `HF:DeepSeek-V4.1-Flash` | `DSparkBlock` (`forward_embed` / `forward_head`) | [`model.py#L1103-L1159`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1103-L1159) | 噪声 Token 填充、5 步 Markov 循环采样与置信度输出 |
| `HF:DeepSeek-V4.1-Flash` | `Transformer.forward` / `forward_spec` | [`model.py#L1267-L1285`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1267-L1285) | 主干目标层 `[37,38,39]` 特征抓取与 Drafter 调用入口 |
| `DeepSpec` | `VanillaMarkov` / `GatedMarkovHead` / `RNNHead` | [`markov_head.py#L8-L311`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/markov_head.py#L8-L311) | 三种 Markov 头变体及工厂函数 |
| `DeepSpec` | `create_dspark_attention_mask` / `create_noise_embed` | [`common.py#L78-L106`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/common.py#L78-L106) | 训练期 FlexAttention 块掩码与噪声嵌入构造 |
| `DeepSpec` | `_compute_accept_rate_3d` / `compute_dspark_loss` | [`loss.py#L60-L329`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/loss.py#L60-L329) | TV 接受率目标、CE+L1+BCE 联合损失与指标 |
| `DeepSpec` | `build_dspark_proposal` / `verify_draft_tokens` | [`draft_ops.py#L82-L153`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/dspark/draft_ops.py#L82-L153) | 评估期草稿提议构造与阈值截断 |
| `DeepSpec` | `verify_draft_tokens` / `sample_residual` | [`base_evaluator.py#L186-L304`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/base_evaluator.py#L186-L304) | 无损拒绝采样与残差重采样参考实现 |
| `DeepSpec` | `config/{dspark,dflash,eagle3}/*_qwen3_4b.py` | [`dspark_qwen3_4b.py`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/dspark/dspark_qwen3_4b.py#L1-L35) | DSpark vs DFlash vs EAGLE-3 官方对照配置 |
| `DeepInfer` | `SamplerRuntimeEstimator` / `ForwardRuntimeEstimator` / `MTPVarlen` | [`mtp_varlen.hpp#L24-L343`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L24-L343) | C++ 吞吐优化变长 MTP 调度器与 DP 同步 |
| `DeepInfer` | `compute_seqlens_q_by_confidence_rates` | [`schedule_mtp_varlen.py#L12-L115`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py#L12-L115) | GPU 变长预算分配接口与 PyTorch 参考 |
| `DeepInfer` | `compute_seqlens_q_by_confidence_rates_tl` | [`cuda/schedule_mtp_varlen.py#L15-L110`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py#L15-L110) | TileLang CUDA kernel（cumprod + 并行排名 + prefix sum） |
| `DeepInfer` | `prepare_verification_input` | [`prepare_verification_input.py#L34-L98`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/prepare_verification_input.py#L34-L98) | 单次 launch 展开采样参数、构造 `is_verify` 与 `so_mask` |
| `DeepInfer` | `DFlash` / `ConfidenceHead` | [`mtp/dflash.py#L50-L411`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L50-L411) | 生产级 DSpark 运行时核心实现 |
| `DeepInfer` | `confidence_head_fused` / `dflash_input_store` | [`tilelang_ops/dflash.py#L10-L184`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/dflash.py#L10-L184) | 融合置信度头与 4 流 HC 均值归约写入 |
| `DeepInfer` | `confidence_head_fused_tl` / `dflash_input_store_tl` | [`cuda/dflash.py#L13-L120`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/dflash.py#L13-L120) | TileLang FP32 累加与 IEEE `expf`/倒数实现 |
| `DeepInfer` | `MTPInfoPool` / `store_mtp_info` | [`mtp_info_pool.py#L15-L90`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/mtp_info_pool.py#L15-L90) | 稳定槽位池与 `stop_token` 置信度清零 |
| `DeepInfer` | `TargetSampling` / `get_accept_result` | [`target_sampling.py#L470-L608`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/target_sampling.py#L470-L608) | 目标验证采样、前缀接受掩码与置信度回传 |
| `DeepInfer` | `DFlashMetadataMixin` / `DFlashCudaGraphRunner` | [`input_metadata/dflash.py#L36-L82`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/input_metadata/dflash.py#L36-L82) | 固定步长 Metadata 构造与 DSpark CUDA Graph 捕获/回放 |

---

## 6. 逐行中文源码注释与深度解剖

### 6.1 HF 参考实现：`DSparkAttention`、`DSparkMarkovHead` 与 `DSparkBlock` `[A]`

源码：[`HF:DeepSeek-V4.1-Flash/inference/model.py#L1022-L1159`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1022-L1159)。

```python
@lru_cache(1)
def get_dspark_topk_idxs(window_size: int, bsz: int, block_size: int, start_pos: int):
    assert start_pos > 0
    # 构造每个草稿 Token 可见的 KV 索引列表：
    # [0 .. min(window_size, start_pos+1)-1] 为历史环形 SWA main_kv 缓存，
    # [window_size .. window_size + block_size - 1] 为当前草稿块内全部 5 个位置的 KV（非因果双向注意力）。
    matrix = torch.cat(
        [
            torch.arange(min(window_size, start_pos + 1)),
            window_size + torch.arange(block_size),
        ]
    )
    # 广播到 [bsz, block_size, n_visible]：块内 5 个 query 共享完全相同的可见集合！
    return matrix.int().view(1, 1, -1).expand(bsz, block_size, -1).contiguous()


class DSparkAttention(Attention):
    def forward(self, x: torch.Tensor, start_pos: int, main_x: torch.Tensor):
        assert self.compress_ratio == 0  # DSpark 3 层全部为纯 SWA，无全局压缩 KV
        bsz, seqlen, _ = main_x.size()
        win = self.window_size
        rd = self.rope_head_dim

        # 1) 投影并量化主干特征对应的 KV latent（含 RoPE 与 FP8 动态量化）
        main_freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]
        main_kv = self.kv_norm(self.wkv(main_x))
        apply_rotary_emb(main_kv[..., -rd:], main_freqs_cis)
        act_quant(main_kv, fp8_block_size, scale_fmt, scale_dtype, True)

        if start_pos == 0:
            # Prefill 阶段只负责把 prompt 末尾最多 win=128 个 main_kv 播种到环形缓存中，直接返回 x
            if seqlen <= win:
                self.window_kv_cache[:bsz, :seqlen] = main_kv
            else:
                cutoff = seqlen % win
                self.window_kv_cache[:bsz, cutoff:win], self.window_kv_cache[:bsz, :cutoff] = main_kv[:, -win:].split(
                    [win - cutoff, cutoff], dim=1
                )
            return x

        # 2) Decode 起草阶段：x 为 [bsz, block_size=5, dim]，RoPE 位置从 start_pos+seqlen 起连续递增 5 位
        bsz, block_size, _ = x.size()
        freqs_cis = self.freqs_cis[start_pos + seqlen : start_pos + seqlen + block_size]

        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
        apply_rotary_emb(q[..., -rd:], freqs_cis)
        kv = self.kv_norm(self.wkv(x))
        apply_rotary_emb(kv[..., -rd:], freqs_cis)
        act_quant(kv, fp8_block_size, scale_fmt, scale_dtype, True)

        # 3) 将本轮新确认的 main_kv 写入环形槽位 start_pos % win；草稿 kv 仅临时 cat 在末尾不落盘！
        topk_idxs = get_dspark_topk_idxs(win, bsz, block_size, start_pos)
        self.window_kv_cache[:bsz, start_pos % win] = main_kv.squeeze(1)
        kv = torch.cat([self.window_kv_cache[:bsz], kv], dim=1)
        o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
        apply_rotary_emb(o[..., -rd:], freqs_cis, True)

        # 4) 分组 LoRA 输出投影（o_groups=8, o_lora_rank=1024），与主干注意力算子完全一致
        o = o.view(bsz, block_size, self.n_local_groups, -1)
        act_quant(o, fp8_block_size, scale_fmt, scale_dtype, True)
        wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
        x = self.wo_b(o.flatten(2))
        return x


class DSparkMarkovHead(nn.Module):
    def __init__(self, vocab_size: int, dspark_markov_rank: int):
        super().__init__()
        self.embed = ParallelEmbedding(vocab_size, dspark_markov_rank)  # W1: [V, 256]
        self.head = ParallelHead(vocab_size, dspark_markov_rank)        # W2: [256, V]

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embed = self.embed(token_ids)
        logits = self.head(embed, full_logits=True)
        return logits, embed  # 同时返回偏置 logits 和供 ConfidenceHead 使用的 256 维嵌入


class DSparkConfidenceHead(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        # checkpoint 为 bf16，此处载入为 fp32 以直接输出高精度置信度 logit（未做 sigmoid）
        self.proj = Linear(input_dim, 1, dtype=torch.float32)

    def forward(self, hidden: torch.Tensor, markov_embed: torch.Tensor):
        hidden = torch.cat([hidden, markov_embed], dim=-1)  # [B, 5, 5120 + 256]
        return self.proj(hidden.float()).squeeze(-1)        # [B, 5]
```

再看 `DSparkBlock.forward_embed` 与 `forward_head` 以及 `Transformer.forward` 中的关键钩子（[`model.py#L1131-L1159, L1267-L1285`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1131-L1159)）：

```python
    def forward_embed(self, main_hidden: torch.Tensor, input_ids: torch.Tensor):
        assert self.embed is not None
        main_x = self.main_norm(self.main_proj(main_hidden))  # [B, S, 15360] -> [B, S, 5120]
        # 构造 [B, block_size=5]：全部预填 noise_token_id=128799，仅槽位 0 填锚点 token
        draft_input_ids = input_ids.new_full([input_ids.size(0), self.block_size], self.noise_token_id)
        draft_input_ids[:, 0] = input_ids
        x = self.embed(draft_input_ids)
        # 扩展为 mHC 的 hc_mult=4 份副本
        x = x.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        return x, main_x

    def forward_head(
        self, x: torch.Tensor, pre_mix: torch.Tensor, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.head is not None
        x = self.hc_pre(x, pre_mix)                    # 折叠 4 条 mHC 流 -> [B, 5, 5120]
        logits = self.head(self.norm(x), full_logits=True)  # 一次性算出 5 个位置的基准 logits [B, 5, V]
        output_ids = input_ids.new_empty(input_ids.size(0), self.block_size + 1)
        output_ids[:, 0] = input_ids                   # 槽位 0 是已知锚点，供 i=0 查 Markov 嵌入
        markov_embeds = []
        for i in range(self.block_size):               # 轻量串行 5 微步：补齐相邻 Token 一阶依赖
            logits_bias, markov_embed = self.markov_head(output_ids[:, i])
            logits[:, i].add_(logits_bias)             # 原地叠加 Markov 偏置
            markov_embeds.append(markov_embed)
            output_ids[:, i + 1] = sample(logits[:, i], self.temperature)  # Gumbel-max 采样
        markov_embed = torch.stack(markov_embeds, dim=1)  # [B, 5, 256]
        confidence = self.confidence_head(x, markov_embed)  # [B, 5] 原始 logit
        return output_ids, logits, confidence
```

**深度解剖要点**：
- `Transformer.forward`（`#L1268-L1269`）在遍历 `self.layers` 时，**在调用 `layer(...)` 之前**执行 `if i in self.target_layer_ids: main_hiddens.append(h.mean(dim=2))`。因此第 `39` 层贡献的是**进入第 39 层 Attention 前**（即第 38 层 FFN 之后、经 mHC 残差混合）的 4 流均值，而非最终 `self.norm(h)` 的归一化输出！
- `DSparkBlock` 仅在 `stage_id == 0` 实例化 `main_proj`/`main_norm`，仅在 `stage_id == n_mtp_layers - 1`（即第 3 层）实例化 `norm`、`markov_head`、`confidence_head`（`#L1114-L1121`），三层共享主干 `embed` 与 `head`（`#L1215-L1216`）。

### 6.2 DeepSpec 算法实现：FlexAttention 掩码与 TV 接受率损失 `[A]`

在训练阶段（[`DeepSpec/deepspec/modeling/dspark/common.py#L78-L106`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/common.py#L78-L106)），为了在一条长序列上一次并行训练 `num_anchors=512` 个草稿块，DSpark 使用 PyTorch `flex_attention.create_block_mask` 构造精确的块隔离掩码：

```python
def create_dspark_attention_mask(
    *, anchor_positions: torch.Tensor, block_keep_mask: torch.Tensor,
    seq_len: int, block_size: int, device: torch.device,
):
    def dspark_mask_mod(b, h, q_idx, kv_idx):
        del h
        q_block_id = q_idx // block_size
        anchor_pos = anchor_positions[b, q_block_id]
        is_context = kv_idx < seq_len
        # 规则 1：每个草稿块只能看到严格早于其锚点位置的主干上下文（严防标签泄露）
        mask_context = is_context & (kv_idx < anchor_pos)
        is_draft = kv_idx >= seq_len
        kv_block_id = (kv_idx - seq_len) // block_size
        # 规则 2：草稿块内部双向全连接（q_block_id == kv_block_id），不同锚点块间严格隔离
        mask_draft = is_draft & (q_block_id == kv_block_id)
        is_valid_block = block_keep_mask[b, q_block_id]
        return (mask_context | mask_draft) & is_valid_block
```

再看置信度头的真值构造与损失（[`DeepSpec/deepspec/modeling/dspark/loss.py#L60-L70, L156-L163`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/loss.py#L60-L70)）：

```python
def _compute_accept_rate_3d(*, outputs: DSparkForwardOutput, aligned_target_logits):
    if aligned_target_logits is None:
        return None
    draft_probs = torch.softmax(outputs.draft_logits.float(), dim=-1)
    target_probs = torch.softmax(aligned_target_logits.float(), dim=-1)
    # 严格对应 1 - TV(p, q) = sum min(p, q)，即理论最优单步条件接受率 alpha_k
    accept_rate_3d = 1.0 - 0.5 * (draft_probs - target_probs).abs().sum(dim=-1)
    return accept_rate_3d.clamp_(0.0, 1.0)
```
训练时直接用 `F.binary_cross_entropy_with_logits(outputs.confidence_pred.float(), accept_rate_3d.detach())` 拟合软标签 $\alpha_k$，并额外监控 `confidence_abs_error`、`confidence_bias` 与**最关键的 `confidence_cumprod_bias`**（前缀乘积偏差，`#L172-L181`），确保预测的 $\hat{S}_k$ 校准良好（不系统性偏高或偏低）。

### 6.3 DeepInfer 生产实现：`DFlash`（DSpark）与融合置信度头 `[A]`

源码：[`DeepInfer/deepinfer/model_executor/models/mtp/dflash.py#L126-L133, L207-L238, L311-L354`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L126-L133)。

```python
        # 工程优化：将 3 层 Draft 的 Wkv.A 权重拷贝拼接为一个连续矩阵 [5120, 3*512]，
        # 使得主模型末尾 update_main_cache 只需 1 次 GEMM 即可生成全部 3 层的 main_k！
        main_kv_weights = [_clone_linear_weight(module.block.self_attn.Wkv.A.weight) for module in modules]
        self.main_kv_proj = ReplicatedLinear(
            cfg.hidden_size,
            self.MTP_num_layers * self.qk_head_dim,
            weight=merge_linear_weights(main_kv_weights),
        )
```

再看 `sample_drafts` 的生产级微步循环（`#L311-L354`）：

```python
        for step_i in range(self.max_MTP_value):
            # 切片取所有请求的第 step_i 个草稿位 logits（步长为 max_MTP_value=5）
            logits = logits_next[step_i :: self.max_MTP_value]
            if self.enable_markov:
                w1 = self.markov_w1(draft_token_ids)             # VocabParallelEmbedding 查表 [N, 256]
                logits = self.markov_w2(w1, out_acc=logits)      # 原地累加到 FP32 logits，免一次张量分配
            else:
                w1 = None
            if confidence_rates is not None:
                # 融合算子：同时读 strided hidden 与连续 w1，FP32 点积 + clamp(-60,60) + sigmoid
                self.confidence_head(
                    hidden_states_before_norm[step_i :: self.max_MTP_value],
                    w1,
                    out=confidence_rates[:, step_i],             # 直接 strided 写入预分配输出缓冲区
                    step_i=step_i,
                )
            token_index = None
            if self.force_topk:
                # 可选 top-k 压缩 MTPInfoPool 显存（从 V=129280 降至 force_topk 如 1024）
                logits, token_index = topk(
                    logits, self.force_topk, sorted=False, indices_type=torch.int32,
                    output_idx=next_n_token_logprobs_index[:, step_i],
                )
            # 融合采样：通过 (last_valid_offset, sample_position_delta=step_i+1) 独立编码 RNG 位置，
            # 避免跨轮回滚后重生成同一绝对位置时错误复用同一个随机数！
            _, draft_token_ids, _, _ = fused_sample(
                logits, sampling_input.kernel_inputs,
                eos_token_id=self.eos_token_id,
                logprobs_out=next_n_token_logprobs[:, step_i],
                candidate_token_ids_out=prediction.token_ids[:, step_i],
                token_index=token_index,
                sample_position_offsets=driver_input.last_valid_offset,
                sample_position_delta=step_i + 1,
                tag="mtp",
            )
        # 单 kernel 同时写入 GPU MTPInfoPool 与 Mapped Host Memory（CPU 零拷贝/零显式 D2H cudaMemcpy）
        self.mtp_info_pool.store(
            sampling_input.mtp_info_write_slots, prediction,
            next_n_token_logprobs, next_n_token_logprobs_index,
            host_output=host_out, emitted_stop_token=driver_input.emitted_stop_token,
        )
```

> **精妙细节——`sample_position_delta` 与 `DRAFT_POS_HASH_MUL`**：`fused_sample` 和 `prepare_verification_input`（[`prepare_verification_input.py:76`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/prepare_verification_input.py#L76)）约定 `sample_position = base_pos + local_step * DRAFT_POS_HASH_MUL`，既保证 Draft 与 Verify 在同一草稿位置对齐，又杜绝被拒后下一轮重算该绝对位置时的 RNG 相关性伪影。同时 [`mtp/dflash.py:113-114`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L113-L114) 校验 `runtime_max_model_len <= DRAFT_POS_HASH_MUL` 以防哈希溢出。

### 6.4 变长 MTP 双层调度：`mtp_varlen.hpp` 与 `cuda/schedule_mtp_varlen.py` `[A]`

#### CPU 侧吞吐曲线决策（[`csrc/engine/mtp_varlen.hpp#L240-L333`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L240-L333)）

```cpp
// local_max_q = 每个请求 1 个保底 golden token + 全部可提交的草稿 token
const int local_max_q = num_seqs + static_cast<int>(acc_queue_for_bsz.size());
std::vector<double> expected(_decode_perf_curve.size(), 0.0),
                    times(_decode_perf_curve.size(), std::numeric_limits<float>::max());
float cur_expected = static_cast<float>(num_seqs);
int local_q = num_seqs;
size_t graph_idx = 0;
for (size_t i = 0; i < _decode_perf_curve.size(); ++i) {
    const int target_q = _decode_perf_curve[i].first;
    if (target_q < num_seqs) continue;  // 连每请求 1 个保底 token 都放不下的档位跳过
    const int capped_q = std::min(target_q, local_max_q);
    while (local_q < capped_q) {
        // 贪心累加按 N-2 轮接受率降序排列的前缀期望收益
        cur_expected += acc_queue_for_bsz[local_q - num_seqs].first;
        ++local_q;
    }
    // 真实命中的 CUDA Graph 档位取决于 capped 后的 local_q（避免高估耗时）
    while (local_q > _decode_perf_curve[graph_idx].first) ++graph_idx;
    const auto &[graph_size, baseline_ms] = _decode_perf_curve[graph_idx];
    expected[i] = cur_expected;
    // 在线修正耗时 = 离线基线 + 非负上下文斜率 * graph_size + 采样耗时估计
    times[i] = baseline_ms + slope_ms * graph_size + sampler_ms;
}
// 选出 expected[i] / times[i] 最大的档位，并按 _dp_sync_algorithm (disable/simple/complex) 跨 DP 同步
```

#### GPU 侧 TileLang 融合排名内核（[`cuda/schedule_mtp_varlen.py#L31-L108`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py#L31-L108)）

```python
# Phase 1：每个 block 负责一条序列，融合 remap 散射 + 前缀存活概率 cumprod
with T.Kernel(n_seq, threads=128) as pid:
    acc = T.alloc_var(T.float32); acc = 1.0
    T.pdl_sync()
    prev_idx = remap[pid]
    if prev_idx == -1:  # 新插入/未配对请求置信度记 0，防止抢占热请求的预算
        acc = 0.0
    for j in T.serial(nextn):
        if prev_idx != -1:
            acc = acc * prev_confidence_rates[prev_idx, j]  # S_j = prod_{m<=j} c_m
        cum_rates[pid, j] = acc

# Phase 2：免全局排序！每条序列并排比较所有 n_seq * nextn 个候选，精确统计自身名次
with T.Kernel(n_seq, threads=128) as pid:
    my_rates = T.alloc_local((nextn,), T.float32)
    T.pdl_sync()
    for j in T.serial(nextn): my_rates[j] = cum_rates[pid, j]
    rank_reducer = T.alloc_reducer((nextn,), T.int32, replication="all")
    T.fill(rank_reducer, 0)
    for other_idx in T.Parallel(n_seq * nextn):
        other_rate = cum_rates[other_idx // nextn, other_idx % nextn]
        for j in T.serial(nextn):
            my_flat_idx = pid * nextn + j
            beats = 0
            # 概率高者胜；相同时扁平下标小者胜（保证与 CPU stable sort 严格确定性一致）
            if other_rate > my_rates[j]: beats = 1
            if other_rate == my_rates[j] and other_idx < my_flat_idx: beats = 1
            rank_reducer[j] += beats
    T.finalize_reducer(rank_reducer)
    extra_budget = total_q - n_seq
    num_tokens = 0
    for j in T.serial(nextn):
        if rank_reducer[j] < extra_budget: num_tokens = num_tokens + 1
    seqlens_q[pid] = 1 + num_tokens  # 1 个保底 golden token + 赢得预算的草稿 token 数

# Phase 3：单 CTA 分段扫描计算 cu_seqlens_q，同时通过 Mapped Host Memory 写回 seqlens_q_cpu
with T.Kernel(1, threads=256):
    vals = T.alloc_shared((256,), T.int32)
    running = T.alloc_var(T.int32, 0)
    T.pdl_sync()
    for chunk in T.serial(T.ceildiv(num_seqs_with_padding, 256)):
        for j in T.Parallel(256):
            idx = chunk * 256 + j
            vals[j] = seqlens_q[idx] if idx < num_seqs_with_padding else 0
            if idx < num_seqs_with_padding: seqlens_q_cpu[idx] = vals[j]  # 零显式 D2H 拷贝
        T.sync_threads(); T.cumsum(vals, dim=0); T.sync_threads()
        for j in T.Parallel(256):
            idx = chunk * 256 + j
            if idx < num_seqs_with_padding: cu_seqlens_q[idx] = running + vals[j]
        running = running + vals[255]
        T.sync_threads()
```

**工程亮点**：
- **T.pdl_sync()**：利用 Hopper/Blackwell SM100 的 **Programmatic Dependent Launch (PDL)** 原语重叠前序 Kernel 尾声与本 Kernel 序幕。
- **免排序精确 Top-K**：由于 `nextn=5` 极小且 `n_seq` 通常在数十到数百量级，并行比较计数 `rank_reducer` 比调用 CUB RadixSort 更轻量、无额外 workspace，且严格复现 `stable sort` 语义。
- **Ascend 950DT 片上 UB 约束**：同一算子在昇腾平台还加了 `assert n_seq * nextn * 4 <= 32 * 1024`（[`schedule_mtp_varlen.py:38-39`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py#L38-L39)），确保 `rates_ub` 不超出 32KB Unified Buffer。

### 6.5 验证输入展开与接受掩码：`prepare_verification_input.py` 与 `sampler.py` `[A]`

[`prepare_verification_input`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/prepare_verification_input.py#L62-L98) 在单个 Kernel 内将 `[req_cnt]` 维度的请求采样参数（`temperature`、`top_p`、`top_k`、`seq_seed`、`sample_positions`）按变长 `seqlens_q` 展开为 `[total_q]`，并标记 `is_verify = (local_step != seqlens_q[req] - 1)`（**每个请求的最后一行是 fresh/bonus 行，不做拒绝检验**）。

随后在 [`target_sampling.py:528-540`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/target_sampling.py#L528-L540) 调用的 [`get_accept_result_ref`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/sampler.py#L138-L171) 完成前缀连续接受判定与下一轮置信度统计回写：

```python
    blocked = ~(is_verify & accept)  # 只要被拒或到达 fresh 行，即触发截断标记
    prefix = torch.cat([blocked.new_zeros(1, dtype=torch.int32), blocked.cumsum(0, dtype=torch.int32)])
    # 通过比较前缀 blocked 计数，无需循环即可判定某行是否仍位于该请求的首个拒绝点之前（alive）
    alive = prefix[:-1] == prefix[ftp[row_to_req.long()].long()]
    effective_accept = alive & is_verify & accept  # 真正生效的已接受草稿掩码
    is_final = alive & blocked                     # 每条请求恰好有一行：首个被拒草稿（放残差重采样 token）或 fresh 行
    if confidence is not None:
        # 计算各草稿位置上的平均前缀存活率（cumprod），写入 pinned CPU buffer 供调度器使用
        rates = confidence.new_ones((ftp.numel(), num_steps))
        rates[requests, positions] = confidence[is_verify]
        prefix_rates = rates.cumprod(dim=1)[requests, positions]
        predicted_sum = confidence.new_zeros(num_steps).scatter_add_(0, positions, prefix_rates)
        predicted_accept_rates = predicted_sum / positions.bincount(minlength=num_steps).clamp_min(1)
```

---

## 7. 执行流程与内存布局

### 7.1 单轮 Decode 完整执行时序与双 CUDA Graph 协作 `[A]`

DeepInfer 将一轮带 DSpark 的 Decode 拆解为两个紧耦合的 CUDA Graph 阶段（与 CPU 调度异步重叠）：

1. **主模型 forward（含 `update_main_cache`）**：
   - 在 Layer `37, 38, 39` 的注意力前调用 `dflash_input_store` 填满 `dflash_input`（`[Q, 15360]`）。若处于 YOCO compact Prefill 截断模式且目标层全在 consumer 半区（`37,38,39 >= 20`），`dflash_input` 会自动切换到 compact 行数以与 hidden 严格对齐 `[A]`（[`deepseek.py:227-233`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L227-L233)）。
   - 主模型末尾调用 `dflash.update_main_cache`，一次 `main_kv_proj` 将全部 `Q` 个 Token 的 3 层 `main_k` 写入 `nextn_kv_caches` 的 SWA 槽位。**此时接受结果尚未产生，直接全写**——被拒草稿占用的槽位会在下一轮起草读取之前被新 Token 的 `main_k` 自然覆盖！
2. **目标验证与采样 Graph（`TargetSampling`）**：
   - `prepare_verification_input` 展开 `[req_cnt] → [Q]` 元数据；
   - `forward_logits` 计算 `lm_head` + 可选结构化输出 bitmask；
   - `fused_sample` 按 `is_verify` 并行完成拒绝/残差采样；
   - `get_accept_result` 产出 `last_valid_offset`（每请求接受草稿数）、`sampled_token_ids_gpu`（含新 `golden_token`）、`emitted_stop_token` 与 `predicted_accept_rates`（直写 pinned CPU）。
3. **DSpark 起草 Graph（`DFlashCudaGraphRunner`）** `[A]`（[`dflash_cuda_graph_runner.py#L32-L99`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/dflash_cuda_graph_runner.py#L32-L99)）：
   - 按 `req_cnt` 选择向上对齐的 CUDA Graph 档位（`bisect_left`），将 `decode_input` 拷贝进固定缓冲；
   - 在 Context Parallel（CP > 1）模式下，仅 driver rank 拥有完整采样结果，通过 `cp_broadcast_multi_tensor([last_valid_offset, golden_tokens])` 广播给 follower ranks `[A]`（[`mtp/dflash.py:364-370`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L364-L370)）；
   - `build_dflash_input` 构造固定步长（`5 * req_cnt`）的 `dflash_kv_index`；
   - 跑 3 层 `DFlashDecoderLayer` → driver rank 执行 `sample_drafts`（5 微步 Markov + 置信度头 + 采样 + `store_mtp_info` 落池并同步可见到 Mapped Host Memory）。

### 7.2 显存布局与 SWA 回溯边界 `[A][B][C]`

| 内存对象 | 布局与公式 | 量级估算（`max_num_seqs=256`, `nextn=5`, `W=128`） | 关键优化 |
| :--- | :--- | :--- | :--- |
| **3 层 DSpark 权重**（不含共享 `embed`/`lm_head`） | `main_proj` + 3×(Attn+128专家+1共享专家) + Markov(66.19M) + Conf(5376) | 总计 **~14.22B**，单 Draft Token 激活 **~0.95B** `[C]` | 仅主干总参 552B 的 2.6%、Decode 激活 16B 的 5.9%（单 Token） |
| **3 层 DSpark SWA KV Cache** | 每请求 `3 × 128 × 512` 元素 | `bf16`: **384 KB/req**；`fp8`（不含 scale）: **192 KB/req** `[C]` | 与主干 SWA 同布局（强制 `assert window_size` 一致，`dflash.py:154`） |
| **`MTPInfoPool.logprobs`** | `(max_num_seqs + 1) × nextn × prob_width × 4 B` | 全词表：`1285 × 129280 × 4B` = **633.7 MB**；`force_topk=1024`（含 int32 索引）：**10.0 MB** `[C]` | `slot 0` 永久保留为 padding，写入时跳过 `write_slots == 0` |
| **KV 前缀缓存回溯边界** | `max_hit = L - (128 + 6) = L - 134` | `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140` `[A]` | 确保 Prefill 截断后仍覆盖 SWA 窗口 `128` + 最大推测回溯步数 `[B]`（[`inference_deployment_qa.md:245`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L245)） |

#### 图 A：`MTPInfoPool` 槽位布局与 `force_topk=1024` vs 全词表显存对比（`max_num_seqs=256, nextn=5`）`[A][C]`

```text
MTPInfoPool 槽位表：num_rows = (max_num_seqs + 1) × nextn = (256 + 1) × 5 = 1,285 rows
────────────────────────────────────────────────────────────────────────────────────────────
行索引 (Row)   调度槽位 (Slot)   token_ids [int32]   confidence [fp32]   写入与保护规则
┌────────────┬─────────────────┬───────────────────┬───────────────────┬───────────────────┐
│   0 .. 4   │ Slot 0 (DUMMY)  │ [129279] × 5      │ [1.0] × 5         │ 永久保留 Padding  │
│            │ (未就绪请求指向) │ pad=vocab_size-1  │ (初始化后禁写)     │ write_slots==0跳过│
├────────────┼─────────────────┼───────────────────┼───────────────────┼───────────────────┤
│   5 .. 9   │ Slot 1 (req #a) │ [d0,d1,d2,d3,d4]  │ [c0,c1,c2,c3,c4]  │ store_mtp_info    │
│  10 .. 14  │ Slot 2 (req #b) │ [d0,d1,d2,d3,d4]  │ [0, 0, 0, 0, 0]   │ 若 stop_token 命中│
│    ...     │      ...        │       ...         │       ...         │ 置信度行强制清零  │
│ 1280..1284 │ Slot 256        │ [d0,d1,d2,d3,d4]  │ [c0,c1,c2,c3,c4]  │ (emitted_stop=T)  │
└────────────┴─────────────────┴───────────────────┴───────────────────┴───────────────────┘
伴随元数据小表：token_ids = 1285 × 4 B = 5,140 B (5.0 KB)；confidence = 1285 × 4 B = 5,140 B (5.0 KB)

主载荷 logprobs 字节级对比（每行宽度 prob_width = force_topk or vocab_size）
────────────────────────────────────────────────────────────────────────────────────────────
[模式 1] 全词表 FP32 (force_topk = 0, vocab_size = 129,280)
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ logprobs: [1285, 129280] × fp32 (4 B) = 517,120 B/row = 664,499,200 B  (633.72 MiB)      │
│   Slot 0 填充: logprobs[0:5, :] = -inf, logprobs[0:5, 129279] = 0.0  (无 index 张量)     │
└──────────────────────────────────────────────────────────────────────────────────────────┘
                                         ▼ 压缩比 63.1×（HBM 读写带宽同幅骤降）
[模式 2] 紧凑 Top-K (force_topk = 1024, DEEPINFER_SAMPLER_FORCE_TOPK=1024)
┌──────────────────────────────────────────────┬───────────────────────────────────────────┐
│ logprobs (val): [1285, 1024] × fp32 (4 B)    │ logprobs_index (idx): [1285, 1024] × i32  │
│   4,096 B/row = 5,263,360 B (5.02 MiB)       │   4,096 B/row = 5,263,360 B (5.02 MiB)    │
│   Slot 0: [0.0, -inf, ..., -inf]             │   Slot 0: [129279, 1, 2, ..., 1023]       │
└──────────────────────────────────────────────┴───────────────────────────────────────────┘
合计 (val + idx) = 8,192 B/row = 10,526,720 B  (10.04 MiB ≈ 10.0 MB；截断尾质量用 draft_outside_mass 补偿)
```

#### 图 B：半自回归验证窗口与 `target_layer_ids=[37, 38, 39]` 特征拼接缓冲布局 `[A][C]`

```text
(1) 半自回归起草块 vs 变长验证窗口（dspark_block_size = 5, max seqlens_q = 6）
────────────────────────────────────────────────────────────────────────────────────────────
Draft 起草输入块 [req, 5] (3 层纯 SWA 并行前向 1 次；块内 5 token 非因果双向注意力)
┌──────────┬──────────┬──────────┬──────────┬──────────┐   SWA 历史 KV (dflash_kv_index)
│  slot 0  │  slot 1  │  slot 2  │  slot 3  │  slot 4  │   ┌──────────────────┬────────────┐
│  x_t     │  128799  │  128799  │  128799  │  128799  │◄──│ 环形 main_kv(128)│ block (5)  │
│ (anchor) │ (noise)  │ (noise)  │ (noise)  │ (noise)  │   └──────────────────┴────────────┘
└────┬─────┴────┬─────┴────┬─────┴────┬─────┴────┬─────┘    长度 = 133 → pad64 = 192 int32
     ▼ step 0   ▼ step 1   ▼ step 2   ▼ step 3   ▼ step 4   (5 微步 Markov 头串行修偏 + 采样)
    d_1        d_2        d_3        d_4        d_5

目标模型单次验证窗口（以 seqlens_q = 5 为例：1 个保底 golden + 4 个赢得预算的草稿）
┌──────────┬──────────┬──────────┬──────────┬──────────┐
│ local 0  │ local 1  │ local 2  │ local 3  │ local 4  │  ◀─ 若全预算提交则为 [x_t,d_1,d_2,d_3,d_4,d_5]
│   x_t    │   d_1    │   d_2    │   d_3    │   d_4    │      (seqlens_q = 6; local 5 为 bonus 行)
├──────────┼──────────┼──────────┼──────────┼──────────┤
│ is_verify│   True   │   True   │   True   │  False   │  ◀─ 末行恒为 fresh/bonus 行，不做拒绝检验
│ 例:accept│   True   │  False   │  (跳过)  │  (跳过)  │
│ alive    │   True   │   True   │  False   │  False   │  ◀─ prefix 计数判定首个拒绝位
│ is_final │  False   │   True   │  False   │  False   │  ◀─ 提交 x_t, d_1 + local 2 残差重采样 token
└──────────┴──────────┴──────────┴──────────┴──────────┘

(2) dflash_input 特征拼接缓冲：[Q, 3 × 5120] BF16  (out_stride = 15,360 elems = 30,720 B/token)
────────────────────────────────────────────────────────────────────────────────────────────
 主干 Layer 37 Attn 输入      主干 Layer 38 Attn 输入      主干 Layer 39 Attn 输入
 [Q, hc_mult=4, 5120] bf16    [Q, hc_mult=4, 5120] bf16    [Q, hc_mult=4, 5120] bf16
           │                            │                            │
           ▼ dflash_input_store (FP32 顺序累加求 4 流均值 → 回写 bf16) ▼
┌────────────────────────────┬────────────────────────────┬────────────────────────────┐
│ Segment 0  (layer 37)      │ Segment 1  (layer 38)      │ Segment 2  (layer 39)      │
│ col:    0 ..  5,119        │ col: 5,120 .. 10,239       │ col: 10,240 .. 15,359      │
│ byte:   0 .. 10,239 B      │ byte: 10,240 .. 20,479 B   │ byte: 20,480 .. 30,719 B   │
│ (5,120 × 2 B = 10.0 KiB)   │ (5,120 × 2 B = 10.0 KiB)   │ (5,120 × 2 B = 10.0 KiB)   │
└────────────────────────────┴────────────────────────────┴────────────────────────────┘
  ──► 送入 main_proj (15360→5120) + RMSNorm → main_kv_proj (5120→3×512) 写 3 层 SWA main_kv
  注：out_stride=15360 满足 tilelang kernel 的 T.assume(out_stride % 4 == 0) 向量化对齐约束。
```

### 7.3 确定性采样与变长 MTP 的互斥约束 `[A]`

DeepInfer README（[`README.md:28`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L28)）明确指出：**开启确定性采样时必须关闭变长 MTP**：
```bash
DEEPINFER_BATCH_INVARIANT=1 DEEPINFER_ENABLE_MTP_VARLEN=0
```
原因很直观：变长 MTP 会根据同一 batch 内其他请求的置信度与系统动态负载（在线测得的 `slope_ms` 和 `sampler_ms`）改变当前请求的 `seqlens_q`，进而改变每轮验证时的计算批处理形状与浮点规约路径，破坏跨请求的严格可复现性。

---

## 8. 性能数据与瓶颈分析

### 8.1 公开数据与未披露边界 `[A][B][C][U]`

| 指标 | 数值 / 状态 | 证据等级与出处 |
| :--- | :---: | :--- |
| DSpark 总参数（不含共享 `embed`/`lm_head`/norm/gate/mHC） | **~14.22 B** | `[C]` 由 `config.json` 精确维度推导 |
| DSpark 单 Draft Token 激活参数（同上，含 1 次 `main_proj` 分摊前） | **~0.95 B**（含 `main_proj` 78.64M + Markov 66.19M + 3×Attn 379.85M + 3×4×MoE 424.67M） | `[C]` 由 `config.json` 精确维度推导 |
| 单块（`block_size=5`）并行 Draft 相对主干单步 Decode 理论计算量 | `main_proj` 跑 1 次 + 3 层×5 token + Markov 5 微步（~4.17B 激活算量级），约为主干单步 16B 激活的 **26%** | `[C]` 粗略参数乘加估算，未含注意力与通信差异 |
| Markov 低秩头压缩率（$r=256$ vs $V\times V$） | **66.19 M** vs 16.71 B（**252.5× 压缩**） | `[C]` 由 `config.json` 计算 |
| `DeepInfer` 单集群日吞吐（含 DSpark 等全栈优化） | **155 T tokens/day**（SM100 离峰营收 \$47.5/卡·时，950DT \$17.6/卡·时） | `[A]`/`[B]` [`inference_deployment_qa.md:17`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L17) |
| **V4.1-Flash DSpark 在标准数据集上的实测平均接受长度 $\tau$、各位置接受率 $\alpha_1\dots\alpha_5$ 与纯 DSpark 单项加速比** | **未在本次公开资料中给出具体数值** | `[U]` 技术报告 p. 13-14 仅定性描述架构；`DeepInfer/README.md` 仅提供 Pareto 图链接 |
| **V4.1-Flash 线上 DP-sync (`simple`/`complex`) 实测吞吐收益与不同并发下的 `best_bsz` 曲线** | **未公开具体数值** | `[U]` `_decode_perf_curve` 在 `examples/benchmark.py:191` 默认置空，需按硬件实测标定 |

### 8.2 关键系统瓶颈与工程权衡

1. **Draft MoE 的 EP 通信与小 Batch 带宽受限**：DSpark 3 层各自有 128 个路由专家（Top-3），尽管 `req_cnt × 5` 把 Draft 前向的 M 维扩大了 5 倍（有利于提高 GEMM 利用率），但在宽专家并行（如 EP64）下仍需跨卡 Dispatch/Combine，因此 DeepInfer 必须为 DSpark 单独捕获 CUDA Graph（`DFlashCudaGraphRunner`）并将 `main_kv_proj` 融回主模型 Graph。
2. **全词表 `MTPInfoPool` 显存与带宽开销**：在 `force_topk=0` 时，每个槽位需存 `5 × 129280` 个 FP32 logprobs；开启 `DEEPINFER_SAMPLER_FORCE_TOPK`（如 `1024`）可将 `MTPInfoPool` 显存从 `633.7 MB` 骤降至 `10.0 MB`（`max_num_seqs=256`），大幅减轻 `store_mtp_info` 与 `fused_sample` 的 HBM 读写带宽压力 `[C]`，代价是极长尾被截断在 top-k 之外的草稿概率质量需要 `draft_outside_mass` 字段做近似补偿（[`fused_sample.py:521`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py#L521)）。
3. **5 微步 Markov + 共享 `lm_head` 的延迟占比**：虽然 `markov_w2` 的内维仅 `256`，但输出维仍是全词表 `V=129280` 且串行循环 5 次（共读取 `5 × 256 × 129280 × 2B ≈ 330 MB` 权重），若未缓存至 L2 或未被 `lm_head` 流水掩盖，在极小 Batch（低延迟 SLA 场景）下会成为不可忽视的固定开销。
4. **DP 负载不均下的 Straggler 拖尾**：当某个 DP Rank 命中大量高置信度请求而选出 `Q=512`、另一 Rank 仅选出 `Q=128` 时，EP 同步会导致快卡空等慢卡。`MTPVarlen` 提供的 `simple`（上中位数）和 `complex`（全局 `SUM(expected)/MAX(times)` 寻优）正是用于收敛 DP 跨卡 `Q` 档位差异。
5. **GPU 端 `rank_reducer` 的 $O((N \cdot K)^2)$ 比较复杂度**：`cuda/schedule_mtp_varlen.py` 的免排序设计在 $N \le 256$、$K=5$ 时非常高效（且受 Ascend UB 32KB 上限保护），但在超大 Batch（如 $N \ge 1024$）下需要关注比较次数随 $N^2$ 的二次增长。

---

## 9. 关键结论与模块关系

1. **DSpark 完成了从「固定静态串行起草」到「弹性半自回归吞吐寻优」的代际跃迁**：用 3 层并行 SWA 块生成大幅压低起草延迟，用 $r=256$ 低秩 Markov 头以 252.5× 参数压缩补齐 Token 间一阶依赖，再用 FP32 Confidence Head + 吞吐曲线驱动的变长 MTP 在高并发下自动剪裁低价值草稿。
2. **与全栈其他模块的耦合边界清晰**：
   - 依赖 **Single-Pass mHC** 提供层 `[37,38,39]` 的 4 流注意力输入（经 `dflash_input_store` 归约）；
   - 依赖 **CED / YOCO** 的 Prefill 截断保持足够尾部长度（`KEEP_TOKENS=140` 覆盖 `128` 窗口 + 回溯裕量）；
   - 依赖 **DeepSeekMoE** 基础设施（3 层缩编为 128 专家 Top-3）与 **SWA** 同构环形缓存（复用物理布局，拒绝槽位免回滚）；
   - 依赖 **TileLang + PDL + Mapped Host Memory** 实现零同步置信度回写、变长预算分配与拒绝采样融合。
3. **训练/推理彻底解耦带来极高工程弹性**：取消预训练期联合 MTP，改为后置独立训练 + 后训练停梯度伴随更新，既不损害主干策略分布，又能同时给 **在线推理** 和 **RL/OPD rollout** 提速。
4. **阅读源码时的三条避坑铁律**：
   - DeepInfer 中类名为 `DFlash`、文件名为 `dflash.py`，实质运行的是 **DSpark**；
   - `dspark_target_layer_ids=[37,38,39]` 合法是因为抽取的是**注意力输入**而非最终归一化输出；
   - 生产 V4.1-Flash 的块大小为 **`5`**，而非 V4-Flash-DSpark / DeepSpec Qwen3 示例中的 `7`。

---

## 10. 线上排障、性能剖析与源码精读路线（Debug, Profiling & Reading Playbook）

### 10.1 四个典型故障 / 退化场景速查 `[A][B][C]`

| # | 典型症状 | 常见根因 | 核验手段 / 关键指标 | 止血与根治方案 |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **开启 `MTP_VARLEN` 后确定性采样 / 评测回归失败**（相同 seed 与 prompt 输出不一致） | `MTPVarlen::schedule` 根据同批其他请求的置信度及动态 `slope_ms` / `sampler_ms` 改变每请求 `seqlens_q`，进而改变验证 Batch 形状与浮点规约路径 | 复现单请求 vs 混批请求下 `seqlens_q` 分布是否漂移；检查环境变量组合 | 启用确定性模式时**强制互斥关闭**：`DEEPINFER_BATCH_INVARIANT=1 DEEPINFER_ENABLE_MTP_VARLEN=0`（见 `§7.3` 与 [`README.md:28`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L28)） |
| **2** | **接受率骤降导致负加速**（吞吐反而低于 `DEEPINFER_USE_NEXTN_DECODE=0`） | ① 主干经历 SFT/RL/OPD 更新后 DSpark 权重未同步微调（分布漂移）；② `DEEPINFER_SAMPLER_FORCE_TOPK` 设得过小截断了高熵长尾概率质量；③ 位置哈希越界（`runtime_max_model_len > DRAFT_POS_HASH_MUL`）或 CP 广播未对齐导致 RNG 错位；④ `noise_token_id` 与模型权重不匹配 | 对比 `predicted_accept_rates[0..4]` 与真实前缀命中率 $\alpha_k$；核查单步加速公式 $S(K)=\tau(K)/(c_{\text{draft}}+c_{\text{verify}}+c_{\text{misc}})$ 是否 $<1$；检查 `mtp/dflash.py:113-114` 断言 | 短期止血：置 `DEEPINFER_USE_NEXTN_DECODE=0` 或收窄为 `2`/`3`；根治：同步伴随微调 DSpark（停梯度至主干）、调大或关闭 `FORCE_TOPK`、确认 `config.json` 中 `dspark_noise_token_id=128799` |
| **3** | **Confidence Head 温度未标定导致验证过长或过短**（高并发延迟毛刺飙升，或低并发草稿被过早截断） | ① 默认 `T=1.0` 下模型过度自信（$\hat{S}_k$ 系统性高估，把大量无效草稿送进验证，顶高 CUDA Graph 档位）；② 或过度保守（$\hat{S}_k$ 低估，提前裁剪掉本可命中的草稿与 Bonus Token）；③ 不同 Draft 位置 `step_i=0..4` 校准偏差方向不一致 | 在离线评估集上统计 `DeepSpec` 的 `confidence_bias` 与 **`confidence_cumprod_bias`**（[`loss.py#L172-L181`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/loss.py#L172-L181)）；线上观察 `best_bsz` 与真实平均接受长度是否持续错配 | 使用 `DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE` 注入标定温度——支持单标量，或逗号分隔 5 元组（如 `0.95,1.05,1.15,1.25,1.35`）对 5 个草稿位置逐位校准（[`environ.py#L143-L151`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L143-L151)）；同时确认 `_decode_perf_curve` 已按当前硬件实测标定而非空值 |
| **4** | **DP 同步下最长草稿拖尾（Straggler）**（个别高置信度 Rank 选大 `Q` 档位，其余 Rank 在 EP 通信点空等） | `DEEPINFER_MTP_DP_SYNC_ALGORITHM=auto`/`disable` 时各 Rank 独立决策，负载倾斜场景下（如代码批撞上对话批）快卡被慢卡的 EP All-to-All 阻塞；或离线曲线未反映当前上下文斜率 `slope_ms` | 采集各 DP Rank 的 `total_q`（`best_bsz`）极差、`ForwardRuntimeEstimator` 的 `slope_ms` 与 EP Dispatch/Combine 等待占比 | 将 `DEEPINFER_MTP_DP_SYNC_ALGORITHM` 切为 `simple`（取各 Rank 最优 `Q` 上中位数，开销极低）或 `complex`（区间内 `allreduce SUM(expected)` / `MAX(times)` 全局寻优，见 [`mtp_varlen.hpp#L280-L333`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L280-L333)），注意确保选中档位覆盖全部 Rank 的 `num_seqs` |

### 10.2 线上 Profiling 观测清单 `[A][C]`

- **调度健康度**：每轮 `best_bsz / num_seqs`（平均验证宽度）、`seqlens_q` 直方图、`stop_token` 清零命中次数。
- **曲线拟合精度**：`ForwardRuntimeEstimator` 的 `slope_ms` 是否长期贴 `0`（离线曲线偏保守/硬件变化）或异常飙高（长上下文 KV 带宽/计算压垮档位）；`SamplerRuntimeEstimator` 的 `sampler_ms` 占比。
- **Kernel 热点（Nsight Systems / Trace）**：关注 `dflash_input_store` 与 `main_kv_proj` 是否完整落入主模型 CUDA Graph、5 次串行 `markov_w2` 是否被 `lm_head` 流水或 L2 缓存掩盖、`store_mtp_info` 是否零显式 `cudaMemcpyDtoH`、以及 `compute_seqlens_q_by_confidence_rates` 在高 `N` 下的耗时。

### 10.3 三阶段源码精读路线（由浅入深）

1. **阶段 1 — 算法语义与最小闭环（约 30 分钟）**：
   - 通读 [`HF:inference/model.py#L1022-L1159, L1267-L1285`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1022-L1159)（掌握 SWA 环形槽位、noise 填充、5 微步 Markov 与 `target_layer_ids=[37,38,39]` 钩子）。
   - 对照 [`DeepSpec/deepspec/modeling/dspark/loss.py#L60-L329`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/loss.py#L60-L329) 与 [`config/dspark/dspark_qwen3_4b.py`](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/dspark/dspark_qwen3_4b.py#L1-L35)，理解 L1 损失为何等价最大化 $\alpha$、以及 DSpark 与 DFlash 的代码消融关系。
2. **阶段 2 — 生产运行时与状态池（约 45 分钟）**：
   - 精读 [`DeepInfer/deepinfer/model_executor/models/mtp/dflash.py#L50-L411`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L50-L411)（`main_kv_proj` 权重拼接、CP 广播、5 微步循环与 RNG `sample_position_delta`）。
   - 跟进 [`mtp_info_pool.py#L15-L90`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/mtp_info_pool.py#L15-L90) 与 [`dflash_cuda_graph_runner.py#L32-L99`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/dflash_cuda_graph_runner.py#L32-L99)，看清 slot 0 保留、`force_topk` 压缩与独立 CUDA Graph 回放。
3. **阶段 3 — 变长调度与融合 Kernel（约 60 分钟）**：
   - 双线对照阅读 [`csrc/engine/mtp_varlen.hpp#L24-L343`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L24-L343) 与 [`cuda/schedule_mtp_varlen.py#L15-L110`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py#L15-L110)（N-2/N-1 双队列错位、PDL、免排序 `rank_reducer`、Mapped Host Memory）。
   - 最后收口 [`cuda/dflash.py#L13-L120`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/dflash.py#L13-L120)、[`prepare_verification_input.py#L34-L98`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/prepare_verification_input.py#L34-L98) 与 [`target_sampling.py#L470-L608`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/target_sampling.py#L470-L608)，贯通从特征抓取到无损拒绝采样的全部算子契约。

---

## 11. 参考文献与跨章索引

### 参考文献与一手资料

1. **DeepSeek-V4.1-Flash 技术报告**（本地 `sources/DeepSeek_V41_Tech_Report.txt`）：
   - Page 5（总体效率与 DSpark 简介）、Page 8（预训练取消 MTP、后置训练 DSpark）、Page 13–14（§2.4.3 *DSpark* 正文）、Page 38（引用 Cheng et al., 2026a）。
2. **DSpark 专项论文**：X. Cheng et al., *DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation*, arXiv:2607.05147, 2026（见 `DeepSpec/README.md` 与技术报告 p. 38）。
3. **DFlash 与 EAGLE-3 论文**（`DeepSpec/README.md:69` 引用）：DFlash (`arXiv:2602.06036`)、EAGLE-3 (`arXiv:2503.01840`)。
4. **代码仓库（固定 Commit SHA）**：
   - `HF:DeepSeek-V4.1-Flash`: `314113f8a7dadb388215396ba5fbee2c610a04d6`
   - `DeepSpec`: `005e03b81cec38b7da6399833d609ee89a2587f2`
   - `DeepInfer`: `cdd32f0ce5827ccdb817745d961d27c5353ec61e`
   - `DeepSeek-V3`: `9b4e9788e4a3a731f7567338ed15d3ec549ce03b`
   - 对照快照：`sources/hf_compare/DeepSeek-V4-Flash-DSpark/README.md`（未在 `commits.json` 中固定 SHA）
5. **DeepInfer 部署 Q&A**：[`doc/inference_deployment_qa.md`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L17)（集群吞吐与 SWA/回溯前缀命中规则 `#L245`）。

### 跨章索引

- 上一章：[第 04 章：Engram 条件记忆系统与 Single-Pass mHC / Mega-mHC](./04_Engram与mHC.md)（理解 DSpark 从层 `[37,38,39]` 抽取 4 流 mHC 注意力输入的物理含义；混合 KV 与 FP4 存储细节见 [第 12 章：KV Cache 与分布式存储系统](./12_KVCache与存储系统.md)）
- 相关前序：[第 02 章：CED 架构与 CSA2 Attention 深度导读](./02_CED与Attention.md)（对比纯 SWA 与 CSA2 稀疏注意力的索引机制）、[第 03 章：MoE 与专家路由](./03_MoE与专家路由.md)（理解 DSpark 3 层 128 专家 Top-3 MoE 结构与路由机制）
- 下一章：[第 11 章：DeepInfer 推理引擎](./11_DeepInfer推理引擎.md)（深入理解 ZOS 零开销调度、Attention DP / EP 同步及主模型/DFlash/Sampler 三段 CUDA Graph 协作）
- 算子延伸：[第 09 章：TileLang 编译器与 TileKernels 跨平台算子库](./09_TileLang与TileKernels.md)（剖析 PDL、Mapped Host Memory、`fused_sample` 与底层 TileLang kernel 实现）
