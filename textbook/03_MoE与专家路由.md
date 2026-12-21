# 第 03 章 MoE 与专家路由

> **本章定位**：深入剖析 DeepSeek-V4.1-Flash 的全层细粒度混合专家（Mixture-of-Experts, MoE）架构、多模态无辅助损失路由机制（`sqrtsoftplus` + `noaux_tc` + 双模态 bias）、MXFP4 专家权重存储与计算路径、训练期与推理期三级负载均衡体系（Bias 动态更新 / EPLB / LPLB），以及从单 Token 参考实现（Hugging Face）到大规模 Wide-EP 生产实现（DeepInfer + DeepGEMM Mega-MoE + TileKernels）的完整源码追踪。
>
> **证据分级约定**：`[A]` 源码直证（含固定 Commit 永久链接与精确行号）；`[B]` 技术报告 / 官方部署文档原文（含章节与页码）；`[C]` 基于已证实公式或硬件模型的解析推导；`[D]` 参考硬件假设下的性能估算；`[U]` 公开资料未披露或源码外黑盒部分。

---

## 1. 本章技术目标

在 DeepSeek-V4.1-Flash 的 552B 骨干参数中，MoE 层占据了 **545.08B（约 98.7%）** 的参数量 `[C]`（基于配置参数计算）。通过 40 层全 MoE 架构、`384` 个细粒度路由专家 + `1` 个共享专家、每 Token 仅激活 `6` 个路由专家，并结合 CED（Causal Encoder–Decoder）结构，模型实现了 **Prefill 8B / Decode 16B** 的极小激活参数量 `[B]`（Tech Report §2.1, p.7; §4.2.1, p.22）。

读完本章后，读者将能够：

1. **精确掌握 V4.1-Flash MoE 配置与世代差异**：准确区分 V4.1-Flash（384 专家、Top-6、`sqrtsoftplus`、无分组限制、MXFP4 路由专家、`swiglu_limit=10.0`）与 DeepSeek-V3（256 专家、Top-8、`sigmoid`、8 选 4 分组限制、FP8）的本质区别，杜绝跨代参数混用。
2. **理解 `sqrtsoftplus` + `noaux_tc` 路由数学与数值实现**：掌握双模态偏置（文本 `bias` / 图像 `bias_vl`）如何实现“偏置选专家、原分定权重”，以及 TileKernels 中 CUDA 与 Ascend 的高精度无溢出实现。
3. **拆解三级负载均衡工程体系**：对比训练期 Bias 动态调整、推理期生产级 **EPLB**（含原始 `repos/EPLB` 与 DeepInfer 升级版 `eplb_batch_greedy` + NVLink 镜像 Shuffle）及早期研究项目 **LPLB**（单 SM 内点法 LP 求解器）。
4. **量化计算量、访存与通信关系**：完成激活参数缩减比、Arithmetic Intensity（算术强度）、Prefill vs Decode 下 All-to-All（Dispatch/Combine）通信成本与 Expert GEMM 计算成本比值的严格解析推导。
5. **完成单 Token 端到端源码追踪**：对照 HF 参考实现（`model.py`）、DeepInfer 生产实现（`mlp.py` 的 unfused `EPBuffer` 与 fused `Mega-MoE` 双路径）和 TileKernels 融合算子（`moe_topk_gate_forward_cuda.py`），看清一个 Token 从 `hidden_states` 进入路由、跨卡分发、FP8×FP4 矩阵乘、截断 SwiGLU 到聚合写回 `hc_post` 残差流的完整生命周期。

### V4.1-Flash MoE 核心配置一览

| 配置项 | `config.json` 键名 | `inference/config.json` 键名 | 精确值 | 说明与证据 |
| :--- | :--- | :--- | :--- | :--- |
| 隐藏维度 $d$ | `hidden_size` | `dim` | `5120` | `[A]` [config.json#L25](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L25) |
| 专家中间维度 $d_{\text{inter}}$ | `moe_intermediate_size` | `moe_inter_dim` | `2304` | `[A]` [config.json#L26](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L26) |
| 骨干层数 | `num_hidden_layers` | `n_layers` | `40` | 全部 40 层均为 MoE（无 Dense 层）`[B]` Tech Report §4.2.1, p.22 |
| 路由专家数 $N_r$ | `n_routed_experts` | `n_routed_experts` | `384` | `[A]` [config.json#L52](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L52) |
| 共享专家数 $N_s$ | `n_shared_experts` | `n_shared_experts` | `1` | 每个 Token 必经 `[A]` [config.json#L53](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L53) |
| 激活路由专家数 $K$ | `num_experts_per_tok` | `n_activated_experts` | `6` | `[A]` [config.json#L54](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L54) |
| 打分函数 | `scoring_func` | `score_func` | `"sqrtsoftplus"` | $\sqrt{\ln(1+e^x)}$ `[A]` [config.json#L55](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L55) |
| Top-K 选择方法 | `topk_method` | *(隐含在 `Gate`)* | `"noaux_tc"` | 无辅助损失偏置路由（多模态扩展为 `noaux_tc_for_vl`）`[A]` [config.json#L56](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L56) |
| 权重归一化 | `norm_topk_prob` | *(默认 `True`)* | `true` | Top-6 原始分数归一化（分母加 `1e-20`）`[A]` [config.json#L57](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L57) |
| 路由缩放因子 $\gamma$ | `routed_scaling_factor` | `route_scale` | `1.5` | `[A]` [config.json#L58](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L58) |
| SwiGLU 截断阈值 $C$ | `swiglu_limit` | `swiglu_limit` | `10.0` | `up` 双边截断 `[-10, 10]`，`gate` 上边截断 `<= 10` `[A]` [model.py#L847-L849](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L847-L849) |
| 路由专家权重格式 | `quantization_config.expert_dtype` | `expert_dtype` | `"fp4"` (MXFP4) | `float4_e2m1fn_x2` + per-32 `ue8m0` scale `[A]` [config.json#L19-L20](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L19-L20) |
| 共享专家权重格式 | `quantization_config.quant_method` | `dtype` | `"fp8"` | 默认 `float8_e4m3fn`（per-32×32 `ue8m0`）`[A]` [model.py#L889](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L889) |
| DSpark 草稿层 MoE | `dspark_n_routed_experts` / `dspark_num_experts_per_tok` | `dspark_n_routed_experts` / `dspark_n_activated_experts` | `128` 选 `3` | 仅用于 3 个 MTP/DSpark 草稿层（层 40–42），详见 [第 05 章](./05_DSpark推测解码.md) `[A]` [config.json#L154-L155](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L154-L155) |

### Infra 工程师 60 秒速查卡（Architecture Cheat Sheet）

| 维度 | 核心事实 / 生产基线 | 证据 |
| :--- | :--- | :--- |
| **核心不变量** | 40 层全 MoE（无 Dense）；**`384` MXFP4 路由专家**（E2M1, per-32 `UE8M0`）+ **`1` FP8 共享专家**（E4M3, per-32×32 `UE8M0`）；全局 **Top-`6` `sqrtsoftplus`**（无 `8选4` 分组限制）+ `noaux_tc_for_vl` 双模态偏置（`bias`/`bias_vl`）+ `route_scale=1.5` + `norm_topk_prob`（分母 `+1e-20`）+ `swiglu_limit=10.0`（`up∈[-10,10]`、`gate<=10`） | `[A]` [config.json#L19-L58](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L19-L58) |
| **参数 / 显存 / 通信** | 40 层 MoE 总参数 **`545.08B`**（路由 `543.58B`）；单专家 **`18.80 MB`**（EP64 含 1 冗余/卡 = 7 物理专家/卡 → **`~5.26 GB/rank`**）；双程逻辑通信 **`93,120 B/tok/layer`**（Dispatch `31,680 B` + Combine `61,440 B`），计算/通信比 **`4,560.5 FLOP/B`**；DeepEP V2.6 wire `TokenLayout` 为 `5,376` / `5,408 B/slot`（含元数据与对齐） | `[C]` §4.3<br>`[A]` [token.cuh#L10-L41](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/layout/ep/token.cuh#L10-L41) |
| **通信后端基线** | NVLink 域内首选 DeepGEMM `fp8_fp4_mega_moe_inference`（`SymmBuffer` 单核融合）；跨 NVLink 域回退至 **`DeepEP` V2.6 NCCL GIN (`GDAKI`)**（已彻底移除 V1 / NVSHMEM / IBGDA） | `[A]` [mlp.py#L190-L194](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L190-L194) |
| **关键开关 / 环境变量** | • **`use_mega_moe`**（运行时自动判定：`PG.is_within_nvl_domain` ∧ `mma_type ∈ {fp8xfp4, fp8xfp8, bf16xbf16}`，无独立 env 强开）<br>• **`DEEPINFER_EXPERT_COUNT_WINDOW_SIZE`**（默认 `100`）、**`DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL`**（线上 Prefill `1000` / Decode `10000`）<br>• **`DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS`**、**`DEEPINFER_REARRANGE_P2P_GROUPS`**（默认 `1`）、**`DEEPINFER_REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE`**<br>• **`DEEPINFER_USERBUFFER_COMM_SMS`**（`EPBuffer` 通信 SM 预留）、**`DEEPINFER_MOE_LB_STAT_INTERVAL`**（默认 `128`）、**`DEEPINFER_FORCE_LOAD_BALANCE`**、**`DEEPINFER_SHOW_EPLB_DETAIL`** | `[A]` [environ.py#L112-L123](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L112-L123) |
| **主瓶颈象限** | • **Prefill（EP2–8）**：`M ≫ 256` → **Compute-bound**（$T_{\text{comm}}/T_{\text{comp}}\approx 0.41$，最小 EP 降流量）<br>• **Decode（EP8）**：`M = 1` → **极度 Memory-bound**（AI = `3.76`）<br>• **Decode（Wide-EP64）**：`M = 64` → AI 跃升至 **`220.58`**；`> EP32` 后逐步转向 **Comm / Sync / Latency-bound** | `[C]` `[B]` `moe_lb`: Prefill `1.045–1.074` / Decode `1.090` |
| **Top-3 源码永久链接** | 1. [v4_modules/mlp.py#L190-L623](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L190-L623)（`use_mega_moe`、双路径调度与权重重排）<br>2. [sm100_fp8_fp4_mega_moe_inference.cuh#L22-L85](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L22-L85)（SM100 全融合 Dispatch+L1+SwiGLU+L2+Combine）<br>3. [moe_topk_gate_forward_cuda.py#L22-L293](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/moe_topk_gate_forward_cuda.py#L22-L293)（单 Warp/Token `sqrtsoftplus` + 双偏置 Top-6 + 质数哈希 EPLB） | `[A]` 锁定 Commit |

---

## 2. 架构图与文字解读

下图（**图 3**）完整展示了单个 Token 经过 `ffn_norm` 后进入 DeepSeek-V4.1-Flash MoE 层的全链路：左侧为轻量级 `Gate` 路由器与双模态 `noaux_tc` 逻辑，中部并行展开 **Shared Expert**（本卡常驻，FP8）与 **Routed Experts**（跨卡 EP，MXFP4）两条分支，右侧经 `EP Combine` 加和并交还 `hc_post` 更新 4 路 Hyper-Connections 残差流。

```mermaid
flowchart TB
    subgraph Pre["输入与残差折叠 (mHC)"]
        R_in["残差流 residual: [B, S, 4, 5120] (BF16)"]
        HC_pre["hc_pre + ffn_norm (RMSNorm)"]
        X["单 Token 表示 x: [1, 5120] (BF16/FP8)"]
        R_in --> HC_pre --> X
    end

    subgraph Router["Gate / Router (BF16 权重, FP32 算术)"]
        Wgate["W_gate 投影: [384, 5120] (BF16)"]
        SSP["scores = sqrt(softplus(logits / T))"]
        Mask{"image_mask?"}
        BiasT["文本偏置 bias: [384] (FP32)"]
        BiasV["视觉偏置 bias_vl: [384] (FP32)"]
        TopK["noaux_tc: Top-6(scores + b_mod)"]
        Gather["回查原分: w_raw = scores.gather(indices)"]
        Norm["归一化 + 缩放: w = 1.5 * w_raw / (sum(w_raw) + 1e-20)"]
        EPLB["EPLB 逻辑->物理映射 (含冗余副本均衡)"]
        X --> Wgate --> SSP
        SSP --> TopK
        Mask -- "False (文本)" --> BiasT --> TopK
        Mask -- "True (图像)" --> BiasV --> TopK
        TopK -- "logical_idx: [1, 6]" --> Gather
        SSP --> Gather --> Norm
        TopK --> EPLB
    end

    subgraph Shared["Shared Expert 分支 (本卡常驻, FP8)"]
        S_in["act_quant -> FP8 + ue8m0 (per-32)"]
        S_l1["w1/w3: [5120 -> 2x2304] (FP8)"]
        S_act["SwiGLU + clamp(up∈[-10,10], gate<=10)"]
        S_l2["w2: [2304 -> 5120] (FP8)"]
        X --> S_in --> S_l1 --> S_act --> S_l2
    end

    subgraph Routed["Routed Experts 分支 (384 逻辑专家 -> EP 分片, MXFP4)"]
        Dispatch["EP Dispatch (All-to-All / Mega-MoE SymmBuffer, FP8+sf)"]
        R_l1["Grouped GEMM L1: w1/w3 (FP8 x MXFP4) [5120 -> 2x2304]"]
        R_act["SwiGLU + clamp(10.0) * w_k + per-token FP8 cast"]
        R_l2["Grouped GEMM L2: w2 (FP8 x MXFP4) [2304 -> 5120]"]
        Combine["EP Combine (All-to-All 加权归约, BF16)"]
        X --> Dispatch
        Norm -- "topk_weights: [1, 6]" --> Dispatch
        EPLB -- "physical_idx: [1, 6]" --> Dispatch
        Dispatch --> R_l1 --> R_act --> R_l2 --> Combine
    end

    subgraph Merge["输出与残差回写"]
        Add["求和: y = y_routed + y_shared (BF16)"]
        HC_post["hc_post: post * y + sum(comb * residual)"]
        R_out["输出残差流: [B, S, 4, 5120] (BF16)"]
        Combine --> Add
        S_l2 --> Add
        Add --> HC_post
        R_in --> HC_post
        HC_post --> R_out
    end
```

**图 3 关键工程解读**：

1. **为什么 `W_gate` 绝不参与 FP8/FP4 量化？** 路由器输出直接决定 Token 被送往哪些专家；微小的量化扰动会在 `Top-6` 边界引发离散跳变（专家抖动）。因此在 HF 参考实现与 DeepInfer 生产实现中，`Gate` 线性层均保持 **BF16 权重 + FP32 输出** `[A]` [moe.py#L66-L67](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/moe.py#L66-L67), [mlp.py#L230-L235](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L230-L235)。
2. **两条分支的精度非对称性**：384 个路由专家占 98.5% 以上的 FFN 参数量，因此采用 **MXFP4（E2M1，per-32 `ue8m0`）** 权重压缩显存与 Decode 带宽；而 1 个共享专家每个 Token 必经且仅占 ~0.26% 参数，仍保留 **FP8（E4M3）** 以稳住通用表征质量 `[A]` [model.py#L874-L889](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L874-L889), [scaling-factor-format.md#L398](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/docs/scaling-factor-format.md#L398)。
3. **权重乘入时机差异**：在 HF 参考实现中，路由权重 `weights` 在 `Expert.forward` 的 `SiLU(gate) * up` 之后、`w2` 之前乘入 `[A]` [model.py#L850-L853](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L850-L853)；DeepInfer 的 unfused 路径同样在 `swiglu_forward_and_per_token_cast` 融合算子中将 `topk_weights` 乘入中间激活 `[A]` [mlp.py#L438-L444](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L438-L444)——由于 `w2` 是无偏置线性映射，数学上等价于在 `w2` 输出后乘权重，但提前乘入能避免在 Combine 归约前保留额外的逐分支标量乘法。
4. **Shared Expert 与 EP Combine 并行重叠**：在 DeepInfer 的 unfused 路径中，`shared_forward` 被调度在与 `EPBuffer.combine` 通信并行的计算流上，且通过 `limit_num_sms` 限制计算 SM 数量为通信预留 SM，再将 `shared_out` 作为 `bias` 参数直接融合进 `combine` epilogue `[A]` [mlp.py#L606-L615](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L606-L615)。而在 NVLink 域内启用 `use_mega_moe` 时，Dispatch + L1 + SwiGLU + L2 + Shared + Combine 全部融合进单个持久内核 `sm100_fp8_fp4_mega_moe_inference_impl` `[A]` [mlp.py#L549-L560](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L549-L560)。

---

## 3. 原理解释

### 3.1 V4.1-Flash 与 DeepSeek-V3 MoE 架构精确对比

为避免阅读社区文章时将两代模型参数混淆，下表以各自官方配置与源码 `[A]` 为唯一依据进行对照：

| 维度 | DeepSeek-V3 (671B) `[A]` | DeepSeek-V4.1-Flash (552B) `[A]` |
| :--- | :--- | :--- |
| 配置文件 | [config_671B.json](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/configs/config_671B.json#L1-L22) | [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L22-L58) |
| 骨干总层数 / MoE 层数 | 61 层（前 3 层 Dense，58 层 MoE） | **40 层（全 40 层 MoE，无 Dense 层）** |
| 隐藏维度 $d$ | 7168 | **5120** |
| 专家中间维度 $d_{\text{inter}}$ | 2048 | **2304** |
| 路由专家数 $N_r$ | 256 | **384**（细粒度 +50%） |
| 共享专家数 $N_s$ | 1 | **1** |
| 每 Token 激活专家数 $K$ | 8 | **6**（更稀疏：6/384 = 1.56% vs 8/256 = 3.13%） |
| 分组限制路由 (`n_groups` / `topk_groups`) | **有**（8 组选 4 组，`L584-L592`） | **无**（全局 384 选 6） |
| 打分函数 `scoring_func` | `sigmoid` | **`sqrtsoftplus`** |
| 多模态偏置 | 无（纯文本单 `bias`） | **双模态**（文本 `bias` + 图像 `bias_vl`） |
| 权重缩放因子 `route_scale` | `2.5` | **`1.5`** |
| 归一化分母保护 | 无（`weights / weights.sum()`） | **`+ 1e-20`** |
| SwiGLU 激活截断 `swiglu_limit` | 无 | **`10.0`**（`up` 双边、`gate` 上边） |
| 路由专家权重精度 | FP8（E4M3） | **MXFP4（E2M1, per-32 `ue8m0`）** |
| EPLB 默认布局策略 | 分组层次化（`rebalance_experts_hierarchical`） | **全局贪心复制 + Batch-Greedy 放置** |

> **关键设计演进**：DeepSeek-V3 在跨机 InfiniBand 通信受限环境下需要 `8 选 4` 分组限制以控制每个 Token 跨越的节点数；而 DeepSeek-V4.1-Flash 部署在 64–128 卡 NVLink 超节点内 `[B]`（`inference_deployment_qa.md`, L11, L49），且专家权重压缩为 MXFP4，因此**取消了分组限制**，让 384 个专家在全局竞争 Top-6，换取更高的专家专业化自由度与更低的单 Token 激活比例 `[C]`。

### 3.2 `sqrtsoftplus` 打分函数与动机分析

在 V4.1-Flash 中，门控打分函数定义为 `[A]` [model.py#L819](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L819)：

$$s(x) = \sqrt{\text{softplus}(x)} = \sqrt{\ln(1 + e^x)}, \qquad x = \frac{h^\top w_i}{T}$$

其中推理默认温度 $T = \text{gate\_temp} = 1.0$ `[A]` [model.py#L67](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L67)。其一阶导数为：

$$s'(x) = \frac{\sigma(x)}{2\sqrt{\text{softplus}(x)}} = \frac{1}{2 s(x)(1 + e^{-x})}$$

下表比较了不同 logit 取值下 `sqrtsoftplus` 与 `sigmoid` 的函数值及梯度 `[C]`（Python 精确数值计算验证）：

| logit $x$ | $\text{sqrtsoftplus}(x)$ | $\text{sqrtsoftplus}'(x)$ | $\sigma(x)$ | $\sigma'(x)$ | 梯度特性对比 |
| ---: | ---: | ---: | ---: | ---: | :--- |
| `-10` | `0.0067` | `0.0034` | `0.0000` | `0.0000` | 二者均趋近 0，负尾部稀疏抑制 |
| `-4` | `0.1347` | `0.0668` | `0.0180` | `0.0177` | `sqrtsoftplus` 梯度为 `sigmoid` 的 **3.8×** |
| `-2` | `0.3563` | `0.1673` | `0.1192` | `0.1050` | 平滑上升，避免冷专家彻底死掉 |
| `0` | `0.8326` | `0.3003` | `0.5000` | `0.2500` | $\sqrt{\ln 2} \approx 0.832555$（即 `TileKernels` 中的 `_G0`） |
| `+1` | `1.1460` | `0.3190` | `0.7311` | `0.1966` | `sqrtsoftplus` 导数峰值在 $x \approx 1$ 附近 |
| `+4` | `2.0045` | `0.2449` | `0.9820` | `0.0177` | `sigmoid` 已严重饱和，`sqrtsoftplus` 梯度高 **13.8×** |
| `+10` | `3.1623` | `0.1581` | `1.0000` | `0.0000` | `sigmoid` 梯度消失，`sqrtsoftplus` 按 $\frac{1}{2\sqrt{x}}$ 缓慢衰减 |
| `+20` | `4.4721` | `0.1118` | `1.0000` | `0.0000` | 大正域无界但次线性增长（$\sqrt{x}$），不易爆炸 |

**与 `softmax` / `sigmoid` 相比的动机** `[C]`（*注 `[U]`：DeepSeek-V4.1-Flash 技术报告正文未公开 `sqrtsoftplus` 与 `sigmoid`/`softmax` 的消融实验数据，以下为基于数学性质的工程推断*）：
1. **消除 `softmax` 的零和博弈耦合**：与 `sigmoid` 一样，`sqrtsoftplus` 对 384 个专家**独立打分**，某专家 logit 升高不会强行压低其他专家得分，使 Top-K 选择更贴合细粒度专家的真实亲和度，且易于与后续 `noaux_tc` 偏置叠加。
2. **缓解 `sigmoid` 的正负双向饱和**：`sigmoid` 在 $|x| > 5$ 时导数迅速跌至 $10^{-3}$ 以下，导致强置信专家或处于边界的专家难以继续接收有效梯度。`sqrtsoftplus` 在 $x \gg 0$ 时渐近于 $\sqrt{x}$，导数按 $O(x^{-1/2})$ 衰减，既避免 `softplus`/`ReLU` 的线性无界爆炸（易引发低精度激活溢出与少数专家垄断），又在大正区间保留可观的排序分辨力与梯度信号。
3. **与 `norm_topk_prob=true` 的天然协同**：由于 $s(x) > 0$ 且渐近 $\sqrt{x}$，经 Top-6 归一化后权重分布比 `softmax` 更平滑、比 `sigmoid`（上限 1.0 易导致 6 个高分专家得分趋同为 1/6）更能体现专家间的相对重要性差异。

### 3.3 `noaux_tc` 多模态无辅助损失负载均衡

传统 MoE 通过在总损失中添加辅助均衡损失（Auxiliary Balance Loss）迫使路由均匀，但这会带来“**干扰梯度**”——直接扭曲语义表达与专家分工。DeepSeek-V4.1-Flash 延续了无辅助损失策略（`noaux_tc`），并针对**多模态**场景扩展为双偏置机制（源码注释称为 `noaux_tc_for_vl`）`[B]` Tech Report §2.1.1, p.8；`[A]` [model.py#L795-L796](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L795-L796)：

- **核心思想（选权重解耦）**：为每个专家维护与梯度更新解耦的动态偏置向量 $b \in \mathbb{R}^{384}$。**选专家**时用 $s_i + b_i$ 排序取 Top-6；**算加权和**时却回查**不含偏置**的原始分数 $s_i$。这样既能通过调节 $b_i$ 精确压制过载专家、提拔空闲专家，又不会污染专家输出融合的语义权重。
- **双模态独立偏置**：图像 Token 与文本 Token 的表征分布迥异，若共用同一个偏置向量，可能出现“总负载看似均衡、但图像 Token 全挤进少数专家而文本 Token 填满其余专家”的**模态内隐性失衡** `[B]` Tech Report §2.1.1, p.8。因此 V4.1-Flash 分别维护 `bias`（文本）与 `bias_vl`（图像），根据 `image_mask` 逐 Token 切换偏置，训练后按各自模态的专家负载分别更新。
- **超参数与兜底项**：技术报告披露，预训练期文本和图像偏置的更新步长（bias update speed）均设为 **`0.001`**，同时保留极小的**序列级均衡损失（weight = `0.0001`）**，防止单条超长序列内部出现极端专家倾斜 `[B]` Tech Report §4.2.2, p.22。

### 3.4 SwiGLU 截断与 MXFP4 混合精度

在 MXFP4 权重量化与 FP8 动态激活量化的双重低精度训练/推理环境下，少数离群激活（Outlier）会急剧拉大整个 block 的缩放因子（`ue8m0`），导致绝大多数正常数值被量化归零。V4.1-Flash 引入了源自训练期的非对称 SwiGLU 截断（`swiglu_limit = 10.0`）`[B]` Tech Report §4.2.1, p.22；`[A]` [model.py#L832-L853](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L832-L853)：
- `up` 分支**双边截断**：$\text{up} \leftarrow \text{clip}(\text{up}, -10.0, 10.0)$；
- `gate` 分支**仅上边截断**：$\text{gate} \leftarrow \min(\text{gate}, 10.0)$（因为 $\text{SiLU}(z) = z \cdot \sigma(z)$ 在负半轴天然有下界 $\approx -0.278$，不会发生负向溢出 `[C]`）。

路由专家的权重采用 **MXFP4（OCP E2M1）**：每个字节紧包 2 个 FP4 数值（`torch.float4_e2m1fn_x2`），沿 `K` 维度每 32 个元素共享 1 个 8-bit 纯指数缩放因子 `ue8m0`（`torch.float8_e8m0fnu`）`[A]` [config.json#L19-L20](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L19-L20), [model.py#L28,L219-L224](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L219-L224)。矩阵乘时激活以 FP8（E4M3，per-32 `ue8m0`）送入 **FP8×FP4 混合精度 Tensor Core GEMM**（`fp8_fp4_mega_moe` / `m_grouped_fp8_fp4_gemm_nt_contiguous`），而 `DeepGEMM` 的 Mega-MoE 内核强制要求 `gran_k = 32`、packed `int32` MN-major TMA 对齐的 SF 布局以及 gate/up 8 行交错与 UTCCP 128 行内转置 `[A]` [scaling-factor-format.md#L395-L400](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/docs/scaling-factor-format.md#L395-L400)。

### 3.5 三级负载均衡体系：Training Bias → EPLB → LPLB

即使训练期有 `noaux_tc` 保证**全局平均**负载接近均衡，推理期仍然面临严重的动态倾斜（由特定业务话题、长文本分布漂移或小 batch 随机性引起），在 Wide-EP（EP64–128）下最慢的那张卡会拖慢整个 All-to-All 同步屏障。DeepSeek 生态为此构建了三层互补机制：

| 机制 | 作用阶段 | 核心算法与数据结构 | 优化目标 | 源码位置 |
| :--- | :--- | :--- | :--- | :--- |
| **1. `noaux_tc` 双模态 Bias** | 训练期（每 step） | 文本 `bias` / 图像 `bias_vl` 独立按模态专家计数更新（步长 `0.001`） | 消除静态/模态内路由失衡，不干扰语义梯度 | `[B]` Tech Report §2.1.1, §4.2.2 |
| **2. EPLB (开源独立版)** | 推理期 / 定期重排 | 贪心复制热点专家（`weight / logcnt` 最大者加副本）+ 降序贪心装箱 `balanced_packing`；支持分层（组→节点→卡）或全局模式 | 最小化单卡平均总负载，通过冗余副本分散热点 | `[A]` [EPLB/eplb.py](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py#L5-L162) |
| **2b. DeepInfer 生产版 EPLB** | 推理期在线运行 | 维护滚动历史窗口 `[window_size, L, local_phy]`；用 TileLang 算子实现 **per-step 峰值缩减贪心复制**（`eplb_replicate`）与 **Batch-Greedy 放置**（`eplb_batch_greedy`）；NVLink 域内通过 `symm_mem` 镜像原地 Shuffle 权重 | 最小化 $\sum_t \max_r \text{load}(r, t)$（**逐 step 峰值和**，比平均负载更贴合屏障延迟） | `[A]` [policy.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/policy.py#L15-L125), [eplb_schedule.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/eplb_schedule.py#L10-L177) |
| **3. LPLB (早期研究版)** | 训练/推理每 batch 动态调度 | 基于静态冗余拓扑 `r2o`（Cube / Hypercube / Torus，每副本连接恰好 2 张卡），通过**早期版** DeepEP/NVSHMEM（注：现行 **DeepEP V2.6** 已迁至 **NCCL GIN (`GDAKI`)** 并移除 V1/NVSHMEM/IBGDA）同步当前 batch 专家计数，用**单 SM 内点法（IPM, cuSolverDx/cuBLASDx）**求解 LP，将过载原专家的 Token 动态重定向到镜像卡 | 消除单 batch 随机波动导致的瞬时倾斜 | `[A]` [LPLB/README.md](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/README.md#L1-L79), [planner.py](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/planner.py#L38-L266) |

> **LPLB 的明确局限**（官方 README 直证 `[A]` [LPLB/README.md#L67-L72](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/README.md#L67-L72)）：
> 1. 仅按总 Token 数均衡，未建模 Grouped GEMM 耗时的非线性特征；
> 2. 机内求解耗时约 **~100 µs**（跨机更长），在小 batch Decode 下不可忽略；
> 3. 极端全局倾斜时，因 LPLB 限制每个原专家最多 2 份副本（`assert max_logcnt == 2` `[A]` [planner.py#L173](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/planner.py#L173)），表现可能劣于可多副本复制的 EPLB。因此 DeepInfer 生产环境目前采用 **EPLB** 而非 LPLB。

**Gate 运行时如何消费 EPLB 冗余副本？**
在 `TileKernels` 的 `moe_topk_gate_forward_cuda.py` 中，当逻辑专家 $e$ 拥有 `num_duplicates = logical_count[e]` 个物理副本时，并非每次都发给副本 0，而是使用质数哈希均匀打散 `[A]` [moe_topk_gate_forward_cuda.py#L41,L280-L284](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/moe_topk_gate_forward_cuda.py#L280-L284)：

```python
duplicate_idx = (ep_rank + global_token_idx * 23333) % num_duplicates
topk_idx_var = to_physical_map[logical_expert_idx, duplicate_idx]
```

零同步、确定性、且能将同一 batch 内发往热点专家的 Token 均匀散列到所有物理副本所在的 GPU 上。

---

## 4. 数学公式与张量维度演进

### 4.1 路由与专家前向完整公式

设第 $\ell$ 层经过 `hc_pre` 与 `RMSNorm` 后的输入 Token 隐藏向量为 $x \in \mathbb{R}^{d}$（$d = 5120$），模态掩码为 $m \in \{0, 1\}$（1 表示位于图像 span 内），门控权重 $W_g \in \mathbb{R}^{N_r \times d}$（$N_r = 384$），双模态偏置 $b_{\text{txt}}, b_{\text{vl}} \in \mathbb{R}^{N_r}$：

1. **门控打分（FP32）**：
   $$z = \frac{W_g x}{T}, \qquad s_i = \sqrt{\ln(1 + e^{z_i})}, \quad i = 0, \dots, 383$$
2. **双模态偏置选择（`noaux_tc`）**：
   $$b = \begin{cases} b_{\text{vl}}, & m = 1 \\ b_{\text{txt}}, & m = 0 \end{cases}, \qquad \mathcal{I} = \text{TopK}\big(\{s_i + b_i\}_{i=0}^{383},\ K=6\big)$$
3. **无偏权重回查、归一化与缩放**：
   $$w_k = \gamma \cdot \frac{s_{\mathcal{I}_k}}{\sum_{j=1}^{6} s_{\mathcal{I}_j} + 10^{-20}}, \quad \gamma = 1.5, \quad k = 1, \dots, 6$$
4. **专家截断 SwiGLU 计算**（对路由专家 $E_i$ 与共享专家 $E_{\text{shared}}$ 形式一致，阈值 $C = 10.0$）：
   $$g = \min(W_1 x,\ C), \qquad u = \text{clip}(W_3 x,\ -C,\ C)$$
   $$E_i(x, w) = W_2\Big(w \cdot \text{SiLU}(g) \odot u\Big)$$
5. **输出聚合**：
   $$y = E_{\text{shared}}(x, 1) + \sum_{k=1}^{6} E_{\mathcal{I}_k}(x, w_k)$$

### 4.2 单 Token 张量维度演进表

以单次前向中 batch 为 $N$ 个 Token（追踪单个 Token 时取 $N = 1$）为例，精确追踪每个中间张量的形状与 dtype：

| 阶段 | 张量名 / 语义 | 形状（$N$ Tokens） | 单 Token（$N=1$） | dtype / 布局 |
| :--- | :--- | :--- | :--- | :--- |
| Block 输入 | `x` (mHC 残差流) | `[B, S, 4, 5120]` | `[1, 1, 4, 5120]` | `bfloat16` |
| `hc_pre` + `ffn_norm` | 折叠并归一化输入 | `[N, 5120]` | `[1, 5120]` | `bfloat16`（Mega-MoE 额外同步写出 `FP8` + `sf`） |
| `Gate` 投影 | `logits = x @ W_gate^T` | `[N, 384]` | `[1, 384]` | `float32` |
| `Gate` 激活 | `scores = sqrtsoftplus(logits)` | `[N, 384]` | `[1, 384]` | `float32` |
| `Gate` 输出 | `topk_idx` / `topk_weights` | `[N, 6]` / `[N, 6]` | `[1, 6]` / `[1, 6]` | `int64`（DeepEP V2.6 线协议 `TokenLayout` 内打包为 `int32`） / `float32` |
| `EP Dispatch` 发送 | `x_fp8` + `x_sf` | `[N, 5120]` + `[N, 160]` | `[1, 5120]` + `[1, 160]` | `fp8_e4m3` + `ue8m0` (per-32) |
| `EP Dispatch` 接收 | 展平按专家排列 `moe_in` | `[M_recv, 5120]` | 跨卡汇聚（期望 $6N / \text{EP}$） | `fp8_e4m3` + TMA 列主序 `sf` |
| 路由专家 L1 输出 | `gate_up_proj_out` | `[M_recv, 4608]` | `[M_e, 4608]` | `bfloat16`（`2 × 2304`） |
| SwiGLU + 权重 + Cast | `down_in_hidden` | `[M_recv, 2304]` + `[M_recv, 72]` | `[M_e, 2304]` + `[M_e, 72]` | `fp8_e4m3` + `ue8m0` |
| 路由专家 L2 输出 | `moe_out_hidden` | `[M_recv, 5120]` | `[M_e, 5120]` | `bfloat16` |
| 共享专家中间态 | `shared_l1` → `shared_act` → `shared_out` | `[N, 4608]` → `[N, 2304]` → `[N, 5120]` | `[1, 4608]` → `[1, 2304]` → `[1, 5120]` | `bf16` → `fp8` → `bf16` |
| `EP Combine` 输出 | `y = y_routed + y_shared` | `[N, 5120]` | `[1, 5120]` | `bfloat16` |
| `hc_post` 回写 | `residual'` | `[B, S, 4, 5120]` | `[1, 1, 4, 5120]` | `bfloat16` |

### 4.3 参数量、激活比、Arithmetic Intensity 与通信/计算比推导 `[C]`

以下全部数值由精确维度 $d = 5120,\ d_{\text{inter}} = 2304,\ N_r = 384,\ N_s = 1,\ K = 6,\ L = 40$ 严格计算得出：

#### (1) 参数量与激活缩减比
- **单个专家参数量**（`w1, w2, w3` 无 bias）：$P_{\text{exp}} = 3 \cdot d \cdot d_{\text{inter}} = 3 \times 5120 \times 2304 = \mathbf{35,389,440}$ (**35.39M**)。
- **单层 MoE 总参数量**：$384 \times P_{\text{exp}}$（路由 `13.59B`）$+ P_{\text{exp}}$（共享 `35.39M`）$+ 384 \times 5120$（Gate `1.97M`）$= \mathbf{13.627\text{B}}$。
- **40 层总 MoE 参数量**：$40 \times 13.627\text{B} = \mathbf{545.08\text{B}}$（其中路由专家 **543.58B**，占骨干 552B 的 98.5%）。
- **激活参数缩减比**：
  - 仅路由专家：$K / N_r = 6 / 384 = \mathbf{1.5625\%}$（**64.0× 缩减**）；
  - 含共享专家：$(K+1) / (N_r+1) = 7 / 385 = \mathbf{1.8182\%}$（**55.0× 缩减**）。
- **整网 MoE 激活参数量**：
  - **Decode**（全 40 层执行）：$40 \times 7 \times 35.39\text{M} = \mathbf{9.91\text{B}}$（构成报告中 Decode `16B` 激活参数的主体）；
  - **Prefill**（CED 机制使大部分 prompt token 仅经 20 层 Causal Encoder）：$20 \times 7 \times 35.39\text{M} = \mathbf{4.95\text{B}}$（构成报告中 Prefill `8B` 激活参数的主体 `[B]` Tech Report §2.1, p.7）。

#### (2) MXFP4 显存占用
每个 MXFP4 权重元素平均占用 $0.5\text{ B (E2M1)} + \frac{1}{32}\text{ B (ue8m0)} = \mathbf{0.53125\text{ B}}$：
- **单个路由专家体积**：$35.39\text{M} \times 0.53125 = \mathbf{18.80\text{ MB}}$（对比 FP8 `35.42 MB`、BF16 `70.78 MB`）；
- **40 层路由专家总权重**（不含 EPLB 冗余副本）：**`288.78 GB`**（对比 FP8 `544.11 GB`、BF16 `1087.16 GB`）。
  - 在 `EP64` 且每卡 7 个物理专家（含冗余共 448 个槽位）时，每张 GPU 仅需承载 $40 \times 7 \times 18.80\text{ MB} \approx \mathbf{5.26\text{ GB}}$ 的路由专家权重 `[C]`！

#### (3) 单专家 GEMM 的 Arithmetic Intensity（算术强度）
设某个专家在一个 step 收到 $M$ 个 Token：
- 计算量：$\text{FLOPs}(M) = 2 \cdot M \cdot (3 \cdot d \cdot d_{\text{inter}}) = 6 \cdot M \cdot d \cdot d_{\text{inter}} = M \times \mathbf{70.78\text{ MFLOPs}}$；
- 总访存量（权重必读 1 次 + FP8/BF16 激活读写）：
  $$\text{Bytes}(M) = 18.80\text{ MB} + M \times \underbrace{\Big(d(1 + \tfrac{1}{32}) + 2 d_{\text{inter}} \cdot 2 + d_{\text{inter}}(1 + \tfrac{1}{32}) + 2d\Big)}_{27{,}112\text{ B/token}}$$

| 单专家 Token 数 $M$ | 计算量 (GFLOP) | 总访存 (MB) | **完整 AI (FLOP/B)** | 纯权重 AI ($\approx 3.76 M$) |
| ---: | ---: | ---: | ---: | ---: |
| `1` | 0.071 | 18.83 | **3.76** | 3.76 |
| `8` | 0.566 | 19.02 | **29.77** | 30.12 |
| `16` | 1.132 | 19.23 | **58.88** | 60.24 |
| `32` | 2.265 | 19.67 | **115.16** | 120.47 |
| `64` | 4.530 | 20.54 | **220.58** | 240.94 |
| `128` | 9.060 | 22.27 | **406.79** | 481.88 |
| `256` | 18.119 | 25.74 | **703.90** | 963.76 |
| `512` | 36.239 | 32.68 | **1,108.83** | 1,927.53 |
| `1024` | 72.478 | 46.56 | **1,556.54** | 3,855.06 |

> **关键洞察**：因为 V4.1-Flash 每 Token 仅命中 $6/384 = 1.56\%$ 的专家，Decode 时即使单卡并发 64 个 Token，若用 **EP8**（单卡 48 专家），平均每专家仅收到 $M = 64 \times 6 / 384 = \mathbf{1}$ 个 Token（AI = `3.76`，严重 HBM 带宽瓶颈）！而放大到 **EP64**（总 DP 并发 $64 \times 64 = 4096$ Tokens）后，平均每专家收到 $M = 4096 \times 6 / 384 = \mathbf{64}$ 个 Token（AI 跃升至 **`220.58`**）——这正是 Wide-EP 提升 Decode 算术强度与吞吐的第一性原理 `[C]` `[B]`（`inference_deployment_qa.md`, L293-L295）。

#### (4) Prefill vs Decode：Dispatch/Combine 通信成本与 Expert GEMM 计算成本比值
单 Token 单层（假设全部 $K=6$ 个路由专家均跨卡通信，最坏上界）：
- **Dispatch**（FP8 激活 + `ue8m0` per-32 scale）：$6 \times (5120 + 160) = \mathbf{31{,}680\text{ B}}$ (`30.94 KiB`)；
- **Combine**（BF16 输出）：$6 \times (5120 \times 2) = \mathbf{61{,}440\text{ B}}$ (`60.00 KiB`)；
- **双程 All-to-All 总通信量**：$\mathbf{93{,}120\text{ B}}$ (`90.94 KiB`)（对比未量化 BF16+BF16 的 `122,880 B` 节省 **24.2%**）；
- **单 Token 路由专家总计算量**：$6 \times 70.78\text{ MFLOPs} = \mathbf{424.67\text{ MFLOPs}}$；
- **计算/通信强度比**：$424.67\text{ MFLOP} / 93{,}120\text{ B} = \mathbf{4{,}560.5\text{ FLOP/B}}$。

在参考硬件模型下 `[D]`（以 SM100 级 NVLink 5 超节点为例，假设 FP8×FP4 有效 Tensor Core 算力 $F \approx 2{,}250\text{ TFLOPS}$、单向 NVLink 有效带宽 $B_{\text{nv}} \approx 900\text{ GB/s}$，即机器平衡点 $\approx 2{,}500\text{ FLOP/B}$）：
- **Prefill（大 Batch、小 EP2–8、计算受限）**：由于每专家 $M \gg 256$ 且部分路由专家命中本卡（真实远程比例 $(1 - 1/\text{EP})$，如 EP4 下仅 75% 跨卡），实际 $T_{\text{comm}} / T_{\text{comp}} \approx (0.75 \times 2500) / 4560.5 \approx \mathbf{0.41}$。通信完全可以被计算遮掩，因此官方采用最小 EP（EP2–8）以最小化 NVLink 流量 `[B]`（`inference_deployment_qa.md`, L47, L57）。
- **Decode（小 Batch、Wide-EP64–128、带宽与延迟敏感）**：几乎所有专家都跨卡（$63/64 \approx 98.4\%$），且当并发足够使计算脱离 HBM 带宽瓶颈后，若有效通信还要受小包启动延迟（`nvlink` / `symm_mem` 同步开销、木桶效应 `moe_lb ≈ 1.09`）影响，$T_{\text{comm}} / T_{\text{comp}}$ 迅速攀升至 **$\gtrsim 0.54$ 甚至主导端到端延迟**——这与官方 Q&A 所述“EP 超过 32 后不再提升，因脱离访存瓶颈后通信和同步成为新瓶颈”完全吻合 `[B]`（`inference_deployment_qa.md`, L293-L297）。

---

## 5. 真实源码定位

本章全部源码均锁定于 `sources/commits.json` 中的确切 Commit SHA：

| 模块 | 仓库与固定 Commit 永久链接 | 核心职责 |
| :--- | :--- | :--- |
| **HF Config** | [config.json#L12-L58](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L12-L58) | V4.1-Flash 精确 MoE 超参与 `expert_dtype: fp4` |
| **HF 参考 `Gate`/`Expert`/`MoE`** | [inference/model.py#L794-L907](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L794-L907) | 单卡/简易 TP 版 MoE 完整语义参考 |
| **HF `Linear` / `fp4_gemm`** | [inference/model.py#L181-L243](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L181-L243), [kernel.py#L562-L591](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py#L562-L591) | MXFP4 存储布局 `[N, K//2]` 与 mixed-precision GEMM |
| **DeepInfer 层调用入口** | [decoder_layer.py#L162-L175](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L162-L175) | `ffn_norm_forward` → `self.mlp(...)` 调度入口 |
| **DeepInfer MoE 参数容器** | [v4_modules/moe.py#L1-L112](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/moe.py#L1-L112) | `ReplicatedSharedExpert`、`TopKGate`、`FusedExperts` |
| **DeepInfer MoE 运行时** | [v4_modules/mlp.py#L154-L623](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L154-L623) | `DeepseekMoE`：权重重排、EPBuffer 与 Mega-MoE 双路径 |
| **DeepGEMM Mega-Gate / Mega-MoE** | [sm100_bf16_mega_gate.cuh#L25-L65](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_gate.cuh#L25-L65), [sm100_fp8_fp4_mega_moe_inference.cuh#L22-L85](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L22-L85) | SM100 融合门控与全融合 Dispatch+GEMM+SwiGLU+Combine 内核 |
| **TileKernels `sqrt_softplus`** | [sqrt_softplus.py#L9-L144](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/sqrt_softplus.py#L9-L144) | CUDA / Ascend 前后向高精度算子实现 |
| **TileKernels Gate Kernel** | [moe_topk_gate_forward_cuda.py#L22-L293](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/moe_topk_gate_forward_cuda.py#L22-L293) | 单 Warp/Token 融合激活、双偏置 Top-K、归一化、EPLB 质数哈希 |
| **EPLB 开源参考实现** | [EPLB/eplb.py#L5-L164](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py#L5-L164) | 静态负载 `balanced_packing` / `replicate_experts` |
| **DeepInfer 在线 EPLB** | [eplb/policy.py#L15-L125](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/policy.py#L15-L125), [eplb/\_\_init\_\_.py#L45-L292](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L45-L292) | 滚动窗口统计、`eplb_batch_greedy`、NVLink 镜像权重 Shuffle |
| **LPLB 早期研究仓库** | [LPLB/lplb/planner.py#L38-L266](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/planner.py#L38-L266) | 静态拓扑 `r2o` + 单 SM IPM LP Token 动态重路由 |

---

## 6. 逐行中文源码注释与深度解剖

### 6.1 单 Token 追踪 Path A：HF 参考实现（`Gate` / `Expert` / `MoE`）

源码来源：`sources/hf_v41_flash/inference/model.py` `[A]` [model.py#L811-L906](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L811-L906)。这是理解数学语义的最纯净视图：

```python
# === Gate.forward (model.py L811-L829) ===
def forward(self, x: torch.Tensor, image_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    # [N, 5120] @ [5120, 384] -> [N, 384]，全程转 FP32 防数值精度损失
    scores = linear(x.float(), self.weight.float()) / self.gate_temp
    if self.score_func == "softmax":
        scores = scores.softmax(dim=-1)
    elif self.score_func == "sigmoid":
        scores = scores.sigmoid()
    else:
        # V4.1-Flash 默认分支: sqrtsoftplus = sqrt(log(1 + exp(logits)))
        scores = F.softplus(scores).sqrt()
    bias = self.bias                                              # 文本模态偏置 [384], FP32
    if image_mask is not None and self.bias_vl is not None:
        # noaux_tc_for_vl: 图像 span 内 token 切换为专属视觉偏置 bias_vl
        bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl, bias)
    # 关键! 仅在 topk 排序时叠加 bias，随后用无偏的 scores 回查权重
    indices = (scores + bias).topk(self.topk, dim=-1)[1]          # [N, 6], int64
    weights = scores.gather(1, indices)                           # [N, 6], float32
    if self.norm_topk_prob and self.topk > 1:
        # 分母加 1e-20（而非 norm_eps），严格对齐训练数值实现
        weights /= weights.sum(dim=-1, keepdim=True) + 1e-20
    weights *= self.route_scale                                   # 乘以 routed_scaling_factor = 1.5
    return weights, indices

# === Expert.forward (model.py L843-L853) ===
def forward(self, x: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    dtype = x.dtype
    # w1/w3: 路由专家为 MXFP4 权重（linear() 自动将 x 量化为 FP8 后调用 fp4_gemm）
    gate = self.w1(x).float()                                     # [M_e, 2304], 转 FP32 计算激活
    up = self.w3(x).float()                                       # [M_e, 2304]
    if self.swiglu_limit > 0:                                     # V4.1-Flash: swiglu_limit = 10.0
        up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)   # up 双边截断 [-10, 10]
        gate = torch.clamp(gate, max=self.swiglu_limit)                       # gate 仅上边截断 <= 10
    x = F.silu(gate) * up                                         # SwiGLU
    if weights is not None:
        x = weights * x                                           # 在 w2 之前乘入路由权重 [M_e, 1]
    return self.w2(x.to(dtype))                                   # [M_e, 2304] -> [M_e, 5120]

# === MoE.forward (model.py L891-L906) ===
def forward(self, x: torch.Tensor, image_mask: torch.Tensor | None = None) -> torch.Tensor:
    shape = x.size()                                              # [B, S, 5120]
    x = x.view(-1, self.dim)                                      # 展平为 [N, 5120]
    weights, indices = self.gate(x, None if image_mask is None else image_mask.flatten())
    y = torch.zeros_like(x, dtype=torch.float32)                  # FP32 累加缓冲防舍入误差
    counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
    for i in range(self.experts_start_idx, self.experts_end_idx): # 仅遍历本 rank 持有的专家分片
        if counts[i] == 0:
            continue                                              # 跳过未命中的专家（稀疏性）
        expert = self.experts[i]
        idx, top = torch.where(indices == i)                      # 找选中专家 i 的 token 行与槽位
        y[idx] += expert(x[idx], weights[idx, top, None])
    if world_size > 1:
        dist.all_reduce(y)                                        # HF 简易版用 All-Reduce 合并各卡部分和
    y += self.shared_experts(x)                                   # 叠加共享专家（FP8 权重，每个 token 必经）
    return y.type_as(x).view(shape)                               # 恢复 [B, S, 5120] 返回给 Block.hc_post
```

> **解剖要点**：HF 参考实现为了简洁清晰，在分布式下采用“**每个 rank 持有部分专家 + `dist.all_reduce(y)`**”，而不是生产级 `All-to-All` Dispatch/Combine。当 $N$ 较大时 `for` 循环逐专家 launch kernel 与 `all_reduce` 全量 `[N, 5120]` 会严重浪费性能，仅适合小规模验证与单测对齐。

---

### 6.2 单 Token 追踪 Path B：DeepInfer 生产实现（`DeepseekMoE` 双路径）

在 DeepInfer 中，`DeepseekDecoderLayer.forward` 先执行 `self.ffn_norm_forward(hidden_states, residual)` `[A]` [decoder_layer.py#L162](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L162)——若启用了 Mega-MoE，此步通过 `fused_norm_cast_kwargs` **直接将 RMSNorm + FP8 量化输出原地写进 `sym_buffer.x` / `sym_buffer.x_sf`** `[A]` [mlp.py#L280-L307](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L280-L307)，消除一次多余的 HBM 拷贝！随后调用 `DeepseekMoE.forward`：

```python
# === DeepseekMoE.gate_forward (v4_modules/mlp.py L365-L403) ===
def gate_forward(self, hidden_states, input_metadata, out=None):
    # ... 省略 memory profiling 用的 simulated_imbalance_ratio 分支 ...
    images_seq_mask = getattr(input_metadata, "images_seq_mask", None)
    eplb_layer = self._eplb_layer()                               # 获取本层 EPLB 映射表（GPU 常驻）
    # 调用 DeepGEMM SM100 融合内核 bf16_mega_gate：
    # 融合 BF16 投影 + sqrtsoftplus + 双偏置 Top-6 + 归一化*1.5 + 逻辑->物理映射
    topk_idx, topk_weights = deep_gemm.bf16_mega_gate(
        hidden_states, self.gate.weight,
        num_topk=self.num_topk,                                   # 6
        use_shared_as_routed=False, num_shared_experts=0,
        routed_scaling_factor=self.routed_scaling_factor,         # 1.5
        ep_rank=self.ep_rank,
        mask=input_metadata.valid_token_mask,
        bias=self.e_score_correction_bias,                        # 文本偏置 [384], FP32
        image_bias=self.e_score_correction_bias_vl if images_seq_mask is not None else None,
        image_token_mask=images_seq_mask,
        to_physical_map=eplb_layer.logical_to_physical_map,       # [384, num_redundant+1]
        logical_count=eplb_layer.logical_count,                   # [384]
        scoring_func=self.scoring_func,                           # "sqrtsoftplus"
        out=out,                                                  # Mega-MoE 下直写 sym_buffer.topk_idx/weights
    )
    return topk_idx, topk_weights

# === 路径 B1: Mega-MoE 全融合路径 (v4_modules/mlp.py L528-L563) ===
# 启用条件 (L190-L194): PG.is_within_nvl_domain(ep_group) 且 mma_type ∈ {fp8xfp4, fp8xfp8, bf16xbf16}
def mega_moe_forward(self, hidden_states, hidden_states_bf16, input_metadata):
    sym_buffer = self.sym_buffer                                  # NVLink 对称内存池 (SymmBuffer)
    num_tokens = hidden_states_bf16.shape[0]
    self.gate_forward(
        hidden_states_bf16, input_metadata,
        out=(sym_buffer.topk_idx[:num_tokens], sym_buffer.topk_weights[:num_tokens]),
    )
    if self.use_fp8_act:
        # 零拷贝断言：上一层 ffn_norm_forward 已原地写入 sym_buffer
        assert hidden_states[0].data_ptr() == sym_buffer.x.data_ptr()
        assert hidden_states[1].data_ptr() == sym_buffer.x_sf.data_ptr()
    out = torch.empty((num_tokens, self.hidden_size), dtype=torch.bfloat16, device="cuda")
    # 单个 Persistent Kernel 融合：NVLink Dispatch + L1 FP8xFP4 + SwiGLU(clamp=10)
    # + L2 FP8xFP4 + Shared Expert + NVLink Combine + 累计 expert_count 统计
    self.mega_moe_func(
        out,
        self._weight_and_sf(self.gate_up_proj_weight),            # 经 gate/up 交错 & UTCCP 转置的 MXFP4 权重
        self._weight_and_sf(self.down_proj_weight),
        sym_buffer,
        **self.shared_weights_kwargs,                             # Shared Expert FP8 权重
        cumulative_local_expert_recv_stats=self._eplb_layer().expert_count,
        activation=self.activation_type,                          # "swiglu"
        activation_clamp=self.swiglu_clamp_value,                 # 10.0
        fast_math=True,
    )
    self._finish_decode_step(input_metadata)                      # 最后一层触发 eplb.update_step (入 CUDA Graph)
    return out

# === 路径 B2: 非融合 EPBuffer 路径 (v4_modules/mlp.py L580-L623) ===
# 跨 NVLink 域（如跨机 IB EP）时的回退路径
topk_idx, topk_weights = self.gate_forward(hidden_states_bf16, input_metadata)
# 1. DeepEP V2.6 (NCCL GIN / GDAKI) All-to-All Dispatch（已移除 V1/NVSHMEM/IBGDA；按 expert_alignment 对齐并累计 expert_count）
event_overlap = self.dispatch(hidden_states, topk_idx, topk_weights, input_metadata, None)
moe_in_hidden, _dispatched_topk_idx, dispatched_topk_weights, handle = event_overlap.current_stream_wait()
# 2. Grouped GEMM L1 (FP8xFP4) -> 融合 SwiGLU+clamp+乘权重+FP8 quant -> Grouped GEMM L2 (FP8xFP4)
moe_out_hidden = self.routed_experts_forward(
    moe_in_hidden, dispatched_topk_weights,
    handle.psum_num_recv_tokens_per_expert, expected_m=None,
)
# 3. 限制计算 SM 数，让 shared_forward 与 EPBuffer.combine 异步重叠！
combine_pre_evt = self.ep_buffer.capture()
with limit_num_sms(envs.DEEPINFER_USERBUFFER_COMM_SMS, enabled=PLATFORM.is_gpu):
    shared_out = self.shared_forward(hidden_states)
event_overlap = self.combine(moe_out_hidden, shared_out, handle, combine_pre_evt)
moe_combined_hidden, _combined_topk_weights = event_overlap.current_stream_wait()
self._finish_decode_step(input_metadata)
return moe_combined_hidden
```

> **细节洞察**：留意 `L565-L569` 的 `_finish_decode_step`——在 Decode 阶段，只有**最后一个 MoE 层**（`layer_idx == expert_lb.num_moe_layers - 1`）调用 `expert_lb.update_step(False)`，把本 step 的 `expert_count` 写进滚动窗口并清零，且该算子被**一并捕获进 CUDA Graph** 中 `[A]` [eplb/\_\_init\_\_.py#L135-L147](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L135-L147)，实现零 CPU 开销的在线负载采样！

---

### 6.3 单 Token 追踪 Path C：TileKernels `sqrt_softplus` 与 `moe_topk_gate_forward_cuda`

TileKernels 提供了独立可移植的 TileLang MoE Gate 实现（覆盖 CUDA 与 Huawei Ascend 后端）`[A]` [sqrt_softplus.py#L23-L26](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/sqrt_softplus.py#L23-L26), [moe_topk_gate_forward_cuda.py#L205-L288](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/moe_topk_gate_forward_cuda.py#L205-L288)：

```python
# === sqrt_softplus.py L23-L25 (CUDA 分支) ===
@T.macro
def sqrt_softplus_forward_cuda(x: T.Ref):
    # x > 20 时 exp(x) 仅产生可忽略误差 (< 2e-9)，直接跳过 log1p/exp 防 float32 溢出
    return T.sqrt(T.Select(x > 20.0, x, T.log1p(T.exp(x))))
# （Ascend 分支 L97-L100 使用 exp(-|x|/2) + 8 阶 Horner 多项式逼近 sqrt(log1p(q))，
#   并在反向传播 y^2 < 1 时用 5 阶 Horner 多项式避免 y -> 0 的 0/0 数值抵消）

# === moe_topk_gate_forward_cuda.py L205-L288 (每 Warp = 32 线程负责 1 个 Token) ===
# 384 个专家均分给 32 个 lane，每 lane 仅持 12 个元素（向量化宽度 4）
for i in T.unroll(0, T.ceildiv(num_routed_experts, num_vectorize * warp_size)):
    ...
    scores_local[local_idx] = sqrt_softplus_forward_cuda(scores_local[local_idx])
    # 原分写入 warp 独占的 shared memory 行，供 Top-K 后无偏回查
    scores_wo_bias_shared[token_idx, expert_idx] = scores_local[local_idx]
    scores_local[local_idx] += bias_local[local_idx]              # 叠加 text 或 image bias

# 连续 6 轮寄存器+shfl_xor 规约取 Top-6（同分取小索引保证确定性）
for k in T.unroll(num_topk):
    # ... 局部扫 12 个元素找 winner，5 步 butterfly shfl_xor 全 warp 归约 ...
    if lane_idx == k:
        topk_idx_var = winner_idx                                 # 每个 lane 只存 1 个标量，杜绝 local mem 溢栈

# 仅前 6 个 lane 回查无偏原分 -> warp_reduce_sum -> 归一化乘 1.5
topk_sum_var = topk_score_var
warp_reduce_sum(topk_sum_var)
topk_sum_var += 1e-20
if lane_idx < num_topk:
    topk_score_var = topk_score_var / topk_sum_var * routed_scaling_factor

# EPLB 逻辑->物理映射：质数哈希打散热点专家到多个物理副本
if to_physical_map_exists and lane_idx < num_physical_topk:
    logical_expert_idx = topk_idx_var
    num_duplicates = logical_count[logical_expert_idx]
    duplicate_idx = (ep_rank + global_token_idx * 23333) % num_duplicates
    topk_idx_var = to_physical_map[logical_expert_idx, duplicate_idx]
```

> **精妙 Kernel 技巧**：
> 1. 仅前 `num_topk=6` 个 lane 各自持有 1 个标量 `topk_idx_var`（而非开辟动态下标数组 `topk_idx[6]`），迫使编译器将其留在寄存器而非 spill 到慢速 local memory（L247-L250）；
> 2. 选专家直接用寄存器中的 `scores_local`（已加 bias），原分则暂存在 1.5 KiB/token 的 shared memory 中，避免重新读全局显存；
> 3. `scores_local` 载入后立刻做 `T.isfinite` 检查（L202-L203），确保异常 NaN/Inf 不会悄无声息地污染路由。

---

## 7. 执行流程与内存布局

### 7.1 MXFP4 与 Mega-MoE 权重内存布局

为了让 SM100 Tensor Core 在单条 `tcgen05` 指令中高效吞吐 **FP8 激活 × MXFP4 权重**，权重与缩放因子在加载期经历三级布局变换 `[A]` [scaling-factor-format.md#L395-L440](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/docs/scaling-factor-format.md#L395-L440), [mlp.py#L47-L112](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L47-L112)：

1. **原始 HF 布局**：`weight: [N, K//2]`（`float4_e2m1fn_x2`），`scale: [N, K//32]`（`float8_e8m0fnu`）。
2. **Packed `int32` MN-major SF（Section 3 契约）**：每 4 个沿 `K` 连续的 `ue8m0` 指数按小端字节打包为 1 个 `int32`，形状变为 `[num_local_experts, mn, ceil_div(K, 128)]`，步长 `[..., 1, align(mn, 4)]` 满足 TMA 对齐。
3. **Mega-MoE 专用重排（`transform_weights_for_mega_moe_inference`）**：
   - 将 L1 的 `gate` 与 `up` 行按 **8 行粒度交错排列**（权重和 SF 同步交错），使 epilogue 无需跨半矩阵读取就能就地计算 `SiLU(gate) * up` `[A]` [inference.py#L97-L132](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/mega_moe/inference.py#L97-L132)；
   - 对 L1 与 L2 的 SF 施加 **UTCCP 128 行内转置**：`reshape(-1, 4, 32, packed_sf_k).transpose(2, 3)`（要求 `mn % 128 == 0`，而 $2304 = 18 \times 128$、$5120 = 40 \times 128$ 均完美整除！`[C]`）`[A]` [utils.py#L4-L18](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/mega_moe/utils.py#L4-L18)。

#### 图 7.1a：MXFP4（32×E2M1 + `UE8M0`）权重与 `int32` SF 位/字节布局

```text
╔══════════════════════════════════════════════════════════════════════════════╗
║  1 个 MXFP4 量化块（沿 K 维连续 32 个权重元素）= 16 B 数据 + 1 B 缩放因子   ║
║  平均存储开销 = 17 B / 32 elem = 0.53125 B/elem (4.25 bit/elem)             ║
╚══════════════════════════════════════════════════════════════════════════════╝

[Weight Block: 16 Bytes = float4_e2m1fn_x2 × 16]
  Byte:    B0        B1        B2     ...    B15
        +----+----+----+----+----+----+...+----+----+
  Bits: |7..4|3..0|7..4|3..0|7..4|3..0|   |7..4|3..0|
  Elem: | w1 | w0 | w3 | w2 | w5 | w4 |   |w31 |w30 |
        +----+----+----+----+----+----+...+----+----+
         高半字节  低半字节            高半字节 低半字节
         (奇数索引) (偶数索引)    每个 E2M1 = [s:1b | exp:2b | mant:1b]

[Scale Factor: 4 个连续 K-block 的 UE8M0 小端打包 -> 1 × int32 (覆盖 128 列)]
  Bit:    31······24  23······16  15·······8   7········0
        +-----------+-----------+-----------+-----------+
  Exp:  | sf[4k+3]  | sf[4k+2]  | sf[4k+1]  | sf[4k+0]  |  (纯 8-bit 指数 2^(e-127))
        +-----------+-----------+-----------+-----------+
          K+96..127   K+64..95    K+32..63    K+0..31
          (<< 1u)     (>> 7u)     (>> 15u)    (>> 23u)   <- 由 float32 指数域提取

[MN-Major TMA 对齐存储: shape=[num_local_experts, mn, ceil(K/128)], stride=(..., 1, align(mn,4))]
  Offset (int32):  0    1    2   ...  m-1  [pad] | m'   m'+1  ...
  Content:        m0   m1   m2   ... m_{n-1} __  | m0    m1   ...  (K-slice 1)
                  <-------- K-slice 0 ---------->  <-- K-slice 1 ->
```

#### 图 7.1b：Mega-MoE L1 `8-row` gate/up 交错与 UTCCP `4×32` 预转置

```text
Step A: _interleave_weights(t, gran=8)  ── 仅作用于 L1 的 weight 与 SF
  交错前 [gate | up] (共 2×2304 = 4608 行):
  +----------+----------+-----+----------+----------+----------+-----+----------+
  | gate 0-7 | gate8-15 | ... |g2296-2303|  up 0-7  |  up 8-15 | ... |u2296-2303|
  +----------+----------+-----+----------+----------+----------+-----+----------+
                                        │
                                        ▼  stack([gate_blk8, up_blk8], dim=2)
  交错后 (epilogue 可就地配对计算 SiLU(gate) * up):
  +----------+----------+----------+----------+-----+-----------+-----------+
  | gate 0-7 |  up 0-7  | gate8-15 |  up 8-15 | ... |g2296-2303 |u2296-2303 |
  +----------+----------+----------+----------+-----+-----------+-----------+

Step B: _transpose_sf_for_utccp(sf)     ── 作用于 L1 SF (4608=36×128) 与 L2 SF (5120=40×128)
  单个 128 行 Tile 内 (shape: [4, 32, packed_sf_k], int32):
  转置前 (行优先看 4×32):                   转置后 .transpose(2, 3) (UTCCP 硬件期望):
  +---------------------------+             +---------------------------+
  | g=0: r0,  r1,  ..., r31   |             | t=0:  r0,  r32, r64, r96  |
  | g=1: r32, r33, ..., r63   |  ────────►  | t=1:  r1,  r33, r65, r97  |
  | g=2: r64, r65, ..., r95   |  reshape +  | ...                       |
  | g=3: r96, r97, ..., r127  |  transpose  | t=31: r31, r63, r95, r127 |
  +---------------------------+             +---------------------------+
  注：要求 mn % 128 == 0；V4.1-Flash 的 2304/4608/5120 均满足整除约束。
```

#### 图 7.1c：DeepEP V2.6 EP Token Dispatch Payload（`TokenLayout`）字节结构

> 来源：`deep_ep/include/deep_ep/layout/ep/token.cuh#L10-L82` 与 `common/compiled.cuh#L67-L68`（`kNumTMAAlignmentBytes=32`、`kNumRDMAAlignmentBytes=64`）`[A]`。注意：**`TokenLayout` 线协议中 `topk_idx` 固定为 32-bit `int32`**（而非 HF/PyTorch 外层的 `int64`）。以 `hidden=5120, fp8_e4m3, gran_k=32, num_topk=6, with_metadata=true` 计算单槽位字节偏移：

```text
Offset (B)  0                 5120     5280   5304   5328 5332     5356  5376    5408
            +-------------------+--------+------+------+----+--------+-----+-------+
Field:      |  hidden (x_fp8)   |   sf   | idx  |  w   |src | llist  | pad | mbar  |
Type:       |  fp8_e4m3[5120]   |ue8m0x  |int32 |fp32  |int |int32[6]|  —  |mbarr  |
            |                   |  160   | [6]  | [6]  | 32 |        |     |(opt.) |
Size (B):   |      5,120        |  160   |  24  |  24  |  4 |   24   | 20  |  32   |
Align:      |    32B aligned    |  32B   |<----- 76B -> align 32B=96B ---->| 32B   |
            +-------------------+--------+------+------+----+--------+-----+-------+
            |<--------- data = align(5120 + 160 + 96, 64) = 5,376 B ------>|
            |<--- kWithMBarrier=true: 5,376 + align(sizeof(mbarrier),32) = 5,408 B |
```

- **字段释义**：`idx` = 物理专家编号 `topk_idx`（`int32[6]`）；`w` = 归一化路由权重 `topk_weights`（`fp32[6]`）；`src` = `src_token_global_idx`（`int32`，`with_metadata=true` 时存在）；`llist` = `linked_list_idx[6]`（`int32[6]`，用于多专家去重链表）；`mbar` = `ptx::mbarrier`（`sizeof=8 B`，按 32 B 对齐为 `32 B`）。
- **与 §4.3 逻辑字节数的关系**：§4.3 的 `31,680 B`（`6 × (5120+160)`）为**纯激活+SF 的逻辑上界**；实际 `DeepEP V2.6` 走 **NCCL GIN (`GDAKI`)**（已移除 V1/NVSHMEM/IBGDA）传输时，同一 Token 若发往多个专家都在同一目标卡上，可按 rank 去重仅发送 1 个 `TokenLayout` 槽位（`5,376`/`5,408 B`），且额外包含 `idx/w/src/llist` 元数据与对齐填充 `[A]` `[C]`。

### 7.2 EPLB 在线重排流程与内存零额外拷贝

DeepInfer 在 NVLink 超节点内执行 EPLB 在线重排时（每 1,000 Prefill steps 或 10,000 Decode steps `[B]` `inference_deployment_qa.md`, L127, L131）：
1. **逐层分布式归约**：`_aggregate_local_history()` 仅保留本 rank 负责的 `layer % ep_size == rank` 层历史，复用单层 `[H, E]` scratch 缓冲，避免构造全量 `[H, L, E]` 张量 `[A]` [eplb/\_\_init\_\_.py#L217-L238](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L217-L238)；
2. **分布式并行计算新布局**：各 rank 仅计算自己负责层的 `eplb_replicate` 与 `eplb_batch_greedy`，再经一次 `all_gather_into_tensor` 广播全局映射 `[A]` [policy.py#L97-L125](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/policy.py#L97-L125)；
3. **单层 `symm_mem` 镜像原地 Shuffle**：仅额外分配 **1 层** 权重的对称显存镜像 buffer，逐层通过 NVLink 从对端直接拉取目标专家权重原地覆盖，随后原子更新 `physical_to_logical_map` / `logical_to_physical_map` / `logical_count` `[A]` [eplb/\_\_init\_\_.py#L202-L215,L261-L278](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L202-L215)。

### 7.3 推理系统整体内核数与异步重叠

得益于 `Mega-Gate`、`Mega-MoE`、`Mega-mHC` 等融合内核，DeepSeek-V4.1-Flash 在绝大多数 Transformer 层（CSA2 Reuse Mode）中，**Prefill 整层仅执行 15 个 kernel，Decode 整层仅执行 11 个 kernel** `[B]` Tech Report §3.2, p.18-19。其中 MoE 部分在 Mega-MoE 路径下被极致压缩为仅 **2 个核**：`bf16_mega_gate` + `fp8_fp4_mega_moe_inference`。

---

## 8. 性能数据与瓶颈分析

### 8.1 官方生产部署实测数据 `[B]`

以下数据全部来自 DeepInfer 官方部署文档 [inference_deployment_qa.md](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md)：

| 阶段 | 推荐并行度 | EPLB 冗余专家起始配置 | 统计窗口 / 重排间隔 | 实测 `moe_lb`（最慢 rank / 平均） | 核心瓶颈与权衡 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Prefill** | **EP2–8 / DP2–8**（HBM 允许下取最小 EP） | 4 冗余/卡（向上取整至 `ep_size` 倍数） | 100 steps / 1,000 steps | **`1.045`** (EP2DP2)<br>**`1.074`** (EP4DP4) | 单专家 batch 已足够大；更小 EP 降低 NVLink 通信与 DP/EP 倾斜 |
| **Decode** | **EP64–128 / DP64–128**（Wide-EP） | 1 冗余/卡（如 EP64 → 向上取整至 448 = **7 物理专家/卡**） | 1,000 steps / 10,000 steps | **`1.090`** (EP64) | 增大 EP 提升 AI 摆脱 HBM 访存墙；超过 EP32 后需警惕通信/同步开销与跨作业 NVLink 干扰 |

### 8.2 常见性能瓶颈与定位清单

1. **为什么 Decode 扩展到 EP64 以上时 Mega-MoE 增速放缓？**
   当单专家 Token 数达到计算受限区（$M \gtrsim 64\text{–}128$）后，继续增大 EP 不再显著提升 Tensor Core 利用率，反而引入更多跨卡 NVLink 同步屏障与更小粒度的通信消息；且若同一超节点内多个作业共享 NVLink 域，会产生带宽争抢 `[B]`（`inference_deployment_qa.md`, L293-L297）。
2. **为什么不开启 TP（张量并行）或 CP（上下文并行）？**
   - TP 通信量过大，只要单卡 HBM 装得下模型（Wide-EP 下每卡路由专家仅 ~5.26 GB），均不使用 TP；
   - 官方实测 CP 端到端比 DP 慢最高 **5%**，且 CP 虽然改善了 DP 均衡，却**恶化了 EP 负载均衡** `[B]`（`inference_deployment_qa.md`, L65-L69）。
3. **EPLB 窗口与重排周期的冷启动陷阱**：
   为了避免刚启动时长时间处于倾斜状态，DeepInfer 在构造函数中将**首次重排提前至 1/4 周期**（`initial_rearrangement_delay = max(1, interval // 4)`）`[A]` [eplb/\_\_init\_\_.py#L124-L126](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L124-L126)。同时 `preserve_statistics()` 确保 warmup、CUDA Graph 捕获和 profiling 期间不会污染真实线上计数 `[A]` [eplb/\_\_init\_\_.py#L491-L512](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L491-L512)。
4. **Prefill 与 Decode 整集群收益**：配合完整 LB 体系（EPLB + PLB + DLB + VELB），线上系统可达理想完全均衡离线基准的 **约 80%** 吞吐；单集群每日服务 **155T tokens** `[B]`（`inference_deployment_qa.md`, L17, L155）。

### 8.3 线上排障、性能剖析与源码精读路线（Debug, Profiling & Reading Playbook）

#### A. 4 个典型 MoE 生产排障场景

| 排障场景 | 典型症状 | 根因排查清单（指标 / 源码 / 环境变量） | 处置与验证 |
| :--- | :--- | :--- | :--- |
| **1. 热点专家导致 Straggler** | Wide-EP 下步时尾延迟毛刺增大，All-to-All 屏障等待时间显著拉长，Nsight 中多数卡处于 `combine`/`mbarrier` 自旋 | ① 开启 `DEEPINFER_SHOW_EPLB_DETAIL=1` 查看单层 `rank_loads` 与 `logical_count` 分布；<br>② 核查质数哈希打散 `(ep_rank + global_token_idx * 23333) % num_duplicates` 是否生效；<br>③ 检查同 NVLink 超节点是否存在跨作业带宽争抢 `[B]`（`inference_deployment_qa.md`, L293-L297）；<br>④ 核实 `DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS` 是否足额（如 Decode 至少 1 冗余/卡且总量整除 `ep_size`） | 适度上调冗余副本数或缩短重排周期；隔离超节点共享 NVLink 噪声；验证最慢/平均 rank 耗时差收窄且 `T_comm` 下降 |
| **2. `moe_lb` 持续升高** | 日志中 `moe_lb`（`DEEPINFER_MOE_LB_STAT_INTERVAL` 默认每 128 步上报）明显高于 Prefill `1.045–1.074` / Decode `1.090` 基线 | ① 确认 `DEEPINFER_EXPERT_COUNT_WINDOW_SIZE`（默认 `100`）≤ `DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL`（否则 `eplb/__init__.py#L109-L113` 报错或窗口过期滞后）；<br>② 排查 warmup / profiling / CUDA Graph 捕获是否绕过了 `preserve_statistics()` 污染滚动窗口；<br>③ 检查是否误开 **CP（上下文并行）**（官方实测会恶化 EP 均衡）；<br>④ 检查多模态流量突增时 `bias_vl` 是否与当前数据分布匹配、以及刚启动是否仍在 `interval // 4` 首次重排延迟窗口内 | 校正窗口/重排比例（Prefill `100/1000`、Decode `1000/10000`）；关闭 CP 回归 DP；若需压测极端基线可临时对照 `DEEPINFER_FORCE_LOAD_BALANCE=1` 量化纯均衡损失 |
| **3. Mega-MoE 退化至 `EPBuffer` 路径** | 吞吐骤降，Nsight/PyTorch Profiler 显示 MoE 层不再是 2 个核（`bf16_mega_gate` + `fp8_fp4_mega_moe_inference`），而退回 `dispatch` + `grouped_gemm` + `swiglu` + `combine` 多核流 | ① 逐项检查 [mlp.py#L190-L194](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L190-L194) 三要素：<br>  - `PG.is_within_nvl_domain(PG.expert_parallel_group())`（跨机 IB EP 必退回 `EPBuffer`）；<br>  - `self.mma_type ∈ ("fp8xfp4", "fp8xfp8", "bf16xbf16")`；<br>  - 非 GPU 平台且非 `fp8xfp4`；<br>② 若确认需走 `EPBuffer`（`DeepEP V2.6` **NCCL GIN `GDAKI`**），检查 `DEEPINFER_USERBUFFER_COMM_SMS` 是否合理，并核实 `shared_forward` 是否在 `limit_num_sms` 下与 `combine` 重叠 | 将 Decode EP 尽量收拢至 NVLink 超节点内恢复 Mega-MoE；跨机场景按带宽/算力比调优 `DEEPINFER_USERBUFFER_COMM_SMS`，并验证 `sym_buffer` 零拷贝断言通过 |
| **4. SwiGLU `swiglu_limit` 数值异常** | 输出出现 `NaN`/`Inf`、`TileKernels` `T.isfinite` 校验报警、或与 HF 参考实现对齐时误差/KL 散度陡增 | ① 核对截断方向：`up = clip(up, -10.0, 10.0)`（**双边**）、`gate = clamp(gate, max=10.0)`（**仅上边**），检查 `swiglu_clamp_value` 是否漏传或误写为 0；<br>② 检查 MXFP4 权重加载与 `per_token_cast` 的 `ue8m0` SF 打包方向（小端 4-slice `int32`）与 UTCCP 转置；<br>③ 对比 Mega-MoE `fast_math=True` vs HF FP32 路径的边界差异，确认是否因单 block 内异常 outlier 撑爆 `ue8m0` 指数导致正常激活下溢归零 | 用 HF `Expert.forward`（FP32 `silu(gate)*up`）做逐层 same-input 对齐定位首个误差放大的层与算子；核查 `clamp(10.0)` 与 `l1_sf` 布局后重跑单测与 ppl 回归 |

#### B. 3 阶段源码精读路线

1. **Stage 1（15 分钟，建立语义真值）**：精读 HF 参考实现 [config.json#L12-L58](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L12-L58) 与 [inference/model.py#L794-L907](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L794-L907)，亲手核算 `sqrtsoftplus`、双模态 `bias`/`bias_vl`、`+1e-20`、`route_scale=1.5` 与 `swiglu_limit=10.0`。
2. **Stage 2（30 分钟，看懂生产双路径与在线 EPLB）**：精读 DeepInfer [v4_modules/mlp.py#L47-L112](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L47-L112)（权重变换）、`L190-L623`（`Mega-MoE` vs `EPBuffer` 与 `shared_forward` 异步重叠），再读 [eplb/\_\_init\_\_.py#L105-L292](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L105-L292) 与 [policy.py#L15-L125](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/policy.py#L15-L125)。
3. **Stage 3（45 分钟，下潜 Kernel 与线协议）**：精读 TileKernels [moe_topk_gate_forward_cuda.py#L22-L293](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/moe_topk_gate_forward_cuda.py#L22-L293) 与 [sqrt_softplus.py#L9-L144](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/sqrt_softplus.py#L9-L144)；对照 DeepGEMM [inference.py#L97-L160](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/mega_moe/inference.py#L97-L160) / [scaling-factor-format.md#L391-L445](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/docs/scaling-factor-format.md#L391-L445) 与 DeepEP V2.6 [token.cuh#L10-L82](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/layout/ep/token.cuh#L10-L82) 完成字节级对账。

---

## 9. 关键结论与模块关系

### 本章核心结论

1. **极致细粒度 + 极致低精度**：V4.1-Flash 以 **384 选 6**（`1.56%` 路由激活率）+ **MXFP4 路由权重**（`18.80 MB/expert`）+ **`swiglu_limit=10.0`** 实现了 552B 骨干下仅 9.91B（Decode）/ 4.95B（Prefill）的 MoE 激活量，将 Wide-EP64 下单卡路由权重压至 **~5.26 GB**。
2. **无分组限制 + `sqrtsoftplus` 双模态路由**：相比 V3 的 `256/Top-8/sigmoid/8选4`，V4.1-Flash 取消分组限制、引入独立打分平滑函数 `sqrtsoftplus` 和文本/图像双偏置 `noaux_tc_for_vl`，兼顾全局专家分工、梯度稳定性与多模态均衡。
3. **EPLB 是 Wide-EP 落地的关键，而 Mega-MoE 是 NVLink 域内的终极形态**：在线滚动窗口 `eplb_batch_greedy` + 质数哈希打散 + 单层 `symm_mem` Shuffle 将线上 `moe_lb` 稳定在 `1.045–1.090`；DeepGEMM `bf16_mega_gate` + `fp8_fp4_mega_moe_inference` 将 Dispatch、GEMM、SwiGLU、Shared Expert 和 Combine 熔炼为单核。
4. **LPLB 是有价值的早期探索**：单 SM IPM 求解证明了动态逐 batch Token 重定向的可行性，但 ~100 µs 求解开销与 2 副本上限使其尚未取代 EPLB 成为 V4.1-Flash 生产方案。

### 与前后章节的模块协作关系

- **上游输入**：[第 02 章 CED 与 Attention](./02_CED与Attention.md) 的输出经 [第 04 章 Engram 与 mHC](./04_Engram与mHC.md) 中的 `hc_pre` 与 `ffn_norm` 折叠后送入本章 MoE（在 Mega-MoE 下融合直写 `sym_buffer`）。
- **底层通信与算子支撑**：本章依赖的 `DeepEP` **V2.6 NCCL GIN (`GDAKI`)**（已移除 V1/NVSHMEM/IBGDA）All-to-All 通信原语、以及 `DeepGEMM` FP8×FP4 分组/融合内核分别在 [第 08 章 DeepEP 源码](./08_DeepEP源码.md) 与 [第 07 章 DeepGEMM 源码](./07_DeepGEMM源码.md) 中展开硬件级剖析。
- **投机解码复用**：[第 05 章 DSpark 推测解码](./05_DSpark推测解码.md) 的 3 个草稿层复用同一套 `DeepseekMoE` 运行时，但配置切换为轻量的 `128 选 3`。
- **端到端系统调度**：本章 EPLB 与 Prefill/Decode 负载均衡及 EP/DP 拓扑协同见 [第 11 章 DeepInfer 推理引擎](./11_DeepInfer推理引擎.md) 与 [第 14 章 分布式推理与通信](./14_分布式推理与通信.md)。

---

## 10. 参考文献与跨章索引

### 参考文献与一手资料

1. `[B]` **DeepSeek-V4.1-Flash Technical Report** (`sources/DeepSeek_V41_Tech_Report.txt`): §2.1 (p.7), §2.1.1 Multimodal Architecture (p.8), §3.2 Inference System (p.18–19), §4.2.1 Model Architecture (p.22), §4.2.2 Training Setups (p.22).
2. `[B]` **DeepInfer Deployment Q&A**: [doc/inference_deployment_qa.md](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md).
3. `[A]` **HF DeepSeek-V4.1-Flash**: `config.json`, `inference/config.json`, `inference/model.py`, `inference/kernel.py` (`commit 314113f8a7dadb388215396ba5fbee2c610a04d6`).
4. `[A]` **DeepInfer**: `deepinfer/environ.py`, `deepinfer/model_executor/models/decoder_layer.py`, `v4_modules/moe.py`, `v4_modules/mlp.py`, `eplb/__init__.py`, `eplb/policy.py`, `layers/tilelang_ops/eplb_schedule.py` (`commit cdd32f0ce5827ccdb817745d961d27c5353ec61e`).
5. `[A]` **DeepGEMM**: `deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_gate.cuh`, `sm100_fp8_fp4_mega_moe_inference.cuh`, `deep_gemm/mega_moe/inference.py`, `deep_gemm/mega_moe/utils.py`, `docs/scaling-factor-format.md` (`commit 09e7d8e7edfb12b84042526bff814844b2c1dbbf`).
6. `[A]` **DeepEP V2.6**: `deep_ep/include/deep_ep/layout/ep/token.cuh`, `deep_ep/include/deep_ep/common/compiled.cuh`（NCCL GIN `GDAKI`，已移除 V1/NVSHMEM/IBGDA；`commit 009ee50ae7f076c2e73a15318a4429a442971c5f`）。
7. `[A]` **TileKernels**: `tile_kernels/moe/sqrt_softplus.py`, `moe_topk_gate_forward_cuda.py`, `topk_gate_cuda.py` (`commit 370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18`).
8. `[A]` **EPLB**: `eplb.py`, `README.md` (`commit d52c72d5b2f2fb4c41afbf8eb21366820239913d`).
9. `[A]` **LPLB**: `lplb/planner.py`, `README.md` (`commit 0490f79452f7ef277e814449600b1b1dd4c663b3`).
10. `[A]` **DeepSeek-V3 (仅对比)**: `inference/configs/config_671B.json`, `inference/model.py` (`commit 9b4e9788e4a3a731f7567338ed15d3ec549ce03b`).
11. `[B]` 关联论文（报告引用）: Dai et al., *DeepSeekMoE* (2024); Wang et al., *Auxiliary-Loss-Free Load Balancing Strategy for MoEs* (2024a); Rouhani et al., *MXFP4 / Microscaling Formats* (2023).

### 跨章索引

- ← 上一章：[02_CED与Attention.md](./02_CED与Attention.md)
- → 下一章：[04_Engram与mHC.md](./04_Engram与mHC.md)
- → 投机草稿层 MoE 变体：[05_DSpark推测解码.md](./05_DSpark推测解码.md)
- → `DeepGEMM` 融合与分组内核：[07_DeepGEMM源码.md](./07_DeepGEMM源码.md)
- → `DeepEP` V2.6 NCCL GIN (`GDAKI`) 通信原语：[08_DeepEP源码.md](./08_DeepEP源码.md)
- → 推理引擎运行时与调度：[11_DeepInfer推理引擎.md](./11_DeepInfer推理引擎.md)
- → 线上 EP/DP 并行与通信拓扑：[14_分布式推理与通信.md](./14_分布式推理与通信.md)
