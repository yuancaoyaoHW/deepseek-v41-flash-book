# 第 15 章：性能分析与 Benchmark

> **文档信息与版本锚定**
> - **DeepSeek-V4.1-Flash (HF)**: `deepseek-ai/DeepSeek-V4.1-Flash` @ [`314113f8a7dadb388215396ba5fbee2c610a04d6`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json)
> - **DeepInfer**: `deepseek-ai/DeepInfer` @ [`cdd32f0ce5827ccdb817745d961d27c5353ec61e`](https://github.com/deepseek-ai/DeepInfer/tree/cdd32f0ce5827ccdb817745d961d27c5353ec61e)
> - **DeepGEMM**: `deepseek-ai/DeepGEMM` @ [`09e7d8e7edfb12b84042526bff814844b2c1dbbf`](https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf)
> - **DeepGEMM-Ascend**: `deepseek-ai/DeepGEMM-Ascend` @ [`fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7`](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7)
> - **DeepEP**: `deepseek-ai/DeepEP` @ [`009ee50ae7f076c2e73a15318a4429a442971c5f`](https://github.com/deepseek-ai/DeepEP/tree/009ee50ae7f076c2e73a15318a4429a442971c5f)
> - **DeepEP-Ascend**: `deepseek-ai/DeepEP-Ascend` @ [`f5ea3045ba7f5c181b10f804f1eabd572db7b431`](https://github.com/deepseek-ai/DeepEP-Ascend/tree/f5ea3045ba7f5c181b10f804f1eabd572db7b431)
> - **FlashMLA**: `deepseek-ai/FlashMLA` @ [`98cea9223f942d0dac14e19a7151da860207d169`](https://github.com/deepseek-ai/FlashMLA/tree/98cea9223f942d0dac14e19a7151da860207d169)
> - **DeepSelect**: `deepseek-ai/DeepSelect` @ [`e90f113014a2b8ad49082ecc4829c4511b1e9c13`](https://github.com/deepseek-ai/DeepSelect/tree/e90f113014a2b8ad49082ecc4829c4511b1e9c13)
> - **TileKernels**: `deepseek-ai/TileKernels` @ [`370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18`](https://github.com/deepseek-ai/TileKernels/tree/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18)
>
> **本章证据分级说明（严格执行）**：
> - **`[A]` 源码/配置直接证实**：直接取自上述固定 Commit 的代码、配置文件或脚本常量（附精确永久链接与行号）。
> - **`[B]` 官方公开数据**：取自 DeepSeek 官方模型卡、技术报告 PDF 文本、`DeepInfer`/`DeepGEMM`/`DeepEP`/`FlashMLA`/`DeepSelect` 官方 README 及部署 Q&A，或厂商官方发布规格（从官方 Pareto PNG 图读数的值额外标注 `PNG像素标定`，并给出自检误差区间）。
> - **`[C]` 第三方公开数据**：来自第三方硬件数据库/行业评测汇总，未在官方原始仓库或厂商 Datasheet 中直接逐项核实的公开指标。
> - **`[D]` 理论估算/解析建模**：基于已核实的 `config.json` 与官方文档常量，通过 Python 脚本精确计算的解析式 FLOPs、显存字节数、Arithmetic Intensity、Roofline 下界及 P:D 配比演算。
> - **`[U]` 未公开/未实测**：官方未披露、仅以非定量描述给出、或尚未在公开仓库中开放的指标与实现细节。

---

> **系统定位锚（Macro ↔ Micro）**  
> - **全栈坐标与上下游**：`L4 · 硬件与分布式` · 上游 [11–14 全栈系统](./11_DeepInfer推理引擎.md) → **本章** → 下游 [16 技术演进](./16_技术演进与横向比较.md) · [附录实战手册](./附录_AI_Infra工程实战手册.md)  
> - **服务的因果主链**：`C1–C10` 的最终定量验收台（尤其 `C6` Wide-EP 消融与 `C10` 双平台 Ridge Point 对比）  
> - **128K 统一标本账单**：提供统一标本的全部官方锚点：Prefill **`79,248 / 87,851 tok/s/GPU`**，Decode **`18,003 tok/s/GPU` (`t_step=11.52 ms`)** 与 `P:D` 最优卡数比 `[B][D]`。  
> - **反事实雪崩（缺省/写坏后果）**：若忽视 SM100 Prefill (`EP4`) 与 Ascend 950DT Prefill (`EP8`) 并行度差异，或脱离 Roofline 拐点盲目调大 Batch，将导致错误的集群采购与配比决策。

## 1. 本章技术目标

前十章完成了 DeepSeek-V4.1-Flash 从模型架构（CED、CSA2、MoE、Engram、mHC、DSpark）到底层算子库（FlashMLA、DeepGEMM、DeepEP、TileKernels、DeepSelect）的逐行源码拆解。本章从**世界级 AI 系统性能建模与硬件评测**视角，回答五个核心工程问题：

1. **解析式性能账本与 Roofline 定量建模**：基于真实 `config.json` 与 FP4/FP8 存储格式，精确量化 Prefill 与 Decode 在 `4K / 32K / 128K / 256K / 1M` 上下文及不同 Batch Size 下的 FLOPs、Memory Bytes、Arithmetic Intensity（FLOP/B）与算力/带宽拐点（所有数字均经 Python 脚本计算复核 `[D]`）。
2. **关键系统机制的第一性原理**：定量解释为何 **EPD 分离**最优、为何 **DP+EP 协同**优于纯 TP、为何当前生产环境暂不启用 CP、为何通信与计算必须重叠，以及为何更大 Batch 在穿越 Roofline 拐点后反而恶化 TBT/TTFT 与吞吐边际收益。
3. **最优 GPU 规模与 P:D 配比解析公式**：推导结合输入/输出比、KV Cache 命中率与双阶段吞吐的解析配比公式，在 `10:1`、`4:1`、`1:1` 与 `0% / 50% / 80%` 命中率下给出 SM100 与 Ascend 950DT 的精确配比表 `[D]`。
4. **公开 Benchmark 全景汇总与无水分图读**：严格按 `[B]`/`[C]`/`[D]`/`[U]` 整理模型能力基准（Base、Instruct、多 Agent Scaffold、`reasoning_effort`）、底层算子基准（DeepGEMM-Ascend、DeepEP-Ascend、FlashMLA、DeepSelect）、DSpark 动态长度验证收益表，并对 DeepInfer 官方 5 张 Pareto PNG 图进行**纯 Python 像素坐标标定读数**（自检一致性误差 < 1.2%，保守估计读数误差 ±1.5%）`[B]`。
5. **NVIDIA SM100 vs Huawei Ascend 950DT 深度对比**：对齐双方硬件规格、有效时钟上限、软件栈与算子实现差异，并用实测 Pareto 点反推两平台的有效 TFLOPS、有效带宽与单位加速器小时收入 `[B]`/`[D]`，避免跨条件乱比。

### 1.1 Infra 工程师 60 秒速查卡（Architecture Cheat Sheet）

| 速查维度 | NVIDIA SM100 (B200 / GB200) | Huawei Ascend 950DT (`dav-3510`) | 对照 / 备注 |
| :--- | :--- | :--- | :--- |
| **峰值算力 / 带宽 / Ridge Point** | `FP4 9,000` / `FP8 4,500` / `BF16 2,250 TF` · `HBM3e 180(192) GB @ 8.0 TB/s` · **`FP8 Ridge = 562.5 FLOP/B`** | `FP4 1,730 (标称 2,000)` / `FP8 865 (标称 1,000)` / `BF16 432 TF` · `HiZQ 2.0 144 GB @ 4.0 TB/s` · **`FP8 Ridge = 216.3 FLOP/B`** | NVLink 5 `1.8 TB/s` 双向 vs Unified Bus `2.0 TB/s` `[B]`/`[D]` |
| **Prefill 峰值 (`C=131K, yoco=140`)** | **`87,851 tok/s/GPU`** (`EP4, B_p=32,768`, 372.5 ms, MFU `36.4%`) | **`31,726 tok/s/NPU`** (`EP8, B_p=32,768`, 1,031.6 ms, MFU `68.5%`) | 比值 **`2.77×`**（并行度 EP4 vs EP8 不同）`[B, PNG]` |
| **Decode 峰值 (`C=131K, EP64, τ=3.25`)** | **`27,621 tok/s/GPU`** (`B_d=256`, `108.3 tok/s/u`) · 甜点 `B_d=64`: `18,003` (`282.0 tok/s/u`) | **`9,933 tok/s/NPU`** (`B_d=256`, `39.3 tok/s/u`) · 甜点 `B_d=64`: `8,383` (`131.3 tok/s/u`) | 峰值比 **`2.78×`** · 低并发 `B_d=8` 仅 **`1.06×`** `[B, PNG]` |
| **性能比 vs 低谷小时收入比** | **US\$47.5 / GPU·h** | **US\$17.6 / NPU·h**（950DT-PC16 UBL128） | **`2.77×`** vs **US\$47.5 / \$17.6 = 2.70×** 高度自洽 `[B]`/`[D]` |
| **存储与部署红线锚点** | Global KV **`890 B/tok`**（1M ctx = `890.00 MiB`）+ SWA **`1.35 MiB/req`** | Decode EP64 静态权重 **`12.52 GB/card`** · 3FS **`14.4 TB/GPU`** | 混合流量 **`P:D ≈ 1:1`**（最小单元 `64P + 64D`）`[B]`/`[D]` |

```bash
# 官方复现 Sweep 关键命令（Ascend 950DT 加 DEEPINFER_ACCELERATOR=ascend，Prefill 改 --ep 8 --sweep_values 2048 4096 8192 16384 32768）
DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=32 bash examples/sweep/run_sweep.sh prefill gpu-prefill-128k 131072 \
    --sweep_values 4096 8192 16384 32768 65536 --ep 4 --cp 1 --non_cached_tokens 4096 --decode_num_requests 64
DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=64 bash examples/sweep/run_sweep.sh decode gpu-decode-128k 131072 3 0.75 \
    --sweep_values 8 16 32 64 128 256 --ep 64 --cp 1 --yoco_clip 0 --prefill_batch_size 32768
# run_sweep.sh 强制防污染开关: DEEPINFER_ENABLE_MTP_VARLEN=0 | PROFILE=0 | DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1 | DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL=0
```

- **Top-3 锁定 SHA 源码永久链接（`DeepInfer @ cdd32f0ce582`）**：
  1. [examples/benchmark.py#L106-L120](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/benchmark.py#L106-L120) — warmup / measure / profile 计划与 P/D 阶段解耦上限
  2. [examples/sweep/run_sweep.sh#L32-L123](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/sweep/run_sweep.sh#L32-L123) — 强制 `VARLEN=0`、防 `TIME_WAIT` 端口递增与防污染环境开关
  3. [examples/sweep/plot_pareto.py#L58-L125](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/sweep/plot_pareto.py#L58-L125) — `τ = 1 + nextn × a` 换算与 Pareto 坐标恒等式

---

## 2. 架构图与曲线图解读

### 2.1 `DeepInfer` 生产级 EPD 分离与基准解耦测量流水线

在正式进入公式前，先理清生产架构（左）与离线 `benchmark.py` 解耦测压（右）的对应关系。`DeepInfer` 官方部署 Q&A 明确指出：在线服务采用 **VE（视觉编码器）/ Prefill / Decode 分离 + 3FS 持久 KV Cache 存储集群**；离线基准则在同一进程批次内通过 `fork_request_batch` 与 `max_tokens=1` 的“仅预填充请求”实现 P/D 吞吐的独立稳态采样 `[A]`/`[B]`。

```mermaid
flowchart LR
    subgraph ON["生产 EPD 分离集群 · DeepInfer Q&A"]
        direction TB
        REQ["用户请求<br/>Recipe 分词"] --> MATCH["Entrypoint<br/>前缀哈希匹配"] --> PLB["Prefill LB<br/>按长度 4 档分桶"] --> PE["Prefill 引擎<br/>EP2–8 · Replay 140"]:::engine
        REQ --> VE["VE 池<br/>按 patch 数路由"]:::model --> PE
        KVS["3FS · 890 B/tok<br/>4+2 EC · 约 100 PiB"]:::mem -.->|"GDR 换入"| PE
        SWA["本机 DRAM SWA 池<br/>1.415 MB/req"]:::mem -.->|"400G VLAN"| PE
        PE -->|"经 Decode LB 分配<br/>传 Block KV + SWA 状态"| DE["Decode 引擎<br/>Wide-EP 64–128 + DSpark"]:::engine
        DE -.->|"异步写回"| KVS
    end

    subgraph BENCH["离线 benchmark.py 测压流水线"]
        direction TB
        SRC["单源请求预填充"] --> FORK["fork_request_batch<br/>max(N, K) 个请求共享前缀"] --> PF["Prefill 段<br/>5 预热 + 2×(10+1) 测量"]:::key --> EV["index ≥ K 的请求<br/>max_tokens=1 后踢出"] --> DR["Decode 段<br/>50 预热 + 2×(60+1) 测量"]:::key --> OUT["稳态 JSONL<br/>tok/s/GPU · SPS · step ms"]
    end

    ON ~~~ BENCH

    classDef model fill:#3b82f622,stroke:#3b82f6
    classDef mem fill:#10b98122,stroke:#10b981
    classDef engine fill:#06b6d422,stroke:#06b6d4
    classDef key fill:#ef444422,stroke:#ef4444,stroke-width:2px
```

**核心读图要点**：
- 生产侧中 **Prefill 是拉模式（Pull）**，引擎依据当前步剩余计算时间预算提前拉取下一批请求以隐藏调度延迟；**Decode 是推模式（Push）**，由全局 Decode Load Balancer 根据各实例的并发请求数与总 KV 长度均匀派发 `[B]`。
- 离线 `benchmark.py` 将 Prefill 需求请求数 `N`（上限 512）与 Decode 并发数 `K = decode_num_requests` 完全解耦：当 `N > K` 时，索引 `>= K` 的请求只做 Prefill 即刻退出；当 `N <= K` 时，多出的 Prefill chunk 转为额外 warmup `[A]`。

### 2.2 Global KV Cache 演进与单请求显存增长曲线

DeepSeek-V4.1-Flash 通过 **CED + CSA2 + FP4 主 KV + MXFP4 Indexer K**，将 Global KV Cache 压缩至 **890 B/token**（较 V4-Flash 缩小约 4×，较 V1 缩小约 437×）`[B]`。下图展示单请求在不同上下文长度下的 Global KV + SWA 状态总显存（精确计算 `[D]`）：

```mermaid
xychart-beta
    title "单请求 KV Cache 占用（Global 890 B/tok + SWA 状态 1.35 MiB）[D]"
    x-axis "上下文长度" ["4K", "32K", "128K", "256K", "1M"]
    y-axis "占用（MiB）" 0 --> 950
    bar [4.83, 29.16, 112.60, 223.85, 891.35]
```

- 在 **1M（1,048,576）上下文**下，单请求 Global KV 仅占 **`890.00 MiB`（`0.869 GiB`）**，加上固定 **`1.35 MiB`** 的 SWA 持久状态，总计 **`891.35 MiB`** `[D]`。作为对比，如果单卡在 Decode EP64 模式下仅需承担 12.52 GB 静态权重读压，B200（180–192 GB HBM3e）或 Ascend 950DT（144 GB HiZQ 2.0）均具备充裕容量容纳数十至上百个长上下文并发请求——这正是部署 Q&A 明确指出 **"Decode is not bound by cache capacity"** 的物理依据 `[B]`。

### 2.3 SM100 vs Ascend 950DT Decode Pareto 前沿趋势（官方 PNG 像素标定读数）

以下 `xychart-beta` 直观对比了官方 Pareto 图在 `EP64DP64 | 384+64 experts | context=131,072 | nextn=3 | acceptance=75% (τ=3.25)` 同构条件下的**单卡吞吐随并发度 (`B_d = 8 → 256`) 的边际衰减趋势** `[B, PNG像素标定]`：

```mermaid
xychart-beta
    title "Decode 输出吞吐 vs 每卡 Batch（EP64，C=131K，τ=3.25）[B]"
    x-axis "每卡 Batch" ["8", "16", "32", "64", "128", "256"]
    y-axis "吞吐（tokens/s/卡）" 0 --> 30000
    line [2802, 5383, 10421, 18003, 23833, 27621]
    line [2649, 4718, 6795, 8383, 9132, 9933]
```

> *图注：上方曲线为 **NVIDIA SM100**（`B_d=8` 至 `256` 单卡吞吐从 `2,802 → 27,621 tok/s/GPU`），下方曲线为 **Huawei Ascend 950DT**（`2,649 → 9,933 tok/s/NPU`）。精确坐标读数、单用户速度与误差说明见 §8.3。*

**核心读图要点**：
- **低并发区（`B_d = 8`）**：双方吞吐惊人接近（`2,802` vs `2,649 tok/s/device`，SM100 仅快 **1.06×**），说明极小 Batch 下受限于固定同步/发射开销与权重读取。
- **拐点分化（`B_d = 32 → 64`）**：SM100 吞吐仍以近线性斜率拉升（`10,421 → 18,003`，+72.8%），而 Ascend 950DT 开始明显饱和（`6,795 → 8,383`，+23.4%），原因是 Ascend 950DT 的 FP8 有效算力上限（865 TFLOPS）显著低于 B200（4,500 TFLOPS），更早撞上 Compute Roof。
- **高并发区（`B_d = 256`）**：SM100 达到 **`27,621 tok/s/GPU`**，Ascend 950DT 达到 **`9,933 tok/s/NPU`**（比值 **`2.78×`**，与其离线/低谷小时收入比 `47.5 / 17.6 = 2.70×` 几乎重合 `[B]`/`[D]`）。

### 2.4 双平台对数 Roofline 与最优 P:D 卡数配比速查图（ASCII/Unicode 盒绘）

#### （a）SM100 vs Ascend 950DT 双平台 FP8 对数 Roofline 示意图 `[D]`

横轴为 Arithmetic Intensity（`10 → 10,000 FLOP/B`，`log10` 每 20 列 1 个数量级），纵轴为有效算力（`100 → 10,000 TFLOPS`，`log10` 每 6 行 1 个数量级），叠加了 §7.1/§7.2 的实测工作点：

```text
       ┌─────────────────────────────────────────────────────────────┐
10K TF │·                   ·      ┊    ┆  ┊    ·                   ·│
       │·                   ·      ┊    ┆  ┊    ·                   ·│
4.5K   │·                   ·      ┊    ┆ ╱◆═════════════════════════│  SM100 FP8 Roof (8 TB/s, 4,500 TF)
3.2K   │·                   ·      ┊   ╱╱╱ ┊    ·                   ·│
       │·                   ·      ╱╱╱╱ ┆  ┊    ·                   ·│
1.5K   │·                   ·   ╱╱╱┊    ┆  ┊    ·     ●             ·│  ● SM100 Prefill 131K (1,640 TF, 36.4%)
1.0K   │·                   ·╱╱╱   ◇─────────▲───────────────────────│  950DT FP8 Roof (4 TB/s, 865 TF)
       │·                ╱╱╱╱  ////┊    ┆  ┊    ·     ○             ·│  ○ 950DT Prefill 131K (592 TF, 68.5%)
464 TF │·             ╱╱╱   ///    ┊    ┆  ┊ △  ·                   ·│  ▲/△ Decode B_d=64 (833 / 388 TF)
       │·          ╱╱╱   ///·      ┊    ┆  ┊    ·                   ·│
215 TF │·      ╱╱╱╱  ////   ·      ┊    ┆  ┊    ·                   ·│
       │·   ╱╱╱   ///       ·      ┊    ┆  ┊    ·                   ·│
100 TF │· ╱╱    //          ·      ┊    ┆  ┊    ·                   ·│
       └─────────────────────────────────────────────────────────────┘
        10                 100                 1K                 10K   AI(FLOP/B)
          1                2   3   ◇   4P  ◆ 5        6            7

  纵线/刻度锚点:
    [1] Dec B=1 (12.1)         [◇] 950DT Ridge (216.3)    [5] Dec B=64 (672.8)
    [2] Dec B=8 (94.2)         [4] Dec B=32 (358.4)       [6] Dec B=256 (1,968) / Pref 131K (2,044)
    [3] Dec 1M B=64 (148.6)    [P] Pref 1M Full-Idx (414) [7] Pref 4K (8,447)
                               [◆] SM100 Ridge (562.5)

  核心读图: Prefill 1M Full-Index (414 FLOP/B, ┆) 已位于 950DT Ridge (◇) 右侧、却跌破 SM100 Ridge (◆) 左侧!
            Decode B_d=32 (358.4) 同理——950DT 提前进入算力瓶颈平台期, 而 SM100 仍处在陡峭爬升区。
```

#### （b）不同 I/O 比与 KV 命中率下最优 P:D 卡数配比 ASCII 柱状示意（`B_d=64`, 对齐 §4.7）`[D]`

每格 `█`（SM100）或 `▓`（Ascend 950DT）代表 **`0.10`（P:D 卡数比）**，`▏` 表示 `< 0.05`：

```text
I/O   Hit   SM100 P:D (█) / 950DT P:D (▓)           Ratio   典型业务场景
────  ───   ─────────────────────────────           ──────  ─────────────────────────
10:1   0%   ████████████████████                    2.05:1  一次性长文档总结 / RAG
            ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓             2.69:1

10:1  50%   ██████████                              1.02:1  轻度复用 Agent 流程
            ▓▓▓▓▓▓▓▓▓▓▓▓▓▓                          1.35:1

10:1  80%   ████                                    0.41:1  高命中多轮 Agent (72h TTL)
            ▓▓▓▓▓                                   0.54:1

 4:1   0%   ████████                                0.82:1  常规对话 / 中等代码生成
            ▓▓▓▓▓▓▓▓▓▓▓                             1.08:1

 4:1  50%   ████                                    0.41:1  常规多轮对话
            ▓▓▓▓▓                                   0.54:1

 4:1  80%   ██                                      0.16:1  深度复用代码助手
            ▓▓                                      0.22:1

 1:1   0%   ██                                      0.20:1  重推理长思考 (Reasoning)
            ▓▓▓                                     0.27:1

 1:1  50%   █                                       0.10:1  长思维链多轮追问
            ▓                                       0.13:1

 1:1  80%   ▏                                       0.04:1  超长生成主导
            ▓                                       0.05:1
            └─────────▲──────────────────
                    1.0:1 经验均衡线 (64P + 64D)
```

---

## 3. 原理解释

### 3.1 为何 EPD（Encoder / Prefill / Decode）分离最优？

Prefill 与 Decode 在算力密度、显存压力、并行粒度与 SLA 指标上存在根本冲突：

| 维度 | Vision Encoder (VE) | Prefill (PE) | Decode (CE) |
| :--- | :--- | :--- | :--- |
| **主导瓶颈** | ViT 密集计算（图像 patch） | **Compute-bound**（`AI ≈ 414 ~ 8,447 FLOP/B`）`[D]` | **低并发 Memory-bound → 高并发 Compute/Comm-bound**（`AI ≈ 12 ~ 1,968 FLOP/B`）`[D]` |
| **激活参数 / token** | ViT-32L 独立小模型 | **~8B**（仅 20L Encoder + Replay 140 tok）`[B]` | **~16B**（完整 40L + LM Head）`[B]` |
| **最优并行策略** | 单卡 DP（推荐低成本 GPU）`[B]` | **最小可行 EP/DP（EP2–8）** `[B]` | **最大可行 Wide-EP/DP（EP64–128）** `[B]` |
| **核心 SLA** | 图像编码延迟（ms/batch） | **TTFT**（首 token 延迟） | **TBT / Per-User Speed**（tok/s/user） |
| **混部代价** | 挤占 LLM 显存与排期 | 大 chunk 阻塞 Decode step，引发 TBT 尖刺 | 无法独立扩容算力/带宽比，被迫用最贵硬件扛所有阶段 |

因此，物理分离让每一阶段都运行在其专属的硬件拓扑、EP 规模与负载均衡策略下，独立控制 TTFT 与 TBT，同时用廉价 GPU 承担 VE `[B]`。

### 3.2 为何 DP+EP 协同优于纯 TP，且生产暂不启用 CP？

- **DP + EP（Attention DP = MoE EP）的优势**：
  1. Attention 层本身对每条序列完全独立，采用 DP 后 **KV Cache 与 Attention 计算零跨卡通信**；
  2. MoE 路由专家在 EP 组内分片（384+冗余专家），每张卡只需读取 `1/EP` 份额的专家权重。在 Decode `EP64` 下（`384+64=448` 专家），每卡仅持 **7 个路由专家**（对比 `EP8` 的 52 个），静态专家权重读取量骤降 **7.4×**，同时将原本分散在 64 张卡上的 token 聚合到少数专家矩阵乘中，极大抬升 Grouped GEMM 的有效 $M$ 维与 Arithmetic Intensity `[B]`/`[D]`。
- **为何不用纯 TP（Tensor Parallelism）**：
  - TP 在每一层的 QKV/O 与 FFN 都要执行两次 `All-Reduce`（或 `All-Gather`/`Reduce-Scatter`），通信随层数线性叠加且难以与小 Batch 计算重叠。官方 Q&A 明确总结：“当显存能装下模型且无 TP 即可满足延迟 SLA 时，绝不使用 TP” `[B]`。
- **为何暂不启用 CP（Context Parallelism）**：
  - 虽然 CP 能切分超长序列以压低尾部 TTFT 并省去 DP 负载均衡，但在 DeepSeek 实测中，**CP 端到端反而慢了最多 5%**，且会恶化 EP 负载不均（EP load balance）、增加额外 kernel/通信/CPU 开销；而 V4.1-Flash 凭借 CED + CSA2 即使在完全 cache miss 时 TTFT 也足够快 `[B]`。

### 3.3 为何通信与计算必须重叠？

在 MoE EP 中，每一层都包含 `Dispatch (FP8 All-to-All)` 与 `Combine (BF16 All-to-All)`。以 Prefill `EP4, B_p=32,768` 为例，单 GPU 20 层 Encoder 的总跨卡通信量达 **`45.77 GB`** `[D]`。若通信完全串行暴露在关键路径上，哪怕使用 `900 GB/s` 单向 NVLink 5，纯理论传输下界也需要 `50.9 ms`（占 SM100 实测 `372 ms` 步时的 **13.7%**），若考虑协议开销与不均衡则更高。

通过 **`Mega-MoE` 核内融合**（将 EP dispatch、双 Grouped GEMM、SwiGLU 与 combine 融合进同一算子并使用对称内存 `symm_mem` / UBMEM）以及 **`DeepEP` 的 `defer_epilogue=True` + 共享专家并行计算**，加上 **`DEEPINFER_ZERO_OVERHEAD_SCHEDULING`** 将 CPU 的 `post-process(N-1) → launch_sample(N) → schedule(N+1) → launch_forward(N+1)` 与 GPU 的 `forward(N) → sample(N)` 重叠，才得以隐藏绝大多数通信与调度气泡 `[A]`/`[B]`。

### 3.4 为何更大 Batch 不一定带来更好延迟（Roofline 拐点）？

单步耗时 $T_{\text{step}}(B)$ 近似由**内存读取时间**、**计算时间**、**通信/固定开销**共同决定：

$$T_{\text{step}}(B) \approx \max\!\left(\frac{\text{Bytes}(B)}{BW_{\text{eff}}},\ \frac{\text{FLOPs}(B)}{F_{\text{eff}}}\right) + T_{\text{comm}}(B) + T_{\text{fixed}}$$

- **在拐点（Ridge Point）左侧（$AI < F_{\text{peak}} / BW_{\text{peak}}$）**：`Bytes(B)` 主要由不变的静态权重主导（`12.52 GB/GPU` @ EP64），增大 $B$ 几乎不增加 $T_{\text{step}}$，因此**吞吐近线性上升、单用户速度几乎不跌**（如 SM100 `B_d=8 → 32`，每用户速度仅从 `352 → 327 tok/s/user`，吞吐暴涨 `3.72×`）。
- **穿越拐点进入右侧（Compute-bound）**：$T_{\text{step}}(B)$ 开始随 $B$ 近似线性增长，吞吐趋于平台期，但 **TBT 线性恶化、每用户速度急剧坍塌**（如 Ascend 950DT `B_d=64 → 256`，吞吐仅涨 `+18.5%`，每用户速度却暴跌 **70.1%**，`131 → 39 tok/s/user`！）。Prefill 同理：SM100 在 `B_p=32,768 → 65,536` 之间吞吐完全走平（`87,851 → 87,851 tok/s/GPU`），而单步延迟精确翻倍（`372.5 → 744.5 ms`），此时盲目扩大 chunk 只会白白翻倍 TTFT。

---

## 4. 数学公式与解析性能模型

> 以下所有模型尺寸均直接读取自 `hf_v41_flash/config.json` `[A]`：`L=40`（20L Enc + 20L Dec）、`H=5120`、`I_moe=2304`、`h_q=64`、`h_kv=1`、`d_head=512`、`d_rope=64`、`q_lora=1280`、`o_lora=1024`、`o_groups=8`、`E=384` routed + `1` shared、`topk=6`、`win=128`、`idx_h=32`、`idx_d=128`、`idx_topk=512`、`cand_blocks=2048`、`cand_bs=8`、`V=129,280`、`kv_sources=[2,8,14,20]`、`idx_sources=[2,8,14,20,24,28,32,36]`、`compress_ratios=[0,0, 2×18, 1×20]`。所有数值均经 Python 脚本精确计算 `[D]`。

### 4.1 基础参数量与 KV Cache 字节账本

- **单个路由专家（SwiGLU）参数与 FP4 体积**（MXFP4 = 0.5 B + 1/32 B UE8M0 = `0.53125 B/param`）：
  $$P_{\text{exp}} = 3 \times H \times I_{\text{moe}} = 3 \times 5120 \times 2304 = 35.389\text{ M},\quad M_{\text{exp}}^{\text{MXFP4}} = 18.80\text{ MB}$$
- **单层 Attention 线性投影（不含小规模 KV latent 投影）**：
  $$P_{\text{attn}} = H\cdot q_{\text{lora}} + q_{\text{lora}}(h_q d_{\text{head}}) + h_q d_{\text{head}} o_{\text{lora}} + (o_{\text{groups}} o_{\text{lora}}) H = 123.99\text{ M}$$
- **激活骨干参数与纯线性 FLOPs/token**（$2\times$ 激活参数）：
  - **Prefill（20L Encoder，不含 Emb）**：$P_{\text{act}}^{\text{P}} = 20 \times (P_{\text{attn}} + 7 P_{\text{exp}}) = \mathbf{7.434\text{ B}} \implies \mathbf{14.87\text{ GFLOPs/tok}}$（加 Emb/KV/mHC 约官方所称 `8B` `[B]`/`[D]`）。
  - **Decode（40L + LM Head）**：$P_{\text{act}}^{\text{D}} = 40 \times (P_{\text{attn}} + 7 P_{\text{exp}}) + V\cdot H = \mathbf{15.531\text{ B}} \implies \mathbf{31.06\text{ GFLOPs/tok}}$（加 Emb/KV/mHC 约官方所称 `16B` `[B]`/`[D]`）。
- **Global KV Cache 单 token 字节数（精确核对 890 B/tok）**：
  - `kv_sources=[2,8,14,20]` 对应压缩率 `[2,2,2,1]`，等价槽位数 $s = 3\times 0.5 + 1\times 1.0 = 2.5\text{ slots/tok}$。
  - Main KV（FP4 E2M1 + per-16 E4M3）：$512\times 0.5 + 32 = 288\text{ B/slot} \implies 720\text{ B/tok}$ `[A]`/`[B]`。
  - Indexer K（MXFP4 + per-32 UE8M0）：$128\times 0.5 + 4 = 68\text{ B/slot} \implies 170\text{ B/tok}$ `[A]`/`[D]`。
  - **合计**：$720 + 170 = \mathbf{890\text{ B/token}}$ `[B]`/`[D]`（与第 1、2 章逐字节一致）。
- **生产问答的 SWA 主机短期快照**。仅用于下次请求恢复，设备状态与 P→D 完整移交另见[第 12 章](./12_KVCache与存储系统.md)第 4 节。
  $$\text{state\_size\_to\_disk} = 20 \times 134 \times 528 = \mathbf{1,415,040\text{ B}} \approx 1.35\text{ MiB/req} \quad [B]$$

### 4.2 单卡静态权重读压（按并行度分摊）

| 部署阶段与并行配置 | 每卡持有/激活路由专家数 | 路由专家 (MXFP4) | 共享专家 (FP8) | Attn 线性 (FP8) | LM Head (FP8) | 单卡权重体积 (`[D]`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prefill EP4（仅 20L 活跃）** | `416 / 4 = 104` | 39.10 GB | 0.73 GB | 2.56 GB | — | **42.39 GB**（40L 全驻留 **84.79 GB**） |
| **Prefill EP8（仅 20L 活跃）** | `416 / 8 = 52` | 19.55 GB | 0.73 GB | 2.56 GB | — | **22.84 GB**（40L 全驻留 **45.68 GB**） |
| **Decode EP8（全 40L 活跃）** | `416 / 8 = 52` | 39.10 GB | 1.46 GB | 5.11 GB | 0.68 GB | **46.36 GB** |
| **Decode EP64（全 40L 活跃）** | `448 / 64 = 7` | 5.26 GB | 1.46 GB | 5.11 GB | 0.68 GB | **12.52 GB** |

> *注：冗余专家按 `benchmark.py` 默认规则取整（`DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=32` 对 EP4/8 整除为 `416`；`=64` 对 EP64 整除为 `448`）。FP8 权重计 `1.03125 B/param`（1 B + 1/32 B scale），未计入 Engram 196B 查表（SM100 放 Host 内存走 RDMA，Ascend 950DT 暂全驻留 NPU 内存 `[B]`）。*

### 4.3 Prefill 与 Decode 随 Context Length 定量变化表 `[D]`

**核心注意力与索引器单 token 解析公式**（其中全球稀疏注意力 $k_{\text{top}}=512$，SWA 窗口 $W=128$，Decoder 后 4 个索引层 `[24,28,32,36]` 受限于候选池 `2048 × 8 = 16,384` token）：

$$F_{\text{attn}}(C, r) = 4\,h_q\,d_{\text{head}}\!\left[\min(C, W) + \min(C/r, k_{\text{top}})\right], \quad F_{\text{idx}}(K) = 2\,h_{\text{idx}}\,d_{\text{idx}}\,K = 8192\,K$$

**表 A：Cold Prefill 单 token 解析（EP4, `B_p = 32,768 tok/GPU`, 20L Encoder, 因果平均 $K_{\text{avg}} = C/2$, 压缩比 $r=2 \Rightarrow K_{\text{comp}} = C/4$）`[D]`**

| Context ($C$) | 线性 (GF) | Core Attn (GF) | Indexer (GF) | 总计 (GF) | 分摊权重 (MB) | KV 读写 (MB) | 总访存 (MB) | AI (FLOP/B) | Indexer 算力占比 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4K** (`4,096`) | 14.87 | 1.54 | 0.03 | **16.44** | 1.29 | 0.65 | **1.95** | **8,447** | 0.2% |
| **32K** (`32,768`) | 14.87 | 1.54 | 0.20 | **16.61** | 1.29 | 2.11 | **3.41** | **4,875** | 1.2% |
| **128K** (`131,072`) | 14.87 | 1.54 | 0.81 | **17.22** | 1.29 | 7.13 | **8.42** | **2,044** | 4.7% |
| **256K** (`262,144`) | 14.87 | 1.54 | 1.61 | **18.02** | 1.29 | 13.81 | **15.11** | **1,193** | 8.9% |
| **1M** (`1,048,576`) | 14.87 | 1.54 | 6.44 | **22.85** | 1.29 | 53.92 | **55.21** | **414** | **28.2%** |

> *关键发现：在 1M 超长上下文下，尽管 Core Attention 被 `topk=512` 锁死在 `1.54 GF`，但未受候选池截断的 **3 个 Encoder Full-Mode 索引层**（`[2,8,14]`）算力与 Indexer K 读量仍随 $C$ 线性增长——到 1M 时 Indexer 占比飙升至 **28.2%**，且 Prefill AI 暴跌 20× 至 **`414 FLOP/B`**，首次跌破 **B200 FP8 Ridge Point（`562.5 FLOP/B`）**，从强计算受限滑向访存受限！*

**表 B：Decode 单 token 解析（EP64, `B_d = 64 req/GPU`, $\tau=1$, 40L 全层 + LM Head, 仅计源 KV 唯一 HBM 读取下界）`[D]`**

| Context ($C$) | 线性 (GF) | Core Attn (GF) | Indexer (GF) | 总计 (GF) | 分摊权重 (MB) | KV 读写 (MB) | 总访存 (MB) | AI (FLOP/B) | Indexer 算力占比 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4K** (`4,096`) | 31.06 | 3.22 | 0.22 | **34.50** | 195.65 | 2.40 | **198.05** | **174.2** | 0.6% |
| **32K** (`32,768`) | 31.06 | 3.22 | 1.21 | **35.49** | 195.65 | 10.62 | **206.26** | **172.1** | 3.4% |
| **128K** (`131,072`) | 31.06 | 3.22 | 3.22 | **37.50** | 195.65 | 27.33 | **222.98** | **168.2** | 8.6% |
| **256K** (`262,144`) | 31.06 | 3.22 | 5.91 | **40.19** | 195.65 | 49.61 | **245.26** | **163.9** | 14.7% |
| **1M** (`1,048,576`) | 31.06 | 3.22 | 22.01 | **56.29** | 195.65 | 183.31 | **378.95** | **148.6** | **39.1%** |

> *注：Decoder 分层稀疏索引器将 `[24,28,32,36]` 锁定在最多 `16,384` 个候选 token 上，避免了这 4 层在 1M 上下文中爆发 $4\times$ 的额外索引开销；但 Full-Mode 层 `[2,8,14]`（$r=2$）与 `[20]`（$r=1$）在 1M 时仍占 Decode 总算力的 **39.1%**、占单 token KV 读量的绝大部分（`183.3 MB` 几乎追平静态权重分摊 `195.7 MB`！）。*

### 4.4 Decode Batch Size 扫描与 Roofline 拐点（对齐官方 `C=131,072` 基准）`[D]`

采用 DSpark `nextn=3`（每请求每步验证 $v=4$ 个 token，同一请求的 4 个验证 token **共享**该请求的 Indexer K 扫描），单步专家命中期望 $\lambda = \frac{64 \cdot B_d v \cdot 6}{448}$，命中率 $p_{\text{hit}} = 1 - e^{-\lambda}$。SM100 理论下界按 HBM3e `8 TB/s` 与 Dense FP8 `4,500 TFLOPS` 估算：

| $B_d$ (req/GPU) | 验证 Token ($T=4B_d$) | $\lambda_{\text{exp}}$ ($p_{\text{hit}}$) | 权重读 (GB) | KV 读下界 (GB) | 单步 FLOPs (TF) | AI (FLOP/B) | $t_{\text{mem}}^{\text{B200}}$ (ms) | $t_{\text{cmp}}^{\text{B200}}$ (ms) | 主导边界 (B200 FP8) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 4 | 3.4 (0.968) | 12.35 | 0.03 | 0.15 | **12.1** | 1.55 | 0.03 | 极度 Memory-bound |
| **8** | 32 | 27.4 (1.000) | 12.52 | 0.22 | 1.20 | **94.2** | 1.59 | 0.27 | Memory-bound |
| **16** | 64 | 54.9 (1.000) | 12.52 | 0.44 | 2.40 | **185.2** | 1.62 | 0.53 | Memory-bound |
| **32** | 128 | 109.7 (1.000) | 12.52 | 0.87 | 4.80 | **358.4** | 1.67 | 1.07 | 接近拐点（Ascend 已越界） |
| **64** | 256 | 219.4 (1.000) | 12.52 | 1.75 | 9.60 | **672.8** | 1.78 | **2.13** | **越过 B200 FP8 拐点 (562.5)** |
| **128** | 512 | 438.9 (1.000) | 12.52 | 3.50 | 19.20 | **1,198.7** | 2.00 | **4.27** | Compute-bound |
| **256** | 1,024 | 877.7 (1.000) | 12.52 | 7.00 | 38.40 | **1,967.7** | 2.44 | **8.53** | 强 Compute-bound |

> *重要解读：Ascend 950DT（有效 FP8 865 TF / 4 TB/s，Ridge Point **`216.3 FLOP/B`**）在 **`B_d ≈ 18~20`** 即已越过 Roofline 拐点，而 B200（`562.5 FLOP/B`）直到 **`B_d ≈ 52`** 才越过拐点。这完美解释了 §2.3 曲线中 Ascend 950DT 在 `B_d=32→256` 吞吐快速走平、而 SM100 仍保持陡峭爬升的物理原因。*

### 4.5 Expert All-to-All 通信量模型 `[D]`

假设路由均匀，远端通信比例为 $\frac{EP-1}{EP}$；Dispatch 为 FP8（`1.03125 B/elem`），Combine 为 BF16（`2 B/elem`）：

$$V_{\text{disp/L}} = T \cdot k \cdot H \cdot 1.03125 \cdot \frac{EP-1}{EP}, \qquad V_{\text{comb/L}} = T \cdot k \cdot H \cdot 2.0 \cdot \frac{EP-1}{EP}$$

| 场景 | 每卡 Token ($T$) | EP 规模 | Dispatch (MB/层) | Combine (MB/层) | 20L 累计 (GB) | 40L 累计 (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prefill EP4** | 32,768 | 4 | 778.6 | 1,509.9 | **45.77** | 91.54 |
| **Prefill EP8** | 32,768 | 8 | 908.3 | 1,761.6 | **53.40** | 106.80 |
| **Decode EP64 (`B_d=64, v=4`)** | 256 | 64 | 8.0 | 15.5 | 0.47 | **0.94** |
| **Decode EP64 (`B_d=256, v=4`)** | 1,024 | 64 | 31.9 | 61.9 | 1.88 | **3.75** |

### 4.6 核心服务指标与利用率定义

- **TTFT**（首 token 延迟）：$T_{\text{match}} + T_{\text{queue}} + T_{\text{swap\_in}} + \lceil L_{\text{miss}} / B_p \rceil \cdot T_{\text{prefill\_step}} + T_{\text{P2D}}$
- **TBT**（输出 token 间延迟）与 **Per-User Speed**：$\text{TBT} = \frac{1}{\text{avg\_SPS} \cdot \tau}$，$\text{Speed}_{\text{user}} = \text{avg\_SPS} \cdot \tau$，其中 $\tau = 1 + \text{nextn} \cdot a$（`DeepInfer` `plot_pareto.py` 使用 `nextn=3, a=0.75 → τ=3.25` `[A]`）。
- **Decode Throughput / TPS**：$\text{TPS}_{\text{dev}} = \text{avg\_SPS} \cdot B_d \cdot \tau / \text{CP}$ `[A]`。
- **硬件利用率指标**：
  - $\text{MFU}_{\text{TC}} = \text{FLOPs}_{\text{step}} / (T_{\text{step}} \cdot F_{\text{peak}})$（Tensor Core 利用率）；
  - $\text{MBU}_{\text{HBM}} = \text{Bytes}_{\text{step}} / (T_{\text{step}} \cdot BW_{\text{HBM}})$（显存带宽利用率）；
  - $\text{NBU}_{\text{link}} = (V_{\text{disp}} + V_{\text{comb}}) / (T_{\text{comm}} \cdot BW_{\text{link}})$（互联网络带宽利用率）；
  - GPU 综合活跃率（`GPU Util`）受气泡、CPU 调度同步与 LB 尾效应制约——官方 Q&A 报告线上经负载均衡后达到离线完美均衡基准的 **~80%** `[B]`。

### 4.7 最优 GPU 数量与 Prefill:Decode 实例配比解析公式 `[D]`

设系统总输出吞吐需求为 $\Lambda_{\text{out}}$（tok/s），平均**输入/输出长度比**为 $r = L_{\text{in}} / L_{\text{out}}$，3FS 全局 KV Cache **前缀命中率**为 $h \in [0, 1)$，单卡实测有效 Prefill/Decode 吞吐分别为 $P_{\text{thr}}$ 与 $D_{\text{thr}}$（tok/s/GPU）：

$$G_P = \left\lceil \frac{\Lambda_{\text{out}} \cdot r \cdot (1 - h)}{P_{\text{thr}}} \right\rceil, \qquad G_D = \left\lceil \frac{\Lambda_{\text{out}}}{D_{\text{thr}}} \right\rceil, \qquad \frac{G_P}{G_D} = r \cdot (1 - h) \cdot \frac{D_{\text{thr}}}{P_{\text{thr}}}$$

结合 **§8.3 官方 Pareto 图实测工作点**（`C=131,072, τ=3.25`）：
- **SM100**：$P_{\text{thr}} = 87,900$（`EP4, B_p=32K`）；$D_{\text{thr}}(B_d=64) = 18,000$（~282 tok/s/u），$D_{\text{thr}}(B_d=256) = 27,600$（~108 tok/s/u）。
- **Ascend 950DT**：$P_{\text{thr}} = 31,200$（`EP8, B_p=16K`）；$D_{\text{thr}}(B_d=64) = 8,400$（~131 tok/s/u），$D_{\text{thr}}(B_d=256) = 9,900$（~39 tok/s/u）。

| 输入/输出比 ($r$) | KV 命中率 ($h$) | SM100 P:D (`B_d=64`) | SM100 P:D (`B_d=256`) | Ascend 950DT P:D (`B_d=64`) | Ascend 950DT P:D (`B_d=256`) | 典型业务场景 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **10 : 1** | 0% | **2.05 : 1** | 3.14 : 1 | **2.69 : 1** | 3.17 : 1 | 一次性长文档总结 / RAG |
| **10 : 1** | 50% | **1.02 : 1** | 1.57 : 1 | **1.35 : 1** | 1.59 : 1 | 轻度复用 Agent 流程 |
| **10 : 1** | 80% | **0.41 : 1** | 0.63 : 1 | **0.54 : 1** | 0.64 : 1 | **高命中多轮 Agent（72h TTL）** |
| **4 : 1** | 0% | **0.82 : 1** | 1.26 : 1 | **1.08 : 1** | 1.27 : 1 | 常规对话 / 中等代码生成 |
| **4 : 1** | 50% | **0.41 : 1** | 0.63 : 1 | **0.54 : 1** | 0.64 : 1 | 常规多轮对话 |
| **4 : 1** | 80% | **0.16 : 1** | 0.25 : 1 | **0.22 : 1** | 0.25 : 1 | 深度复用代码助手 |
| **1 : 1** | 0% | **0.20 : 1** | 0.31 : 1 | **0.27 : 1** | 0.32 : 1 | 重推理长思考（Reasoning） |
| **1 : 1** | 50% | **0.10 : 1** | 0.16 : 1 | **0.13 : 1** | 0.16 : 1 | 长思维链多轮追问 |
| **1 : 1** | 80% | **0.04 : 1** | 0.06 : 1 | **0.05 : 1** | 0.06 : 1 | 超长生成主导 |

> *注：与官方 Q&A 实测对照——线上混合流量（同时含高 I:O Agent 与重输出 Reasoning）总体维持约 **`P:D ≈ 1:1`**，由于 Decode 推荐最小规模为 `EP64`，最小高效部署单元为 **`64 卡 Prefill + 64 卡 Decode`** `[B]`。若实际业务为 80% 命中率的 `10:1` Agent，则可缩减 P 卡比例至约 `0.4:1 ~ 0.6:1`（并留意按 20% 冗余配额防缩容抖动，官方规定利用率 > 0.8 禁止缩容 `[B]`）。*

---

## 5. 真实源码与配置定位

所有公开基准脚本、Sweep 参数与绘图口径均位于 `deepseek-ai/DeepInfer`（Commit `cdd32f0ce5827ccdb817745d961d27c5353ec61e`）：

| 组件 | 永久链接与精确行号 | 关键作用 `[A]` |
| :--- | :--- | :--- |
| **主压测脚本** | [examples/benchmark.py#L106-L120](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/benchmark.py#L106-L120) | 固定 warmup / measure / profile 步数计划，`prefill_num_requests` 上限 512 |
| **引擎初始化** | [examples/benchmark.py#L155-L192](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/benchmark.py#L155-L192) | 写入 YoCo 截断、强制负载均衡、`LB_STAT_INTERVAL=10`、`gpu_memory_utilization=0.95` |
| **稳态指标统计** | [examples/benchmark.py#L390-L419](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/benchmark.py#L390-L419) | 剔除撞上 EPLB flush 的区间，输出 `prefill_tokens_per_s_per_gpu` 与 `decode_avg_sps` |
| **分段测量与采图** | [examples/benchmark.py#L467-L532](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/benchmark.py#L467-L532) | 关日志静音窗、flush 相位烧步对齐、Decode profiler 置于全流程最末 |
| **Sweep 驱动脚本** | [examples/sweep/run_sweep.sh#L32-L123](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/sweep/run_sweep.sh#L32-L123) | 强制 `ENABLE_MTP_VARLEN=0`、`PROFILE=0`、逐点递增端口防 `TIME_WAIT` |
| **Pareto 绘图脚本** | [examples/sweep/plot_pareto.py#L58-L125](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/sweep/plot_pareto.py#L58-L125) | 计算 $\tau = 1 + \text{nextn}\cdot a$，生成官方两套 Pareto 坐标与副标题 |
| **VE 扫点脚本** | [examples/sweep/ve_sweep.py#L37-L128](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/sweep/ve_sweep.py#L37-L128) | 仅加载 ViT 权重，按 LLM 等价 token 折算单卡图像编码吞吐 |
| **官方 Sweep 命令** | [examples/README.md#L137-L180](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/README.md#L137-L180) | GPU/NPU 复现 Pareto 图的完整环境变量与扫描点参数 |
| **部署 Q&A 基准** | [doc/inference_deployment_qa.md#L17](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L17) | 单集群 155T tok/day 及低谷收入（US\$17.6 vs US\$47.5） |
| **动态验证表格** | [doc/inference_deployment_qa.md#L303-L316](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L303-L316) | Open-PerfectBlend 上 DSpark 变长 vs 定长验证实测增益 |

---

## 6. 基准脚本与配置逐行导读

### 6.1 `benchmark.py` 的三大工程防污染设计 `[A]`

1. **阶段解耦与前缀共享（`#L117-L121`, `#L337-L388`）**：所有请求由单个 `source_seq` 预填充 `context_length - non_cached_tokens`（默认 `32768 - 4096 = 28672`）后执行 `fork_request_batch`。`max(N, K)` 中下标 `>= K` 的请求赋予 `max_tokens=1`，在最后一个 Prefill chunk 后即刻完成并被逐出，确保 Decode 稳态窗口严格只含 `K` 个请求。
2. **EPLB 统计 Flush 免疫（`#L173`, `#L393-L419`, `#L452-L465`）**：EPLB 周期性执行 EP `all_gather` 会引入十几毫秒抖动。`benchmark.py` 将 `DEEPINFER_MOE_LB_STAT_INTERVAL` 设为 `10`（确保 Logged 段能采集到真实 `moe_lb`），同时在测量窗口通过 `lb_flush_countdown()` 标记并**整段丢弃**碰撞了 flush 的区间；而在 Profiler 窗口前则调用 `align_lb_stat_flush_phase` 烧掉多余步数，确保采图窗口零 flush。
3. **Profiler 残留减速隔离（`#L524-L531` + `examples/README.md#L85`）**：`torch.profiler` 退出的残留减速在 `bsz=1` 时仍高达 **~7–11%**，且 trace 内单步耗时会被 profiler 自身开销膨胀最高近 **50%**。因此，脚本严格将 **Decode profiler 置于整个测量流程的最后**，且 `run_sweep.sh` 强制 `PROFILE=0`，严禁从 trace 计算 SPS！

### 6.2 官方复现 Sweep 参数矩阵（`examples/README.md#L143-L179`）`[A]`

| 平台 | 模式 | `DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS` | 并行拓扑 | Context / Replay | 扫描点 (`--sweep_values`) | 其他固定参数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SM100** | Prefill | `32`（取整 416） | `EP4 / CP1` | `131,072` / `yoco=140` | `4096, 8192, 16384, 32768, 65536` | `--non_cached_tokens 4096 --decode_num_requests 64` |
| **SM100** | Decode | `64`（取整 448） | `EP64 / CP1` | `131,072` / `yoco_clip=0` | `8, 16, 32, 64, 128, 256` | `nextn=3, a=0.75 (τ=3.25), prefill_bsz=32768` |
| **SM100** | Encoder | — | `DP1` | `800×800` | `1, 2, 4, 8, 16, 32` | `--warmup 3 --repeats 10` |
| **Ascend 950** | Prefill | `32`（取整 416） | `EP8 / CP1` | `131,072` / `yoco=140` | `2048, 4096, 8192, 16384, 32768` | `--non_cached_tokens 4096 --decode_num_requests 64` |
| **Ascend 950** | Decode | `64`（取整 448） | `EP64 / CP1` | `131,072` / `yoco_clip=0` | `8, 16, 32, 64, 128, 256` | `nextn=3, a=0.75 (τ=3.25), prefill_bsz=32768` |
| **Ascend 950** | Encoder | — | `DP1` | `800×800` | `1, 2, 4, 8, 16, 32` | `--warmup 3 --repeats 10` |

> *特别提示：`run_sweep.sh` 强制关闭变长验证（`DEEPINFER_ENABLE_MTP_VARLEN=0`），Decode 曲线上的 $\tau = 3.25$ 为**假设的 75% 逐 token 接受率**（`1 + 3 × 0.75`），**不是实测接受率** `[A]`/`[B]`。另注意：SM100 Prefill 用 **4 卡**，Ascend 950DT Prefill 用 **8 卡**，对比时必须按**单卡吞吐（tok/s/device）**并显式标出并行度差异。*

### 6.3 关键代码片段导读：`plot_pareto.py` 的口径换算 `[A]`

在 [examples/sweep/plot_pareto.py#L58-L75](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/sweep/plot_pareto.py#L58-L75) 中，横纵轴换算完全透明：

```python
def decode_tau(points: list[dict], draft_acceptance: float) -> float:
    # VARLEN=1 时 avg_SPS 已内含真实接受率，禁止重复乘 τ
    assert not points[0]["mtp_varlen"], "VARLEN=1 时 avg_SPS 已含接受率，不能再乘 τ"
    return 1 + points[0]["nextn"] * draft_acceptance

def decode_axes(points: list[dict], tau: float):
    # 横轴：每用户速度；纵轴：单卡输出吞吐
    xs = [p["decode_avg_sps"] * tau for p in points]
    ys = [p["decode_avg_sps"] * p["decode_num_requests"] * tau / p["cp"] for p in points]
    return xs, ys, [f"{p['decode_num_requests']:,}" for p in points]

def prefill_axes(points: list[dict]):
    # 横轴用实测窗口均值，而非 batch_size/throughput（避免未填满 chunk 的偏差）
    xs = [p["prefill_window_seconds"] / p["prefill_window_steps"] * 1000 for p in points]
    ys = [p["prefill_tokens_per_s_per_gpu"] for p in points]
    return xs, ys, [f"{p['prefill_batch_size']:,}" for p in points]
```

> *自检推论：对任意 Decode 点，必然满足 $y \approx x \cdot B_d$（因 `CP=1`）；对任意满 chunk Prefill 点，必然满足 $B_p / (x/1000) \approx y$。本文 §8.3 正是利用该恒等式验证了 PNG 像素标定误差 < 1.2%。*

---

## 7. 硬件执行瓶颈解剖

将 §4 解析模型计算的**单 token FLOPs / 字节下界**与 §8.3 **官方 Pareto 图实测吞吐**对撞，得到极具洞察力的硬件有效利用率反推表 `[D]`：

### 7.1 Prefill 有效算力反推（`C=131,072, non_cached=4,096, yoco_clip=140`）

在此压测条件下，`K_avg ≈ 129,024`，Encoder `r=2 → K_comp ≈ 64,512`，Decoder Bounded Replay 仅重放 `140` token（分摊 `140/4096 ≈ 3.4%`），合计单 token 计算量 **`18.66 GFLOPs/tok`**（Encoder 线性 `14.87 GF` + Core Attn `1.54 GF` + Encoder Indexer `1.59 GF` + Decoder Replay `0.67 GF`）`[D]`：

| 平台与条件 | 实测峰值吞吐 (`[B, PNG]`) | 等效有效算力 (`[D]`) | 相对 FP8 算力上限的 MFU (`[D]`) | 核心瓶颈诊断 |
| :--- | :---: | :---: | :---: | :--- |
| **SM100（EP4, `B_p=32,768`）** | `87,851 tok/s/GPU` | **`1,640 TFLOPS/GPU`** | **36.4%**（vs 4,500 TF Dense FP8） | B200 算力/带宽比极陡（562.5 F/B），使非 FP8 算子（BF16 Core Attn 1,460 TF、mHC、量化、KV Gather/Scatter）及 EP4 `45.8 GB` 通信占比偏高 |
| **Ascend 950DT（EP8, `B_p=32,768`）** | `31,726 tok/s/NPU` | **`592 TFLOPS/NPU`** | **68.5%**（vs 865 TF 实测硬件上限；59.2% vs 1,000 TF 标称） | 算力/带宽比更均衡（216.3 F/B），且 DeepGEMM-Ascend/FlashMLA 逼近硬件极限，因此端到端有效 MFU 接近 SM100 的 **2×** |

### 7.2 Decode 有效带宽/算力反推（`EP64, C=131,072, nextn=3, τ=3.25`）

由 `Per-User Speed = avg_SPS × 3.25` 反推出真实单步时间 $t_{\text{step}} = 3.25 / \text{Speed}_{\text{user}}$ `[D]`：

| 平台 | $B_d$ | 实测 $t_{\text{step}}$ (`[D]`) | 权重+KV 最小字节 | 等效有效带宽 | 等效有效算力 | 与纯 Roofline 下界差距来源 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SM100** | `64` | **11.52 ms** | 14.27 GB | 1,238 GB/s（15.5%） | 833 TF（18.5%） | DSpark 3 次 draft 步、EP64 A2A、Sampler/DeepSelect、mHC 与逐层 kernel 发射 |
| **SM100** | `256` | **30.01 ms** | 19.52 GB | 650 GB/s（8.1%） | **1,280 TF（28.4%）** | 步时仅增 2.60×（batch 4×），确认显著转向算力受限 |
| **Ascend 950DT** | `64` | **24.75 ms** | 14.27 GB | 576 GB/s（14.4%） | **388 TF（44.8%）** | 同上，且 NPU 端 Engram 无 CPU offload 占用 HBM 带宽与容量 |
| **Ascend 950DT** | `256` | **82.80 ms** | 19.52 GB | 236 GB/s（5.9%） | **464 TF（53.6%）** | 步时激增 3.35×（batch 4×），已深度触及 FP8 算力天花板 |

### 7.3 四大底层硬件微瓶颈（源自官方 README / Q&A `[B]`）

1. **Wide-EP > 32 收益递减**：官方 Q&A 明确指出，扩大 EP 提高算术强度脱离 Memory-bound 后，继续超过 `EP32` 会引入额外通信与同步开销；且同一超节点内多作业共享 NVLink 会互相干扰（建议单超节点独占一个 EP 组）`[B]`。
2. **Ascend 950DT MQA Logits 的 FIX-pipe 瓶颈**：`DeepGEMM-Ascend` 指出 Lightning Indexer 的 MQA scoring kernel 并非算力受限，而是**打满 Cube→GM 写出单元 FIX-pipe（99% 利用率）** `[B]`。
3. **Ascend 950DT DeepEP Combine 的 HBM 争用**：在 `EP64/128` 大规模下，`Combine` 带宽低于 `Dispatch`（EP128: `272–278` vs `313–320 GB/s`），主因是本地归约开销及与 **URMA** 的 HBM 带宽争用，后续待华为固件优化 `[B]`。
4. **FlashMLA 开源版与内部闭源版差距**：开源版 `FlashMLA` 缺少一项手写 SASS 优化，导致 Decode kernel 慢 **5%–10%**，**端到端差距最多 5%** `[B]`。

---

## 8. 性能数据汇总与 SM100 vs Ascend 950DT 深度对比

### 8.1 模型能力与效率基准汇总（官方模型卡 & 技术报告 `[B]`）

#### （a）Base 模型对比（报告 Table 1, p.24；0.3 分以内视为同级）

| Benchmark (Metric) | Shots | DS-V4-Flash-Base (284B / 13B act) | DS-V4-Pro-Base (1.6T / 49B act) | **DS-V4.1-Flash-Base (552B / 8B–16B act)** |
| :--- | :---: | :---: | :---: | :---: |
| **MMLU-Pro (EM)** | 5-shot | 68.3 | 73.5 | **74.1** |
| **SuperGPQA (EM)** | 5-shot | 46.5 | **53.9** | 53.1 |
| **SimpleQA-Verified (EM)** | 25-shot | 30.1 | **55.2** | 42.3 |
| **C-Eval / AGIEval (EM)** | 5 / 3–5 | 92.1 / 83.9 | **93.1 / 84.4** | 92.1 / 83.4 |
| **MultiLoKo (LLM-Judge)** | 5-shot | 42.6 | **50.9** | 45.5 |
| **BBH / BBEH (EM)** | 3 / 1 | 86.9 / 25.4 | **87.5 / 29.8** | 86.1 / 27.2 |
| **DROP (F1) / HellaSwag (EM)** | 1 / 0 | **88.6** / 85.7 | **88.7 / 88.0** | 87.9 / 87.2 |
| **BigCodeBench (Pass@1)** | 3-shot | 56.8 | 59.2 | **60.6** |
| **HumanEval (Pass@1)** | 0-shot | 69.5 | 76.8 | **79.4** |
| **GSM8K / MATH (EM)** | 8 / 4 | 90.8 / 57.4 | 92.6 / **64.5** | **93.0** / 61.1 |
| **MGSM (EM) / LongBench-V2 (EM)** | 8 / 1 | **85.7** / 44.7 | 84.4 / **51.5** | 80.2 / 45.2 |
| **MMMU-Pro / CVBench / DocVQA / RefCOCO-avg** | 4/4/4/0 | — | — | **56.5 / 77.9 / 95.6 / 86.0** |

#### （b）Instruct 与 Agentic 前沿对比（`reasoning_effort=100`, `temp=1.0, top_p=0.95`；报告 Table 3, p.33）

| Benchmark (Metric) | Opus-5.0 | GPT-5.6 Sol | K3 | GLM-5.3 | DS-V4-Pro | DS-V4-Flash | **DS-V4.1-Flash** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPQA Diamond (Pass@1)** | 93.4 | **94.1** | 92.9 | 88.1 | 92.4 | 89.9 | 90.9 |
| **HLE (Pass@1)** *(† text-only)* | **56.3** | 44.5 | 43.5 | 42.0† | 42.7† | 37.8† | 36.8 (39.1†) |
| **Codeforces (Rating)** | — | — | — | — | 3348 | 3289 | **3471** |
| **MathArena Apex (Pass@1)** | — | — | **65.6** | — | 65.3 | 58.6 | **65.6** |
| **Terminal-Bench 2.1 (Pass@1)** | 89.1 | 88.8 | 88.3 | 88.2 | 87.9 | 82.7 | **90.6** |
| **Terminal-Bench 3.0 / 4.0 (Pass@1)** | **43.3 / 51.8** | 34.4 / 39.9 | 17.7 / 12.6 | 28.3 / 37.9 | 11.8 / 12.4 | 7.6 / 7.0 | 30.0 / 31.2 |
| **DeepSWE v1.1 (Resolved)** | 74.0 | 73.0 | 67.5 | 66.9 | 62.7 | 54.4 | **74.2** |
| **ProgramBench (Almost@1)** | **37.0** | 23.0 | 17.5 | 19.0 | 15.5 | — | 20.3 |
| **NL2Repo-Bench (Score)**\* | **75.3** | 56.8 | 58.0 | 58.0 | 61.5 | 54.2 | **64.0** (报告 65.4)\* |
| **CyberGym (Pass@1)** | — | 84.5 | 80.0 | 84.5 | 83.3 | 76.7 | **88.1** |
| **SEC-Bench Pro / ExploitGym (Pass@1)** | — / 22.1 | **74.3 / 33.7** | — / — | — / 15.0 | 56.4 / 5.4 | 30.9 / 1.8 | 62.8 / 15.3 |
| **HLE w/ tools (Pass@1)** | 63.6 | — | 59.8 | 62.5 | 60.0 | 51.5 | **63.9** |
| **AutomationBench / ALE (Pass@1)** | 50.3 / 28.6 | 45.8 / 26.7 | 46.7 / 27.6 | 48.8 / 28.5 | 43.2 / 25.7 | 37.7 / 25.2 | **54.8 / 31.8** |
| **Chartography / BabyVision / ZeroBench** | **84.0 / 94.1** / 52.0 | 79.9 / 88.9 / **53.0** | 68.1 / 85.7 / 41.0 | — | — | — | 78.9 / 89.6 / 49.0 |

> *\* 版本差异勘误标注：HuggingFace `README.md` (`#L130`) 记载 NL2Repo-Bench 为 **`64.0`**，而技术报告 PDF p.33 Table 3 记载为 **`65.4`** `[B]`，两者均严格如实并列标注。*

#### （c）多 Agent Scaffold 跨框架稳定性（Max effort, 1M ctx, `max_steps=500`；README `#L151-L154` / 报告 Table 4–5）

| Benchmark | Claude Code (`v2.1.251`) | Codex | OpenCode | Pi | mini-SWE | DSH Minimal | DSH Standard | DSH PTC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepSWE v1.1 (Resolved, N=8)** | 69.8 *(4版均值 68.9)* | 65.6 | 65.5 | 66.2 | **74.2** | 72.6 | 70.5 | 67.6 |
| **Terminal-Bench 2.1 (Pass@1, N=3)** | 88.0 *(4版均值 87.8)* | 84.1 | 85.0 | 86.1 | 90.3 | **90.6** | 85.8 | 85.8 |

#### （d）`reasoning_effort` 推理成本–精度控制曲线（报告 p.34–35, p.48 `[B]`）

API 暴露三档预设：`low = 50`、`high = 75`、`max = 100`。从 `effort=25` 提升至 `100` 时：
- 8 项推理基准平均 Pass@1：**`67.1% → 76.3%`**，平均输出长度统一放大 **2.0–3.1×**（如 AIME 2026: `4.6k → 11.4k` tokens；MathArena Apex 2025: `29.1k → 86.1k` tokens，分数 **`25.3% → 65.6%`**，+40.3 点）。
- DeepSWE v1.1：**`66.0% → 74.2%`**；Terminal-Bench 2.1：**`82.4% → 90.6%`**（约 **2.5×** 总输出 token）。
- **帕累托甜点**：收益高度前置——**`effort 60–80`** 以不到最大档一半的 token 预算即可收回绝大部分精度；最后冲刺到 `100` 会让 Agent 轨迹拉长 **`1.6–1.8×`** 仅换取边际提升。

### 8.2 官方算子与推测解码公开 Benchmark 汇总 `[B]`

#### （a）`DeepGEMM-Ascend`（Ascend 950DT, CANN 9.20, `bench_msprof`, cold L2）

| 算子类别 | 关键形状 / 精度 | 延迟 (us) | 算力 (TFLOPS) | 硬件上限 / 带宽 | 利用率 / 说明 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Dense GEMM** | `FP4×FP4`, `4096×7168×16384` | 565.6 | **1,701** | **1,730 TF** | **98.3%** |
| **Dense GEMM** | `FP8×FP4`, `4096×7168×16384` | 1,117.8 | **861** | **865 TF** | **99.5%** |
| **Dense GEMM** | `FP8×FP8`, `4096×7168×16384` | 1,117.6 | **861** | **865 TF** | **99.5%** |
| **Dense GEMM** | `BF16×BF16`, `4096×7168×16384` | 2,229.9 | **431** | **432 TF** | **99.8%** |
| **M-Grouped (`FP8×FP4`)** | 4g×8192 / 8g×4096, `7168×3072` | 1,778.0 / 1,778.9 | 856 / **862** | 98 / 130 GB/s | BF16 输出 |
| **M-Grouped (`FP8×FP4`)** | 4g×8192 / 8g×4096, `4096×4096` | 1,356.1 / 1,356.5 | 855 / **861** | 148 / 180 GB/s | BF16 输出 |
| **MQA Logits (Prefill)** | `FP8` / `FP4`, Q=4096, K=8192, h=32, d=128 | 302.6 / 277.4 | 681 / **743** | 283 / 277 GB/s | **FIX-pipe 99%** |
| **MQA Logits (Decode)** | `FP8` / `FP4`, Q=256, K=8192, h=32, d=128 | 150.9 / 124.2 | 565 / **708** | 2,006 / 1,349 GB/s | **FIX-pipe 99%** |
| **MegaMoE (EP8, top-6)** | 96e, `5120×2304`, T=64 / 256 | 138.7 / 225.5 | 228.5 / 562.5 | 1,850 / 1,257 GB/s | 通信 37.5 / 91.6 GB/s |
| **MegaMoE (EP8, top-6)** | 384e, `5120×2304`, T=4096 / 16384 | 2,567.7 / 9,768.6 | 790.3 / **831.0** | 568 / 325 GB/s | 通信 128.8 / 135.2 GB/s |
| **MegaMoE (EP8, top-6)** | 384e, `7168×3072`, T=4096 / 16384 | 4,600.7 / 17,904.2 | 823.4 / **846.3** | 531 / 269 GB/s | 通信 100.6 / 103.3 GB/s |
| **HC Prenorm GEMM** | `M=4096 / 8192, N=24, K=28672` | 72.7 / 136.7 | 78 / 82 | **3,276 / 3,463 GB/s** | 逼近 HBM 写极限 |

*(注：`DeepGEMM` NVIDIA 侧 README 公开了 H800 上最高 **1,550 TFLOPS** `[B]`；SM100 完整 FP8/FP4/MegaMoE 独立表格在当前 README 未直接列出 `[U]`。)*

#### （b）`DeepEP-Ascend` EP All-to-All（Ascend 950DT, CANN 9.2.0, PoC HDK, Clos netlayer 1, `16,384 tok/rank`, `H=7168`, `topk=6`, `E=256`, 32 AIC/64 AIV, FP8 Dispatch / BF16 Combine）

| EP 规模 | Dispatch 带宽 (GB/s) | Combine 带宽 (GB/s) | 备注 |
| :---: | :---: | :---: | :--- |
| **EP8** | **373–375** | **345–347** | ≤EP32 达物理有效负载上限 ~90–95% `[B]` |
| **EP16** | **348–352** | **338–341** | — |
| **EP32** | **335–340** | **320–324** | — |
| **EP64** | **323–327** | **294–298** | Combine 受本地归约与 URMA/HBM 争用影响 |
| **EP128** | **313–320** | **272–278** | — |

*(注：该结果来自华为提供的手动配置 PoC HDK，非公开发布的商用 Q3 HDK 版本 `[B]`。)*

#### （c）`FlashMLA` 与 `DeepSelect`

| 算子 | NVIDIA B200 (CUDA 13.3) | Huawei Ascend 950DT | 说明 `[B]` |
| :--- | :---: | :---: | :--- |
| **Fused norm+RoPE+attn+RoPE+cast (Prefill)** | **1,460 TFLOPS** | **406 TFLOPS** | 融合消除小核开销 |
| **Fused norm+RoPE+attn+RoPE+cast (Decode)** | **950 TFLOPS** | **350 TFLOPS** | CUDA 需预置置换 `q_b_proj` 与 `wv_proj` |
| **Sparse MLA Prefill** | **1,350 TFLOPS** | **425 TFLOPS**（2026.11.26，**98.5%** 峰值；初版 410 TF） | — |
| **Sparse MLA Decode** | **1,024 TFLOPS** | **372 TFLOPS**（2026.11.26，**86.1%** 峰值；初版 360 TF） | — |
| **Dense MHA Prefill (fwd / bwd)** | **1,460 / 1,000 TFLOPS** | 不支持 `[U]` | 由 NVIDIA 贡献 |
| **DeepSelect (`topk=512`)** | 较 `torch.topk` **2–20×** | 较 `torch.topk` **2–20×** | 纯带宽算子，精确曲线仅以 PNG 发布 `[U]` |

#### （d）DSpark 动态变长验证 vs 定长-5（Open-PerfectBlend, EP64/DP64 测算；Q&A `#L309-L316` `[B]`）

| 并发 (seqs/rank) | 定长-5 验证长 | 动态验证长 | 定长-5 接受长 | 动态接受长 | 定长-5 吞吐 (tok/s/rank) | 动态吞吐 (tok/s/rank) | **动态增益** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **16** | 5.00 | 4.44 | 3.32 | 3.24 | 4,891 | 4,816 | −1.5% |
| **32** | 5.00 | 3.65 | 3.25 | 3.17 | 8,964 | 9,111 | +1.6% |
| **48** | 5.00 | 3.94 | 3.30 | 3.26 | 12,032 | 12,467 | +3.6% |
| **60（生产点）** | 5.00 | 3.58 | 3.30 | 3.21 | 13,730 | **14,466** | **+5.4%** |
| **72** | 5.00 | 3.24 | 3.29 | 3.12 | 14,962 | 15,961 | +6.7% |
| **96** | 5.00 | 3.24 | 3.30 | 3.15 | 16,817 | 18,660 | **+11.0%** |

### 8.3 `DeepInfer` 官方 Pareto 图像素标定读数表 `[B, PNG像素标定]`

> **读数声明**：官方仅在 `doc/images/*.png` 中发布图像，未附带原始 JSONL。以下全部坐标均由纯 Python stdlib PNG 解码器精确识别坐标轴刻度线与圆点像素中心线性回归获得；用 `plot_pareto.py` 恒等式（`B_p/x ≈ y`、`x·B_d ≈ y`）交叉校验，**全部 22 个数据点的自检误差 < 1.2%（保守标注总误差 ±1.5%）**。

#### （a）Prefill Pareto（`384+32 experts | context=131,072 | Decoder Bounded Replay=140 tok`）

| `prefill_batch_size` (tok/DP rank) | SM100 (**EP4DP4**) 延迟 (ms) | SM100 吞吐 (tok/s/GPU) | Ascend 950DT (**EP8DP8**) 延迟 (ms) | Ascend 950DT 吞吐 (tok/s/NPU) | 单卡比 (SM100/950DT)\* |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **2,048** | — | — | 79.8 | 25,702 | — |
| **4,096** | 59.6 | 69,044 | 148.8 | 27,486 | 2.51× |
| **8,192** | 103.8 | 79,248 | 275.0 | 29,755 | 2.66× |
| **16,384** | 190.7 | 86,023 | 524.8 | 31,188 | 2.76× |
| **32,768** | 372.5 | **87,851** | 1,031.6 | **31,726** | **2.77×** |
| **65,536** | 744.5 | **87,851** | — | — | — |

*\* 特别注意：SM100 Prefill 使用 **4 卡**（EP4DP4），Ascend 950DT 使用 **8 卡**（EP8DP8），两者并行规模不同（影响 EP 通信比与单卡专家数），严禁忽视该条件直接归因于裸片算力。*

#### （b）Decode Pareto（同构：`EP64DP64 | 384+64 experts | context=131,072 | nextn=3 | τ=3.25`）

| `decode_num_requests` (req/rank) | SM100 单用户 (tok/s/u) | SM100 吞吐 (tok/s/GPU) | Ascend 950DT 单用户 (tok/s/u) | Ascend 950DT 吞吐 (tok/s/NPU) | 单卡比 (SM100/950DT) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **8** | 352.3 | 2,802 | 332.1 | 2,649 | **1.06×** |
| **16** | 339.1 | 5,383 | 295.4 | 4,718 | 1.14× |
| **32** | 327.4 | 10,421 | 213.0 | 6,795 | 1.53× |
| **64** | **282.0** | **18,003** | **131.3** | **8,383** | **2.15×** |
| **128** | 186.6 | 23,833 | 71.6 | 9,132 | 2.61× |
| **256** | 108.3 | **27,621** | 39.3 | **9,933** | **2.78×** |

#### （c）Wide-EP 消融：`EP8DP8 (384+32)` vs `EP64DP64 (384+64)`（源自 `wide_ep_decode_pareto.png` 旧版基线图）

| `decode_num_requests` | EP8 单用户 (tok/s/u) | EP8 吞吐 (tok/s/GPU) | EP64 单用户 (tok/s/u) | EP64 吞吐 (tok/s/GPU) | **Wide-EP 吞吐增益** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **8** | 238.4 | 1,883 | 325.3 | 2,614 | **+38.8%** |
| **16** | 230.1 | 3,672 | 314.6 | 5,024 | **+36.8%** |
| **32** | 220.1 | 7,010 | 297.3 | 9,484 | **+35.3%** |
| **64** | 197.8 | 12,642 | 246.3 | 15,704 | **+24.2%** |
| **128** | 150.1 | 19,150 | 178.5 | 22,786 | **+19.0%** |
| **256** | 97.8 | 24,871 | 103.1 | 26,283 | **+5.7%** |

*(注：`wide_ep_decode_pareto.png` 采集于 2026.11.28 SM100 性能优化刷新前，故其 EP64 数值略低于表 (b) 的新版 `decode_pareto.png`；低并发增益巨大，高并发转向算力受限后增益收窄。)*

### 8.4 NVIDIA SM100（B200/GB200）vs Huawei Ascend 950DT 深度对比

#### （a）硬件规格对照

| 规格维度 | NVIDIA B200 / GB200 (SM100) | Huawei Ascend 950DT (`dav-3510`) | 证据分级 |
| :--- | :--- | :--- | :---: |
| **微架构** | Blackwell SM100（双裸晶, 5th-Gen Tensor Core） | Da Vinci v3 (`dav-3510`, Cube + Vector AIV) | `[B]` |
| **FP4 Dense 峰值** | **9,000 TFLOPS**（NVFP4, 2:4 稀疏 18 PF） | 标称 **2,000 TFLOPS** / 实测上限 **1,730 TF** | `[B]`/`[C]` |
| **FP8 Dense 峰值** | **4,500 TFLOPS**（2:4 稀疏 9 PF） | 标称 **1,000 TFLOPS** / 实测上限 **865 TF** | `[B]`/`[C]` |
| **BF16 Dense 峰值** | **2,250 TFLOPS**（2:4 稀疏 4.5 PF） | 实测 Cube 上限 **432 TFLOPS**（标称 ~547 TF） | `[B]`/`[C]` |
| **HBM 容量与类型** | **180 GB** 官方标称（物理 192 GB HBM3e） | **144 GB**（华为自研 **HiZQ 2.0**） | `[B]` |
| **HBM 带宽** | **8.0 TB/s** | **4.0 TB/s**（实测 HC Prenorm 写达 3.46 TB/s） | `[B]` |
| **FP8 Ridge Point** | **562.5 FLOP/B**（4500 / 8） | **216.3 FLOP/B**（865 / 4） | `[D]` |
| **Scale-Up 互联** | **1.8 TB/s 双向 NVLink 5**（NVL72 全互联 130 TB/s） | **2.0 TB/s Unified Bus**（UBMEM / URMA / UBL128） | `[B]` |
| **低谷单卡小时收入** | **US\$47.5 / GPU·h**（比值 **2.70×**） | **US\$17.6 / NPU·h**（950DT-PC16 UBL128） | `[B]` |
| **单卡 TDP / 公开报价** | GB200/HGX B200 视机型而定；云报价未在仓库披露 | 官方单卡 TDP 与商业售价未在公开仓库披露 | `[U]` |

#### （b）软件栈与算子生态实现差异

| 层级 | NVIDIA SM100 栈 | Huawei Ascend 950DT 栈 | 关键工程差异 `[A]`/`[B]` |
| :--- | :--- | :--- | :--- |
| **运行时/编译器** | CUDA ≥ 13.2（推荐，含原生 `cvt.rn.bf16x2`）+ GCC ≥ 13 | CANN 9.3（推荐）/ 9.2 + `bisheng` + `torch_npu` (aarch64) | 首次运行 Ascend PPL 需 >20 分钟编译 kernel |
| **GEMM / MegaMoE** | `DeepGEMM`（CUTLASS/CuTe 思想, 4×UE8M0 打包 `int`） | `DeepGEMM-Ascend`（MAD 抽象、稀疏加载、协程流水、2×UE8M0 打包 `int16` MN-major） | API 完全兼容，scale layout 不同 |
| **EP 通信库** | `DeepEP` v2.6（NCCL ≥ 2.32.3 Gin + NVLink + RDMA） | `DeepEP-Ascend`（HCOMM + UBMEM + URMA） | Ascend 暂不支持 EP hybrid、CPU Engram 与图捕获 |
| **Attention 核** | `FlashMLA` CUDA（含手写 SASS，缺 1 项内部优化） | `FlashMLA` Ascend `dav-3510`（2026.11.26 达 98.5% 峰值） | CUDA 需预置换 `q_b_proj`/`wv_proj`；Ascend 暂不支持 Dense MHA |
| **小算子库** | `TileKernels` CUDA（TileLang ≥ 0.1.15） | `TileKernels` Ascend（同 Python API 运行时自动分派） | 含 MoE 路由、Quant、Engram、mHC、RoPE |
| **Top-K 算子** | `DeepSelect` CUDA（Cluster 归约 + TMA） | `DeepSelect` Ascend v1.1.0（补齐 `float32` TopK） | Ascend `bf16` 仅支持 `int32` 索引且不支持按值排序 |
| **Engram 卸载** | **Host 内存 + 单边 RDMA 读**（NVLink 传 scale） | **暂不支持 CPU offload，全驻留 NPU HBM** | 严重挤占 Ascend 144 GB HBM 显存预算 |
| **推荐 Prefill / Decode** | Prefill **4 卡** / Decode **64 卡** | Prefill **8 卡** / Decode **64 卡** | Ascend 因单卡 HBM 更小且 Engram 驻留，Prefill 需更大 EP |

---

## 9. 关键结论与部署配比决策

1. **单位算力与商业经济性惊人自洽**：在 `C=131,072` 的同构 Decode EP64 高吞吐工作点（`B_d=256`）与各自典型 Prefill 点（`B_p=32,768`），SM100 相对 Ascend 950DT 的单卡性能比均为 **`2.77× ~ 2.78×`**，与官方披露的单卡低谷小时收入比 **`US\$47.5 / US\$17.6 = 2.70×`** 高度吻合 `[B]`/`[D]`。在低并发交互场景（`B_d=8`），Ascend 950DT 凭借 4 TB/s 高带宽 HiZQ 2.0 达到了 SM100 **94.5%** 的单用户速度（`332.1` vs `352.3 tok/s/u`）！
2. **线上集群部署硬性建议** `[B]`/`[D]`：
   - **最小高效单元**：`64 卡 Prefill + 64 卡 Decode`（`1P + 1D`，在线混合流量经验配比约 `1:1`；高命中 Agent 业务可下调 P 卡至 `0.4–0.6 : 1`；重思考长输出业务可下调至 `0.1–0.3 : 1`）。
   - **Prefill chunk 选型**：SM100 取 `16K–32K`（`32K` 后吞吐完全走平，无谓翻倍 TTFT）；Ascend 950DT 取 `8K–16K`（`16K` 已达峰值 `98.3%`）。
   - **Decode 并发甜点**：SM100 推荐 `B_d=64~128`（`18K~24K tok/s/GPU` 且 `187~282 tok/s/u`）；Ascend 950DT 推荐 `B_d=32~64`（`6.8K~8.4K tok/s/NPU` 且 `131~213 tok/s/u`），超过 `B_d=128` 收益急剧恶化。
   - **3FS 存储与跨数据中心**：每 GPU 逻辑容量预算 **`14.4 TB`**（推荐单台存储机配 `20 × 30.73 TB SSD`，≥40 GB/s 读 / 5 GB/s 写，[第 12B 章](./12B_3FS分布式存储系统.md)对照 4+2 与 10+2 的容量倍率，Agent 约 72h / Chatbot 约 7d）；每 8 卡 P↔D 互联带宽预算 **`400 Gbps`** `[B]`。
   - **Reasoning Effort 性价比挡位**：常规生产流量推荐 **`effort 60–80`（`high=75`）**，仅对极难任务开启 `max=100` `[B]`。

---

## 10. 线上排障、性能剖析与源码精读路线（Debug, Profiling & Reading Playbook）

### 10.1 四个高频性能回归排查场景

| 场景 | 典型症状 | 核心排查动作与关键指标 | 根因判据与止血处方 |
| :--- | :--- | :--- | :--- |
| **① SM100 MFU 卡在 ~36%，未查清非 FP8 占比** | Prefill `B_p=32,768 → 65,536` 吞吐走平在 **`87,851 tok/s/GPU`**（延迟翻倍 `372.5 → 744.5 ms`），等效 `1,640 TF` 仅达 `4,500 TF` 的 **`36.4%`** | 1. 严禁从含 profiler 的 trace 读 SPS（开销膨胀最高近 **50%**，退出残留减速 **7–11%** `[A]`/`[B]`）；用 `benchmark.py` 末尾独立 `profile` 窗（经 `align_lb_stat_flush_phase` 剔除 EPLB flush）。<br>2. 在 Nsight Systems / `torch.profiler` 中拆 4 桶耗时：**FP8 GEMM/MegaMoE** vs **BF16 Core Attn**（B200 BF16 峰值仅 `2,250 TF`，`FlashMLA` `1,350–1,460 TF`）vs **小核**（mHC、动态量化、KV Gather/Scatter、RoPE）vs **EP4 `45.77 GB` A2A 裸露气泡**。 | 若 BF16 Core Attn + 小核 + 通信占比高属结构性天花板，无谓拉大 `B_p` 只会翻倍 TTFT；若 `FlashMLA` Decode 明显偏慢，核查开源版缺少 1 项手写 SASS 优化（kernel 慢 `5%–10%`、端到端上限 `5%` `[B]`）；若 rank 间长尾明显，核查 `moe_lb` 与 `DEEPINFER_FORCE_LOAD_BALANCE`。 |
| **② Decode `B_d` 扩大但单用户 TPS 崩塌** | Ascend 950DT `B_d: 64 → 256` 吞吐仅 **`+18.5%`**（`8,383 → 9,933`），单用户暴跌 **`70.1%`**（`131.3 → 39.3 tok/s/u`，步时 `24.75 → 82.80 ms`）；SM100 `64 → 256` 从 `282.0 → 108.3 tok/s/u` | 1. 对照 §2.4 Roofline：Ascend 950DT (`216.3 FLOP/B`) 在 **`B_d ≈ 18~20`** 即越过拐点，SM100 (`562.5 FLOP/B`) 在 **`B_d ≈ 52`** 越界。<br>2. 核查 `plot_pareto.py` 的 `VARLEN` 口径：开启 `DEEPINFER_ENABLE_MTP_VARLEN=1` 时 `avg_SPS` 已内含真实接受率，禁止重复乘 `τ`。<br>3. 检查 `DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL=32` 桶回退与线上 DualPath LB 是否漏掉“总 KV 长度”维。 | 收敛并发至甜点区：**SM100 `B_d=64~128`**、**Ascend 950DT `B_d=32~64`**；高并发算力打满时配合 DSpark 动态变长验证缩短验证长度（§8.2(d)：`B_d=96` 验证长 `3.24` 换取 **`+11.0%`** 吞吐增益 `[B]`）。 |
| **③ Ascend 950DT `144 GB` HBM 被 Engram 挤爆** | Ascend 部署 `EP4` Prefill 或高并发长上下文时 OOM，或 KV 池可用容量骤缩、HBM 带宽异常紧张 | 1. 核查平台差异：SM100 支持 **Engram 196B 放 Host 内存走 RDMA**，而 Ascend 950DT **暂不支持 CPU offload，全驻留 NPU HBM** `[B]`（且暂不支持 EP hybrid 与图捕获）。<br>2. 对照 §4.2 权重账本：`EP4` 20L 静态权重已占 `42.39 GB`（40L 全驻留 `84.79 GB`），叠加 Engram 与 `gpu_memory_utilization=0.95` buffer 极易爆显存。<br>3. 排除首次运行 PPL 编译（>20 分钟）引发的内存尖峰误判。 | Prefill 至少扩至 **`EP8`**（20L 权重降至 `22.84 GB`，40L `45.68 GB`）且 `B_p` 控制在 **`8K–16K`**（`16K` 已达峰值 `98.3%`）；Decode 固定 **`EP64`**（40L 仅 `12.52 GB/card`），并检查 `DEEPINFER_NUM_STATE_SLOTS_RATIO`（默认 `1.25`）防止 SWA 槽位过度预留。 |
| **④ MQA Logits 打满 FIX-pipe 99%** | `bench_msprof` 中 Lightning Indexer scoring 的 Cube 算力远未满载（Prefill FP8 `681 TF` / Decode FP8 `565 TF` vs `865 TF` 峰值），但 **FIX-pipe（Cube→GM 写出）持续 99%**，且长上下文耗时激增 | 1. 检查实际 Indexer 精度路径：§8.2(a) 显示 **FP4** 比 FP8 显著缓解写压（Prefill `302.6 → 277.4 us`、`743` vs `681 TF`；Decode `150.9 → 124.2 us`、`708` vs `565 TF` `[B]`）。<br>2. 检查 Decoder 后 4 个索引层 `[24,28,32,36]` 是否命中 **`cand_blocks=2048 × cand_bs=8 = 16,384`** 候选池截断。<br>3. 对照 §4.3：1M 上下文时 Full-Mode 索引层在 Prefill 占 **`28.2%`** 算力（AI 跌至 `414 FLOP/B`），在 Decode 占 **`39.1%`**（KV 读 `183.3 MB` 逼近权重 `195.7 MB`）。 | 确认开启 **FP4/MXFP4 Indexer K** 且无意外回退至 Full-Mode；在 Prefill LB 中将 `≥256K` 长请求独立分桶隔离，避免 MQA Logits FIX-pipe 阻塞 `<64K` 短请求的 TTFT。 |

### 10.2 三阶段压测与源码精读路线

1. **阶段 1（入门，约 1 小时）：口径对齐与解析建模**
   - 精读 §1.1 速查卡、§2.4 ASCII Roofline/P:D 盒绘与 §4.1–§4.4，手算/脚本复核 `890 B/tok`、`562.5` vs `216.3 FLOP/B` 与 `P:D` 配比表。
   - 阅读 [examples/sweep/plot_pareto.py#L58-L125](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/sweep/plot_pareto.py#L58-L125)，掌握 `VARLEN=0` 约束与 `B_p/(ms/1000) ≈ y`、`x·B_d ≈ y` 自检恒等式。
2. **阶段 2（进阶，约半天）：拆解防污染基准并跑通单机 Sweep**
   - 精读 [examples/benchmark.py#L106-L192](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/benchmark.py#L106-L192)、[`#L390-L532`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/benchmark.py#L390-L532) 与 [examples/sweep/run_sweep.sh#L32-L123](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/sweep/run_sweep.sh#L32-L123)（`fork_request_batch` 解耦、EPLB flush 免疫、profiler 末位隔离、端口防 `TIME_WAIT`）。
   - 按 §6.2 参数矩阵在单节点跑通 `prefill`（SM100 `EP4` / 950DT `EP8`）与 `encoder`（`DP1`），核对实测曲线与 §8.3(a) 标定值偏差。
3. **阶段 3（专家，1–2 天）：集群 Wide-EP 调优与底层微瓶颈联动**
   - 跨节点复现 `EP64` Decode Sweep 与 `EP8 vs EP64` 消融（§8.3(c)），再切换 `VARLEN=1` 实测真实业务接受率与 DSpark 增益拐点（§8.2(d)）。
   - 联动第 06–10 章源码深潜微瓶颈：`FlashMLA` SASS 差异、`DeepGEMM-Ascend` MQA Logits FIX-pipe、`DeepEP-Ascend` EP64/128 Combine URMA/HBM 争用，并结合业务 `I:O` 比与命中率闭环敲定 `P:D` 卡数及 3FS 存储预算（`14.4 TB/GPU`）。

---

## 11. 参考文献与跨章索引

### 一手文献与开源仓库
1. DeepSeek-AI. *DeepSeek-V4.1-Flash Model Card & Technical Report* (Pages 23–24, 32–35, 48). [`hf_v41_flash/README.md`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md) & [`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json).
2. DeepSeek-AI. *DeepInfer* (`cdd32f0ce5827ccdb817745d961d27c5353ec61e`): [`README.md`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md), [`examples/README.md`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/README.md), [`doc/inference_deployment_qa.md`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md).
3. DeepSeek-AI. 算子生态仓库：[`DeepGEMM`](https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf), [`DeepGEMM-Ascend`](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7), [`DeepEP`](https://github.com/deepseek-ai/DeepEP/tree/009ee50ae7f076c2e73a15318a4429a442971c5f), [`DeepEP-Ascend`](https://github.com/deepseek-ai/DeepEP-Ascend/tree/f5ea3045ba7f5c181b10f804f1eabd572db7b431), [`FlashMLA`](https://github.com/deepseek-ai/FlashMLA/tree/98cea9223f942d0dac14e19a7151da860207d169), [`DeepSelect`](https://github.com/deepseek-ai/DeepSelect/tree/e90f113014a2b8ad49082ecc4829c4511b1e9c13), [`TileKernels`](https://github.com/deepseek-ai/TileKernels/tree/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18).
4. NVIDIA Blackwell / HGX B200 公开规格 Datasheet（180 GB 官方标称 / 192 GB 物理 HBM3e、8.0 TB/s、2.25/4.5/9 PFLOPS Dense、NVLink 5 1.8 TB/s 双向）`[B]`/`[C]`.
5. Huawei Ascend 950 / SuperPoD 官方发布资料（Ascend 950DT、HiZQ 2.0 144 GB、4 TB/s、2 TB/s 互联、1 PF FP8 / 2 PF FP4 基线）`[B]`/`[C]`.

### 跨章索引
- [第 01 章：DeepSeek 模型架构](./01_DeepSeek模型架构.md) —— 552B 骨干、196B Engram 与 890 B/tok 总体账本。
- [第 02 章：CED 与 Attention](./02_CED与Attention.md) —— CSA2 静态三模式、Hierarchical Sparse Indexer 与 SWA Bounded Replay。
- [第 03 章：MoE 与专家路由](./03_MoE与专家路由.md) —— 384+1 专家路由机制与负载均衡数学原理。
- [第 04 章：Engram 与 mHC](./04_Engram与mHC.md) —— Host RDMA 卸载边界与 Single-Pass mHC 访存特征。
- [第 05 章：DSpark 推测解码](./05_DSpark推测解码.md) —— 半自回归草稿生成与置信度驱动的变长验证。
- [第 06 章：FlashMLA 源码](./06_FlashMLA源码.md) —— FP4/FP8 KV Cache 物理布局与融合 attention kernel。
- [第 07 章：DeepGEMM 源码](./07_DeepGEMM源码.md) —— Dense/Grouped GEMM、Mega MoE 与 MQA Logits FIX-pipe。
- [第 08 章：DeepEP 源码](./08_DeepEP源码.md) —— All-to-All dispatch/combine、NVLink/URMA 通信与重叠接口。
- [第 09 章：TileLang 与 TileKernels](./09_TileLang与TileKernels.md) —— 量化、mHC 与路由小算子的跨平台融合实现。
- [第 10 章：DeepSelect 源码](./10_DeepSelect源码.md) —— Lightning Indexer 与采样器 Top-K 带宽优化。
