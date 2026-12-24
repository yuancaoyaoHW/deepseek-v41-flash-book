# 第 04 章：Engram 条件记忆系统与 Single-Pass mHC / Mega-mHC

## 1. Engram 如何记住常见搭配？

**连续几个 token 决定查哪些行，上下文决定把查到的特征加多少。** 这就是 Engram 的「条件记忆」。[原论文 §2](https://arxiv.org/html/2601.07372v1#S2) 把这两步称为检索和融合。`[C]`

**为什么值得单独查一次表？** V4.1-Flash 把两所学校的名字切成 `上海 | 交通大学` 和 `西安 | 交通大学`。读到「交通大学」时，普通词嵌入只看当前 token，两次取到同一个向量。要分清学校，主干还得把地名和校名组合起来。Engram 可以直接用这两个 token 一起查表，让模型复用训练时学过的校名特征。`[A]` `[C]`

**表里存了什么？** 每行是 256 个可训练的数。在同一层，同一个搭配会读到同一组行，训练时的预测误差会通过反向传播调整这些数。推理时表已固定，当前对话不会写回这张表。`[A]` `[B]`

**同一个短语有两种意思怎么办？** 把「谈到水果，我首先想到的是苹果」里的「水果」改成「手机」。在「苹果」这个位置，末尾 4 个 token 完全相同。Engram 读到的内容也相同，但前面各层的注意力能把话题带进隐藏状态。模型用这个状态调节写入量，这一步叫**门控**。`[A]`

```widget:engram-lookup
```

**沿着「苹果」这个位置走一遍**

此时模型已经读入「苹果」。Engram 更新的是这个位置的表示，后续网络会用它来预测下一个 token。

1. **定位。** 连续的 $n$ 个 token 组成一个 $n$-gram。以「苹果」结尾的 2、3、4-gram 分别是 `的是 | 苹果`、`想到 | 的是 | 苹果` 和 `首先 | 想到 | 的是 | 苹果`。每个片段在 8 个独立的表区间各取一行。比如把「首先」换成「最后」，前两组可以原样复用，只有 4-gram 的 8 行改变。`[A]` `[D]`
2. **组合。** 把 24 行按顺序拼成 `24 × 256 = 6,144` 维向量，再乘一个训练好的矩阵 `wkv`。结果分成 **4 个键 K 和 1 个值 V**。键用来和当前上下文比较，值是准备加进模型的内容。到这里还用不到更早的上下文。`[A]`
3. **写入。** mHC 让模型同时保留 4 份隐藏状态，叫作 4 条残差流。每条流用自己的状态 $h_i$ 和键 $K_i$ 算出一个标量 $g_i$，再更新为 $h'_i = h_i + g_i V$。四条流共享同一个 $V$，各自决定加多少。随后 mHC 把更新后的流混合，送入本层注意力。`[A]`

回到「苹果」。两句话在**同一层**得到相同的 $K$ 和 $V$。即使某条流的门值不同，它也只能缩放同一个 $V$，无法把它换成另一条释义。水果和品牌的区别还要靠原有的 $h_i$ 与后续网络表达。这里的门值也不代表「苹果是水果」的概率。

<details class="ch04-note">
<summary>核对例句、分词和行号</summary>

「交通大学」的原始 ID 是 `91413`。用 `上海 | 交通大学` 和 `西安 | 交通大学` 查询 L1 的 2-gram 第 0 号头，命中的行号分别为 `13,018,122` 和 `8,158,503`。行号从 0 开始。这里能验证两组 ID 选中了不同的行，具体学到什么还需分析权重。

例句用 [V4.1-Flash 的 tokenizer.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/tokenizer.json) 编码，不加特殊 token。用 [build_compressed_token_map](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L17-L61) 映射 ID，再用 [NgramHashState.forward](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L159-L184) 计算行号。第 4.1 节给出「的是 | 苹果」前两个头的算式。`[A]`

| 改动（每次仅改一处） | 2-gram 改变 | 3-gram 改变 | 4-gram 改变 | 原因 |
| --- | --- | --- | --- | --- |
| 水果 → 手机 | 0 行 | 0 行 | 0 行 | 变化在窗口外 |
| 首先 → 最后 | 0 行 | 0 行 | 8 行 | 仅 4-gram 包含这个位置 |
| 苹果 → 香蕉 | 8 行 | 8 行 | 8 行 | 三个片段都以它结尾 |

以上是本例在 L1、L14 **各自层内**与原句比较的结果。换别的词时还要考虑词表压缩和哈希碰撞。交互示例中的门值按 [Engram.forward](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L350-L365) 的公式演示，输入分数由读者设定。真实分数需要该层的权重和隐藏状态。`[A]` `[D]`

</details>

<details class="ch04-note">
<summary>本章阅读路线与证据分级</summary>

- **模型原理**见图 8 和第 3.1 节。第 4.1 节把一次查表拆成张量运算，第 4.2 节核算两张表的参数量。图 9 和第 3.2 节解释 mHC 如何接收 Engram 的输出。
- **推理路径**从 [01 模型架构](./01_DeepSeek模型架构.md) 进入本章，再看 [07 DeepGEMM](./07_DeepGEMM源码.md)、[08 DeepEP](./08_DeepEP源码.md) 和 [09 TileKernels](./09_TileLang与TileKernels.md)。128K 请求中的 `S4` 对应 Engram 预取（`C3`），`S15` 对应残差流融合（`C5`）。
- **证据标记**沿用本章约定。`[A]` 对应锁定版本的源码、配置及可复现的索引，`[B]` 对应 [V4.1-Flash 技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf)（§2.4.2、§2.5、§3.1.3），`[C]` 对应原论文、官方 Demo 或文档，`[D]` 表示推导或教学算例，`[U]` 表示公开材料尚未证实。

</details>

### 1.1 Engram 与 mHC 参数速查卡

DeepSeek-V4.1-Flash 的技术报告把模型规模记为 552B 主干加 196B Engram。两个 Engram 模块位于从 0 编号的 L1 和 L14，报告给出的选层理由是均衡训练流水线各阶段的内存占用。**每个文本位置在每个模块只读 24 行**，表可以很大，单次读取量仍然固定。`[B]`（§2.1，第 7 页，§2.4.2，第 13 页）

| 维度 | Engram 条件记忆 | Single-Pass mHC / Mega-mHC |
| --- | --- | --- |
| **核心规模** | 2 层（Layer `1, 14`）× 3 阶 `{2,3,4}`-gram × `8` heads = **48 个独立区间**；总参数 **196.93B**（表 `196.61B` + 投影 `0.31B`）`[A]` `[D]` | `hc_mult = 4`、`hidden = 5120`、`mix_hc = 24`、`sinkhorn_iters = 20`、`hc_eps = 1e-6` `[A]` |
| **存储与流量** | FP8 权重 **`183.11 GiB`**（默认 **CPU Host DRAM**）+ UE8M0 SF **`5.72 GiB`**（占 `3.125%`，**GPU HBM** LSA 全聚集）`[A]` `[D]` | 单 token 残差 `X_l`: `40 KiB`（BF16）；子层边界激活访存 **`20d → 10d`**（`200 KiB → 100 KiB/token`）`[B]` `[D]` |
| **关键开关 / 环境变量** | `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE`（**Ascend 强制为 True**）、`DEEPINFER_ENGRAM_PAD_TOKEN=2`、`NCCL_GIN_TYPE=3`（GDAKI）、`NCCL_GIN_GDAKI_MAX_QP_RD_ATOMIC=8`、`NCCL_WIN_STRIDE`、`EP_NUM_MAX_LOCAL_RANKS=16` `[A]` | `use_mega_mhc` 门控：`hc_mult == 4` ∧ `fn.shape[1] % 4096 == 0` ∧ `hc_post_intervention is None`（**L0、L1、L14 的注意力入口绕过**）；Split-K 默认 `16` `[A]` |
| **主瓶颈象限** | **RDMA 随机小包 IOPS / 延迟隐藏**：单行仅 `256 B`，以 `nic_read_mpps`（`45` / `90 Mpps`）为核心；可通过提前预取、聚合门铃降低等待开销 `[A]` `[D]` | **SMEM / 寄存器预算 + 小 Batch 并行度**：SM100 6-WG 占用寄存器 **`480/480`**（`61,440 ≤ 64,512`）、数据 SMEM **`221.0 KiB`**；Decode 靠 16 路 Split-K 铺满 SM `[A]` `[D]` |
| **Top-3 源码永久链接** | 1. [DeepEP `engram_fetch.cuh`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L54-L255)<br/>2. [DeepInfer `v4_modules/engram.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram.py#L1-L253) | 3. [DeepGEMM `sm100_mega_mhc_inference.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L29-L180)<br/>（调度入口：[DeepInfer `v4_modules/hc.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L50-L357)） |

---

## 2. Engram 在哪一步改写残差流？

### 图 8 · 查表、门控与异步预取

Engram 有两路输入，汇合在门控这一步。**一路是当前位置结尾的短语，另一路是主干已经算出的上下文表示。** 只有第一路能在主干开始计算前确定。图中按一个文本位置、一个 Engram 模块计数。`[A]`

```mermaid
%% arch: ch04-engram-async
flowchart TB
    ID["当前 token 和之前最多 3 个 token"] --> N["压缩 ID 后取 2、3、4-gram"]
    N --> R["每阶取 8 行<br/>拼成 6,144 维向量"]
    R --> W["wkv 投影"]
    W --> K["每条流各有一个键 Kᵢ"]
    W --> V["四条流共享一个值 V"]
    X["上文形成的四条残差流 hᵢ"] --> G["逐流比较 hᵢ 和 Kᵢ<br/>得到门值 gᵢ"]
    K --> G
    G --> A["更新 hᵢ + gᵢ × V"]
    V --> A
    X --> A
    A --> M["mHC 混合后送入本层注意力"]
    classDef read fill:#3b82f61a,stroke:#3b82f6
    classDef context fill:#d299221a,stroke:#d29922
    classDef write fill:#10b9811a,stroke:#10b981
    class ID,N,R,W,K,V read
    class X,G context
    class A,M write
```

**为什么能提前取数，却要等到这一层才写入？**

- **进入 L0 之前。** 给定当前这批 token 和最近的历史，两个模块各自的行号都已确定。DeepInfer [一次发起两层的预取](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L204-L246)。每个文本位置每层只取 `24 × 256 B = 6 KiB` 的 FP8 权重，另读 `24 × 8 B = 192 B` 的缩放因子。生成时只能预取已经知道 ID 的位置。`[A]` `[D]`
- **到达 L1 或 L14 的注意力入口。** [embed_hook() 等待对应数据就绪](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram.py#L142-L166)，随后做投影，用刚算完的残差流求门值并写回。L1 可借用 L0 的计算时间，L14 可借用 L0 至 L13 的计算时间。数据若仍未到达，这里就会等待。`[A]` `[D]`
- **交回 mHC。** [参考实现先改写四条流，再调用当前层](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1252-L1270)。DeepInfer 把这一步放在上一子层的 `hc_post` 与本层的 `hc_pre` 之间，所以这两个注意力入口要拆开执行图 9 中的融合操作。`[A]`

<details class="ch04-note">
<summary>两个边界情况 · 句首不够四个 token，或中间夹了一张图</summary>

假设输入是 `甲 | 图像 | 乙 | 丙`。在「丙」处，二元组是 `乙 | 丙`，三元组和四元组分别是 `PAD | 乙 | 丙`、`PAD | PAD | 乙 | 丙`。向左遇到图片或句首，保留已经读到的文本，更早的位置补 PAD。正常的 Prefill / Decode 分界会保留历史，不会自动补 PAD。`[A]`

如果**当前位置本身是图像**，HF 参考路径使用补齐后的索引并用 `token_mask` 把四个门置零。DeepInfer 的 [CUDA 哈希核](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_hash_cuda.py#L42-L71) 对图像位置输出 `-1`，使 [DeepEP 跳过相应权重请求](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L133-L155)。两条路径都让图像位置的残差原样通过 Engram。`[A]`

</details>

---

### 图 9：mHC / Single-Pass mHC 与 Mega-mHC 数据流对比图

```mermaid
%% arch: ch04-mhc-singlepass
flowchart TB
    subgraph V4["传统 mHC（V4）· 3+1 核 · HBM 往返 20d = 200 KiB/tok"]
        direction LR
        A1["K1 Post<br/>写 Xₗ 落盘 (9d)"] --> WALL["⛔ RAW 依赖墙<br/>等 Xₗ 写完"]:::key --> A2["K2 Coeff+Sinkhorn<br/>二次读 Xₗ (4d)"] --> A3["K3 Pre+RMSNorm<br/>三次读 Xₗ (7d)"]
    end

    subgraph SP["Single-Pass Mega-mHC（V4.1）· 1 融合核 · 10d = 100 KiB/tok（物理下界）"]
        direction LR
        B0["HBM 仅读 1 趟<br/>Xₗ₋₁(4d)+Yₗ₋₁(1d)"]:::mem --> B1["Split-K=16 寄存器内<br/>Post + Aₗ₋₁·Xₗ + H(Xₗ)"]:::kernel --> B2["WG4 Sinkhorn 20 轮<br/>∥ WG5 RMSNorm"]:::kernel --> B3["HBM 仅写 1 趟<br/>Xₗ(4d)+x_in(1d)"]:::mem
    end

    V4 -->|"Pre 移位一格改用 Aₗ₋₁，解除 RAW（77/80 子层启用）"| SP

    classDef kernel fill:#a855f722,stroke:#a855f7
    classDef mem fill:#10b98122,stroke:#10b981
    classDef key fill:#ef444422,stroke:#ef4444,stroke-width:2px
```

**图 9 核心解读**：

1. **「系数移位一格」打破串行数据依赖**：
   传统 mHC（Eq. 2）必须先算出 $X_l$，再沿全维度 $n d$ 做归约得到 $A_l$，最后才能回头**第二次读取 $X_l$** 计算 $\hat{X}_l = A_l X_l$ `[B]`（Sec 2.4.1, pp.12–13）。Single-Pass mHC 将输入混合系数向后移位一个子层，使用上一子层已经算好的 $A_{l-1}$ 来混合当前 $X_l$（即 $\hat{X}_l = A_{l-1} X_l$，在 `DeepInfer` 中由 `hc_shifted=True` 控制 `[A]`）。如此一来，每个沿隐藏维切分的 Tile 一旦完成残差更新 $X_l$，就能**立刻**同时用于（a）计算当前子层输入 $\hat{X}_l$；（b）累加预测下一子层系数所需的投影部分和与平方和，全程只读一次 $X_{l-1}$、只写一次 $X_l$。
2. **非融合与融合的边界**：
   - 在 **Layer 0 的 Attention 之前**：不存在前驱子层的 `post/comb` 数据，HF 与 DeepInfer 均使用 one-hot `[1, 0, 0, 0]` 作为初始 `pre_mix`（DeepInfer 直接取 `next_residual[:, 0, :]` `[A]`），不走 `mega_mhc`。
   - 在 **Layer 1 与 Layer 14 的 Attention 之前**：Engram 需要作为 `hc_post_intervention` 插入 `hc_post` 与 `hc_pre` 之间，由于 `mega_mhc` 融合核内部无法插入外部钩子，这两层会显式回退至拆分路径 `[A]`。
   - **其余所有子层**（77/80 个子层入口，以及 DSpark 阶段 `[D]`）在 SM100/Ascend 且满足 `hc_mult=4` 与 `hidden % 1024 == 0` 时，均可走单个 `deep_gemm.mega_mhc` 融合核！

```widget:engram-mhc
```

---

## 3. 原理解释

### 3.1 短语如何共享参数？

#### （1）同样是「查」，和词嵌入、注意力、MoE 有什么区别？

假设上文说「我们把新产品起名叫青松」，后文问「产品叫什么」。Engram 可以提供「青松」附近常见搭配的特征。要知道**这一次**作者给产品取了什么名字，模型还需要利用本次输入中「起名」与「青松」的关系。四种机制在这里各做一件事。`[A]` `[D]`

| 机制 | 如何选择 | 得到什么 |
| --- | --- | --- |
| 输入词嵌入 | 当前一个原始 token ID | 一份基础向量。同一个 token 在不同句子中从同一行起步 |
| Engram | 当前 token 和左侧最多 3 个 token 的压缩 ID 决定行号，隐藏状态决定门值 | 从训练好的参数表取出局部组合特征，按门值加到残差流 |
| 因果自注意力 | 当前查询与可见位置的键计算相关性 | 从这次请求的上下文中组合信息。KV Cache 保存已计算的键和值 |
| MoE | 路由器根据隐藏状态选专家 | 让选中的专家网络对当前状态做变换。主干另有一个共享专家 |

**训练时，地址固定，内容可学。** 假设某个二元组在两个样本里都选中第 $r$ 行。反向传播时，两个样本对这行的梯度会相加，优化器据此更新参数。下一次遇到它，就能直接读到更新后的特征。哈希函数只负责选行，训练还会学习怎样把这些行组合成键和值，以及怎样用当前状态调节它们。一次查表无需搜索相似词，也无需从训练语料中找原句。`[A]` `[B]` `[D]`

**为什么能把表做大？** 对每个文本位置，固定查 $3 \times 8$ 行。如果只增加每个区间的容量，读取次数保持不变。论文中的 $O(1)$ 指固定阶数和头数时，单个位置的寻址开销不随序列长度增长。处理 $T$ 个位置仍需 $24T$ 次逻辑行读取（每层），还要付出投影、门控和数据传输的开销。`[C]` `[D]`

#### （2）压缩的是 ID 空间，序列长度保持不变

模型主干仍使用原始的 129,280 个 token ID。Engram 另建一份按原始 ID 查找的映射 $c$。多个原始 ID 可以指向同一个压缩 ID。例如分词器把 `The` 和 `THE` 分别编码为 `671` 和 `20852`，两者都映射到 `237`。当其余位置也相同时，两个写法可以共享训练信号。逐 token 映射保留位置，**分词边界不同的两串文本仍可能查到不同的行**。`[A]` `[D]`

[压缩映射的实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L17-L61) 逐个解码，再做 Unicode 规范化、去重音、小写化和空白整理。半个 UTF-8 字符会回退到原始 token 字符串，单空格会临时用哨兵保护。最后得到 99,092 个 ID。这个大小还决定哈希乘子的取值范围，所以加载时要核对 `engram_compressed_vocab_size`。`[A]`

#### （3）为什么一个短语要读 8 行？

给每个四元组分配一行需要 $99092^4 \approx 9.6 \times 10^{19}$ 行。V4.1-Flash 把每种长度的组合映射到 8 个区间，每个区间约 1,600 万行。**同一层、同一阶先算一次混合值，再用 8 个不同的素数分别取余。** 每个余数加上所属区间的起点，才是这一层表中的行号。8 个头全部读取，按固定顺序拼接。`[A]`

用两个小整数看一次碰撞。假设两个片段的混合值是 12 和 17。第一个头有 5 行，两者取余都是 2，共用一行。第二个头有 7 行，余数分别为 5 和 3，加上起点 5，得到第 10 行和第 8 行。这样即便第一个头相同，拼起来的特征仍有机会区分两个片段。`[D]`

多个头共享同一混合值。若两个片段在取余前就已经得到相同的值，同阶的 8 个头都会相同。**门控只看当前流和查表特征的匹配程度**，它拿不到碰撞标签，无法保证把冲突的内容都滤掉。精确算式见第 4.1 节。`[A]` `[D]`

#### （4）V4.1-Flash 相比原版 Engram Demo 的两大演进
报告明确指出两项关键修改 `[B]`（Sec 2.4.2, p.13）：
1. **移除 ShortConv 短因果卷积**：原版 `engram_demo_v1.py` 中有 `ShortConv(kernel_size=4, dilation=max_ngram_size)` `[C]`，但在 V4.1-Flash 中因收益不足以抵消推理栈复杂度，已完全移除 `[A]` `[B]`。
2. **训练期 Sinkhorn 平衡优化器替代 Adam**：为 196B 嵌入表维护 Adam 的二阶矩 $v_t$ 会带来灾难性的显存开销 `[B]`（Sec 2.5, p.15）。V4.1-Flash 改为类似 Muon 的 **Nesterov 动量 + Sinkhorn 平衡**（`K=11` 步，仅存动量缓冲 $M_t$），并配合 `TileKernels` 的 `engram_sinkhorn_cuda.py` 将行归一化与列统计部分和累加融合在单核内 `[A]` `[B]`。此外，在推理侧将原版分开的 `key_projs`（4 个）+ `value_proj`（1 个）合并为单一矩阵 `wkv`，并预先将 `q_weight * k_weight` 融合成 `weight_fused` `[A]`。

#### （5）CPU Host Memory vs GPU HBM vs RDMA 与 Engram 并行
- **训练期**：按行分片至独立的 `engram_parallel_group`（EP/Engram Parallel），优化器状态在表分片副本间继续切分；由于查表索引只依赖 token，Pipeline 阶段启动前即可为整批 microbatch 异步预取，多模态下与 ViT 前向/反向重叠；**RL Rollout 期间为缓解宿主机内存碎片与 OOM，表驻留 GPU 显存** `[B]`（Sec 3.1.3, p.18）。
- **推理期（`DeepInfer` + `DeepEP`）**：
  - `engram_parallel_size` 为独立并行组配置（`config.py:166-191`，默认等于 `MP * DP`），`world_size % engram_parallel_size == 0` `[A]`。
  - 按行均匀切分前，先将表行数按 `math.lcm(256, engram_parallel_size)` 对齐填充（`engram_parameters.py:27`）`[A]`。
  - **混合共享内存模式（Hybrid Mode）**：`DeepEP` 默认将 FP8 表放在 **CPU Host DRAM** 并通过 `create_shared_handle(pid, fd)` 同机共享 + 注册给 **NCCL GIN (`NCCL_GIN_TYPE=3`, GDAKI backend)**，使 GPU 能够直接绕过 CPU 调度发起单边 RDMA GET `[A]`。
  - 若环境变量 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE` 开启，则回退为 GPU 显存存储 `[A]`。

---

### 3.2 mHC / Single-Pass mHC 与 Mega-mHC

#### （1）Hyper-Connections（HC）与流形约束（mHC）
标准 Transformer 的残差连接是单流恒等相加 $x_{l+1} = x_l + \mathcal{F}_l(\text{Norm}(x_l))$。mHC `[B]`（Sec 2.4.1, p.12）将残差流扩展为 $n=4$ 条并行通道 $X_l \in \mathbb{R}^{n \times d}$，并在每个子层前后用**token 级动态预测的系数** $(A_l, B_l, C_l) = \mathcal{H}(X_l)$ 进行混合：
- $A_l \in \mathbb{R}^{1 \times n}$（`pre_mix`）：将 $n$ 条流加权汇聚为 1 条子层输入；约束 $A_l = \sigma(\cdot) + \varepsilon_{\text{pre}} > 0$；
- $C_l \in \mathbb{R}^{n \times 1}$（`post_mix`）：将子层输出广播写回 $n$ 条流；约束 $C_l = 2\sigma(\cdot) \in (0, 2)$；
- $B_l \in \mathbb{R}^{n \times n}$（`comb_res_mix`）：控制 $n$ 条残差流彼此之间的跨流混合。

若 $B_l$ 无约束，深层（40 层 × 2 子层 = 80 次连乘 $\prod B_l$）极易产生信号爆炸或梯度消失 `[D]`。mHC 通过 **Sinkhorn-Knopp 算法** 将 $B_l$ 投影到 **Birkhoff 多面体（双随机矩阵流形）** 上：理想投影中所有元素非负，且每行、每列元素之和均为 1 `[A]` `[D]`。

#### （2）双随机矩阵（Doubly Stochastic Matrix）的保范与稳定性
双随机矩阵具有三条核心数学性质 `[D]`：
1. **谱范数上界为 1**：由 Perron-Frobenius / Birkhoff-von Neumann 定理，双随机矩阵是置换矩阵的凸组合，故 $\|B_l\|_2 \le 1$，任意深度连乘 $\left\|\prod_l B_l\right\|_2 \le 1$，**从根本上杜绝残差主干的指数发散**。
2. **封闭性**：两个双随机矩阵的乘积仍是双随机矩阵，跨层混合的组合依然保持在稳定流形内。
3. **非负凸组合与均值守恒**：每条输出流是输入流的凸组合，各流的向量均值保持不变。平方范数之和可以减小，例如两条方向相反的流被平均时会相互抵消。

#### （3）为何从 mHC 升级为 Single-Pass mHC，以及为何必须写 Mega-mHC
观察 V4 原始更新式与 V4.1-Flash 移位更新式：
- 传统 mHC：先做 `post` 算出 $X_l$（写 HBM）→ 再做 `H(X_l)` 投影并沿 $nd$ 归约求 RMS 与 $A_l$（读 $X_l$ 第 1 次）→ 再做 `pre` 求 $A_l X_l$（读 $X_l$ 第 2 次）+ `RMSNorm`。总激活访存量为 **$(4n+4)d = 20d$**（含 Pre-Norm）`[B]`（Sec 2.4.1, p.12）。
- 即使把 `post` 与 `H(X_l)` 的投影融合进第一趟（利用**归一化权重离线折叠进 `fn`、RMS 除法延后到投影之后**的技巧），仍需等全维度归约完才能拿到 $A_l$，所以 `pre` 依然要再读一次 $X_l$，访存量为 **$(3n+2)d = 14d$** `[B]`（pp.12–13）。
- **Single-Pass mHC** 将 `pre` 系数移位一格使用 $A_{l-1}$ 后，依赖彻底解除，单个融合核 **Mega-mHC** 只需遍历一次隐藏维度 $d$，即可同时完成 `post`、`pre`、`H(X_l)` 投影累加、Sinkhorn、`RMSNorm` 与可选的 **FP8 量化 + UE8M0 SF 打包**，访存量降至理论下界 **$(2n+2)d = 10d$**，**相较原始实现精准减半** `[B]`（p.13）！

---

## 4. 数学公式与张量维度演进

### 4.1 Engram 前向公式与张量演进

设 batch 内 token 总数为 $T$（prefill 为 $B \cdot L$，decode 为活跃 token 数），`hc_mult` $= n = 4$，`hidden_size` $= d = 5120$，`max_ngram_size` $= M = 4$，`n_heads` $= H_e = 8$，`head_dim` $= d_e = 256$，每层哈希列数 $C = (M-1) \cdot H_e = 24$。

#### Step 1：词表压缩与滑窗 N-gram 哈希
对于第 $\ell \in \{1, 14\}$ 个 Engram 层、位置 $t$ 的压缩 token 序列 $(x_t, x_{t-1}, x_{t-2}, x_{t-3})$（越界或遇图像哨兵 `-1` 后均截断填充为 `pad_id` $= c(\text{token } 2)$）：

$$
h^{(\ell, k)}_t = \bigoplus_{r=0}^{k-1} \left(x_{t-r} \cdot m^{(\ell)}_r\right), \quad k \in \{2, 3, 4\}
$$

$$
\text{idx}^{(\ell, k, j)}_t = \left(h^{(\ell, k)}_t \bmod p^{(\ell, k, j)}\right) + \text{offset}^{(\ell, k, j)}, \quad j \in \{0, \dots, 7\}
$$

- 注意：TileKernels 使用 `uint64` 乘法与 `__umul64hi` 快速取模 `[A]`。在 `HF` 中 `rolling` 沿 `i = 1..3` 递增 XOR，每步产出对应 $(i+1)$-gram 的哈希值 `[A]`。
- **维度演进**：`input_ids [B, L]` $\to$ `compressed [B, L]` $\to$ `tokens [B, L, 4]` $\to$ `hash_ids [B, L, 2, 24]`（`DeepInfer` 布局为 `[2, T, 24]` `int32`）。

**算出头两行。** 取开头原句「谈到水果，我首先想到的是苹果」，看 L1 的 2-gram。按文本顺序，`首先 | 想到 | 的是 | 苹果` 的原始 ID 是 `7346, 7608, 3115, 19416`，压缩后是 `6111, 6320, 2644, 15453`。代码从当前位置往左读，先处理「苹果」，再处理「的是」。`[A]`

```python
# L1 的前两个位置乘子。^ 是按位异或，% 是取余。
mix = (15453 * 76632096046245) ^ (2644 * 4839876093313)
row_0 = mix % 16000057               # 15,635,797
row_1 = 16000057 + (mix % 16000079)  # 28,568,177
```

第 0 号头的区间从 0 开始，第 1 号头的区间从第 `16,000,057` 行起算。继续把「想到」对应的乘积异或进 `mix`，就得到 3-gram 的混合值，再加入「首先」就得到 4-gram 的混合值。各层从自己的第 0 行算偏移。L14 有独立的乘子、素数和表权重，不能直接沿用 L1 的行号。`[A]`

[乘子生成](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L64-L83) 使用 `10007 × layer_id` 作种子，每层按回看距离生成 4 个奇数，限制乘积不超出 int64 范围。[区间分配](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L103-L126) 从 16,000,000 起依次取未使用过的素数。第 4.2 节列出全部 48 个区间的长度。`[A]`

#### Step 2：分片查表与 FP8 反量化 / 投影

每个头读一行参数。下式用 $T^{(\ell)}$ 表示该层的嵌入表。每 32 个 FP8 元素共用一个缩放因子，反量化后按阶数、头号拼接。这里没有对 24 行做 softmax 或加权平均。

$$
E^{(\ell)} = \text{Concat}_{k, j}\left(\text{DeqFP8}\left(T^{(\ell)}[\text{idx}^{(\ell, k, j)}]\right)\right) \in \mathbb{R}^{T \times (24 \times 256)} = \mathbb{R}^{T \times 6144}
$$

$$
[K^{(\ell)},\; V^{(\ell)}] = E^{(\ell)} W_{\text{kv}}^{(\ell)\top}, \quad W_{\text{kv}}^{(\ell)} \in \mathbb{R}^{(n+1)d \times C d_e} = \mathbb{R}^{25600 \times 6144}
$$

其中 $K^{(\ell)} \in \mathbb{R}^{T \times 4 \times 5120}$（每个残差流独立 key），$V^{(\ell)} \in \mathbb{R}^{T \times 5120}$（4 条流共享 value）`[A]`。

#### Step 3：逐流 RMS 归一化点积门控与 `copysign(sqrt)` 映射
令权重乘积 $w_{i, j} = q_{i, j} \cdot k_{i, j}$（训练期分别存储 `q_weight` / `k_weight`，推理期离线融合成 `weight_fused` `[A]`）：

$$
r^x_{t,i} = \left(\frac{1}{d}\sum_{j=0}^{d-1} h_{t,i,j}^2 + \varepsilon\right)^{-1/2}, \quad
r^k_{t,i} = \left(\frac{1}{d}\sum_{j=0}^{d-1} K_{t,i,j}^2 + \varepsilon\right)^{-1/2}
$$

$$
s_{t,i} = \frac{1}{\sqrt{d}} \left(\sum_{j=0}^{d-1} h_{t,i,j} \cdot w_{i,j} \cdot K_{t,i,j}\right) \cdot r^x_{t,i} \cdot r^k_{t,i}
$$

$$
g_{t,i} = \sigma\left(\operatorname{copysign}\left(\sqrt{\max(|s_{t,i}|,10^{-6})},\;s_{t,i}\right)\right) \cdot \mathbf{1}_{\text{text}(t)}
$$

$$
h'_{t,i} = h_{t,i} + g_{t,i} \cdot V_t
$$

- **注意归一化范围**：`rstd` 是**按 `(token, hc_copy)` 沿 `dim=5120` 独立归一化**，不是跨 4 条流联合归一化（源码注释明确强调 `"NOT jointly over the copies"` `[A]`）。
- **从分数到门值。** 先对分数的绝对值取平方根，再用 `copysign` 恢复原来的正负号，最后交给 sigmoid。较大的分数会被压缩。`clamp_min(1e-6)` 给开方设下限，所以 $s=+0$ 时得到 $\sigma(0.001)\approx 0.50025$。图像掩码在最后把门值置零。$\varepsilon$ 则用在上面的 RMS 归一化中，两处用途不同。`[A]` `[D]`
- **四个门各自生效。** 假设四条流算出的分数是 $[4,1,-1,-4]$，开方后是 $[2,1,-1,-2]$，门值约为 $[0.881,0.731,0.269,0.119]$。若共享值 $V$ 的某个分量是 2，这个分量在四条流上分别增加约 $1.762,1.462,0.538,0.238$。四个门无需加起来等于 1。这是算例，未使用模型权重。`[D]`
- **维度演进**：`h [T, 4, 5120]`，`K [T, 4, 5120]`，`V [T, 5120]` $\to$ `dot/gate [T, 4]` $\to$ `out [T, 4, 5120]`。

#### 训练补充 · 表中的参数如何更新

推理前向在上一步结束。训练时，表中命中的行接收来自损失函数的梯度。这里的 Sinkhorn 平衡作用于**参数更新矩阵**，第 4.3 节的 mHC Sinkhorn 则作用于**四条残差流的混合矩阵**，推理时仍要执行后者。

对大矩阵 $W_t \in \mathbb{R}^{m \times n}$ 与 Nesterov 动量更新 $\hat{G}_t$，通过 $K$（奇数，报告配置 $K=11$, $\tau=10^{-3}$, $\varepsilon=10^{-20}$, $\gamma=0.18$，Engram 学习率放大 $5\times$ `[B]` Sec 2.5, p.15; Sec 4.2.2, p.22）步交替行列归一化寻找对角缩放阵 $D_r, D_c$：

$$
\Delta_t = \sqrt{n}\, U^{(K)} = \sqrt{n}\, D_r \hat{G}_t D_c, \quad \frac{1}{n}\sum_{j=1}^n (\Delta_t)_{ij}^2 \approx 1, \quad \frac{1}{m}\sum_{i=1}^m (\Delta_t)_{ij}^2 \approx 1
$$

其中行范数 $\rho_i \le \tau \bar{\rho}$ 的极小/未命中行会被置零掩码 `[B]`（Algorithm 1, pp.15–16）。

---

### 4.2 Engram 精确参数量与 48 个素数验算（Python 实测复现）

使用 HF `config.json` 真实参数（`engram_layer_ids=[1, 14]`, `engram_max_ngram_size=4`, `engram_vocab_size=16000000`, `engram_n_heads=8`, `engram_head_dim=256`, `hidden_size=5120`, `hc_mult=4`），按 `find_next_prime` 规则逐个生成全局不重复素数，结果**与 `config.json` 零误差完全一致** `[A]` `[D]`：

| Engram 层 | N-gram 阶数 | 8 个素数桶大小（全局递增不重复） | 阶数行数小计 |
| --- | --- | --- | --- |
| **Layer 1** | 2-gram | `16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183` | `128,000,880` |
| **Layer 1** | 3-gram | `16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321` | `128,002,054` |
| **Layer 1** | 4-gram | `16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463` | `128,003,234` |
| **Layer 1 合计** | `{2,3,4}` | 24 个素数 | **`384,006,168`**（✓ 匹配 `config.json`） |
| **Layer 14** | 2-gram | `16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627` | `128,004,290` |
| **Layer 14** | 3-gram | `16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769` | `128,005,694` |
| **Layer 14** | 4-gram | `16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889` | `128,006,698` |
| **Layer 14 合计** | `{2,3,4}` | 24 个素数 | **`384,016,682`**（✓ 匹配 `config.json`） |

**精确参数与显存/内存容量验算** `[D]`：

- 总嵌入行数：$384,006,168 + 384,016,682 = \mathbf{768,022,850}$ 行
- 嵌入表参数量：$768,022,850 \times 256 = \mathbf{196,613,849,600}$（**196.61B**）
- 单层 `wkv` 投影参数：$6144 \times (5 \times 5120) = 157,286,400$
- 单层 `q_weight + k_weight`：$2 \times 4 \times 5120 = 40,960$
- 两层非嵌入参数合计：$2 \times (157,286,400 + 40,960) = \mathbf{314,654,720}$（**0.31B**）
- **Engram 总参数量**：$196,613,849,600 + 314,654,720 = \mathbf{196,928,504,320}$（约 **196.93B**，含投影和门控权重。报告按 **196B** 概述规模 `[B]`）
- **存储字节数（FP8 E4M3 + UE8M0 SF, `block_size=32`）**：
  - FP8 权重（1 B/elem）：$196,613,849,600\text{ B} = \mathbf{183.11\text{ GiB}}$（196.61 GB）——存放在 **CPU DRAM**（默认）。
  - UE8M0 SF（每行 $256 / 32 = 8\text{ B}$）：$768,022,850 \times 8 = 6,144,182,800\text{ B} = \mathbf{5.72\text{ GiB}}$（6.14 GB，仅为权重的 **3.125%**）——全量 All-Gather 驻留在 **GPU HBM**（NVLink/LSA 域内）`[A]` `[D]`。
  - 两层嵌入表连同缩放因子共 `202,758,032,400 B`，约 **188.83 GiB**。

> **为什么是 "16M × 24 × 256 × 2 ≈ 196.6B"？**
> 因为 $(16 \times 10^6) \times (3 \times 8) \times 256 \times 2 = 196,608,000,000$，多出的 $5.85\text{M}$ 参数正是 48 个质数大于 `16,000,000` 的素数偏移量（总多出 $22,850 \times 256 = 5,849,600$ 参数）！

---

### 4.3 mHC / Single-Pass mHC 公式与张量维度演进

设 `hc_mult` $= n = 4$，`hidden_size` $= d = 5120$，`mix_hc` $= (2+n)n = 24$，`hc_dim` $= n d = 20480$，Sinkhorn 迭代数 $K = 20$，$\varepsilon = 10^{-6}$ `[A]`。

#### （1）系数预测 $\mathcal{H}(X_l)$
先将 $X_l \in \mathbb{R}^{T \times 4 \times 5120}$ 展平为 $\tilde{X}_l \in \mathbb{R}^{T \times 20480}$（FP32 归约）：

$$
r_t = \left(\frac{1}{n d} \sum_{j=0}^{nd-1} \tilde{X}_{t, j}^2 + \varepsilon_{\text{norm}}\right)^{-1/2}, \quad
z_t = \left(\tilde{X}_t W_{\text{fn}}^\top\right) \cdot r_t \in \mathbb{R}^{24}
$$

其中 $W_{\text{fn}} \in \mathbb{R}^{24 \times 20480}$（**RMSNorm 权重已离线折叠进 $W_{\text{fn}}$** `[A]` `[B]`）。随后拆分并加上缩放 `hc_scale [3]` 与偏置 `hc_base [24]`：

$$
A_l = \sigma\!\left(z_{[0:4]} \cdot s_0 + b_{[0:4]}\right) + \varepsilon_{\text{hc}} \in \mathbb{R}^{T \times 4}
$$

$$
C_l = 2 \cdot \sigma\!\left(z_{[4:8]} \cdot s_1 + b_{[4:8]}\right) \in \mathbb{R}^{T \times 4}
$$

$$
\tilde{B}_l = \text{reshape}\!\left(z_{[8:24]} \cdot s_2 + b_{[8:24]},\; (4, 4)\right) \in \mathbb{R}^{T \times 4 \times 4}
$$

#### （2）Sinkhorn-Knopp 双随机投影（$K = 20$ 步）
注意真实 kernel（`hc_split_sinkhorn_kernel`、`pre_big_fuse_cuda`、`sinkhorn_cuda`、`sm100_mega_mhc_forward.cuh`）**首步带 `softmax` 与 `+ eps` 细节** `[A]`：

$$
M^{(0)} = \text{row\_softmax}(\tilde{B}_l) + \varepsilon, \quad
M^{(1)} = M^{(0)} \oslash \left(\mathbf{1} (M^{(0)\top} \mathbf{1})^\top + \varepsilon\right)
$$

$$
\text{For } k = 1, \dots, K-1:\quad
\begin{cases}
M' = M^{(k)} \oslash \left((M^{(k)} \mathbf{1})\mathbf{1}^\top + \varepsilon\right) & \text{（行归一化）}\\
M^{(k+1)} = M' \oslash \left(\mathbf{1}(M'^\top \mathbf{1})^\top + \varepsilon\right) & \text{（列归一化）}
\end{cases}
$$

最终 $B_l = M^{(K)}$ `[A]`。

#### （3）Single-Pass mHC 状态转移
$$
\begin{aligned}
\text{Post（合并上一子层输出）}: &\quad X_l = B_{l-1} X_{l-1} + C_{l-1} Y_{l-1} \in \mathbb{R}^{T \times 4 \times 5120} \\
\text{Pre（使用移位系数 } A_{l-2}\text{）}: &\quad \hat{X}_l = \sum_{i=0}^{3} A_{l-2,\, i}\, X_{l,\, i} \in \mathbb{R}^{T \times 5120} \\
\text{Mix（预测本子层输出系数）}: &\quad (A_l, B_l, C_l) = \mathcal{H}(X_l) \\
\text{Norm（+ 可选 FP8 量化）}: &\quad \bar{X}_l = \text{RMSNorm}(\hat{X}_l) \in \mathbb{R}^{T \times 5120}
\end{aligned}
$$

> **首尾边界**：进入 Layer 0 Attention 前，$A_{-1} = [1, 0, 0, 0]$（one-hot 取流 0，`model.py:1162-1166` / `hc.py:213-215`）；离开最后一层 FFN 后，执行 `layer.hc_pre(h, pre_mix)` 折叠回单流 `[T, 5120]` 再送入 `norm -> lm_head`（`model.py:1271-1272` / `deepseek.py:257-258`）`[A]`。

---

## 5. 真实源码定位

### 5.1 Engram 真实源码索引

| 层级 | 文件与行号 | 证据 | 永久链接（Commit SHA 锁定） | 核心职责 |
| --- | --- | :---: | --- | --- |
| 模型配置 | `config.json#L131-L144` | `[A]` | [HF config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L131-L144) | 声明 8 项 `engram_*` 超参 |
| HF 哈希与布局 | `inference/engram.py#L1-L184` | `[A]` | [HF inference/engram.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L1-L184) | 压缩词表、素数分桶、`NgramHashState` |
| HF 模块 | `inference/model.py#L296-L366` | `[A]` | [HF inference/model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L296-L366) | `ParallelEngramEmbedding`（FP8 分片）+ `Engram` 门控 |
| 官方 Demo | `engram_demo_v1.py#L1-L422` | `[C]` | [Engram engram_demo_v1.py](https://github.com/deepseek-ai/Engram/blob/fb7f84a21f91223715394a33a1dc24bbfb7f788e/engram_demo_v1.py#L1-L422) | 含 `ShortConv` 的原版教学实现 |
| TileLang Hash | `tile_kernels/engram/engram_hash_cuda.py#L10-L75` | `[A]` | [TileKernels engram_hash_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_hash_cuda.py#L10-L75) | `__umul64hi` 快速取模哈希核 |
| TileLang Gate | `tile_kernels/engram/engram_gate_fwd_cuda.py#L15-L214` | `[A]` | [TileKernels engram_gate_fwd_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_gate_fwd_cuda.py#L15-L214) | 融合归一化点积门控（支持 inplace 与图像掩码） |
| TileLang Weight | `tile_kernels/engram/engram_fused_weight_cuda.py#L11-L45` | `[A]` | [TileKernels engram_fused_weight_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_fused_weight_cuda.py#L11-L45) | 离线融合 `weight_hidden * weight_embed` |
| TileLang Sinkhorn | `tile_kernels/engram/engram_sinkhorn_cuda.py#L21-L180` | `[A]` | [TileKernels engram_sinkhorn_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_cuda.py#L21-L180) | 训练期 Sinkhorn 行归一化 + 列统计部分和融合核 |
| DeepEP RDMA 封装 | `deep_ep/buffers/engram.py#L31-L173` | `[A]` | [DeepEP buffers/engram.py](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/engram.py#L31-L173) | `EngramBuffer`、NCCL GIN GDAKI、共享内存句柄 |
| DeepEP Fetch 核 | `deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L54-L255` | `[A]` | [DeepEP engram_fetch.cuh](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L54-L255) | Warp 专职化 RDMA GET + LSA 直读 SF |
| DeepEP Wait 核 | `deep_ep/include/deep_ep/impls/engram/engram_fetch_wait.cuh#L11-L28` | `[A]` | [DeepEP engram_fetch_wait.cuh](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch_wait.cuh#L11-L28) | `gin.wait(last_gin_req)` 阻塞等待钩子 |
| DeepEP Ascend | `deep_ep/include/deep_ep/impls/engram/engram_fetch.hpp#L19-L80` | `[A]` | [DeepEP-Ascend engram_fetch.hpp](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/include/deep_ep/impls/engram/engram_fetch.hpp#L19-L80) | Ascend AICore `__vector__` + UB/MTE 流水线版本 |
| DeepInfer 运行时 | `v4_modules/engram.py#L1-L253` | `[A]` | [DeepInfer v4_modules/engram.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram.py#L1-L253) | `CompressedTokenizer`、`Engram`、`EngramRuntime` |
| DeepInfer 参数分片 | `v4_modules/engram_parameters.py#L16-L64` | `[A]` | [DeepInfer engram_parameters.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram_parameters.py#L16-L64) | `math.lcm(256, engram_parallel_size)` 对齐切分 |
| DeepInfer UserBuffer | `parallel_utils/userbuffer.py#L135-L187` | `[A]` | [DeepInfer userbuffer.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/parallel_utils/userbuffer.py#L135-L187) | 默认开启 `use_cpu_rdma_storage` |
| DeepInfer ZOS Gather | `tilelang_ops/cuda/gather_engram_tokens_zos.py#L13-L76` | `[A]` | [DeepInfer gather_engram_tokens_zos.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/gather_engram_tokens_zos.py#L13-L76) | 投机解码双源 token 采集（含测试/基准脚本） |
| DeepInfer 调度点 | `models/deepseek.py#L204-L246` | `[A]` | [DeepInfer deepseek.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L204-L246) | Layer 0 前统一发起异步 `fetch` |
| DeepInfer 注入钩子 | `models/decoder_layer.py#L111-L143` | `[A]` | [DeepInfer decoder_layer.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L111-L143) | 以 `hc_post_intervention` 注入 `attn_norm_forward` |

### 5.2 mHC / Single-Pass mHC / Mega-mHC 真实源码索引

| 层级 | 文件与行号 | 证据 | 永久链接（Commit SHA 锁定） | 核心职责 |
| --- | --- | :---: | --- | --- |
| 模型配置 | `config.json#L128-L130` | `[A]` | [HF config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L128-L130) | `hc_mult=4`, `hc_sinkhorn_iters=20`, `hc_eps=1e-6` |
| HF Single-Pass | `inference/model.py#L909-L997` | `[A]` | [HF inference/model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L909-L997) | `Block` 实现移位系数 `hc_mixes/hc_pre/hc_post` |
| HF TileLang 核 | `inference/kernel.py#L407-L474` | `[A]` | [HF inference/kernel.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py#L407-L474) | `hc_split_sinkhorn_kernel`（单 token 64 线程） |
| TileLang 融合回退 | `tile_kernels/mhc/pre_big_fuse_cuda.py#L12-L138` | `[A]` | [TileKernels pre_big_fuse_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_big_fuse_cuda.py#L12-L138) | 非移位 mHC：96 线程 Warp 分工融合核 |
| TileLang Sinkhorn | `tile_kernels/mhc/sinkhorn_cuda.py#L10-L100` | `[A]` | [TileKernels sinkhorn_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/sinkhorn_cuda.py#L10-L100) | 独立前向/反向 Sinkhorn TileLang 核 |
| TileLang Split | `tile_kernels/mhc/pre_split_mixes_cuda.py#L10-L70` | `[A]` | [TileKernels pre_split_mixes_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_split_mixes_cuda.py#L10-L70) | 独立拆分 `pre/post/comb` 核 |
| DeepInfer 调度 | `v4_modules/hc.py#L50-L357` | `[A]` | [DeepInfer v4_modules/hc.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L50-L357) | `HCLayerMixin`、`use_mega_mhc`、`_mega_mhc` 与回退路径 |
| DeepInfer 组合算子 | `v4_modules/mhc_modeling.py#L22-L142` | `[A]` | [DeepInfer mhc_modeling.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mhc_modeling.py#L22-L142) | `mhc_head` 与 `mhc_pre_big_fuse` 编排 |
| DeepInfer 接口 | `v4_modules/mhc_ops.py#L20-L143` | `[A]` | [DeepInfer mhc_ops.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mhc_ops.py#L20-L143) | 封装 `tf32_hc_prenorm_gemm` 与 TileKernels |
| DeepGEMM API | `csrc/apis/mega_mhc_inference.hpp#L12-L160` | `[A]` | [DeepGEMM mega_mhc_inference.hpp](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/apis/mega_mhc_inference.hpp#L12-L160) | 完整契约、Split-K 屏障与 FP8 SF 布局 |
| DeepGEMM 布局 | `deep_gemm/layout/mega_mhc.cuh#L10-L120` | `[A]` | [DeepGEMM layout/mega_mhc.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/layout/mega_mhc.cuh#L10-L120) | `BLOCK_M=64`, `BLOCK_K=64`, `kDefaultNumSplits=16` |
| DeepGEMM SM100 核 | `deep_gemm/impls/sm100_mega_mhc_inference.cuh#L29-L180` | `[A]` | [DeepGEMM sm100_mega_mhc_inference.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L29-L180) | Blackwell `tcgen05` / `TMEM` 6-WG 持久化融合核 |
| DeepGEMM Epilogue | `deep_gemm/epilogue/sm100_mega_mhc_forward.cuh#L19-L150` | `[A]` | [DeepGEMM sm100_mega_mhc_forward.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/sm100_mega_mhc_forward.cuh#L19-L150) | 单 Warp Sinkhorn + UE8M0 FP8 打包 |
| DeepGEMM Ascend 核 | `deep_gemm/mega_mhc.hpp#L11-L100` | `[A]` | [DeepGEMM-Ascend mega_mhc.hpp](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_mhc.hpp#L11-L100) | Ascend `__mix__(1, 2)` Cube+Vector 混合核 |

### 5.3 源码与技术报告 / 开源 Demo 的真实差异核查

1. **字段命名微差**：HF 根目录 `config.json:143` 为 `engram_pad_token_id: 2`，而 `inference/config.json:47` 为 `engram_pad_id: 2`（代码读 `args.engram_pad_id`）`[A]`。
2. **Demo 与 V4.1-Flash 的差异**：`repos/Engram/engram_demo_v1.py` 保留 `ShortConv`，使用 `max_ngram_size=3`、`layer_ids=[1, 15]`、独立的 `key_projs`/`value_proj`/`norm1`/`norm2`；V4.1-Flash **删除了 `ShortConv`**，升级为 `max_ngram_size=4`、`layer_ids=[1, 14]`，并融合为 `wkv` 与 `q_weight * k_weight` `[A]` `[B]` `[C]`。
3. **两层表行数并不严格相等**：报告 Sec 2.4.2 泛称 "evenly across two modules"，实测因 48 个全局递增不重复素数，Layer 1 为 `384,006,168` 行、Layer 14 为 `384,016,682` 行（差 `10,514` 行，约 `0.0027%`）`[A]` `[B]`。
4. **Engram 异步预取重叠范围**：报告 Sec 2.4.2 强调首个 Engram 模块与第 1 个 Transformer Block 重叠；而 `DeepInfer` 源码 `deepseek.py:205-216` 实际上在 Layer 0 前**一次提交这批位置在两层所需的表行**，因此 Layer 14 拥有长达 14 层的重叠窗口 `[A]` `[B]`。
5. **Sinkhorn 默认参数**：`mhc_ops.py:90` 的函数签名默认值是 `repeat: int = 10`，但运行时从 `cfg.hc_sinkhorn_iters` 覆盖为 `20`（与 HF/报告一致）`[A]`。
6. **Engram 插入位置**：HF `model.py:1265-1266` 在进入 `layer(...)` 之前调用 `layer.engram`；DeepInfer `decoder_layer.py:114-143` 将其注册为 `hc_post_intervention`，在上一子层 `hc_post` 之后、本层 `mhc_pre_apply_mix` 之前执行——语义等价，但工程上使 Layer 1/14 **跳过 `mega_mhc`** `[A]`。
7. **Mega-mHC 硬件后端限制**：`DeepGEMM` 的 CUDA `sm100_mega_mhc_inference.cuh` 仅针对 **SM100（Blackwell，`__CUDA_ARCH__ >= 1000`）** 使用 `tcgen05` 与 `TMEM` `[A]`；非 SM100 CUDA 架构在仓库中**未提供**等价单核 `mega_mhc` 实现，而 `DeepGEMM-Ascend` 提供了独立的昇腾 Cube+Vector 混合核实现 `[A]`。

---

## 6. 逐行中文源码注释与深度解剖

### 6.1 HF 参考实现：`NgramHashState.forward` 与 `Engram.forward`

> 来源：`sources/hf_v41_flash/inference/engram.py#L159-L184` & `model.py#L350-L365` `[A]`

```python
@torch.inference_mode()
def forward(self, input_ids: torch.Tensor, start_pos: int, token_mask: torch.Tensor | None = None) -> torch.Tensor:
    batch, seqlen = input_ids.shape
    compressed = self.token_map[input_ids]                        # [B, L] 查表完成 129280 -> 99092 压缩
    if token_mask is not None:
        compressed = torch.where(token_mask, compressed, self.DEAD)  # 图像 token 标为哨兵 DEAD = -1
    self.cache[:batch, start_pos : start_pos + seqlen] = compressed  # 写入跨 prefill/decode 的历史缓存

    positions = torch.arange(start_pos, start_pos + seqlen, device=input_ids.device).expand(batch, seqlen)
    tokens, blocked = [], torch.zeros_like(positions, dtype=torch.bool)
    for shift in range(self.layout.max_ngram_size):               # shift = 0, 1, 2, 3（向前回看最多 3 步）
        source = self.cache[:batch].gather(1, (positions - shift).clamp_min(0))
        blocked = blocked | (positions < shift) | (source == self.DEAD)  # 一旦越界或撞到图像哨兵，后续更高阶全截断
        tokens.append(torch.where(blocked, self.pad_id, source))  # 截断位置统一填压缩后的 pad_id
    tokens = torch.stack(tokens, dim=-1)                          # [B, L, 4]

    # 逐阶滚动 XOR 混合：第 i 步结束时 rolling 恰好是 (i+1)-gram 的哈希
    products = tokens.unsqueeze(2) * self.multipliers             # [B, L, n_engram_layers=2, 4]（奇数 int64 乘子，无溢出）
    rolling, hashes = products[..., 0], []
    for i in range(1, self.layout.max_ngram_size):                # i = 1 (2-gram), 2 (3-gram), 3 (4-gram)
        rolling = torch.bitwise_xor(rolling, products[..., i])
        hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])  # 分别对 8 个互异素数取模，形状 [B, L, 2, 8]
    return torch.cat(hashes, dim=-1) + self.offsets               # [B, L, 2, 24] 加上互不重叠的分桶偏移
```

```python
def forward(self, x: torch.Tensor, hash_ids: torch.Tensor, token_mask: torch.Tensor | None = None) -> torch.Tensor:
    kv = self.wkv(self.embed(hash_ids).flatten(-2))               # 查表 [B,L,24,256] -> flatten [B,L,6144] -> 投至 [B,L,25600]
    key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)  # 4 条流各自独立 key，共享一份 value
    key = key.float().unflatten(-1, (self.hc_mult, self.dim))     # [B, L, 4, 5120] 升精度 FP32 防 RMS 溢出
    weight = self.q_weight.float() * self.k_weight.float()        # 推理期固定的可学习权重乘积，DeepInfer 初始化时融合
    h, eps = x.float(), self.eps
    # 关键：沿最后一个 dim=5120 对每条残差流独立做 RMS 归一化，而非 4 条流联合归一化
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (h * weight * key).sum(-1) * rstd * self.dim**-0.5      # [B, L, 4]
    # 带符号平方根压缩，匹配训练核；clamp_min(1e-6) 防零点导数发散
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
    if token_mask is not None:
        gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)     # 图像位置门控归零，原样透传
    return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)  # 写回 [B, L, 4, 5120]
```

### 6.2 TileKernels 真实 CUDA 核：`engram_hash_kernel_cuda`（无除法快速取模）

> 来源：`repos/TileKernels/tile_kernels/engram/engram_hash_cuda.py#L42-L71` `[A]`

```python
if not has_reciprocal:
    reciprocal_shared = T.alloc_shared((num_out_cols,), T.uint64)
    for i in T.serial(T.ceildiv(num_out_cols, threads)):
        col = i * threads + tid
        if col < num_out_cols:
            divisor = vocab_sizes[pid_h, col // num_embed_table_per_ngram, col % num_embed_table_per_ngram]
            reciprocal_shared[col] = T.floordiv(T.uint64(0xFFFFFFFFFFFFFFFF), T.cast(divisor, T.uint64))  # 预计算 64 位倒数
    T.sync_threads()
...
if has_image_token_mask and image_token_mask[token_idx]:
    T.fill(output_local, -1)                                      # 图像 token 填 -1，下游 fetch 核直接跳过 RDMA GET！
else:
    hash_local[0] = T.cast(ngram_token_ids[token_idx, 0], T.uint64) * T.cast(multipliers[pid_h, 0], T.uint64)
    for ngram_idx in T.unroll(1, max_ngram_size):
        hash_local[0] = T.bitwise_xor(
            hash_local[0],
            T.cast(ngram_token_ids[token_idx, ngram_idx], T.uint64) * T.cast(multipliers[pid_h, ngram_idx], T.uint64),
        )
        for j in T.unroll(num_embed_table_per_ngram):
            col = (ngram_idx - 1) * num_embed_table_per_ngram + j
            divisor = T.cast(vocab_sizes[pid_h, ngram_idx - 1, j], T.uint32)
            mu = reciprocal[pid_h, ngram_idx - 1, j] if has_reciprocal else reciprocal_shared[col]
            quotient = T.call_pure_extern(T.uint64, '__umul64hi', hash_local[0], mu)  # 单条高位乘法替代昂贵的 64 位软件除法
            remainder[0] = T.cast(hash_local[0], T.uint32) - T.cast(quotient, T.uint32) * divisor
            if remainder[0] >= divisor:                           # 一次分支修正即得精确模数
                remainder[0] -= divisor
            output_local[col] = T.cast(remainder[0], T.int32) + offsets[pid_h, col]
T.copy(output_local, output[pid_h, token_idx, :])
```

**工程亮点**：GPU 上 64 位整数 `%` 除法需要几十条指令模拟；这里利用 `uint64(2^64-1) // divisor` 配合 CUDA 内建指令 `__umul64hi` + 一次修正比较，把 24 次取模压缩为极快的高位乘法流水线 `[A]`。且支持 `use_pdl=True`（Programmatic Dependent Launch，Hopper/Blackwell 核间重叠发射）。

### 6.3 TileKernels 训练期优化：`engram_sinkhorn_step_kernel_cuda`

> 来源：`repos/TileKernels/tile_kernels/engram/engram_sinkhorn_cuda.py#L117-L139` `[A]`

```python
rows_per_cta = T.ceildiv(num_rows, num_ctas)
for row in T.serial(
    T.min(rows_per_cta * pid, num_rows),
    T.min(rows_per_cta * (pid + 1), num_rows),
):
    row_scale_var = row_scale[row]                                # 仅维护 1D 缩放向量，绝不反复写回整张 196B 矩阵！
    for col in T.Parallel(head_dim):
        x_frag[col] = row_scale_var * matrix[row, col] * col_scale_frag[col]
        x_sq_frag[col] = x_frag[col] * x_frag[col]
    T.reduce_sum(x_sq_frag, norm_frag)                            # 计算当前行 L2 范数
    norm_var = T.sqrt(norm_frag[0])
    if thread_idx == 0:
        row_norm[row] = norm_var
    norm_var = 1.0 / (norm_var + eps)
    if thread_idx == 0:
        row_scale[row] = row_scale_var * norm_var                 # 更新行缩放因子
    for col in T.Parallel(head_dim):
        x_frag[col] *= norm_var
        col_acc_frag[col] += x_frag[col] * x_frag[col]            # 同一趟内顺手累加该 CTA 的列平方和部分和！
T.copy(col_acc_frag, col_sumsq_partial[pid, :], disable_tma=True) # 输出 [num_ctas, head_dim] 给后续确定性归约核
```

这正是报告 Sec 3.1.3（p.18）所描述的真实源码：“*Sinkhorn normalization maintains row and column scaling vectors across iterations to avoid repeated writes of the full normalized matrix. Row normalization and the accumulation of partial column statistics are fused into a single kernel*” `[A]` `[B]`。

### 6.4 DeepEP 生产级 RDMA 预取核：`engram_fetch_impl`

> 来源：`repos/DeepEP/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L80-L241` `[A]`

```cpp
if (warp_idx < kNumIssueWarpsPerSM) {
    // 角色 1：Issue Warp —— 通过 NCCL GIN + GDAKI 发起单边 RDMA GET 读取 CPU/GPU 上的 FP8 权重
    ...
    const auto peer_mask = __ballot_sync(0xffffffffu, belongs_to_peer);  // Warp 内投票筛选归属本 RDMA peer 的请求
    if (belongs_to_peer) {
        const auto pending_idx = (pending_head + num_pending_requests +
                                  __popc(peer_mask & lower_lanes_mask)) & (2 * kWarpSize - 1);
        warp_pending_requests[pending_idx] = (static_cast<int64_t>(global_idx) << 32) | entry_idx;
    }
    __syncwarp();
    num_pending_requests += __popc(peer_mask);
    if (num_pending_requests > kWarpSize) {                        // 凑满一个 32 请求 batch 再批量下发
        issue_batch(kWarpSize);                                    // 仅在达到 doorbell_threshold 或末批时才敲门铃！
        pending_head ^= kWarpSize;
        num_pending_requests -= kWarpSize;
    }
    // ... 每层结束后，由最后到达 issue_counter 的 warp 统一调 gin.flush_async(..., request_ptr)
    //     将完成凭证写入 last_gin_requests，供 engram_fetch_wait_impl 稍后精确等待
} else if constexpr (kNumSFPacks > 0) {
    // 角色 2：SF Warp —— 同一核内并行，经 NVLink/LSA 直读全量聚集在 GPU HBM 的 UE8M0 缩放因子
    const auto global_idx = __ldg(indices + layer_idx * num_entries + entry_idx);
    if (global_idx < 0) return;                                    // 图像 token 哨兵直接跳过
    const auto* sf_shard = gin.get_data_ptr<ncclTeamTagLsa>(const_cast<sf_pack_t*>(sf_shards), sf_shard_idx);
    const auto* src = reinterpret_cast<const uint64_t*>(sf_shard + sf_row_idx * kNumSFPacks);
    ...
    // 直接按 TMA 对齐的列主序布局写入 fetched_sf，零额外转置 kernel！
    dst[(i * kNumPacksPerVec + j) * sf_hidden_stride] = reinterpret_cast<const sf_pack_t*>(&values[i])[j];
}
```

**深层洞见**：`__ballot_sync` + `__popc` 双缓冲队列 + `ncclGinOptFlagsAggregateRequests` 门铃聚合 + `sf_shards` LSA 域直读 + 列主序 TMA 对齐写入——这是把「随机小包（256 B/行）RDMA 查表」压榨到网卡 IOPS 极限的教科书级实现 `[A]` `[D]`。`engram_fetch_wait_impl` 则极简（仅 30 行）：遍历活跃 `(context, peer)` 调用 `gin.wait(last_gin_req, cuda::memory_order_relaxed)` `[A]`。

### 6.5 DeepInfer 投机解码双源采集：`gather_engram_tokens_zos_tl`

> 来源：`repos/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/cuda/gather_engram_tokens_zos.py#L41-L74` `[A]`

```python
with T.Kernel(n_seq, threads=32) as seq_idx:
    T.pdl_sync()
    sq = seqlens_q[seq_idx]                                        # 当前步本序列的 query 数（1 + nextn）
    q_base = T.if_then_else(seq_idx == 0, 0, cu_seqlens_q[seq_idx - 1])
    pidx = remap[seq_idx]                                          # >=0 表示延续上一步（prev），-1 表示新序列（fresh）
    nr = T.if_then_else(pidx >= 0, nextn - prev_num_accepted_tokens[pidx], nextn)  # 被拒绝草稿数，回退历史窗口指针
    base = window_size - nr
    for j in T.Parallel(max_seqlen_q):
        if j < sq:
            q_off = q_base + j
            hit_image = False
            for r in T.serial(max_ngram_size):                     # r = 0..3 向前回看
                if hit_image:
                    out_ngram_token_ids[q_off, r] = engram_compressed_pad_token
                else:
                    if j >= r:                                     # 落在当前步 query 内
                        c = j - r
                        if pidx >= 0:                              # 老序列：从上步 GPU 输出 token 直接查 lookup_table（零 CPU 往返！）
                            token = lookup_table[prev_sampled_token_ids[pidx]] if c == 0 else lookup_table[prev_predict_token_ids[pidx, c - 1]]
                        else:                                      # 新序列：读取 CPU 预压缩好的 curr_fresh
                            token = curr_fresh[seq_idx, c]
                    else:                                          # 落在历史滑动窗口内
                        token = win_compressed[seq_idx, base + j - r]
                    if token == image_sentinel:                    # 撞到图像哨兵 -1：该阶及更高阶置 pad
                        hit_image = True
                        out_ngram_token_ids[q_off, r] = engram_compressed_pad_token
                    else:
                        out_ngram_token_ids[q_off, r] = token
```

ZOS（Zero-Overhead Scheduling）在投机解码下避免了等待 CPU 同步上一轮接受数：GPU 内核直接按 `remap[seq_idx]` 分支决定从 GPU 上一步采样/草稿 token 实时查 `lookup_table`，还是从 CPU 预备的 `curr_fresh` 取数，同时准确处理 `prev_num_accepted_tokens` 回退 `[A]`。

### 6.6 Single-Pass mHC：HF `Block.forward` 与 `hc_split_sinkhorn_kernel`

> 来源：`sources/hf_v41_flash/inference/model.py#L983-L996` & `kernel.py#L421-L460` `[A]`

```python
residual = x                                                       # 保存上一子层输入的 4 条流 [B, S, 4, 5120]
# 注意这两行的关键顺序：attn_pre 是“给下一个子层(FFN)”用的，而本次 hc_pre 用的是参数传进来的 pre_mix！
attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
x = self.hc_pre(x, pre_mix)                                        # <-- Single-Pass 移位核心：消费上一层 FFN 的 pre_mix
x = self.attn_norm(x)
x = self.attn(x, start_pos, *attn_args)
x = self.hc_post(x, residual, attn_post, attn_comb)                # 用本子层自己的 attn_post / attn_comb 写回 4 条流

residual = x
ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
x = self.hc_pre(x, attn_pre)                                       # <-- 消费本层 Attention 算出的 attn_pre
x = self.ffn_norm(x)
x = self.ffn(x, image_mask)
x = self.hc_post(x, residual, ffn_post, ffn_comb)
return x, ffn_pre                                                  # 把 ffn_pre 传递给下一层的 Attention
```

而在 `kernel.py` 的 `hc_split_sinkhorn_kernel` 中，每个 token 一个 CTA（64 线程），将 `4×4` 矩阵 `comb_frag` 全部保留在寄存器 fragment 内，完成 20 次交替行/列归一化后才写回全局内存，彻底消除中间写回 `[A]`。

### 6.7 DeepInfer `hc.py`：Mega-mHC 调度门槛与回退逻辑

> 来源：`repos/DeepInfer/deepinfer/model_executor/models/v4_modules/hc.py#L90-L92, L188-L218, L250-L291` `[A]`

```python
_MEGA_MHC_SPLITK_BLOCK_K = 16 * 64                                 # 16 路 Split-K × BLOCK_K(64) = 1024
self.use_mega_mhc = self.hc_mult == 4 and self.hc_attn_fn.shape[1] % (self.hc_mult * _MEGA_MHC_SPLITK_BLOCK_K) == 0
# 对 V4.1-Flash：hc_mult=4, hidden=5120 -> fn.shape[1]=20480, 20480 % 4096 == 0 -> True!
```

```python
if (
    hc_post_intervention is None                                   # Engram 层 (Layer 1, 14) 会传入干预钩子，强制走回退！
    and self.use_mega_mhc
    and prev_layer_out.ndim == 2                                   # 排除 Layer 0 刚展开前的原始输入
    and prev_lazy_data is not None
    and prev_lazy_data.post_layer_mix is not None
):
    return self._mega_mhc(prev_layer_out, prev_lazy_data, hc_modules, cast_kwargs)
```

`_mega_mhc` 会按消费端需求**零拷贝直出三种 FP8 UE8M0 SF 布局**之一 `[A]`：
1. `y_routed_sf` + `y_shared_sf`：直写 `sym_buffer` 供 **Mega-MoE** 消费（行主序 + 128 行交错共享专家页）；
2. `y_gemm_sf`：当 `get_fp8_casting_granularity() == 32`（mxfp8，V4.1-Flash 默认）时，直出 **TMA 对齐列主序** SF 供 Attention/Linear FP8 GEMM 消费；
3. 仅 `y_bf16`：128 粒度场景先出 BF16，再单独调 `per_token_cast`。

### 6.8 DeepGEMM SM100 `sm100_mega_mhc_inference.cuh` 与 `sm100_mega_mhc_forward.cuh`

> 来源：`repos/DeepGEMM/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L69-L89, L165` & `epilogue/sm100_mega_mhc_forward.cuh#L76-L108` `[A]`

SM100（Blackwell）Mega-mHC 是一个 **6 个 WarpGroup（共 `6 × 4 × 32 = 768` 线程）的持久化（Persistent）协作核**，通过 `warpgroup_reg_dealloc/alloc` 动态重分配寄存器预算 `[A]`：

| WarpGroup | 静态角色 | 寄存器/线程 | 核心职责 |
| --- | --- | :---: | --- |
| **WG0** | Control / TMA / MMA | `32` | TMA 异步加载 `residual/x/fn/coeff`，驱动 `tcgen05` TF32 UMMA（结果暂存 **TMEM**） |
| **WG1–WG2** | Post Workers（2 个） | `136` | 执行 $X_l = B_{l-1} X_{l-1} + C_{l-1} Y_{l-1}$，立刻写出 `new_residual` 并算移位 $\hat{X}_l$ 与 `x1_sqr_sum` |
| **WG3** | Workspace Epilogue | `40` | 将 TMEM 中 `fn` 投影部分和写回全局 `workspace` 并触发 `Mix` 屏障 |
| **WG4** | Mix Worker | `40` | 等待 `Mix` 屏障，归约 16 路 Split-K，执行 **单 Warp 内 Sinkhorn**，产出 `(A_l, B_l, C_l)` |
| **WG5** | Norm Worker | `96` | 等待 `Norm` 屏障，对每 2 个 token 的 `X1` 执行 `RMSNorm` + 可选 `FP8 E4M3` 与 `UE8M0` 打包 |

寄存器总额校验：$32 + 136 \times 2 + 40 \times 2 + 96 = 480$（$\le 80 \times 6 = 480$，且 $480 \times 128 = 61,440 \le 64,512$ SM 寄存器池上限！）`[A]`。

**单 Warp 内无共享内存 Sinkhorn（`sm100_mega_mhc_forward.cuh:76-99`）** `[A]`：
```cpp
// 单个 Warp 的 32 个 lane 映射为：[Pre (0..3) | Post (4..7) | Comb 4x4 (8..23) | 空闲 (24..31)]
const auto sinkhorn_normalize = [&](float value) {
    value = is_comb_lane ? value : 0.0f;
    const float row_max = math::warp_reduce_max<kNumRoutes>(value);   // 4-lane 子组内规约最大值
    value = __expf(value - row_max);
    float row_sum = math::warp_reduce_sum<kNumRoutes>(value);         // 4-lane 子组内求行和
    value = value * math::fast_rcp(row_sum) + mix_args.sinkhorn_eps;

    const auto get_col_sum = [](const float& element) {
        // 利用 XOR 蝶形洗牌直接跨行求 4x4 矩阵的列和：先隔 4 合并相邻行，再隔 24(6*4) 合并两对行！
        float sum = element + __shfl_xor_sync(0xffffffff, element, kNumRoutes);
        sum += __shfl_xor_sync(0xffffffff, sum, 6 * kNumRoutes);
        return sum;
    };
    value *= math::fast_rcp(get_col_sum(value) + mix_args.sinkhorn_eps);
    #pragma unroll 1
    for (uint32_t iteration = 1; iteration < mix_args.num_sinkhorn_iters; ++ iteration) {
        row_sum = math::warp_reduce_sum<kNumRoutes>(value);
        value *= math::fast_rcp(row_sum + mix_args.sinkhorn_eps);
        value *= math::fast_rcp(get_col_sum(value) + mix_args.sinkhorn_eps);
    }
    return value;
};
```

> **为什么是 `6 * kNumRoutes = 24` 而不是 `2 * kNumRoutes = 8`？**
> 仔细核对 lane 编号！`Comb` 位于 lane `8..23`（4 行各占 4 个 lane：`r0=[8..11], r1=[12..15], r2=[16..19], r3=[20..23]`）：
> - `lane ^ 4`：将 `r0(8..11) ↔ r1(12..15)`、`r2(16..19) ↔ r3(20..23)` 两两配对！
> - `lane ^ 24`：注意 `8^24 = 16`、`12^24 = 20`、`16^24 = 8`、`20^24 = 12`！一条指令精准实现 `(r0+r1) ↔ (r2+r3)` 交换，**零 Shared Memory、零 `__syncthreads()`** 完成整个 20 步 Sinkhorn `[A]`！

**Ascend 双后端对照** `[A]`：`DeepGEMM-Ascend/deep_gemm/include/deep_gemm/mega_mhc.hpp` 采用 `__global__ __mix__(1, 2)`（1 个 AI Cube + 2 个 AI Vector 协同），通过 L1/L0C/UB 多级缓冲流水线执行 `Post MAD (16×32 × 32×128)` 与 `Prenorm MAD`；同时将 `new_residual` 与 `Post` 读取拆到不同的 L1 Bank 以规避 Bank 冲突。

---

## 7. 执行流程与内存布局

### 7.1 端到端 Prefill / Decode 时序

1. **输入准备与异步预取（Layer 0 前）**：
   - CPU/GPU 将 `input_ids` 映射至压缩词表（99,092）；若为多模态，图像 span 标为 `-1`；若为 ZOS 投机解码，`gather_engram_tokens_zos_tl` 双源生成 `[total_q, 4]`。
   - `engram_hash_kernel_cuda` 产出 `[2, T, 24]`（`int32`）哈希索引。
   - `EngramBuffer.fetch` 立即发射 `engram_fetch_impl`（Issue Warps 异步 RDMA GET CPU DRAM 中的 FP8 权重；SF Warps 从 GPU HBM 读取 `sf_shards` 并按 TMA 列主序写入接收缓冲区），返回 `{1: hook_1, 14: hook_14}`。
2. **Layer 0**：
   - `expand_to_mhc` 将 `[T, 5120]` 扩展为 `[T, 4, 5120]`；`pre_mix` 为 one-hot 取流 0；运行 Attention 与 MoE。**此期间 Layer 1 与 Layer 14 的 RDMA 传输在后台并行推进** `[A]` `[B]`。
3. **Layer 1（Engram 模块 0）**：
   - 先执行 `hc_post` 更新 4 条残差流（不可融入 `mega_mhc`）。
   - 执行 `hc_post_intervention`：`embeddings = hook_1()` 调用 `gin.wait(...)` 确保 Layer 1 权重到位 → FP8 `wkv` 投影 → `engram_gate_fwd_kernel_cuda`（`inplace=True`）原地更新 `[T, 4, 5120]`。
   - 执行 `mhc_pre_apply_mix` + `mhc_pre_norm_fn` + `mhc_pre_split_mixes` + `sinkhorn_normalize` + `attn_norm`。
4. **Layer 2..13 & Layer 15..39**：
   - 每个 Attention / FFN 入口均由单个 **`deep_gemm.mega_mhc`** 完成「上一子层 `post` + 本子层 `pre` + `H(X_l)` 投影 + 20 步 Sinkhorn + `RMSNorm` + FP8 UE8M0 打包」`[A]`。
5. **Layer 14（Engram 模块 1）**：
   - 同 Layer 1，但 `hook_14()` 拥有长达 14 层的 RDMA 预取重叠窗口；同样绕过 `mega_mhc` 执行 `hc_post_intervention`。
6. **模型出口（Layer 39 之后）**：
   - `mhc_pre_apply_mix` 消费最后一层 FFN 产出的 `pre_layer_mix` 折叠为 `[T, 5120]` → `RMSNorm` → `lm_head` `[A]`。

### 7.2 分层内存布局总览

| 数据对象 | 形状与精度 | 驻留介质 | 关键布局/对齐约束 |
| --- | --- | --- | --- |
| Engram FP8 表本体 | `[384M+, 256]` × 2, `FP8 E4M3` | **CPU Host DRAM**（默认）`[A]` | 按 `lcm(256, engram_parallel_size)` 对齐行切分；同机 `fd` 共享 + NCCL GIN 注册 |
| Engram UE8M0 SF | `[384M+, 8]` × 2, `uint8` | **GPU HBM**（LSA 全聚集）`[A]` | CUDA 打包为 `2×int32`/行，Ascend 打包为 `4×int16`/行 |
| Engram 接收缓冲区 | `[2, T_max, 24, 256]`, `FP8` | **GPU HBM**（`EngramBuffer`）`[A]` | SF 接收区直接按 **TMA 对齐列主序** 落盘 |
| 残差主干 `X_l` | `[T, 4, 5120]`, `BF16` | **GPU HBM** | 每 token `40 KiB`；Mega-mHC 仅读 1 次、写 1 次 |
| `hc_*_fn` 投影权重 | `[24, 20480]`, `FP32` | **GPU HBM / SMEM** | RMSNorm 权重已离线折叠；128B swizzle 对齐 |
| Split-K 部分和 | `[num_m_blocks, 16, 64, 24+2]`, `FP32` | **GPU HBM Workspace** | 由 `gmem_split_barriers` 做持久化栅栏同步 |

### 7.3 位/字节级内存布局图（Engram & Single-Pass mHC）

#### （1）Engram 单行查表记录与 TMA 列主序 SF 落盘布局（`264 B / row`）

```layout:engram
┌──────────────────────────────────────────────────────────────────────────────┐
│                 Engram 单行逻辑记录：head_dim = 256 (总计 264 B)             │
├───────────────────────────────────────────────────┬──────────────────────────┤
│  FP8 E4M3 向量权重：256 × 1 B = 256 B             │  UE8M0 缩放因子：8 B     │
│  [e0 e1..e31][e32..e63] ... [e224..e255]          │  [s0 s1 s2 s3|s4..s7]    │
│  └─ block 0 ┘└─ block 1┘    └─ block 7 ─┘         │  每 32 个 FP8 共享 1 B   │
├───────────────────────────────────────────────────┼──────────────────────────┤
│  驻留：CPU Host DRAM (默认, 183.11 GiB / 2 层)    │  驻留：GPU HBM (LSA 全聚)│
│  通路：Issue Warp -> NCCL GIN + GDAKI RDMA GET    │  通路：SF Warp -> NVLink │
│  对齐：行切分按 lcm(256, engram_parallel_size)    │  打包：CUDA  2×int32 / 行│
│  Ascend 特例：FORCE_GPU_STORAGE=True -> 全入 HBM  │       Ascend 4×int16 / 行│
└───────────────────────────────────────────────────┴──────────────────────────┘

单 Token 查表聚合量（8 heads × 3 n-grams {2,3,4} = 24 lookups / layer）：
  • 单层权重 = 24 × 256 B = 6,144 B  (flatten -> [T, 6144])
  • 单层 SF   = 24 ×   8 B =   192 B  (按 TMA 对齐列主序直写 fetched_sf)
  • 单层总计 = 24 × 264 B = 6,336 B  |  两层合计 (L1+L14) = 12,672 B / token

fetched_sf 接收区列主序落盘示意（engram_fetch.cuh:239，零额外转置核）：
  word_idx = i * kNumPacksPerVec + j       (stride = sf_hidden_stride)
  ┌────────────┬────────────┬────────────┬────────────┐
  │ word_0 (T0)│ word_0 (T1)│ word_0 (T2)│   ...      │  <- 连续内存供 TMA 异步加载
  ├────────────┼────────────┼────────────┼────────────┤
  │ word_1 (T0)│ word_1 (T1)│ word_1 (T2)│   ...      │  <- 跨 word_idx 按 token 步进
  └────────────┴────────────┴────────────┴────────────┘
```

#### （2）Single-Pass mHC 4-Stream 与 SM100 SMEM / TMEM / 单 Warp 寄存器驻留布局

```layout:residual
┌──────────────────────────────────────────────────────────────────────────────┐
│  1. 残差主干 X_l [B*S, 4, 5120] BF16 (单 token = 4 × 5120 × 2 B = 40 KiB)    │
├──────────────────┬──────────────────┬──────────────────┬─────────────────────┤
│ Stream 0 (10 KiB)│ Stream 1 (10 KiB)│ Stream 2 (10 KiB)│ Stream 3 (10 KiB)   │
│  [h_0 .. h_5119] │  [h_0 .. h_5119] │  [h_0 .. h_5119] │  [h_0 .. h_5119]    │
└──────────────────┴──────────────────┴──────────────────┴─────────────────────┘
     ▲  Single-Pass Mega-mHC 沿 H 切 BLOCK_K=64, Split-K=16:
     └─ 单遍读写：读 X_{l-1} 一次 (40 KiB) + 写 X_l 一次 (40 KiB) + Y_{l-1}/X̄_l (20 KiB) = 100 KiB

┌──────────────────────────────────────────────────────────────────────────────┐
│  2. SM100 Mega-mHC SharedStorage (数据缓冲合计 221.0 KiB, 1024B 对齐)        │
├──────────────────────────────────────────────────────────────────────────────┤
│  residual[4][4][64×64×2B]   = 128.0 KiB  (4-stage IO, 路由主序防 Bank 冲突)  │
│  fn[2][2][4][24×32×4B]      =  48.0 KiB  (2-stage TF32 权重, 128B swizzle)   │
│  x[4][64×64×2B]             =  32.0 KiB  (4-stage 子层输出 Y_{l-1})          │
│  pre/post/comb_coeff[2]     =  12.0 KiB  (2+2+8 KiB, TMA 原生系数缓冲)       │
│  hc_norm/x1_sqr_sums[2][64] = 1.0 KiB (0.5+0.5 KiB, 2 Post WG 独立部分和)    │
│  barriers (IO/Fn/A/Accum/Coeff/Stats/Mix) + tmem_base + next_norm_task_ticket│
├──────────────────────────────────────────────────────────────────────────────┤
│  TMEM (WG0 tcgen05 UMMA): A_stages (4×4×8=128 cols) + Accum (2×24=48 cols)   │
│                           合计 176 cols (按硬件对齐分配)                     │
└──────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────────────┐
│  3. WG4 Mix Worker 单 Warp 寄存器驻留：20 步 Sinkhorn 零 SMEM/零 syncthreads │
├──────────┬──────────┬─────────────────────────────────────────┬──────────────┤
│ Lane 0-3 │ Lane 4-7 │          Lane 8-23 (Comb 4×4)           │ Lane 24-31   │
│ Pre (4)  │ Post (4) │  r0:[ 8..11]  r1:[12..15]               │   Inactive   │
│ sigmoid  │ 2·sigmoid│  r2:[16..19]  r3:[20..23]               │   (masked)   │
│ + pre_eps│          │  行和: warp_reduce_sum<4> (lane ^1, ^2) │              │
│          │          │  列和: __shfl_xor_sync(lane ^ 4)  r0↔r1 │              │
│          │          │        __shfl_xor_sync(lane ^ 24) r01↔23│              │
└──────────┴──────────┴─────────────────────────────────────────┴──────────────┘
```

---

## 8. 性能数据与瓶颈分析

> 本节严格区分 **`[B]` 报告定量结论** 与 **`[D]` 基于架构/源码的第一性原理理论分析**；开源仓库与技术报告中未披露的微基准实测延迟（如某网卡实测 μs），此处绝不编造 `[U]`。

### 8.1 mHC / Single-Pass mHC / Mega-mHC 激活访存量对比

以单个 Token、$n = 4$、`hidden` $= d = 5120$（`BF16`，每元素 2 字节，单流 $d = 10\text{ KiB}$）计算每子层边界的激活读写总量 `[B]`（Sec 2.4.1, pp.12–13）`[D]`：

| 实现方案 | Kernel 数量 | 激活访存公式 | 代入 $n=4$ | 单 Token 流量 (BF16) | 相对传统实现 | 证据 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| 传统 mHC（DeepSeek-V4） | 3 + 1（含 Pre-Norm） | $(4n + 4)d$ | **$20d$** | **200 KiB** | `1.00×`（基线） | `[B]` |
| 两趟部分融合 mHC | 2 | $(3n + 2)d$ | **$14d$** | **140 KiB** | `0.70×` | `[B]` |
| **Single-Pass mHC + Mega-mHC** | **1** | **$(2n + 2)d$** | **$10d$** | **100 KiB** | **`0.50×`（减半）** | `[B]` |
| *理论物理下界* | *1* | *$(n+1)d$ 读 + $(n+1)d$ 写* | *$10d$* | *100 KiB* | *`0.50×`* | `[B]` |

**关键瓶颈分析** `[D]`：
- 以 40 层 × 2 子层 = 80 个子层入口计算，单 token 每步省下 $80 \times 100\text{ KiB} \approx 7.8\text{ MiB}$ 激活 HBM 流量（扣除 Layer 0/1/14 三个非融合入口后为 77 个，省约 **7.52 MiB/token**）。在大 batch Prefill 或高吞吐 Decode 下，这直接消除了残差流反复往返 HBM 带来的带宽墙，也是全模型 Reuse Mode 层能压到 **Prefill 15 个 kernel / Decode 11 个 kernel** 的关键支柱之一 `[B]`（Sec 3.2, pp.18–19）。
- **为什么 `kDefaultNumSplits = 16`？** 在 Decode 小 batch（`num_m_blocks` 较小）时，单 token 的 $24 \times 20480$ 投影沿 `M` 维并行度严重不足；沿隐藏维 `K` 切分为 16 路 Split-K（每路处理 `5120 / 16 = 320 = 5 × BLOCK_K`），可将单次 `mega_mhc` 铺满 Blackwell SM，同时保持 `Mix` 归约仅需 16 个标量加法 `[A]` `[D]`。

### 8.2 Engram 随机查表带宽与延迟隐藏分析

按每 token 每层查询 `24` 行 × `256 B`（FP8）$= 6\text{ KiB}$ 计算 `[D]`：
- **单个文本 token 两层的逻辑读取量**：$2 \times 24 \times 256\text{ B} = \mathbf{12\text{ KiB}}$（默认从主机读取权重）$+ 2 \times 24 \times 8\text{ B} = \mathbf{384\text{ B}}$（从 GPU HBM 读取缩放因子）。
- **随机小包 IOPS 瓶颈**：单次 RDMA GET 仅 **256 字节**，离散访问可能先达到网卡的读消息率上限（Mpps）。这解释了 `DeepEP/deep_ep/buffers/engram.py:144` 中**直接以 `nic_read_mpps = 90`（快速原子/读支持）或 `45` 作为 `get_theoretical_config` 核心参数**，并通过 `doorbell_threshold` + `ncclGinOptFlagsAggregateRequests` 聚合门铃开销 `[A]` `[D]`。
- **典型负载估算（理论值 `[D]`，非实测 `[U]`）**：假设 Decode batch size $B = 256$、每层 $256 \times 24 = 6,144$ 次 256B GET（共 1.5 MiB）。在跨节点 `45 Mpps` 理论读速率下（忽略网络排队与 PCIe 延迟），发射与处理开销约为 $136\,\mu\text{s}$ 级别（多卡 `engram_parallel_size` 分摊与本地 CPU 共享命中后更低）；而只要这段时间短于 Layer 0（对 Layer 1）或 Layers 0–13（对 Layer 14）的 GPU 计算耗时，RDMA 延迟即可被**完全隐藏** `[D]`。

> **关于 `[U]` 边界声明**：DeepSeek-V4.1-Flash 技术报告及开源仓库未公布 Engram 在真实集群上的 P50/P99 查表延迟、PCIe/RDMA 命中分布或 Mega-mHC 独立微基准吞吐数值，此处不作臆测。

---

## 9. 关键结论与模块关系

### 9.1 本章核心结论

1. **局部 token 决定读哪些行，当前上下文决定加多少。** L1、L14 各自把 24 个短语特征向量投影成 4 个键和 1 个共享值，逐流门控后写回。地址可以在 L0 之前算出，DeepInfer 因而能提前取数。实际等待时间取决于数据何时到达和这一层何时使用它。`[A]` `[B]` `[D]`
2. **Single-Pass mHC + Mega-mHC = 算法微调换取硬件访存下界**：仅仅把 `pre` 混合系数 $A$ 向后移位一个子层，就在几乎无精度损失的前提下打碎了残差流的数据依赖，使 SM100 6-WG 持久化 `mega_mhc`（以及 Ascend `__mix__(1, 2)` 核）得以在单次隐藏维扫描中完成全部 `Post + Pre + Mix + Sinkhorn + RMSNorm + FP8 Cast`，**将激活访存从 `20d` 精确砍半至 `10d`** `[A]` `[B]`。

### 9.2 与其他子系统的关键耦合关系

- **与视觉多模态（ViT / Aligner）的耦合**：图像 token 在压缩词表空间标为 `DEAD=-1`，向左回看时在图像边界截断，CUDA 哈希核对当前图像位置输出无效索引，且 `engram_gate_fwd` 将图像位置 gate 置 0；同时训练期 Engram 预取可与 ViT 前向/反向重叠 `[A]` `[B]`。
- **与 Mega-MoE / Attention 的耦合**：`deep_gemm.mega_mhc` 直接承接上一子层输出，并按消费者需求原地输出三种 UE8M0 SF 布局（`y_gemm_sf` 给 Attention，`y_routed_sf` + `y_shared_sf` 直接写入 `sym_buffer` 给 Mega-MoE）`[A]`。
- **与 DSpark / ZOS 投机解码的耦合**：`gather_engram_tokens_zos` 处理多步验证序列的接受/拒绝回退，确保老序列在 GPU 上直接完成 token 压缩查表而无需等待 CPU 同步 `[A]`。
- **与 Layer 1 / 14 融合策略的权衡**：因 Engram 需通过 `hc_post_intervention` 改写 4 条残差主干，Layer 1 与 Layer 14 是全网仅有的两个（除 Layer 0 外）显式跳过 `mega_mhc` 的子层入口 `[A]`。

---

## 10. 线上排障、性能剖析与源码精读路线（Debug, Profiling & Reading Playbook）

### 10.1 四个高频生产排障场景

| 场景与典型症状 | 根因定位与源码锚点 | 排查指令 / 止血开关与修复思路 |
| --- | --- | --- |
| **1. Engram `NCCL_GIN_TYPE=3` GDAKI 建链失败或延迟毛刺 / 超时** | `EngramBuffer.__init__`（`deep_ep/buffers/engram.py:85-98`）强制覆盖 `NCCL_GIN_TYPE=3` 注册 GDAKI 后端，并按 `EP_NUM_MAX_LOCAL_RANKS`（默认 16）估算注册窗口；若 RDMA 原子读配额不足、窗口超卡显存未设 `NCCL_WIN_STRIDE`，或 `nic_read_mpps` 估计偏高导致 QP/门铃排队，会出现建链失败、毛刺或触发 `num_gpu_timeout_secs=100` 超时 `[A]`。 | 检查 `runtime_config.py:36` 的 `NCCL_NO_CACHE` 是否包含 `NCCL_WIN_STRIDE,NCCL_GIN_TYPE,NCCL_GIN_GDAKI_MAX_QP_RD_ATOMIC`；确认 `check_fast_rdma_atomic_support()` 返回预期（决定 `90` vs `45 Mpps`）；若 NIC 读原子受限，透传 `restrict_rd_atomic=True`（触发 `NCCL_GIN_GDAKI_MAX_QP_RD_ATOMIC=8`）；多卡共享句柄超显存时核查 `NCCL_WIN_STRIDE` 是否按 `4 GiB` 对齐。 |
| **2. Ascend 侧 HBM 爆满（OOM）** | **关键隐蔽规则**：`deepinfer/environ.py:155` 硬编码了 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE = EnvVar(lambda v: _bool(v) or envs.DEEPINFER_ACCELERATOR == "ascend")` `[A]`。在昇腾集群上，即使未手动设置该变量，两层合计 **`183.11 GiB`** FP8 Engram 表也会被强制放入 **HBM**（而非 CPU DRAM），供 AICore 通过 `layout::get_sym_ptr` 在 scale-up 域对称内存直读（`engram_fetch.hpp:79`）。 | 核查 `engram_parallel_size` 是否过小：每卡常驻表约 `183.11 GiB / EP` + `5.72 GiB` SF（含 `math.lcm(256, ep)` 对齐填充）；增大 `engram_parallel_size` 分摊 HBM，或在排查初始化峰值时核对 `create_shared_handle` 与 `use_cpu_rdma_storage=False` 下的双倍临时显存余量。 |
| **3. Layer 1 / Layer 14 绕过 `mega_mhc` 的性能差异** | `deepinfer/.../v4_modules/hc.py:188-218` 规定只有 `hc_post_intervention is None` 且 `use_mega_mhc`（`hc_mult==4` ∧ `fn.shape[1] % 4096 == 0`）才走单核 `mega_mhc` `[A]`。Layer 1 与 Layer 14 因需在 `hc_post` 后插入 Engram 门控，**必然回退**为拆分核链（激活访存由 `10d` 退化回约 `20d`）；此外非 SM100 CUDA 架构或自定义 `hidden` 不满足整除条件时，**全部 80 个子层**都会静默走回退路径。 | 用 `nsys` / `torch.profiler` 统计单步 `sm100_mega_mhc_impl` 调用次数：V4.1-Flash 正常 Prefill/Decode 应为 **77 次/步**（80 减去 L0/L1/L14 的 Attention 入口）；若少于 77 或为 0，立即检查 `hc.use_mega_mhc`、GPU 架构（`__CUDA_ARCH__ >= 1000`）及是否误传了 `hc_post_intervention`。 |
| **4. Sinkhorn 数值下溢 / `NaN` / `eps` 配置漂移** | `hc_norm_eps`、`hc_pre_eps` 与 `sinkhorn_eps` 均从 `cfg.hc_eps`（`1e-6`）读取；但需警惕两处细节：（a）`mhc_ops.py:90` 签名默认 `repeat=10`，若绕过上层直接单测调用未覆盖为 `20` 会导致双随机收敛偏差；（b）`sm100_mega_mhc_forward.cuh:82,91-96` 首步用 `value * fast_rcp(row_sum) + sinkhorn_eps` 防零行，而后续迭代用 `fast_rcp(row_sum + sinkhorn_eps)`；`engram_gate_fwd` 则依赖 `clamp_min(1e-6)` 防 `sqrt` 导数发散 `[A]`。 | 若出现 `comb_res_mix` 含 `NaN`/`Inf` 或行/列和偏离 `1.0`：先查上游 `x`/`residual` 是否已有 BF16 溢出（`hc_rms_scale` 的 `rsqrtf` 输入极大或全零）；再比对 `sinkhorn_iters` 是否确为 `20`、`sinkhorn_eps` 是否确为 `1e-6`（不可在 FP16/BF16 下置 0）；对反向排查，核查 `engram_gate` 的 `clamp_min(1e-6)` 是否未被裁掉。 |

### 10.2 三阶段源码精读路线

1. **Stage 1（15 min，建立算法与张量直觉）**：按顺序精读 `HF config.json#L128-L144` → `HF inference/engram.py`（压缩 ID、取行号）→ `HF inference/model.py#L350-L365`（投影与门控）→ `HF inference/model.py#L983-L996`（Single-Pass 移位 `pre_mix` 顺序）。目标：闭眼写出 `[2, T, 24]` 与 `[T, 4, 5120]` 的维度流转。
2. **Stage 2（45 min，啃透单卡 Kernel 与内存布局）**：精读 `TileKernels/engram/engram_hash_cuda.py`（`__umul64hi` 无除法取模）→ `DeepGEMM/layout/mega_mhc.cuh`（对照 7.3 节布局图核算 `221 KiB` SMEM）→ `DeepGEMM/epilogue/sm100_mega_mhc_forward.cuh#L76-L108`（手推 `lane ^ 4` 与 `lane ^ 24`）。目标：理解「为何单核只读写 `10d`」及「为何 Sinkhorn 零 SMEM」。
3. **Stage 3（60 min，打通分布式与引擎调度闭环）**：精读 `DeepEP/buffers/engram.py` + `engram_fetch.cuh`（Warp 专职化 + GDAKI 门铃聚合 + LSA 列主序 SF）→ `DeepEP-Ascend/engram_fetch.hpp`（对比 HBM + UB/MTE 双后端差异）→ `DeepInfer/models/deepseek.py#L204-L246` + `v4_modules/hc.py` + `gather_engram_tokens_zos.py`。目标：完整串联 Prefill / ZOS 投机解码 / Ascend 三条执行路径。

---

## 11. 参考文献与跨章索引

### 一手文献与官方仓库
1. DeepSeek-AI. *DeepSeek-V4.1-Flash Technical Report*（本机 `sources/DeepSeek_V41_Tech_Report.txt`）：Sec 1 (p.5), Sec 2.1 (p.7), Sec 2.4.1 (pp.12–13), Sec 2.4.2 (p.13), Sec 2.5 (pp.15–16), Sec 3.1.3 (p.18), Sec 3.2 (pp.18–19), Sec 4.2.1–4.2.2 (p.22). `[B]`
2. Cheng et al. [Conditional Memory via Scalable Lookup](https://arxiv.org/abs/2601.07372)，§2.2–2.5 (`deepseek-ai/Engram`, commit `fb7f84a21f91223715394a33a1dc24bbfb7f788e`, `README.md` & `engram_demo_v1.py`). `[C]`
3. Xu et al. *mHC: Manifold-Constrained Hyper-Connections*, 2026 (`https://arxiv.org/abs/2512.24880`, 报告参考文献 p.43). `[B]`
4. Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash`（commit `314113f8a7dadb388215396ba5fbee2c610a04d6`）. `[A]`
5. `deepseek-ai/TileKernels`（commit `370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18`）. `[A]`
6. `deepseek-ai/DeepEP`（commit `009ee50ae7f076c2e73a15318a4429a442971c5f`）与 `deepseek-ai/DeepEP-Ascend`（commit `f5ea3045ba7f5c181b10f804f1eabd572db7b431`）. `[A]`
7. `deepseek-ai/DeepGEMM`（commit `09e7d8e7edfb12b84042526bff814844b2c1dbbf`）与 `deepseek-ai/DeepGEMM-Ascend`（commit `fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7`）. `[A]`
8. `deepseek-ai/DeepInfer`（commit `cdd32f0ce5827ccdb817745d961d27c5353ec61e`）. `[A]`

### 跨章索引
- 上一章：[第 03 章：MoE 与专家路由](./03_MoE与专家路由.md) — 承接 `mega_mhc` 直出的 `y_routed_sf` / `y_shared_sf` 布局。
- 相关章节：[第 01 章：DeepSeek 模型架构](./01_DeepSeek模型架构.md) — 552B 主干 + 196B Engram 参数总览。
- 相关章节：[第 02 章：CED 与 Attention](./02_CED与Attention.md) — `y_gemm_sf` 列主序输入与 Layer 1/14 位置对照。
- 相关章节：[第 05 章：DSpark 推测解码](./05_DSpark推测解码.md) — 与 `gather_engram_tokens_zos` 双源采集协同。
- 相关章节：[第 07 章：DeepGEMM 源码](./07_DeepGEMM源码.md) — `mega_mhc` 持久化核与 SM100 `tcgen05` 基础设施。
- 相关章节：[第 08 章：DeepEP 源码](./08_DeepEP源码.md) — `EngramBuffer` 与 `NCCL GIN + GDAKI` 通信原语深度解析。
- 相关章节：[第 14 章：分布式推理与通信](./14_分布式推理与通信.md) — 跨节点 RDMA、并行域划分与 EPD 分离协同。
