# 第 04 章 Engram 条件记忆

## 1. Engram 如何记住常见搭配？

**连续几个 token 决定查哪些行，上下文决定把查到的特征加多少。** 这就是 Engram 的「条件记忆」。[原论文 §2](https://arxiv.org/html/2601.07372v1#S2) 把这两步称为检索和融合。[B]

**为什么值得单独查一次表？** V4.1-Flash 把两所学校的名字切成 `上海 | 交通大学` 和 `西安 | 交通大学`。读到「交通大学」时，普通词嵌入只看当前 token，两次取到同一个向量。要分清学校，主干还得把地名和校名组合起来。Engram 可以直接用这两个 token 一起查表，让模型复用训练时学过的校名特征。[A] [B]

**表里存了什么？** 每行是 256 个可训练的数。在同一层，同一个搭配会读到同一组行，训练时的预测误差会通过反向传播调整这些数。推理时表已固定，当前对话不会写回这张表。[A] [B]

**同一个短语有两种意思怎么办？** 把「谈到水果，我首先想到的是苹果」里的「水果」改成「手机」。在「苹果」这个位置，末尾 4 个 token 完全相同。Engram 读到的内容也相同，但之前的注意力层能把话题带进隐藏状态。模型用这个状态调节写入量，这一步叫**门控**。[A]

```widget:engram-lookup
```

**沿着「苹果」这个位置走一遍**

此时模型已经读入「苹果」。Engram 更新的是这个位置的表示，后续网络会用它来预测下一个 token。

1. **定位。** 连续的 $n$ 个 token 组成一个 $n$-gram。以「苹果」结尾的 2、3、4-gram 分别是 `的是 | 苹果`、`想到 | 的是 | 苹果` 和 `首先 | 想到 | 的是 | 苹果`。每个片段在 8 个独立的表区间各取一行。比如把「首先」换成「最后」，前两组可以原样复用，只有 4-gram 的 8 行改变。[A] [D]
2. **组合。** 把 24 行按顺序拼成 `24 × 256 = 6,144` 维向量，再乘一个训练好的矩阵 `wkv`。结果分成 **4 个键 K 和 1 个值 V**。键用来和当前上下文比较，值是准备加进模型的内容。到这里还用不到更早的上下文。[A]
3. **写入。** mHC 让模型同时保留 4 份隐藏状态，叫作 4 条残差流。每条流用自己的状态 $h_i$ 和键 $K_i$ 算出一个标量 $g_i$，再更新为 $h'_i = h_i + g_i V$。四条流共享同一个 $V$，各自决定加多少。随后 mHC 把更新后的流混合，送入本层注意力。[A]

回到「苹果」。两句话在**同一层**得到相同的 $K$ 和 $V$。即使某条流的门值不同，它也只能缩放同一个 $V$，无法把它换成另一条释义。水果和品牌的区别还要靠原有的 $h_i$ 与后续网络表达。这里的门值也不代表「苹果是水果」的概率。

<details class="ch04-note">
<summary>核对例句、分词和行号</summary>

「交通大学」的原始 ID 是 `91413`。用 `上海 | 交通大学` 和 `西安 | 交通大学` 查询 L1 的 2-gram 第 0 号头，命中的行号分别为 `13,018,122` 和 `8,158,503`。行号从 0 开始。这里能验证两组 ID 选中了不同的行，具体学到什么还需分析权重。

例句用 [V4.1-Flash 的 tokenizer.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/tokenizer.json) 编码，不加特殊 token。用 [build_compressed_token_map](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L17-L61) 映射 ID，再用 [NgramHashState.forward](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L159-L184) 计算行号。第 2 节给出「的是 | 苹果」前两个头的算式。[A]

| 改动（每次仅改一处） | 2-gram 改变 | 3-gram 改变 | 4-gram 改变 | 原因 |
| --- | --- | --- | --- | --- |
| 水果 → 手机 | 0 行 | 0 行 | 0 行 | 变化在窗口外 |
| 首先 → 最后 | 0 行 | 0 行 | 8 行 | 仅 4-gram 包含这个位置 |
| 苹果 → 香蕉 | 8 行 | 8 行 | 8 行 | 三个片段都以它结尾 |

以上是本例在 L1、L14 **各自层内**与原句比较的结果。换别的词时还要考虑词表压缩和哈希碰撞。交互示例中的门值按 [Engram.forward](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L350-L365) 的公式演示，输入分数由读者设定。真实分数需要该层的权重和隐藏状态。[A] [D]

</details>

### 1.1 当前对话的信息从哪里来

假设上文说「我们把新产品起名叫青松」，后文问「产品叫什么」。Engram 可以提供「青松」附近常见搭配的特征。要知道**这一次**作者给产品取了什么名字，模型还需要利用本次输入中「起名」与「青松」的关系。四种机制在这里各做一件事。[A] [D]

| 机制 | 如何选择 | 得到什么 |
| --- | --- | --- |
| 输入词嵌入 | 当前一个原始 token ID | 一份基础向量。同一个 token 在不同句子中从同一行起步 |
| Engram | 当前 token 和左侧最多 3 个 token 的压缩 ID 决定行号，隐藏状态决定门值 | 从训练好的参数表取出局部组合特征，按门值加到残差流 |
| 因果自注意力 | 当前查询与可见位置的键计算相关性 | 从这次请求的上下文中组合信息。KV Cache 保存已计算的键和值 |
| MoE | 路由器根据隐藏状态选专家 | 让选中的专家网络对当前状态做变换。主干另有一个共享专家 |

**训练时，地址固定，内容可学。** 假设某个二元组在两个样本里都选中第 $r$ 行。反向传播时，两个样本对这行的梯度会相加，优化器据此更新参数。下一次遇到它，就能直接读到更新后的特征。哈希函数只负责选行，训练还会学习怎样把这些行组合成键和值，以及怎样用当前状态调节它们。一次查表无需搜索相似词，也无需从训练语料中找原句。[A] [B] [D]

**为什么能把表做大？** 对每个文本位置，固定查 $3 \times 8$ 行。如果只增加每个区间的容量，读取次数保持不变。论文中的 $O(1)$ 指固定阶数和头数时，单个位置的寻址开销不随序列长度增长。处理 $T$ 个位置仍需 $24T$ 次逻辑行读取（每层），还要付出投影、门控和数据传输的开销。[B] [D]

回到[全书请求 A](./00B_全栈因果地图与单请求解剖标本.md)。用户换了一张报表截图，最后几个文本 token 没变。即使相应的 Engram 行号相同，也不能据此判断历史 KV 可以复用。前者依赖局部 ID，后者还要检查输入前缀、图像内容、模型版本和位置，见[第 12 章](./12_KVCache与存储系统.md)。

### 1.2 图 8 · 为什么能提前取数，却要等到本层才用

Engram 有两路输入，汇合在门控这一步。**一路是当前位置结尾的短语，另一路是主干已经算出的上下文表示。** 只有第一路能在主干开始计算前确定。图中按一个文本位置、一个 Engram 模块计数。[A]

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

- **进入 L0 之前。** 给定当前这批 token 和最近的历史，两个模块各自的行号都已确定。DeepInfer [一次发起两层的预取](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L204-L246)。每个文本位置每层只取 `24 × 256 B = 6 KiB` 的 FP8 权重，另读 `24 × 8 B = 192 B` 的缩放因子。生成时只能预取已经知道 ID 的位置。[A] [D]
- **到达 L1 或 L14 的注意力入口。** [embed_hook() 等待对应数据就绪](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram.py#L142-L166)，随后做投影，用刚算完的残差流求门值并写回。L1 可借用 L0 的计算时间，L14 可借用 L0 至 L13 的计算时间。数据若仍未到达，这里就会等待。[A] [D]
- **交回 mHC。** [参考实现先改写四条流，再调用当前层](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1252-L1270)。DeepInfer 把这一步放在上一子层的 `hc_post` 与本层的 `hc_pre` 之间，所以这两个注意力入口要拆开执行[下一章图 9](./04B_mHC与Mega-mHC.md)中的融合操作。[A]

<details class="ch04-note">
<summary>两个边界情况 · 句首不够四个 token，或中间夹了一张图</summary>

假设输入是 `甲 | 图像 | 乙 | 丙`。在「丙」处，二元组是 `乙 | 丙`，三元组和四元组分别是 `PAD | 乙 | 丙`、`PAD | PAD | 乙 | 丙`。向左遇到图片或句首，保留已经读到的文本，更早的位置补 PAD。正常的 Prefill / Decode 分界会保留历史，不会自动补 PAD。[A]

如果**当前位置本身是图像**，HF 参考路径使用补齐后的索引并用 `token_mask` 把四个门置零。DeepInfer 的 [CUDA 哈希核](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_hash_cuda.py#L42-L71) 对图像位置输出 `-1`，使 [DeepEP 跳过相应权重请求](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L133-L155)。两条路径都让图像位置的残差原样通过 Engram。[A]

</details>

## 2. 从四个 token 算出 24 个地址

### 2.1 压缩 ID 和截断历史

模型主干仍使用原始的 129,280 个 token ID。Engram 另建一份按原始 ID 查找的映射 $c$。多个原始 ID 可以指向同一个压缩 ID。例如分词器把 `The` 和 `THE` 分别编码为 `671` 和 `20852`，两者都映射到 `237`。当其余位置也相同时，两个写法可以共享训练信号。逐 token 映射保留位置，**分词边界不同的两串文本仍可能查到不同的行**。[A] [D]

[压缩映射的实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L17-L61) 逐个解码，再做 Unicode 规范化、去重音、小写化和空白整理。半个 UTF-8 字符会回退到原始 token 字符串，单空格会临时用哨兵保护。最后得到 99,092 个 ID。这个大小还决定哈希乘子的取值范围，所以加载时要核对 `engram_compressed_vocab_size`。[A]

[模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L131-L144)将原始 PAD 设为 2，查表时使用它映射后的压缩 ID。`-1` 是图像哨兵。缓存分块和图像边界有不同语义，前者要保留足够的左侧历史，后者阻断跨图搭配。

假设四个连续 token 为 `甲 | 乙 | 丙 | 丁`，在「丁」前划分批次。如果第二块首位读出的四元组变成 `PAD | PAD | PAD | 丁`，即使新块内部的哈希全对，分块结果也可能与整段计算不同。逐行核对时，从边界往后查三个文本位置，第四个位置起，一个完整的四元组已经落在新块内。这个范围只约束**哈希地址本身**，前序差异仍可通过主干影响更后面的隐藏状态。[D]

### 2.2 多头如何处理冲突

给每个四元组分配一行需要 $99092^4 \approx 9.6 \times 10^{19}$ 行。V4.1-Flash 把每种长度的组合映射到 8 个区间，每个区间约 1,600 万行。**同一层、同一阶先算一次混合值，再用 8 个不同的素数分别取余。** 每个余数加上所属区间的起点，才是这一层表中的行号。8 个头全部读取，按固定顺序拼接。[A]

用两个小整数看一次碰撞。假设两个片段的混合值是 12 和 17。第一个头有 5 行，两者取余都是 2，共用一行。第二个头有 7 行，余数分别为 5 和 3，加上起点 5，得到第 10 行和第 8 行。这样即便第一个头相同，拼起来的特征仍有机会区分两个片段。[D]

多个头共享同一混合值。若两个片段在取余前就已经得到相同的值，同阶的 8 个头都会相同。**门控只看当前流和查表特征的匹配程度**，它拿不到碰撞标签，无法保证把冲突的内容都滤掉。精确算式见下一节。[A] [D]

### 2.3 逐项复算真实行号

用 $T$ 表示实际送入查表路径的行数。等长 Prefill 时为 $B\cdot L$，打包时按各条序列送入的行数求和，Decode 时也要计送检的草稿行。模型配置给出 `hc_mult` $= n = 4$，`hidden_size` $= d = 5120$，`max_ngram_size` $= M = 4$，`n_heads` $= H_e = 8$，`head_dim` $= d_e = 256$，每层哈希列数 $C = (M-1) \cdot H_e = 24$。

在 $\ell\in\{1,14\}$ 层，从位置 $t$ 向前收集压缩 ID $(x_t,x_{t-1},x_{t-2},x_{t-3})$。遇到句首或图像时，从该回看距离开始改填 $c(2)$。用 $m_r$ 表示距离 $r$ 的乘子，$p$ 表示每个区间的素数长度，$\oplus$ 是逐位异或。

$$
h^{(\ell, k)}_t = \bigoplus_{r=0}^{k-1} \left(x_{t-r} \cdot m^{(\ell)}_r\right), \quad k \in \{2, 3, 4\}
$$

$$
\text{idx}^{(\ell, k, j)}_t = \left(h^{(\ell, k)}_t \bmod p^{(\ell, k, j)}\right) + \text{offset}^{(\ell, k, j)}, \quad j \in \{0, \dots, 7\}
$$

- TileKernels 使用 `uint64` 乘法与 `__umul64hi` 快速取模 [A]。在 `HF` 中 `rolling` 沿 `i = 1..3` 递增 XOR，每步产出对应 $(i+1)$-gram 的哈希值 [A]。
- **HF 的形状。** `input_ids [B, L]` $\to$ `compressed [B, L]` $\to$ `tokens [B, L, 4]` $\to$ `hash_ids [B, L, 2, 24]`（`DeepInfer` 布局为 `[2, T, 24]` `int32`）。

**算出头两行。** 取开头原句「谈到水果，我首先想到的是苹果」，看 L1 的 2-gram。按文本顺序，`首先 | 想到 | 的是 | 苹果` 的原始 ID 是 `7346, 7608, 3115, 19416`，压缩后是 `6111, 6320, 2644, 15453`。哈希乘子从当前位置往左用，先处理「苹果」，再处理「的是」。[A]

```python
# L1 的前两个位置乘子。^ 是按位异或，% 是取余。
mix = (15453 * 76632096046245) ^ (2644 * 4839876093313)
row_0 = mix % 16000057               # 15,635,797
row_1 = 16000057 + (mix % 16000079)  # 28,568,177
```

第 0 号头的区间从 0 开始，第 1 号头的区间从第 `16,000,057` 行起算。继续把「想到」对应的乘积异或进 `mix`，就得到 3-gram 的混合值，再加入「首先」就得到 4-gram 的混合值。各层从自己的第 0 行算偏移。L14 有独立的乘子、素数和表权重，不能直接沿用 L1 的行号。[A]

[乘子生成](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L64-L83) 使用 `10007 × layer_id` 作种子，每层按回看距离生成 4 个奇数，限制乘积不超出 int64 范围。[区间分配](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L103-L126) 从 16,000,000 起依次取未使用过的素数。第 4 节列出全部 48 个区间的长度。[A]

### 2.4 先对齐 HF 参考实现，再看快速取余

沿 [`NgramHashState.forward`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L159-L184) 读下去。先看 `blocked` 为什么沿回看方向累积，再看 `rolling` 如何复用较短片段已经算过的乘积。下面保留参考实现的主要操作并加注释 [A]。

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

    # 逐阶滚动 XOR 混合，第 i 步结束时 rolling 恰好是 (i+1)-gram 的哈希
    products = tokens.unsqueeze(2) * self.multipliers             # [B, L, n_engram_layers=2, 4]（奇数 int64 乘子，无溢出）
    rolling, hashes = products[..., 0], []
    for i in range(1, self.layout.max_ngram_size):                # i = 1 (2-gram), 2 (3-gram), 3 (4-gram)
        rolling = torch.bitwise_xor(rolling, products[..., i])
        hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])  # 分别对 8 个互异素数取模，形状 [B, L, 2, 8]
    return torch.cat(hashes, dim=-1) + self.offsets               # [B, L, 2, 24] 加上互不重叠的分桶偏移
```

对照 [TileKernels 的 CUDA 实现](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_hash_cuda.py#L10-L75)。外层已经整理好回看的 ID，核可以直接对 24 列分桶。固定的除数可以提前计算倒数，运行时用高位乘法估算商，再校正余数。

设混合值 $x<2^{64}$，除数为 $p$。令 $\mu=\lfloor(2^{64}-1)/p\rfloor$，估计商为 $q=\lfloor x\mu / 2^{64}\rfloor$。因为 $0<2^{64}/p-\mu\le 1$，取整前两个商相差不到 1，$q$ 至多比真商少 1。因此 $x-qp$ 在 $[0,2p)$，若达到 $p$ 就减一次。这里的 $p$ 约 1,600 万，最终余数能放进 32 位，核可以用低 32 位做最后的减法 [D]。

<details class="ch04-note">
<summary>精读快速取余核，检查图像哨兵、乘积高位和分桶偏移</summary>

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
    T.fill(output_local, -1)                                      # 图像 token 填 -1，下游 fetch 核直接跳过 RDMA GET。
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

</details>

## 3. 用四个门把特征写回主干

### 3.1 从分片到一次投影

每个头读一行参数。下式用 $T^{(\ell)}$ 表示该层的嵌入表。每 32 个 FP8 元素共用一个缩放因子，反量化后按阶数、头号拼接。这里没有对 24 行做 softmax 或加权平均。

$$
E^{(\ell)} = \text{Concat}_{k, j}\left(\text{DeqFP8}\left(T^{(\ell)}[\text{idx}^{(\ell, k, j)}]\right)\right) \in \mathbb{R}^{T \times (24 \times 256)} = \mathbb{R}^{T \times 6144}
$$

$$
[K^{(\ell)},\; V^{(\ell)}] = E^{(\ell)} W_{\text{kv}}^{(\ell)\top}, \quad W_{\text{kv}}^{(\ell)} \in \mathbb{R}^{(n+1)d \times C d_e} = \mathbb{R}^{25600 \times 6144}
$$

其中 $K^{(\ell)} \in \mathbb{R}^{T \times 4 \times 5120}$（每个残差流独立 key），$V^{(\ell)} \in \mathbb{R}^{T \times 5120}$（4 条流共享 value）[A]。

把一次实际前向拆成四个检查点。第一个维度 $T$ 永远用本次参与计算的行数。多条变长请求打包时，要把各请求的实际行数相加。

| 检查点 | 每个位置的形状 | 需要保持的顺序 |
| --- | --- | --- |
| 某层的地址 | `[24]` | 2、3、4-gram，各 8 个头 |
| 返回的行 | `[24, 256]` | 网络完成顺序可以不同，落到的槽号必须对应 |
| 投影输入 | `[6144]` | 相邻 256 个数仍属于同一哈希头 |
| 投影输出 | `[5, 5120]` | 前四份是键，第五份为共享值 |

两条实现可以得到相同形状，却在不同地方反量化。[HF 的分片嵌入](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L296-L325) 把非本地索引临时置零，查出数据与缩放后反量化成 BF16，把不属本卡的向量清零，再用 AllReduce 汇合。若漏掉清零，其他卡会把本地第 0 行混进答案。DeepInfer 的 [`fetch`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram.py#L233-L253) 设置 `use_tma_aligned_col_major_sf=True`，让接收端按后续算子所需的缩放布局准备数据。[A]

### 3.2 点积要在哪个维度上归一化

令 $w_{i,j}$ 为 `q_weight` 与 `k_weight` 在流 $i$、分量 $j$ 上的乘积。HF 直接计算这项，DeepInfer 在初始化时合并成 `weight_fused` [A]。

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

- **归一化范围。** `rstd` 按 `(token, hc_copy)` 沿 `dim=5120` 独立计算。四条流各有一组统计量 [A]。
- **从分数到门值。** 先对分数的绝对值取平方根，再用 `copysign` 恢复原来的正负号，最后交给 sigmoid。较大的分数会被压缩。`clamp_min(1e-6)` 给开方设下限，所以 $s=+0$ 时得到 $\sigma(0.001)\approx 0.50025$。图像掩码在最后把门值置零。$\varepsilon$ 则用在上面的 RMS 归一化中，两处用途不同。[A] [D]
- **四个门各自生效。** 假设四条流算出的分数是 $[4,1,-1,-4]$，开方后是 $[2,1,-1,-2]$，门值约为 $[0.881,0.731,0.269,0.119]$。若共享值 $V$ 的某个分量是 2，这个分量在四条流上分别增加约 $1.762,1.462,0.538,0.238$。四个门无需加起来等于 1。这是算例，未使用模型权重。[D]
- **每行的形状。** `h [T, 4, 5120]`，`K [T, 4, 5120]`，`V [T, 5120]` $\to$ `dot/gate [T, 4]` $\to$ `out [T, 4, 5120]`。

为什么要看四个门？把某一条流的 $h$ 乘正数 10，忽略 RMS 的小量，这条流的点积放大 10 倍，逆 RMS 恰好缩小为原来的十分之一。其他三条流的门值没有理由变化。如果实现误把四条流放在一起求 RMS，这个微小实验就能检出不应有的耦合。检查的是归一化点积和门值，残差 $h'$ 本身当然会变 [D]。

### 3.3 参考实现和融合核怎样对照

[HF 前向](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L350-L365) 展开了每一步。下面的两个 `unsqueeze` 分别给四个门增加尾维、给共享值增加流维。乘法得到四条流的增量，最后一次类型转换决定残差的舍入位置 [A]。

```python
def forward(self, x: torch.Tensor, hash_ids: torch.Tensor, token_mask: torch.Tensor | None = None) -> torch.Tensor:
    kv = self.wkv(self.embed(hash_ids).flatten(-2))               # 查表 [B,L,24,256] -> flatten [B,L,6144] -> 投至 [B,L,25600]
    key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)  # 4 条流各自独立 key，共享一份 value
    key = key.float().unflatten(-1, (self.hc_mult, self.dim))     # [B, L, 4, 5120] 升精度 FP32 防 RMS 溢出
    weight = self.q_weight.float() * self.k_weight.float()        # 推理期固定的可学习权重乘积，DeepInfer 初始化时融合
    h, eps = x.float(), self.eps
    # 按最后一个维度 dim=5120 对每条残差流独立做 RMS 归一化
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (h * weight * key).sum(-1) * rstd * self.dim**-0.5      # [B, L, 4]
    # 带符号平方根压缩，匹配训练核。clamp_min(1e-6) 防零点导数发散
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
    if token_mask is not None:
        gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)     # 图像位置门控归零，原样透传
    return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)  # 写回 [B, L, 4, 5120]
```

[DeepInfer](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram.py#L130-L166) 在初始化时合并两个权重，运行时先调用本层 `embed_hook()`，再做投影和 `engram_gate_fwd`，设置 `inplace=True`、`save_for_backward=False`。做 A/B 对照时先复制输入或在核启动前保存摘要，否则“前”和“后”可能是同一块已更新的显存。对照 [TileKernels 门控](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_gate_fwd_cuda.py#L15-L214) 时，先比较原始键和值，再看归一化因子、带符号分数和最终写回。

## 4. 196B 放在哪里，一次实际读多少

### 4.1 分清表参数与投影参数

[技术报告第 13 页](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=13) 将表规模概述为 196B，分到从 0 编号的 L1 和 L14，选层时考虑了训练流水线的内存均衡 [B]。先用 $2\times3\times8\times16{,}000{,}000\times256$ 估算，结果约 196.61B。要核对 checkpoint，必须回到各头真实的素数桶长度。

<details class="ch04-note">
<summary>复算两层共 48 个区间，核对逐层总行数</summary>

下面是按 [HF 分桶规则](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L103-L126) 生成的区间。每个大小都大于 16,000,000，两层之间也不重复 [A][D]。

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

在本书仓库根目录运行这段纯 Python，核对结果与 `config.json`。它不读取模型权重。

```python
import json
from math import isqrt
from pathlib import Path

cfg = json.loads(Path("sources/hf_v41_flash/config.json").read_text())["text_config"]
size = (cfg["engram_max_ngram_size"] - 1) * cfg["engram_n_heads"]
p = cfg["engram_vocab_size"]
primes = []
while len(primes) < size * len(cfg["engram_layer_ids"]):
    p += 1
    if all(p % j for j in range(2, isqrt(p) + 1)):
        primes.append(p)
rows = [sum(primes[i:i+size]) for i in range(0, len(primes), size)]
assert rows == cfg["engram_num_embeddings"] == [384006168, 384016682]
print(sum(rows) * cfg["engram_head_dim"])
```

</details>

- 总嵌入行数为 $384,006,168 + 384,016,682 = \mathbf{768,022,850}$ 行
- 嵌入表参数量为 $768,022,850 \times 256 = \mathbf{196,613,849,600}$（**196.61B**）
- 单层 `wkv` 投影参数为 $6144 \times (5 \times 5120) = 157,286,400$
- 单层 `q_weight + k_weight`为 $2 \times 4 \times 5120 = 40,960$
- 两层非嵌入参数合计为 $2 \times (157,286,400 + 40,960) = \mathbf{314,654,720}$（**0.31B**）
- **Engram 总参数量**为 $196,613,849,600 + 314,654,720 = \mathbf{196,928,504,320}$（约 **196.93B**，含投影和门控权重。报告按 **196B** 概述规模 [B]）

[第 01 章](./01_DeepSeek模型架构.md)的主干总数已经包含投影与门控。把模块单独记为 196.93B 有助于核对权重文件。要算整网参数时，在该口径的主干上只加表本身的 196.61B。两张表相差 10,514 行，按容量大致均分足以描述架构，分片必须使用精确行数。

### 4.2 从全表算到单卡

按两张 FP8 表加每 32 个数一个 UE8M0 缩放因子，权重为 $196{,}613{,}849{,}600$ B，缩放为 $768{,}022{,}850\times8=6{,}144{,}182{,}800$ B。两者合计约 **188.83 GiB**，其中主表约 183.11 GiB，缩放约 5.72 GiB。这是全表逻辑量，尚未切分和对齐。[A][D]

[DeepInfer 的参数切分](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram_parameters.py#L16-L40) 按层独立计算。若 Engram 并行组大小为 $p$，把原行数 $R$ 向上补到 $\operatorname{lcm}(256,p)$ 的倍数，再除以 $p$。以 ENP8 为例。

| 层 | 原行数 | 对齐后 | 每个 rank |
| --- | ---: | ---: | ---: |
| L1 | 384,006,168 | 384,006,400 | 48,000,800 |
| L14 | 384,016,682 | 384,016,896 | 48,002,112 |

第 2 节的 15,635,797 号行由 ENP 组内 rank 0 持有。如果要找 L1 的第 60,000,000 行，则 `divmod(60000000, 48000800)` 得到组内 rank 1，局部行号 11,999,200。还需通过进程组映射才能确定物理设备。L14 要换用自己的分片长度。

- **NVIDIA 在线服务示例。** [主表分配](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/parallel_utils/userbuffer.py#L132-L171) 默认选主机 RDMA 存储，ENP8 每 rank 主表约 **22.89 GiB**。缩放因子由 [DeepEP 按本地高速域](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/csrc/buffers/engram.hpp#L90-L149) 分片。若这八张卡同域，缩放约 0.72 GiB/卡。若 ENP 跨域，核对 `num_nvl_ranks` 和 `num_rdma_ranks`，不能直接把缩放总量除以 ENP。
- **Ascend 示例。** [环境变量解析](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L152-L156) 强制设备驻留。[Ascend 分配器](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/buffers/engram.py#L98-L137) 分开核算表值、接收区与缩放。ENP8 给出 $(48{,}000{,}800+48{,}002{,}112)\times264$ B，权重和缩放约 **23.60 GiB/卡**，还要另算接收区、初始化临时量和分配对齐。
- **训练与 RL rollout。** [报告 §3.1.3](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=18) 描述训练按行切分、优化器状态再分片。RL rollout 为减轻宿主机内存压力和碎片风险，把表留在 GPU。这个部署选择依赖工作负载 [B]。

在 [Lab 2](#lab:kvcalc) 选择昇腾 P8，对照 Engram 设备用量。再固定 EP，单独改变 ENP，检查路由专家和查表参数是否走了各自的分母。

### 4.3 单行 264 B，哪个数用来算网络载荷

```layout:engram
┌──────────────────────────────────────────────────────────────────────────────┐
│                 Engram 单行逻辑记录：head_dim = 256 (总计 264 B)             │
├───────────────────────────────────────────────────┬──────────────────────────┤
│  FP8 E4M3 向量权重：256 × 1 B = 256 B             │  UE8M0 缩放因子：8 B     │
│  [e0 e1..e31][e32..e63] ... [e224..e255]          │  [s0 s1 s2 s3|s4..s7]    │
│  └─ block 0 ┘└─ block 1┘    └─ block 7 ─┘         │  每 32 个 FP8 共享 1 B   │
├───────────────────────────────────────────────────┼──────────────────────────┤
│  驻留：CPU Host DRAM (默认, 183.11 GiB / 2 层)    │  驻留：GPU HBM (按域分片)│
│  通路：Issue Warp -> NCCL GIN + GDAKI RDMA GET    │  通路：SF Warp -> NVLink │
│  对齐：行切分按 lcm(256, engram_parallel_size)    │  打包：CUDA  2×int32 / 行│
│  Ascend 特例：FORCE_GPU_STORAGE=True -> 全入 HBM  │       Ascend 4×int16 / 行│
└───────────────────────────────────────────────────┴──────────────────────────┘

单个文本位置的逻辑用量（每阶 8 头，2、3、4 三阶共 24 行）
  • 单层权重 = 24 × 256 B = 6,144 B  (flatten -> [T, 6144])
  • 单层 SF   = 24 ×   8 B =   192 B  (按 TMA 对齐列主序直写 fetched_sf)
  • 单层总计 = 24 × 264 B = 6,336 B  |  两层合计 (L1+L14) = 12,672 B / token

fetched_sf 接收区列主序写入示意（engram_fetch.cuh:239）
  word_idx = i * kNumPacksPerVec + j       (stride = sf_hidden_stride)
  ┌────────────┬────────────┬────────────┬────────────┐
  │ word_0 (T0)│ word_0 (T1)│ word_0 (T2)│   ...      │  <- 连续内存供 TMA 异步加载
  ├────────────┼────────────┼────────────┼────────────┤
  │ word_1 (T0)│ word_1 (T1)│ word_1 (T2)│   ...      │  <- 按 word_idx 跨 sf_hidden_stride
  └────────────┴────────────┴────────────┴────────────┘
```

一行的逻辑数据量是 264 B。默认主机表路径上，权重 GET 的行宽是 **256 B**，还有 8 B 缩放从设备侧读取。每个文本位置的 48 行共 12 KiB 主表权重与 384 B 缩放。若 [请求 A](./00B_全栈因果地图与单请求解剖标本.md) 在本轮只处理新增的 8,192 个位置，假设整段 1,024 个图像位置都带图像掩码，其余 7,168 个位置查表，两层就有 344,064 次逻辑选行，共 **84 MiB 权重和 2.625 MiB 缩放**。若换成 8,192 个纯文本位置，则为 96 MiB 和 3 MiB [D]。

这些数便于核对输入行数，跨机流量还需看行的归属、重复请求是否合并、实际传输协议及本机命中。图像位置即使跳过取数，也可能仍占用批处理缓冲区。依据 `images_seq_mask` 的实际计数验算，不要直接把视觉编码器输出的 1,008 个内容向量当成图像位置数。

## 5. 从取数请求追到第一次等待

### 5.1 DeepEP 的两个工作组

在[请求追踪 S4](#lab:tracer@S4) 暂停。沿 [DeepInfer 的预取](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L204-L246) 追到 [`EngramRuntime.fetch`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram.py#L233-L253)，同一批的两个层各有一个消费钩子。CUDA 通信缓冲 [建链时](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/engram.py#L63-L100) 指定 NCCL GIN 的 GDAKI 后端。函数中的 `NCCL_GIN_TYPE=3` 用在创建该通信器的局部覆盖范围内。[A]

沿 [`engram_fetch_impl`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L80-L251) 看两个并行角色。

1. **Issue warp 提交权重读取。** 先用 `ballot` 找到属于当前 peer 的 lane，再用 `popc` 计算写入队列的位置。把全局行号与目标槽号放在一起，行可以按归属发送，到达时仍知道放在哪里。
2. **SF warp 取缩放。** 读取同一行号，算出本地高速域内缩放分片与局部偏移。用 LSA 指针取出两个 32 位字，按 TMA 组织目标步长，给后续矩阵乘准备好列主序布局。

<details class="ch04-note">
<summary>展开队列与缩放写入的 C++ 摘录</summary>

以下节选略去中间分支，保留核对下标所需的变量。

```cpp
if (warp_idx < kNumIssueWarpsPerSM) {
    // Issue warp 通过 NCCL GIN + GDAKI 发起单边 RDMA GET 读取 CPU/GPU 上的 FP8 权重
    ...
    const auto peer_mask = __ballot_sync(0xffffffffu, belongs_to_peer);  // Warp 内投票筛选归属本 RDMA peer 的请求
    if (belongs_to_peer) {
        const auto pending_idx = (pending_head + num_pending_requests +
                                  __popc(peer_mask & lower_lanes_mask)) & (2 * kWarpSize - 1);
        warp_pending_requests[pending_idx] = (static_cast<int64_t>(global_idx) << 32) | entry_idx;
    }
    __syncwarp();
    num_pending_requests += __popc(peer_mask);
    if (num_pending_requests > kWarpSize) {                        // 严格大于 32 才发前 32 项
        issue_batch(kWarpSize);                                    // 聚合一批再提交，留最后一批带结束标记
        pending_head ^= kWarpSize;
        num_pending_requests -= kWarpSize;
    }
    // ... 每层结束后，由最后到达 issue_counter 的 warp 统一调 gin.flush_async(..., request_ptr)
    //     将完成凭证写入 last_gin_requests，供 engram_fetch_wait_impl 稍后精确等待
} else if constexpr (kNumSFPacks > 0) {
    // SF warp 经本域指针读取分片中的 UE8M0 缩放因子
    const auto global_idx = __ldg(indices + layer_idx * num_entries + entry_idx);
    if (global_idx < 0) return;                                    // 图像 token 哨兵直接跳过
    const auto* sf_shard = gin.get_data_ptr<ncclTeamTagLsa>(const_cast<sf_pack_t*>(sf_shards), sf_shard_idx);
    const auto* src = reinterpret_cast<const uint64_t*>(sf_shard + sf_row_idx * kNumSFPacks);
    ...
    // 直接按 TMA 对齐的列主序布局写入 fetched_sf，零额外转置 kernel。
    dst[(i * kNumPacksPerVec + j) * sf_hidden_stride] = reinterpret_cast<const sf_pack_t*>(&values[i])[j];
}
```

</details>

注意提交条件严格为 `num_pending_requests > 32`。若正好有 32 个，先留作最后一批，循环结束后带结束标记发出。多个 warp 共用一个 peer/context 时，[最后到达者](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L159-L206) 汇总并 `flush_async`。这一步得到完成凭证。到 [`gin.wait`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch_wait.cuh#L11-L28) 返回后，对应读者才能使用结果。更多通信细节见[第 08 章](./08_DeepEP源码.md)。

### 5.2 已发出、已就绪和实际等待

记录某一层的就绪时刻 $t_r$ 和消费者若无需等待就会到达的时刻 $t_c$。在其他依赖都已满足的前提下，暴露的等待是 $\max(0,t_r-t_c)$。假设 L1 在 90 μs 到达，L14 在 700 μs 到达，对应数据分别在 120 μs 与 400 μs 就绪，则 L1 等 30 μs，L14 无需等待。这里计时原点相同，数值只作演练 [D]。

再估一次量级。按每卡 64 条、每条 4 个文本查询位置，每层有 $256\times24=6144$ 次逻辑查表。假设全部变成一次一行、经过同一瓶颈的独立远程读，按 45 Mpps 处理，所需约 136.5 μs。这个速率来自[理论配置函数](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/engram.py#L134-L148)的一个分支，同处还给出 90 Mpps 的另一分支。两个常数都不能代替实际网卡测量。[A][D]

实测时把哈希计算、GET 提交、等待返回、投影、门控各打一个标记。若预取提早了，但等待没有变短，检查是否与其他网卡任务争用，或当前层是否也提前到达。若等待已经为零，下一步应比较投影或整体关键路径，见[第 13 章](./13_GPU硬件执行原理.md)。

### 5.3 草稿被拒绝后，从哪里继续取四元组

ZOS 可以在 CPU 尚未完成上一轮收尾时准备新一轮。[GPU 侧采集核](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/gather_engram_tokens_zos.py#L41-L74) 同时处理延续序列与新序列。它读取当前行所在序列的 `remap`。非负值指向上一批中的行，负值表示从 fresh 数据起步。[A]

现在令 `nextn=3`，上一轮接受 1 个草稿，`window_size=8`。为说明下标，假设历史窗口从左到右是 `H0 … H7`。核算出 `nr=3−1=2`，`base=8−2=6`。当前块头两项为 `Q0,Q1`，以下按核实际读取的方向，从当前位置向左列出 [D]。

| 查询行 | 回看 0 | 回看 1 | 回看 2 | 回看 3 |
| --- | --- | --- | --- | --- |
| `j=0` | Q0 | H5 | H4 | H3 |
| `j=1` | Q1 | Q0 | H5 | H4 |

若仍从 H7 开始取历史，被拒绝的两个试探位置就进入了新一轮条件。若 H5 是图像，`j=1` 应读到 `Q1, Q0, PAD, PAD`。即使最后输出 ID 恰好不变，错误地址也会破坏固定轨迹对照。

<details class="ch04-note">
<summary>逐行核对 remap、拒绝数、查询块和左侧历史的下标</summary>

```python
with T.Kernel(n_seq, threads=32) as seq_idx:
    T.pdl_sync()
    sq = seqlens_q[seq_idx]                                        # 当前步本序列的实际 query 数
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
                        if pidx >= 0:                              # 延续序列从上步 GPU 输出 token 直接查 lookup_table
                            token = lookup_table[prev_sampled_token_ids[pidx]] if c == 0 else lookup_table[prev_predict_token_ids[pidx, c - 1]]
                        else:                                      # 新序列读取 CPU 预压缩好的 curr_fresh
                            token = curr_fresh[seq_idx, c]
                    else:                                          # 落在历史滑动窗口内
                        token = win_compressed[seq_idx, base + j - r]
                    if token == image_sentinel:                    # 遇图像哨兵 -1，从这里开始填 PAD
                        hit_image = True
                        out_ngram_token_ids[q_off, r] = engram_compressed_pad_token
                    else:
                        out_ngram_token_ids[q_off, r] = token
```

</details>

真实形状和入参见 [`prepare_tensor_input_zos`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/input_metadata/prepare_tensor_input_zos.py#L250-L284)。生成时每一步还要区分已确认 token、正在验证的试探位置和预留容量。这个区别将在[第 05B 章](./05B_DSpark运行时与调度.md)和[第 11 章](./11_DeepInfer推理引擎.md)继续使用。

## 6. 一行表参数怎样学到东西

### 6.1 两次命中同一行，梯度送到哪里

设两次查表都命中行 $r$，经投影和门控反向后，该行第 0 个分量收到 $+0.7$ 与 $-0.2$ 的梯度。固定损失分母，不计其他样本，就应向拥有该行的 rank 汇总 $+0.5$。如果第二次写入覆盖第一次，只会留下 $-0.2$。这条规则也适用于碰撞，只要参数地址相同，两个语境的梯度就更新同一个参数。[D]

[报告第 18 页](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=18) 介绍了训练流水线的安排。一个阶段开始处理微批前就可以为本地整批预取表行。反向先缓冲梯度，在主干反向之后送回各自行拥有者。图文训练可利用视觉前向和反向覆盖这两段通信。进一步分片的是优化器状态，不能把所有查表 rank 都算成独立数据副本。[第 19B 章](./19B_分布式训练基础设施.md) 继续讨论交接与同步 [B]。

### 6.2 两个 Sinkhorn 的目标各是什么

对 196,613,849,600 个表元素，每多存一份 FP32 状态，未分片的总存储就增加约 732.4 GiB。这是报告考虑减少 Adam 额外状态的一个动机。[原版演示代码](https://github.com/deepseek-ai/Engram/blob/fb7f84a21f91223715394a33a1dc24bbfb7f788e/engram_demo_v1.py#L1-L422) 还使用短因果卷积，V4.1-Flash 出于推理系统复杂度考虑移除了该部分。训练时，表的更新引入动量与 Sinkhorn 平衡，投影层的线性变换参数用 Muon。[报告 §2.4.2、§2.5](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=15) [A][B][D]

[算法 1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=16) 先计算 $M_t=\beta M_{t-1}+(1-\beta)G_t$ 和 $\hat G_t=\beta M_t+(1-\beta)G_t$。对 $m$ 行、$n$ 列的更新矩阵，先按行范数阈值屏蔽极小行，再交替对行、列做 $\ell_2$ 归一化，奇数步处理行，偶数步处理列，最后一步落在行上。乘 $\sqrt n$ 将单位行范数换成单位行 RMS。用 $D_r,D_c$ 表示行列缩放，对保留的方向希望近似满足 [B]

$$
\Delta_t = \sqrt{n}\, U^{(K)} = \sqrt{n}\, D_r \hat{G}_t D_c, \quad \frac{1}{n}\sum_{j=1}^n (\Delta_t)_{ij}^2 \approx 1, \quad \frac{1}{m}\sum_{i=1}^m (\Delta_t)_{ij}^2 \approx 1
$$

[训练配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=22) 取 $\beta=0.95$、$K=11$、$\tau=10^{-3}$、$\varepsilon=10^{-20}$。先用动量修正后的行范数和全体行的平均范数比较，若 $\rho_i\leq\tau\bar\rho$ 则屏蔽该行。若某行本步未命中，仍可能有历史动量，不能只凭当前查表记录判断是否屏蔽。学习率修正因子 $\gamma=0.18$，报告还对 Engram 学习率做了 5 倍缩放 [B][D]。

取一个二维更新行 $(3,-4)$，单次行归一后为 $(0.6,-0.8)$。如果此时就是最后一步，乘 $\sqrt 2$ 后，其平方均值恰好为 1。负号仍在。下一章 mHC 的 Sinkhorn 作用于四条残差流之间的**非负权重**，目标是行和、列和接近 1，推理前向也要执行。两者不能互相替换。完整优化器和小矩阵算例见[第 19 章](./19_训练架构与异步后训练基础设施.md)。

<details class="ch04-note">
<summary>读 TileKernels 的行归一与列统计融合</summary>

[行缩放核](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_cuda.py#L117-L139) 记录缩放向量。线程块完成一行归一化时，顺手累加该行对列平方和的贡献。后续再归约各块写出的部分和，减少反复写整张矩阵的开销。[A]

```python
rows_per_cta = T.ceildiv(num_rows, num_ctas)
for row in T.serial(
    T.min(rows_per_cta * pid, num_rows),
    T.min(rows_per_cta * (pid + 1), num_rows),
):
    row_scale_var = row_scale[row]                                # 用一维缩放向量减少整表写回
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
        col_acc_frag[col] += x_frag[col] * x_frag[col]            # 同一趟内顺手累加该 CTA 的列平方和部分和。
T.copy(col_acc_frag, col_sumsq_partial[pid, :], disable_tma=True) # 输出 [num_ctas, head_dim] 给后续确定性归约核
```

</details>

## 7. 从一次异常反查源码

### 7.1 从症状选择对照

| 现象 | 第一个实验 | 继续追查 |
| --- | --- | --- |
| 同义写法查到不同的行 | 打印原始分词边界和压缩 ID | 原始 token 个数变了，局部窗口也会变 |
| 分块后只在首几行开始不同 | 固定输入与位置，比对切点后 3 行的四元组 | 历史窗口、拒绝数、`remap` |
| 图文混排时地址错误 | 打印每个回看位置的图像哨兵和 PAD | 当前图像位置的门与后续文本的回看分别验证 |
| 地址一致，残差却不同 | 比较 24 个槽的原始数据、缩放、K/V、四个门值 | 检查行顺序、每 32 个值的缩放和归一化轴 |
| 合成压测均衡，业务仍有热点 | 保存自然输入的逐分片直方图，和合成输入对照 | 统计远端请求、最慢分片和首个等待的层 |
| 设备显存超过预期 | 对比初始化峰值和稳态，分别列主表、SF 和接收区 | ENP 分片、域内复制、强制设备驻留 |

**一个容易漏掉的测试条件。** [DeepInfer 创建合成 ID](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram.py#L176-L190) 后，在 [非 Prompt 分支](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram.py#L233-L248) 可将原本的 n-gram 输入替换为按 rank 生成的随机 ID。启用 `DEEPINFER_FORCE_LOAD_BALANCE` 的压测不足以验收自然语料的行号、输出质量或热点分布。见[第 15B 章](./15B_基准测试与复现.md) [A]。

### 7.2 固定版本的代码入口

先对照 HF 的 ID 和门值，再沿引擎钩子读到库实现。以下按各自仓库归类，Demo 只用于理解早期设计 [A]。

| 模块 | 固定版本 | 建议核对 |
| --- | --- | --- |
| 模型配置 | [HF config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L131-L144) | 声明 8 项 `engram_*` 超参 |
| HF 哈希与布局 | [HF inference/engram.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L1-L184) | 压缩词表、素数分桶、`NgramHashState` |
| HF 模块 | [HF inference/model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L296-L366) | `ParallelEngramEmbedding`（FP8 分片）+ `Engram` 门控 |
| 官方 Demo | [Engram engram_demo_v1.py](https://github.com/deepseek-ai/Engram/blob/fb7f84a21f91223715394a33a1dc24bbfb7f788e/engram_demo_v1.py#L1-L422) | 含 `ShortConv` 的原版教学实现 |
| TileLang Hash | [TileKernels engram_hash_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_hash_cuda.py#L10-L75) | `__umul64hi` 快速取模哈希核 |
| TileLang Gate | [TileKernels engram_gate_fwd_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_gate_fwd_cuda.py#L15-L214) | 融合归一化点积门控（支持 inplace 与图像掩码） |
| TileLang Weight | [TileKernels engram_fused_weight_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_fused_weight_cuda.py#L11-L45) | 离线融合 `weight_hidden * weight_embed` |
| TileLang Sinkhorn | [TileKernels engram_sinkhorn_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_cuda.py#L21-L180) | 训练期 Sinkhorn 行归一化 + 列统计部分和融合核 |
| DeepEP RDMA 封装 | [DeepEP buffers/engram.py](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/engram.py#L31-L173) | `EngramBuffer`、NCCL GIN GDAKI、共享内存句柄 |
| DeepEP Fetch 核 | [DeepEP engram_fetch.cuh](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L54-L255) | Warp 专职化 RDMA GET + LSA 直读 SF |
| DeepEP Wait 核 | [DeepEP engram_fetch_wait.cuh](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch_wait.cuh#L11-L28) | `gin.wait(last_gin_req)` 阻塞等待钩子 |
| DeepEP Ascend | [DeepEP-Ascend engram_fetch.hpp](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/include/deep_ep/impls/engram/engram_fetch.hpp#L19-L80) | Ascend AICore `__vector__` + UB/MTE 流水线版本 |
| DeepInfer 运行时 | [DeepInfer v4_modules/engram.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram.py#L1-L253) | `CompressedTokenizer`、`Engram`、`EngramRuntime` |
| DeepInfer 参数分片 | [DeepInfer engram_parameters.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram_parameters.py#L16-L64) | `math.lcm(256, engram_parallel_size)` 对齐切分 |
| DeepInfer UserBuffer | [DeepInfer userbuffer.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/parallel_utils/userbuffer.py#L135-L187) | 默认开启 `use_cpu_rdma_storage` |
| DeepInfer ZOS Gather | [DeepInfer gather_engram_tokens_zos.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/gather_engram_tokens_zos.py#L13-L76) | 投机解码双源 token 采集（含测试/基准脚本） |
| DeepInfer 调度点 | [DeepInfer deepseek.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L204-L246) | Layer 0 前统一发起异步 `fetch` |
| DeepInfer 注入钩子 | [DeepInfer decoder_layer.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L111-L143) | 以 `hc_post_intervention` 注入 `attn_norm_forward` |

回到「苹果」。门控已把同一份值按四个权重加进四条流。接下来的注意力却只有一个 5,120 维输入。四条流如何读成一条，还能把新信息送回各路？继续读[第 04B 章 mHC 与 Mega-mHC](./04B_mHC与Mega-mHC.md)。
