# 第 02 章 CED 与 CSA2，省掉哪些计算，还能找回哪些历史

一份 8,192 个位置的长文开头写着「项目代号是青松」，结尾问代号。解码器只保留末尾 140 行，最后的提问还能看到开头吗？

先把长文缩成七个位置。即使只有七行，仍然可以把**保存什么、对谁打分、最终读什么**这三件事算清楚。下文先用小数字保留算法的关键选择，再把真实维度和系统开销逐项加回来。

[第 01 章](./01_DeepSeek模型架构.md) 的因果编码器和解码器（CED）决定长历史在哪里生成。压缩稀疏注意力（CSA2）决定怎样用更少的记录保存历史、怎样选出值得细读的那几条。前者可以让解码器少发起查询，后者还要减少每个查询读取的内容。

## 1. 从七个位置开始

### 1.1 留下了历史，为什么还可能漏掉线索

用 0 到 6 标记位置。位置 0 是项目名，位置 1 是代号，位置 6 是提问。假设局部窗口只看 5、6，还有一条独立的全局检索路径。全局路径每次只读两个位置，后续层只能从两个候选块中重选，每块两个位置。这些上限都是教学设置 [D]。

```widget:ced-toy
```

保持查询在 6，先看 L20 的七个分数。关掉「给最新有效块留一个名额」再打开。L20 自己选中的位置没有变化，L24 的结果却变了。原因在于 L20 同时给出**位置列表和候选块列表**，两个列表的用途不同。

### 1.2 第一步，按组保存历史

编码器中的 L2、L8、L14 都会把连续两个位置汇成一条全局记录。读到位置 6 时，每个源层完成了 `[0,1]、[2,3]、[4,5]` 三组，位置 6 暂存。L20 采用一行一条，七条全部可见。

| 查询位置 | L2 已完成的全局组数 | L20 已完成的全局条数 |
| ---: | ---: | ---: |
| 0 | 0 | 1 |
| 1 | 1 | 2 |
| 5 | 3 | 6 |
| 6 | 3 | 7 |

假设序列又写入位置 7。此时 L2 才发布 `[6,7]` 的压缩结果。若让第 6 行提早读到这一条，它就能偷看未来。即便整个输入都在一次前向中提交，**每行各有自己的可见长度**。

### 1.3 第二步，L20 同时选位置与选块

用下面两排整数代替索引器算出的分数。越大，越有资格被读取。第二排完整分数只用于事后检查漏选，实际走候选路径时不必把整排算出来。

| 块 | 位置 | L20 分数 | L24 全域对照 |
| --- | --- | --- | --- |
| 0 | 0、1 | 8、1 | 1、6 |
| 1 | 2、3 | 4、2 | 9、3 |
| 2 | 4、5 | 7、3 | 8、2 |
| 3 | 6 | 0 | 4 |

- **位置选择。** L20 取最大的 8 和 7，读位置 0、4。L21–23 沿用这两个全局位置。
- **候选块选择。** 每块取最高分，得到 `[8,4,7,0]`。最后一个可见块按规则占一个名额，另一个给块 0。候选域成为 `[0,1,6]`。块 3 只有一条有效记录，补齐的空位不能参选。

强制保留只改变选块时的优先级。位置 6 的原始得分仍然是 0，它没有因此进入 L20 的最终两项。锁定的 [HF 参考函数](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L584-L611) 与 [DeepInfer 候选块规约](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/candidate_blocks.py#L90-L123) 都对最新有效块做特殊处理 [A]。

### 1.4 第三步，L24 重选，L25 沿用

L24 在候选域 `[0,1,6]` 上得到 `[1,6,4]`，因此选中 1 和 6。代号虽然没有被 L20 直接读出，却因为与项目名同块而得到一次新机会。L25 不再运行索引器，直接用这两个全局位置。L25 自己的注意力查询仍会重新决定两者的贡献。

把规则反过来试。取消最新块保留后，入池的是块 0、2，L24 选出位置 1、4。若在整个序列上重选，最高两项来自位置 2、4。**只要位置 2 所在的块没进候选池，后面的重选就救不回它。** 这里说的是全局路径，若某个位置仍在局部窗口内，局部路径还可以读取它。

现在将查询从 6 拖回 5。块 2 变成最新块，位置 6 不可见。假如同一次 Prefill 中所有查询共用最后一行的候选，前面的查询就可能漏掉原本应该保留的最新块，也可能读到未来。候选可以跨层复用，跨查询复用则需要额外证明。

## 2. 从读入长文到回答问题

### 2.1 图 2 · CED 如何从结尾查到开头

恢复真实的滑动窗口注意力（SWA），每个查询最多读取含自己在内的 128 个局部位置。先用一段**没有命中历史**的 8,192 行输入。编码器处理所有行。L20 让这些行都能被查询，下游只有末尾 140 行继续发起查询。

```mermaid
%% arch: ch02-ced-yoco
flowchart TB
    E["编码器 L0–L19<br/>读入 8,192 个位置"]
    K["L20 写全局 KV<br/>覆盖 8,192 个位置"]:::kv
    Q["保留末尾 140 个 Q<br/>包括最后的提问"]:::query
    D["解码器 L20–L39<br/>可选取开头的线索"]
    H["用末位的输出<br/>预测首个 token"]
    E --> K
    E --> Q
    K --> D
    Q --> D
    D --> H
    classDef kv fill:#3b82f619,stroke:#3b82f6
    classDef query fill:#10b98119,stroke:#10b981
```

在普通逐层自注意力中，深层的历史键和值来自各层自己的表示。若第 38 层从未算过某段开头，第 39 层就拿不到那段输入在第 38 层之后的表示。CED 把解码器的长历史改为来自编码器末端的共享投影，解除了这项依赖。剩下的逐层局部窗口仍有依赖，需要重放末尾一段来建立。

以 128 窗口为例，末尾保留 140 个位置，还能给业务回退留下 12 个位置。[引擎检查](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L113-L121) 要求保留量覆盖窗口与业务允许回退的总和。这里的 140 来自[推荐设置](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L25)，环境变量[默认关闭截断](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L207-L213)。演算只针对单段输入 [A][B]。

[三种视图的实现](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/input_metadata/yoco.py#L32-L114)提供了一个有用的对照。固定这一段 8,192 行和同样的权重 [A][D]。

| 模式 | 解码器的查询张量行数 | 新输入的局部可见范围 |
| --- | ---: | --- |
| `off` | 8,192 | 每行使用通常的因果窗口 |
| `mask` | 8,192 | 限制窗口的可见范围，保留区外的局部下标无效 |
| `compact` | 140 | 压紧后只保留与 mask 尾部对应的行 |

在 mask 下，虽然前面的局部下标已经失效，查询和后续变换的张量仍有 8,192 行。要确认真的少发出了计算，应该观察压紧后的形状。下方可调整保留量。如果设为 140 再把业务回退改为 13，应先看到配置不成立。

```widget:ced-replay
```

### 2.2 图 4 · CSA2 如何选出要读的位置

这次只看问题的最后一行。全局路径先用 **Indexer K** 打分，再按选中的位置读取 **Main KV**。两份数据从同一条未旋转的表示产生，承担的工作和存储格式各不相同。

```mermaid
%% arch: ch02-csa2-funnel
flowchart TB
    Q["最后一个查询<br/>L20 评估 8,192 项"]:::kv
    Q --> A["L20 选 Top-512<br/>L21–L23 沿用"]:::query
    Q --> B["每 8 个位置分一块<br/>本例保留 1,024 块"]:::kv
    B --> C["L24 重选 Top-512<br/>L25–L27 沿用"]:::query
    A --> D["每层读全局 512 项<br/>和最近的 128 项"]
    C --> D
    classDef kv fill:#3b82f619,stroke:#3b82f6
    classDef query fill:#10b98119,stroke:#10b981
```

对刚才的七行实验，以下四个量要分别放大。

| 控制量 | 教学设置 | 本模型的上限或示例值 |
| --- | ---: | ---: |
| 局部窗口 | 2 | 128 |
| 每个查询选择的全局位置 | 2 | 512 |
| 一个候选块覆盖的位置 | 2 | 8 |
| 每个查询保留的候选块 | 2 | 2,048 |

L20 先对全部可见位置打分。8,192 行正好分成 1,024 块，全部放得进候选池，因此 L24 并没有缩小选择范围。延长到 128K，块数变成 16,384，只保留其中 2,048 块，L24 至多重选 16,384 个位置。到 1M 时，L20 的打分范围还在增长，后续重选仍然受这个上限约束。[候选池配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L111-L127) [A][D]

这里的 **140** 限制发问的行数，**512** 限制每一行到全局缓存里拿几条，**16,384** 限制每行重选时的候选宽度。不能将三者相加当作缓存长度。

### 2.3 逐层看谁写缓存，谁重新选位置

在下面依次点 L20、L24、L25，再回到 L14 和 L19。特别留意 L14 的注意力配置和 L19 相同的部分。两层虽然都标了压缩比 2，只有 L14 负责创建这一组层共用的记录。

```widget:ced-csa2
```

[配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L59-L127) 分开定义每层使用的压缩比、KV 源、索引源和候选源。四者共同确定**记录所有者、选择所有者、候选所有者**。例如 L25 的记录来自 L20，选择来自 L24，候选来自 L20。主干 40 层中，只有 4 层写全局缓存，8 层运行全局索引器。所有层都要处理自己的局部窗口。[共享拓扑校验](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/cross_layer.py#L12-L120) [A]

<details class="ch02-note">
<summary>核对 43 个位置的压缩比与逐层责任表</summary>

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

| 层 | 职责 | 全局 KV 源 | 本轮选择源 |
| --- | --- | --- | --- |
| 0–1 | 纯 SWA | — | — |
| 2–7 | Full 后接五层 Reuse | 2 | 2 |
| 8–13 | Full 后接五层 Reuse | 8 | 8 |
| 14–19 | Full 后接五层 Reuse | 14 | 14 |
| 20–23 | Full，创建候选，再复用 | 20 | 20 |
| 24–27 | Reindex 后接三层 Reuse | 20 | 24 |
| 28–31 | 同上 | 20 | 28 |
| 32–35 | 同上 | 20 | 32 |
| 36–39 | 同上，最后三层给草稿提供特征 | 20 | 36 |
| 40–42 | 独立草稿层，仅局部窗口 | — | — |

</details>

## 3. 从压缩向量到注意力输出

### 3.1 两个位置怎样压成一条记录

取某个全局 KV 源层归一化后的输入 $x_t$。编码器侧的源层分别投影出内容向量 $v_t$ 与门控分数 $g_t$，两者都是 512 维。对压缩组 $G_j=\{2j,2j+1\}$ 的每个通道 $d$ 单独做一次 softmax [A]。

$$
p_{t,d}=\frac{\exp(g_{t,d})}{\sum_{u\in G_j}\exp(g_{u,d})},
\qquad
z_{j,d}=\sum_{t\in G_j}p_{t,d}v_{t,d}.
$$

例子取两维。两个位置的内容为 $(2,10)$ 和 $(6,2)$，门分数为 $(\ln3,0)$ 和 $(0,\ln3)$。第一维给前一个位置 3/4 的权重，第二维给后一个位置 3/4。池化后得到 $(3,4)$。如果先把两个位置直接平均，得到的是 $(4,6)$。因此门控压缩能在不同通道保留不同位置的特征 [D]。

[Compressor.forward](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L458-L485) 在压缩比 2 的路径上以 FP32 做池化，再转回输入精度，最后执行 RMSNorm。压缩比 1 的 L20 直接做投影和归一化，连门控矩阵都不需要。比例为 0 表示没有全局路径。

组 $j$ 的旋转位置取第一行 $2j$，能开始被查到却要等第二行 $2j+1$。一般地，零基查询 $t$ 可见的完整组数是 $\lfloor(t+1)/r\rfloor$，组的旋转位置是 $jr$。[参考实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L536-L568) 分两步计算。若把可见条件错写成 $jr\le t$，七行例子的最后一个查询就能读到尚未完成的第四组。

### 3.2 为什么在旋转前分开

记池化和归一化后的向量为 $c_j$。它被送到两个分支。$R_p$ 只对末尾 64 个通道施加位置 $p$ 的旋转。下面的 $Q$ 表示按各自规则量化。

$$
m_j=Q_{\rm main}(R_{jr}c_j),\qquad
k^I_j=Q_{\rm index}\left(R_{jr}\mathrm{RMSNorm}(W_k^I c_j)\right).
$$

主记录 $m_j$ 有 512 个分量。索引键 $k^I_j$ 只有 128 个。若先对主记录旋转，再用它投影索引键，会改变输入基底。举一个二维反例，取投影 $W=\mathrm{diag}(2,1)$ 和逆时针 90 度旋转 $R$。对 $(1,0)$，先投影再转得到 $(0,2)$，先转再投影得到 $(0,1)$。**矩阵乘和位置旋转通常不能互换。** 即使把量化位宽调高，这个错误仍然存在。

因此 [HF 主缓存逻辑](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L740-L764) 先让索引器使用 `latent`，再原地旋转和量化主记录。DeepInfer 也要把 `pre_rope_kv` 传给[索引写入路径](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L130-L159)，两条执行顺序可以不同，关键是索引分支读到的值 [A]。

### 3.3 索引分数怎么得到

设当前层的查询低秩中间量为 $q_t^r=\mathrm{RMSNorm}(W_a^Q x_t)$，维度 1,280。索引器把它展开成 32 个 128 维查询头，分别对末尾 64 维旋转，量化后记为 $q^I_{t,h}$。候选 $j$ 的分数为

$$
I_{t,j} = \sum_{h=1}^{32}
\frac{(W^w x_t)_h}{\sqrt{32\times128}}
\operatorname{ReLU}\!\left(\langle q^I_{t,h}, k^I_j\rangle\right).
$$

[Indexer.forward](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L551-L581) 先对各头的点积做 ReLU，再加权求和。若两头点积分别是 3、−2，权重均为 1，其余头权重取 0，得到 3。改成先求和后做 ReLU 会得到 1，Top-K 顺序可能因此改变。权重本身还可以为负。

索引阶段需要的是**哪些位置入选**。参考实现先找分数靠前的位置，再把下标按位置排序。比较两个后端时，先按查询行核对入选集合，遇到并列分数再检查平局规则。两边同样选出 512 个位置，并不能说明选中的是同一批记录。

### 3.4 两路 KV 共用哪一个分母

主注意力对 64 个头各自计算查询 $q$，每头 512 维。设 $\mathcal R$ 是当前头能读的局部记录和选中全局记录拼接形成的列表，$m_j$ 是第 $j$ 条记录，$s$ 是这个头的可学习 sink 分数。忽略舍入误差，有

$$
u_j=\langle q,m_j\rangle/\sqrt{512},\qquad
o=\frac{\sum_{j\in\mathcal R}\exp(u_j)m_j}{\exp(s)+\sum_{j\in\mathcal R}\exp(u_j)}.
$$

主记录同时用于打分和加权求和，sink 只增加分母。局部记录和全局记录可以来自同一个原始位置，但投影、压缩和精度都可能不同，不能根据原位置盲目去重。[HF 的 sparse_attn 核](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py#L311-L389) [A]

假设只读两条记录，指数权重为 1 和 3，要观察的值分量为 2 和 6，sink 分数为 0。结果为 $(2+18)/(1+3+1)=4$。忽略 sink 得 5。若两边分别归一化再取简单平均，这组例子会碰巧也得到 4。把第一条的值从 2 改到 7，正确结果为 5，简单平均则为 6.5。这是一个能把实现分开的第二组测试 [D]。

最后对输出的旋转部分应用查询位置的逆变换，再做分组低秩投影。8 组各含 8 个头，组内 $8\times512=4096$ 维降为 1,024 维，拼成 8,192 维再投回 5,120 维。怎样分块而不改变这个分母，见[第 06 章](./06_FlashMLA源码.md)。

## 4. 两次重放到底差在哪里

### 4.1 在 128K 请求上标明区间

回到[请求 A](./00B_全栈因果地图与单请求解剖标本.md)。如果只有全局历史命中，前 122,880 行的全局记录仍能读取，但下一行编码器需要的局部窗口丢失了。下表用左闭右开区间，结束编号本身不属于区间 [B][D]。

| 现有信息或工作 | 位置区间 | 行数 |
| --- | --- | ---: |
| 可复用的全局历史 | `[0,122880)` | 122,880 |
| 编码器补回的旧窗口 | `[122752,122880)` | 128 |
| 这次新输入 | `[122880,131072)` | 8,192 |
| 解码器实际保留的查询 | `[130932,131072)` | 140 |

**编码器从旧前缀末端回看，解码器从新输入末端回看。** 切换[缺窗口场景](#lab:tracer@S5?scene=window&phase=prefill)时，编码器本轮处理 8,320 行，新增的全局历史仍然只有 8,192 个位置。若主机快照也命中，编码器省掉旧窗口的 128 行。若全局历史也不可用，则编码器从 0 开始。公开策略与开源存储边界见[部署问答](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L213-L247)和[第 12 章](./12_KVCache与存储系统.md)。

### 4.2 只重放最后一段，数值会完全一样吗

取窗口 2，忽略全局路径，让每层输出只取当前和前一位置的均值。若上一项不可见就只取当前。输入为 `[8,0,0]`。完整计算时，第一层输出 `[8,4,0]`，第二层末行是 2。只从位置 1 开始重放，第一层输出 `[0,0]`，第二层末行也变成 0。**虽然最后一个查询在两次都看到了满窗口，窗口内的表示已经不同。**

这是放大边界效应的反例 [D]。真实模型有残差和全局路径，误差大小需要实测。[报告 §3.2.2](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=20)讨论有界重放带来的近似与适应 [B]。验收时分开做两个实验。

1. 先用相同边界、精度、历史和位置，对照 `mask` 与 `compact` 的保留行。发生偏差时依次核对行映射、局部可见起点与全局索引。
2. 再把边界改成完整历史，用 `off` 作对照。比较同一组目标分数与任务结果，评估缩短可见历史本身的影响。参照 [19E 的固定轨迹办法](./19E_训推一致性与数值验收.md)。

### 4.3 换到分块 Prefill 会怎样

若 A 的后缀拆成两个 4,096 行的块，保留的 140 行全在第二块。第一块仍须建设全局历史。为给采样偏移一个合法地址，引擎还会给完全裁掉的块留一个占位行。因此**执行的物理行数、有效查询行数、全局新增记录数**要分别记录。第一块的占位行不应成为真实窗口历史。[第 11 章](./11_DeepInfer推理引擎.md)对照了这段 C++ 偏移处理。

再换一个边界。若第一个块结束在奇数长度 5，编码器的二合一源层留下一行待配对的 `latent` 与 `score`。第二块的第一行要和它凑成一组。两个块分别取整会漏一条。设本块起点为 $p$、长度为 $n$，粗略忽略已命中条目的跳写，新完成的组数应为

$$
\Delta G=\left\lfloor\frac{p+n}{r}\right\rfloor-\left\lfloor\frac{p}{r}\right\rfloor.
$$

例如 $p=5,n=1,r=2$，结果是 1。对照 DeepInfer 的[跨块状态读取和池化](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/compress.py#L81-L161)。这里关注相邻块的连续前向。若改成跨请求复用，保存位置按 128 对齐，恰好也是二合一的完整组边界。

## 5. 逐项算清 890 B 和它不包含的部分

### 5.1 同一组位置有三种记录

跟踪「青松」的最后一个查询。**先打分，再读取，同时看近处**，分别用到三种缓存。对照[缓存格式](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L85-L125)、[写入布局](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py#L29-L185)以及[空间分配](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L367-L429) [A]。下面图中的 SF 是共享的缩放因子。

**① 先用 Indexer K 筛位置。** 每条索引包含 64 B 数据和 4 B 缩放因子，合计 **68 B**。注意看整页的分界线。一页有 P 条索引，先连续存完 P 条的数据，才开始存它们的缩放因子。下面的单条拆分只用来核算大小。

```layout:index
┌──────────────────────────────────────────────────────────────────────────────┐
│ (1) Global Indexer K Cache — FP4_INDEX_KV_FORMAT (ica_cache, block-wide)     │
│     Tensor: [num_blocks, P, 1, 68] uint8,  P = block_size // ratio           │
│     Align : token_interleaved=False → segment_size = ceil(P × 68 / 32) × 32 B│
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
```

**② 选中位置后，读取 Main KV。** 与索引按页分区的方式不同，每条主缓存的数据后面紧跟着自己的缩放因子。256 B 数据加 32 B 缩放因子，共 **288 B**。其中已经包含位置编码用的 64 个通道。

```layout:main
┌──────────────────────────────────────────────────────────────────────────────┐
│ (2) Global Main KV Cache — V41_FP4_FORMAT (ca_cache, token_interleaved=True) │
│     Tensor: [num_blocks, block_size // ratio, 1, 288] uint8                  │
│     Align : stride_alignment = gcd(32, 288) = 32 B  (单 token 天然 32B 对齐) │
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
```

**③ 最近的提问还走局部窗口。** SWA 每个位置、每层需要 512 B 数据和 16 B 缩放因子，共 **528 B**。局部窗口与上面两种全局记录分开放置，这里只画一条记录。

```layout:window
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
```

### 5.2 每个 token 平均 890 B，为什么不能按 890 寻址

前两张图合计每条全局记录 $68+288=356$ B。长度为 $N$ 时，三个编码器源层各自写 $\lfloor N/2\rfloor$ 条，解码器 L20 写 $N$ 条。故已完成的全局记录净载荷为

$$
M(N)=356\left(3\left\lfloor N/2\right\rfloor+N\right)\ \mathrm{B}.
$$

七个位置刚好有 16 条，净载荷 5,696 B。第八个位置到来后增加四条，共 7,120 B。按偶数长度均摊为 $356\times(3/2+1)=890$ B。寄存待配对内容的状态还要另算。下图按两行分摊，横轴描述各项字节占比，不能当成单个 token 在显存里的连续结构 [D]。

```layout:tokens
┌──────────────────────────────────────────────────────────────────────────────┐
│ (4) Global KV 全模型字节构成总图: 2.5 entry/tok × (288 + 68) = 890 B/tok     │
│     (每 2 个连续 Token 精确整除: 5 entries × 356 B = 1,780 B / 2 tokens)     │
└──────────────────────────────────────────────────────────────────────────────┘
  每 2 个连续 Token 的逻辑条目预算 (Total = 1,780 B):
  ┌──────────────────┬──────────────────┬──────────────────┬──────────────────┐
  │ L02 (Enc, m=2)   │ L08 (Enc, m=2)   │ L14 (Enc, m=2)   │ L20 (Dec, m=1)   │
  │ 1 entry = 356 B  │ 1 entry = 356 B  │ 1 entry = 356 B  │ 2 entries= 712 B │
  │ [288B | 68B]     │ [288B | 68B]     │ [288B | 68B]     │ 2×[288B | 68B]   │
  └──────────────────┴──────────────────┴──────────────────┴──────────────────┘
  |<-------------- Encoder: 3 entries = 1,068 B ------------->|<-- Dec: 712 B ->|
  ÷ 2 tok = 1.5 entry/tok → 534 B/tok (432B Main + 102B Idx)   1.0 entry → 356 B

  按单 Token 折算的逻辑字节构成 (Total = 890 B/tok, 不含 SWA 528 B/tok):
  0                                      640     720            880   890
  ┌───────────────────────────────────────┬───────┬───────────────┬─────┐
  │ Main KV Data: 2.5 × 256 B = 640 B     │ Main  │ Indexer K Data│ Idx │
  │ (Enc 384 B + Dec 256 B, E2M1)         │ Scale │ 2.5×64B=160 B │ SF  │
  │                                       │ 80 B  │ (Enc96+Dec64) │ 10B │
  └───────────────────────────────────────┴───────┴───────────────┴─────┘
  |<--------- 720 B Main KV (80.9%) --------->|<-- 170 B Indexer (19.1%) -->|
  (注: 主 KV 640 B + 80 B 中已包含尾部 64 维 RoPE 的 2.5×36 B = 90 B, 不另加)
```

[设备页对齐](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L424-L429) 要求一整页的字节步长同时是 128 B 和主记录宽度的倍数。以每页 128 个位置计 [A][D]。

| 主记录与索引 | 净载荷 / 位置 | 页对齐倍数 | 对齐后页长 | 128K 页占用 |
| --- | ---: | ---: | ---: | ---: |
| FP4 主 288 B，索引 68 B | 890 B | 1,152 B | 114,048 B | 111.375 MiB |
| 假设 FP8 主 528 B，索引 68 B | 1,490 B | 4,224 B | 194,304 B | 189.75 MiB |

第二行是只改变主记录的反事实估算，净载荷为 186.25 MiB。若再假设 40 层每个位置都独立写一条，净载荷会变成 $40\times596=23840$ B/位置，约为基线的 26.8 倍。这个上界同时改变了共享和压缩方式，不能单独归因于量化。[Lab 6](#lab:whatif) 可交叉复算。

还可以把输入改成 129 个位置。净载荷增加了一条 L20 记录，但设备需要第二页。对长度恰好是页大小整数倍的 A，1,024 页的 111.375 MiB 与净载荷 111.25 MiB 相差 128 KiB。一个 1M 请求对应 890 MiB 净载荷和 891 MiB 对齐页。前缀共享前先分清两者。

### 5.3 128、134、140、144 分别属于哪里

四个数字接近，使用它们的代码却不同。例子启用截断和推测解码，业务回退量取 0，检查点最大草稿宽度为 5，无额外 Prefill 历史 [A][B][D]。

| 数值 | 对象 | 取值方式 |
| ---: | --- | --- |
| 128 | 局部注意力窗口 | 当前行最多看最近 128 个位置，含自己 |
| 134 | 生产问答描述的主机快照每层长度 | 给越过复制边界的情况多留 6 个位置 |
| 140 | 本例 Prefill 的末尾查询保留量 | 可调参数，须覆盖局部窗口和业务回退上限 |
| 144 | 开源配置下的每层推理环长度 | $128+(3\times5+1)$，按最大草稿宽度预留 |

[部署问答的短期快照](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L215-L223)是 $20\times134\times528=1{,}415{,}040$ B，约 **1.35 MiB**。只存编码器窗口，保留在主机内存。名称里有 `disk` 也推不出实际介质。

[开源 StateBlock](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L185-L246) 的 `state_size_to_disk` 在上述条件下是 $20\times144\times528=1{,}520{,}640$ B，约 **1.45 MiB**。换成 `nextn=3` 仍按 [get_max_nextn](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_config_loader.py#L8-L16) 取得 5，经过[运行时回退计算](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L232-L235)预留 16。改变流程开关或业务回退量需重新求值。

当前请求从 Prefill 交给 Decode 还要携带消费者、草稿窗口和压缩状态。43 层窗口占 $43\times144\times528=3{,}269{,}376$ B。3 个二合一源层，每层保留 17 个位置的两份 512 维 FP32 数组，增加 $3\times17\times2\times512\times4=208{,}896$ B。合计 3,478,272 B，再按 1,056 B 对齐，`total_bytes_inference` 为 **3,478,464 B**，约 **3.32 MiB**。这只是活动状态槽，全局页另传。区间和边界测试见[第 12 章第 4 节](./12_KVCache与存储系统.md)。

### 5.4 量化后省掉了哪一层缩放

[报告 §2.4.4](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=14)讨论为何可以省去主记录的额外全局 scale [B]。RMSNorm 的权重若为 $\gamma$，则归一化后向量的二范数至多为 $\sqrt{512}\lVert\gamma\rVert_\infty$。RoPE 保持二范数。若最大权重绝对值约为 1，则单通道绝对值也受约 22.6 的上界约束。每 16 通道仍保留 E4M3 的局部缩放因子。E2M1 的 6 与 E4M3 的 448 相乘，幅值覆盖范围足够 [D]。

覆盖最大值不能保证小量不被舍入。若组内一个通道特别大，别的通道可能被压到同一级。实际核验要区分量化前后的误差、稀疏选择是否翻转、最后答案是否变化。[HF 的伪量化](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py#L128-L204) 可用于数值对照。其缓冲区会写回近似值，直接读取参考程序的 `element_size()` 无法验出上表中的物理页长。

## 6. 对照两份实现检查相同的不变量

### 6.1 HF 每次调用共享了什么

[SharedAttentionRuntime](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1169-L1183) 中的 `compress_kv` 和 `index_k` 指向记录，`topk_idxs` 和 `candidates` 保存对当前查询的选择。顺序执行各层时，生产者在消费者之前更新对应引用。它是这个参考程序进程内的单例，不能照搬成并发服务的跨请求缓存键。

<details class="ch02-note">
<summary>按执行顺序精读 _compress_kv 与稀疏注意力</summary>

节选自 [`hf_v41_flash/inference/model.py#L740-L791`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L740-L791) [A]，中文注释为本书导读。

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
        # 写入前的依赖。Indexer 需要的是 RoPE 之前的 latent（wk 之后再单独旋转），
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
            # 核心量化区别：Main KV 用 group=16 + E4M3 scale（288 B/entry）。
            # 而 Indexer K（见 Indexer.forward L546）用 group=32 + UE8M0 scale（68 B/entry）
            fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)
            self.compress_kv_cache[:bsz, start_pos // ratio : start_pos // ratio + latent.size(1)] = latent
        # 先写后读，确保返回的切片包含本步刚提交的压缩条目
        return shared_attn.compress_kv[:bsz, :compress_len], idxs
```

再看 `Attention.forward` 如何合并两组下标并按头分组输出。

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

</details>

注意 `offset=kv.size(1)` 的含义。HF 在初次读入时把整个局部来源张量放在前面，新输入有 8,192 行，就从下标 8,192 开始接全局记录。每个查询只会选择其中至多 128 条局部记录。单步生成时，前部是 128 行的环，偏移变成 128。后端如果分别传两份缓存，就不能把这个拼接偏移直接加在设备页槽号上。

### 6.2 索引器先算分再遮罩，还是只对候选算分

七行例子中，完整两排分数都有助于理解漏选。HF 参考程序也先构造完整分数，再遮掉候选域以外的位置。这里的布尔掩码定义了最终结果的选择范围，但计算量还包含被遮掉的点积。[DeepInfer 解码路径](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L453-L511) 可以让内核直接使用候选块，再将紧凑下标还原成逻辑位置。核对算力时，必须说明到底走哪种实现。

<details class="ch02-note">
<summary>精读 Indexer.forward 的键投影、打分和候选选择</summary>

节选自 [`hf_v41_flash/inference/model.py#L537-L611`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L537-L611) [A]，省略了跨 rank 规约与可见长度掩码，完整路径见原文件。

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
            fp4_act_quant(k, fp4_block_size, True)         # MXFP4: group=32, UE8M0 scale（不做 Hadamard 旋转）
            self.k_cache[:bsz, start_pos // ratio : start_pos // ratio + k.size(1)] = k
        if self.owns_k:
            shared_attn.index_k = self.k_cache

        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.index_head_dim))  # 1280 -> 32x128
        apply_rotary_emb(q[..., -rd:], self.freqs_cis[start_pos:end_pos])
        fp4_act_quant(q, fp4_block_size, True)             # 与 k 对称的 MXFP4 伪量化

        index_k = shared_attn.index_k[:bsz, : end_pos // ratio]
        # 缩放系数融合了 head 维 1/sqrt(128) 与头数缩放 1/sqrt(32)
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

在 `select_candidate_blocks` 中还要处理尾块和无效项。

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

</details>

在第 1 节的缩小算例中，若两个块按 `[3,0]` 的顺序紧凑排列，块宽 2，池内下标 3 映射到原位置 $0\times2+1=1$。下标 1 虽然也落在保留块里，却会映射到超出当前历史的位置 7，必须屏蔽。真实实现见[候选下标还原](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/candidate_blocks.py#L182-L225)。从逻辑位置到物理槽还要再查页表，[第 10 章](./10_DeepSelect源码.md)从这里继续。

### 6.3 DeepInfer 在 L20 怎样保留两份视图

[主干配置映射](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/hugging_face/config.py#L150-L165) 找到压缩比第一次为 1 的层，即 L20。进入 `compact` 边界时，[模型初始化](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L119-L139) 还会检查 Engram 是否全在生产侧、草稿目标层是否处于同一侧。因为两边行数不同，跨界采集不能直接按列拼接。

1. [`deepseek.py#L224-L226`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L224-L226) 将 `input_metadata` 切换为 `get_consumer_view()`（compact 布局，总行数由 `total_q` 降至 `total_q_c`），并把原始 full metadata 暂存进 `cross_layer_runtime.consumer_full_metadata`。
2. [`decoder_layer.py#L137-L141`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L137-L141) 调用 `compact_yoco_boundary()`，返回裁剪后的 `compact_inputs` 和完整 `full_inputs`，并立即对 `full_inputs` 做一次 `attn_norm_forward` 存入 `cross_layer_runtime.consumer_full_hidden`。
3. [`attn.py#L731-L782`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L731-L782) 的 `_store_yoco_full_kv()` 使用 `consumer_full_hidden` 与 `consumer_full_metadata` 把本次完整输入对应的 Main KV（FP4）与 Indexer K（MXFP4）写入 paged cache。
4. 回到图 2，单次读入 8,192 个位置并设置 `KEEP_TOKENS=140` 时，`L20–L39` 的注意力和 MoE 只处理末尾 140 个查询，前 8,052 个位置的全局 KV 仍然可用。

层内还有残差与跨层临时状态需要压紧。[compact_yoco_boundary](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L112-L144) 开始就释放全行布局的合并索引，再对隐藏状态和残差使用相同映射，必要时也搬运 Top-K 和候选张量。候选长度与调度缓存随行布局失效。CP 大于 1 时还要先在本地选出贡献行，再收集并重新分配，见[CP 边界重排](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L55-L95)。

**解码器各层的局部 KV 是否也从 L20 共享？** 固定版 HF 适配器在 [_GPT_DEFAULTS](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/hugging_face/config.py#L21-L49) 将 `yoco_swa_share_hidden` 设为 `False`，并在[组装配置](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/hugging_face/config.py#L270-L315)时使用它。只读 [attn.py 的缺省回退](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L262-L265) 容易误判。加载别的配置要检查最终生效值以及 [SWA 投影分支](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L420-L435)，不能从共享全局 KV 推断局部 KV 也相同。

### 6.4 执行到内核时，检查张量语义

下表忽略设备分片和对齐。$T$ 表示本次发问的有效行数，$N$ 表示到当前查询为止的总历史长度。压缩比为 $r$ 时，每份完整的全局历史有 $\lfloor N/r\rfloor$ 条记录 [A]。

| 对象 | 逻辑形状 | 需要核对的边界 |
| --- | --- | --- |
| 注意力输入 | `[T,5120]` | L20 另有完整输入 |
| 查询低秩中间量 | `[T,1280]` | 先归一化，再分主查询和索引查询 |
| 主查询 | `[T,64,512]` | 末尾 64 维旋转 |
| 索引查询与头权 | `[T,32,128]`、`[T,32]` | 只在索引源运行 |
| 全局主记录与索引键 | 每组 512 维和 128 维 | 同一完整组产生一对记录 |
| 候选块 | 每行至多 2,048 个块编号 | 对应至多 16,384 个位置 |
| 核心注意力使用的下标 | 每行至多 128 + 512 项 | 短行和无效项需遮罩 |
| 输出投影 | `[T,8,4096] → [T,8,1024] → [T,5120]` | 先组内映射，再跨组合并 |

对照 [Prefill 后端](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/attention_backend.py#L25-L70) 的聚集式 BF16 输入和 [Decode 后端](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/attention_backend.py#L73-L139) 的字节缓存。后者在 [V4Attention](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L699-L729) 中构造两组独立的缓存与索引参数，数学上仍使用第 3 节的同一分母。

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

在允许的解码路径上，还可以把 1,280 维查询压缩投影和 512 维局部 KV 投影并排计算，得到 1,792 列。后续主查询共 32,768 列，若同时生产 32 个 128 维索引头，合计 36,864 列。检查 [V4.1 专项投影的启用条件](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L35-L122)，几何形状吻合仍不够，批不变设置、权重精度、激活处理和 SM 数都影响选择。融合内核名称中的 `norm` 也不保证启用了每头 Q 归一化，核对 [use_qnorm](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/hugging_face/config.py#L40-L48) 和 [enable_q_norm](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L184-L195)。

### 6.5 三类模型的直观差别

| 版本 | 如何降低工作量 | 最容易跨版本用错的量 |
| --- | --- | --- |
| [V3 的 MLA](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L430-L495) | 把历史中的高维键值折成共享低秩表示 | 512 维内容和额外 64 维位置分量 |
| [V3.2-Exp 的 DSA](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/inference/model.py#L435-L487) | 先用索引器选择，再读取主记录 | 64 个索引头和 2,048 个位置 |
| [V4.1-Flash 的 CSA2](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L614-L654) | 对记录做序列压缩，跨层共享记录与位置，使用两级选择 | 总维度 512 **已经包含**旋转分量。32 个索引头，选 512 个位置，2,048 指块数 |

<details class="ch02-note">
<summary>沿 V3 的矩阵吸收到 V3.2 的稀疏选择复算</summary>

$$c_t^{KV} = \text{RMSNorm}(x_t W^{DKV}) \in \mathbb{R}^{512}, \qquad k_t^{R} = \text{RoPE}(x_t W^{KR}) \in \mathbb{R}^{64}$$
解码时可把 `wkv_b` 吸收进查询与输出，下式省略额外位置缩放。
$$\tilde{q}_{t,h}^{C} = q_{t,h}^{C} (W_{h}^{UK})^\top \in \mathbb{R}^{512}, \qquad s_{t,h,j} = \frac{\langle \tilde{q}_{t,h}^{C}, c_j^{KV} \rangle + \langle q_{t,h}^{R}, k_j^{R} \rangle}{\sqrt{d_k}}$$
$$o_{t,h} = \left(\sum_j \alpha_{t,h,j} c_j^{KV}\right) (W_h^{UV})^\top \in \mathbb{R}^{128}$$

V3.2-Exp 在主注意力前先用一个较小的打分器筛位置。

$$q_{t,h}^{I} = \text{Quant}_{\text{FP8}}\!\big(\mathcal{H}(\text{RoPE}(q_t^{r} W^{IQ}_h))\big), \qquad k_{j}^{I} = \text{Quant}_{\text{FP8}}\!\big(\mathcal{H}(\text{RoPE}(\text{LN}(x_j W^{IK})))\big)$$
$$I_{t,j} = \sum_{h=1}^{64} w_{t,h} \cdot \text{ReLU}\!\left(\langle q_{t,h}^{I}, k_j^{I} \rangle\right), \qquad \mathcal{S}_t = \text{TopK}(I_{t,:},\; k=2048)$$
其中 $w_{t,h} = (x_t W^w)_h \cdot \frac{1}{\sqrt{64 \cdot 128}}$（注：V3.2-Exp 每层仍独立保存 `c_t^{KV}`, `k_t^R` 与 `k_j^I`，不省主 KV 存储）。

回到 V4.1 时，还要考虑跨层、候选块和存储位宽的变化。等长预算和压缩率敏感性见[第 16 章](./16_技术演进与横向比较.md)。

</details>

## 7. 如何发现实现偏差

### 7.1 先用三条断言做离线检查

下方只使用 Python 标准语法。把第 1 节的分数代入，再单独改变一条选择规则，观察哪条断言最先失败 [D]。

```python
def top2(items, scores):
    return sorted(sorted(items, key=lambda i: -scores[i])[:2])

a = [8, 1, 4, 2, 7, 3, 0]
b = [1, 6, 9, 3, 8, 2, 4]
q = 6
valid = list(range(q + 1))
blocks = [valid[i:i+2] for i in range(0, q+1, 2)]
scores = [max(a[i] for i in g) for g in blocks]
scores[-1] = float("inf")
pool = [j for k in top2(range(len(scores)), scores) for j in blocks[k]]
assert (q + 1) // 2 == 3 and 7 not in pool
assert top2(valid, a) == [0, 4] and top2(pool, b) == [1, 6]
assert top2(valid, b) == [2, 4]
```

三个断言依次检查完整组与因果边界、分层选择结果、相对全域选择的漏选。再试一次去掉 `scores[-1]` 赋值。规则改变时，应该只有第二条断言失败。

### 7.2 在实际系统上从第一处差异回溯

| 症状 | 先改变一个条件 | 记录哪些中间量 |
| --- | --- | --- |
| 只在奇数位置或分块后异常 | 同一序列一次读完，再在奇数边界拆开 | 各查询可见组数、首位置、尾组 latent 和 score |
| L20 结果相同，L24 首次分叉 | 固定同一候选集合，比较紧凑与原下标 | 最新块、补齐项、池内偏移、还原后的槽号 |
| 打开 compact 后结果异常 | 对比相同边界的 mask，再同 off 对照 | 完整与保留行号、窗口起点、残差和后端可见长度 |
| 128K 正常，到 1M 变慢 | 固定并发和目标行数，只加长历史 | 全域打分行宽、分块数、复用层实际读取项、关键路径 |

针对最后一行，[index_attn.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L97-L119) 按分数行的物理宽度决定分块。候选分数每行若为 16,384 个 BF16，八行就需要 262,144 B。全域打分按运行时允许的最大 KV 长度计算行跨度，不能直接沿用这个下限。[附录 C](./附录C_DeepInfer配置与运行时行为.md) 可以检查这类约束。若最终 Top-512 的宽度始终不变，仍要分别测打分和选择。

### 7.3 源码精读入口

按「完整记录何时形成 → 某行能看几条 → 候选怎么还原 → 两路数据怎样共用分母」读。若正在对照一次线上错误，可从对应行进入。

<details class="ch02-note">
<summary>展开 HF、DeepInfer 与 TileLang 源码入口</summary>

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
| V4Attention | `DeepInfer/.../models/v4_modules/attn.py` | [`_compute_kv_ca_index#L558-L622`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L558-L622)、[`_store_yoco_full_kv#L731-L782`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L731-L782)、[`forward#L813-L979`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L813-L979) |
| V4.1-Flash 融合投影 | `DeepInfer/.../models/v4_modules/v41f_projections.py` | [`init_v41f_wv_o_proj#L35-L50`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L35-L50)、[`v41f_qkv_lora_decode#L125-L154`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L125-L154) |
| 分层索引器实现 | `DeepInfer/.../models/v4_modules/index_attn.py` | [`_topk_candidate_block#L201-L223`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L201-L223)、[`_topk_decode#L453-L511`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L453-L511) |
| KV Cache 物理格式定义 | `DeepInfer/.../tilelang_ops/cache_common.py` | [`V41_FORMAT / V41_FP4_FORMAT / FP4_INDEX_KV_FORMAT#L95-L125`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L95-L125) |
| TileLang 核心 CUDA 算子 | `DeepInfer/.../tilelang_ops/cuda/` | [`compress.py#L31-L208`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/compress.py#L31-L208)、[`candidate_blocks.py#L16-L225`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/candidate_blocks.py#L16-L225)、[`store_kv_cache.py#L29-L239`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py#L29-L239)、[`swa_index.py#L8-L73`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/swa_index.py#L8-L73) |
| YoCo 边界触发点 | `DeepInfer/.../models/{deepseek,decoder_layer}.py` | [`deepseek.py#L218-L236`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L218-L236)、[`decoder_layer.py#L134-L153`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L134-L153) |

</details>

回到「青松」。保留尾部 140 个查询并没有把开头的全局记录删掉。但它能否参与最后一行的计算，还受压缩粒度、候选块和位置选择影响。下一步，注意力已经汇入了选中位置的信息。轮到[第 03 章](./03_MoE与专家路由.md)决定应该把这行激活送到哪些专家。
