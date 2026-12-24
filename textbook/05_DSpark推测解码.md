# 第 05 章 DSpark 推测解码原理

假设模型正在续写 `return` 后面的代码。一个小网络一口气猜了 `total`、`+`、`1` 三个词。大模型同意第一个，第二个却想用 `-`。第三个词还有机会省下一次计算吗？

在下面的线性草稿里，答案取决于**第三行读过什么**。第三行是在 `return total +` 上打的分。改用 `-` 后，哪怕第三个词碰巧也该是 `1`，先前算出的分布也不能直接沿用。这里用词代替 token，暂不考虑分词细节。

沿这一次拒绝，可以分清 DSpark 的三个问题。大模型怎样并行检查几个猜测？小网络怎样让相邻猜测彼此协调？一次愿意花多少算力检查它们？本章讲前两个问题，第三个留给[第 05B 章运行时与调度](./05B_DSpark运行时与调度.md)。

## 1. 多检查三个词，为什么要准备四行

### 1.1 先把输入行和输出词错开一位

假设 `return` 已经被选中并交付，主干下一次需要**读入**它。称它为锚点 $x_t$。草稿给出的三个提议依次记为 $d_1,d_2,d_3$。把四个已知 ID 一起送入因果模型，位置 $i$ 只能读到自己和左侧的输入。于是一次前向就给出了四种历史下的分数 [D]。

| 输入行 | 读入 | 这行回答什么 | 本例能否使用答案 |
| --- | --- | --- | --- |
| 0 | `return` | 接受 `total` 吗 | 接受，新增 `total` |
| 1 | `total` | 接受 `+` 吗 | 拒绝，另采样出 `-` |
| 2 | `+` | 在加号后接受 `1` 吗 | 加号已被替换，丢弃 |
| 3 | `1` | 如果全接受，下一个词是什么 | 这次用不到 |

这次主干算了 4 行，接受了 1 个草稿，新交付了 2 个词。新锚点是 `-`，要到下次前向才会变成主干输入。旧的 `return` 没有交付第二次。

假如三次都通过，末行就能再采一个词。没有提前停止时，验证 $k$ 个草稿需 $k+1$ 行，实际交付 1 至 $k+1$ 个词。遇到 EOS、业务停止符或输出上限，还要按真实截止点截短。对照 [DeepSpec 的验证输入和前缀处理](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/base_evaluator.py#L205-L297) [A]。

### 1.2 为什么不每次只让大模型算一行

自回归生成时，下一行的输入要等上一个词选好。小批量时，设备往往花不少时间把权重搬到计算单元。若多行能合用一次权重读取，验证四行的代价可能低于四次单行前向。草稿网络提前给出了可并排送入的 ID，这才创造了合并计算的机会。

代价也出现在刚才的表里。第 2、3 行消耗了算力和缓存空间。批量已经很大、验证工作挤占其他用户时，继续增加草稿长度可能拖累所有请求。具体收益要把节约的前向和额外工作放在同一条时间线上核算。

## 2. 为什么允许猜错，还能保持目标分布

### 2.1 先做一次三词实验

把词表缩成 A、B、C。A、B、C 只是 ID，下面换用数字例子。目标模型想要的分布为 $p=(0.5,0.3,0.2)$，草稿实际抽样分布为 $q=(0.2,0.6,0.2)$。假设反复从同一段历史出发，草稿每 100 次约有 60 次提出 B，目标只需要其中 30 次。

保留全部 A 和 C，B 只保留一半。拒绝的 30 次全部改成 A，就补足了 A 从 20 到 50 的缺口。切换下面的随机数，观察一次实际提交与长期平均值的区别。

```widget:dspark-spec
```

滑块初始值下，给定提议 B，接受概率是 $0.3/0.6=0.5$。随机数 $u=0.8$ 时拒绝，若 $u=0.2$ 则接受。这里的 0.5 与**提议还没抽出来时**的平均接受率 $0.2+0.3+0.2=0.7$ 回答的是两个不同问题。

### 2.2 拒绝后应该从哪里重新抽

在固定历史上，先从 $q$ 抽到 $x$，再以 $a(x)=\min(1,p(x)/q(x))$ 的概率保留它。只会给实际抽到且 $q(x)>0$ 的词计算比值。被直接保留的概率质量是两份分布的重叠部分。

$$
\alpha=\sum_x\min(p(x),q(x))
       =1-\frac12\sum_x|p(x)-q(x)|.
$$

记 $[z]_+=\max(z,0)$。因为两边总质量都是 1，所有短缺的总和恰好等于拒绝概率 $1-\alpha$。拒绝后从残差分布 $r$ 抽一个词就够了 [D]。

$$
r(x)=\frac{[p(x)-q(x)]_+}{1-\alpha},\qquad
P(X=x)=\min(p(x),q(x))+(1-\alpha)r(x)=p(x).
$$

三个边界尤其有用。

- $p=q$ 时整行必然接受。残差分支不会执行，不能去除以零。
- 若草稿根本提不出某个目标词，$q(x)=0$，该词全部由残差分支补足。
- 草稿提出目标禁止的词，$p(x)=0$，这个词必拒。检查[语法掩码](./18C_结构化输出与约束解码.md)时也要核对这一点。

**反例。** 若拒绝后又直接从 $p$ 抽，结果为 $(0.2,0.3,0.2)+0.3p=(0.35,0.39,0.26)$，A 仍然偏少。只检查每轮提交数量很难发现这种偏差。

### 2.3 从一行推广到一条轨迹

前面把历史固定住了。现在假定第 $j$ 行的前缀仍有效。用这个前缀下的真实提议分布和目标分布做同一套修正，第 $j$ 个交付词就服从对应的目标条件分布。若拒绝，到此结束当前块，以修正后的前缀重新开始。若通过，才把下一行当成有效条件。如此逐项相乘，得到目标模型的联合分布 [D]。

这个论证有三项实际前提。

1. $p$ 是希望复现的采样策略经过温度、候选裁剪、约束处理后的分布。$q$ 也必须是生成那份草稿时真正用过的分布。
2. 是否验证一个位置，不能偷看该位置抽到的词再选择性跳过。可以依据已知前缀和抽样前可得的预测来分配预算。第 05B 章会看到调度器为何保留两轮历史。
3. 历史必须匹配。就算所有槽位都并行算出了接受标记，第一处拒绝之后的标记也没有提交资格。

分布保持是理想概率运算下的结论。同一随机种子逐词复现还涉及随机流、舍入、归约顺序和批组成。数值验收另见[第 19E 章](./19E_训推一致性与数值验收.md)。

## 3. 三层草稿网络怎样一次提出多个词

[技术报告第 2.4.3 节](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=14) 描述了三层 Transformer、128 位置滑窗、五个并行预测位置和两个小头。[模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L145-L155) 给出了具体维度。阅读图 10 时先看一块草稿怎样得到，再从验证结果沿回边走一遍 [A][B]。

### 图 10 · 从已知历史到下一组提议

```mermaid
%% arch: dspark-cycle
flowchart TB
    subgraph TARGET["① 目标模型前向"]
        direction LR
        T0["已验证前缀"] --> T1["L0–L36"]:::model --> T2["L37–L39<br/>抽取注意力输入"]:::model
    end

    subgraph FEAT["② 特征融合（在主模型 CUDA Graph 内）"]
        direction LR
        F1["拼接 3 层特征<br/>3 × 5120"] --> F2["main_proj → 5120"] --> F3["一次写入 3 层<br/>草稿 SWA KV"]:::mem
    end

    subgraph DRAFT["③ DSpark 草稿生成"]
        direction LR
        D0["草稿块 5 槽<br/>锚点 + 4 个噪声 token"] --> D1["3 层 DSparkBlock<br/>并行前向"]:::engine --> D2["共享 LM Head"] --> D3["Markov 头 + 置信度<br/>串行 5 微步"]:::engine
    end

    subgraph SCHED["④ 置信度调度"]
        direction LR
        S1["CPU 按历史前缀预测<br/>选择总验证预算"]:::engine --> S2["GPU 在本批排名<br/>分给每个请求"]:::kernel
    end

    subgraph VERIFY["⑤ 验证与提交"]
        direction LR
        V1["主干一次前向<br/>打包变长验证"]:::model --> V2["拒绝采样<br/>u < p / q"]:::key --> V3["提交接受的草稿<br/>+ 1 个新 Token"]
    end

    TARGET --> FEAT --> DRAFT --> SCHED --> VERIFY
    VERIFY -.->|"在目标前向中更新历史特征"| FEAT

    classDef model fill:#3b82f622,stroke:#3b82f6
    classDef kernel fill:#a855f722,stroke:#a855f7
    classDef mem fill:#10b98122,stroke:#10b981
    classDef engine fill:#06b6d422,stroke:#06b6d4
    classDef key fill:#ef444422,stroke:#ef4444,stroke-width:2px
```

图中按完整五位置示意，调度部分画的是启用变长并需要设备修正的路径。固定验证宽度时可跳过这步。主干每一轮先验证旧草稿，目标采样选出新锚点，随后为下一轮起草。

### 3.1 草稿如何看到主干已经读过的内容

[第 04B 章](./04B_mHC与Mega-mHC.md) 讲过每个位置有四路残差。取主干 L37、L38、L39 **进入各层之前**的四路表示，分别沿残差流维度求均值。三份 5,120 维向量按层拼接，之后再投影回 5,120 维。这里有两次不同的合并。先在一层内平均，再在三层间拼接，层次信息仍保留。

把每层缩到一个通道。三层的四路数值分别为 $(1,3,5,7)$、$(0,2,4,6)$、$(2,4,6,8)$，三份均值是 $(4,3,5)$。如果投影权重是一行 $(2,0,-1)$，投影结果为 3。直接把三层都平均成一个标量 4，无法完成相同的投影。

对应 [HF 的主干循环](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1261-L1275) 和 [forward_embed](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1131-L1138) [A]。下面保留影响张量含义的几行，省略无关参数。

```python
# h: [batch, length, 4, 5120]
if i in self.target_layer_ids:
    main_hiddens.append(h.mean(dim=2))     # 进入该层之前
h, pre_mix = layer(h, start_pos, pre_mix, image_mask)
# 循环结束后
main_hidden = torch.cat(main_hiddens, dim=-1)
# 在首个草稿块的 forward_embed 中
main_x = self.main_norm(self.main_proj(main_hidden))
```

让 $T$ 表示需要更新的主干位置数，$N$ 表示本轮起草的请求数，$K$ 表示每条草稿块的宽度。把 batch 和位置维展平之后，可以沿两条路径检查形状 [A][D]。

| 步骤 | 逻辑形状 | 这份数据的去向 |
| --- | --- | --- |
| 三层主干输入的均值拼接 | `[T,15360]` | 每行 BF16 占 30,720 B |
| 共享投影、归一化 | `[T,5120]` | 给三层草稿注意力准备历史 |
| 各层各取一个 KV 头 | `[T,3,512]` | 归一化、旋转、量化后写窗口 |
| 草稿输入 ID | `[N,K]` | 第 0 列为新锚点，其余为噪声 |
| 草稿三层计算、折叠残差流 | `[N,K,5120]` | 给词表投影及置信度头 |
| 基础 logits | `[N,K,129280]` | 各列再逐步加 Markov 修正 |

三层使用同一份主干历史特征，但每层有自己的 KV 投影。[DeepInfer 的 update_main_cache](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L207-L236) 把三份投影一起算出，用 `unflatten` 拆回层轴。表中列的是逻辑视图，实际还要核对压紧、CP 和图填充。对 $N=64,K=3$，草稿输入有 192 行，目标全验证有 256 行，不能拿同一个 $T$ 替代两者。

### 3.2 块内能互相看，为什么不会偷看答案

训练时若把 `return total + 1` 原样送给双向网络，它很容易直接抄出未来。DSpark 给草稿块的输入却是 `[return, noise, noise, …]`，噪声 ID 为 128799。五位置例中，后四列看见的只是占位向量及位置信息。

[HF 的索引构造](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1022-L1031) 展开成所有草稿查询共用的一张表。历史满窗时，历史占槽 0–127，当前块另占 128–132。五个查询的每一行都能看见这 133 个键。历史不足时只取有效部分。主干验证时仍需因果掩码，验证行 0 不能读到 `total` 的实际输入。

[DSparkAttention.forward](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1034-L1077) 可以分三段读。

1. 用主干特征生成 `main_kv`。首次 Prefill 把最后一窗写入环。长度 130 时，保留原位置 2–129，原位置 128、129 落到槽 0、1，后续写入从槽 2 开始。
2. 继续生成时，用草稿输入算本块的 Q 和 KV。主干最近一步按 `start_pos % win` 更新历史槽。本块的 KV 追加到索引可见的另一段。
3. 稀疏注意力输出经逆旋转与分组投影返回主路径。这三层只用滑窗和当前块，没有运行主干 L20 的全局索引搜索。

[HF 参考循环](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1277-L1285) 在 `start_pos == 0` 时只给窗口填历史，返回 `None`。后续才调用 `forward_head`。文件末尾的小模型自测还有自定义参数，核对发布模型要回到配置。实际调度和多请求重排见第 05B 章。

### 3.3 三层网络与五个位置如何共用计算

三层依次运行，每一层同时处理整个草稿块。草稿层沿用残差流和共享专家，路由专家改为 128 选 3。检查[按层切换专家数](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L142-L149)、[共享专家](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L856-L901) 和 [DeepInfer 配置转换](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/hugging_face/config.py#L170-L195) [A]。[第 01 章的参数清单](./01_DeepSeek模型架构.md) 按三层各有 128 个路由专家和 1 个共享专家，另计投影、归一化和两个小头，得到约 14.2254B 个草稿参数。共享词嵌入与词表投影不在此处重复相加。

单个请求一轮有 $K$ 个起草位置，每层产生 $3K$ 次路由指派。按五个位置算是 15 次，动用多少物理专家还取决于重复命中和副本布局。

主干的三个特征提取点与草稿的三层网络分别决定输入宽度和草稿深度。它们恰好都是三，和本书常用的验证配置 `nextn=3` 也恰好相同。缩短起草宽度不会删除草稿层或把特征提取点减成一个。打开 [Lab 1](#lab:layers?phase=draft&layer=40)，对照 L37 与第一层草稿的角色。

## 4. 并行算完以后，为何还要逐词采样

### 4.1 低秩 Markov 头

假设草稿已经在第一位选了 `new`。第二位接 `_id` 和接 `_name` 的相对概率，应该能随第一位的结果变化。并行算出的第二位基础向量看不到刚刚抽中的 `new`。再跑一遍三层网络会损失并行优势，可以把这一步依赖交给一个小头。

令 $h_j$ 为第 $j$ 个位置折叠后的隐藏向量，$d_0=x_t$。用上一个实际选出的词查一行低秩表，得到 $e_j$。本位置打分为

$$
e_j=E[d_{j-1}],\qquad z_j=W_{\rm vocab}\operatorname{RMSNorm}(h_j)+W_2 e_j.
$$

$E$ 和 $W_2$ 都有 $129280\times256$ 个元素。若直接存完整词对偏置，需 $129280^2=16,713,318,400$ 个数。两份低秩矩阵共 66,191,360 个数，相差 252.5 倍。这是转移头的参数比，三层草稿和共享词表投影仍有自己的成本 [D]。

[HF 的 Markov 与置信度头](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1080-L1100) 和 [forward_head](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1140-L1159) 中，下列依赖决定了循环顺序 [A]。

```python
logits = self.head(self.norm(x), full_logits=True)  # 所有位置共用一次大投影
output_ids[:, 0] = input_ids                       # 锚点
for i in range(self.block_size):
    logits_bias, markov_embed = self.markov_head(output_ids[:, i])
    logits[:, i].add_(logits_bias)                 # 只改当前列
    markov_embeds.append(markov_embed)
    output_ids[:, i + 1] = sample(logits[:, i], self.temperature)
```

`output_ids` 需要 $K+1$ 列，基础 logits 只需要 $K$ 列。抽样循环第一次读的是锚点，最后一次写的是第 $K$ 个草稿。序列依赖留在查表、低秩投影和采样之间。低秩投影仍要写出词表宽度的向量，小批量时不能假定它的成本为零。

### 4.2 置信度头预测什么

同一个 $e_j$ 还要与当前位置的隐藏向量拼接，输入宽度为 $5120+256=5376$。线性投影产生一个标量 $s_j$。DeepInfer 部署路径再按温度 $T_j$ 得到 $c_j=\sigma(s_j/T_j)$。它试图预测该位置在前缀有效条件下被接受的概率。**在抽出当前词之前就能得到这个估计。** 这也解释了为什么不能用“抽到的词在目标模型下有多大概率”直接定义调度分数。

HF 参考头返回投影分数。对照 [DeepInfer 的温度和权重](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L52-L82) 与[融合算子](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/dflash.py#L10-L76)，后者用 FP32 累加和 sigmoid，得到可用于前缀累乘的概率。置信度温度与正文生成的采样温度作用于不同对象。前者影响预算排序，后者改变采样分布。

## 5. 从条件接受率到整轮收益

### 5.1 两个 75% 可以对应不同的提交长度

令 $A_j$ 表示前 $j$ 个草稿全部通过，$A_0$ 恒成立。记 $\alpha_j=P(A_j\mid A_{j-1})$。只要已经走到第 $j$ 位的条件成立，前缀的存活概率满足链式法则

$$
S_j=P(A_j)=\prod_{i=1}^j \alpha_i.
$$

一轮若连续接受 $m$ 个草稿，就让前 $m$ 个前缀各贡献一次。逐项取期望，在固定送检 $K$ 个且没有提前停止的条件下，

$$
\tau=1+\sum_{j=1}^{K} S_j.
$$

这里不需要独立性。将每一步的条件接受率都设成同一个 $\alpha$ 才得到几何级数。$\alpha=1$ 时直接取 $K+1$。调度器用预测值 $c_j$ 代入得到估计，实际通过多少还要等验证结果。

| 三个位置 | 第 1 个 | 第 2 个 | 第 3 个 |
| --- | ---: | ---: | ---: |
| 设每步条件接受率都为 75% | 0.75 | 0.75 | 0.75 |
| 到该位为止仍存活 | 0.75 | 0.5625 | 0.421875 |

这一例 $\tau=2.734375$，三个提议里平均接受 $1.734375/3=57.8125\%$。另一个常见的 75% 来自[第 15B 章](./15B_基准测试与复现.md)。绘图直接假设**接受的草稿数除以提议数**为 $a=75\%$，则 $\tau=1+3a=3.25$。两式可以互相核对，固定宽度时 $a=\sum_j S_j/K$。若把两种 75% 当成同一个数，就会高估第一组的有效吞吐。

### 5.2 给出一个能被实验推翻的加速判断

在批量、历史长度和任务相同的条件下，设不用推测时的每步耗时为 $T_0$，使用推测时的整步墙钟为 $T_1$，忽略停止边界。平均每用户速度比约为 $\tau T_0/T_1$。若 $\tau=2.734375$，纯自回归每步 4 ms，使用推测就要在约 10.94 ms 内完成一轮才有增益。9 ms 时约为 1.22 倍，12 ms 时约为 0.91 倍 [D]。

这些数是教学输入。不能仅凭提交词数推断关闭 DSpark 会损失多少吞吐。真实运行要用同一业务样本分别测两条路径，记录提交总数、墙钟、超时和输出空档，并核对质量。变长时还要记录每轮实际送检数。公式中的整步耗时已含可见的等待，不能把互相重叠的区间再加一次。可用 [Lab 6](#lab:whatif) 练习没有配对步时时如何保留待测项。

## 6. 训练时怎样让草稿更容易被接受

### 6.1 哪些参数接收梯度

[报告第 14 页](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=14) 将 V4.1 的训练安排与 V3 的联合预训练区分开。主干预训练后，先冻结主干单独训练 DSpark。后训练中二者继续演进，DSpark 的目标不向主干回传梯度。主干仍能被自己的训练目标更新。这样安排使草稿可以跟随变化的策略，在线服务和训练中的 rollout 都可能受益 [B]。

这里的边界是梯度归属。即使某条草稿没有通过，它仍可帮助研究草稿分布，却不能作为已经交付的动作直接塞进训练轨迹。对齐原则可延伸到[第 19D 章](./19D_异步后训练与多教师OPD.md)。

### 6.2 DeepSpec 的可读训练例

[DeepSpec 的 Qwen3 配置](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/dspark/dspark_qwen3_4b.py#L10-L29) 使用七位置块、秩 256、交叉熵系数 0.1 和 L1 系数 0.9。可以用它理解训练信号。V4.1 发布配置的五位置和报告给出的分阶段训练才是本章的模型依据。不能把这份实验配方的系数写成 V4.1 的生产参数 [U]。

同一仓库还能帮我们区分几个容易混用的名称。下表只比较同一目标 Qwen3-4B 的公开实验配置 [A]。

| 示例 | 起草部分 | 还要检查什么 |
| --- | --- | --- |
| [Eagle3](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/eagle3/eagle3_qwen3_4b.py#L10-L16) | 一层草稿网络，训练展开长度 7 | 展开长度与一次并行块宽指不同的量 |
| [DFlash](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/dflash/dflash_qwen3_4b.py#L10-L28) | 五层，块宽 7，关闭 Markov 头与置信度损失 | 同名 DeepInfer 类加载 V4.1 权重时仍有两个头 |
| [DSpark](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/dspark/dspark_qwen3_4b.py#L10-L29) | 五层，块宽 7，启用两个头 | 从 [VanillaMarkov](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/markov_head.py#L8-L92) 看上一词嵌入，另有[门控与循环变体](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/markov_head.py#L93-L196) |

沿着一个锚点，在代码里核对四件事。

1. **屏蔽未来。** [create_dspark_attention_mask](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/common.py#L78-L106) 用 `kv_idx < anchor_pos` 保留锚点之前的上下文，草稿部分只允许同一块互看。失效块再整体屏蔽。这里的训练掩码演示了防止泄漏的原则，实际滑窗边界以对应模型实现为准。
2. **对齐分布。** [接受率与 L1](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/loss.py#L60-L88) 从同一目标位置的两份 logits 计算概率。在前面的三词例中，L1 距离为 0.6，理论接受率正好为 $1-0.6/2=0.7$。目标词交叉熵只看指定词，分布距离还会惩罚其余词之间的质量错配。
3. **训练预测头。** [置信度损失](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/loss.py#L152-L180) 取 `accept_rate_3d.detach()` 为软标签，算逐项二元交叉熵。`detach` 切断由软标签返回的路径，不能由这一行推断整张图的梯度去向。
4. **检验累积偏差。** 若真实条件概率都是 0.8，预测都是 0.85，单项高估 0.05，但第三个前缀已经从 0.512 变到 0.614。检查[逐位与累乘统计](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/loss.py#L160-L183)时，按任务、位置和有效掩码分别聚合。只统计被送检的草稿会偏向高置信位置。

### 6.3 用最小实验检查推导

下面的程序只需 Python 标准库。它枚举三种提议，先计算直接保留的质量，再把拒绝概率按残差分布还回去。改动 `q`，尝试让某一项变为零，再试 `p == q`。

```python
from math import isclose
p, q = [0.5, 0.3, 0.2], [0.2, 0.6, 0.2]
keep = [min(a, b) for a, b in zip(p, q)]
missing = [a - b for a, b in zip(p, keep)]
alpha = sum(keep)
if sum(missing) > 0:
    residual = [x / sum(missing) for x in missing]
    out = [x + (1 - alpha) * y for x, y in zip(keep, residual)]
else:
    out = keep
assert all(isclose(x, y) for x, y in zip(p, out))
print(alpha, 1 + sum(alpha ** j for j in (1, 2, 3)))  # 0.7, 2.533（约）
```

这个实验只验证单行概率代数。接下来要把同时在途的多条请求、图档位、提议池和首拒位置放回去。读[第 05B 章](./05B_DSpark运行时与调度.md)时，带着开头那条请求。若第二个词被拒，GPU 到底在哪里写回 `-`，下一轮又如何知道应该从哪一行继续？
