# 第 04B 章 mHC 与 Mega-mHC，四条残差流怎样通过一个子层

[上一章](./04_Engram与mHC.md)的「苹果」在 L1 收到了四份不同的增量。注意力的输入宽度却仍然是 5,120。四份向量从哪来？只送一份进注意力，其余信息还在吗？

把手指放在 L1 注意力的入口，跟踪同一个 token。先用一个坐标算完一次写回，再把隐藏维放大到 5,120。最后看一次真实的调度选择，解释为什么 L1 的注意力和 FFN 会走不同的核。对应[请求 A 的 S15](#lab:tracer@S15)，残差混合在主干反复出现，时间线上只取其中一处说明。

## 1. 四条流只调用一次注意力

### 1.1 从单流残差出发

普通残差连接把原向量加到子层输出上。若把输入归一化包含在 $F$ 中，一个位置的写法是 $x'=x+F(x)$。子层只需提供增量，即便增量为零也可以传下原来的状态。对注意力来说，$F$ 还会读其他位置，这里只写当前行。

现在让这个位置保留四条等宽向量，按行堆成矩阵 $X\in\mathbb{R}^{4\times d}$。四条流沿深度传递，Attention 和 FFN 仍各自接收一条 $d$ 维向量。每经过一个子层，要做三次选择。

| 问题 | 系数 | 在代码里查什么 |
| --- | --- | --- |
| 这次让子层看到哪种组合 | $A$，4 个数 | `pre_mix` 把四路读成一路 |
| 旧信息在四条流之间如何传递 | $B$，16 个数 | `comb` 混合四路旧残差 |
| 新算出的向量分别加多少 | $C$，4 个数 | `post` 把一路结果分给四路 |

这个结构叫超连接（Hyper-Connections）。[流形约束超连接](https://arxiv.org/abs/2512.24880)（Manifold-Constrained Hyper-Connections，mHC）在流与流的混合上施加约束，限制多次相乘时信号被反复放大。Single-Pass mHC 改变 $A$ 的生成与使用时刻。Mega-mHC 是把相邻步骤合并执行的一种内核实现。三者分处不同层次。[报告 §2.4.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=12) [B]

**四份一样的词嵌入怎么开始分工？** [HF 入口](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1252-L1272)把同一个嵌入复制四次，第一次仅取第 0 路。若四路都等于 $x$ 且 $B$ 每行和为 1，旧信息混合后仍是四个 $x$。一旦 $C_i$ 不同且子层输出 $y$ 非零，写回的 $x+C_i y$ 就不同。此后下一次读出可以对这些不同的表示重新加权。四路都属于同一 token，和注意力头、并行 rank 分别计数。[A][D]

### 1.2 手算一次写回和下一次读出

截取四条流中同一个隐藏坐标，取 $x=(1,2,4,8)^\top$。刚结束的子层输出 $y=2$。让每条旧流留下四分之三，把剩下四分之一送往下一条，最后一条送回第 0 条。以下都是教学数值 [D]。

$$
B=\begin{bmatrix}
.75&0&0&.25\\
.25&.75&0&0\\
0&.25&.75&0\\
0&0&.25&.75
\end{bmatrix},
\qquad C=(.5,1,.5,1)^\top.
$$

1. 计算旧流的去向。$Bx=(2.75,1.75,3.5,7)^\top$，例如第 0 条收到 $0.75\times1+0.25\times8$。
2. 分配新信息。$Cy=(1,2,1,2)^\top$。
3. 相加得到四个新坐标 $x'=(3.75,3.75,4.5,9)^\top$。
4. 刚结束的子层还准备了 $A=(.5,.25,.125,.125)$，下一子层读 $Ax'=4.5$，再进行输入归一化。

```widget:mhc-path
```

试着选“误用刚预测的 A”。如果把即将留给下一次的 $(.125,.125,.25,.5)$ 提前用在这里，会读到 **6.5625**。张量形状完全合法，后续的注意力已经拿到了不同的值。这里把系数固定，真实网络中它们会随每个位置的状态改变。

### 1.3 读源码先确定矩阵方向

上面的 $B_{ji}$ 表示从流 $i$ 到流 $j$。但 [`hc_post`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L964-L968) 的 `comb[i,j]` 把源放在第一轴，目的放在第二轴。存储矩阵 $M$ 满足 $M_{ij}=B_{ji}$。按下式读核，$r$ 是隐藏坐标。

$$
X'_{j,r}=C_jY_r+\sum_{i=0}^3 M_{ij}X_{i,r}.
$$

```python
# 单个位置，忽略 dtype 转换。两式给出同一结果。
out = M.T @ X + C[:, None] * Y[None, :]
out = (M[:, :, None] * X[:, None, :]).sum(0) + C[:, None] * Y
```

把上例的 $B$ 换成单位阵做测试，转置错误会被掩盖。保留这个非对称例子，若把源和目的反过来，第 0 条的旧流混合值将是 1.25。两种矩阵的行和、列和都正确，只有逐流比对会发现错误。[DeepGEMM 的下标](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L462-L481)也用 `input_route_idx * kNumRoutes + output_route_idx`。[A][D]

## 2. 一个位置产生 24 个系数

### 2.1 哪个维度参与归一化

[配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L128-L130)给出四条流、20 轮 Sinkhorn 和 $10^{-6}$ 的稳定项。把本次处理的位置数合并成 $T$，每行的系数预测器 $\mathcal H$ 先把四路拉直，得到 `[T, 20480]`。投影权重 `fn` 为 `[24, 20480]`，每个子层另有 3 个缩放参数和 24 个偏置。[参数定义](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L937-L948) [A]

记流数 $n=4$，$d=5120$。用 $\tilde{X}$ 表示拉直后的残差，下面取第 $t$ 行，按 FP32 做归约。

$$
r_t = \left(\frac{1}{n d} \sum_{j=0}^{nd-1} \tilde{X}_{t, j}^2 + \varepsilon_{\text{norm}}\right)^{-1/2}, \quad
z_t = \left(\tilde{X}_t W_{\text{fn}}^\top\right) \cdot r_t \in \mathbb{R}^{24}
$$

[`hc_mixes`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L950-L962) 先转 FP32 再求平方均值。每行有 **一个** $r_t$，覆盖四条流的全部 20,480 个数。上一章的 Engram 门控对每条流各算一个统计量。两者后面还有一次作用于单路 $d$ 维向量的输入 RMSNorm。复现时，三处归约的轴要分别记录。

这里的权重已含系数预测所需的归一化权重，归一化的标量乘法可移至投影之后。对于当前输入 $x$、固定权重 $W$，有 $(r x)W^\top=r(xW^\top)$，所以可以在一次遍历内同时累加投影与平方和。[报告第 12 页](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=12) [B][D]

### 2.2 分成 4、4、16

将 $T$ 行投影堆成 $z$，下标区间沿最后一维切片。设三个缩放数为 $s_0,s_1,s_2$，偏置为 $b$。按 [HF 拆分核](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py#L421-L431)的次序计算。[A]

$$
A_\ell = \sigma\!\left(z_{[0:4]} \cdot s_0 + b_{[0:4]}\right) + \varepsilon_{\text{hc}} \in \mathbb{R}^{T \times 4}
$$

$$
C_\ell = 2 \cdot \sigma\!\left(z_{[4:8]} \cdot s_1 + b_{[4:8]}\right) \in \mathbb{R}^{T \times 4}
$$

$$
\tilde{B}_\ell = \text{reshape}\!\left(z_{[8:24]} \cdot s_2 + b_{[8:24]},\; (4, 4)\right) \in \mathbb{R}^{T \times 4 \times 4}
$$

上式的 $\tilde B$ 使用源码的源流在前布局，经过下一节的归一化得到 $M$，论文左乘的矩阵为 $B=M^\top$。$A$ 和 $C$ 逐分量经过 sigmoid，分别加上小正数、乘以 2。**只有 16 个流间混合系数接受双随机约束**。例如 $A$ 的四个输入都是零，输出之和就接近 2。第 1 节为手算方便选了一组和为 1 的读出系数。

### 2.3 Sinkhorn 第一轮究竟做了什么

想象四个源流都把大部分权重给目的流 0。只做逐行 softmax，每行送出的权重之和都是 1，目的流 0 却可能收到接近 4。想限制两个方向，需要交替把行和、列和拉回 1。

用一个方便手算的例子。取下列正矩阵 $P$，将每个元素的自然对数作为原始 logits。先忽略 $\varepsilon$。[D]

$$
P=\begin{bmatrix}
4&2&1&1\\
2&2&2&2\\
1&1&4&2\\
1&1&2&4
\end{bmatrix}.
$$

- 每行的和都是 8，所以 `softmax(log P)` 等于 $P/8$。行和全为 1，列和为 $(1,0.75,1.125,1.125)$。
- 除以各自的列和，第一行成为 $(1/2,1/3,1/9,1/9)$。列和全为 1，第一行的和却变为 $19/18$。一趟修正会改变另一个方向。
- 再按行归一，随后按列归一。检查两个方向的最大偏差，不能只检查刚除过的那一个方向。

```widget:engram-mhc
```

[`hc_split_sinkhorn_kernel`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py#L433-L460) 每个 token 用一个 64 线程块。下面按它的顺序写出等价的张量运算。先减去行最大值再做 softmax，再在每个元素上加 $\varepsilon$。第一次列除法已经属于第一轮，随后循环 **19 次**。[A]

```python
M = logits.softmax(dim=-1) + eps
M = M / (M.sum(dim=-2, keepdim=True) + eps)
for _ in range(19):
    M = M / (M.sum(dim=-1, keepdim=True) + eps)
    M = M / (M.sum(dim=-2, keepdim=True) + eps)
```

用正文算例和 $\varepsilon=10^{-6}$，第 1 轮最大行和误差约 0.05555，第 2 轮约 0.01106，第 20 轮约 $10^{-6}$。换成“大分差”，固定轮数留下的误差可以更大。实验用浏览器双精度演算，核的指数、倒数、归约次序和舍入还会带来差异 [D]。

### 2.4 限制行和与列和会不会丢信息

假定 $B$ 是理想的非负双随机矩阵。每个输出是若干输入的凸组合。由平方范数的凸性，先对每个输出应用不等式，再利用列和为 1，有 [D]

$$
\sum_j\left\|\sum_i B_{ji}x_i\right\|_2^2
\leq \sum_{j,i} B_{ji}\|x_i\|_2^2
=\sum_i\|x_i\|_2^2 .
$$

于是反复混合时，仅看这条线性路径，范数不会增大，流均值也保持不变。代价是会损失某些方向。把四路全平均，输入 $(1,-1,2,-2)$ 会变成全零。另一方面，真实网络还要加上 $CY$，而 $B$、$C$、$Y$ 也依赖输入。这里的证明不能推出整个 Transformer 的梯度范数一定有界，更不能推出不同执行路径逐位相同。

## 3. Single-Pass 把哪个动作提前了

### 3.1 用子层给时间编号

一个 Transformer 层含 Attention 和 FFN 两个子层。以下的 $\ell$ **每走过一个子层就加一**，所以 L0 的注意力对应 0，L0 的 FFN 对应 1，L1 的注意力对应 2。把归一化包含在 $F_\ell$ 中，$X_\ell$ 是本子层读到的四路输入，暂时忽略 Engram 干预。[报告式 (2) 和式 (6)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=13) [B]

$$
\begin{aligned}
(A_\ell,B_\ell,C_\ell)&=\mathcal H_\ell(X_\ell),\\
Y_\ell^{\rm old}&=F_\ell(A_\ell X_\ell),\\
Y_\ell^{\rm shifted}&=F_\ell(A_{\ell-1} X_\ell),\\
X_{\ell+1}&=B_\ell X_\ell + C_\ell Y_\ell.
\end{aligned}
$$

两种方案在本步各选对应的 $Y_\ell$。Single-Pass 把本次产生的 $A_\ell$ 留给下一次，$B_\ell,C_\ell$ 仍然负责本次输出。改变读出时序会改变网络函数。给训练好的普通 mHC 直接换用上一子层的 $A$，不能期望输出保持一致。

| 消费者 | 当前读出系数的来源 | 新生成的 A 交给谁 |
| --- | --- | --- |
| L0 Attention | 初始化向量 $(1,0,0,0)$ | L0 FFN |
| L0 FFN | L0 Attention | L1 Attention |
| L1 Attention | L0 FFN，作用于 Engram 刚更新的四路 | L1 FFN |
| L1 FFN | L1 Attention | L2 Attention |
| L39 FFN | L39 Attention | 末端折叠，随后输出归一化和词表投影 |

边界见 [one-hot 初始化](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1162-L1167)、[主循环与最后一次折叠](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1260-L1274)。还可看到 DSpark 目标层提取的是四条流的算术平均，和给自身注意力使用的加权读出是两个张量。[A]

### 3.2 对照 HF 的完整 Block

跟着 [`Block.forward`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L970-L996) 读。先圈出两次 `self.hc_pre` 的第二个实参，再查它是在哪一行生成的。[A]

```python
residual = x                                                       # 保存上一子层输入的 4 条流 [B, S, 4, 5120]
# attn_pre 留给下一个子层 FFN，本次 hc_pre 使用传入的 pre_mix。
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

[DeepInfer 的最后一层](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L253-L267) 也要补完待执行的 Post。移位模式使用最后一次保留的读出系数折叠，另一个分支才调用独立 `HCHead`。只看类定义很容易把两条路径都算到一次请求里。

### 3.3 为什么原先要再读一次

把隐藏维分成两块。Post 在第一块上就能算出 $X_\ell$ 这部分的四行值，可是当前的 $A_\ell$ 要等两块的投影部分和与平方和全部到齐。用旧方案时，即使第一块已经算完，也得保留它或再读回来做 Pre。

换成已知的 $A_{\ell-1}$，第一块在片上就能完成两件事。其一，混出这一段单路输入。其二，把这一段对新系数的贡献交给后续归约。RMSNorm 的完整统计量仍需等待。Single-Pass 消掉的是输入混合等待**当前系数**的那条依赖。

```mermaid
%% arch: ch04-mhc-singlepass
flowchart TB
    subgraph V4["传统路径 · 含输入归一化"]
      A["Post 写四路 X"] --> B["读 X 预测当前 A"]
      B --> C["再读 X 并混合"]
      C --> D["输入归一化"]
    end
    subgraph SP["移位后 · 按隐藏维分块"]
      P["更新一块 X"] --> Q["用上个子层的 A 立即混合"]
      P --> R["累加投影和平方和"]
      R --> S["预测新 A 给下个子层"]
      Q --> U["输入归一化"]
    end
```

### 3.4 把 20d、14d、10d 各自加出来

固定一个 token 的相邻子层边界。只数大块主激活的读和写。输入为四路旧残差与单路子层输出，输出为四路新残差和下一子层归一化后的单路输入。$d$ 计元素，BF16 下每 $d$ 为 10 KiB。[报告第 12–13 页](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=12) [B][D]

| 路径 | 逐项核算 | 共计 |
| --- | --- | --- |
| 原有四核 | Post 读 5 写 4，预测读 4，Pre 读 4 写 1，Norm 读 1 写 1 | $20d$，200 KiB |
| 两趟融合 | 读 5 写 4，第一趟同时积累系数。再读 4 做 Pre 和 Norm，写 1 | $14d$，140 KiB |
| 移位且融合 | 读 5，写 4 路残差和 1 路输入 | $10d$，100 KiB |

在[第 15 章的 Decode 例子](./15_性能分析与Benchmark.md)中，每卡 64 条请求，每条验证 3 个草稿，主干处理 256 个查询行。若这些行都经过同一常规边界，四核和移位融合的主激活读写量分别为 **50 MiB 与 25 MiB**。即使本轮只提交 208 个输出，已执行的 256 行仍要记账。

这些式子排除了系数、投影权重、归约工作区、同步和额外量化输出。缓存也会改变实际 HBM 读写。若把 $100$ KiB 直接乘上 80 个入口，会漏掉初始化和中间干预，还可能给截断的 Prefill 尾段多算大量行。要验证收益，需看同形状的设备计数器、耗时与端到端依赖 [D]。

## 4. DeepInfer 何时融合，何时分开

### 4.1 前一子层留下了哪四个张量

在 HF 代码中，每个子层一结束就会交出新残差。DeepInfer [把 Post 延迟到下个入口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L50-L61)。于是 FFN 返回的一份 `hidden_states` 还只是 $Y_{\ell-1}$。想恢复完整主干，还要拿到 `HCLazyPostData`。[A]

| 记录 | 去掉外层单例后的形状 | 下一入口怎样用 |
| --- | --- | --- |
| `residual` | `[T, 4, 5120]`，BF16 | 旧主干 $X_{\ell-1}$ |
| `post_layer_mix` | `[T, 4, 1]`，FP32 | 用 $C_{\ell-1}$ 广播写入 $Y_{\ell-1}$ |
| `comb_res_mix` | `[T, 4, 4]`，FP32 | 用 $M_{\ell-1}$ 混合四路旧值 |
| `pre_layer_mix` | `[T, 4, 1]`，FP32 | 用 $A_{\ell-1}$ 读出更新后的主干 |

拿 [`_mega_mhc` 拆包](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L234-L247)和[重新装包](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L291-L308)对照。旧对象在取出引用后会被清理。调试时如果只在函数返回后查看旧对象，可能已经看不到所需字段。建议在调用前记录各张量对应的行号、设备、形状与少量取值。

### 4.2 L1 Attention 与 L1 FFN 的两条路

进入 L1 时，先完成 L0 FFN 的 Post，得到四路残差。然后 Engram 使用四路内容求门值、写入增量。最后让 L0 FFN 产生的 $A$ 读出**更新过**的主干，同时用这份主干为 L1 Attention 预测新的一组系数。这个先后关系由 [`decoder_layer.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L111-L162) 和 [`_hc_fused_post_pre`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L165-L218) 共同确定 [A]。

```python
# 移位模式下的依赖示意。省略批次外维和量化分支。
X = post(prev_residual, Y_prev, C_prev, M_prev)
if intervention is not None:
    X = intervention(X)              # L1 / L14 Attention 的 Engram
x_in = pre(X, A_prev)
A, C, M = predict(X)
Y = sublayer(rms_norm(x_in))
# 返回 Y 和 (X, C, M, A)，下一处才完成 Post
```

给第 1 节的四路新坐标再加一个极简干预 $(2,0,0,0)$，读出将从 4.5 变成 5.5。若先读再干预，本层注意力看不到这 1 的差值。真实门值依赖写入前的四路内容，还会进一步改变新系数的预测。没有接口可以把这段回调插到当前 Mega-mHC 内部，所以这一次走拆分路径。

再看同层的 FFN 入口。它接收注意力结果和完整的延迟记录，没有这次查表回调，仍有机会融合。**判断单位是子层入口。**

### 4.3 逐项核对融合条件

先检查[初始化时的静态条件](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L83-L93)。要求 `hc_mult=4` 且 `fn.shape[1]` 能被 $4\times16\times64=4096$ 整除。本模型 $20480/4096=5$。再检查[当次调用的输入](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L185-L218)。上一输出必须为二维，延迟记录及 `post_layer_mix` 有效，没有中间干预。[A]

| 入口 | 为什么走这条路 | 先查什么 |
| --- | --- | --- |
| L0 Attention | 首次展开，缺少前驱 Post | 嵌入复制后是否读取流 0 |
| L1、L14 Attention | 有 Engram 干预 | 写入前后四条流和门值 |
| 包含上述层的所有主干 FFN | 可能满足融合条件 | 前驱记录、目标量化输出 |
| L20 Attention，启用 compact 的 Prefill | 可能分别处理 full 与 compact 两份输入 | 记录两次调用各自的行数 |
| 模型末端 | 再没有下个入口来消费最后的 Post | 最后折叠与归一化 |

以 40 层主干、每个入口调用一次的常规 Decode 为例，80 个子层入口中减去三个特殊注意力入口，还有 77 个融合候选 [D]。这个数不含草稿层和末端收尾。启用 [L20 的双路径](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L134-L152) 后，不能用它预测一批 Prefill 的调用数。跨后端运行还要核对二进制和设备支持。

**移位也可以拆核执行。** [`_hc_pre`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L310-L356) 在移位模式分别做投影归一化、系数拆分、Sinkhorn 和输入归一化。`mhc_pre_big_fuse` 出现在非移位分支。试着从这里追到 [TileKernels](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/sinkhorn_cuda.py#L10-L100)，比较调用方传入的迭代次数与辅助函数的默认值。推导本模型时用配置传下来的 20。

## 5. Mega-mHC 内部怎样生产两份结果

### 5.1 从一次调用找到数据的所有读者

打开 [DeepGEMM 的输入输出契约](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/apis/mega_mhc_inference.hpp#L12-L61) 和 [DeepInfer 的调用点](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L243-L308)。前一条子层交出的 $Y$ 在 API 中叫 `x`。输出包含下一份延迟记录，以及即将进入 Attention 或 FFN 的输入。后者还可能分叉成以下布局 [A]。

- 单路 BF16 输出供需要高精度输入的路径使用，DeepInfer 也会为它分配缓冲。
- 普通 MXFP8 输入按 32 个元素一组。每行 160 个 UE8M0 缩放值，CUDA 打成 40 个 int32，Ascend 打成 80 个 int16。下游按约定步长解释，不能直接把行主序缓冲当成列主序传入。
- 对称缓冲路径可以把 routed 与 shared 的缩放分别写到目标布局。若用 128 粒度，调用方先拿 BF16 再单独转换。检查是否融合时别漏掉这个独立量化核。

[CUDA 主机端](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/apis/mega_mhc_inference.hpp#L192-L222) 在仅输出 FP8 的调用中还会借用工作区存放 BF16 中间值。这个细节解释了为什么边界公式推出的 100 KiB 不能直接充当 profiler 的读写字节数。

### 5.2 沿着 SM100 的一个隐藏维分块走

[设备端分工](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L69-L105) 使用六个 Warp Group（WG）。一个 WG 有四个 warp。假设一个任务处理 64 个 token 的某段隐藏维。计算依赖按表从上到下阅读，不同任务可以交错。[A]

| 执行者 | 从哪里读 | 产物与交接 |
| --- | --- | --- |
| [WG0](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L165-L261) | TMA 搬入残差、子层输出与 `fn` | 准备块并驱动系数投影的矩阵乘 |
| [WG1、WG2](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L431-L518) | 旧流、上一子层输出与系数 | 算 Post，写新流，累加输入混合与平方和，向投影提供数据 |
| [WG3](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L549-L630) | 张量内存 TMEM 里的累加值、各块统计量 | 把每段的部分和送到工作区 |
| [WG4](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/sm100_mega_mhc_forward.cuh#L20-L111) | 本行的投影和平方和 | 分出 24 个数，算 sigmoid、Sinkhorn，保存新系数 |
| [WG5 与结束 Post 后的工作组](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L637-L660) | 混合后的单路输入与统计量 | 执行归一化与可选的量化，向子层交付输入 |

**舍入位置也是接口。** [WG1、WG2 的 Post](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L464-L494) 用 FP32 累加，得到新流后先舍入为 BF16，随后再扩到 FP32 继续算平方和和读出。这样读者看到的是与写回值相同的残差。若重写时直接使用更早的 FP32 寄存器值，保存的残差仍然正确，下一份系数却可能偏离。

```layout:residual
┌──────────────────────────────────────────────────────────────────────────────┐
│  1. 残差主干 X_l [B*S, 4, 5120] BF16 (单 token = 4 × 5120 × 2 B = 40 KiB)    │
├──────────────────┬──────────────────┬──────────────────┬─────────────────────┤
│ Stream 0 (10 KiB)│ Stream 1 (10 KiB)│ Stream 2 (10 KiB)│ Stream 3 (10 KiB)   │
│  [h_0 .. h_5119] │  [h_0 .. h_5119] │  [h_0 .. h_5119] │  [h_0 .. h_5119]    │
└──────────────────┴──────────────────┴──────────────────┴─────────────────────┘
     ▲  Single-Pass Mega-mHC 沿 H 切 BLOCK_K=64, 以 Split-K=16 为例
     └─ 按主激活口径读 X_{l-1} 一次 (40 KiB) + 写 X_l 一次 (40 KiB) + Y_{l-1}/X̄_l (20 KiB) = 100 KiB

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
│  3. WG4 Mix Worker 单 Warp 寄存器驻留：20 步 Sinkhorn 用 warp 内归约       │
├──────────┬──────────┬─────────────────────────────────────────┬──────────────┤
│ Lane 0-3 │ Lane 4-7 │          Lane 8-23 (Comb 4×4)           │ Lane 24-31   │
│ Pre (4)  │ Post (4) │  r0:[ 8..11]  r1:[12..15]               │   不存系数   │
│ sigmoid  │ 2·sigmoid│  r2:[16..19]  r3:[20..23]               │   参与洗牌   │
│ + pre_eps│          │  行和: warp_reduce_sum<4> (lane ^1, ^2) │              │
│          │          │  列和: __shfl_xor_sync(lane ^ 4)  r0↔r1 │              │
│          │          │        __shfl_xor_sync(lane ^ 24) r01↔23│              │
└──────────┴──────────┴─────────────────────────────────────────┴──────────────┘
```

图中共享内存按[布局常数](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/layout/mega_mhc.cuh#L14-L50)和[数组定义](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/layout/mega_mhc.cuh#L140-L178)相加，仅计数据数组，不含屏障和额外对齐。各组寄存器预算按每线程 $32+2\times136+2\times40+96=480$ 求和，再乘每组的 128 个线程，合计 61,440，满足该核静态断言。实际占用还要看编译产物 [A][D]。

### 5.3 隐藏维为什么有时切成 16 段，有时更多

若 $T=256$，沿 token 方向只有 $\lceil 256/64\rceil=4$ 组。把 $d=5120$ 沿隐藏维再拆为 80 个宽 64 的块，同一组 token 就能交给多个 SM 并行处理。代价是必须等同一行的部分和到齐。

[`get_num_splits`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/impls/sm100_mega_mhc_inference.hpp#L46-L58) 有两条分支。启用该库的确定性算法时取默认拆分数 16。否则按 token 块数、隐藏块数和 SM 数估计需要几波任务，再回算能均匀分工的段数。以下是从该函数转写的整数例子，`sm=128` 只作输入示范 [A][D]。

```python
from math import ceil
m, k, sm = 4, 80, 128
waves = max(1, m * k // (4 * sm))           # 1
limit = min(64, max(16, ceil(waves*sm/m))) # 32
splits = ceil(k / ceil(k / limit))         # 27
```

取 16 段时每段 5 个块，4 组共有 64 个任务。取 27 段时，26 段各 3 块，最后一段 2 块，共 108 个任务。[块分配](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L59-L67)和[工作区](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/layout/mega_mhc.cuh#L94-L138)要一起看。每个任务都要记录 24 路投影和两类平方和。段数多了，工作区和归约开销也在变。

### 5.4 为什么列求和使用异或 4 和 24

[Mix 的第一轮](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/sm100_mega_mhc_forward.cuh#L58-L109) 把 24 个值分布到同一 warp 中。lane 0–3 处理 Pre，4–7 处理 Post，8–23 处理四行 Comb。后八个 lane 不保存输出，但仍需遵守整 warp 洗牌的参与约束。

```cpp
// 单个 warp 分为 Pre (0..3)、Post (4..7)、Comb 4×4 (8..23) 和不存系数的 lane (24..31)
const auto sinkhorn_normalize = [&](float value) {
    value = is_comb_lane ? value : 0.0f;
    const float row_max = math::warp_reduce_max<kNumRoutes>(value);   // 4-lane 子组内规约最大值
    value = __expf(value - row_max);
    float row_sum = math::warp_reduce_sum<kNumRoutes>(value);         // 4-lane 子组内求行和
    value = value * math::fast_rcp(row_sum) + mix_args.sinkhorn_eps;

    const auto get_col_sum = [](const float& element) {
        // 利用 XOR 蝶形洗牌直接跨行求 4x4 矩阵的列和，先异或 4 合并相邻行，再异或 24 合并两对行。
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

盯住列 0 所在的四个 lane，分别是 8、12、16、20。先用 `lane ^ 4` 交换第一对与第二对各自的两个数。再用 `lane ^ 24`，8 读到 16 的部分和，12 读到 20 的部分和。若误用 `lane ^ 8`，8 将读到 0，碰到了 Pre 的位置。这里省掉的是矩阵行列交换所需的共享内存，跨 Split 的等待依然存在。

### 5.5 Ascend 上保持什么不变

[DeepGEMM-Ascend 入口](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_mhc.hpp#L11-L91) 用 `__mix__(1, 2)` 协作。它把加权写回组织成 Post MAD，使用 Cube 做矩阵计算、Vector 做向量处理。以源码注释里的 16 行块为例，把四路残差与单路输出放入同一乘法的两段，系数矩阵负责为每个 token 选中自己的输出。数据在 L1、L0C 与 UB 之间交接，还要考虑 L1 bank 冲突。

迁移时先用第 1 节的非对称例子验证源流和目的流，再核对 BF16 的舍入点和 FP8 缩放字的解释方式。CUDA 的 lane 编号、TMEM 布局与拆分启发式只属于前一节指定的实现。

## 6. 训练、重算与数值验收

### 6.1 通往梯度的第二条路

报告说明预训练保留多核实现，输入系数仍按移位规则使用 [B]。这条规则在反向也有影响。只看一步，记 $u_\ell=A_{\ell-1}X_\ell$，$G$ 为损失对 $u_\ell$ 的梯度，形状为 $1\times d$。按普通实数微分 [D]

$$
\frac{\partial L}{\partial A_{\ell-1}}=G X_\ell^\top,\qquad
\left.\frac{\partial L}{\partial X_\ell}\right|_{u}=A_{\ell-1}^\top G .
$$

第一项需要回到上个子层的预测器。第二项只是一部分贡献，还要汇合 Post 的直接残差路径和当前系数网络等分支。重算如果把上一子层生成的 $A$ 当作常量截断，前向数值能完全相同，预测器收到的梯度却不完整。

举一个仅检验梯度连通性的单坐标反例。这里直接把读出系数当作自变量，忽略 sigmoid 约束。让 $A_0=(a,0,0,0)$，令 $X_1$ 的第 0 路为 3 并且与 $a$ 无关，取 $L=(3a)^2/2$。当 $a=0.5$，损失为 1.125，$\partial L/\partial a=4.5$。把 $A_0$ 的计算图断开，损失不变，这条梯度贡献变为零。可以在[第 19B 章](./19B_分布式训练基础设施.md)继续做微批和共享参数的检查。这里没有假定生产训练器的流水线通信格式 [U]。

### 6.2 从第一处异常选检查点

| 现象 | 第一组对照 | 能排除什么 |
| --- | --- | --- |
| 从首层就错 | 复制四路，固定 one-hot，与取第 0 路比较 | 先排除展开和流次序问题 |
| 写回不对，两向和却都对 | 用非对称 $M$ 对照 [`einsum('tij,tih->tjh')`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/tests/test_mega_mhc.py#L144-L151) | 发现行列互换或 Post 广播错轴 |
| 只在 L1、L14 跳变 | 保存 Engram 前后四路、`A_prev` 和读出值 | 区分干预顺序和查表问题 |
| 新残差一样，下一组系数不同 | 对照 BF16 舍入、RMS 范围、投影与每轮行列和 | 缩小到首个偏离的归约或精度边界 |
| 只在图回放异常 | 按 [CUDA Graph 测试](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/tests/test_mega_mhc.py#L266-L327)比较流、首次预热、拆分数和工作区复用 | 区分图捕获与普通执行 |
| 核变快，整步不变 | 分开计常规边界和三个例外，再查最后实际消费者 | 核耗时与可见等待分别验收 |

CUDA 的 [Split 屏障按 stream 管理](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/impls/sm100_mega_mhc_inference.hpp#L79-L100)，首次初始化要在捕获前完成，共用屏障的调用要有序。测量时固定 $T$、输出布局、确定性分支和真实调用次数。教材未在设备上实测本章融合核的延迟 [U]。

### 6.3 源码入口与下一步

以下索引对应本章的固定源码版本 [A]。从输出差异回查时，先看 [DeepGEMM 数值参考](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/tests/test_mega_mhc.py#L123-L195)，再进同形状的设备内核。

| 模块 | 固定版本 | 建议核对 |
| --- | --- | --- |
| 模型配置 | [HF config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L128-L130) | `hc_mult=4`, `hc_sinkhorn_iters=20`, `hc_eps=1e-6` |
| HF Single-Pass | [HF inference/model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L909-L997) | `Block` 实现移位系数 `hc_mixes/hc_pre/hc_post` |
| HF TileLang 核 | [HF inference/kernel.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py#L407-L474) | `hc_split_sinkhorn_kernel`（单 token 64 线程） |
| TileLang 融合回退 | [TileKernels pre_big_fuse_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_big_fuse_cuda.py#L12-L138) | 非移位 mHC 的线程分工与融合 |
| TileLang Sinkhorn | [TileKernels sinkhorn_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/sinkhorn_cuda.py#L10-L100) | 独立前向/反向 Sinkhorn TileLang 核 |
| TileLang Split | [TileKernels pre_split_mixes_cuda.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_split_mixes_cuda.py#L10-L70) | 独立拆分 `pre/post/comb` 核 |
| DeepInfer 调度 | [DeepInfer v4_modules/hc.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L50-L357) | `HCLayerMixin`、`use_mega_mhc`、`_mega_mhc` 与回退路径 |
| DeepInfer 组合算子 | [DeepInfer mhc_modeling.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mhc_modeling.py#L22-L142) | `mhc_head` 与 `mhc_pre_big_fuse` 编排 |
| DeepInfer 接口 | [DeepInfer mhc_ops.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mhc_ops.py#L20-L143) | 封装 `tf32_hc_prenorm_gemm` 与 TileKernels |
| DeepGEMM API | [DeepGEMM mega_mhc_inference.hpp](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/apis/mega_mhc_inference.hpp#L12-L160) | 完整契约、Split-K 屏障与 FP8 SF 布局 |
| DeepGEMM 布局 | [DeepGEMM layout/mega_mhc.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/layout/mega_mhc.cuh#L10-L120) | `BLOCK_M=64`, `BLOCK_K=64`, `kDefaultNumSplits=16，运行时还会选择拆分数` |
| DeepGEMM SM100 核 | [DeepGEMM sm100_mega_mhc_inference.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L29-L180) | Blackwell `tcgen05` / `TMEM` 6-WG 持久化融合核 |
| DeepGEMM Epilogue | [DeepGEMM sm100_mega_mhc_forward.cuh](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/sm100_mega_mhc_forward.cuh#L19-L150) | 单 Warp Sinkhorn + UE8M0 FP8 打包 |
| DeepGEMM Ascend 核 | [DeepGEMM-Ascend mega_mhc.hpp](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_mhc.hpp#L11-L100) | Ascend `__mix__(1, 2)` Cube+Vector 混合核 |

回到开头，L1 注意力只读一条混合后的输入，四路仍由残差记录保管。L37 至 L39 的输入还会被另一个消费者读取。[第 05 章](./05_DSpark推测解码.md)接着解释草稿模型如何使用这些特征。
