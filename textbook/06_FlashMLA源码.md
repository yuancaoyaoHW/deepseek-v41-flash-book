# 第 06 章 FlashMLA 源码导读

生成下一个 token 时，模型从滑动窗口里找到一条近期记录，又从压缩缓存里找回一条更早的记录。**两条记录分开存，注意力权重该怎么算？**

FlashMLA 按两份位置列表读出键值向量（KV），用当前查询逐一打分。关键在最后一步，**两份缓存里的有效记录共用一个分母**。

前 3 节讲计算过程。第 4 节用普通核拆解线程分工，第 6 节再回到模型实际选用的融合核。熟悉稀疏注意力的读者可以直接看 [Blackwell SM100 / SM103](#ch:06_FlashMLA源码@sec-8) 或 [Ascend 950](#ch:06_FlashMLA源码@sec-15)，再读[第 6 节的融合实现](#ch:06_FlashMLA源码@sec-20)。

## 1. 两份缓存，一次注意力

先看一个查询头。它给两条记录打出的分数分别是 $0$ 和 $\ln 3$。Softmax 先对分数取指数，得到 1 和 3，再分别除以总和 4。

假设两个值向量在第 0 维分别是 2 和 6。先忽略舍入，关闭可选的 `attn_sink`，算出输出的第 0 维。

| 来源 | 指数值 | 权重 | 输出贡献 |
| :--- | ---: | ---: | ---: |
| 近期窗口 | 1 | 1/4 | 2 × 1/4 = 0.5 |
| 压缩历史 | 3 | 3/4 | 6 × 3/4 = 4.5 |

输出是 **5**。如果先在每份缓存里分别做完 Softmax，再把两个结果平均，就会得到 4。这样做丢掉了两边权重总量的差别。

解码接口还会返回一个数 `lse`，即各项指数之和的自然对数。这里它等于 $\ln 4$。后面把一行注意力拆给多个线程块算时，每块都要留住自己的权重总量，才能还原这个 5。

滑动下面的控件，改变历史记录的相对权重。观察分母怎样变化，再把权重恢复到 3。第 3 节会解释加上一个只占分母的位置后，为什么返回的 `lse` 不变。

```widget:flashmla-softmax
```

## 2. 从 DeepInfer 找到两条记录

### 2.1 谁选位置，谁算权重

模型把最近一段上下文保存在滑动窗口里，直接按窗口范围取位置。压缩历史的位置则由 Indexer 打分，DeepSelect 选出 Top-K，DeepInfer 再把选中的逻辑位置换成缓存里的物理槽号。详见 [index_attn.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L480-L511) 和[第 10 章 DeepSelect](./10_DeepSelect源码.md)。`[A]`

**检索分数决定读哪几行，注意力分数决定每行贡献多少。** FlashMLA 得到的是位置列表，它用查询向量和选中的 KV 重新打分，才得到第 1 节的 1/4 和 3/4。

例如每页有 64 个槽，物理页 3 的第 5 号槽写成 `3 × 64 + 5 = 197`（从 0 计）。调用方传入 197。`head64` 根据页大小和实际步长把它换成搬运坐标。这个版本的普通解码接口保留了 `block_table` 和 `cache_seqlens` 两个旧参数，传入的值会被忽略。[接口说明](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/flash_mla_interface.py#L78-L118) `[A]`

### 2.2 为什么压缩主缓存叫 extra

读 [V4Attention._decode_attention](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L687-L729) 时，先找到 `if self.use_swa`。在这个分支里，DeepInfer 把滑动窗口（SWA）放进第一个参数，把压缩历史放进第二个参数。下表按普通解码的 Python 参数名对照。`[A]`

| 用途 | DeepInfer 中的缓存 | FlashMLA 中的缓存和索引 |
| :--- | :--- | :--- |
| 近期窗口 | `swa_cache` | `k_cache` 和 `indices` |
| 压缩历史 | `ca_cache` | `extra_k_cache` 和 `extra_indices_in_kvcache` |

DeepInfer 说的“主”描述这份缓存保存什么。FlashMLA 说的 `extra` 描述它排在第几个参数。关闭 SWA 时，`ca_cache` 可以排到第一位，仍须满足第一位的格式要求。

**第一份缓存要用 FP8，第二份才可以选 FP4。** [C++ 分发器](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/sparse_decode.cpp#L289-L296) 读取缓存的最后一维来判断格式，拒绝把 288 字节的行放进第一份缓存。两份缓存各自用自己的索引，两边相同的槽号可以指向完全不同的向量。`[A]`

| 一行的用途 | 数据和缩放因子（scale） | 占用 |
| :--- | :--- | ---: |
| 注意力 FP8，`V41_FORMAT` | 512 个值，每 32 维一个 scale | 512 + 16 = **528 B** |
| 注意力 FP4，`V41_FP4_FORMAT` | 512 个值，每 16 维一个 scale | 256 + 32 = **288 B** |
| 检索 FP4，`FP4_INDEX_KV_FORMAT` | 128 个值，每 32 维一个 scale | 64 + 4 = **68 B** |

前两行把每个 token 的数据和 scale 紧挨着存。第三行在一个块里分开存放数据和 scale，只供 Indexer 选位置。[DeepInfer 格式定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L95-L120) `[A]`

### 2.3 一次查询的输入和输出

在 [decode_mla_mqa_sparse](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/attention_backend.py#L103-L139) 里先看 `fused_norm_rope_cast_kwargs`。有融合参数时函数直接走 `.decode` 并返回。这里先沿另一条分支进入 `flash_mla_with_kvcache`，这样可以单独观察注意力的输入和输出。`[A]`

把第 1 节的例子放进真实的张量维度。设一个请求、一个查询位置、64 个查询头，给两份索引各预留 64 个位置。每份只填一个有效槽号，余下填 `-1`。

| 普通解码接口 | 例子中的形状 | 怎么读 |
| :--- | :--- | :--- |
| `q` | `[1, 1, 64, 512]` | 每个头有一个 512 维查询 |
| 两份索引 | 各 `[1, 1, 64]` | 64 个头共用同一组位置 |
| `out` | `[1, 1, 64, 512]` | 第 1 节算的是其中一个分量 |
| `lse` | `[1, 64, 1]` | 每个头和查询位置各有一个数 |

两个 64 含义不同。即使把索引宽度扩到 512，查询头数仍是 64。这 64 个头共享一个 KV 头，各自用自己的查询算出一组权重。这就是多查询注意力（MQA）。

[Python 包装层](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/flash_mla_interface.py#L124-L182) 检查调度信息后调用 `sparse_decode_fwd`。[C++ 入口](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/sparse_decode.cpp#L176-L448) 根据头数、格式和索引宽度选择内核。例子里宽度之和是 128，无需拆分，一个 CUDA 线程块就能算完这次查询。`[A]`

## 3. 分块后怎样共用一个分母

### 3.1 Online Softmax 的累加机制

回到两条记录。先读窗口，留下分子 2、分母 1。再读压缩历史，分子加上 $3 \times 6$，分母加上 3。最后用 20 除以 4，仍然得到 5。**只需保留累加值，无需存下每一项分数。**

真正的实现还要防止指数溢出。它给一行分数选一个共同的参考值 $m$，让分子和分母都除以 $2^m$，比值不变。先以 CUDA 的 `exp2f` 写法为例，把每个有效位置的分数换到以 2 为底的刻度。$q$ 是当前头的查询，$k_j$ 是第 $j$ 个候选的键，$v_j$ 是对应的值。`[A]`

$$
p_j = (q \cdot k_j)\,\mathrm{sm\_scale}\,\log_2 e
$$

设旧的分子向量为 $O$，分母为 $\ell$。读入新块 $B$ 时，若参考值改成 $m'$，旧结果也要换到这个刻度。先计算换算因子 $r$ 和当前块的权重 $s_j$，再更新两项累加值。

$$
r=2^{m-m'}, \qquad s_j=2^{p_j-m'}
$$

$$
\begin{aligned}
\ell' &= r\ell + \sum_{j\in B}s_j \\
O' &= rO + \sum_{j\in B}s_j v_j
\end{aligned}
$$

举例说，第二条记录进来时，如果把参考值调高到 $\log_2 3$，原来的两项就一起除以 3。结果变成 $(2/3 + 6)/(1/3 + 1)$，仍然是 5。

### 3.2 哪些位置算进分母

对一行查询，普通解码的每份索引都有两个限制。先按该请求的 `topk_length` 或 `extra_topk_length` 截取前缀，省略长度时使用整行。再排除其中的 `-1`。内核不会替调用方检查正索引的上界，越界值必须在传入前处理。[CUDA 的掩码处理](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L550-L595) `[A]`

可选的 `attn_sink` 可以看成一个只参与分母、贡献向量为零的位置。设某个头的 sink 分数是 $a$，只要有一条有效记录，普通解码就按下式返回结果。

$$
\mathrm{lse}=m\ln 2+\ln\ell,\qquad
\mathrm{out}=\frac{O}{\ell+2^{a\log_2 e-m}} .
$$

关闭 sink 相当于令 $a=-\infty$。如果打开它并设 $a=0$，第 1 节的分母从 4 变成 5，输出从 5 变成 **4**，返回的 `lse` 仍然是 $\ln 4$。如果整行没有有效记录，普通解码约定 `out = 0`、`lse = +∞`。[写回逻辑](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L283-L330) `[A]`

## 4. Blackwell 如何算完 64 个头

### 4.1 哪些数据值得留在片上

如果每个头都单独从显存读一遍相同的 KV，就会重复搬运和反量化。Blackwell SM100 / SM103 的普通解码核 `head64` 让一个线程块（CTA）负责 64 个头。它把查询 **Q** 留在片上，每次取回一块 KV，让所有头共享。处理完一块，只要更新输出累加值 **O** 和少量归一化统计量，下一块就可以复用原来的空间。

考虑两种片上存储。共享内存（SMEM）暂存刚搬来的字节和还原后的向量。张量内存（TMEM）保留反复使用的 Q、当前块的点积 **P** 和跨块累加的 O。光是 O 就有 `64 × 512` 个 FP32 数，占 128 KiB。[head64 配置](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L48-L85) `[A]`

读图 5a 时先在 `head64 Decode` 页签找到 O、Q、P 三段。点击「工程详图」可对照旧版 Hopper 的寄存器压力。其余两个页签的融合核留到第 6 节再看。

```mermaid
%% arch: ch06-sm90-vs-sm100-tmem
flowchart TB
    subgraph SM90["Hopper SM90（2026.09.30 已移除 · ba89a346）"]
        direction LR
        R90["统一 RF 65,536 regs<br/>WGMMA O 独占 32,768 (50%)"] --> SPILL["反量化和 Softmax<br/>共享剩余寄存器"]:::key
    end

    subgraph SM100["Blackwell SM100 / SM103（普通解码）"]
        direction LR
        TMEM["独立 TMEM 512 列<br/>O:[0..256) · Q:[256..384) · P:[400..464)"]:::mem
        WG["3-WG 动态寄存器重配<br/>WG0:224 · WG1:72 · WG2:208"]:::kernel
        DUAL["Dual-GEMM 双轨 64 头折叠<br/>64 个头共享同一块 KV"]:::model
        TMEM ~~~ WG ~~~ DUAL
    end

    BND["跨仓边界：Lightning Indexer / Top-K 不在本仓，由 DeepInfer + DeepSelect 传入 indices"]:::muted

    SM90 -->|"架构代差：tcgen05 + TMEM"| SM100 -.-> BND

    classDef model fill:#3b82f622,stroke:#3b82f6
    classDef kernel fill:#a855f722,stroke:#a855f7
    classDef mem fill:#10b98122,stroke:#10b981
    classDef key fill:#ef444422,stroke:#ef4444,stroke-width:2px
    classDef muted fill:#64748b14,stroke:#64748b,stroke-dasharray:4 3
```

### 4.2 从物理槽号到加权和

一个 CTA 有 384 个线程，分成三个线程组（Warpgroup，简称 WG）。每组有四个 32 线程的 Warp。下面按**同一块 KV 的数据依赖**读，几块 KV 可以同时处在不同步骤。[线程分工](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L48-L64) `[A]`

1. **找行。** WG1 的 Warp 7 读取物理槽号，算出搬运坐标，并标记哪些位置有效。
2. **搬运。** WG1 的 Warp 5 用 `tma_gather4` 每次取四行，把量化数据连同 scale 搬进 SMEM。
3. **还原。** WG2 按 FP8 或 FP4 格式解码，再乘以 scale。两种输入到这里都变成同样布局的 BF16 向量。
4. **打分。** WG1 的 Warp 4 发起第一次矩阵乘法 $QK^\mathsf{T}$，WG0 合并部分点积、屏蔽无效位置、计算指数权重 **S**。
5. **累加。** Warp 4 再发起 $SV$。同一份向量在打分时当 K，在累加时当 V，切换读取视图就能再用一次。WG0 最后完成归一化和写回。

图 5b 沿一列看并行，沿同一颜色看一块数据经过哪些角色。在「矩阵乘法」页签里，Warp 4 的两次计算之间还有一次与 WG0 的交接。[矩阵乘法与同步](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L473-L505) `[A]`

```mermaid
%% arch: ch06-sm100-pipeline
flowchart TB
    subgraph PIPE["SM100 head64 Sparse Decode · 5 角色并发软件流水（Iter k / k+1 / k+2 重叠）"]
        direction LR
        W7["Warp 7 (72r)<br/>槽号 → 搬运坐标"] -->|"坐标就绪"| W5["Warp 5 (72r) · TMA<br/>gather4 (4×288B=1152B)"]:::mem -->|"bar_raw_ready"| WG2["WG2 (128T·208r)<br/>PRMT+cvt → SW128 STS.128"]:::kernel -->|"向量就绪"| W4["Warp 4 (72r) · tcgen05<br/>QKᵀ → P"]:::key --> WG0["WG0 (128T·224r)<br/>算权重 S · 调整 O"]:::mem --> SV["Warp 4<br/>SV → O"]:::key
    end

    subgraph HW["片上存储预算（零溢出门禁）"]
        direction LR
        SMEM["SMEM 218.0 / 227 KiB<br/>union 复用 200 KiB Q/O 与 KV"]:::mem ~~~ TMEM["TMEM 512 cols<br/>O:0–256 · Q:256–384 · P:400–464"]:::mem
    end

    PIPE -.->|"mbarrier 环无锁交接"| HW

    classDef kernel fill:#a855f722,stroke:#a855f7
    classDef mem fill:#10b98122,stroke:#10b981
    classDef key fill:#ef444422,stroke:#ef4444,stroke-width:2px
```

### 4.3 为什么一次点积要分两路

每个头有 512 维。按 64 维分成 8 段后，一路算第 0、2、4、6 段，另一路算第 1、3、5、7 段。这样，64 个头的两组数据正好排进 TMEM 的 128 行。源码把这种做法叫作 Dual-GEMM。`[A]`

例如某个头对某条记录的两路部分点积是 3 和 5，合起来是 8。WG0 通过 `p_exchange_buf` 交换并相加，再缩放、取指数。这里拆开的是**同一对向量的维度**。[点积归约](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L196-L225) `[A]`

### 4.4 为什么可以推迟缩放

`head64` 还会**推迟缩放**。每个头改写一次 O 要读写 512 个分量，代价比调整一个分母大。第 3 节的参考值 $m$ 在源码中叫 `mi`。WG0 用 `__any_sync` 在 Warp 内投票，只有出现 `cur_pi_max - mi > 6` 才进入缩放分支，届时各行再分别更新参考值。否则保留旧值，即 $r=1$。回到第 3 节，$\log_2 3$ 本身达不到这个阈值。[WG0 的缩放判断](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L221-L276) `[A]`

### 4.5 什么时候启用 Split-KV

到这里，一个 CTA 已经能逐块算完任意长的候选列表。问题在于，如果只有少数查询，每条却要读很多块，其余计算单元可能闲着。**Split-KV 把同一个查询的候选区间分给多个线程块，再合并结果。**

普通 CUDA 解码在 `topk + extra_topk > 640` 且 `enable_batch_invariant=False` 时启用这条路径。这里比较的是两份索引张量的**预留宽度**。进入调度器后，才用每个请求的**有效长度**分配工作。[开关条件](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/sparse_decode.cpp#L207-L229) [调度入口](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/sparse_decode.cpp#L386-L442) `[A]`

| 预留宽度（窗口 + 历史） | 关闭 batch invariant | 开启 batch invariant |
| :--- | :--- | :--- |
| 128 + 512 = 640 | 普通执行 | 普通执行 |
| 128 + 576 = 704 | 启用 Split-KV 调度 | 普通执行 |

启用调度后，某个请求仍可能完整地分给一个分区。只有实际拆开的请求才需要把多份局部输出合起来。融合解码有自己的一套调度规则，见第 6 节。

### 4.6 Combine 为什么不能直接求平均

假设两条记录各自属于一个分片，局部输出是 2 和 6，局部权重总量是 1 和 3。合并时从局部 LSE 取回这两个总量的比例，就得到 $2\times 1/4+6\times 3/4=5$。这里是手算分片，原来两个宽度为 64 的索引不会触发 Split-KV。

源码中间值 `lse_accum` 用以 2 为底的对数。设每片的值为 $L_i$，对应已在片内归一化的输出为 $O_i$。Combine 先取最大值 $M$，再算整行的对数总量 $L$。`[A]`

$$
M=\max_i L_i,\qquad L=M+\log_2\sum_i 2^{L_i-M}
$$

关闭 sink 时，输出为 $\sum_i 2^{L_i-L} O_i$。如果有 sink，在整行合并时只给分母加一次，权重公式中的 $L$ 换成 $L+\log_2(1+2^{a\log_2 e-L})$。两种情况返回的 `lse` 都是原来的 $L\ln 2$。[Combine 的归约和写回](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/combine/combine.cu#L100-L167) `[A]`

## 5. Ascend 950 如何算同一次注意力

沿用第 1 节的例子。窗口记录用 FP8，压缩记录用 FP4。取回两条记录后，谁负责打分、归一化和加权求和？

**一个 Cube 核做两次矩阵乘法，两个 Vector 核准备数据、算 Softmax 并处理输出。** 第一次乘法用查询 Q 和键 K 算分数，第二次用指数权重 S 乘值向量 V，累加到输出 O。源码入口用 `__mix__(1, 2)` 指定这个组合，技术报告称为 1C2V。[内核入口](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L2414-L2429) [设计取舍](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20260930-ascend-prefill-deep-dive-zh.md#L132-L144) `[A]` `[B]`

### 5.1 Cube 和 Vector 怎么分工

把一个块的点积排成 64 × 64 的矩阵，行是查询头，列是候选位置。注意两个 Vector 核分工的变化。**取数时各搬 32 个候选，算 Softmax 时各管 32 个头，每个头都能看到全部 64 列。** [分块配置](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/config.h#L30-L38) [每个 Vector 的工作量](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/config.h#L70-L87) `[A]`

| 步骤 | 执行单元 | 数据去向 |
| :--- | :--- | :--- |
| 取数 | Vector | 发起 MTE2 搬运，从全局内存 GM 读到向量核的本地缓冲区 UB |
| 重排 | Vector | 在 UB 中还原数值、重排为矩阵块，送到 L1 |
| 打分 | Cube | 计算 $QK^\mathsf{T}$，通过 FixPipe 把点积从累加区 L0C 送到两个 UB |
| 权重 | Vector | 屏蔽无效位置，更新每行的最大值与指数和，把权重 S 送回 L1 |
| 累加 | Cube → Vector | 执行 $SV$，按需移出部分和，最后归一化并写回 |

读代码时可以跟两个信号。Cube 写好分数后发出 `UBUF_P_FULL`。Vector 等到这个信号才读 P，算好 S 后发出 `L1_S_FULL`，Cube 就能做第二次乘法。[送出 P](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L2212-L2246) [计算并送回 S](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L1597-L1637) [累加 O](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L2334-L2389) `[A]`

如果有 128 个查询头，同一查询交给两个 AI Core，各管 64 个头。每个头仍然看完整的候选列表，因此两个 AI Core 之间无需合并同一头的 Softmax 分母。[按头划分任务](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L1218-L1225) `[A]`

### 5.2 Prefill 和 Decode 在哪里分开

虽然文件放在 `ascend_kernels/prefill/sparse/` 下，[预填充](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/sparse_prefill.cpp#L62-L79) 和[解码](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/sparse_decode.cpp#L125-L171) 都调用 `run_sparse_fwd_kernel`。区分二者要看模板参数 `FWD_MODE`。`[A]`

- **Prefill** 直接读取连续 BF16 张量中的选定行。向量核把逐行布局 ND 转成 Cube 需要的分块布局 NZ，数据的数值不变。
- **Decode** 从分页缓存取行。向量核先根据当前块属于哪份缓存选 FP8 或 FP4，在还原为 BF16 的同时排成 NZ。两条路径从写入 L1 开始共享后续的矩阵计算。[两条路径的交汇处](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L1513-L1541) `[A]`

**为什么把数据和 scale 放在一起？** 稀疏索引指向的两行可以相距很远。`gather2` 用起点和两行的地址差描述一次双行搬运。把每行的 scale 紧接在数据后面，取这一行时就能一起取到 scale。配对发生在同一份缓存内，窗口记录和压缩记录各走各的搬运请求。[搬运循环](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L1451-L1509) [布局设计](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20260930-ascend-prefill-deep-dive-zh.md#L214-L220) `[A]` `[B]`

以 288 B 的 FP4 行为例，向量核先读末尾 32 个 E4M3 scale，再用 `asc_e2m1x22bfloat16` 解开前 256 B 的数值，按每 16 维一个 scale 做乘法。到达 Cube 时，窗口和压缩历史都已经是 512 维 BF16 向量。[FP4 与 FP8 反量化](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L331-L461) `[A]`

### 5.3 为什么先算下一块的点积

第 2 节的例子每份索引预留 64 个位置，只有一个有效。昇腾内核为分阶段写回给第一份索引至少安排两块，第二份另占一块。因此会调度三块，掩码保证只有两条记录参与归一化。[块数计算](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L1238-L1253) `[A]`

如果 Cube 算完第 0 块的点积就等待 S，它会在 Vector 算 Softmax 时空闲。实际循环先算第 1 块的点积，再回来做第 0 块的加权求和。省略跨查询预取后，[Cube 主循环](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L2392-L2409) 在这个例子中按以下顺序执行。`[A]`

```text
QK(0)   窗口的第一个块
QK(1)   此时 Vector 可以处理块 0
SV(0)   使用块 0 的权重
QK(2)   读取压缩历史
SV(1)   块 1 全部被屏蔽，贡献为零
SV(2)   累加压缩历史的贡献
```

Vector 侧也有自己的流水线。[当前版本的调度表](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L1917-L1984) 用 8 个槽位保存不同进度的任务。同一轮里，偏移 7 的任务准备索引和搬运，偏移 5 的任务做布局转换，偏移 3 的任务算 Softmax。这些偏移标识块在流水线里的位置。`[A]`

**什么时候才把 O 搬出来？** L0C 擅长累加矩阵，逐行乘不同的缩放因子要借助 Vector。每搬出一次 O 都要占用 FixPipe 和 UB。于是两个 Vector 核各自报告是否需要重缩放。只要有一方需要，Cube 就在下一次累加前送出旧的部分和，Vector 负责合并和缩放。否则可以继续在 L0C 累加，最后一块再送出。[同步标志](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L1675-L1711) [Cube 的判断](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L2354-L2389) `[A]`

回到两条记录。第一条为分母贡献 1，第二条贡献 3。Vector 最后用总量 4 做归一化，手算输出仍为 5。[写回前的归一化](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L915-L932) 先算 `lse`，再把可选的 sink 加进分母。不同设备的舍入和累加顺序可能不同，这个算例只核对数学关系。`[A]`

### 5.4 两端都出现 640，含义有什么不同

CUDA 普通解码用 640 判断是否开启分片。昇腾用它表示每次准备的索引数量。

在 [Ascend 实例](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/instantiations/v41fp4_h64_decode_nosink.asc#L5-L9) 里，`Decode, 64, 640` 依次表示模式、头数、每组索引数。对照 [Config 字段](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel.h#L8-L17)，第三项是 `INDEX_BLOCK_SIZE`。每块 64 个位置，640 个索引够连续处理 10 块。超过一组就继续读取，[Ascend 分支](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/sparse_decode.cpp#L226-L230) 关闭了 Split-KV。`[A]`

| 普通 64 头解码 | Blackwell SM100 / SM103 | Ascend 950 |
| :--- | :--- | :--- |
| 块内搬运 | TMA 每次取 4 行 | MTE2 每次可取 2 行 |
| FP8 从缓存到片上 | 528 B → SMEM 行距 576 B | 528 B → UB 行距 544 B |
| FP4 从缓存到片上 | 288 B → 288 B | 288 B → 288 B |
| 宽度 128 + 576，允许分片 | 704 超过阈值，启用 Split-KV 调度 | 两份索引分别分组，按头分工 |
| 延迟缩放的阈值 6 | 用以 2 为底的刻度比较 | 用自然指数的刻度比较 |

昇腾的 544 来自把 528 向上对齐到 32 B 的倍数，实际缓存每行仍然只占 528 B。阈值虽然都写成 6，CUDA 使用 `exp2f`，昇腾使用 `asc_exp`，两边触发缩放的时刻可能不同。[UB 行距](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/config.h#L61-L68) [分组取索引](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L1362-L1406) [缩放条件](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L686-L725) `[A]`

## 6. 回到模型，哪些工作会一起做

### 6.1 DeepInfer 如何选择融合核

前面单独看了注意力。现在回到 [attn.py 的入口判断](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L88-L100)。先看层和请求，再看此处的查询头数。`[A]`

- 如果当前层使用稀疏检索，或没有压缩 KV（packed KV），它就具备融合条件。其他层只有在 Prompt 引擎上关闭 batch invariant 才具备该条件。
- 头数还要属于 `8、16、24、32、40、48、56、64、128`。选中后，[融合参数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L184-L199) 随查询传给后端。

这是 DeepInfer 的选择条件。FlashMLA 当前[融合解码入口](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp#L351-L359) 只接受 64 或 128 头，不能据此认定所有较小的头数都能直接调用。以开启稀疏检索、头数为 64 的层为例，模型会进入融合分支。第 1 节两份缓存共同归一化的原则仍成立，CUDA 普通解码的三组线程分工和分片条件不适用于融合核。

### 6.2 融合的起点和终点

从 `q_b_proj` 产生查询，到 `wv_proj` 接收注意力结果，中间还要处理位置编码和输出量化。融合核把这些工作和注意力放在一次调用里。沿着数据看，差别出现在输入和输出两端。[融合核说明](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L1-L37) `[A]`

| 阶段 | 普通解码 | 融合解码 |
| :--- | :--- | :--- |
| 接收 Q | 已做旋转位置编码（RoPE） | 核内对末尾 64 维做 RoPE |
| 计算注意力 | 对选中的 KV 计算加权和 | 仍对选中的 KV 计算加权和 |
| 交还结果 | 返回 BF16，由外层做共轭 RoPE 和量化 | 核内做共轭 RoPE，直接交出 FP8 和 scale |
| 拆分一个查询 | 仅 CUDA 可选 Split-KV | 当前实现不支持 Split-KV |

函数名 `fused_norm_rope_attn_rope_cast` 还包含 Norm。这个接口支持可选的 Q-Norm，[官方说明](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md#L43-L49) 指出 V4.1 不使用这一项。`[B]`

沿 [_wv_and_o_proj](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L201-L240) 往下看，若拿到的是 `(context_fp8, context_sf)`，DeepInfer 可以直接使用这对张量。通用路径把它们交给 `deep_gemm.fp8_einsum` 做分组投影，再送往 `out_proj`。这就是与[第 7 章 DeepGEMM](./07_DeepGEMM源码.md) 的连接处。`[A]`

### 6.3 为什么加载权重时就要换顺序

CUDA 融合核希望按小段连续读取不同头的数据。与其每生成一个 token 就重排激活，可以在初始化时把两端的权重排成对应的顺序。`[A]`

- **输入端**按 16 维切分各头。先排所有头的第 0～15 维，再排所有头的第 16～31 维。[permute_q_b_proj](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L119-L128) 只处理注意力的行，尾部拼接的 Indexer 权重保持原样。
- **输出端**在每个 Wv 组内按 32 维切分，把原来按头排列的块改为按块排列，同步移动 scale。[permute_wv_proj](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L130-L157) 让下一次投影能读懂融合核写出的布局。

融合解码的 Python 接口把批次维固定为 1，用 `s_q` 表示要处理的查询行数，允许同次调用有多行。在 CUDA 实现里，每个线程块有四个 WG。WG0 处理输入和输出，WG1 还原 KV，WG2 负责矩阵指令、索引和调度，WG3 计算 Softmax。用 Cluster Launch Control（CLC）领取下一个查询，和 Split-KV 拆分一个查询是两种不同的并行方式。[融合核执行流程](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L38-L66) `[A]`

### 6.4 Ascend 950 的融合接口有什么不同

昇腾沿用第 5 节的 1C2V 内核，通过 `HAVE_Q_O_ROPE_AND_O_CAST` 打开位置编码和输出量化，`HAVE_Q_NORM` 单独控制归一化。[融合解码分发](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp#L527-L557) 同样区分 FP8 和 FP4 的第二份缓存。`[A]`

先看行数。比如 Python 端传入形状为 `[8, 64, 512]` 的 Q，[昇腾绑定层](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp#L457-L466) 把 8 行变成 `b=8, s_q=1`，每个任务处理一行。这样既能接收展平的多个查询，又满足解码内核每个任务只有一个查询位置的要求。`[A]`

再看权重和输出。两端每 32 个值都产生一个 UE8M0 scale。一组 512 个值对应 16 个 scale，共 16 字节。接口差异在打包方式。[scale 分配](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp#L28-L51) `[A]`

| 需要核对的地方 | CUDA | Ascend 950 |
| :--- | :--- | :--- |
| 加载时重排 Q 和 Wv 权重 | 按第 6.3 节预排列 | 两个函数原样返回权重和 scale |
| 16 个输出 scale | 4 个 `int32` | 8 个 `int16` |
| 每个 Wv 组的输出宽度为 D 时 | `out_sf` 末维为 D/128 | `out_sf` 末维为 D/64 |

移植时可以分别在 [Q 权重返回处](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp#L688-L696)、[Wv 权重返回处](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp#L757-L764) 和 [out_sf 分配处](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp#L443-L455) 核对这三项。这里的 scale 跟随**输出**交给下一个投影，与第 2 节保存在 KV 缓存的 scale 用途不同。

**总结一下这次解码。** 上游选位置，FlashMLA 读出两份缓存里的向量。即使它们的精度、存放位置和计算顺序不同，两条记录仍然共用同一个分母，手算结果为 5。最后由输出投影接收这个向量。

**把这两条记录放回 128K 请求。** 第 00B 章的 S13 汇总了整个主干的注意力。只取其中 L24 的一行，按完整的 128 个滑窗位置和 512 个压缩位置算一次。这里每一份索引都是 64 个查询头共用的。

| 读取对象 | 每行字节数 | 逻辑输入量 |
| --- | ---: | ---: |
| 近期窗口 `swa_cache` | 528 B | 128 × 528 = 66 KiB |
| 压缩历史 `ca_cache` | 288 B | 512 × 288 = 144 KiB |
| 两份缓存合计 |  | **210 KiB** |

这是选中记录的逻辑字节量，尚未计入索引、Q、输出和临时缓冲。缓存命中和重复搬运会影响实测 HBM 流量。只有滑窗的层没有第二项，不能乘以 40 当作整网流量。`[D]`

这一层开启稀疏检索并有 64 个查询头，[模型分支](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L88-L100)会准备融合参数。[后端入口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/attention_backend.py#L103-L118)进入融合 Decode，直接生成 FP8 输出和 scale，[没有 Split-KV](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp#L493-L507)。即使单独测试普通核，`128 + 512 = 640` 也没有超过第 4.5 节的阈值。`[A]`

沿着这行数据可以往两个方向读。去[第 10 章](./10_DeepSelect源码.md)看候选下标 13 如何还原成槽号 197，或者去[第 07 章](./07_DeepGEMM源码.md)看输出投影怎样使用刚产生的 scale。也可以在 [Lab 5 · S13](#lab:tracer@S13) 上下切换一步，看同一请求的前后依赖。

按需查阅 [CUDA 代码](#ch:06_FlashMLA源码@sec-25)、[内存布局](#ch:06_FlashMLA源码@sec-33)、[性能数据](#ch:06_FlashMLA源码@sec-38)、[排障步骤](#ch:06_FlashMLA源码@sec-41)和[接口速查卡](#ch:06_FlashMLA源码@sec-45)。

## 7. CUDA 代码导读

下面的代码是带中文注释的节选，省略了部分模板和初始化。建议按数据去向读。先跟一行 KV 从字节变成向量，再跟一个块从向量变成输出。最后看长请求如何分工。

### 7.1 一行 KV 如何还原成 BF16

打开 [KVBlockDequantizer](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L32-L114)，先找 `raw_offset`、`scale_offset` 和 `dst_offset`。三个地址分别指向原始数值、这一组共用的 scale，以及还原后的向量。每 8 个线程负责一行，每个线程一次处理 8 个值。`[A]`

读 FP4 分支时可以跟踪第 0、1 号线程。两者各读 4 字节，合计得到 16 个 FP4 值，恰好共享一个 scale。`__byte_perm`（PRMT）把这个 scale 复制到两个字节，供成对乘法使用。FP8 分支则是 4 个线程共享一个 scale。

```cuda
template<typename F, int D, int B_TOPK, int RAW_TOKEN_SMEM_STRIDE, int SCALE_SMEM_STRIDE>
struct KVBlockDequantizer {
    // 128 线程 (1 个 Warpgroup) 协同反量化：每 8 个线程负责 1 行 token，一次同时处理 16 行
    static constexpr int GROUP_SIZE = 8, NUM_GROUPS = 128 / GROUP_SIZE, ROWS_PER_GROUP = B_TOPK / NUM_GROUPS;
    // 每个线程每步处理 8 个元素，因此 8 线程每步恰好覆盖 64 个元素 (= 1 个 SW128 swizzle atom 列宽 128B)
    static constexpr int ELEMS_PER_STEP = GROUP_SIZE * 8;
    static constexpr int NUM_STEPS = D / ELEMS_PER_STEP;
    // FP4 每元素 0.5B (64 元素 = 32B)；FP8 每元素 1B (64 元素 = 64B)
    static constexpr int RAW_BYTES_PER_STEP = F::IS_FP4 ? ELEMS_PER_STEP / 2 : ELEMS_PER_STEP;
    // 单线程每步读取的字节数：FP4 为 uint32_t (4B / LDS.32)；FP8 为 uint64_t (8B / LDS.64)
    static constexpr int RAW_BYTES_PER_THREAD_STEP = RAW_BYTES_PER_STEP / GROUP_SIZE;
    static constexpr int NUM_SCALES = D / F::QUANT_TILE_SIZE;         // V4.1 FP8: 16；FP4: 32
    static constexpr int SCALE_LOAD_BYTES = (NUM_SCALES + 3) / 4 * 4; // 向上对齐到 4B 整词加载
    using RawWord = std::conditional_t<F::IS_FP4, uint32_t, uint64_t>;
    // ... 编译期断言省略 ...

    int group_idx, idx_in_group;
    uint32_t raw_offset;        // 本线程在 raw_quant 缓冲中的起始字节偏移
    uint32_t dst_offset;        // 本线程在目标 SW128 K-major BF16 tile 中的起始偏移 (含 XOR swizzle)
    uint32_t scale_offset, scale_row_step;
    uint32_t scale_prmt_sel11;  // 仅 FP4 使用：PRMT 字节选择器，将本线程的 1B scale 复制到低 16 位两字节

    CUTE_DEVICE explicit KVBlockDequantizer(int idx_in_warpgroup, int scale_stride = SCALE_SMEM_STRIDE, int scale_base_offset = 0):
        group_idx(idx_in_warpgroup / GROUP_SIZE), idx_in_group(idx_in_warpgroup % GROUP_SIZE) {
        // 关键 Bank Conflict 消除：若 FP8 行步长 mod 128B == 32B，在每个 warp 内交换 row 1 与 row 2 (0,2,1,3)
        // 使 LDS.64 访问分散到不同 bank 集合
        if constexpr (!F::IS_FP4 && RAW_TOKEN_SMEM_STRIDE % 128 == 32) {
            group_idx = (group_idx & ~3) | ((group_idx & 1) << 1) | ((group_idx & 2) >> 1);
        }
        scale_offset = scale_base_offset + group_idx * scale_stride;
        scale_row_step = NUM_GROUPS * scale_stride;
        raw_offset = group_idx * RAW_TOKEN_SMEM_STRIDE + idx_in_group * RAW_BYTES_PER_THREAD_STEP;
        // 计算 SW128 K-major 目标地址：每个 swizzle atom 为 8 行 x 128B，
        // 行内 16B chunk 索引与 atom 内行号 (row_in_atom) 做 XOR 即可与 UMMA Layout_K_SW128_Atom 完全匹配
        const int row_in_atom = group_idx % 8;
        dst_offset = group_idx / 8 * (8 * 128) + row_in_atom * 128 + (idx_in_group ^ row_in_atom) * 16;
        // FP4 每 16 元素共享 1 个 E4M3 scale；8 线程覆盖 64 元素 (4 个 scale)，每 2 线程共用 1 个字节
        // 因此 selector = (idx_in_group / 2) * 0x11，将对应 byte 广播到 byte0 和 byte1
        scale_prmt_sel11 = (uint32_t)(idx_in_group / 2) * 0x11;
    }

    template<typename Fn>
    CUTE_DEVICE void run(const uint8_t *raw, const uint8_t *scales, uint32_t dst, Fn &&before_first_store) const {
        CUTE_UNROLL
        for (int local_row_idx = 0; local_row_idx < ROWS_PER_GROUP; ++local_row_idx) {
            // 一次性把本行所有 scale 读入寄存器数组 (alignas(16) + compile-time 偏移防止落入 local memory!)
            alignas(16) uint8_t scales_row[SCALE_LOAD_BYTES];
            copy_bytes<SCALE_LOAD_BYTES>(scales_row, scales + scale_offset + local_row_idx * scale_row_step);
            const uint8_t *raw_row = raw + raw_offset + local_row_idx * NUM_GROUPS * RAW_TOKEN_SMEM_STRIDE;
            // 软件流水预取：先发起第 0 步 LDS，后续循环内双缓冲重叠 LDS 与 CVT 计算
            RawWord cur_data = *(const RawWord*)raw_row;
            CUTE_UNROLL
            for (int local_col_idx = 0; local_col_idx < NUM_STEPS; ++local_col_idx) {
                RawWord data = cur_data;
                if (local_col_idx + 1 < NUM_STEPS)
                    cur_data = *(const RawWord*)(raw_row + (local_col_idx + 1) * RAW_BYTES_PER_STEP);
                const int scale_idx_base = local_col_idx * ELEMS_PER_STEP / F::QUANT_TILE_SIZE;
                ku::nvbf16x2 data_bf16[4];
                if constexpr (F::IS_FP4) {
                    // 转换函数将 uint32_t 中 8 个 e2m1 转为 4 个 bf16x2 (CUDA 13.2+ 用 cvt.rn.bf16x2.e2m1x2)
                    fp4x8_to_bf16x2x4(data, data_bf16);
                    // 编译期常量偏移读取 4B scale word，便于编译器将 scales_row 保留在寄存器中
                    const uint32_t scale_word = *(const uint32_t*)(scales_row + scale_idx_base);
                    // 单条 PRMT (__byte_perm) 复制出 (s, s) 并转为 bf16x2
                    ku::nvbf16x2 scale = e4m3x2_to_bf16x2(__byte_perm(scale_word, 0, scale_prmt_sel11));
                    CUTE_UNROLL
                    for (int i = 0; i < 4; ++i)
                        data_bf16[i] = __hmul2(data_bf16[i], scale); // 精确乘法：e2m1(2b) x e4m3(4b) <= bf16(8b)
                } else {
                    // FP8 tile=32，64 元素含 2 个 scale：前 4 线程取 base+0，后 4 线程取 base+1
                    const int scale_idx = scale_idx_base + (F::QUANT_TILE_SIZE == 32 ? idx_in_group >= GROUP_SIZE / 2 : 0);
                    CUTE_UNROLL
                    for (int i = 0; i < 4; ++i) {
                        data_bf16[i] = fp8x2_to_bf16x2_with_scale(((ku::nve4m3x2*)&data)[i], ((__nv_fp8_e8m0*)scales_row)[scale_idx]);
                    }
                }
                if (local_row_idx == 0 && local_col_idx == 0) {
                    before_first_store(); // 可选的写回前回调，head64 解码传入空函数
                }
                // 使用 st.weak.shared::cta.b128 (STS.128) 一次性写回 8 个 BF16 到 swizzle 后位置
                asm volatile ("st.weak.shared::cta.b128 [%0], %1;\n"
                    :
                    : "r"(dst + dst_offset + local_row_idx * NUM_GROUPS * 128 + local_col_idx * B_TOPK * 128), "q"(*(__int128_t*)data_bf16)
                );
            }
        }
    }
};
```

`SM100_HAS_NATIVE_BF16X2_CVT` 决定具体的转换指令。CUDA 13.2 起可用 `cvt.rn.bf16x2.e4m3x2` 和 `cvt.rn.bf16x2.e2m1x2`。较早的工具链要经过 FP16 和 FP32。这里的“精确”只指已经量化的值能准确转到 BF16，原始向量在写入低精度缓存时已经有量化误差。[转换实现](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/helpers.h#L37-L151) `[A]`

### 7.2 一块 KV 怎样在线程间传递

`head64/kernel.cuh` 按线程组编号写分支。这里按一块 KV 的经过顺序看。遇到 `wait` 时，找哪个角色发出了对应的 `arrive`。下面三个分支并发运行。`[A]`

#### 搬运和矩阵乘法共用 WG1

先读下面代码的后半段。Warp 5 等 Warp 7 提供坐标，发出搬运，完成后由 `bar_raw_ready` 通知 WG2。前半段的 Warp 4 需要等 WG2 还原完向量才能计算点积。[Warp 4 和 Warp 5](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L473-L535)

```cuda
// 节选自 kernel.cuh#L473-L535
// Warp 4 (elect_one_sync): 唯一发射 UMMA 的轻量线程
CUTE_NO_UNROLL
for (int block_idx = args.start_block_idx; block_idx < args.end_block_idx; ++block_idx) {
    // 等待 WG2 完成当前槽位的 FP8/FP4 -> BF16 反量化
    plan.bar_quant_part_dequant_ready[rs.buf_idx].wait(rs.bar_phase);
    ku::tcgen05_after_thread_sync();

    // Q 已通过 SM100_UTCCP_128dp256bit_1cta 预先常驻 TMEM[256..384]
    Tensor tQ = tiled_mma_P.get_slice(_0{}).make_fragment_A(
        partition_shape_A(tiled_mma_P, Shape<Int<MMA_M>, Int<D_Q/2>>{})
    );
    tQ.data().get() = tmem_cols::Q;
    // Dual-GEMM 视角：将 512 维拆成偶 (0,2,4,6) 与奇 (1,3,5,7) 两条 rail 一次算出 P
    Tensor sK = make_tensor(make_smem_ptr(plan.u.kv.dequant[rs.buf_idx].quant_part),
                            SmemLayoutKTiles_DualGemm_SW128<D_Q/64/2>{});
    ku::utcmma_ts(tiled_mma_P, tQ, sK, tP, true);       // TS 模式：A 在 TMEM, B 在 SMEM, C 在 TMEM
    ku::umma_arrive_noelect(plan.bar_qk_done[rs.buf_idx]);

    // 等待 WG0 写完 S 且完成可选 rescale_O
    plan.bar_so_ready[rs.buf_idx].wait(rs.bar_phase);
    ku::tcgen05_after_thread_sync();
    Tensor sS = make_tensor(make_smem_ptr(plan.s_p.s.data()), SmemLayoutS{});
    // V 直接复读同一块 quant_part（转置视图），MLA 中 K==V 无需额外拷贝！
    Tensor sV = make_tensor(make_smem_ptr(plan.u.kv.dequant[rs.buf_idx].quant_part),
                            SmemLayoutKTilesTransposed_SW128<D_V/64>{});
    ku::utcmma_ss(tiled_mma_O, sS, sV, tO, block_idx == args.start_block_idx); // SS 模式：A/B 均在 SMEM
    ku::umma_arrive_noelect(plan.bar_sv_done[rs.buf_idx]);
    rs.update();
}
// ...
// Warp 5 (elect_one_sync): 每次 tma_gather4 同时抓取 4 行交错 [raw | scale]
for_each_kv_block<OrigKVFormat, ExtraKVFormat>(args.start_block_idx, args.end_block_idx, args.num_orig_kv_blocks,
    [&]<typename F>(int block_idx, bool is_extra_block) {
        plan.bar_valid_coord_ready[rs.index_buf_idx].wait(rs.index_bar_phase);
        plan.bar_raw_free[rs.buf_idx].wait(rs.bar_phase^1);
        const CUtensorMap *tensor_map = is_extra_block ? &tma_params.tensor_map_extra_kv_quant_part
                                                       : &tma_params.tensor_map_kv_quant_part;
        // 双缓冲预取下一组 4 个 TMA 行坐标
        int4 cur_indices = *(int4*)(plan.tma_coord[rs.index_buf_idx] + 0);
        int4 nxt_cur_indices;
        CUTE_UNROLL
        for (int row = 0; row < B_TOPK; row += 4) {
            if (row+4 < B_TOPK)
                nxt_cur_indices = *(int4*)(plan.tma_coord[rs.index_buf_idx] + row + 4);
            ku::tma_gather4(
                tensor_map, plan.bar_raw_ready[rs.buf_idx],
                plan.u.kv.raw_quant[rs.buf_idx].data() + RAW_TOKEN_SMEM_STRIDE<F>*row,
                0, cur_indices, (int64_t)TMA::CacheHintSm90::EVICT_FIRST // L2 流式提示避免污染缓存
            );
            cur_indices = nxt_cur_indices;
        }
        // 一次性声明整个 B_TOPK 块的预期事务字节数，TMA 硬件完成后自动翻转 barrier
        plan.bar_raw_ready[rs.buf_idx].arrive_and_expect_tx(B_TOPK*RAW_TOKEN_SMEM_STRIDE<F>);
        plan.bar_valid_coord_free[rs.index_buf_idx].arrive();
        rs.update();
    });
```

#### WG2 等待可以覆盖的槽位

`bar_raw_ready` 表示新字节到了，`bar_sv_done` 表示上一次乘 V 已结束。两个条件都满足，WG2 才能向同一个 BF16 槽位写新向量。这里在 `dequant->run` 前就已等待，传入的 `before_first_store` 回调为空。[WG2](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L622-L658)

```cuda
// 节选自 kernel.cuh#L622-L658
cutlass::arch::warpgroup_reg_alloc<208>();
static_assert(NUM_BUFS == 2);
const Dequantizer<OrigKVFormat> dequant_orig(idx_in_warpgroup);
const Dequantizer<ExtraKVFormat> dequant_extra(idx_in_warpgroup); // 若无 fp4 extra_kv 则与 orig 完全相同
const uint8_t *raw_0 = plan.u.kv.raw_quant[0].data(), *raw_1 = plan.u.kv.raw_quant[1].data();
const uint32_t dst_0 = cute::cast_smem_ptr_to_uint(plan.u.kv.dequant[0].quant_part);
const uint32_t dst_1 = cute::cast_smem_ptr_to_uint(plan.u.kv.dequant[1].quant_part);

run_main_loop([&](const MainLoopArgs &args) {
    plan.bar_q_utccp.wait(args.bar_phase_batch_rel); // 等 Q 搬入 TMEM 后才可覆盖 q 与 dequant 共享的 union
    // 编译期分拆 [orig 块] 与 [extra 块] 两个独立循环，以便为不同格式分别生成代码
    for_each_kv_block<OrigKVFormat, ExtraKVFormat>(args.start_block_idx, args.end_block_idx, args.num_orig_kv_blocks,
        [&]<typename F>(int, bool) {
            plan.bar_raw_ready[rs.buf_idx].wait(rs.bar_phase);  // 等 TMA gather4 落盘
            plan.bar_sv_done[rs.buf_idx].wait(rs.bar_phase^1);  // 等上一轮 SV 用完目标 BF16 槽位
            const auto *dequant = [&] {
                if constexpr (std::is_same_v<F, OrigKVFormat>) return &dequant_orig; else return &dequant_extra;
            }();
            const uint8_t *raw = rs.buf_idx == 0 ? raw_0 : raw_1;
            dequant->run(raw, raw + F::QUANT_BYTES, rs.buf_idx == 0 ? dst_0 : dst_1, []{});
            cutlass::arch::fence_view_async_shared(); // 保障 STS.128 写入对 UMMA 可见
            plan.bar_quant_part_dequant_ready[rs.buf_idx].arrive(); // 唤醒 Warp 4
            plan.bar_raw_free[rs.buf_idx].arrive();                 // 释放 raw_quant 给 Warp 5
            rs.update();
        });
});
```

#### WG0 算权重，再把任务交回 Warp 4

从 `bar_qk_done` 读到 `bar_so_ready`。前一个信号说明点积已就绪，后一个说明权重 S 和旧输出 O 的缩放都已准备好。中间的 `mi`、`li`、`scale_for_old` 就是第 3 节的 $m$、$\ell$、$r$。[WG0](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L196-L281)

```cuda
// 节选自 kernel.cuh#L196-L281
CUTE_NO_UNROLL
for (int block_idx = args.start_block_idx; block_idx < args.end_block_idx; ++block_idx) {
    // 保证上一轮对 p_exchange_buf 和 rowwise_max_buf 的读写全部结束
    NamedBarrier::arrive_and_wait(128, NamedBarriers::wg0_sync);
    plan.bar_valid_coord_ready[rs.index_buf_idx].wait(rs.index_bar_phase); // 等待 Warp 7 生成有效位掩码
    plan.bar_qk_done[rs.buf_idx].wait(rs.bar_phase);                       // 等待 Warp 4 的 QK^T UMMA 完成
    ku::tcgen05_after_thread_sync();                                       // 确保 TMEM 读可见性

    float p[NUM_ELEMS_PER_THREAD]; // NUM_ELEMS_PER_THREAD = 64 / 2 = 32
    // 从 TMEM[400..464] 读出 Dual-GEMM 的上下两份 P，按 bitmask 填入 -inf，再经 p_exchange_buf 归约
    retrieve_mask_and_reduce_p<
        MMA_M, NUM_ELEMS_PER_THREAD,
        NamedBarriers::wg0_warp02_sync, NamedBarriers::wg0_warp13_sync
    >(
        tmem_cols::P, plan.is_token_valid[rs.index_buf_idx],
        warp_idx, lane_idx, [&]() {}, plan.s_p.p_exchange_buf, p
    );

    float cur_pi_max = get_max<NUM_ELEMS_PER_THREAD>(p);
    cur_pi_max *= params.sm_scale_div_log2;

    // 同一 head 行由 (thread i) 与 (thread i^64) 分管左右各 32 个 token，通过 smem 交换最大值
    plan.rowwise_max_buf[idx_in_warpgroup] = cur_pi_max;
    NamedBarrier::arrive_and_wait(128, NamedBarriers::wg0_sync); // 同时隔离读 p_exchange_buf 与写 S
    plan.bar_valid_coord_free[rs.index_buf_idx].arrive();        // 及时释放索引槽位给 Warp 7
    cur_pi_max = max(cur_pi_max, plan.rowwise_max_buf[idx_in_warpgroup^64]);
    real_mi = max(real_mi, cur_pi_max);
    // 滞后缩放判断：Warp 内任一行超过阈值，就进入按行更新参考值的分支
    bool should_scale_o = __any_sync(0xffffffff, cur_pi_max - mi > 6.0f);

    float new_max, scale_for_old;
    if (!should_scale_o) {
        scale_for_old = 1.0f;
        new_max = mi;
    } else {
        new_max = max(cur_pi_max, mi);
        scale_for_old = exp2f(mi - new_max);
    }
    mi = new_max;

    // 用 fma.rn.f32x2 + exp2f 计算权重并同步转为 bf16x2
    __nv_bfloat162 s[NUM_ELEMS_PER_THREAD/2];
    float2 neg_new_max = float2 {-new_max, -new_max};
    float2 cur_sum = float2 {0.0f, 0.0f};
    CUTE_UNROLL
    for (int i = 0; i < NUM_ELEMS_PER_THREAD/2; i += 1) {
        float2 d = ku::float2_fma(float2{p[i*2], p[i*2+1]}, scale, neg_new_max);
        d.x = exp2f(d.x);
        d.y = exp2f(d.y);
        cur_sum = ku::float2_add(cur_sum, d);
        s[i] = __float22bfloat162_rn(d);
    }
    li = fma(li, scale_for_old, (cur_sum.x + cur_sum.y));

    // 将 BF16 S 矩阵向量化写入共享内存 (s_p.s 与 p_exchange_buf 复用同一块 union!)
    CUTE_UNROLL
    for (int i = 0; i < NUM_ELEMS_PER_THREAD/8; i += 1) {
        *(uint128_t*)(sS_base + MMA_M*8*i) = *(uint128_t*)(s + i*4);
    }

    // 仅当非首块且触发滞后阈值时，原地读改写 TMEM[0..256] 中的 O 累加器
    if (block_idx != args.start_block_idx && should_scale_o) {
        ku::tcgen05_after_thread_sync();
        rescale_O<D_V / (128/MMA_M), 64, tmem_cols::O>(scale_for_old);
        ku::tcgen05_before_thread_sync();
    }

    fence_view_async_shared(); // 保证 S 写入对异步 UMMA 引擎可见
    plan.bar_so_ready[rs.buf_idx].arrive(); // 通知 Warp 4 可以发射 O += S @ V

    if (block_idx != args.end_block_idx-1) {
        rs.update(); // 末轮不推进 rs，供主循环外 wait bar_sv_done 使用
    }
}
```

这样就能串起一次完整交接。Warp 4 发起点积，WG0 做 Softmax，Warp 4 再发起加权求和。直到 `bar_sv_done` 到达，WG2 才能复用这块数据所在的槽位。

### 7.3 长请求怎样分给多个线程块

打开 [get_mla_metadata_kernel](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu#L26-L122)。这段代码在需要新分片计划时先于解码主核运行。一个 Warp 统计每个请求的块数，再由一个线程逐个填充分区。`[A]`

1. **计数。** 以 64 个位置为一块。有第二份缓存时，先把第一份的有效长度向上补到整块，再算第二份。主长度为零时也保留一次循环。
2. **分配。** 每个请求额外计入固定成本。`head64` 计 5 块，`head128` 计 3 块。分区数分别为 `max(num_sms / s_q, 1)` 和 `max(num_sms / s_q / 2, 1)`，使用整数除法。[两种头数的配置](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/sparse_decode.cpp#L59-L118)
3. **写表。** `DecodingSchedMeta` 记录分区从哪个请求的哪一块开始、到哪里结束。`num_splits_ptr` 记录各请求的分片前缀和。相邻两项相减，就是这个请求有几片。

```cuda
// Grid: [1, 1, 1], Block: [32, 1, 1] — 仅使用 1 个 Warp 极低开销生成全 batch 分片表
template<bool HAVE_TOPK_LEN, bool HAVE_EXTRA_TOPK, bool HAVE_EXTRA_TOPK_LEN>
__global__ void __launch_bounds__(32, 1, 1)
get_mla_metadata_kernel(__grid_constant__ const GetDecodeSchedMetaParams params) {
    DecodingSchedMeta *tile_scheduler_metadata_ptr = params.tile_scheduler_metadata_ptr;
    int *num_splits_ptr = params.num_splits_ptr;
    int batch_size = params.b, block_size_topk = params.block_size_topk;
    int fixed_overhead_num_blocks = params.fixed_overhead_num_blocks;
    int num_sm_parts = params.num_sm_parts;

    // 动态共享内存切分 4 个数组：[b], [b+1], [b], [b]
    extern __shared__ int shared_mem[];
    int* __restrict__ num_blocks_shared = shared_mem;
    int* __restrict__ num_splits_shared = shared_mem + batch_size;
    int* __restrict__ seqlens_k_shared = shared_mem + batch_size*2+1;
    int* __restrict__ last_block_idx_shared = shared_mem + batch_size*3+1;

    // 阶段 1：32 线程并行统计每个请求的 KV 块数与固定开销之和
    int total_num_blocks = 0;
    for (int i = threadIdx.x; i < batch_size; i += 32) {
        int cur_s_k = HAVE_TOPK_LEN ? __ldg(params.topk_length + i) : params.topk;
        if (cur_s_k == 0) cur_s_k = 1; // 保证解码主循环永不为空，简化内核边界处理
        if constexpr (HAVE_EXTRA_TOPK) {
            cur_s_k = ku::ceil(cur_s_k, block_size_topk); // 与解码核内 orig/extra 分段对齐！
            cur_s_k += HAVE_EXTRA_TOPK_LEN ? __ldg(params.extra_topk_length + i) : params.extra_topk;
        }
        seqlens_k_shared[i] = cur_s_k;
        int cur_last_block_idx = (int)((uint32_t)(cur_s_k-1) / (uint32_t)block_size_topk);
        int num_blocks = cur_last_block_idx + 1;
        total_num_blocks += num_blocks + fixed_overhead_num_blocks; // 计入每次请求切换的 Prologue/Epilogue 代价
        num_blocks_shared[i] = num_blocks;
        last_block_idx_shared[i] = cur_last_block_idx;
    }
    // Warp 内蝴蝶归约求和，零 Shared Memory 同步开销
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        total_num_blocks += __shfl_xor_sync(uint32_t(-1), total_num_blocks, offset);
    }
    __syncwarp();

    // 阶段 2：单线程贪心装箱，将 total_num_blocks 均匀划分到 num_sm_parts 个分区
    if (cute::elect_one_sync()) {
        int payload = (int)ku::ceil_div((uint32_t)total_num_blocks, (uint32_t)num_sm_parts) + fixed_overhead_num_blocks;
        int now_req_idx = 0, now_block = 0, now_n_split_idx = 0, cum_num_splits = 0;
        num_splits_shared[0] = 0;
        for (int i = 0; i < num_sm_parts; ++i) {
            DecodingSchedMeta cur_meta;
            cur_meta.begin_req_idx = now_req_idx;
            cur_meta.begin_block_idx = now_block;
            cur_meta.begin_split_idx = now_n_split_idx;
            cur_meta.is_first_req_splitted = now_block != 0;
            int remain_payload = payload;
            while (now_req_idx < batch_size) {
                int num_blocks = num_blocks_shared[now_req_idx];
                int now_remain_blocks = num_blocks - now_block;
                if (remain_payload >= now_remain_blocks + fixed_overhead_num_blocks) {
                    // 完整吞下当前请求
                    cum_num_splits += now_n_split_idx + 1;
                    num_splits_shared[now_req_idx + 1] = cum_num_splits;
                    remain_payload -= now_remain_blocks + fixed_overhead_num_blocks;
                    ++now_req_idx; now_block = 0; now_n_split_idx = 0;
                } else {
                    if (remain_payload - fixed_overhead_num_blocks > 0) {
                        // 当前请求被跨分区切分 (split-KV)
                        now_block += remain_payload - fixed_overhead_num_blocks;
                        ++now_n_split_idx;
                        remain_payload = 0;
                    }
                    break; // 剩余 payload 不足以覆盖一次固定切换开销则留给下一 SM 分区
                }
            }
            cur_meta.end_req_idx = now_block > 0 ? now_req_idx : now_req_idx - 1;
            cur_meta.end_block_idx = now_block > 0 ? now_block : last_block_idx_shared[now_req_idx-1] + 1;
            cur_meta.is_last_req_splitted = cur_meta.end_block_idx != last_block_idx_shared[cur_meta.end_req_idx] + 1;
            if (cur_meta.begin_req_idx == cur_meta.end_req_idx) {
                cur_meta.is_first_req_splitted = cur_meta.is_last_req_splitted = cur_meta.is_first_req_splitted || cur_meta.is_last_req_splitted;
            }
            // SM100 使用 256-bit (32B) 单指令向量化写回整条 DecodingSchedMeta!
            #ifdef KERUTILS_ENABLE_SM100A
                KU_STG_256(tile_scheduler_metadata_ptr+i, &cur_meta, "evict_normal", "evict_normal");
            #else
                tile_scheduler_metadata_ptr[i] = cur_meta;
            #endif
        }
        KU_TRAP_ONLY_DEVICE_ASSERT(now_req_idx == batch_size && now_block == 0 && now_n_split_idx == 0);
    }
    __syncwarp();
    // 阶段 3：32 线程并行写回 num_splits_ptr 前缀和数组
    for (int i = threadIdx.x; i <= batch_size; i += 32) {
        num_splits_ptr[i] = num_splits_shared[i];
    }
}
```

**复用调度信息前要检查有效长度。** [Python 接口](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/flash_mla_interface.py#L88-L93) 不会逐项比较 `topk_length` 和 `extra_topk_length` 的数值。即使张量形状相同，只要有效长度变了，也应重新生成调度信息。`[A]`

### 7.4 Combine 什么时候可以读结果

PDL（Programmatic Dependent Launch）允许下一个内核提前开始准备。数据依赖仍需单独同步。对照这三个位置，就能区分“开始运行”和“可以读结果”。`[A]`

- [主核启动处](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L728-L736) 使用普通启动方式。[最后一个 batch](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L310-L316) 触发 `cudaTriggerProgrammaticLaunchCompletion()`。
- [Combine 启动处](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/combine/combine.cu#L195-L238) 使用 `cudaLaunchAttributeProgrammaticStreamSerialization`。
- [Combine 读结果前](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/combine/combine.cu#L87-L107) 先调用 `cudaGridDependencySynchronize()`。刚写出的 `o_accum` 用普通 `float4` 加载。源码里对只读参数 `attn_sink` 仍会使用 `__ldg`，两种读取的依赖关系不同。

## 8. CUDA 内存布局与量化细节

### 8.1 同一条 FP8 记录为什么有 528 B 和 576 B

**528 B 是缓存中一行实际占的空间，576 B 是普通 head64 解码在共享内存中为它留的行距。** 后者多出的 48 B 只用于片上排布。按 token 估算显存用量时，应当用 528 B。

看 [行距定义](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L54-L62)。FP8 行距模 128 等于 64，相邻行的起点错开 16 个 4 字节的存储单元（bank）。FP4 行距直接用 288 B。两种行距都保证连续四行的总长度是 128 B 的倍数，便于下一次 `tma_gather4` 对齐写入。`[A]`

```layout:strides
[V41 FP8] 物理 KV 每行 528 B → SMEM 行步长 RAW_TOKEN_SMEM_STRIDE = 512 + 64 = 576 B
字节偏移: 0                                         512       528                576
         ┌─────────────────────────────────────────┬──────────┬──────────────────┐
row r    │  512 × fp8_e4m3 (含 64 维 RoPE, 512 B)  │ 16×ue8m0 │  48 B padding    │
         └─────────────────────────────────────────┴──────────┴──────────────────┘
bank 偏移: 576 mod 128 = 64 B → 相邻两行起点相差 64 B (16 个 4B bank)，LDS.64 零冲突!
gather4:   4 × 576 B = 2,304 B, 2,304 mod 128 = 0 → 满足 tma_gather4 128 B 硬对齐!

[V41_FP4] 物理 KV 每行 288 B → SMEM 行步长 RAW_TOKEN_SMEM_STRIDE = 288 B (零 padding!)
字节偏移: 0                         256       288
         ┌─────────────────────────┬──────────┐
row r    │ 512 × fp4_e2m1 (256 B)  │ 32×e4m3  │
         └─────────────────────────┴──────────┘
bank 偏移: (288 / 4) mod 32 = 8 (288 mod 128 = 32 B) → 连续 4 行落入 4 个不同 bank quarter，LDS.32 零冲突!
gather4:   4 × 288 B = 1,152 B, 1,152 mod 128 = 0 → 满足 tma_gather4 128 B 硬对齐!

dequant 写回目标 (SW128 K-major BF16 atom, 8 行 × 128 B):
  每个 Warpgroup 128 线程 = 16 groups × 8 lanes/row; 每步覆盖 8×8 = 64 elems (128 B)
  dst_offset = (group_idx / 8) * (8 * 128) + row_in_atom * 128 + (idx_in_group ^ row_in_atom) * 16
  → 单条 st.weak.shared::cta.b128 (STS.128) 写回，直接对齐 UMMA Layout_K_SW128_Atom!
```

下面的交互可以分两次看。先切到物理布局，点 224 B、32 B、28 B 和 4 B 四段，核对它们怎样组成 288 B。再看 SW128，比较同一列的八个起始 bank。这个小例子解释了为什么写回地址要用行号做异或。

```widget:flashmla-layout
```

### 8.2 两种格式怎样选 scale

第 7 节从缓存读数，这里反过来看写入。令 $x$ 为一组原始值，$a=\max_i |x_i|$。两种格式都先求 scale，再量化 $x/s$。下面按 [tests/quant.py](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/tests/quant.py#L58-L189) 的参考实现写出有限输入的计算。`[A]`

**FP8 每 32 维一组。** scale 用 UE8M0 表示，向上取到 2 的整数次幂。数据用 E4M3 表示，末尾 64 维 RoPE 也一起量化。

$$
s=2^{\lceil\log_2(\max(a/448,10^{-4}))\rceil},
\qquad \hat{x}=\mathrm{E4M3}(x/s)
$$

**FP4 每 16 维一组。** scale 先限制范围，再舍入到 E4M3。量化数据时使用舍入后的 scale。

$$
s=\mathrm{E4M3}\bigl(\mathrm{clip}(a/6,2^{-9},448)\bigr),
\qquad \hat{x}=\mathrm{E2M1}(x/s)
$$

E2M1 的幅值可取 0、0.5、1、1.5、2、3、4、6。一个字节装两个数，偶数位置占低四位，奇数位置占高四位。参考实现在组内出现 NaN 时将对应的 scale 记为 NaN。读取时，把 $\hat{x}$ 和 $s$ 转成 BF16 再相乘。

### 8.3 一个 CTA 怎样复用共享内存

先算占用最大的部分。两块 BF16 向量占 `2 × 64 × 512 × 2 = 128 KiB`。两块原始数据按较大的行距预留，共占 `2 × 64 × 576 = 72 KiB`。两项合起来就是 200 KiB。

再看 [SharedMemoryPlan](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L141-L172) 的 `union`。装入 Q、循环处理 KV、写回 O 发生在不同阶段，可以共用这 200 KiB。若把下图左、右两栏相加，就会重复计算。图中偏移按结构和对齐要求推算，主核在[编译时检查](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L728-L732)是否超过 227 KiB。`[A]` `[D]`

```layout:smem
SharedMemoryPlan (alignas(1024), 推算大小 = 223,232 B = 218.0 KiB, 上限 227 KiB = 232,448 B)
偏移 (字节)
0        ┌────────────────────────────────────────────────────────────────────┐
         │ union u  (204,800 B = 200.0 KiB) — Prologue/Epilogue 与 Mainloop 复用 │
         ├─────────────────────────────────┬──────────────────────────────────┤
         │ 视图 A: qo (198,624 B = 194.0K)  │ 视图 B: kv (204,800 B = 200.0K)  │
         │  ┌────────────────────────────┐ │ ┌──────────────────────────────┐ │
         │  │ q: 64×512×2B (bf16)        │ │ │ dequant[0]: 64×512×2B (bf16) │ │
         │  │    65,536 B (64 KiB)       │ │ │    65,536 B (64 KiB, a=1024) │ │
         │  ├────────────────────────────┤ │ ├──────────────────────────────┤ │
         │  │ o union (max 133,088 B):   │ │ │ dequant[1]: 64×512×2B (bf16) │ │
         │  │  • o_buf: 65,536 B (64K)   │ │ │    65,536 B (64 KiB, a=1024) │ │
         │  │  • o_accum_buf (fp32,      │ │ ├──────────────────────────────┤ │ <- 131,072 B
         │  │    stride=520 避冲突):      │ │ │ raw_quant[0]: 64×576 B       │ │    static_assert:
         │  │    (63×520+512)×4 =        │ │ │    36,864 B (36 KiB, a=128)  │ │    sizeof(dequant)
         │  │    133,088 B (~130.0 KiB)  │ │ ├──────────────────────────────┤ │    >= sizeof(q)
         │  │  [尾差 6,176 B 未占用]      │ │ │ raw_quant[1]: 64×576 B       │ │    (128K >= 64K!)
         │  └────────────────────────────┘ │ │    36,864 B (36 KiB, a=128)  │ │
         │                                 │ └──────────────────────────────┘ │
204,800  ├─────────────────────────────────┴──────────────────────────────────┤
         │ union s_p (16,384 B = 16.0 KiB)                                    │
         │  • p_exchange_buf[4][32×32] fp32: 16,384 B (16 KiB)                │
         │  • s (bf16, 64×64):                8,192 B ( 8 KiB)                │
221,184  ├────────────────────────────────────────────────────────────────────┤
         │ rowwise_max_buf[128] fp32:            512 B  (CUTE_ALIGNAS(16))    │
221,696  ├────────────────────────────────────────────────────────────────────┤
         │ is_token_valid[4][8] char:             32 B  (64-bit mask × 4 buf) │
221,728  ├────────────────────────────────────────────────────────────────────┤
         │ tma_coord[4][64] int:               1,024 B  (4 × 64 个搬运坐标)    │
222,752  ├────────────────────────────────────────────────────────────────────┤
         │ tmem_start_addr (4B + 4B pad) + 23 × transac_bar_t (8B) = 192 B    │
         │   (last_store:1, q_tma/utccp:2, dequant_ready:2, raw_r/f:4,        │
         │    valid_coord_r/f:8, qk/so/sv:6)                                  │
222,944  ├────────────────────────────────────────────────────────────────────┤
         │ alignas(1024) 结构体尾对齐填充:       288 B                        │
223,232  ├────────────────────────────────────────────────────────────────────┤
         │ 距 227 KiB (232,448 B) 硬件上限余量: 9,216 B (9.0 KiB headroom)    │
232,448  └────────────────────────────────────────────────────────────────────┘
```

### 8.4 TMEM 的最后 128 列怎样分

O 占前 256 列，Q 再占 128 列。余下的 128 列留给点积 P。普通 `head64` 从第 400 列开始放 P（从 0 计）。融合核从第 384 列开始，能否同时容纳两块 P 取决于每块有多少候选位置。[普通核配置](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L78-L85) [融合核配置](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L231-L249) `[A]`

```layout:tmem
列号:    0                        256            384 400       448 464   480  512
         ├──────── 256 cols ──────┼─── 128 cols ─┼───┴─────────┴───┴─────┴────┤
head64   │   O (fp32, 64×512)     │ Q (bf16×2,   │空 │  P (fp32)   │   空闲   │
Decode   │   [0..256)             │ dual-rail)   │16 │  [400..464) │   48     │
(1-CTA)  │                        │ [256..384)   │   │  64 cols    │          │
         ├────────────────────────┼──────────────┼───┴───────┬─────┴──────────┤
fused    │   O (fp32, 64×512)     │ Q (bf16×2)   │ P_0 (64)  │   P_1 (64)     │
1-CTA    │   [0..256)             │ [256..384)   │ [384..448)│   [448..512)   │ ← 双缓冲免 tP_empty!
(B=64)   ├────────────────────────┼──────────────┼───────────┴─────────┬──────┤
fused    │   O (fp32, 64×512)     │ Q (bf16×2)   │ P_0 (96 cols, 单缓冲)│ 空闲 │
2-CTA    │   [0..256)             │ [256..384)   │ [384..480)          │ 32   │ ← 需 bar_tP_empty
(B=96)   └────────────────────────┴──────────────┴─────────────────────┴──────┘
  注: lane 0..63 存 rail 0 (偶 64-dim chunk: 0|2|4|6)，lane 64..127 存 rail 1 (奇 chunk: 1|3|5|7)
      每列为 32-bit 单元，故 Q 的 512 维 bf16 经 dual-rail 打包为 64×512/256 = 128 列。
```

融合核的 1-CTA 模式每块要 64 列，能放两块，读写交替。2-CTA 模式每块要 96 列，只能放一块。下一次覆盖前必须等 `bar_tP_empty`。可以对照图 5a 的后两个页签看这项取舍。

**不同内核的配置对照** `[A]`

| 维度 | `head64` Sparse Decode | `head128` Sparse Decode/Prefill | `fused_norm_rope_attn_rope_cast` |
| :--- | :--- | :--- | :--- |
| Cluster 规模 | 1 CTA (`384T`, 3 WG) | 2-CTA Cluster (`512T/CTA`, 4 WG) | 64 头 1 CTA，128 头 2 CTA，每 CTA 512 线程 |
| `B_TOPK` | `64` | `64` | 1 CTA 为 64，2 CTA 为 96 |
| TMEM 列划分 (`0..512`) | `O: [0..256)`<br>`Q: [256..384)`<br>`P: [400..464)` | `O: [0..256)`<br>`Q: [256..384)`<br>`P: [384..448)` | `O: [0..256)`<br>`Q: [256..384)`<br>1-CTA 双缓冲 `[384,448)` 和 `[448,512)`<br>2-CTA 单缓冲 `[384,480)` |
| 关键 SMEM 技巧 | `{Q, O}` 与 `{dequant[2], raw[2]}` 复用 `union`；FP8 行填充至 576 B | Decode 时 CTA0 分离加载 scale（`SCALE_STAGE_OFFSET`），CTA1 随 TMA 一次抓全 | Decode **原地反量化**（`raw` 写入 `kv_slots` 开头再覆盖写回 BF16），`RAW_KV_GROUP_BYTES` 128 B 对齐 |
| `NUM_BUFS` / `NUM_KV_SLOTS` | `2` (dequant/raw), `4` (index) | Decode: `3` K / `2` raw / `4` index，Prefill: `4` K | `3` KV slots, `4` indices bufs, `2` raw bars |
| 寄存器分配 (per thread) | WG0: 224, WG1: 72, WG2: 208 | 见 `phase1.cuh` `[A]` | 1-CTA Prefill: `256/56/72/128`<br>其他: `184/128/72/128` |

## 9. 怎样读性能数据

### 9.1 对比同一个算子的峰值

下面按阶段列出 [FlashMLA README](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md#L13-L79) 报告的最高吞吐，单位为 TFLOP/s。B200 的稀疏结果使用 CUDA 13.3。昇腾普通稀疏核采用 2026 年 11 月更新值，早期报告中的 410 和 360 对应 9 月版本。`[B]`

| 硬件 | 普通 Prefill | 融合 Prefill | 普通 Decode | 融合 Decode |
| :--- | ---: | ---: | ---: | ---: |
| NVIDIA B200 | 1350 | 1460 | 1024 | 950 |
| Ascend 950DT | 425 | 406 | 372 | 350 |

为什么普通解码的峰值高，官方仍建议试融合核？普通路径还要在内核外做位置编码和量化。要回答“哪条路径让生成更快”，需要固定查询数、有效索引长度和缓存格式，计时从 Q 投影输出到 Wv 投影输入的整段工作。`[D]`

README 还给出了 B200 稠密 MHA 前向和反向的 1460、1000，以及旧版 Hopper 稀疏预填充和解码的 640、410。它们的工作负载或版本不同。报告没有给出上述所有组合在同一输入下的延迟曲线。`[B]` `[U]`

### 9.2 两种流水线各在等什么

- **Blackwell。** 融合解码用两道交替的屏障（`NUM_RAW_BARS=2`）。第 $k+1$ 块只要等第 $k-1$ 块释放对应的槽位就可以发起搬运。[配置注释](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L221-L229) 解释了为什么单道屏障会让搬运串行等待。`[A]`
- **Ascend 950。** Cube 需要等 Vector 交回 S，Vector 也要等 Cube 释放缓冲区。[流水线注释](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L1943-L1964) 记录了缩放 O 和处理下一份 Q 的顺序要求。改动这些操作时，要同时检查两侧分别在等哪个信号。`[A]`

[第 00B 章的 128K 请求](./00B_全栈因果地图与单请求解剖标本.md)把 40 层解码注意力记作 `S13`，估算约占一步解码时间的 19%。这个比例属于该请求的成本估算，不能从上表峰值直接换算。沿该章的 `C1` 可以查反量化和内存布局，沿 `C8` 可以查 PDL 的读取依赖。`[D]`

## 10. 排障时先检查什么

### 10.1 结果不对或偶发异常

1. **先看索引。** 检查两份索引是否各自指向对应缓存，填充位置是否用 `-1`。固定相同的有效行，分别核对关闭和打开 `attn_sink` 的情况。正常情况下，sink 只改变输出，返回的 `lse` 保持相同。
2. **再看调度。** 若只在 CUDA 普通解码的长请求上出现差异，用新的 `FlashMLASchedMeta` 复算。比对长度数组的内容和 `enable_batch_invariant`，再检查第 7.4 节的 PDL 读写依赖。
3. **若只在切换后端后出现差异，**先核对权重的排列和 `out_sf` 的打包。比较 BF16 注意力结果和融合后的 FP8 输出前，要先统一旋转、量化及分组的口径。

### 10.2 Ascend 950 启动时断言失败

[Kernel::run](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L2423-L2460) 检查以下条件。这里列的是本章版本的实现要求。`[A]`

- 普通解码内部要求 `s_q=1`，主缓存和可选第二份缓存的页大小都大于 1。融合入口的展平方式见第 6.4 节。
- `topk` 和存在时的 `extra_topk` 各自是 64 的倍数。实际有效长度可以更短。Prefill 的 KV 要连续。
- 该实现检查 `num_sm == GRID_SHAPE`，配置值为 32。启动任务数取 `min(查询行数 × 每行分头组数, 32)`。这个上限来自[当前配置](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/config.h#L105-L110)。

### 10.3 CUDA 构建失败、未对齐或吞吐下降

- **寄存器溢出。** [构建脚本](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/setup.py#L153-L184) 对自研核做溢出检查，上游 CUTLASS 核豁免。用 `cuobjdump --dump-resource-usage` 定位具体实例，再检查 `scales_row` 的下标能否在编译期确定。`FLASH_MLA_SKIP_REG_SPILL_CHECK` 只会跳过检查。`[A]`
- **地址未对齐。** 用 `compute-sanitizer --tool memcheck` 定位访问。对于 `tma_gather4`，先看目标地址是否按 128 B 对齐，再看四行的总步长能否保持该对齐。[融合核中的对齐说明](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L149-L156) `[A]`
- **指令缓存命中率下降。** [融合核配置注释](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L164-L169) 给出一个 128 头、开启 Q-Norm 的样例。展开时命中率为 82.7%，压缩每个任务只执行一次的代码后为 89.6%。用 Nsight Compute 对照 `COMPACT_PER_JOB_CODE` 和实际模板。这个样例不能直接代表 V4.1 的所有解码调用。`[A]`

## 11. 接口速查卡与源码定位

### 11.1 按输入选入口

选择接口时，先分清输入来自连续张量还是分页缓存，再看下一层要 BF16 还是 FP8。表中 `b` 是批次大小，`s` 是查询行数，`h` 是查询头数，`k` 是索引宽度。普通稀疏接口的头维度是 512。`[A]`

| Python 入口 | 主要输入 | 返回值 |
| :--- | :--- | :--- |
| [flash_mla_with_kvcache](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/flash_mla_interface.py#L55-L122) | Q `[b,s,h,512]`，分页缓存，索引 `[b,s,k]` | BF16 输出同 Q 形状，LSE `[b,h,s]` |
| [flash_mla_sparse_fwd](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/flash_mla_interface.py#L185-L220) | Q `[s,h,512]`，连续 BF16 KV `[n,1,512]`，索引 `[s,1,k]` | BF16 输出、最大分数和 LSE，后两者均为 `[s,h]` |
| [融合 prefill](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/fused_norm_rope_attn_rope_cast.py#L52-L81) | 未旋转的 Q、连续 BF16 KV、位置和旋转表 | FP8 输出、scale、最大分数和 LSE |
| [融合 decode](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/fused_norm_rope_attn_rope_cast.py#L111-L162) | 未旋转的 Q `[s,h,512]`、分页缓存、索引 `[s,k]` | FP8 输出、scale 和 LSE |
| `flash_attn_varlen_func` | CUDA 稠密 Q/K 末维 128 或 192，V 末维 128 | 输出末维 128，另有反向接口 |

普通解码中，DeepInfer 的 [_pad_attention_heads](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/attention_backend.py#L6-L22) 会按需要给 Q 和 `attn_sink` 补头，调用后切回原始头数。128 头的 CUDA 分支复用 `fwd_for_small_topk/head128`，所以会在 `prefill` 目录下找到解码代码。`[A]`

### 11.2 按问题找代码

刚开始读时，先看 DeepInfer 的 `attention_backend.py`，确认走哪个接口。查 CUDA 用下表的 `head64` 或融合核配置。查 Ascend 950 则从 `kernel.h` 的模板字段顺着读到 `kernel_body.h`。

| 模块 | 文件与精确永久链接 | 关键符号 |
| :--- | :--- | :--- |
| KV 格式定义 | [`kv_cache_format.h#L7-L59`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/kv_cache_format.h#L7-L59) | `KVCacheFormat`, `KVCachePart`, `is_valid_kv_format_pair` |
| 原生转换指令 | [`helpers.h#L42-L180`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/helpers.h#L42-L180) | `fp8x2_to_bf16x2_with_scale`, `fp4x8_to_bf16x2x4`, `ue8m0_to_bf16x2` |
| 反量化器 | [`dequant_utils.cuh#L32-L114`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L32-L114) | `KVBlockDequantizer` |
| TMA 映射工具 | [`kv_cache_utils.cuh#L11-L62`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/kv_cache_utils.cuh#L11-L62) | `for_each_kv_block`, `make_kv_quant_part_tensor_map` |
| 解码公用子程 | [`common_subroutine.h#L74-L187`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/common_subroutine.h#L74-L187) | `retrieve_mask_and_reduce_p`, `rescale_O` |
| `head64` 稀疏解码 | [`decode/sparse/head64/kernel.cuh#L45-L742`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L45-L742) | `flash_fwd_splitkv_mla_fp8_sparse_kernel_devfunc` |
| `head64` 稀疏预填充 | [`prefill/sparse/fwd/head64/phase1.cuh#L70-L678`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fwd/head64/phase1.cuh#L70-L678) | `sparse_attn_fwd_kernel_devfunc` |
| `head128` 2-CTA 核 | [`fwd_for_small_topk/head128/config.h#L19-L152`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fwd_for_small_topk/head128/config.h#L19-L152) | `KernelTemplate`, `TiledMMA_P`, `TiledMMA_O` |
| 融合核配置 | [`core_attn/config.h#L86-L356`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L86-L356) | `WG0_REGS..WG3_REGS`, `tmem_cols`, `SharedMemoryPlan` |
| 权重预排列 | [`permute_q_b_proj/kernel.cu#L23-L63`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/permute_q_b_proj/kernel.cu#L23-L63) / [`permute_wv_proj/kernel.cu#L33-L95`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/permute_wv_proj/kernel.cu#L33-L95) | `permute_q_b_proj_kernel`, `permute_wv_proj_kernel` |
| 调度元数据 | [`get_decoding_sched_meta.cu#L26-L146`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu#L26-L146) | `get_mla_metadata_kernel` |
| Split-KV Combine | [`combine.cu#L43-L238`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/combine/combine.cu#L43-L238) | `flash_fwd_mla_combine_kernel` |
| DeepInfer 调用层 | [`attention_backend.py#L25-L139`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/attention_backend.py#L25-L139) | `prefill_attn_varlen_sparse`, `decode_mla_mqa_sparse` |
| Ascend 模板入口 | [kernel.h](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel.h#L8-L34) | `Config`、`ParamT` |
| Ascend 缓冲和分块 | [config.h](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/config.h#L30-L149) | `NUM_HEAD_SPLITS`、`UnifiedBufferMemoryPlan` |
| Ascend 索引与搬运 | [kernel_body.h](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L1362-L1541) | `run_process_index`、`run_issue_kv_gather` |
| Ascend 矩阵计算 | [kernel_body.h](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L2392-L2410) | `run_qk_gemm`、`run_sv_gemm` |

### 11.3 扩展加载和目录结构

导入 `flash_mla` 时，[初始化文件](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/__init__.py#L15-L32) 调用 `torch.ops.load_library`。[api.cpp](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/api.cpp#L3-L14) 用 `STABLE_TORCH_LIBRARY` 注册算子。CUDA 构建包含 8 个算子，其中两个稠密接口仅在 CUDA 启用。构建目标使用 PyTorch 2.10+ 的稳定 ABI 和 CPython 3.10+ 的有限 API。`[A]`

CUDA 编译目标为 `sm_100a` 和 `sm_103a`，`NVCC_THREADS` 默认为 32。Ascend 使用 `bisheng`，`ASCEND_NPU_ARCH` 默认是 `dav-3510`。[实例化列表](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/setup.py#L26-L94) 中有 2 种头数、3 种模式与格式组合、2 种 sink 设置和 3 种融合设置，得到 36 个 `.asc` 文件。[Ascend 构建](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/setup.py#L248-L285) `[A]`

```layout:flash-files
repos/FlashMLA/
├── setup.py                          # 构建脚本：自动探测 CUDA/ASCEND，SM100a/103a + Zero Register Spill 检查
├── flash_mla/                        # Python 封装层
│   ├── __init__.py                   # 加载 _build_info.py 与 .so/.npu，触发 STABLE_TORCH_LIBRARY 注册
│   ├── flash_mla_interface.py        # get_mla_metadata, flash_mla_with_kvcache, flash_mla_sparse_fwd, flash_attn_varlen_*
│   └── fused_norm_rope_attn_rope_cast.py  # prefill, decode, permute_q_b_proj, permute_wv_proj
├── csrc/
│   ├── params.h                      # ModelType, SparseAttnFwdMode, DecodingSchedMeta, SparseAttn*Params
│   ├── api/                          # PyTorch Stable ABI 绑定与特征分发器
│   │   ├── api.cpp                   # STABLE_TORCH_LIBRARY(flash_mla, m) 算子签名注册
│   │   ├── common.h                  # Arch, DISPATCH_*, detect_kv_cache_format_for_headdim_512, ImplBase
│   │   ├── sparse_decode.cpp         # SparseDecode_Sm100_Head64/Head128_Impl 与 split-KV 决策
│   │   ├── sparse_prefill.cpp        # SparseFwd_Sm100_Head64/Head128_Small_TopK_Impl
│   │   ├── fused_norm_rope_attn_rope_cast_fwd.cpp  # 融合核 prefill/decode 参数校验与 SF 分配
│   │   └── dense_fwd.cpp / dense_bwd.cpp           # CUTLASS Dense FMHA 入口
│   ├── cuda_kernels/
│   │   ├── defines.h                 # bf16, fp8_e4m3, transac_bar_t, NamedBarrier 别名
│   │   ├── kv_cache_format.h         # KVCacheFormat<MT>, KVCachePart<F, NUM_CTAS, CTA>, KVFormatPair
│   │   ├── smxx/decode/
│   │   │   ├── get_decoding_sched_meta/get_decoding_sched_meta.cu  # 单 Warp 贪心 Split-KV 调度核
│   │   │   └── combine/combine.cu    # PDL Split-KV 归约核
│   │   └── sm100/
│   │       ├── helpers.h             # 原生 cvt.rn.bf16x2.* 与 CUDA 13.1 回退
│   │       ├── dequant_utils.cuh     # KVBlockDequantizer 无 Bank Conflict 反量化器
│   │       ├── kv_cache_utils.cuh    # for_each_kv_block, make_kv_quant_part_tensor_map
│   │       ├── common_subroutine.h   # load_indices_and_generate_mask, retrieve_mask_and_reduce_p, rescale_O
│   │       ├── decode/sparse/head64/ # h_q=64 稀疏解码核 (config.h, kernel.cuh, instantiations/v41*.cu)
│   │       ├── prefill/sparse/
│   │       │   ├── fwd/head64/       # h_q=64 CLC 持久化稀疏预填充核
│   │       │   ├── fwd_for_small_topk/head128/  # h_q=128 2-CTA Cluster 核 (兼管 decode & prefill!)
│   │       │   └── fused_norm_rope_attn_rope_cast_fwd/
│   │       │       ├── core_attn/    # 融合核心核 (config.h, kernel.cuh, 12 个实例化 .cu)
│   │       │       ├── permute_q_b_proj/kernel.cu
│   │       │       └── permute_wv_proj/kernel.cu
│   │       └── prefill/dense/        # CUTLASS SM100 Dense FMHA fwd/bwd
│   ├── ascend_kernels/prefill/sparse/ # Ascend 950，预填充与解码共 36 个 .asc 实例
│   └── 3rdparty/kerutils/            # 自研底层封装 (tma_gather4, utcmma_ts/ss, CLC query, TMEM load/store)
├── docs/                             # 历史 Hopper 文档 (20250422 / 20250929) 与 Ascend 文档 (20260930)
└── tests/                            # quant.py, test-sparse-*.py, test-fused-*.py, test_fmha_sm100.py
```

### 11.4 版本与参考资料

本章按 [FlashMLA 98cea922](https://github.com/deepseek-ai/FlashMLA/tree/98cea9223f942d0dac14e19a7151da860207d169) 和 [DeepInfer cdd32f0c](https://github.com/deepseek-ai/DeepInfer/tree/cdd32f0ce5827ccdb817745d961d27c5353ec61e) 两份源码说明。`[A]` 表示源码，`[B]` 表示官方报告和 README，`[C]` 表示第三方材料，`[D]` 表示工程推算，`[U]` 表示目前缺少公开数据。

- **Ascend 950。** [官方中文报告](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20260930-ascend-prefill-deep-dive-zh.md) 解释了为什么采用 1C2V、如何分配片上空间以及怎样安排流水线。第 5、6 节对解码和融合细节的说明以本章版本的源码为准。
- **版本差异。** [2026 年 9 月的变更说明](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md#L25-L27) 记录了 Hopper SM90 和 V3、V3.2、V4.0 支持的移除。要读旧格式，可切到 [ba89a346](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7)。
- **旧版 Hopper。** [Seesaw 调度](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md) 和 [FP8 稀疏解码](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250929-hopper-fp8-sparse-deep-dive.md) 讨论旧版 WGMMA 和寄存器压力。旧版一行 656 B，包括 512 B FP8、128 B BF16 旋转分量和 16 B scale。

### 11.5 跨章索引

- 要回看窗口和压缩历史的来源，读[第 2 章 CED 与 Attention](./02_CED与Attention.md)和[第 12 章 KV Cache](./12_KVCache与存储系统.md)。
- 要跟一次请求的上下游，读[第 5 章推测解码](./05_DSpark推测解码.md)、[第 7 章 DeepGEMM](./07_DeepGEMM源码.md)和[第 11 章 DeepInfer](./11_DeepInfer推理引擎.md)。
- 要核对硬件指令和测量范围，读[第 13 章 GPU 硬件](./13_GPU硬件执行原理.md)和[第 15 章性能分析](./15_性能分析与Benchmark.md)。
