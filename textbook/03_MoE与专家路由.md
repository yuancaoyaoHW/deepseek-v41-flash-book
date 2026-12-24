# 第 03 章 MoE 与专家路由，一行输入怎样走过多张卡

请求 A 正在解释报表里的一个年份。跟踪其中一个位置，它在第 24 层选中了 6 个专家。日志却显示只发往 5 张卡。第二次运行时，选中的逻辑专家完全相同，其中一张收件卡又变了。哪一步出了错？

先把这件事拆成三个决定。**路由器挑选函数，分数决定函数输出占多大权重，部署系统选择执行函数的物理副本。** 三份记录都对上，才能判断这一行去了哪里，为什么回来得晚。

## 1. 选谁，给多少，在哪里算

### 1.1 先把 384 选 6 缩小成 4 选 2

假设分数已经过激活，图像位置有一张专用的偏置表。为方便心算，本节直接给出四个正分数，保留真实模型的 1.5 倍路由缩放 [D]。

| 逻辑专家 | 原分 | 文本偏置 | 图像偏置 | 图像排名用的分数 |
| --- | ---: | ---: | ---: | ---: |
| E0 | 0.90 | 0 | −0.40 | 0.50 |
| E1 | 0.80 | 0 | 0 | 0.80 |
| E2 | 0.60 | 0 | +0.30 | 0.90 |
| E3 | 0.20 | 0 | 0 | 0.20 |

文本行会选 E0、E1。图像行选 E2、E1，**入选第一名 E2 得到的权重反而更小**。因为算权重时要回到原分列。

$$
w_2=1.5\frac{0.60}{0.60+0.80}=\frac{9}{14},\qquad
w_1=1.5\frac{0.80}{0.60+0.80}=\frac{12}{14}.
$$

把图像偏置从 +0.30 调到 +0.40，名单仍然不变，两个权重也不变。若把 E0 的偏置从 −0.40 恢复到 +0.10，E0 会挤掉 E1。此时即使 E2 原分不变，分母也变了。说“偏置完全不影响输出”就漏掉了这条间接路径。

### 1.2 手算一次合回

只看输出向量的一个坐标。让 E2 输出 7，E1 输出 −7，另一个始终参与的共享专家输出 2。路由分支得到 `7 × 9/14 − 7 × 12/14 = −1.5`。加上共享分支，结果为 **0.5**。若按原表选中 E2、E1，却把加过偏置的分数也用作权重，结果会变成约 2.618。即便两个实现选中的专家 ID 完全相同，数值仍然可能不一致。

打开下面的「路由与副本」。先切换文本和图像，记录哪些 ID 进入或离开前六。然后固定模态和偏置，只改 rank 与行号。观察逻辑 ID、权重和副本号中哪些会变。图中只放 10 个候选，名称为教学标签，不代表训练得到的专家分工。

```widget:moe-router
```

### 1.3 把三个决定放回模型

```mermaid
%% arch: ch03-moe-arch
flowchart TB
    IN["残差流 4×5120<br/>hc_pre + RMSNorm → x"]

    subgraph ROUTER["① noaux_tc 选权解耦（bias 只管选谁）"]
        direction LR
        GATE["W_gate (BF16→FP32)<br/>sᵢ=√softplus(zᵢ)"]:::model
        SEL["选专家：sᵢ + bias / bias_vl<br/>全局 384 选 6"]:::key
        EPLB["EPLB 逻辑→物理<br/>(rank+tok·23333)%dup"]:::engine
        WT["算权重：绕过 bias 回查 sᵢ<br/>wₖ = 1.5·sₖ/(∑s+1e-20)"]:::mem
        GATE --> SEL --> EPLB
        GATE -->|"无偏直连"| WT
        SEL -.->|"Top-6 索引"| WT
    end

    subgraph EXP["② 非对称精度双路（分离路径示例）"]
        direction LR
        DISP["EP Dispatch<br/>FP8 5,376 B"]:::comm --> GEMM["本地 MXFP4 Grouped GEMM<br/>SwiGLU(limit=10) · 提前乘 wₖ"]:::kernel --> COMB["EP Combine<br/>BF16 10,304 B"]:::comm
        SH["1×FP8 共享专家<br/>本卡常驻 · limit_num_sms"]:::mem -.->|"∥ 并行重叠 + bias 融合"| COMB
    end

    OUT["y_routed + y_shared<br/>→ hc_post 写回 4 路"]

    IN --> GATE
    IN --> DISP
    IN --> SH
    EPLB --> DISP
    WT -.->|"wₖ"| GEMM
    COMB --> OUT

    classDef model fill:#3b82f622,stroke:#3b82f6
    classDef mem fill:#10b98122,stroke:#10b981
    classDef kernel fill:#a855f722,stroke:#a855f7
    classDef comm fill:#f59e0b22,stroke:#f59e0b
    classDef engine fill:#06b6d422,stroke:#06b6d4
    classDef key fill:#ef444422,stroke:#ef4444,stroke-width:2px
```

[A] 对照 [HF Gate、Expert 与 MoE](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L794-L907)。主干每个位置走 384 个路由专家中的 6 个，再走 1 个共享专家。共享分支不消耗 Top-6 名额，不参与上面的归一化。草稿层另用 128 选 3，不能把两套形状放进同一次矩阵乘。

## 2. 路由器怎样保留有用的差别

### 2.1 从 5,120 维到六个系数

设一批有 $T$ 行有效查询，进入前馈子层时，[四路残差](./04B_mHC与Mega-mHC.md)已读出一份向量并归一化。$X$ 是 $T\times5120$ 的矩阵。与 $384\times5120$ 的门控权重相乘，就有了每行的 384 个 logit。对单行 $x$，下式中的 $m$ 指文本或视觉模态。[参考实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L67) 中门控温度默认为 1。

$$
z_i=\frac{xW_i^\top}{T_{\rm gate}},\qquad
s_i=\sqrt{\log(1+\exp z_i)},\qquad
I=\mathrm{Top6Indices}(s+b^{(m)}).
$$

$$
w_i=\frac{1.5s_i}{\sum_{j\in I}s_j+10^{-20}}\quad(i\in I).
$$

沿源码找两次读。`topk` 读带偏置的排名分，`gather` 读原分。固定实现的 [Gate 参数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/moe.py#L57-L67) 保留独立的视觉偏置和文本偏置，门控投影不采用普通 FP8 GEMM [A]。选中边界附近，两位专家的排名分只差 0.001，投影或偏置的微小变化就可能换掉一个完整的函数。

### 2.2 为什么还要对 softplus 开方

先暂时把偏置清零。严格递增函数会保留 logit 排序，因此把 sigmoid 换成 sqrtsoftplus，精确实数下同一行的 Top-K 名单并不会凭空改变。改变的是原分之间的间距、归一化后的比例和梯度。再加回偏置，间距会决定同样的偏置能否改变排名 [D]。

$$s'(z)=\frac{\sigma(z)}{2\sqrt{\log(1+e^z)}}.$$

在上方「打分曲线」中输入 0，分数为 $\sqrt{\ln 2}\approx0.8326$，导数约 0.3003。输入 4，导数约 0.245，sigmoid 导数约 0.0177。大正数时前者近似 $\sqrt z$，所以仍能表达不同的高分。负数很小时，两者的梯度都会变小。这个计算说明函数性质，不能据此推出训练质量提升了多少 [U]。

### 2.3 模态内偏斜可以被全局平均掩盖

假设文本八次都去 E0，图像八次都去 E1。合起来两个专家各八次，看起来很均匀。若下一批全是图像，E0 就会闲下来。分开记录模态，可以在训练时分别调整选择偏置。路由打分的梯度与负载统计驱动的偏置调整需要分开分析。

- **双模态独立偏置**：图像 Token 与文本 Token 的表征分布迥异，若共用同一个偏置向量，可能出现“总负载看似均衡、但图像 Token 全挤进少数专家而文本 Token 填满其余专家”的**模态内隐性失衡** `[B]` Tech Report §2.1.1, p.8。因此 V4.1-Flash 分别维护 `bias`（文本）与 `bias_vl`（图像），根据 `image_mask` 逐 Token 切换偏置，在每个训练 step 后按各自模态的专家负载分别更新。
- **超参数与兜底项**：技术报告披露，预训练期文本和图像偏置的更新步长（bias update speed）均设为 **`0.001`**，同时保留极小的**序列级均衡损失（weight = `0.0001`）**，防止单条超长序列内部出现极端专家倾斜 `[B]` Tech Report §4.2.2, p.22。

部署侧还有一条容易误判的路径。检查 [gate_forward](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L365-L403) 的 `simulated_imbalance_ratio`、`gate_force_random` 和 `valid_token_mask`。合成路由可帮助隔离性能问题，却不能证明自然语言输入的分布或数值已经对齐。详见[第 15B 章](./15B_基准测试与复现.md)。

## 3. 专家内部做了什么

### 3.1 一个专家的三次矩阵乘

有 $M_e$ 行发给专家 $e$。把行按专家排在一起后，两个上投影都从 5,120 维变成 2,304 维，可以合在一次宽为 4,608 的矩阵乘中。再通过 SwiGLU 和一次下投影返回 5,120 维 [A]。

$$
g=\min(X_e W_1^\top,10),\qquad
u=\mathrm{clip}(X_e W_3^\top,-10,10),\qquad
Y_e=(w_e\odot\mathrm{SiLU}(g)\odot u) W_2^\top .
$$

这里 $w_e$ 是每行一个系数，沿中间维度广播。`gate` 在这里指 SwiGLU 的一个激活分支，与前面的 384 路路由器承担不同工作。试把 `gate` 设成 −15，`up` 设成 15。前者保留 −15，后者变成 10。SiLU 在负半轴有下界，不能把两支都写成对称截断。对照 [Expert.forward](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L843-L853)。

为什么在下投影前乘权重？若下投影无偏置，实数线性变换与逐行标量乘可以交换。若中间要转 BF16 或量化成 FP8，舍入就可能不同。对齐两个后端时，分别截取乘权前、乘权后和下投影输入三处数值。

### 3.2 参数、激活量、实际驻留量

一位专家的参数量为 `3 × 5120 × 2304 = 35,389,440`。先只看 40 层中的这些投影，不计 gate、偏置、注意力、嵌入和草稿 [D]。

| 所问的量 | 计算 | 结果 |
| --- | --- | ---: |
| 全部路由参数 | 40 × 384 × 35,389,440 | 543.58 B 参数 |
| 一个 Decode 查询用到的专家参数 | 40 × (6 + 1) × 35,389,440 | 9.91 B 参数 |
| 仅走 20 层编码器的那一行 | 20 × (6 + 1) × 35,389,440 | 4.95 B 参数 |
| 一位路由专家的 MXFP4 权重与缩放 | 35,389,440 × 17 / 32 字节 | 18,800,640 字节 |

表中 B 参数表示十亿个参数。最后一行的 17 来自 32 个四位数占 16 字节，加一个缩放字节。单卡要保存分给自己的全部权重，不能因为每行只命中 6 位专家，就只给任意 6 位留空间。EP64 无冗余时每卡每层存 6 份，40 层约 4.20 GiB。加到每卡 7 份后约 4.90 GiB，折合 5.26 GB。这个数仍未包含非路由部分。

## 4. 扩展到多卡，先说清楚哪一边固定

### 4.1 同一行有几个目的地

让排在本卡的输入行 7 选中六位专家。设源卡为 0，它们落在卡 `[0,1,1,2,3,4]`。有六份专家指派、五个不同的目标卡，其中四个远端目标。若 1 和 2 又位于同一台远端机器，还可以考虑跨机只传一份再本地转发。Combine 必须把各项贡献按原始行号合回，不能把传输去重误解为删掉一次专家计算。到[第 08 章](./08_DeepEP源码.md)可逐字节核对。

### 4.2 每个逻辑专家收到多少行

设 $p$ 是共享这批输入的 EP 组卡数，DP 与 EP 等大、CP1，每卡有 $q$ 个**目标模型查询行**。忽略 padding、丢弃和额外指派，每行选择六个逻辑专家。所有专家的输入行数之和为 $6pq$。因此无论分布是否均匀，按 384 位逻辑专家求算术平均，都有

$$
\bar M_{\rm logical}=\frac{6pq}{384}=\frac{pq}{64}.
$$

均匀路由只是让单个专家的期望接近这个均值。路由高度集中时，最大的 $M_e$ 可以远高于均值。下表假设每卡都有 64 条请求，所有草稿都送检 [D]。

| 固定条件 | 每卡查询 | EP8 组总行数 → 每专家均值 | EP64 组总行数 → 每专家均值 |
| --- | ---: | ---: | ---: |
| 每请求 1 行 | 64 | 512 → 8 | 4,096 → 64 |
| 每请求 1 + 3 行 | 256 | 2,048 → 32 | 16,384 → 256 |

**换一组分母试试。** 固定全组 512 个查询行，无论怎么切成 8 张还是 64 张卡，平均每专家都是 8 行。这时可变化的是每卡存几份权重、谁要跨域、一次矩阵乘能否填满。对照[第 14 章](./14_分布式推理与通信.md)。

```widget:expert-rows
```

### 4.3 专家收到的行越多，权重读取越划算吗

考虑一个具体矩阵组。把一次乘加记作两次浮点运算。用一次读取全部专家权重，加上输入、双上投影写出、量化后中间值和最终输出各一次的字节，估算所列张量的算术强度。省略激活核重读、缓存复用、对齐和通信。这是用于比较的子集模型 [D]。

$$
F(M)=70{,}778{,}880 M,\quad
Q(M)=18{,}800{,}640 + (5280+9216+2376+10240)M .
$$

| 单专家收到的行 | 计算 GFLOP | 所列字节 MB | 算术强度 FLOP/B |
| ---: | ---: | ---: | ---: |
| 1 | 0.071 | 18.83 | 3.76 |
| 8 | 0.566 | 19.02 | 29.77 |
| 16 | 1.132 | 19.23 | 58.88 |
| 32 | 2.265 | 19.67 | 115.16 |
| 64 | 4.530 | 20.54 | 220.58 |
| 128 | 9.060 | 22.27 | 406.79 |
| 256 | 18.119 | 25.74 | 703.90 |
| 512 | 36.239 | 32.68 | 1,108.83 |
| 1024 | 72.478 | 46.56 | 1,556.54 |

第一项权重是固定成本。增加行数时，$F/Q$ 先快速增长，再受每行激活字节约束。用实际物理专家的行数代入后，还要核对分组矩阵的对齐、空组、吞吐上限和 HBM 实测流量。[第 07 章](./07_DeepGEMM源码.md)追踪矩阵乘，[第 15 章](./15_性能分析与Benchmark.md)解释为何这张表不能直接预测延迟。

### 4.4 为什么公开图上的增益小得多

[Wide-EP 图](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/images/wide_ep_decode_pareto.png)在每卡并发 64 时读得 EP8 约 12,642、EP64 约 15,704 tok/s/卡，增幅约 24.2% [B][D]。这两条线分别含 32 和 64 个冗余槽，实际查询和可用设备都在变。不能拿另一张单域图上的 18,003 替换 15,704，也不能把逻辑均值的八倍当作吞吐倍率。

如果只优化专家计算，整层还有注意力、路由、等待和共享分支。回到 [00B 的时间线](./00B_全栈因果地图与单请求解剖标本.md)，先让计算分支早结束，再观察别的分支是否接管了关键路径。

## 5. 为什么同一个逻辑专家会换卡

### 5.1 分开看复制和放置

让两张卡各有两个物理槽。三位专家的最近负载分别为 80、30、10。只有三个逻辑专家，第四个槽给谁？把热点 80 拆成 40、40，降序放置，两卡可分别得到 40+30 和 40+10，较重一侧为 70。若复制冷专家 10，即使两个副本都分到 5，某张卡仍至少要扛 80 [D]。

总量始终为 120，所有物理槽的均值始终为 30。仅看这个均值发现不了改进。现场要同时保存逻辑直方图、逻辑到物理映射、每个物理槽的有效行以及最忙卡完成时刻。

| 机制 | 作用阶段 | 核心算法与数据结构 | 优化目标 | 源码位置 |
| :--- | :--- | :--- | :--- | :--- |
| **训练偏置** | 训练期（每 step） | 文本 `bias` / 图像 `bias_vl` 独立按模态专家计数更新（步长 `0.001`） | 缓解静态/模态内路由失衡，不干扰语义梯度 | `[B]` Tech Report §2.1.1, §4.2.2 |
| **EPLB 独立版** | 推理期 / 定期重排 | 贪心复制热点专家（`weight / logcnt` 最大者加副本）+ 降序贪心装箱 `balanced_packing`；支持分层（组→节点→卡）或全局模式 | 降低最忙卡的负载，通过冗余副本分散热点 | `[A]` [EPLB/eplb.py](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py#L5-L162) |
| **DeepInfer 在线 EPLB** | 推理期在线运行 | 维护滚动历史窗口 `[window_size, L, local_phy]`；用 TileLang 算子实现 **per-step 峰值缩减贪心复制**（`eplb_replicate`）与 **Batch-Greedy 放置**（`eplb_batch_greedy`）；NVLink 域内通过 `symm_mem` 镜像原地 Shuffle 权重 | 最小化 $\sum_t \max_r \text{load}(r, t)$（**逐 step 峰值和**，比平均负载更贴合屏障延迟） | `[A]` [policy.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/policy.py#L15-L125), [eplb_schedule.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/eplb_schedule.py#L10-L177) |
| **LPLB 研究版** | 训练/推理每 batch 动态调度 | 基于静态冗余拓扑 `r2o`（Cube / Hypercube / Torus，每副本连接恰好 2 张卡），通过**早期版** DeepEP/NVSHMEM（注：现行 **DeepEP V2.6** 已迁至 **NCCL GIN (`GDAKI`)** 并移除 V1/NVSHMEM/IBGDA）同步当前 batch 专家计数，用**单 SM 内点法（IPM, cuSolverDx/cuBLASDx）**求解 LP，将过载原专家的 Token 动态重定向到镜像卡 | 消除单 batch 随机波动导致的瞬时倾斜 | `[A]` [LPLB/README.md](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/README.md#L1-L79), [planner.py](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/planner.py#L38-L266) |

> **LPLB 的明确局限**（官方 README [B] [LPLB/README.md#L67-L72](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/README.md#L67-L72)）：
> 1. 仅按总 Token 数均衡，未建模 Grouped GEMM 耗时的非线性特征；
> 2. 机内求解耗时约 **~100 µs**（跨机更长），在小 batch Decode 下不可忽略；
> 3. 极端全局倾斜时，因 LPLB 限制每个原专家最多 2 份副本（`assert max_logcnt == 2` `[A]` [planner.py#L173](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/planner.py#L173)），表现可能劣于可多副本复制的 EPLB。这里将 LPLB 作为研究对照，不能把它画成 DeepInfer 的必经步骤。

### 5.2 用行号重放一次副本选择

在下列 TileKernels 路径上，假设逻辑专家 E17 的三个物理副本编号是 `[5,18,37]`，源 rank 为 2，核内行号为 7。`(2 + 7 × 23333) mod 3 = 1`，于是读到物理槽 18。同一行移到索引 8 会选到另一份副本。映射变化时还须核查副本里的权重是否与 E17 一致。

在 `TileKernels` 的 `moe_topk_gate_forward_cuda.py` 中，当逻辑专家 $e$ 拥有 `num_duplicates = logical_count[e]` 个物理副本时，并非每次都发给副本 0，而是用行号与 rank 选副本 `[A]` [moe_topk_gate_forward_cuda.py#L41,L280-L284](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/moe_topk_gate_forward_cuda.py#L280-L284)：

```python
duplicate_idx = (ep_rank + global_token_idx * 23333) % num_duplicates
topk_idx_var = to_physical_map[logical_expert_idx, duplicate_idx]
```

[DeepGEMM 融合门控](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/epilogue/sm100_mega_gate.cuh#L187-L211) 也能看到同样的副本计算 [A]。这个分散规则依赖输入排列，不能保证任意批次都均匀。它说明开头两次运行可能都对。要在训练侧重放路由，先保存逻辑 ID，再按目标布局解析副本。详见[第 19D 章](./19D_异步后训练与多教师OPD.md)。

### 5.3 在线重排如何换权重

DeepInfer 在 NVLink 超节点内执行 EPLB 在线重排时（每 1,000 Prefill steps 或 10,000 Decode steps `[B]` `inference_deployment_qa.md`, L127, L131）：
1. **逐层分布式归约**：`_aggregate_local_history()` 仅保留本 rank 负责的 `layer % ep_size == rank` 层历史，复用单层 `[H, E]` scratch 缓冲，避免构造全量 `[H, L, E]` 张量 `[A]` [eplb/\_\_init\_\_.py#L217-L238](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L217-L238)；
2. **分布式并行计算新布局**：各 rank 仅计算自己负责层的 `eplb_replicate` 与 `eplb_batch_greedy`，再经一次 `all_gather_into_tensor` 广播全局映射 `[A]` [policy.py#L97-L125](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/policy.py#L97-L125)；
3. **单层 `symm_mem` 镜像原地 Shuffle**：仅额外分配 **1 层** 权重的对称显存镜像 buffer，逐层通过 NVLink 从对端直接拉取目标专家权重原地覆盖，随后更新 `physical_to_logical_map` / `logical_to_physical_map` / `logical_count` `[A]` [eplb/\_\_init\_\_.py#L202-L215,L261-L278](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L202-L215)。

## 6. 同一行在三个实现里留下什么证据

### 6.1 HF 参考路径，保留行号和选择槽

读下面的代码时，令一个输入行两次出现在不同专家的子矩阵里。`idx` 决定结果写回哪一行，`top` 决定这一行取第几个权重。对同一行把权重顺序打乱，即使最后还原了专家 ID 集合，合回值也会改变。

[A] 下面节选自固定版本的 [model.py#L811-L906](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L811-L906)。保留参考实现的计算顺序，注释给出对应形状。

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

HF 参考代码通过对部分和做 AllReduce 合并卡间结果。引擎路径把激活发给持有专家的卡再合回。比较两边时，先对齐同一行、同一逻辑专家的输入和输出，最后再看跨卡归约顺序。

### 6.2 DeepInfer 的分支条件比函数名更重要

[A] 从[入口条件](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L184-L200)读到[执行分叉](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L571-L623)。固定快照检查平台、乘法精度组合和专家组是否处于同一高速域。即使 EP 都等于 64，跨域与单域也可能选到不同路径。

- **融合路径。** Gate 把目的槽和权重写入对称缓冲。使用 FP8 激活时，检查数据指针和缩放指针是否对应同一组预先约定的存储。随后直接调用融合专家实现并返回。
- **分离路径。** Dispatch 的事件就绪后才拿到专家输入和句柄。按专家分组执行两次矩阵乘，中间完成激活和乘权。合并前记录事件，然后安排共享分支。最终的等待要读事件依赖才能解释。
- **排查方法。** 有效行、逻辑 ID 和权重相同，再看物理槽和接收前缀和。一个对齐到 4 行的专家段只有 3 行有效数据，下一段起点仍需跳过那一行空隙。不要把空隙纳入门控统计。

以下代码是 CUDA 路径的带注释节选，略去条件和异常处理。`L1/L2` 在这里指专家的两次矩阵乘，与主干层号无关。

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
        # 这里省略基准强制路由参数，按自然路由说明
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
# 1. DeepEP V2.6 (跨域时核实后端) All-to-All Dispatch（已移除 V1/NVSHMEM/IBGDA；按 expert_alignment 对齐并累计 expert_count）
event_overlap = self.dispatch(hidden_states, topk_idx, topk_weights, input_metadata, None)
moe_in_hidden, _dispatched_topk_idx, dispatched_topk_weights, handle = event_overlap.current_stream_wait()
# 2. Grouped GEMM L1 (FP8xFP4) -> 融合 SwiGLU+clamp+乘权重+FP8 quant -> Grouped GEMM L2 (FP8xFP4)
moe_out_hidden = self.routed_experts_forward(
    moe_in_hidden, dispatched_topk_weights,
    handle.psum_num_recv_tokens_per_expert, expected_m=None,
)
# 3. 限制计算 SM 数，给 shared_forward 与 EPBuffer.combine 留出重叠机会
combine_pre_evt = self.ep_buffer.capture()
with limit_num_sms(envs.DEEPINFER_USERBUFFER_COMM_SMS, enabled=PLATFORM.is_gpu):
    shared_out = self.shared_forward(hidden_states)
event_overlap = self.combine(moe_out_hidden, shared_out, handle, combine_pre_evt)
moe_combined_hidden, _combined_topk_weights = event_overlap.current_stream_wait()
self._finish_decode_step(input_metadata)
return moe_combined_hidden
```

### 6.3 TileKernels 中一行如何分给一个 Warp

这是一份可对照的门控实现。先找掩码和强制路由的分支，再跟踪正常路径。未加偏置的分数需要保留到 Top-K 结束；最终写出前要区分逻辑下标和物理下标。DeepInfer 以上路径调用的是 DeepGEMM 的门控入口，不能把两个库都算作这一步必经的 kernel。

TileKernels 提供了独立可移植的 TileLang MoE Gate 实现（覆盖 CUDA 与 Huawei Ascend 后端）`[A]` [sqrt_softplus.py#L23-L26](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/sqrt_softplus.py#L23-L26), [moe_topk_gate_forward_cuda.py#L205-L288](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/moe_topk_gate_forward_cuda.py#L205-L288)：

```python
# === sqrt_softplus.py L23-L25 (CUDA 分支) ===
@T.macro
def sqrt_softplus_forward_cuda(x: T.Ref):
    # x > 20 时 softplus(x) − x = log1p(exp(−x)) < 2.1e−9，此时选取 x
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

## 7. 从一份权重到一个报文

### 7.1 同时移动数据和缩放

先核对三个层次的布局。真实 HF 加载时直接填充已打包的 FP4 张量，合成权重路径才从 FP8 转为 FP4。[读取已打包参数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L215-L221)后，[只有融合路径进入专用重排](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L261-L276)。继续核对 `[A]` [scaling-factor-format.md#L395-L440](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/docs/scaling-factor-format.md#L395-L440), [mlp.py#L47-L112](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L47-L112)：

1. **原始 HF 布局**：`weight: [N, K//2]`（`float4_e2m1fn_x2`），`scale: [N, K//32]`（`float8_e8m0fnu`）。
2. **Packed `int32` MN-major SF（Section 3 契约）**：每 4 个沿 `K` 连续的 `ue8m0` 指数按小端字节打包为 1 个 `int32`，形状变为 `[num_local_experts, mn, ceil_div(K, 128)]`，步长 `[..., 1, align(mn, 4)]` 满足 TMA 对齐。
3. **Mega-MoE 专用重排（`transform_weights_for_mega_moe_inference`）**：
   - 将 L1 的 `gate` 与 `up` 行按 **8 行粒度交错排列**（权重和 SF 同步交错），使 epilogue 无需跨半矩阵读取就能就地计算 `SiLU(gate) * up` `[A]` [inference.py#L97-L132](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/mega_moe/inference.py#L97-L132)；
   - 对 L1 与 L2 的 SF 施加 **UTCCP 128 行内转置**：`reshape(num_groups, -1, 4, 32, packed_sf_k).transpose(2, 3).reshape(num_groups, mn, packed_sf_k)`（要求 `mn % 128 == 0`，而 $2304 = 18 \times 128$、$5120 = 40 \times 128$ 均能整除。`[D]`）`[A]` [utils.py#L4-L18](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/mega_moe/utils.py#L4-L18)。

```layout:mxfp4
╔══════════════════════════════════════════════════════════════════════════════╗
║  1 个 MXFP4 量化块（沿 K 维连续 32 个权重元素）= 16 B 数据 + 1 B 缩放因子    ║
║  平均存储开销 = 17 B / 32 elem = 0.53125 B/elem (4.25 bit/elem)              ║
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

从普通分组矩阵乘切到 Mega-MoE 时，先检查前八行 gate 和 up 在哪里相遇，再看每组缩放如何进入片上存储。

```layout:interleave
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
  每组内展示一个 128 行 tile，完整维度是 [组, tile, 4, 32, packed_sf_k]。
  转置前 (行优先看 4×32):                   转置后 .transpose(2, 3) (UTCCP 硬件期望):
  +---------------------------+             +---------------------------+
  | g=0: r0,  r1,  ..., r31   |             | t=0:  r0,  r32, r64, r96  |
  | g=1: r32, r33, ..., r63   |  ────────►  | t=1:  r1,  r33, r65, r97  |
  | g=2: r64, r65, ..., r95   |  reshape +  | ...                       |
  | g=3: r96, r97, ..., r127  |  transpose  | t=31: r31, r63, r95, r127 |
  +---------------------------+             +---------------------------+
  注：要求 mn % 128 == 0；V4.1-Flash 的 2304/4608/5120 均满足整除约束。
```

只测第一层结果时，若恰好用常数 scale，错位的缩放表也可能蒙混过关。构造各行、各组使用不同指数的输入，把某一行的 gate 和 up 还原出来，再逐组比对。确认重排只是改变地址，随后再测算术误差。

### 7.2 单独核算有效激活与报文

去程每行含 5,120 B 的 FP8 激活和 160 B 的缩放。加入元数据与对齐后，下面的布局是 5,376 B。回程 BF16 向量的净量为 10,240 B，示例报文为 10,304 B。条件和字段见[第 08 章](./08_DeepEP源码.md)。

> 来源：`deep_ep/include/deep_ep/layout/ep/token.cuh#L10-L82` 与 `common/compiled.cuh#L67-L68`（`kNumTMAAlignmentBytes=32`、`kNumRDMAAlignmentBytes=64`）`[A]`。注意：**`TokenLayout` 线协议中 `topk_idx` 固定为 32-bit `int32`**（而非 HF/PyTorch 外层的 `int64`）。以 `hidden=5120, fp8_e4m3, gran_k=32, num_topk=6, with_metadata=true` 计算单槽位字节偏移：

```layout:dispatch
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

若 6 个路由专家都需要单独远程发送，单行的双向激活与缩放为 `6 × (5,280 + 10,240) = 93,120 B`。按这份示例布局计六份双向报文则是 `6 × (5,376 + 10,304) = 94,080 B`。实际还有本地命中、同卡去重、跨机转发和链路协议开销。不同口径要分别列出。

## 8. 把一个慢步定位到第一处异常

### 8.1 三次小实验

| 现象 | 只改变一个条件 | 能推翻判断的结果 |
| --- | --- | --- |
| 图像批变慢 | 保持批量与长度，按模态分别回放路由直方图 | 物理专家行数与到达差都没变，回到视觉准备 |
| 收件卡改变 | 固定输入，保存重排前后映射，按逻辑专家还原输出 | 同一个逻辑 ID 对应的权重内容不等，先查迁移 |
| Combine 变长 | 同步记录最早和最晚进入者以及完成时刻 | 到齐后的区间不变，回查慢卡之前的工作 |

[D] 用[第 15 章的两条轨迹](./15_性能分析与Benchmark.md)验证最后一行。第一次读日志只留一张卡，第二次加入最后到达者，写下自己的判断在哪一步改变。性能回归的均衡路由与自由生成的真实路由要分开验收。

### 8.2 参数和源码速查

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

**下一步。** 专家看到的是当前隐藏向量。要让一段固定短语直接复用学过的特征，还能怎样做？[第 04 章 Engram](./04_Engram与mHC.md)从“交通大学”的两种前缀开始。
