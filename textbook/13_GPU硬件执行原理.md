# 第 13 章 GPU 硬件执行原理

同一个 128K 请求，模型、输入和显卡都没换。团队把注意力核加速了一倍，用户看到下一个 token 的时间却几乎没动。**哪一段工作决定了这一步什么时候结束？**

先看整步的时间线，再选一个真正挡住后续工作的内核，最后进入 SM 看它在等什么。这样读硬件，每一个寄存器和每一条指令都对应一个可以验证的性能问题。

## 1. 先把延迟的起点和终点画出来

### 1.1 三个不同的秒表

| 想回答的问题 | 起点和终点 | 容易漏掉的时间 |
| --- | --- | --- |
| 用户多久看到第一段结果 | 请求到达服务 → 首段实际可见输出 | 路由、排队、历史换入、协议缓冲 |
| 引擎多久能继续生成 | 相邻 Decode 步相同边界之间 | CPU 提交、其他 rank、图与图之间的等待 |
| 一次设备工作用了多久 | 设备开始执行 → 相应的完成事件 | 发射前的 CPU 时间和消费者之后的等待 |

A 有 120K 命中历史，按净载荷需取回 104.30 MiB 全局 KV。就算独享一条理论 50 GB/s 的链路，串行传输这批字节也要约 **2.19 ms**。这只回答“经过这条链路的理想服务时间”。它没有计算 CHECK、取数排队或 GPU 等待。跨池互联、存储网络和本机 PCIe 还可能是不同链路 [D]。

假设数据在第 3 ms 全部到达，消费者到第 5 ms 才需要它，则这次搬运没有延后消费者。若到第 7 ms 才齐，就有 2 ms 暴露在关键路径上。分层换入时应对每一层分别问这个问题。[生产换入路径](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L189-L191) [B]

### 1.2 图 14 · 一轮 Decode 的依赖关系

[A] [主模型](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L196-L251) 提前发起 Engram 查表，在相应层消费。[Worker](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/worker.py#L114-L171) 发射前向后处理上一轮结果，然后才发射采样。下图把前向缩成三段，箭头表示必须满足的依赖。CPU 提交动作与 GPU 执行并不同时结束。

```mermaid
%% arch: gpu-overlap
flowchart TB
    A["提交本轮前向"] --> B["GPU 执行第 0 层"]
    A --> C["发起词表预取"]
    A --> D["CPU 处理上一轮输出"]
    B --> E["第 1 层消费词表"]
    C --> E
    E --> F["其余前向与跨卡协作"]
    F --> G["设备可以执行采样"]
    D -->|"准备完成，提交采样"| G
    G --> H["目标验证和下一轮草稿"]
```

如果查表晚于第 0 层，最先受影响的是第 1 层。把第 0 层继续加速，甚至会让它后面那段等待看起来更长。要判断这次改动有没有收益，看右端完成时刻是否前移。

### 1.3 动手改一条依赖

用一组教学时间模拟上图。令 $C$ 是上一轮 CPU 后处理，$L$ 是第 0 层，$F$ 是第一次要等的取数，$R$ 是后续前向，$S$ 是采样。假设上一步结果已就绪，忽略提交开销，预取可与第 0 层同时开始。

$$
T_{\mathrm{forward}}=\max(L,F)+R,\qquad
T_{\mathrm{step}}=\max(C,T_{\mathrm{forward}})+S
$$

关掉预取时，前一项换成 $L+F$。关掉 ZOS 时，CPU 与本轮前向按串行相加。下面只模拟这两个交接点，不包含其他层的预取、其他请求或资源争用 [D]。

```widget:gpu-pdl-streams
```

初始 $C=3$、$L=1$、$F=2$、$R=5$、$S=1$，单位均为 ms。一步需要 8 ms。把 CPU 从 3 ms 缩短到 1 ms，仍要 8 ms。若 CPU 增至 9 ms，一步需要 10 ms，此时优化前向不会改变采样的开始时刻。**同一项优化换一个批次就可能没有收益。**

### 1.4 一步快了，为什么用户可能更慢

推测解码每轮能提交的 token 数在变化。假设同一条持续活跃的请求，方案甲 10 步耗时 100 ms、提交 30 个 token，方案乙 10 步耗时 90 ms、提交 20 个 token。乙单步更短，但每个有效 token 从 3.33 ms 上升到 4.50 ms。

所以要同时记录每步时长、有效提交量和各请求的输出间隔。用总时间除以提交量只能描述平均值。流式输出可能成批抵达，用户感知的停顿还需看分位数。读[第 15B 章](./15B_基准测试与复现.md)的基准图时，也要先看并发、接受长度和计时边界。全书用的 11.52 ms 是按吞吐点反推的示例，不能当作这里的硬件实测时间线。

## 2. 谁把 GPU 留在等待状态

### 2.1 从日志到时间线

先固定请求轨迹、命中条件、图档、并行拓扑和运行版本。比较慢步与正常步，按相同的 `rank + step` 对齐。重点观察以下四种证据。

| 观察到的现象 | 下一步要看什么 | 能排除什么误判 |
| --- | --- | --- |
| 设备空闲，主机尚未提交下一个核 | `schedule`、`launch_forward`、事件等待与主机线程调度 | 不能把空白区都算成显存慢 |
| 已提交工作，但某条流迟迟不启动 | 同流前驱、跨流事件、图边和通信完成点 | 提交早不等于输入已就绪 |
| 某一 rank 的通信区间很长 | 对端在进入集合通信之前做了多久的计算 | 最早到的卡可能等得最久 |
| 某个核本身持续变慢 | 同形状下的读写字节、活跃线程、停顿原因 | 排除形状、选档与路径切换 |

[A] [StatsLogger 输出字段](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/stats_logger.py#L305-L352) 包括 `running`、`pending`、`scheduled`、`num_batched_tokens`、`avg_verified_len`、`moe_lb`、页池与状态池使用率。观察一轮差异时保留原始事件，窗口平均值很容易抹掉尾部慢步。引擎统计的 TTFT 起点也未必等于外部请求到达网关的时刻。

[主模型 FLOPs 估计器](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/flops_estimator.hpp#L13-L80) 将一次乘加计为 2 FLOPs，排除用于加速主模型的 DFlash 计算。MFU 变化可能来自实际处理的位置变化，不能从一个 MFU 数字反推出硬件执行单元的忙闲程度。

### 2.2 同一份输入，三种搬运手段

| 数据 | 谁发起 | 消费者如何知道已就绪 |
| --- | --- | --- |
| 请求的很多小元数据 | [CopyStreams](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/copy_streams.cpp#L54-L146) 把多个不超过 64 KiB 的小张量合并入 pinned 缓冲 | 拷贝流记录事件，调用流等一次 |
| 长历史的 KV 页 | 生产引擎用网卡逐层从主机换入 [B] | 需要该层的页在首次读取前可用，具体事件协议未公开 [U] |
| 远端 Engram 行 | [EngramRuntime.fetch](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram.py#L214-L253) 在首次使用前发起 | 各层通过自己的 hook 取得对应结果 |

大张量跳过额外的 CPU 拼接，仍然要 H2D 拷贝。合并 DMA 减少了发射次数，却会多出 CPU 的内存复制。是否获益取决于张量个数、大小、内存是否已注册，以及消费者原本要等多久。

对 Engram，同一批请求提前发出 L1 和 L14 的读取，两个消费者的最后期限却不同。L14 之前还有许多层可运行。只看整批 RDMA 总耗时，判断不了 L1 是否在等。Ascend 的[部署说明](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L81-L87)把表留在 NPU，不能照搬 NVIDIA 的主机网卡路径。

### 2.3 三种重叠各解决什么

- **跨步**。ZOS 让上一轮 CPU 后处理与当前 GPU 前向重叠，见[第 11 章](./11_DeepInfer推理引擎.md)。
- **跨流**。以普通 EP 路径为例，[专家前向](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L606-L616) 在共享专家之前记录事件，通信流等这个更早的事件，允许 Combine 与部分共享专家计算重叠。最后仍须等结果。两个流也可能争用同一组 SM 或显存带宽。
- **相邻内核**。程序化依赖启动（PDL）允许后继核提前做不依赖前驱结果的准备，读取结果之前仍需正确同步。硬件是否真的并发执行取决于资源和调度。[CUDA 执行语义](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#programmatic-dependent-launch-and-synchronization) [B]

CUDA Graph 降低的是重复提交工作时的主机开销。图内两个有明确数据依赖的节点仍然要按依赖执行。分析时把图回放次数、图内核执行时间和图间等待分开。[图内事件计时](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/graph_timer/graph_timer_cuda.cpp#L19-L85) [A]

## 3. 选中一个慢核后，先估算它搬了什么

### 3.1 区分缓存容量、逻辑读取量和实际显存流量

A 的 128K 全局 KV 占 111.25 MiB 有效载荷，这是**整条序列、多个存储源层**的总量。现在把镜头缩到主干第 24 层的一个查询。假设窗口和压缩记录都取满，按[第 6 章](./06_FlashMLA源码.md)的稀疏注意力输入计算。

| 读者要数的东西 | 计算 | 大小 |
| --- | --- | ---: |
| 近期窗口 | 128 × 528 B | 66 KiB |
| 选出的压缩记录 | 512 × 288 B | 144 KiB |
| 这一个查询的 KV 净载荷 | 66 + 144 | **210 KiB** |

[A][D] [输入格式](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L95-L120)和[两种缓存的调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L681-L729)决定这里的读数。没有把 Indexer 打分、索引列表、查询、输出和中间量算进去。多个查询可能复用缓存行，不连续访存也可能放大事务。显存控制器实际读了多少字节，需要计数器验证。

假设每张卡有 64 条请求，每条都验证 3 个草稿，此层有 256 个查询行。逐行相加得 `256 × 210 KiB = 52.5 MiB`。这是逻辑读取量。不能再把它乘以 64 个头，也不能直接把这个数当作全模型每步的 HBM 读量。

### 3.2 用 Roofline 选择下一项测量

算术强度 $I$ 表示每搬运一字节对应多少浮点运算。给定同一硬件、同一精度下的峰值算力 $P$ 和带宽 $B$，理想下界与转折点为

$$
t \ge \max\left(\frac{\mathrm{FLOPs}}{P},\frac{\mathrm{bytes}}{B}\right),
\qquad I_{\mathrm{ridge}}=\frac{P}{B}
$$

按[第 15 章](./15_性能分析与Benchmark.md)采用的 B200 参考预算，带宽 8 TB/s，BF16、FP8、FP4 稠密算力分别按 2,250、4,500、9,000 TFLOP/s 估算，对应 281.25、562.5、1,125 FLOP/B。应按**实际执行的乘法精度**选参照。KV 以 FP4 存储，取出后若还原成 BF16 做矩阵乘，就用 BF16 计算上限 [D]。

在前面的注意力例子里，每条有效记录被 64 个头用于一次 QK 和一次加权求和。暂只计这两次矩阵乘，约为 $4 \times 64 \times 512=131072$ FLOPs。

| 算例 | 简化强度 | 能提出的假设 |
| --- | ---: | --- |
| 单独读 528 B 记录 | 248.2 FLOP/B | 带宽值得先查 |
| 单独读 288 B 记录 | 455.1 FLOP/B | 还要看反量化和片上等待 |
| 上述 640 条混合记录 | 390.1 FLOP/B | 实际字节与缓存复用会改变判定 |
| FP8 方阵乘，边长 4,096 | 2,048 FLOP/B | 矩阵乘吞吐和 tile 利用率值得先查 |

方阵乘按两份 FP8 输入、一份 BF16 输出、无旧输出读取计算，$2N^3/(N^2+N^2+2N^2)=N/2$。上表用理想净载荷作初筛。DeepSelect 主要做比较和整数位操作，直接拿 BF16 Tensor Core 峰值来判定它的瓶颈没有解释力。应看每秒处理元素数、读带宽和候选数量。[第 10 章](./10_DeepSelect源码.md)给出了不同输入形状的分支。

## 4. 从事件回到芯片内部

### 4.1 先确认运行的是哪个核

同为 64 个头的解码，函数名和线程分工也可能不同。[DeepInfer 的选择条件](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L88-L100)决定是否构造融合参数。[后端入口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/attention_backend.py#L103-L139)先检查 `fused_norm_rope_cast_kwargs`，存在就进入融合路径，另一支才进入普通解码。

| 要分析的对象 | 代码位置 | 为什么要区分 |
| --- | --- | --- |
| A 的 L24，64 头稀疏层 | [融合入口](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp#L351-L359)和 [core_attn](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L164-L202) | 集成归一化、旋转位置编码和输出转换，目录名含 prefill 也有 Decode 特化 |
| 下面用于解释流水线的普通核 | [head64](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L48-L84) | 三个 Warpgroup，能清楚看到每一次等待与归还 |

[A] 首先在 trace 中确认后端、头数、精度、是否分片与图档，再查对应配置。如果只用普通核的名字过滤，抓不到 A 所走的融合核并不能证明它没运行注意力。

### 4.2 跟着一块 KV 找到等待的另一端

以普通 `head64` 为例。一个线程块（CTA）有 384 个线程，分成三个 128 线程的 Warpgroup（WG）。共享内存 SMEM 暂存输入和还原后的 tile，张量内存 TMEM 保存查询 Q、点积 P 和输出累加值 O。Q 反复使用，O 跨多块累加，而当前 KV 在用完以后可以让出空间。

```mermaid
%% arch: gpu-barriers
flowchart TB
    I["Warp 7 · 生成离散坐标"] --> T["Warp 5 · TMA 搬运原始记录"]
    T -->|"raw_ready"| U["WG2 · 解码到 BF16"]
    U -->|"dequant_ready"| M["Warp 4 · 发射 QK"]
    M -->|"qk_done"| S["WG0 · 更新 Softmax"]
    S -->|"so_ready"| O["Warp 4 · 加权累加到 O"]
    O -.->|"sv_done · 归还槽位"| U
```

沿流程读同一块的先后依赖。不同块可以同时在取数、解码和计算。图中五个角色共享一个 CTA 的资源，CUDA Stream 则负责设备任务的提交顺序。

| 等待点 | 真正要等的条件 | 如果这里反复停顿 |
| --- | --- | --- |
| [Warp 5](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L507-L535) | 坐标可用，原始缓冲可写 | 区分索引生成慢与上一块未释放 |
| [WG2](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L623-L655) | 新数据已到，上一代 SV 已读完 | 两个条件分别对应上游供给和下游背压 |
| [Warp 4](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L481-L503) | 第一次乘法等反量化，第二次等归一化权重 | 先判断慢的是哪个阶段 |
| [WG0](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L194-L223) | 索引有效性和点积结果都已可读 | 观察计算供给和索引准备的先后 |

同一个 `wait` 可能来自等待输入，也可能来自**上一代还没用完**。例如 WG2 的两条等待语句检查的是不同的代。

```cpp
plan.bar_raw_ready[rs.buf_idx].wait(rs.bar_phase);
plan.bar_sv_done[rs.buf_idx].wait(rs.bar_phase^1);
```

[RingState](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L153-L164) 分别维护两个数据槽和四个索引槽的循环下标与 phase。回绕时翻转 phase，复用同一地址也能区分两代数据。第 11 章的主机掩码同样要等最后的读者离开，只是同步范围已经从 CPU/GPU 缩小到 CTA。

### 4.3 容量为什么会限制并发

普通核一次处理 64 条记录。FP8 在 HBM 中每条 528 B，取到 SMEM 后可用 576 B 步长，给反量化时的访问留出错位。FP4 每条 288 B。两种输入都要还原到 BF16，计算区一块占 `64 × 512 × 2 = 64 KiB`。双缓冲占 128 KiB。输入缩小一半并不意味着片上工作区也缩小一半。

| 存储位置 | 用途 | 何时复用 |
| --- | --- | --- |
| SMEM 的 `u.qo` 与 `u.kv` | 初始化时暂存 Q，稳态存量化数据和解码后的 tile，收尾存输出 | 生命周期错开，用 union 复用 |
| TMEM 列 [0, 256) | FP32 的 O | 一轮累加完成后读取 |
| TMEM 列 [256, 384) | 双路打包的 Q | 由 UTCCP 从 SMEM 搬入，循环内重复使用 |
| TMEM 列 [400, 464) | 当前点积 P | Softmax 消费后可复用 |

[A] 对照 [SMEM 与 TMEM 布局](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L77-L168)及 [UTCCP 搬运](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L411-L471)。不要把 union 的所有成员相加估算单个 CTA 的占用。

[Blackwell 指南](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy) 给出计算能力 10.0 每 SM 最多 64 个 Warp 和 65,536 个 32 位寄存器，单 CTA 可使用的共享内存上限为 227 KiB [B]。若单个 CTA 的共享内存大于可用总量的一半，它就不能与第二个同样的 CTA 同驻。编译器还要考虑线程数、寄存器分配粒度和其他限制。

若最大可驻留块数为 $B_{\rm res}$，每块有 $W_{\rm CTA}$ 个 Warp，则理论占用率为

$$
\text{Occupancy}=\frac{B_{\rm res}\,W_{\rm CTA}}{W_{\max,\rm SM}}
$$

这里每块 12 个 Warp，若每 SM 只能驻留一个块，占用率就是 **18.75%**。`__launch_bounds__(threads, 1)` 的第二个参数告诉编译器期望**至少**容纳一块，实际能驻留几块还要看资源。理论占用率、采样时活跃 Warp 比例、算力利用率分别回答不同的问题。[CUDA 启动约束](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#launch-bounds) · [Occupancy 定义](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy)

## 5. 如何判断一种硬件优化值不值得做

### 5.1 内核融合后中间值去了哪里

减少发射次数和减少显存往返是两件事。看融合收益时，先列出取消了哪些中间张量，又新增了哪些工作区和同步点。

| 路径 | 节省的工作 | 仍然付出的代价 |
| --- | --- | --- |
| FlashMLA 融合注意力 | 归一化、RoPE、注意力和转换之间的若干独立发射 | 权重排列、更多片上状态和分支 |
| [Mega-mHC](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L79-L165) | 一次发射串起多段残差混合与归一化 | 拆分计算仍通过全局 workspace 和 `gmem_split_barriers` 交接 |
| [Mega-MoE](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L201-L246) | 合并分发、专家计算与回收的部分中间步骤 | 依赖合适的域内通信、对称缓冲和资源分配 |
| [DeepSelect Cluster](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh#L156-L200) | CTA 间传递局部候选，减少额外全局中转 | 簇调度和汇总开销，只有部分形状会选它 |

[B] [FlashMLA 的 B200、CUDA 13.3 公布值](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md#L43-L77)提供了很好的提醒。融合 Prefill、Decode 的峰值分别为 1,460 和 950 TFLOP/s，普通版本分别为 1,350 和 1,024 TFLOP/s。仅凭 Decode 的两个峰值，不能断言拆开执行更快。两条路径包含的工作不同，还需匹配形状和精度，把普通路径额外的前后处理纳入同一计时区间。

### 5.2 该增加并发，还是把资源留给一个 CTA

先看内核有没有足够的独立工作。普通 head64 将较多寄存器给 Softmax 和反量化，负责发射的组少用一些。`setmaxnreg` 在 CTA 内调整这些额度。每组 128 线程，下面列出三个实现的配置总和 [A][D]。

| 实现 | 每组每线程预算 | 合计 32 位寄存器 |
| --- | --- | ---: |
| [head64](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L167-L177) | 224 + 72 + 208 | 64,512 |
| [core_attn 单 CTA 宽 WG0](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L174-L182) | 256 + 56 + 72 + 128 | 65,536 |
| [Mega-mHC](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L69-L96) | 32 + 2×136 + 2×40 + 96 | 61,440 |

64,512 是 Mega-mHC 采用的检查阈值，也是这个 head64 配置的合计数。其他实现有自己的进入预算。调整一个组的寄存器数量，要同时检查借出方、编译器产物和实际吞吐。跨重配点提前计算的局部变量会延长活跃区间，可能引入 spill。

### 5.3 为什么缓存命中率提高了，延迟未必下降

`EVICT_LAST` 能提高复用数据的保留优先级，`EVICT_FIRST` 适合优先逐出流式数据。两者都是[缓存策略提示](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#cache-eviction-priority-hints)，硬件可能不采纳。[Mega-mHC 读取共享权重](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L205-L216)与[流式读写包装](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/ld_st.cuh#L250-L276)展示了两种选择。

假设方案一发出 100 个请求，命中 80 个。方案二发出 200 个请求，命中 170 个。命中率从 80% 变成 85%，未命中数却从 20 增至 30。比较总字节、请求数、未命中量与消费者的等待时间，才知道变化是否有用 [D]。

### 5.4 用同一个目标做一次对照

以“减少 Decode 中的 GPU 空闲”为例，先锁定输入轨迹和验收量，再改变一个因素。

1. 保留模型与算子版本、设备和驱动、EP 域划分、并发、上下文、草稿长度、实际接受数、图档和预热状态。确认比较的是同一条后端路径。
2. 用时间线确定上一轮采样结束、CPU 提交下一轮前向、设备开始前向三个时刻。如果后两者间隔长，检查流依赖和对端。若 CPU 到最后才提交，先看调度、内存分配和事件同步。
3. 只改 ZOS，记录有效输出吞吐、请求间隔分位数、设备空白与 CPU 后处理时长。若 CPU 时间不变而空白缩短，符合重叠带来的收益。若空白缩短而吞吐没变，检查验证行数和实际提交量。
4. 只有确认慢在内核内部，才用 Nsight Compute 检查读写、发射与停顿。最后在关闭重型采样的正常运行中重新测量端到端结果。

[引擎 Profiler](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/profile_server.py#L1-L11) 在当前进程采集 driver 卡，CP 跟随进程需要分别观测。[Nsight Compute 的回放](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#replay) 可能多次执行或改变原有并发关系。不要把采样运行的总墙钟当作服务吞吐。

## 6. 硬件专题索引与源码精读

下面按排障时的疑问保留 20 个硬件主题。若只想理解系统分工，可以直接转入[第 14 章](./14_分布式推理与通信.md)。要改 kernel 时，先找症状对应的行，再回到第二篇的完整实现。

### 6.1 计算供给不足时，查发射与同步

| 主题 | 需要核对的实现 |
| --- | --- |
| 01 · SM 架构 | [Hopper WGMMA](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/wgmma.cuh#L7-L23) 和 [Blackwell UMMA](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tcgen05.cuh#L12-L169) 的累加器位置、发射粒度与等待方式 |
| 02 · Warp 与 Cluster | 一个 Warp 有 32 个线程，连续四个 Warp 构成一个 Warpgroup。[2-CTA 协作](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L231-L265)与 [16-CTA 选择](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh#L55-L69)解决不同的工作划分 |
| 03 · 寄存器文件 | [重配前的变量寿命](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L93-L108)，以及第 5.2 节的进入预算 |
| 04 · 共享内存 | [SharedMemoryPlan](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L137-L167) 的地址复用与同步点 |
| 05 · HBM | [每条记录的真实字节](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L40-L62)和片上填充的区别 |
| 06 · L1 / L2 | [访问策略](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/ld_st.cuh#L250-L276)和 [SM 局部性探测](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_locality_domain.cuh#L8-L24) |

**读 PTX 时先问谁发射、结果放哪、谁确认完成。** Hopper 的 `wgmma` 由 Warpgroup 协作，累加器占寄存器，`wait_group` 控制未完成组数。Blackwell 的 `tcgen05.mma` 可由选出的线程发射，结果留在 TMEM，完成通知通过 `tcgen05.commit` 接到屏障。原生块缩放只适用于相应操作数布局和精度，和前文的 FP4 KV 先转 BF16 是两条路径。

下面保留 [DeepGEMM 的 2-CTA MXF4 封装片段](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tcgen05.cuh#L124-L169)。`p` 决定是否累加旧值，`tmem_sfa/b` 指向片上缩放信息。发射完成不能替代消费者等待。

```cpp
struct SM100_MMA_MXF4_2x1SM_SS {
    CUTLASS_DEVICE static void
    fma(uint64_t const& desc_a, uint64_t const& desc_b,
        uint32_t const& tmem_c, uint32_t const& scale_c,
        uint64_t const& desc, uint32_t const& tmem_sfa, uint32_t const& tmem_sfb) {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"                                       // p=0 从零开始，p=1 在原 TMEM 上累加
#if (__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)
            "tcgen05.mma.cta_group::2.kind::mxf4.block_scale.block32 "        // 2-CTA 协作 + MXFP4 + 硬件 block32 缩放
            "[%0], %1, %2, %3, [%5], [%6], p; \n\t"                           // [tmem_c], smem_A, smem_B, idesc, [SFA], [SFB]
#else
            "tcgen05.mma.cta_group::2.kind::mxf4.block_scale.scale_vec::2X "  // 旧版 CUDA 12.8 助记符兼容
            "[%0], %1, %2, %3, [%5], [%6], p; \n\t"
#endif
            "}\n"
            :: "r"(tmem_c), "l"(desc_a), "l"(desc_b),
               "r"(static_cast<uint32_t>(desc >> 32)), "r"(scale_c),
               "r"(tmem_sfa), "r"(tmem_sfb));
    }
};
```

### 6.2 访存停顿时，查地址与流水线

| 主题 | 需要核对的实现 |
| --- | --- |
| 07 · Tensor Core | [TMEM 列布局](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L77-L85)，Q、P、O 哪些跨块存活 |
| 08 · TMA | [多维搬运与 gather4](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tma.cuh#L80-L153)，目的地址和每组步长是否满足实现的对齐要求 |
| 09 · WGMMA / UMMA | [提交与围栏](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tcgen05.cuh#L171-L219)，区分内存顺序和完成通知 |
| 10 · Warp 专职化 | [普通核的三个 WG](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L404-L537)和[融合核的四个 WG](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L174-L202) |
| 11 · 软件流水线 | [双 raw 屏障](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.cuh#L1441-L1450)让下一块的地址和搬运准备不必都等当前块完整结束 |
| 12 · 占用率 | [DeepSelect 的配置](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L100-L123)按线程数与目标驻留块数权衡排序临时量 |
| 13 · 寄存器压力 | [FlashMLA 编译检查](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/setup.py#L153-L185)与 [DeepSelect 检查](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py#L158-L193)。区分寄存器溢出、栈使用和本地数组 |
| 14 · 合并访存 | [LDG / STG 向量类型](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/ld_st.cuh#L14-L100)，同时检查对齐、活动线程和请求实际覆盖的扇区 |
| 15 · Bank 冲突 | [反量化地址映射](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L28-L69)，从同一次访问的 lane 分组开始 |

**手算一个冲突。** 用 32 个、每个 4 B 的 bank 模型，字节地址 $a$ 的 bank 为 $\lfloor a/4\rfloor\bmod 32$。一行 128 B 切成 8 个 16 B 片段。若 8 个线程分别访问 8 行的第 0 段，每行都从 bank 0 开始。SW128 把逻辑片段 $c$ 改放到 $c\oplus(r\bmod 8)$。

| 访问的行 | 未重排时第 0 段的首 bank | SW128 后 |
| --- | --- | --- |
| 0、1、2、3 | 0、0、0、0 | 0、4、8、12 |
| 4、5、6、7 | 0、0、0、0 | 16、20、24、28 |

实际[反量化线程组](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L28-L44)是 **8 个 lane 处理同一条记录**。FP8 路径每个 lane 读 8 B，组内 64 B。576 B 的行步长让相邻行相差 16 个 bank。FP4 路径每个 lane 读 4 B，组内 32 B，288 B 的步长让相邻行相差 8 个 bank。步长必须结合访问宽度与线程映射一起理解。

下面是 [BF16 写回与 FP4 scale 选择](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L56-L109) 的关键算式。每两条 lane 取同一个缩放字节，`0x11` 使两个低字节选择同一来源。完整反量化与双路点积见[第 6 章](./06_FlashMLA源码.md)。

```cpp
const int row_in_atom = group_idx % 8;
// 将 16 B 列号与行号异或
dst_offset = group_idx / 8 * (8 * 128) + row_in_atom * 128 + (idx_in_group ^ row_in_atom) * 16;
// 例如 idx_in_group/2 == 2 -> selector = 0x22，把第 2 字节同时复制到输出低 16 位的 byte0 和 byte1
scale_prmt_sel11 = (uint32_t)(idx_in_group / 2) * 0x11;
    fp4x8_to_bf16x2x4(data, data_bf16);                                       // 8x e2m1 -> 4x bf16x2
    const uint32_t scale_word = *(const uint32_t*)(scales_row + scale_idx_base); // 编译期常量偏移 -> 留驻寄存器
    ku::nvbf16x2 scale = e4m3x2_to_bf16x2(__byte_perm(scale_word, 0, scale_prmt_sel11)); // PRMT 复制成 (s, s)
```

### 6.3 发射、同步或跨卡等待时，查哪些开关

| 主题 | 需要核对的实现 |
| --- | --- |
| 16 · 融合 | [Mega-MoE 的共享区复用](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L212-L246)以及跨卡同步 |
| 17 · 启动与 JIT | [DeepJIT](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/README.md#L370-L384) 缓存未命中时可导出 PTX 和 SASS，冷编译单独计时 |
| 18 · CUDA Graph | [目标采样回放事件](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/target_sampling_cuda_graph_runner.py#L114-L131)和[图内计时](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/graph_timer/graph_timer_cuda.cpp#L19-L85) |
| 19 · 流和事件 | [EventOverlap](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/utils/event.py#L8-L100) 的等待位置，提前等待会缩短可以并行的区间 |
| 20 · 多卡通信 | [NVLink 屏障](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/comm/barrier.cuh#L54-L94)与 [Engram GIN 请求聚合](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L92-L195)分别对应域内同步和网卡请求 |

**八个容易反向优化的地方**可以按错误类型排查。

| 改动 | 先验证什么 |
| --- | --- |
| ① 循环全部展开 | [融合核的注释](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L164-L169)记录特定 h128 q-norm 解码代码折叠后指令缓存命中率从 82.7% 到 89.6%。不同内核需重新测 |
| ② 提高目标驻留块数 | 每块能用的寄存器与共享内存是否迫使 tile 缩小或发生 spill |
| ③ 用只读加载访问刚写完的数据 | [Combine 的 PDL 消费点](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/combine/combine.cu#L86-L98)刻意避开 `__ldg` |
| ④ 提前计算角色索引 | 变量是否跨过寄存器重配点，检查编译器资源报告 |
| ⑤ 只按元素大小对齐 | [gather4 实现](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/config.h#L147-L156)要求目标地址与组步长满足 128 B 对齐 |
| ⑥ 打开 FTZ | [DeepSelect 编译选项](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py#L150-L164)要求保留次正规数，改后先做数值回归 |
| ⑦ 看见触发指令就假设已开启 PDL | [head64 发射点](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L728-L736)明确使用普通启动。还需检查后继核配置和实际重叠 |
| ⑧ 拆开多步类型转换 | [转换封装](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/helpers.h#L121-L180)把中间量限制在同一 asm 块，修改后对照临时寄存器和生成指令 |

**回到 A。** 如果时间线显示所有卡都在相同的计算阶段变慢，按本章的硬件路径深挖。如果有些卡很早就停在通信上，只有一张卡迟迟没到，先找那张卡的输入和负载。[第 14 章](./14_分布式推理与通信.md)把观察范围扩到整个通信组。[追踪 S13](#lab:tracer@S13) · [追踪 S14](#lab:tracer@S14)
