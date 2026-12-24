# 附录 E 系统设计与工程推演题库

前 18 题考查一条具体路径，后 6 题要求在互相牵制的约束下做决定。建议先写自己的结论和一个能推翻它的观测，再展开答案。带 [D] 的数字是演练输入或推算，书中的性能图有明确的工作负载，不能替代本地实测。

## 1. 选题与自评

```widget:ops-questions
```

每题可以按四项各记一分。说明对象与分母，给出可复算过程，指出一个失效条件，设计能区分两种解释的实验。算对数字只能证明其中一项。涉及生产安全或数据一致性的判断若漏掉必要前提，应先补齐再用于评审。

### Q1. 一个 128 位置的 KV 页浪费了多少字节

源层为 2、8、14、20，对应压缩率 2、2、2、1。每个条目包含 288 B 主 KV 与 68 B 索引键。按 1,152 B 对齐。先算有效载荷，再算物理步长。若同事用后者估算 3FS 实际发包量，会差在哪里？

<details>
<summary>核对逻辑量、对齐与实际传输</summary>

每位置平均 `1/2 + 1/2 + 1/2 + 1 = 2.5` 个条目，每条 356 B，合计 890 B。整页有效载荷为 `128 × 890 = 113,920 B`。向上对齐到 99 份 1,152 B，得到 **114,048 B**。尾部 128 B 占已分配步长约 0.112%。

1,048,576 个位置的逻辑净载荷为 890 MiB，8,192 页多出 1 MiB 对齐填充。物理页步长不含独立的 SWA 状态、编码冗余和重试。核对[第 12 章](./12_KVCache与存储系统.md)的页内偏移与[模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L22-L169)，再分别从存储客户端和网络统计取数。

</details>

### Q2. 推测宽度为 3，为什么 128、140 和 144 都能成立

窗口为 128，业务回退为 0，检查点支持最多 5 个草稿，当前只用 3 个，compact 保留 140。有人要求把 `KEEP_TOKENS` 的下限改成 138。依据是什么？若某个预填充块整段都在保留区外，还会留下输出行吗？

<details>
<summary>区分启动校验、解码容量和采样占位</summary>

[预填充校验](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L113-L120) 看窗口加业务回退，下限是 **128**。140 是[推荐设置](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L23-L28)。[运行时回退](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L232-L235) 在启用推测时用[模型宽度上限](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_config_loader.py#L8-L16)，[推理环](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L90-L109) 需要 `128 + max(0, 3 × 5 + 1) = 144`。拿当前 3 代替上限 5，再把解码预算加到预填充下限上，两处都错了。

设原始查询长 $s_q$、键长 $s_k$，切掉 $c$ 行后 $s_k-(s_q-c)=q_{\rm start}+c$。因此下游能还原原绝对位置。[采样准备](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/prepare_sample.cpp#L175-L187) 将 $c$ 限制到至多 $s_q-1$，即使整块被裁也保留一行供索引寻址。非最终块的采样结果会丢弃。用[附录 C](./附录C_DeepInfer配置与运行时行为.md)把业务回退改成 13，再确认保留 140 为什么失败。

</details>

### Q3. 每 token 查表 12,672 B，会全部经过网络吗

两个 Engram 模块分别有 384,006,168 和 384,016,682 行，行宽 256，每 32 个 FP8 元素共享一个字节的缩放。每层查 3 阶、每阶 8 头。计算完整表、局部表、每 token 逻辑读取量。

<details>
<summary>按查表、分片和缩放三种对象计算</summary>

共 48 路。表参数为 `768,022,850 × 256 = 196,613,849,600`。两模块投影与归一化等另有 `2 × (157,286,400 + 40,960) = 314,654,720` 个参数，不能按表行大小一起计入。FP8 表约 183.11 GiB，缩放约 5.72 GiB。

每次查表逻辑上读 `256 + 8 = 264 B`，合计 `48 × 264 = 12,672 B`。重复行、本地命中和缩放放置会改变跨机流量。设备驻留也可以按 ENP 分片。ENP8 时 Ascend 两者净载荷约 23.60 GiB/卡，另有接收区和初始化开销。对照[第 4 章](./04_Engram与mHC.md)、[本地分片](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram_parameters.py#L19-L35)和[Ascend 分配接口](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/buffers/engram.py#L97-L136)。

</details>

### Q4. mHC 理论流量减半，为什么有些边界仍要拆开

令残差流数 $n=4$，隐藏维度 $d=5120$，激活按 BF16 计算。比较两种激活读写量。遇到 Engram 干预时能否强行融合？

<details>
<summary>先算理论下界，再核对实际调用</summary>

按[技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=12)和[第 04B 章](./04B_mHC与Mega-mHC.md)的边界，传统路径包含 post、系数计算、pre 和归一化，计 $(4n+4)d=20d$。单遍路径保留残差的一次读写和两份宽度为 $d$ 的向量，计 $(2n+2)d=10d$。换算分别为 200 KiB 与 100 KiB。这里只计指定激活，不能推出整层时间减半。

[融合条件](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L171-L210) 检查干预、延后数据和形状。L1、L14 的相关边界需要在 post 与 pre 之间插入 Engram 回调。第一层刚展开也缺少上一子层的延后数据。记录哪一次调用带回调，比只统计层号可靠。

</details>

### Q5. 验证五个草稿一定比三个快吗

词表大小 129,280，Markov 低秩维度 256。先算相对稠密矩阵的压缩比，再比较两个教学测点。固定 3 个草稿时平均提交 2.8 个 token，整步 10 ms。改为 5 个后提交 3.0 个，整步 12 ms。其余条件相同。

<details>
<summary>用有效产出除以总时间</summary>

稠密参数 $V^2$，两矩阵低秩参数 $2Vr=66,191,360$，比例 $V/(2r)=252.5$。这是参数压缩倍数。两种验证方案分别为每用户 **280 与 250 tok/s**。后者若要胜出，12 ms 至少要超过 3.36 个平均有效输出。

若 $\alpha_j$ 为前面都通过时第 $j$ 个草稿的条件接受率，在无提前停止的模型里 $\tau(K)=1+\sum_{i=1}^K\prod_{j=1}^i\alpha_j$。加速比为 $\tau(K)T_{\rm AR}/T_{\rm step}(K)$，分母包括草稿、验证和未被重叠隐藏的其他开销。低并发时即便验证便宜，额外草稿也可能得不偿失。

[动态选择](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L137-L220) 依赖批次和成本估计。它可能改变验证路径，不能保证跨批自由采样复现。按[官方说明](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L24-L28)另设批不变、关闭变长、固定序列种子。诊断时先复核[第 15B 章](./15B_基准测试与复现.md)的提交分母。

</details>

### Q6. 为什么普通启动的 FlashMLA 主核仍会触发后继

解释 head64 的 576 B 与 288 B 行距，画出 TMEM 中 O、Q、P 的区间。有人看到一句“不要使用 PDL”的注释，就断定整个路径没有程序化依赖，怎样核实？

<details>
<summary>分别检查主核启动、触发和后继读取</summary>

[布局定义](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L52-L85) 中 FP8 缓存一行为 `512 + 16 = 528 B`，共享内存补 48 B 至 576。FP4 为 `256 + 32 = 288 B`。余数 64 与 32 对应特定反量化加载的 bank 排布。四行合并后分别为 2,304 与 1,152 B，均满足 128 B 对齐。更换访问分组后需重新验证冲突。

按 $D_Q=512$ 和 512 列分配，这三段用半开区间表示为 `O [0,256)`、`Q [256,384)` 与 `P [400,464)`。未列入的列不能擅自视为其他模块可复用的空间。

[主核启动](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L728-L736) 使用常规发射，注释提到潜在编译器问题。[最后一个 batch](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L309-L316) 仍会触发后继。[Combine 启动](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/combine/combine.cu#L211-L229) 设置相应属性，[读累加结果前](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/combine/combine.cu#L84-L101) 先同步并对该数据使用普通加载。只读参数仍可看到 `__ldg`。未公开的具体编译器故障不作定论 [U]。详见[第 6 章](./06_FlashMLA源码.md)。

</details>

### Q7. Mega-MoE 的同一块共享内存何时能重用

缩放因子如何排布，后级矩阵乘如何知道输入已经可读，`offsetof(SharedStorage, reduction)` 又保护了什么？举一个只有内存边界却仍然会错的例子。

<details>
<summary>分开说明地址映射、依赖和最后一次读取</summary>

[每 128 行的映射](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L144-L157) 把组内位置 $i$ 映射到 $4(i\bmod32)+\lfloor i/32\rfloor$。例如 1 映到 4，32 映到 1。随后 [UTCCP](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L987-L1001) 按这种布局把缩放因子送入 TMEM。

第一段产生的列块经激活后成为下一段归约所需的输入。[生产者置位](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L1297-L1306)，[消费者](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L810-L832) 按环槽和轮次等待相应块。不要把另一轮的就绪位当成本轮信号。

[结构体边界](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L196-L232) 限定可以另作他用的前缀，保护后面的持久状态。若上一位消费者仍在读前缀，写入即使没越界也可能覆盖数据。验收要同时证明空间和时序安全。[第 7 章](./07_DeepGEMM源码.md)

</details>

### Q8. 一个 token 是发送 5,376 B 还是占用 5,408 B

取 FP8 hidden 5120、缩放 160 B、Top-6、带来源元数据。各字段按 32 B、整体数据按 64 B 对齐。若目标专家分布在两台远端机器的四张卡上，能否直接乘四？

<details>
<summary>区分通信数据、屏障槽与接收节点</summary>

[TokenLayout](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/layout/ep/token.cuh#L17-L41) 的元数据为 `6 × (4 + 4) + (1 + 6) × 4 = 76 B`，补到 96 B。`5120 + 160 + 96 = 5376 B` 已是 64 的倍数。带屏障的槽再加 32 B 得 5,408 B。两种大小取决于模板参数。物理链路还会有协议开销。

在[混合转发](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L430-L515)的简化模型中，一台目标机器先收一份再在机内转发，四个目标 rank 分居两机只需两份跨机数据。若全部分居不同机器则没有这部分去重收益。核对目标节点分布与实际拓扑。[版本说明](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/README.md#L17-L27) 确认 V2.5 已移除 V1 和 NVSHMEM 依赖，不能用旧部署说明排查新栈。见[第 8 章](./08_DeepEP源码.md)。

</details>

### Q9. 四个比较结果能否装进一个十六进制数

按低字节到高字节，四个比较结果依次为命中、未命中、命中、命中。解释有符号点积、浮点计数、桶 256 和打散访问分别解决了什么问题。

<details>
<summary>核对位序，并区分四个机制</summary>

[比较后的点积](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L1412-L1436) 中命中字节 `0xFF` 按有符号数解释为 −1。常量 `0xF8FCFEFF` 从低到高依次为 −1、−2、−4、−8。结果是 `1 + 0 + 4 + 8 = 13`，即十六进制 D。再用原值乘 16 加新值拼入下一组。若只有最低位命中应得到 1，借此查位序。

[编译选项](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py#L154-L161) 保留非规格化数，以便走浮点加法模拟计数。[桶 256](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L938-L950) 放置不属于当前细化范围的项，避免污染 0 到 255 的有效桶。[仿射访问](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L450-L475) 用与长度互质的乘子重排遍历，减轻输入顺序造成的采样偏斜。它本身不能代替最终精确选择的验证。见[第 10 章](./10_DeepSelect源码.md)。

</details>

### Q10. 为什么主图能回放，采样图或草稿图却没有出现

给出主图关闭、非 driver、nextn 为 0 三个反例。解释为什么共享显存池后仍要等 `replay_done`，并区分两种 0 号占位。

<details>
<summary>逐项检查条件与对象寿命</summary>

[三层条件](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L74-L99) 要求主图可用。PROMPT 或全局 eager 不走主图。目标采样图还要求 driver 且没有局部禁用，草稿图要求 nextn 大于 0 且没有局部禁用。主图与采样图按查询行选档，草稿图按请求数。三个条件不能看成互不相关的三个开关。

[捕获过程](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L536-L598) 允许共享池和捕获流。静态输出、下一段还要读的输入和其他同时活跃的缓冲仍需保留，实际高水位需实测。[目标图回放](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/target_sampling_cuda_graph_runner.py#L96-L132) 后在图外记录事件，CPU 复用主机位图前才知道上一位设备读者已完成。

[占位请求](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L397-L411) 的 KV 块表使用保留块 0。另一个 `mtp_info_write_slot=0` 由[MTP 存储核](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/store_mtp_info.py#L42-L54)跳过写入。二者属于不同的池，不能据此推断所有注意力核都跳过对 0 号块的读取。见[第 11 章](./11_DeepInfer推理引擎.md)。

</details>

### Q11. 估算均匀路由下 EP64 相对 TP64 的发送量和 3FS 节点配比

对比相同全局批量下的两种通信方式，验算 `EP64/TP64` 通信比。再基于官方存储机 `20 × 30.73 TB = 614.6 TB raw`、4+2 与 10+2 两种 EC 配置、水位 `0.9` 与单卡 `14.4 TB` 逻辑配额推导 `GPU : 存储机` 配比。

<details>
<summary>核对理想模型和容量边界</summary>

- 对照[第 14 章](./14_分布式推理与通信.md) 第 4 节 · [12B 3FS 容量换算](./12B_3FS分布式存储系统.md) 第 9.2 节 `[A][B][D]`。
- 先固定分母，再分别推演。
  1. **EP / TP 通信比。** 固定全局批 $T$，忽略元数据和去重，按每个远端专家指派各发一份 FP8 输入、返回一份 BF16 结果。令远端比例为 $f$，对所有 rank 取平均。见[第 14 章](./14_分布式推理与通信.md)第 4 节。
     $$\frac{\overline{S}_{\rm EP}}{S_{\rm TP}}=\frac{2.25f}{p-1},\qquad E[f]=\frac{p-1}{p}$$
     只有假设路由独立均匀时，期望比值才是 $2.25/p$。EP64 的期望为 **3.52%**，全部远端时为 **3.57%**。这个模型不能预测热点 rank 的流量或实测加速比 `[D]`。
  2. **按编码方式分别计算 3FS 容量。** 固定原始容量和水位，参照 [12B](./12B_3FS分布式存储系统.md) 第 9 节。
     - 4+2 的理想空间倍率为 1.5。逻辑容量 `614.6 × 0.9 ÷ 1.5 = 368.76 TB`，约合 25.61 张卡的容量。
     - 10+2 的理想空间倍率为 1.2。逻辑容量 `614.6 × 0.9 ÷ 1.2 = 460.95 TB`，约合 32.01 张卡的容量。
     - 3FS 论文第 6.2 节给 V4.1-Flash 列出 4+2，DeepInfer 问答以 10+2 描述存储集群。以上只按容量换算，未扣元数据和故障恢复余量 [B][D]。

**再试一步。** 若每个对象的分片必须跨故障域，25.61 也不能解释为一台机器单独服务 25 张卡。请列出集群级别必须满足的放置要求，并说明最慢 rank 为何可能偏离平均值。

</details>


### Q12. 按 200 tok/s 选批量，估算 P 与 D 的设备组

按[第 15B 章的公开图读数](./15B_基准测试与复现.md)，每用户至少 200 tok/s 时各平台选哪个并发？若输入输出比 10∶1、按 token 加权的命中率 50%、目标输出 100,000 tok/s、两池负载上限均为 80%，P 取 32K 档，分别要多少组？理论 Roofline 能否解释所有差异？

<details>
<summary>展开推导与验收条件</summary>

- 先筛单用户速度。SM100 在每卡 64 条时约 282 tok/s/user，单卡 18,003 tok/s。950DT 选每卡 32 条，约 213 tok/s/user，单卡 6,795 tok/s。两者按达标候选比约 2.65 倍。
- 每秒需处理 500,000 个新位置。SM100 连续比例约 1.02∶1，按 `ceil(500000 / (87851 × 0.8 × 4))` 取 2 组 P，共 8 卡。950DT 连续比例约 1.07∶1，按 `ceil(500000 / (31726 × 0.8 × 8))` 取 3 组 P，共 24 卡。D 均需一组 64 卡。
- 在恰好 200 tok/s 的假设下，平均生成并发约 `100000 / 200 = 500` 条，每卡约 7.81 条，低于最小测点 8。组数估值需要低并发回放验证。另查 P 步时、真实命中与失败率。
- 参考 FP8 交点分别为 `4500 / 8 = 562.5` 与 `865 / 4 = 216.25` FLOP/B。它们依赖所选精度和带宽。只拿理想流量除以整步时间，无法判定实际计算管线或 HBM 是否饱和。按[第 15 章](./15_性能分析与Benchmark.md)第 6 节设计对照，再用[第 15C 章](./15C_容量规划与部署优化.md)的条件验收。

**再试一步。** 如果负载未填到已测并发，先按真实到达回放，再决定是否能使用这个工作点。更改假设接受率时按[绘图公式](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/sweep/plot_pareto.py#L58-L125)重新计算两根轴。

</details>


### Q13. 一张方图和三个草稿，应该预留多少空间

一张 1344 × 1344 图片，patch 为 14，每轴下采样 3 倍，最多 1,024 个位置。估计最终位置数和裸 RGB 容量。若词表为 129,280，验证三个草稿要多少位图空间？

<details>
<summary>查看几何与内存的两种分母</summary>

合并后 32 × 32 个内容位置还需 32 个换行和两个边界，合计 1,058，超过预算。方图取 31 × 31，画布 1302 × 1302，共 994 个位置。铺满画布时 RGB 约 4.85 MiB。8 GiB 池若只放这种图，按 64 字节对齐，字节容量上界为 1,689 张。实际还有其他张量、元数据、并发搬运和碎片。见[第 18B 章](./18B_多模态推理与视觉服务.md)。

每行位图需要 `129280 / 32 × 4 = 16,160 B`，是等宽 FP32 logits 的 3.125%。三个草稿最多占四行，即 64,640 B。若第二个草稿违反语法，只启用前两行，已分配容量不变。见[第 18C 章](./18C_结构化输出与约束解码.md)。

**再试一步。** 沿[图像布局](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/ve/processor/image_processor.py#L156-L189)把输入改为 3024 × 588，得到 1,024 个位置。旋转后变为 940。能解释换行数为什么会影响预算才算答完整。

</details>


### Q14. 设备端有旧位图，为什么不会污染新请求

上一轮第 2 行有约束，新一轮这一行无约束。清零每个词表字会不会更安全？如果设备还在读，什么时候可以重写？

<details>
<summary>查看两端共同的语义和各自的实现</summary>

[缓冲区](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/structure_output/mask.py#L46-L71) 等待上次读取结束，清除行控制，仅重填活跃行。设备跳过关闭的行，因此旧字可以保留。把整行位图清零却继续启用，反而表示所有候选都被禁用。

[CUDA](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/structure_output.py#L32-L43) 只写被禁止的有效列。[Ascend](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/structure_output.py#L37-L78) 通过分块流水和向量选择回写结果。两端都要先看行开关，性能另测。跨平台通信见[第 14 章](./14_分布式推理与通信.md)，掩码和采样见[第 18C 章](./18C_结构化输出与约束解码.md)。

**再试一步。** 构造先启用后停用的同一行，故意保留上一轮位图。只更改行开关，验证非活动行的原始分数未受影响。

</details>


### Q15. Engram 去掉一个矩状态，单卡就能省 732 GiB 吗

假设两张表共有 196,613,849,600 个元素，FP32 状态平均切成 64 份。比较同精度单动量和双矩状态，并估算改为 BF16 动量的影响。

<details>
<summary>查看常驻容量与临时工作区</summary>

一份稠密 FP32 状态合计约 732.44 GiB，64 等份每份约 11.44 GiB。两份 FP32 改为一份 FP32 节省 50%，改为一份 BF16 节省 75%。[动量入口](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py#L13-L67) 还会产生 FP32 临时输入。要判断峰值，继续查更新分块与张量寿命。见[第 19 章](./19_训练架构与异步后训练基础设施.md)。

**再试一步。** 把完整单次调用改成逐分片调用，记录更新区间的峰值，不能拿 75% 的常驻状态降幅当作整卡峰值降幅。

</details>


### Q16. 八个逻辑阶段，七条微批能启动吗

DualPipeV 用四个 rank 执行八个阶段。R3 的两个模块怎样交接？共享参数的两份梯度分别是 2 和 3，应该合并成多少？

<details>
<summary>查看调度限制与梯度汇合</summary>

[step](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/dualpipev.py#L316-L345) 要求微批数至少为 rank 数的两倍，即 8。R3 的 S3 输出在本地交给 S4，反向显式把输入梯度交还。若两份贡献来自同一损失的两个消费者，已经使用同一分母，owner 收到的是 5。数据副本的平均与这次合并是两件事。参见[第 19B 章](./19B_分布式训练基础设施.md) 的十微批回放。

**再试一步。** 现在故意把第二条微批的激活写入第一条的缓冲。用 [CPU 实验](https://github.com/yuancaoyaoHW/deepseek-v41-flash-book/blob/main/scripts/training_lab.py) 对照中心差分，说明为何 loss 正常仍会漏掉梯度。

</details>


### Q17. 训练 effort 每升一档，系数乘多少

取教学档位 25、50、75、100，令 λ 为 1。比较两档相差 25 时的扣分系数。为什么同一道题的高低档回答不直接比奖励？

<details>
<summary>查看式 8–10 的变量含义</summary>

[技术报告第 29 页](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=29) 使用训练档位的平均间距，本例为 25。因此比例为 `exp(−25/25) ≈ 0.368`。从 1 到 100 是部署控制范围，不能据此把间距写成 99。不同 effort 的代价函数不同，奖励在同一题、同一 effort 内去均值。只在未封顶且存在内部最优点等假设下，指数边际收益模型才导出近似线性长度关系。参见[第 19C 章](./19C_Agent强化学习与DSec.md)。

**再试一步。** 若两条回答都已到扣分上限，长度不同也可能得到相同的长度代价。再检查其它奖励项，不能从优势相同推出两条轨迹一样长。

</details>


### Q18. 一条轨迹跨两版模型，怎样判断分数变化

A 完成 3 条，B 完成 1 条，两题各采 4 条。下一题要 4 条。可以补发吗？A4 恢复后某一位置的生成记录、同状态重放、同版重算、当前版重算分别是 −0.80、−0.79、−0.74、−0.60。如何拆分 0.20？

<details>
<summary>查看调度与数值验收的两组对照</summary>

若任务上限允许，跨组的四个完成名额足够派发下一题，A 与 B 的优势组仍各自未齐。恢复时按段保留逻辑专家路由。多教师 OPD 还要区分学生版本、教师和配方身份。参见[第 19D 章](./19D_异步后训练与多教师OPD.md)。

固定目标、计分口径与路由，三个相邻差分别为 0.01、0.05、0.14。同状态两端的比较只占第一项。若历史缓存拿不到，同状态项就还没有单独测出。[官方测试](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/tests/models/test_batch_invariant.py#L87-L105) 检查推理批不变性，无法代替[第 19E 章](./19E_训推一致性与数值验收.md) 的跨端对照。

**再试一步。** 用 [比较器](https://github.com/yuancaoyaoHW/deepseek-v41-flash-book/blob/main/scripts/compare_trajectory.py) 将 M 的目标 ID 改错一次。此时应拒绝比较。调大浮点阈值不能修复身份错位。

</details>

## 2. 六场系统设计评审

下面不规定唯一实现。每题先画资源边界和正常路径，再把一个依赖拿掉，说明谁会等待、谁仍然可以继续、谁负责恢复。评审意见必须包含观察方法和一个明确的停止条件。

### Q19. 给长短请求共用的 Prefill 池做准入设计

新请求每秒带来 40 万个未命中位置。当前池每秒最多处理 60 万个位置。每隔一段时间有 8 条长请求同时进入，每条再带来 8 万个新位置。如何避免短请求被饿死？加一个并发上限够吗？

<details>
<summary>评审要点 · 先算积压，再安排服务</summary>

**量级。** 批量突发额外带来 64 万个位置。若平均服务能力与背景到达不变，净排空能力只有 20 万个位置/秒，清完至少需要约 3.2 秒。这一理想估算尚未扣除长上下文改变单位置成本的影响。若突发间隔短于排空时间，调度策略不能凭空弥补容量缺口。

**设计。** 先按已命中后的工作量分桶，短任务留最小服务预算，长任务分块推进并设置随等待时间提高的优先级。入队前分别检查状态槽、KV 页、并行组与视觉输入。兼顾正在解码的用户，限定单轮 Prefill 打断时长。

**反例与停止。** 比较同一到达序列下短请求 P99、长请求完成率和 Decode 间隔。若短请求变快来自长请求大量拒绝，不能放行。见[第 11 章](./11_DeepInfer推理引擎.md)、[附录 D](./附录D_AI_Infra故障诊断手册.md)的 D02、D03。

</details>

### Q20. 命中缓存后只剩三片当前版本，如何恢复

采用 4+2 的教学场景，三个当前片已通过校验，第四片版本落后，第五片超时，第六片仍在读。提出延迟和一致性兼顾的处理方案。若全池有 100 个请求同时退回重算，需要多少额外 Prefill 工作？

<details>
<summary>评审要点 · 同版本的不同分片才算数</summary>

**决策。** 先固定对象与版本，确认分片编号不同。旧片不能补入。第六片若及时返回并验证通过，可凑齐四片恢复。超过截止时间仍不够时，按上层契约失败或从可验证的输入重算。不要把上次请求的局部窗口拼到另一版全局 KV 上。

**容量。** 假设每个请求失去 120K 历史且只能全部重算，额外工作为 `100 × 122,880 = 12,288,000` 个位置。若净剩余能力为每秒 40 万个位置，仅这部分就需要约 30.72 秒。部分连续前缀仍可用时，按实际丢失位置重新估算。

**反例与停止。** 限制并发重试和重算，监控队列与恢复带宽。出现跨版本拼接立即停止该复用途径。验证修复片重新可读，且旧片不会提前服务。见[第 12B 章](./12B_3FS分布式存储系统.md)。

</details>

### Q21. 为多租户结构化输出设计隔离

某租户每分钟提交 600 个不同 Schema。一个 worker 平均每秒完成 2 个冷编译，共有 4 个 worker。若所有 Schema 都未命中缓存，20 秒的请求超时能否保证稳态？

<details>
<summary>评审要点 · 区分排队、编译、缓存与设备端状态</summary>

**量级。** 到达率约 10 个/秒，理想能力 8 个/秒。若没有准入、取消或命中，未完成工作每分钟净增约 120 个。仅依据请求超时不能推导编译任务的释放率。

**设计。** 记录租户、归一化后 Schema 身份、词表和版本。对等价编译任务合并等待，设置有限的排队和缓存预算，把编译结果与每请求的 matcher 分离。按租户限制在途数，并为已命中和普通请求保留处理能力。

**反例与停止。** 用一个超时后仍在运行的任务验证实际资源回收，再做取消与重放测试。若不相关租户也持续超时，隔离未达标。对声明必须约束的请求，不能静默放弃校验。见[第 18C 章](./18C_结构化输出与约束解码.md)。

</details>

### Q22. 一次跨机通信优化，省下流量却拉长尾延迟

同一批请求的跨机字节少了 35%，但最慢一步从 12 ms 变为 16 ms。设计一组实验区分机内转发、专家热点和拓扑争用。

<details>
<summary>评审要点 · 让三种解释产生不同预测</summary>

**记录。** 固定模型、真实路由、批量与 rank 位置。逐卡记录前一层结束、通信入场、远端字节、节点内转发、实际专家行数与合并完成。按同一轮匹配数据。

**三次对照。** 第一轮保留专家归属，只切换可支持的通信实现，看代理卡转发是否集中。第二轮保持消息规模，对照均匀与偏斜路由，量化最慢专家的排队。第三轮固定输入与实现，只换等规模通信域或隔离共用链路，查看尾部是否跟随物理路径。

**反例与停止。** 减少网络字节不保证最慢路径缩短。若节约的带宽无法转成同负载下的尾延迟或容量收益，保留原路径。合成均衡只用于定位，不参与质量对比。见[第 8 章](./08_DeepEP源码.md)、[第 14 章](./14_分布式推理与通信.md)。

</details>

### Q23. 在途样本跨检查点，恰好又要切教师

A4 的第一个工具调用已产生结果，worker 尚未确认。学生从 v40 切到 v41，配方要求换教师并把上限从 8 降到 4。目前有 6 条在途。现场如何保证一次交付和可复核的训练信号？

<details>
<summary>评审要点 · 分开管理三种版本和两种寿命</summary>

**状态。** 保存样本与调用 ID、已提交动作、环境结果游标、缓存覆盖的输入区间、待消费 token、每段学生版本和每层逻辑专家。训练档案还要保存配方、教师、计分定义与损失掩码。跨版本的生成状态和训练留档有不同的最后读者。

**策略。** 一种可验证的方案是旧任务按原配方排空，只给新样本分配新教师。先暂停补发，低于 4 后还要确认下一组能整体放入。工具结果已存在时按 ID 取回并去重。新版本续写后按绝对位置拼回历史路由。

**反例与停止。** 模拟重复完成消息和后一段先返回。检查组内优势仍按同题同 effort 计算，只有一个工具副作用，版本范围无重叠缺口。身份丢失时隔离样本。见[训练任务](./19C_Agent强化学习与DSec.md)、[异步后训练](./19D_异步后训练与多教师OPD.md)与[数值验收](./19E_训推一致性与数值验收.md)。这是一种设计方案 [D]，内部教师切换协议未公开 [U]。

</details>

### Q24. 候选更快、总体多过四题，能从 5% 扩到 25% 吗

使用[附录 B](./附录B_模型能力与评测条件.md)的 200 个任务，要求配对区间下界至少为 −1 个百分点、每达标任务卡秒不得上升。峰值 1,000 请求/秒，旧版经过验证的能力为 960 请求/秒。请给出发布决定和恢复计划。

<details>
<summary>评审要点 · 同时检查正确性、成本与接回能力</summary>

**结论。** 暂停扩流。近似下界 −1.92 个百分点，成本从 10 到 11 卡秒，两个条件都未达成。长工具组少过 4 道，应保留 5 个退化样本查因。

**退路。** 当前旧版约承担每秒 950 个请求，只剩 10 的余量，候选失败需要接回 50，缺口为 40。扩到 25% 后，旧版空出的容量仍不足以承担全部峰值。先恢复旧版资源或落实可验证的降级方案。

**复核。** 固定故障集合确认修复，再用未参与调优的任务验收。执行[附录 F](./附录F_生产部署验收与回退.md)的会话排空、工具去重、版本隔离和回切验证。单次探针恢复不能代替完整业务桶验证。

</details>
