# 附录 A AI Infra 工程实战手册，六条学习路线与能力验收

如果接班时只剩十分钟，先写下正在影响谁、从何时开始、上一份正常记录在哪里。若今天的任务是学习系统，则选下面一条路线，从一个失败样本出发，交付一份同事能够独立复查的记录。

## 1. 根据手里的问题找入口

| 当前要做的事 | 直接打开 | 最终应能交付 |
| --- | --- | --- |
| 确认换引擎后质量有没有退步 | [附录 B · 模型评测](./附录B_模型能力与评测条件.md) | 同题配对结果、差异区间、未通过的任务 |
| 查一个开关为什么没生效 | [附录 C · 运行时配置](./附录C_DeepInfer配置与运行时行为.md) · [Lab 4](#lab:envptx) | 请求值、实际值、源码分支和观察结果 |
| 处理线上异常 | [附录 D · 故障诊断](./附录D_AI_Infra故障诊断手册.md) | 第一处分歧、能排除另一种解释的对照 |
| 准备技术评审 | [附录 E · 工程推演与系统设计](./附录E_系统设计与工程推演题库.md) | 写清单位、假设、反例和验收方法的答案 |
| 决定是否扩流、停止或回退 | [附录 F · 生产部署](./附录F_生产部署验收与回退.md) | 分阶段证据、明确的停止条件和恢复记录 |

### 1.1 一次练习如何算完成

同一份结果要让另一位工程师回答三个问题。**能否重放，能否反驳，能否说明哪里还没测。** 读过代码、能说出函数名，只完成了找入口这一步。

每条路线先用 7 天完成一轮小实验。接下来到第 30 天逐步加入并发、异常与恢复。这个节奏供自学安排，可按已有经验跳过。每条路线可勾选 7 个单日任务和 3 个后续里程碑，进度仅保存在当前浏览器。没有设备时，能先完成源码推演与 CPU 反例，涉及硬件的验收明确留空。

```widget:ops-progress
```

```mermaid
%% arch: appendix-roadmap
flowchart TB
    A["服务请求 A 或训练轨迹 A4"] --> B["推理引擎与调度 · 标出排队与执行"]
    A --> C["算子与编译器 · 核对访存和依赖"]
    A --> D["分布式通信 · 找到最后入场的卡"]
    A --> E["存储系统 · 验证分片和恢复"]
    A --> F["训练与后训练 · 追踪梯度和版本"]
    A --> G["性能与数值验收 · 配对比较"]
    B --> H["第 30 天 · 交付可复查的实验记录"]
    C --> H
    D --> H
    E --> H
    F --> H
    G --> H
```

### 1.2 先选一个共享样本

- **服务请求 A** 见[第 00B 章](./00B_全栈因果地图与单请求解剖标本.md)。固定历史 122,880 个位置，横图占 1,024 个位置，本轮文本含模板共 7,168 个位置。保留已有的缓存身份、输入位置和输出规则。它适合研究哪些状态真的跨过了进程、机架和设备。
- **训练轨迹 A4** 见[第 19D 章](./19D_异步后训练与多教师OPD.md)。前三个动作位置来自 v40，后三个来自 v41。按 v42 做一次训练侧对照。它适合研究哪些状态不能在更新时丢掉。
- **离线算例** 在本书仓库的 [scripts 目录](https://github.com/yuancaoyaoHW/deepseek-v41-flash-book/tree/main/scripts)。本附录的命令以该仓库为工作目录。`/path/to/repos` 指含固定提交的上游仓库父目录。无需权重的检查不能给出整机吞吐或模型质量结论。

## 2. 推理引擎与调度，解释一次排队

一条短请求排在长上下文请求之后。它慢在准入、预填充还是首段已经算完却没返回？先从[第 11 章](./11_DeepInfer推理引擎.md)和[第 12 章](./12_KVCache与存储系统.md)找时间边界。

- [ ] **第 1 天**　画 A 从请求入队到首个有效输出的时序图，标出客户端和设备两种时钟，不能直接相减。
- [ ] **第 2 天**　从 [LLMEngine](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L889-L1005) 找到一次调度与一次执行，列明这一步谁能修改队列。
- [ ] **第 3 天**　在[集体投票](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L339-L366)中代入第 70、100 个解码步，分别演算仅一个 rank 有新请求和全员有新请求。
- [ ] **第 4 天**　把 126 个已确认位置与 4 个预留位置放入 128 大小的页。画出第二页已申请、输出尚未提交的瞬间。
- [ ] **第 5 天**　两条请求分别验证 3、1 个草稿，画出 6 个主图查询行与 2 个草稿请求之间的映射。
- [ ] **第 6 天**　在[语法位图例子](./18C_结构化输出与约束解码.md)中让第二个草稿失败。解释哪些行开启，设备读完前谁持有缓冲。
- [ ] **第 7 天**　交一份慢请求记录，分别给出排队、执行、首个事件的时间和仍缺的观测。用附录 E 的 Q2、Q10 互审。
- [ ] **第 8–14 天**　复盘[视觉请求](./18B_多模态推理与视觉服务.md)取消和迟到结果。提交一个“正常、失败、取消”三列的句柄归属表，指出延迟释放事件。
- [ ] **第 15–21 天**　对同一批请求只换 ZOS 设置。分开记录 CPU 准备时间、GPU 空闲段和端到端延迟。没有设备时注明哪些因果关系仍属推演。
- [ ] **第 22–30 天**　用附录 D 的排队案例做盲测。通过条件是另一人能用日志指出第一个错过的调度机会，并能解释为什么把批量上限调大可能无效。

<details>
<summary>查看固定版本的源码入口</summary>

- [`llm_engine.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L889-L1005)　定位执行循环和异步调度。
- [`scheduler.hpp`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L316-L396)　还原 ALL / ANY 投票条件。
- [`zos.cpp`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/zos.cpp#L200-L307)　区分已确认与在途位置。
- [`prepare_sample.cpp`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/prepare_sample.cpp#L1-L60)　追踪采样输入和占位请求。
- [`mtp_varlen.hpp`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L137-L220)　跟随变长验证的预算决策。
- [`cuda_graph_runner.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cuda_graph_runner.py#L75-L169)　检查图池的建立与复用。
- [`target_sampling_cuda_graph_runner.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/target_sampling_cuda_graph_runner.py#L90-L138)　追踪主机位图的最后一次读取。
- [`dflash_cuda_graph_runner.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/dflash_cuda_graph_runner.py#L45-L99)　核对草稿图的捕获流。
- [`block_manager.hpp`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_manager.hpp#L29-L90)　区分物理页和哨兵。
- [`input_metadata/yoco.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/input_metadata/yoco.py#L71-L155)　还原 compact 行的绝对位置。
- [`v4_modules/yoco.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L14-L80)　找共享状态的消费层。

</details>

## 3. 算子与编译器，从慢的一步找到一条访存

先判定慢核是否真的拖住整步。沿[硬件执行](./13_GPU硬件执行原理.md)、[FlashMLA](./06_FlashMLA源码.md)和[DeepGEMM](./07_DeepGEMM源码.md)的同一条数据路径读。

- [ ] **第 1 天**　从[性能分析](./15_性能分析与Benchmark.md)选一段可见等待，标出事件依赖。算出该段完全消失时整步理论上最多能省多久。
- [ ] **第 2 天**　给 [head64 配置](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L52-L85) 画两栏，分别记录缓存行字节与共享内存行距。
- [ ] **第 3 天**　按实际访问分组手算 576 与 288 对 128 取模的结果。标出是哪条加载指令需要这种映射。
- [ ] **第 4 天**　跟踪一条输出从主核写入到 Combine 读取，指出触发点、等待点，以及何处允许普通只读加载。
- [ ] **第 5 天**　对照[TileLang 与 TileKernels](./09_TileLang与TileKernels.md)，画出一次分块归约的局部统计和最终统计。列明中间值的数据类型。
- [ ] **第 6 天**　用[DeepSelect](./10_DeepSelect源码.md)的四字节掩码手算 Q9，再构造只有最低位命中的反例，防止位序写反。
- [ ] **第 7 天**　交一页变更说明，含 shape、步长、精度、参考输出、计时范围和需要补测的反例。互审 Q4、Q6、Q7、Q9。
- [ ] **第 8–14 天**　在相同输入和执行流下比较融合与拆分路径。记录有效元素、理论读写量、实测带宽和分配峰值，分别注明来源。
- [ ] **第 15–21 天**　对比整块和尾块、连续与非连续布局、极小与极大输入。逐项核对越界保护、掩码和非有限值。先通过正确性再计时。
- [ ] **第 22–30 天**　用生产形状分布加权，提交内核与整步两张表。能举出一个单核变快、整步收益仍为零的时间线，说明下一个优化点。

<details>
<summary>查看固定版本的源码入口</summary>

- [`head64/config.h`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L54-L165)　核对两种行距与 TMEM 区间。
- [`head64/kernel.cuh`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L75-L190)　找生产者、消费者和最后一次读取。
- [`dequant_utils.cuh`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/dequant_utils.cuh#L27-L85)　按线程分组验证 bank 映射。
- [`sm100_fp8_fp4_mega_moe_inference.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L201-L232)　标出临时区和持久区的边界。
- [`tcgen05.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/ptx/tcgen05.cuh#L51-L105)　确认数据类型和 CTA 组。
- [`common_parts.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L1408-L1436)　核对四位比较掩码。
- [`v3_cluster/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh#L1-L150)　追踪集群协作筛选。
- [`pre_big_fuse_kernel.py`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_big_fuse_kernel.py#L1-L82)　核对融合前后的数据依赖。
- [`inject_tcgen05_fence.cc`](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/cuda/transform/inject_tcgen05_fence.cc#L1-L120)　查看编译器插入同步的条件。
- [`deep_jit/runtime/runtime.hpp`](https://github.com/deepseek-ai/DeepJIT/blob/735b46b40a03af9acc0f778214d56df3e47256e5/include/deep_jit/runtime/runtime.hpp#L1-L149)　识别硬件特化与缓存入口。

</details>

## 4. 分布式通信，找到最早迟到的发送者

某卡在集合通信里等得最久。判断这张卡是原因还是在等别人，先读[专家路由](./03_MoE与专家路由.md)、[DeepEP](./08_DeepEP源码.md)和[分布式推理](./14_分布式推理与通信.md)。

- [ ] **第 1 天**　给一台机器上的进程标出 DP、CP、EP、ENP 各自的成员。解释哪些维度复用设备。
- [ ] **第 2 天**　按 Q8 手算普通载荷与带屏障的本地槽。把通信字节和分配字节分两列。
- [ ] **第 3 天**　让两个目标专家同机、再把它们移到两台机器。画出跨节点发送次数和节点内转发路径。
- [ ] **第 4 天**　给四个 rank 的同一次通信配上轮次、入场和完成时刻。用对齐过的时钟找出最后到达者。
- [ ] **第 5 天**　在[附录 C](./附录C_DeepInfer配置与运行时行为.md)将冗余专家下限从 0 改为 8。解释每卡权重增加量为什么要先按组取整。
- [ ] **第 6 天**　沿[Engram](./04_Engram与mHC.md)取一次重复行。区分逻辑查表量、唯一远端行和本地缩放读取。
- [ ] **第 7 天**　提交一张“等待最长、到达最晚、收发最多”三列的逐卡表，解释三者何时指向不同的卡。
- [ ] **第 8–14 天**　固定总 token 数和拓扑，在[专家热度统计](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L105-L134)中比较稳态偏斜和短时突发，分离重排开销。
- [ ] **第 15–21 天**　复核[第 16B 章](./16B_推理引擎横向比较.md)的不同引擎口径。按相同消息定义核算每卡、每节点和全组流量，不跨口径比较峰值。
- [ ] **第 22–30 天**　提交一次慢卡归因。能用对照证明问题出现在通信前还是通信内，指出下一次复核需采集的链路证据。互审 Q8、Q11、Q22。

<details>
<summary>查看固定版本的源码入口</summary>

- [`ep/dispatch.cuh`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/dispatch.cuh#L1-L140)　按目标 rank 追踪派发。
- [`ep/combine.cuh`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/combine.cuh#L1-L140)　核对返回值和加权归约。
- [`ep/hybrid_dispatch.cuh`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L430-L515)　找出跨机去重与机内转发的分界。
- [`engram/engram_fetch.cuh`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L53-L135)　跟踪远端嵌入读取。
- [`DeepEP-Ascend/engram.py`](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/buffers/engram.py#L1-L147)　区分本地分片与接收区。
- [`EPLB/eplb.py`](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py#L1-L164)　读专家复制和分组策略。
- [`LPLB/lplb/planner.py`](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/planner.py#L1-L160)　检查规划约束与输出。
- [`deep_cluster/topology/bind.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deep_cluster/topology/bind.py#L1-L132)　核实 CPU、NUMA 和设备亲和。

</details>

## 5. 存储系统，解释一次命中后的慢读

服务称缓存命中 120K，用户仍等很久。沿[第 12 章](./12_KVCache与存储系统.md)和[3FS 独立章](./12B_3FS分布式存储系统.md)区分逻辑命中、可恢复的状态和最后一层真正收到的数据。

- [ ] **第 1 天**　为样本 A 计算 960 页的有效载荷和 HBM 步长。解释哪个数可以用来估存储读取。
- [ ] **第 2 天**　分别画出全局 KV 命中、局部窗口命中。缺一个窗口时写出额外要读或重算的内容。
- [ ] **第 3 天**　跟踪普通文件从名字解析到目标选择，标出元数据服务与存储服务各自的职责。
- [ ] **第 4 天**　画一次写入的版本变化。标明本地写完、链提交和上层可读三个观察点。
- [ ] **第 5 天**　设 4+2 中有一片旧版、一片超时。判断哪四片可用，再增加一片错误，说明何时必须失败。
- [ ] **第 6 天**　按相同水位和设备容量重算 4+2 与 10+2。另列 GC 残留、修复流量和容错余量。
- [ ] **第 7 天**　提交三个时间点，分别为元数据返回、分片凑齐和首次设备消费。互审 Q1、Q11、Q20。
- [ ] **第 8–14 天**　用 [3FS 规则检查](https://github.com/yuancaoyaoHW/deepseek-v41-flash-book/blob/main/scripts/check_3fs_rules.py) 回放固定源码的目标状态和分片选择。写清哪些输入由测试替身提供。
- [ ] **第 15–21 天**　在隔离测试中模拟旧片重入与超时，不在生产系统制造故障。检查恢复前后版本、读回值与队列长度。
- [ ] **第 22–30 天**　做一次读流量与恢复流量并存的容量评审。给出首 token 延迟变差时的限速、降级条件及恢复验证。

<details>
<summary>查看固定版本的源码入口</summary>

- [`3FS/ChunkEngine.h`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/storage/store/ChunkEngine.h#L1-L160)　沿块读写追踪设备与提交边界。
- [`3FS/configs/gc_worker_main.toml`](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/configs/gc_worker_main.toml#L1-L120)　查清理配置与回收节奏。
- [KV 读取](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/KvCacheRead.cc#L747-L820)　还原分片读取、校验与异常。
- [KV 对象元数据](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/KvCacheBlobMeta.h#L46-L260)　核实版本、长度与编码组。
- [回收规则](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/gc_worker/service/GcRules.h#L37-L190)　区分命中、过期与实际回收。

</details>

## 6. 训练与后训练，追一条梯度与一条轨迹

从[一次参数更新](./19_训练架构与异步后训练基础设施.md)进入[分布式训练](./19B_分布式训练基础设施.md)，再沿[任务和奖励](./19C_Agent强化学习与DSec.md)、[异步后训练](./19D_异步后训练与多教师OPD.md)走到版本切换。

- [ ] **第 1 天**　把 Engram 表、投影和归一化权重分配给优化器，分别列常驻矩状态与临时缓冲。
- [ ] **第 2 天**　在 DualPipeV 回放中高亮 m0。沿 R0 到 R3 再返回，标注损失出现在哪里。
- [ ] **第 3 天**　运行 `python3 scripts/training_lab.py`。解释前向 loss 同为 1.125 时，梯度为何能从 12 变成 5.25。
- [ ] **第 4 天**　画出 L20、L24、L25 的共享值、选择与梯度，标出每份状态最后一次被读取的时刻。
- [ ] **第 5 天**　用同一题的四个答案重算奖励。换一档 effort 后再次去均值，解释两组为什么不能混算。
- [ ] **第 6 天**　让 A 完成 3 条，B 完成 1 条。分别填写可补发数、完整优势组数与允许启动训练的条件。
- [ ] **第 7 天**　给 A4 的六个位置标出版本、输入行、逻辑专家和损失掩码。互审 Q15–Q18。
- [ ] **第 8–14 天**　固定输入和分母，只打开一次重算或延后权重梯度。与串行参考核对每个消费者的贡献和 owner 的总梯度。
- [ ] **第 15–21 天**　把中断点放到工具完成后、结果交付前。用调用 ID 验证动作只执行一次，再做教师切换时的在途样本归属表。
- [ ] **第 22–30 天**　从检查点恢复后再走一步，核对动量、采样游标、分段路由和有效 token 数。报告吞吐改善是否同时改善有效训练产出。互审 Q23。

<details>
<summary>公开实现和报告入口</summary>

- [流水线调度](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/dualpipev.py#L311-L396)　追踪八段循环和延后的权重梯度。
- [梯度队列](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/utils.py#L8-L33)　核对入队和回收时机。
- [优化器工作区](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_kernel.py#L13-L108)　核对常驻动量与本步临时输入。
- [技术报告第 31 页](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=31)　对照长度偏差、策略陈旧、路由重放与恢复。

</details>

## 7. 性能与数值验收，证明确实改进了

用[第 15B 章](./15B_基准测试与复现.md)记录时间，用[第 19E 章](./19E_训推一致性与数值验收.md)对齐分数，再按[第 15C 章](./15C_容量规划与部署优化.md)核算实际交付成本。

- [ ] **第 1 天**　写下同一次对比必须不变的模型、输入、模板、工具版本、量化精度与计分口径。
- [ ] **第 2 天**　手算首个有效输出、后续事件间隔和逐请求 TPOT。让一次事件带 3 个 token，检查分母。
- [ ] **第 3 天**　重放 `scripts/examples/decode.jsonl`，分别报告步速、提议数、接受数、提交数。把假设值单列。
- [ ] **第 4 天**　运行 `python3 scripts/compare_trajectory.py scripts/examples/trajectory.json --atol 0.005`，确认退出码 1，首次超限位置为 4。
- [ ] **第 5 天**　只在输入副本中改变一个目标 ID，再运行比较器。这次应该得到“不可比”，退出码 2。
- [ ] **第 6 天**　用[附录 B](./附录B_模型能力与评测条件.md)的配对表计算净增、退化与不确定性，说明仅凭均值能否放行。
- [ ] **第 7 天**　对同一运行分别给出数值、质量、时延、吞吐结论，注明哪一项仍缺证据。互审 Q5、Q12、Q18。
- [ ] **第 8–14 天**　从服务端时间线定位可见等待，只替换一个实现。对比首个异常层，保存一个最小失败样本。
- [ ] **第 15–21 天**　在固定输入长度与到达强度下分桶做重复测试，列出失败请求、超时与未完成请求如何影响分母。按附录 B 配对复核。
- [ ] **第 22–30 天**　与另一位同事交叉复算[附录 F](./附录F_生产部署验收与回退.md)的发布记录。交付者不在场时，同事也要能判断哪些业务桶应暂停扩流。

<details>
<summary>查看固定版本的源码入口</summary>

- [基准建批](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/benchmark.py#L337-L388)　区分总请求数、参与解码数和预热。
- [吞吐换算](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/sweep/plot_pareto.py#L58-L125)　确认纵横轴与接受假设。
- [固定轨迹测试](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/tests/models/test_batch_invariant.py#L87-L105)　区分批不变性与训推对照。
- [采样参考](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/fused_sample.py#L227-L240)　定位温度、候选截断与归一化。

</details>

## 8. 一页交接记录

```text
实验编号和待验证的判断
基线与候选版本、设备、精度、并行组、输入集合
本次唯一改动及最终生效值
正常样本、最小失败样本、首次分歧位置
统计窗口、分母、误差预算、事先约定的停止条件
结果和证据位置
已排除的解释、仍未覆盖的条件、下一步和负责人
```

[第 17 章](./17_源码索引与参考资料.md)可按文件名查源码。标注 [A] 表示可从固定源码确认的行为，[B] 表示官方文档或报告陈述，[C] 用于第三方资料，[D] 是教学推算或建议，[U] 表示缺少公开证据。用这个约定分别标明记录中的每项结论。
