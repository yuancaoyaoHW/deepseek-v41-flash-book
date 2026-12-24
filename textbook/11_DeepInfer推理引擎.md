# 第 11 章 DeepInfer 推理引擎

一条请求正在生成答案，另一条长请求刚到。GPU 还没告诉 CPU 上一轮接受了几个草稿 token，CPU 却已在安排下一轮。**它凭什么知道下一轮从哪里开始写？如果上一轮恰好生成了结束符呢？**

推理引擎要同时处理两种进度。它可以提前为可能发生的计算留出位置，只有已经确认的结果才能交给调用方。理解这两种进度的差别，就能读懂调度、推测解码和缓存回收为什么要一起设计。

## 1. 先看谁在做决定

沿用[全书的 128K 请求](./00B_全栈因果地图与单请求解剖标本.md)，叫它 A。它有 122,880 个历史位置，新增一张占 1,024 个位置的图和 7,168 个文本位置，共 131,072 个位置。假设历史前缀和窗口状态都命中，预填充（Prefill）还要读入 8,192 个新位置。首个输出生成后，引擎开始逐步解码（Decode）。此时新请求 B 到达。

从外面看，A 和 B 各有自己的回复。从里面看，GPU 每次执行的是一批请求的一步。**请求的寿命跨越很多步，同一步的成员可以变化。** 这就是连续批处理要解决的调度问题。

### 1.1 一套代码，两种部署边界

先把读源码和读生产架构时容易混淆的两条路径分开。

| 问题 | 本地使用 `LLM.generate()` | 生产按阶段分离 |
| --- | --- | --- |
| 谁接收请求 | Python 入口创建序列，加入引擎 | Entrypoint 先查前缀，按负载路由 |
| 谁决定下一个批次 | `NORMAL` 引擎在 Prefill 和 Decode 之间选一种 | `PROMPT` 只做 Prefill，`COMPLETION` 只做 Decode |
| A 和 B 竞争什么 | 同组计算时间、序列槽和 KV 页 | 可能在不同池，仍要考虑移交和目标池容量 |
| 能直接跑通哪一段 | 入口、调度、Worker、采样和结果循环 | 仓库提供引擎和接口，完整路由、分布式缓存管理仍未发布 |

生产路径来自[部署问答](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L17-L21)和[请求分配方式](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L133-L161) [B]。本地入口创建 [EngineArgs](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/entrypoints/llm.py#L67-L85)，默认类型是 `NORMAL` [A]。下面先跟踪这条可以逐函数验证的路径。**8,192 是生产命中假设下的新增量**，用开源入口直接输入整段文本不会自动获得相同的 3FS 命中。

### 1.2 第三篇的阅读路线

- **本章**跟着 A 从排队走到释放。重点看谁能改变序列长度，谁必须等设备完成。
- [第 12 章](./12_KVCache与存储系统.md)打开一条序列持有的 KV 页和状态槽，计算一次命中能省多少工作。
- [第 13 章](./13_GPU硬件执行原理.md)把这一步放到时间线上，判断等待发生在主机、显存、计算还是通信。
- [第 14 章](./14_分布式推理与通信.md)把 A 交给一个 64 卡组，观察负载、拓扑和故障如何影响其他请求。

本篇沿用阅读器的证据标记。[A] 对应锁定版本的源码与测试，[B] 对应官方说明，[C] 表示第三方资料，[D] 表示给定假设下的推导或教学示例，[U] 标出公开资料未回答的部分。源码以 DeepInfer `cdd32f0c` 为准。

## 2. 一条请求如何走过引擎

### 2.1 图 11 · 控制流和数据流在哪里交接

先看一轮中的四个角色。调度器分配位置，Worker 准备输入并发射计算，设备生成结果，引擎再根据结果更新队列。可切换到数据移交与资源复用视角。计算和回收可以跨越调度轮次。

```mermaid
%% arch: ch11-engine
flowchart TB
    A["LLMEngine · 接收请求"] --> B["Scheduler · 选序列和步型"]
    B <-->|"申请或归还页与槽"| C["BlockManager"]
    B -->|"序列元数据、页号、预算"| D["Worker · 准备输入"]
    D --> E["ModelRunner · 发射前向与采样"]
    E -->|"设备结果与完成事件"| F["后处理 · 提交或终止"]
    F -->|"仍需生成"| B
    F -->|"已提交的输出"| G["调用方"]
```

[A] 图中有三种常被统称为“缓存”的东西，生命周期不同。

| 持有者 | 持有什么 | 何时有效 |
| --- | --- | --- |
| `Sequence` 和调度器 | 输入、已提交输出、状态、逻辑长度、页号 | 从接入到请求退出，可能跨越许多批次 |
| `CacheEngine` | KV 页和按序列分配的状态槽，保存在设备显存 | 由引用计数和读写完成条件保护 |
| `WorkerStepState` | 这一批的元数据、采样结果和完成事件 | 发射后到该步后处理结束，启用异步时跨一步 |

读[序列定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/sequence.hpp#L201-L302)和 [Worker 主循环](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/worker.py#L114-L197)时，留意**序列 ID、批内行号、物理块号**这三个编号。A 可以从上一批第 1 行移动到下一批第 0 行，已分配的 KV 页仍归 A 使用。

### 2.2 图 15 · 从提交到收尾

先忽略具体算子，观察谁等待谁。图中 `N` 是已有在途结果的稳态一步。图末单独画出最后一轮，没有下一轮前向时也能取回结果。

```mermaid
%% arch: engine-stages
sequenceDiagram
    participant U as 入口
    participant E as 引擎
    participant W as Worker
    U->>E: add_request(A)
    U->>E: step()
    E->>W: 发射 Prefill
    W-->>E: 暂存本轮状态
    loop 后续有任务
        U->>E: step()
        E->>W: 调度并发射前向 N
        W->>E: 后处理 N−1
        W->>W: 发射采样 N
        E-->>U: 返回已提交结果
    end
    U->>E: flush_inflight_reqs()
    E->>W: 处理最后的在途状态
    W-->>U: 经引擎返回剩余结果
```

入口的 [`_run_engine`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/entrypoints/llm.py#L170-L197) 说明了两个容易遗漏的约定 [A]。

1. `has_unfinished_requests()` 为假时，调用方还要执行一次 [`flush_inflight_reqs()`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L996-L1001)。Worker 处理 `prev_step_state` 并清空它。没有在途结果时，排空可以返回空数组。
2. `step()` 返回池中对象的借用视图。入口会在下一步前用 `RequestOutput.clone` 保留结果，最后按请求 ID 排序。默认 `decode_sequence=True` 时用户拿到字符串，关闭才返回逐 token 的输出对象。[对象寿命说明](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L889-L899)

### 2.3 长请求分块以后归谁管

`waiting` 存等待预填充的序列。长输入可以分多步处理，中间块结束后还需回到等待队列。最后一块结束后，混合引擎才把序列转入 `running` 参加 Decode。分离部署时，完成 Prefill 的序列经移交进入 Decode 侧的 `prompted` 队列。这个过程还需要服务层实现 [`send_processed_prompts`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L859-L878) 对应的接口 [A][U]。

启用异步调度后，上一块发出时 CPU 还没有执行后处理。调度器用 `_prefill_inflight` 暂记这些序列。下次进入 [`_schedule_zos_prologue`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L926-L956) 时，把已经提交的位置和上一步在途的位置相加。

- 若长度尚未到输入末尾，放回 `waiting` 队首继续处理。
- 若正好到末尾，转入 `running`。在 `NORMAL` 且启用推测解码时先填占位草稿，设备随后接上真正的采样结果。
- 终态序列仍需经过统一回收路径。占位和在途计数都不能直接当作已生成文本。

## 3. A 正在生成，B 何时可以插入

### 3.1 为什么单卡有空还要问其他卡

假设同一个数据并行组有四个 rank，只有 rank 0 收到了 B。虽然每张卡各算自己的注意力，专家层仍需要组内交换数据。如果各卡自行选择不同的计算步型，集合通信的顺序和形状就可能不匹配。`NORMAL` 的调度器让组内先决定**这一轮做哪一类工作**，各 rank 再选自己的序列。[调度分支](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L333-L385) [A]

| 当前步 | 谁在等待 Prefill | 调度结果 |
| --- | --- | --- |
| 第 69 个 Decode 步后 | 只有 rank 0 | 尚未到尝试点，继续 Decode |
| 第 70 步后，ALL | 只有 rank 0 | 其他 rank 无需求，继续 Decode |
| 第 100 步后，ANY | 只有 rank 0，资源足够 | 全组走 Prefill，其他 rank 可以执行占位步 |
| 投票通过，但没有一张卡成功分配 | 页或状态槽不足 | 第二次投票退回 Decode，避免反复调度空批 |

表中使用[默认间隔 70 和 100](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L193-L199)。`want` 同时要求有等待任务且 GPU 缓存使用率不超过 0.9。两点重合时非零步优先 ANY，Prefill 之后计数归零，0 属于 ALL。这里的步数不能直接换算成 B 等待的毫秒数。[步型计数器](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L720-L738) [A]

生产把 P、D 分开之后，B 可以在另一个池处理，不必等 A 所在的 Decode 组切换步型。代价是需要为 A 准备跨池的状态传输与目标容量。第 14 章会算这笔开销。

### 3.2 上一轮结果还没回来，怎样保护 KV

把 A 的某一轮缩小到页边界附近。每页 128 个位置，已有 126 个位置写好，另有 1 个已采样、还没经过主模型的 token。设 `nextn=3`，这一轮验证 3 个草稿。模型至多处理 4 个位置，所以需要覆盖到位置 129（从 0 计），最坏情况要用第 2 页。[页数计算](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/sequence.hpp#L292-L301) [A]

如果只接受第 1 个草稿，随后再输出 1 个目标 token，且没有提前结束，最终缓存进度只从 126 到 **128**。第 2 页仍可能已分配，候选位置写过的字节不会自动成为有效历史。下一轮从修正后的长度和页表继续。这里特意让**需要预留的页数**与**确认有效的页数**不同。

```widget:engine-step
```

[A] CPU 维护三项相互制约的数量。

| 数量 | 用途 | 本例 |
| --- | --- | --- |
| `cache.num_tokens` | 已确认的 KV 进度 | 126 → 128 |
| `total_inflight_tokens` | 已安排但尚未结算的预留量，可能含连续两步 | 当前步记 4，结算只去掉对应预留 |
| `seqlen_q` | 本轮实际执行的查询行数 | 验证 3 个草稿时为 4，变长验证可更少 |

[调度时](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L741-L770) Decode 按 `nextn + 1` 调用 `start_inflight_step`。处理结果时，先按实际 `seqlen_q` 乐观推进，再把接受的草稿与目标 token 依次加入输出，每个位置都检查停止条件，最后按实际 `token_cnt` 修正。[提交代码](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L1019-L1098) · [在途计数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/sequence.hpp#L238-L262)

另有一个独立上界保护按绝对位置索引的静态数组。令 $n$ 为 `nextn`，$z$ 取 0 或 1 表示是否开启 ZOS。

$$
L_{\mathrm{runtime}}=L_{\max}+n+z(n+1)+n
$$

取 $n=3$，开启 ZOS 多留 10 个位置，关闭多留 6 个。这里算的是 [RoPE 等位置索引的容量](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/config.py#L11-L16)，和第 12 章的滑窗环长度分别计算。

### 3.3 跨步传结果为什么需要 remap

上一批是 `[B, A]`，下一批换成 `[A, C]`。CPU 可以提前知道顺序，给出 `remap = [1, -1]`。GPU 对 A 读上一批第 1 行的结果，C 没有上一行，使用新准备的输入。若直接复用行号，A 就会拿到 B 的 token。

[C++ 映射逻辑](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/zos.cpp#L142-L196) 先尝试同序快路径，再按序列 ID 建表。没有交集时可以直接走新输入路径。存在交集时，[设备侧收集](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/input_metadata/prepare_tensor_input_zos.py#L244-L283) 同时处理 token 和 Engram 历史。这样 CPU 可以在不知道每个输出值时提交下一轮准备工作 [A]。

## 4. 异步调度到底隐藏了哪段等待

同步模式下，CPU 等待采样结果，再处理这一批、生成下一批。异步调度（ZOS）把前一轮的 CPU 后处理搬到本轮主模型前向发射之后。GPU 在运行前向时，CPU 才有机会完成这段工作。[部署问答](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L326-L336) [B]

### 4.1 先核实真正生效的配置

| 首次创建的引擎类型 | 进程环境中未设置 ZOS | 显式设 0 或 1 |
| --- | --- | --- |
| `NORMAL` | 开 | 使用指定值 |
| `PROMPT` | 关 | 使用指定值 |
| `COMPLETION` | 开 | 使用指定值 |

[`EnvVar.bool()`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L196-L199) 的裸默认值为 False。[`EngineArgs.__post_init__`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/arg_utils.py#L48-L60) 会按 [EngineType](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/engine_type.py#L11-L17) 调用 `os.environ.setdefault`，再用 `rearm` 让描述符重新读取。若一个进程先后创建不同引擎，前一次写入的值也会保留。排查时看[引擎初始化日志](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L176-L186)里的 `zero_overhead_scheduling`，只看父进程的环境变量容易误判 [A]。

### 4.2 看一轮 Worker 的四个交接点

下面是便于跟踪所有权的等价流程，省略占位批、计时、CP 跟随进程和异常分支。实际顺序见 [worker.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/worker.py#L114-L197) [A]。

```python
# 教学伪代码。GPU 上的工作异步排队。
fix = correct_lengths_if_decode(batch)
main = launch_forward(batch, fix)
outputs = post_process(prev_step_state)  # 消费上一轮的结果

if fix and fix.ready_evt:
    fix.ready_evt.synchronize()          # 需要设备回填的变长元数据
sample = launch_sampling(batch, main)
pre_sampler_sync()                      # 生命周期钩子，注意它的实际位置
current = save_step_and_completion_event(sample)

if zos:
    prev_step_state = current
else:
    outputs = post_process(current)
return outputs
```

1. **前向发射前**，`_correct_seqlens_qk` 结合上一轮设备输出修正输入长度。按照最坏情况预留的容量仍能覆盖它。
2. **前向发射后**，[`_post_process_step`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/worker.py#L267-L304) 等上一轮的 `sample_end_evt`，消费上一轮 pinned 主机输出。CPU 工作超过前向窗口，GPU 仍会等。
3. **采样发射前**，如变长验证需要把真实长度写回 CPU，先等 `ready_evt`。上一轮采样缓冲此时也已读完，本轮才可以覆盖。
4. **采样发射后**，[`pre_sampler_sync`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L859-L876) 释放已过保护期的对象、处理缓存和结构化输出，再记录本轮完成事件。这个名字很容易让人误读执行顺序。

`forbid_cuda_sync()` 只覆盖 [ModelRunner 发射区域](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L317-L375)。输入准备在守卫外，`Event.synchronize()` 不受 PyTorch 这个检查覆盖，其他线程进入 `allow_cuda_sync()` 也会临时放行。[守卫实现](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/utils.py#L112-L152) [A]。没有抛错时仍需检查时间线。

### 4.3 如果 A 在上一轮已经结束

CPU 发现 EOS 时，设备可能已经为 A 多做了一轮准备。分开处理两个问题。

- **还能不能提交**。后处理逐 token 检查停止条件，已经结束、取消或已被抢占的序列有各自的丢弃和收尾分支。预留长度没有资格绕过这些检查。[处理分支](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L978-L1032)
- **还能不能复用资源**。有在途 Prefill 时，[取消入口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L668-L685) 先排空相关工作。[DeferredRelease](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L68-L120) 暂存元数据、输出指针、克隆源页和多模态句柄，解除页的 pin 前要等 `clone_done_evt`。逻辑结束和最后一个读者离开可以发生在不同时间。

如果显存不足导致抢占，[`_preempt`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L812-L835) 还要区分停止请求和回到等待队列重算。纯 Decode 引擎没有 Prefill 通道，[构造时](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L100-L106) 要求启用 `stop_preempted_request`。重试去向需要由有能力重做 Prefill 的上层决定。

## 5. 从固定形状的图到变化的请求

### 5.1 为什么一次 Decode 可能回放三张图

固定地址和形状能减少 CPU 逐核发射的开销。但采样可能需要刚准备好的结构化输出掩码，草稿也要等目标采样选出新 token。按依赖把工作拆开后，这些中间交接点仍可由引擎管理。

| 次序 | 这一段消费什么、产生什么 | 如何选档 |
| --- | --- | --- |
| ① [主模型](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cuda_graph_runner.py#L95-L169) | 输入位置和 KV 视图 → 隐藏态，更新草稿模型要读的特征 KV | 本批总查询行数 |
| ② [目标采样](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/target_sampling_cuda_graph_runner.py#L77-L131) | 隐藏态、上轮草稿和可选约束 → 接受结果和目标 token | 目标采样的总查询行数 |
| ③ [DFlash](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/dflash_cuda_graph_runner.py#L44-L90) | 当前目标 token 和特征 KV → 下一轮候选、置信度与池中记录 | 请求数 |

这是图捕获与推测解码都可用时的路径。检查 [warm_up_model](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/base.py#L296-L315) 里的三个条件，便能知道哪些图真的存在。主图捕获后可以运行变长验证所需的性能采样，再捕获后两张图。[模型执行器](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L535-L597) 把同一内存池和捕获流交给后两者 [A]。

**两个请求未必只有两行。** 若 A 验证 3 个草稿，B 验证 1 个，目标一共要处理 `(1+3)+(1+1)=6` 行。在含 4、8 的档位中向上选 8，要为 2 行做好填充。草稿图则从 2 个请求出发。固定的 0 号哨兵槽可以让填充行避开真实请求。临时空间按回放顺序复用，跨段还要读取的静态输出必须保活。共享池的实际高水位需要测量 [D]。

### 5.2 一张图已经发射，CPU 能改输入吗

结构化输出要求每个位置只采样合法 token。GPU 从 pinned 主机内存读取掩码。CPU 调用 `replay()` 返回时，GPU 可能还在读上一轮的掩码。

```mermaid
%% arch: mask-reuse
flowchart TB
    W["CPU 写本轮合法词掩码"] --> R["发射目标采样图"]
    R --> E["同一流在图外记录 replay_done"]
    E --> Q{"下一轮写之前<br/>事件已完成吗"}
    Q -->|否| S["等待读取结束"]
    Q -->|是| N["重置行标记并写新掩码"]
    S --> N
```

[A] 对照[记录事件](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/target_sampling_cuda_graph_runner.py#L121-L131)与[等待事件](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/structure_output/mask.py#L54-L90)。`replay_done` 保护主机**输入**，`sample_end_evt` 保护采样**输出**，`clone_done_evt` 保护被克隆的**源页**。三者的最后一个读者不同。只有结构化请求偶发非法 token 时，先检查第一个事件，再追踪[第 18 章的语法状态机](./18_协议层多模态与约束解码全链路.md)。

### 5.3 谁决定本轮值得验证几个草稿

候选越多，潜在收益越大，但主模型可能因此跨到更耗时的图档。`MTPVarlen` 的选择目标是单位时间内期望提交的 token 数。对一个批次，把每条序列的草稿连续通过概率按边际收益排序，比较增加验证行前后的预期产出与估计耗时。[选档实现](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L203-L279) [A]

| 候选档 | 预计可提交 | 预计耗时 | 预计产出 |
| --- | ---: | ---: | ---: |
| 小档 | 6 | 3 ms | 2.00 token/ms |
| 大档 | 7 | 4 ms | 1.75 token/ms |

这里用假设数值说明小档为何可能胜出 [D]。启用 ZOS 后，CPU 在第 N 轮不一定拿到了 N−1 的概率。它用[第 N−2 轮的信息](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L173-L218)估计总预算。有重叠的 Decode 请求再由 [GPU 用上一轮置信度](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/worker.py#L199-L264)分配真实行数。刚从 Prefill 转入的请求没有可验证的真实草稿，要单独处理。

`DEEPINFER_MTP_DP_SYNC_ALGORITHM=auto` 在此版本[映射到 disable](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L112-L119)。本地选档省去协商，但有慢 rank 时，全局完成时间可能由它决定。`simple` 汇总各卡选档和序列数，`complex` 汇总预计产出并对耗时取最大值。[跨卡选择](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L279-L334) [A]

[官方 EP64/DP64 对照](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L305-L316) [B] 中，Open-PerfectBlend 每卡并发 60 条时，固定验证 5 个与动态平均验证 3.58 个的估算吞吐分别为 13,730、14,466 token/s/rank，提升约 5.4%。并发 16 时反而下降 1.5%。比较方案时应固定输入、并发、拓扑和计时范围，记录每步实际提交量。

## 6. 从现象回到源码

### 6.1 按请求的时间顺序设断点

下面把 19 个检查点按交接关系拆成四段。观察同一个 `request_id`，同时记录 `step` 和 `seq_id`。跨层调用存在嵌套，ZOS 后处理属于上一轮，序号用于定位职责。

**入口和调度**

| 位置 | 停下来检查什么 |
| --- | --- |
| 01 [generate](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/entrypoints/llm.py#L90-L144) | 文本还是已编码 ID，输入长度是多少 |
| 02 [add_request](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L544-L657) | 是否等待视觉或语法编译，采样参数有无修正 |
| 03 [step](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L889-L978) | 本轮是 Prefill、Decode 还是占位 |
| 04 [schedule](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L715-L782) | 选择了哪些序列，`total_q`、页和在途上界各多大 |

**构造设备输入**

| 位置 | 停下来检查什么 |
| --- | --- |
| 05 [execute_model_step](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/worker.py#L90-L148) | 当前和上一轮是否真有交集 |
| 06 [长度修正](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/worker.py#L199-L264) | `remap`、`seqlens_q/k` 和上一轮接受数是否对应同一序列 |
| 07 [驱动端准备](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L178-L222) | 实际行数与补齐后行数，CP 是否需要广播 |
| 08 [主模型入口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L318-L345) | 是图回放还是即时执行，捕获档位是否覆盖本批 |

**前向和缓存更新**

| 位置 | 停下来检查什么 |
| --- | --- |
| 09 [DeepseekModel](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L178-L276) | Engram 提前发起取数，哪一层才消费结果 |
| 10 [YoCo 边界](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L112-L144) | Prefill 的保留行、残差和索引是否一起重排 |
| 11 [Attention](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L824-L902) | CP=1 本地读 KV。CP Prefill 要跟踪 [SWA All-Gather](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L478-L485) 与压缩状态同步 |
| 12 [MoE](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L571-L623) | 该 EP 组在一个互联域内吗，实际分支调用了哪个缓冲区 |
| 13 [update_main_cache](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L207-L237) | 草稿模型所需的特征什么时候写入 |

**验证、提交和回收**

| 位置 | 停下来检查什么 |
| --- | --- |
| 14 [准备采样](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/prepare_sample.cpp#L155-L232) | `selected_token_indices` 是否落在裁剪后的输出里 |
| 15 [目标验证](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/target_sampling.py#L389-L608) | 接受了多少草稿，目标 token 是什么 |
| 16 [下一轮草稿](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L356-L406) | 候选和置信度写回哪一行 |
| 17 [负载均衡](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L135-L157) | 只累计统计还是本步触发专家迁移 |
| 18 [后处理](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L1003-L1036) | CPU 处理的是哪一步，是否碰到 EOS |
| 19 [释放](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L101-L120) | 输出是否已复制、源页是否仍被读取，停机前是否排空 |

### 6.2 裁剪后，采样为什么还要保留一行

把 8,192 个新位置拆成两个 4,096 的块，`KEEP_TOKENS=140`。前一块完全在保留区外，后一块只有末尾 140 行落在保留区。若第一块的输出行数直接变为 0，采样偏移就没有合法地址。[`prepare_sample.cpp`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/prepare_sample.cpp#L176-L187) 对裁掉的长度设置上限 [A]。

```python
# 每个非空 Prefill 块的行数，等价于 std::clamp
left = data_len - keep_tokens
clip = min(max(left - q_start, 0), seqlen_q - 1)
out_len = seqlen_q - clip
selected = model_output_offset + out_len - 1
```

于是第一块留一个占位行，第二块留 140 行。占位行不应写入真实窗口，不能把两块合计的 141 行当作 141 个有效位置。`mask` 保留原查询形状并收窄可见域，`compact` 还会压缩查询。两者都不同于 `off`。开启截断时 [add_request](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L552-L560) 会关闭 `prompt_logprobs`。

[模型边界切换](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L218-L235) 保留完整元数据给需要投影全局 KV 的层，其他查询走消费者视图。CP 大于 1 时，保留行若只在一张卡上可用广播，否则需收集和重排。[边界重分布](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L55-L144) · [可见域计算](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/input_metadata/prepare_tensor_input_v4.cpp#L161-L180)

### 6.3 如何复现同一条生成轨迹

先区分两个实验。固定历史后比较每个位置的 logits，可以定位前向差异。让采样器连续自由生成，还会叠加随机数、拒绝采样、截断和停止条件的变化。

| 检查层 | 需要核实的生效点 |
| --- | --- |
| 通用算子 | [运行时配置](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/runtime_config.py#L56-L63) 对 DeepGEMM 和 TileKernels 启用确定性算法 |
| 投影与注意力 | [融合投影条件](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L37-L66)和[注意力分支](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L88-L100)分别判断。稀疏层仍可融合 |
| 解码后端 | [普通路径](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/attention_backend.py#L103-L139)透传 `enable_batch_invariant`。融合路径先返回，不能据此断言两个后端使用同一实现 |
| EP 归约 | [UserBuffer](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/parallel_utils/userbuffer.py#L72-L81) 在批不变性与 EPLB 重排同时开启时限制多重归约 |

排查时可设 `DEEPINFER_BATCH_INVARIANT=1`、`DEEPINFER_ENABLE_MTP_VARLEN=0`，每条请求固定 [`seq_seed`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/sampling_params.py#L62-L108)，记录同一版本、输入、后端、并行组和验证宽度。不要假定打开第一个开关就自动关闭第二个。

[批不变性测试](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/tests/models/test_batch_invariant.py#L52-L107) 先批量生成，再用 `golden_token_ids` 约束单请求轨迹，逐项比较 token 和 logprobs。这项测试覆盖给定输入轨迹。换批次自由生成、跨后端对齐和缓存命中后的数值变化要另测。

### 6.4 启动与线上排查

- **启动失败**。先核对 [HF 配置校验](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/hugging_face/config.py#L241-L324)、[参数名映射](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/hugging_face/names.py#L1-L184)、[参数覆盖](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/hugging_face/loading.py#L28-L121)和[权重检查](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/hugging_face/weights.py#L58-L160)。普通张量、路由专家、Engram 分片必须分别核验，不能只看一个文件能否打开。
- **首 token 变慢**。从等待队列、可用块和状态槽查起，再区分匹配、换入、实际前向和分块次数。相同输入总长可能对应完全不同的未命中量。
- **逐步输出变慢**。同时记录 [StepStats](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/stats_logger.py#L32-L92)、实际提交数、所选图档和最慢 rank。用 [Profiler 接口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/profile_server.py#L1-L76) 看 CPU 何时提交工作，再按[第 13 章](./13_GPU硬件执行原理.md)区分等待与执行。
- **只在命中或重排后出错**。固定 token 轨迹，比较第一处不同的页号、状态切片、`remap`、掩码和释放事件。单纯加一次全局同步可能遮住竞态。

**回到 A。** 它的逐步结果已经可以提交，但下一次对话需要复用的是哪些字节？[第 12 章](./12_KVCache与存储系统.md)从这个交接点继续。也可以打开[请求追踪 S9](#lab:tracer@S9)和[验证结果 S16](#lab:tracer@S16)对照阅读。
