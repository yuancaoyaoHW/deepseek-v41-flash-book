# 附录 C DeepInfer 配置与运行时行为

把 `DEEPINFER_USE_NEXTN_DECODE` 从 5 改为 3，为什么 Decode 仍预留 144 个位置？把 `DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS` 设为 8，为什么每张卡只多挂了一个专家？这两个问题有同一个起点。**配置文件给出了输入，最终分配还受模型、进程组和执行路径影响。**

查一个名字可以打开 [Lab 4](#lab:envptx)，也可以在本页搜索“超时”“冗余专家”或“3600”。本页与实验室共用同一份表。每项都提供定义和使用位置。版本以[第 17 章](./17_源码索引与参考资料.md)为准。

> [Lab 4](#lab:envptx) 支持两份配置对照和派生值检查。另一个[指令实验面板](#lab:envptx?ptMode=ptx)可操作字节、bank 和屏障阶段。仅解析类型的变量会单独列出。

## 1. 进程什么时候读到这个值

[描述符](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L37-L64) 在第一次访问时读取进程环境，解析后把值缓存在类上。对已经运行的 worker 修改启动终端里的变量，不能据此断定进程已经改变行为。下面是可复查的顺序 [A]。

1. 保存本次启动命令、容器环境、引擎类型、检查点和并行组。配置差异只记录与实验有关的键，避免把凭据带进报告。
2. 读启动脚本的显式赋值和缺省赋值。比如[基准复现](./15B_基准测试与复现.md)里的脚本会覆盖部分开关。再查[引擎参数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/arg_utils.py#L48-L60)如何设置和重新读取默认值。
3. 找最终消费者。进程内还可能重算值，例如 EP 通信占用的 SM 数。抽两张卡的启动日志交叉核对，涉及集体通信时核对整个组。
4. 用同一批请求确认实际命中的分支。图成功捕获、请求真正回放、性能改善需要三份不同的证据。

| 未显式配置，首次初始化 | NORMAL | PROMPT | COMPLETION |
| --- | --- | --- | --- |
| 异步调度 ZOS | 开 | 关 | 开 |
| 多模态主机共享池 | 开 | 开 | 关 |
| 主图具备捕获条件，假设未强制 eager | 是 | 否 | 是 |

前两行已有环境值优先。第三行还要检查设备、实际捕获档位与请求阶段。[主图和两个子图的判断](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L74-L99) 各有附加条件。后文的“默认”均按这份快照说明。

## 2. 一次只改一项，先算会发生什么

```widget:ops-config
```

检查器只在本页计算，初始载入的是本书的演练输入。它不会读取本机环境或启动模型。**未触发所列冲突**只覆盖这里列出的条件，设备可用性、模型文件、编译与端到端数值需要另验 [D]。

**练习一，区分三种窗口。** 使用窗口 128，业务回退 0，开启 compact，保留 140，选择 3 个草稿。预填充的校验下限为 `128 + 0`。解码前先取[检查点最大宽度](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_config_loader.py#L8-L16) 5，按[运行时回退函数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L232-L235) 和[环大小](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L90-L110) 得到 `128 + max(0, 3 × 5 + 1) = 144`。把草稿改成 5，仍是 144。关闭推测后，这个例子变为 129。把业务回退改为 13，预填充至少需要 141，原来的 140 会失败。不要用“关掉推测”代替修复预填充设置。

**练习二，分清每组和每卡。** 主干有 384 个路由专家。EP64，要求至少多 8 个，先按全组补齐到 `ceil((384+8)/64) × 64 = 448`。每卡从 6 个物理槽变成 7 个。[模型加载器](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/model_loader.py#L94-L115) 会对主干和有独立配置的草稿布局分别求值。另有重排间隔 50、窗口 100 时，[EPLB 校验](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L105-L130) 会拒绝启动。先确认需要多长的统计窗口，再决定缩短窗口还是放慢重排。

**练习三，候选先截断，返回容量还要取整。** 设 `SAMPLER_FORCE_TOPK=100`，`MAX_TOP_LOGPROBS=97`。实际容量为 104，超过 100。[目标采样器](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/target_sampling.py#L182-L194) 会拒绝。若业务只取 5 个，可把静态容量示例改为 96。若业务真的要 97 个，则需重新评估候选设置，不能只把输出数砍到能启动。

**练习四，分开核算 ENP。** [按行补齐](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram_parameters.py#L19-L34)后，[运行时](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram.py#L193-L207) 传入每层的本地行数。[Ascend 容量接口](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/buffers/engram.py#L98-L136) 用这些行数计算本地表、缩放和接收区。两张表合计约 188.83 GiB，ENP8 的表与缩放净载荷约 23.60 GiB/卡。接收区、分配对齐、初始化聚合与其他权重另算。ENP 与 EP 可以不同。CUDA 主机查表路径的缩放布局也须单独核对。

## 3. 62 个变量从哪里生效

完整名称可直接复制。每行先给类型和默认值，再给运行时含义。**定义**指向环境描述符，**调用**指向使用它或解释派生结果的代码。源码条件属于 [A]，表中建议的核对步骤属于 [D]。布尔值按[该版本解析规则](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L9-L23)使用 1、0、true 或 false。

<!-- auto:environment -->

### 3.1 平台、运行时与通信（7 项）

| 完整变量名 | 类型与默认值 | 生效条件与核对方法 | 源码 |
| --- | --- | --- | --- |
| `DEEPINFER_ACCELERATOR` | `str` · "nvidia" | 决定扩展模块的平台目录。Ascend 还强制表驻留设备。核对实际加载的后端与设备。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L104) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/__init__.py#L13-L34) |
| `DEEPINFER_COMPUTE_SUM_SMALLER_PROBS` | `bool` · False | 采样诊断。额外统计比所选 token 概率更小的概率质量。对照时固定候选空间。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L107) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/target_sampling.py#L184-L196) |
| `DEEPINFER_JIT_CACHE_DIR` | `str_or_none` · None | 冷启动编译缓存根目录。TileLang 与 DeepJIT 各用子目录。核对实际路径、可写性与二次启动命中。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L108) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/runtime_config.py#L42-L48) |
| `DEEPINFER_NCCL_NUM_SMS` | `int` · 32 | NVIDIA 进程组把 NCCL 的最小与最大 CTA 数设为该值。用时间线看通信和计算的资源竞争。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L111) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/platform.py#L77-L89) |
| `DEEPINFER_USERBUFFER_COMM_SMS` | `int` · 0 | EP 通信 SM 预算。0 时取理论值与扣除计算预留后的设备上限中较小者，回看 EPBuffer 日志。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L112) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/parallel_utils/userbuffer.py#L86-L97) |
| `DEEPINFER_GLOO_TIMEOUT` | `秒 → timedelta` · 14400 秒（4 小时） | Gloo 进程组超时。检查各 rank 是否到齐、谁最晚进入初始化，和设备核时长分开计。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L113) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/base.py#L354-L371) |
| `DEEPINFER_REARRANGE_P2P_GROUPS` | `int` · 1 | EPLB 专家权重重排使用的 P2P 组数。核对分组与重排时的通信尖峰。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L114) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/shuffle.py#L229-L249) |

### 3.2 专家与注意力（9 项）

| 完整变量名 | 类型与默认值 | 生效条件与核对方法 | 源码 |
| --- | --- | --- | --- |
| `DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS` | `int` · 0 | 每种布局的全组冗余专家总数下限。加到逻辑专家数后向上补齐到 EP 的倍数，再除以 EP 得每卡物理槽数。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L117) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L24-L31) |
| `DEEPINFER_EXPERT_COUNT_WINDOW_SIZE` | `int` · 100 | 专家热度统计窗口，单位为步。不能为负。启用周期重排时需在 1 和重排间隔之间，含两端。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L118) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L105-L123) |
| `DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL` | `int` · 0 | 周期重排间隔，0 关闭周期重排。开启时首次延迟按四分之一周期初始化，至少一步。与计数窗口一起核对。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L119) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L105-L130) |
| `DEEPINFER_REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE` | `bool` · False | 仅 NORMAL 处理预填充后的重排策略。把慢步和实际重排事件对齐，区分周期重排。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L120) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L82-L89) |
| `DEEPINFER_MOE_LB_STAT_INTERVAL` | `int` · 128 | MoE 均衡统计间隔，必须为正。比较最慢 rank 时保持聚合窗口相同。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L121) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L128-L134) |
| `DEEPINFER_FORCE_LOAD_BALANCE` | `bool` · False | 压测用合成负载。还会准备替代的 Engram 输入。质量验收和真实流量回放须关，单列合成结果。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L122) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram.py#L175-L191) |
| `DEEPINFER_SHOW_EPLB_DETAIL` | `bool` · False | 详细输出专家均衡信息。用来检查热点层和重排前后分布，注意日志开销。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L123) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/__init__.py#L334-L348) |
| `DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K` | `int` · 2097152 | 预填充批的累计键长度预算，包含上下文。区分已有历史长度和本步新增 query 数。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L126) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L306-L324) |
| `DEEPINFER_INDEX_ATTN_MEMORY_LIMIT` | `int` · 10737418240 B（10 GiB） | 索引注意力按部分和行宽反推分块行数，向下对齐到 8，最多 8192 行。连 8 行都放不下会失败。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L127) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L110-L121) |

### 3.3 推测解码、模型加载与采样（10 项）

| 完整变量名 | 类型与默认值 | 生效条件与核对方法 | 源码 |
| --- | --- | --- | --- |
| `DEEPINFER_USE_NEXTN_DECODE` | `int` · 5 | 推测宽度 nextn。0 关闭，最大值来自检查点的 dspark_block_size。影响采样行数、草稿图与状态容量。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L130) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/config.py#L89-L96) |
| `DEEPINFER_ENABLE_MTP_VARLEN` | `bool` · False | 动态分配草稿验证长度。有主图时预热会加载或测量步时曲线。确定性采样要显式关闭。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L132) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/base.py#L296-L313) |
| `DEEPINFER_MTP_DP_SYNC_ALGORITHM` | `choice ("disable", "auto", "simple", "complex")` · "auto" | 所有 rank 的有效策略须一致。auto 和 disable 保留本地 Q，simple 取上中位数，complex 还归约收益和时间。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L133) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/config.py#L212-L221) |
| `DEEPINFER_MAX_BACKTRACKING_TOKENS` | `int` · 0 | 业务回退上限。用于预填充保留长度下界。解码环形缓冲另按模型最大推测宽度留空间。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L138) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L113-L120) |
| `DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE` | `float 或元组` · 1.0 | 草稿置信度温度。单值广播，逗号分隔的元组长度必须等于实际 nextn。区别于用户采样温度。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L143-L151) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L66-L69) |
| `DEEPINFER_ENGRAM_PAD_TOKEN` | `int` · 2 | Engram 历史左侧填充 ID。查表位置不一致时先核对序列开头和压缩词表映射。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L154) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/engram.py#L38-L58) |
| `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE` | `bool` · NVIDIA 关，Ascend 强制开 | 决定查表存储是否用主机 RDMA。Ascend 即使传 0 也驻留设备，按 ENP 分片估算表和缩放，另查初始化峰值。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L155) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/parallel_utils/userbuffer.py#L132-L170) |
| `DEEPINFER_SAMPLER_FORCE_TOPK` | `int` · 0 | 强制限制候选空间。0 表示不额外截断。改变后检查目标 ID 是否仍在候选内，并重算 logprob 容量。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L158) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/target_sampling.py#L182-L194) |
| `DEEPINFER_MAX_TOP_LOGPROBS` | `int` · 1024 | 返回候选分数的静态容量。正值向上取整到 8 的倍数，取整后必须在 0 到实际候选数之间。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L161-L164) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/target_sampling.py#L182-L190) |
| `DEEPINFER_DECODE_TOKEN_BLACKLIST` | `str` · "" | 解码禁用的词表 ID。和逐行语法位图分别生效。排查无合法候选时检查两者的交集。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L166) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/structure_output/mask.py#L37-L44) |

### 3.4 执行图、缓存与约束解码（17 项）

| 完整变量名 | 类型与默认值 | 生效条件与核对方法 | 源码 |
| --- | --- | --- | --- |
| `DEEPINFER_ENFORCE_EAGER` | `bool` · False | 开启则禁用主图及依赖它的采样图和草稿图。PROMPT 本身不用主图。可作同输入的执行路径对照。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L169) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L74-L97) |
| `DEEPINFER_ENABLE_CUDAGRAPH_TIMER` | `bool` · False | GPU 图内探针计时开关，在启动阶段缓存。分别保留开关前后的步时，评估探针对结果的影响。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L170) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/timer.py#L92-L105) |
| `DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL` | `int` · 8 | 主图批量档距，目标采样图也读取该值。比较有效行、落入档位和补齐行，另测捕获开销。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L171) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cuda_graph_runner.py#L68-L82) |
| `DEEPINFER_TARGET_SAMPLING_ENFORCE_EAGER` | `bool` · False | 单独让目标采样走 eager。采样图还依赖主图可用和 driver worker 身份。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L172) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L83-L91) |
| `DEEPINFER_DFLASH_ENFORCE_EAGER` | `bool` · False | 单独让草稿走 eager。仅主图可用且 nextn 大于 0 时才有草稿图。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L173) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L92-L98) |
| `DEEPINFER_DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL` | `int` · 8 | 草稿图按请求数选档。不要把主图验证行数直接当作草稿图批量。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L174) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/dflash_cuda_graph_runner.py#L31-L43) |
| `DEEPINFER_DECODE_PERF_CACHE_DIR` | `str_or_none` · None | 解码步时曲线专用目录。清理会尝试删除目录内名称不合规的普通文件。不要混放 trace、日志、检查点或 JIT 文件。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L175) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/decode_perf_cache.py#L72-L89) |
| `DEEPINFER_DECODE_PERF_CACHE_TTL_SEC` | `int` · 3600 秒（1 小时） | 曲线读取有效期，单位秒。合规文件清理阈值比读取期限多 2 小时，命名不合规的文件不享受宽限。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L176) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/decode_perf_cache.py#L126-L144) |
| `DEEPINFER_KV_BLOCK_ALLOCATOR` | `choice ("freelist", "buddy")` · "freelist" | 全局 KV 页分配可选 freelist 或 buddy。状态槽始终使用 freelist，分开观察两个池的余量。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L178) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L261-L273) |
| `DEEPINFER_NUM_STATE_SLOTS_RATIO` | `float` · 1.2 | 状态槽数按最大序列数乘比例取整后加一，0 号保留。提高比例会占显存，不能直接提高调度并发上限。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L182) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L137-L144) |
| `DEEPINFER_PREFILL_STORE_EXTRA_STATE` | `bool` · False | 允许 KV 存储视角为落盘重排多留状态空间。启用截断时还会叠加保留长度，区别于实际写盘字节。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L183) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L96-L110) |
| `DEEPINFER_PREFILL_STORE_EXTRA_SIZE` | `int` · 128 | 仅额外存储状态开启时加入窗口，单位为位置。结合落盘粒度核对跨轮命中。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L184) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L101-L110) |
| `DEEPINFER_XGRAMMAR_DEBUG` | `bool` · False | 输出结构化解码的匹配器调试信息。记录第一个失败位置与结束状态。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L187) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/structure_output/matcher.py#L181-L201) |
| `DEEPINFER_XGRAMMAR_TIMEOUT` | `int` · 20 | 等待语法编译结果的超时秒数。请求中止后，已经运行的任务仍可能继续。分别监控请求超时和线程池积压。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L188) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/structure_output/matcher.py#L297-L338) |
| `DEEPINFER_XGRAMMAR_DISABLE_CACHE` | `bool` · False | 关闭已编译语法缓存。测冷编译和热命中时分开记录 Schema 种类和并发。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L189) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/structure_output/compiler.py#L14-L39) |
| `DEEPINFER_XGRAMMAR_CACHE_LIMIT_BYTES` | `int` · 10737418240 B（10 GiB） | 编译缓存字节上限。缓存开启且限制非正会告警，独立观察常驻内存与不同 Schema 数。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L190) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/structure_output/compiler.py#L17-L39) |
| `DEEPINFER_SO_BUILDER_CPUS` | `int` · 4 | 结构化输出构建线程的 CPU 绑定数量。检查容器可用主核，核数不足时可能初始化失败。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L191) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/utils.py#L174-L187) |

### 3.5 调度、观测、YoCo 与多模态（19 项）

| 完整变量名 | 类型与默认值 | 生效条件与核对方法 | 源码 |
| --- | --- | --- | --- |
| `DEEPINFER_PREFILL_ATTEMPT_INTERVAL` | `int` · 70 | NORMAL 的 ALL 投票间隔，单位为解码步，至少 1。各 rank 都有预填充工作时才一起尝试。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L194) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L339-L360) |
| `DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL` | `int` · 100 | NORMAL 的 ANY 投票间隔，至少 1。非零解码步上任一 rank 有活就一起尝试。它不保证墙钟等待上限。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L197) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L339-L360) |
| `DEEPINFER_ZERO_OVERHEAD_SCHEDULING` | `bool` · NORMAL / COMPLETION 开，PROMPT 关 | 零开销调度 ZOS。首次创建 EngineArgs 时按引擎类型补默认值，已有环境值优先。核对启动日志与异步时间线。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L199) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/arg_utils.py#L48-L60) |
| `DEEPINFER_LOGGING_INTERVAL_STEP` | `int` · 100 | 步统计的日志间隔。换算吞吐前核对计时窗口与新提交 token 数，留意汇总步的影响。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L202) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/stats_logger.py#L393-L408) |
| `DEEPINFER_NCCL_MEMORY_SAMPLE_INTERVAL_STEPS` | `int` · 1000 | 驱动侧 NCCL 通信器显存采样间隔，必须为正。使用同一周期对比快照。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L203) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/parallel_utils/nccl_memory.py#L13-L25) |
| `DEEPINFER_GC_INTERVAL_STEP` | `int` · 1000 | worker 的 Python 垃圾回收间隔。COMPLETION 将配置值乘 10。延迟尖峰要和实际回收事件对齐。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L204) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/base.py#L94-L101) |
| `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` | `choice ("off", "mask", "compact")` · "off" | off 关闭截断。mask 保留查询行并限制窗口，compact 还裁掉部分查询行。开启时核对提示段 logprob 是否可用。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L207) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L550-L564) |
| `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS` | `int` · 0 | 预填充保留的 query 数。mask 和 compact 下至少为窗口加业务回退上限。当前示例建议 140，解码环容量另算。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L210) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L113-L120) |
| `DEEPINFER_BATCH_INVARIANT` | `bool` · False | 批不变性会改变内核和部分归约选择。确定性采样另需关闭变长验证、固定 seq_seed。训推一致性要单独验证。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L216) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/runtime_config.py#L51-L63) |
| `DEEPINFER_DISABLE_SYNC_GUARD` | `bool` · False | 关闭前向与采样阶段的 CUDA 隐式同步检查。查异常同步时先确认保护仍在生效。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L217) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/utils.py#L134-L149) |
| `DEEPINFER_PROFILE_TORCH_CUDA_MEMORY` | `str_or_none` · None | 非空配置触发 PyTorch CUDA 内存历史记录。核对记录是否启用和快照写出点，两者分开验证。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L219) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/base.py#L94-L106) |
| `DEEPINFER_ENABLE_MEMORY_TRACING` | `bool` · False | 在容量探测阶段由 rank 0 记录并写出 profile_run 内存快照。注意区分启动峰值与运行期峰值。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L220) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/base.py#L212-L228) |
| `DEEPINFER_PROFILE_HTTP_ENABLE` | `bool` · False | 按需启动性能采集 HTTP 服务。检查可达范围和采集条件，实验结束后关闭。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L221) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L232-L242) |
| `DEEPINFER_PROFILE_HTTP_PORT_BASE` | `int` · 6070 | 采集服务端口基数。按基数加 driver GPU ID 计算，核对同机进程的端口。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L222) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/profile_server.py#L110-L122) |
| `DEEPINFER_TORCH_PROFILER_DIR` | `str` · "/tmp" | 性能记录与容量探测快照的输出目录。确认写入权限和可用空间，避免与解码性能缓存共用目录。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L223) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/base.py#L219-L226) |
| `DEEPINFER_USE_MULTIMODAL_POOL` | `bool` · NORMAL / PROMPT 开，COMPLETION 关 | 多模态主机共享池。首次创建 EngineArgs 时按引擎模式补默认值，已有环境值优先。异步 H2D 完成后才能归还。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L226) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/arg_utils.py#L48-L60) |
| `DEEPINFER_MULTIMODAL_POOL_SIZE_GB` | `int` · 8 | 每 rank 的主机共享池容量，按 GiB 换算。估算节点预算时核实实际创建的池数。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L227) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/shared_memory.py#L529-L538) |
| `DEEPINFER_MULTI_MODAL_BUFFER_SIZE` | `int` · 512 | 多模态输出队列容量，按结果条目计。队列满会阻塞 worker，先查消费端。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L228) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/ve/multimodal_processor.py#L89-L99) |
| `DEEPINFER_MULTI_MODAL_WORKER_TIMEOUT` | `float` · 1800.0 | 存在未完成任务时检测多久没有任何输出，单位秒。非正时不检查。区别于每张图的独立截止时间。 | [定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L229) · [调用](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/ve/multimodal_processor.py#L263-L277) |

<!-- end:environment -->

## 4. 确定性、图捕获和预热缓存怎样一起检查

| 目标 | 需要同时观察的字段 | 可以证伪的现象 |
| --- | --- | --- |
| 批量变化时结果稳定 | 批不变性、同一历史、相同位置与候选 | 单条与合批的首个分歧位置 |
| 复现自由采样 | 批不变性开启、变长验证关闭、固定序列种子 | 同配置重复生成的 ID 或停止点不同 |
| 验证训推数值 | 同模型版本、状态和路由，同一计分空间 | 动作 logprob 在固定位置超出预先约定容差 |
| 定位图路径 | 主图条件，再查 driver、nextn 和两个局部开关 | 某张图根本没有被捕获，或该批回退 eager |

按[第 19E 章](./19E_训推一致性与数值验收.md)核实五类执行点。批不变性开启后，[稀疏 attention](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L89-L95) 仍可能满足融合条件。[两条投影快路](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L35-L70) 的限制不同。[EP 缓冲](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/parallel_utils/userbuffer.py#L73-L97) 还检查重排间隔是否大于 0。不能用某一处开关推断全部内核。

### 4.1 准备性能缓存前先看目录

> **只给 Decode 步时曲线分配独立、可丢弃的子目录。** 不能把已有实验目录直接交给 `DEEPINFER_DECODE_PERF_CACHE_DIR`。不要与 JIT 缓存、模型、日志或 trace 混放。看不清目录归属时，保留未配置状态。

[预热入口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/base.py#L296-L312) 在主图启用且变长验证开启时进入性能采样。[加载曲线](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/decode_perf_cache.py#L126-L144) 时组内 rank 0 会先清理再读取。[清理函数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/decode_perf_cache.py#L54-L90) 会对名称无法解析的普通文件尝试删除。即使该文件刚写入也一样。读取 TTL 默认为 3,600 秒，延长两小时的清理宽限只适用于命名合规的条目。

[缓存键](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/decode_perf_cache.py#L40-L52) 含计时单位、模型标识、批量档位与 DP/CP/EP，未列出驱动、实际设备与内核提交。更新这些条件后，先在新的专用目录重测，比较曲线和选档。保留旧曲线用于复核，切勿直接清理共享父目录。

### 4.2 区分三种超时

| 现象 | 计时对象 | 下一条证据 |
| --- | --- | --- |
| 分布式初始化等待 | Gloo 组操作 | 最晚进入的 rank、各进程状态和日志时钟 |
| 语法构建结果未到 | [matcher 的 Future 等待](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/structure_output/matcher.py#L261-L338) | 请求是否已中止，以及编译任务是否仍在运行 |
| 图像处理停住 | 存在 pending 时上次输出至今的时间 | worker 存活、输出队列和共享池最大空闲块 |

先按[附录 D](./附录D_AI_Infra故障诊断手册.md)的案例固定复现条件。把配置、最终有效值与观察结果带到[附录 F](./附录F_生产部署验收与回退.md)，仅凭变量表不能判定能否上线。
