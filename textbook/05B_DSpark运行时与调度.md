# 第 05B 章 DSpark 运行时与调度

两条请求各准备了三个草稿。全部验证需要八行。但如果这一步只值得算六行，该把省下的两行从谁身上拿走？

继续[上一章](./05_DSpark推测解码.md)的例子。请求 A 的锚点是 `return`，提议是 `total + 1`。请求 B 也有三个提议。两条请求不共享历史，下面只共享一次设备前向的行数预算。先算一遍两者如何竞争，再沿着 DeepInfer 固定版本追到提交和下一轮起草。

## 1. 把批量拆成请求数、起草宽度和验证行数

[发布配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L145-L155) 有三个草稿层，完整块宽为 5。[运行时检查](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/config.py#L91-L94) 允许 `DEEPINFER_USE_NEXTN_DECODE` 在 0 和模型上限之间取值。沿着 [DFlash 初始化](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L102-L118) 看 `max_MTP_value`，再查[块宽赋值](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L148-L156)，就知道实际起草宽度 $K$ 取配置的 `nextn`。这个快照的类名叫 `DFlash`，具体载入的权重和头要按 [builder](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/builder.py#L108-L126) 核对。

| 计数 | A、B 都按固定 3 个草稿 | 变长，A 送 3 个，B 送 1 个 |
| --- | ---: | ---: |
| 活跃请求数 $N$ | 2 | 2 |
| 已经起草的候选数 $NK$ | 6 | 6 |
| 送检的草稿数 | 6 | 4 |
| 目标输入长度 `seqlens_q` | [4, 4] | [4, 2] |
| 实际目标查询行 $Q$ | 8 | 6 |
| 最多交付的词数 | 8 | 6 |

每条请求首先占一行锚点。`nextn=3` 时，草稿网络用一个锚点和两个噪声输入并行得到三个位置的特征。变长调度只选其中一部分送到目标模型。草稿网络和目标模型有各自的输入，不能把省下的两行同时从两边都扣掉。

先点下面的「固定宽度」，再点「动态预算」。保留动态模式，只把最近一轮的 B 改成前三项 0.9。注意哪一个数字改变、哪一个保持不变。下文会复算默认档。

```widget:dspark-schedule
```

批不变性、变长调度和随机种子是独立条件。单独勾选批不变性时，两条长度不应跳成固定值。「确定性回放设置」才会组合三个条件。这个组件演算调度决策，无法证明设备运行结果具有确定性。

## 2. 一步 Decode 在读谁写下的数据

### 2.1 先验证上一轮，再起草下一轮

[Sampler.forward](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/sampler.py#L25-L82) 先执行目标采样，遇到 Prefill 或未开启推测时直接返回。正常推测 Decode 再把结果交给 `decode_forward`。这条顺序解释了为什么同一份池能跨轮复用。

| 时间 | 状态变化 | 不能提前做什么 |
| --- | --- | --- |
| 第 $n-1$ 轮末 | 为 A、B 写好候选 ID、候选分布和置信度 | CPU 还没消费的结果不能被下一轮覆盖 |
| 第 $n$ 轮调度 | 选择本轮总行数，按最新可得信息分配 | 请求在批中的下标可能已变，不能照抄上一轮的行号 |
| 主干前向 | 读锚点与送检草稿，更新 KV，提取 L37–L39 特征 | 已经写了 KV 只说明算过，仍要等验证 |
| 目标采样 | 读旧提议，取连续接受数、最终词和停止标记 | 不能把首拒后的行发给客户端 |
| 新一轮起草 | 从最终词起步，按 $K$ 写回新提议 | 设备和主机两端都要处理停止和复用 |

[第 11 章](./11_DeepInfer推理引擎.md) 还要处理调度器与执行器错开一轮的情形。对照 [Lab 5 的 S9](#lab:tracer@S9)，把每个读出的对象写上它的生产轮次。若把“读上轮草稿”和“本轮末生成下轮草稿”各算一次完整起草，单步时间就会重复记账。

### 2.2 不要把三个图当成一个批量

NVIDIA 路径在 [warm_up_model](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/base.py#L296-L314) 先检查主图开关。主图捕获完成后，变长开启时取得 Decode 性能曲线，再根据各自条件捕获目标采样图、草稿图。图可用性和变长曲线是两个问题。关闭图、没有有效曲线、只有部分图可回放，都要分开记录。

- **主图**围绕目标查询行数选档。看[选择逻辑](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cuda_graph_runner.py#L133-L152)，区分请求实际需要的 $Q$ 与捕获容量 $G$。
- **目标采样图**还要消费旧提议池。读 [capture_target_sampling_model](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L553-L568) 时，注意传进来的稳定缓冲和投影权重。
- **草稿图**按请求数选档。[捕获与回放](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/dflash_cuda_graph_runner.py#L54-L90) 用 `bisect_left` 找能装下这批请求的最小档，复制实际输入并补齐，返回时再去掉填充。A、B 的分配从 [4, 2] 变成 [2, 4]，请求数仍为 2。

[后两张图](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L553-L593) 复用主图的内存池和捕获流。当前采样与起草回放在同一流上，先读旧提议、后写新提议。如果移植时拆到不同流，至少要验证旧读完成后才能覆盖、新写完成后才能供下轮读取。把图捕获成功当成跨流依赖已经正确，会漏掉重叠运行的故障。

## 3. CPU 怎样选出六行

### 3.1 为什么总预算和逐请求分配要用两份预测

[`MTPVarlen::schedule`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L161-L219) 收到的每条序列带有两份接受率历史。第 $n$ 轮用 $n-2$ 的记录选总量，用 $n-1$ 的记录在当前请求间分配。这样安排有一个概率上的理由。

假设第一个提议恰好是 `+` 时，第二个词特别好猜。第二位置信度里就有了第一个词的信息。若用整块最新预测决定是否连第一个词也送检，调度会偏向某些已经抽出的第一词。此时直接套用原始 $q$ 做拒绝修正，前提就可能被破坏。

固定总预算后，同一条请求内的前缀存活概率单调不增，同分时靠前的位置优先。后面一位无法把自己的前一位挤出预算。较新记录可以用来分配，而较旧记录的任务是确定这次总共开多少行。这个设计同时给了 CPU 提前准备下一批的机会。

[状态定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/sequence.hpp#L119-L140) 和 [process_MTPInfo](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L1293-L1355) 揭示第二个容易混淆的地方。头输出的是条件概率，CPU 的 `accept_rates` 已经逐项累乘。再对该向量做一次 `cumprod` 会系统性低估后段。

| 请求状态 | CPU 的 `accept_rates` | CPU 的 `prev_accept_rates` | 预算队列取值 |
| --- | --- | --- | --- |
| `schedule_cnt == process_cnt` | $n-1$ | $n-2$ | `prev_accept_rates` |
| `schedule_cnt == process_cnt + 1` | $n-2$ | $n-3$ | `accept_rates` |

两种状态以外，先查请求被重排、抢占或重算后是否还在消费旧结果。没有历史记录时，代码根据是否已有草稿用 1 或 0 补齐。刚从 Prefill 出来的请求可能只有占位值。下面只演算有真实草稿和两份历史的稳态。

### 3.2 用两个请求手算一条曲线

较早一轮的条件概率如下。表内都是教学假设 [D]。

| 请求 | 条件预测 | 三个前缀的存活概率 |
| --- | --- | --- |
| A | 0.90、0.80、0.50 | 0.90、0.72、0.36 |
| B | 0.80、0.25、0.50 | 0.80、0.20、0.10 |

六个前缀按分数降序排列，依次是 A1、B1、A2、A3、B2、B3。每条请求保留一个锚点输入行，对应一个最终输出机会。在没有提前停止的估算里，前 $Q-N$ 个前缀的概率相加，再加 $N$，就是本档预计交付数。把它除以预测时间，比较同一批请求的档位 [A][D]。

$$
\widehat Y(Q)=N+\sum_{j=1}^{Q-N}\widehat S_{(j)},\qquad
\widehat T(G)=T_{\rm base}(G)+sG+T_{\rm sampler}.
$$

$G$ 是能覆盖实际 $Q$ 的图容量。假设所有请求都有 $K$ 个提议，只在能容纳 $N$ 条锚点的图中选，实际行数最多为 $N(1+K)$。例中不需要额外填充，初始 $s=0$，采样时间先并入给定时间，所有时间单位任意。

| $G=Q$ | 预计交付数 | 预测时间 | 每单位时间交付 |
| ---: | ---: | ---: | ---: |
| 2 | 2 | 1.0 | 2.000 |
| 4 | 2 + 0.90 + 0.80 = 3.70 | 1.2 | 3.083 |
| 6 | 3.70 + 0.72 + 0.36 = 4.78 | 1.4 | **3.414** |
| 8 | 4.78 + 0.20 + 0.10 = 5.08 | 1.8 | 2.822 |

最后两个草稿加起来只多带来 0.30 个预期输出，时间却增加 0.4 个单位。回到交互面板，把每行额外时间改成 0.20。四行的速率变成 $3.70/2.00=1.85$，六行为 $4.78/2.60\approx1.838$，最优档移到四行。这个变化只需要成本模型变化，模型权重和草稿质量都可以不变。

### 3.3 对照 C++ 循环

[图档选择](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L221-L280) 从小到大遍历启动曲线，维护已经计入的前缀个数。下面抽出循环骨架，变量名与源码对应。

```cpp
if (target_q < num_seqs) continue;
const int capped_q = std::min(target_q, local_max_q);
while (local_q < capped_q) {
    cur_expected += acc_queue_for_bsz[local_q - num_seqs].first;
    ++local_q;
}
while (local_q > _decode_perf_curve[graph_idx].first) ++graph_idx;
const auto &[graph_size, baseline_ms] = _decode_perf_curve[graph_idx];
expected[i] = cur_expected;
times[i] = baseline_ms + slope_ms * graph_size + sampler_ms;
```

`local_max_q` 用各请求当前提议数组的实际长度求和。即使扫描到大图，也只给能送检的位置计收益。`graph_idx` 追的是实际行数装得下的图，成本取对应档位。选择循环只在速率严格变大时替换最优档。若曲线为空，[入口分支](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L141-L170) 直接把每条长度设为 1 加当前草稿数，不进行这次寻优。

时间估计也会随运行更新。

- [采样时间](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L23-L45) 按请求数维护最近 9 个样本，至少 5 个才采用中位数。缺样本时回退到全局记录，再不足时以零估计。
- [前向修正](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L47-L69) 记录 $(T_{\rm observed}-T_{\rm base})/G$，先在档内取中位数，再对合格档平权取中位数。[窗口和门槛](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L128-L158) 为最近 5,000 步、每档至少 10 个样本。选档前把斜率[截到非负](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L227-L239)。

如果两个环境的配置完全相同，预热状态和近期负载仍可能造成图档差异。复现时还要记录曲线内容、估时样本、冷启动与稳态的分界。

### 3.4 多个 rank 各自最优，全组一定最快吗

假设四张卡本地首选行数为 4、4、6、8。每张卡上的请求至少各有一个位置要装下。看 [Scheduler 的参数转换](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L112-L120) 和 [DP 同步分支](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L279-L333) [A]。

- `auto` 在本快照转换成 `disable`。各卡按本地曲线决策，仍可能在后续专家通信中等别人。
- `simple` 收集本地最优值和请求数，取排序后下标为 $n/2$ 向下取整的值。例中是 6。再和最大请求数取大，向上找到可容纳的图档。
- `complex` 在可行区间内对每档的预计产出求和、时间取各卡最大值，再最大化两者的比值。若一张卡恰好迟到，其余卡相加的本地速率就不能代表全组。

同步的是选择目标，各 rank 最终还要按本地上限截断。要定量比较策略，连同同步本身花费的时间一起测量。仅凭四个本地最优档推不出 `complex` 会选哪一个。

## 4. GPU 怎样把预算交给每一条请求

### 4.1 从两份历史到两张不同的行表

总预算已定为 6。若最近一轮仍是原表，取四个最高前缀 A1、B1、A2、A3，得到 A 三个、B 一个，即 `seqlens_q = [4, 2]`。若最近一轮 B 的条件概率改成 `[0.9, 0.9, 0.9]`，前缀为 `[0.9, 0.81, 0.729]`。B3 现在刚好超过 A2 的 0.72，长度变为 `[2, 4]`。这两次总目标行数相同，A 的可提交长度上限却不同。

CPU 已经有最新记录时直接[按队列填长度](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L325-L333)。开启重叠调度且最新结果仍在设备时，CPU 先排出预算。只有满足[设备修正条件](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/worker.py#L222-L264)并开启变长，才用设备最新的预测重算逐请求长度。这个过程中总行数保持不变。

[CUDA TileLang 实现](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py#L31-L108) 可按三段读。

1. **找回请求。** `remap[i]` 是当前第 $i$ 条在上批的下标。`-1` 表示没有可承接的行，按零处理。其余逐位置累乘原始条件预测。当前批次排序可能变化，直接按 $i$ 读取会把别人的置信度分给自己。
2. **并行数名次。** 当前每个位置统计有多少分数严格更大，另加同分且展平下标更小的个数。名次从零开始，小于 `total_q - n_seq` 就入选。这样不需要显式排出全局排序数组。比较工作量仍会随候选数增长，不能从“省去排序”直接推出更快。
3. **写回区间。** 每条长度为 1 加获选数。按段扫描，写出包含本项的前缀和，另把长度写进映射主机内存。主机读取前仍需满足就绪事件。对照[参考实现](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py#L45-L115)和 [Ascend 实现](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/schedule_mtp_varlen.py#L17-L164)核对结果，不能把 CUDA 的线程组织直接套到另一后端。

### 4.2 六行展开后，哪两行无需比较

固定 `[4, 2]` 的分配。本批第一个请求仍叫 A，第二个叫 B。下面的 A1、B1 是候选位置，和上一章三词实验的词表符号无关。

| 扁平行 | 输入 | 该行要比较或生成的词 | `is_verify` |
| ---: | --- | --- | --- |
| 0 | A 的 `return` | 与 A1 `total` 比较 | 1 |
| 1 | A1 `total` | 与 A2 `+` 比较 | 1 |
| 2 | A2 `+` | 与 A3 `1` 比较 | 1 |
| 3 | A3 `1` | 若前三个都通过，再生成一词 | 0 |
| 4 | B 的锚点 | 与 B1 比较 | 1 |
| 5 | B1 | 若 B1 通过，再生成一词 | 0 |

[验证输入展开](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/prepare_verification_input.py#L62-L98) 得到 `row_to_req=[0,0,0,0,1,1]`。包含本项的累计长度是 `[4,6]`，起始行 `first_token_positions` 却是 `[0,4]`。减去各自起始行才得到 `local_step=[0,1,2,3,0,1]`。条件 `local_step != seqlens_q[req]-1` 正好排除每条的末行。若某条请求只拿到锚点，它唯一的一行直接采样新词。

## 5. 首拒位置怎样决定提交和回退

### 5.1 一次前向给出六行，最终提交几行

继续假设 A 第二个草稿被拒，B 唯一的提议通过。先忽略停止词。假设 A 的第三个位置在错误前缀下也恰巧给出通过标记。下面的 Python 可以独立运行，模拟[前缀判定参考实现](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/sampler.py#L138-L171)中没有强制目标覆盖的一支 [D]。

```python
from itertools import accumulate
lengths = [4, 2]
starts = [0, *list(accumulate(lengths))[:-1]]
owners = [i for i, n in enumerate(lengths) for _ in range(n)]
verify = [r - starts[i] != lengths[i] - 1 for r, i in enumerate(owners)]
raw = [True, False, True, False, True, False]
blocked = [not (v and a) for v, a in zip(verify, raw)]
prefix = [0, *accumulate(blocked)]
alive = [prefix[r] == prefix[starts[i]] for r, i in enumerate(owners)]
accepted = [r for r in range(len(raw)) if alive[r] and not blocked[r]]
final = [r for r in range(len(raw)) if alive[r] and blocked[r]]
assert accepted == [0, 4] and final == [1, 5]
```

`prefix[r]` 数的是第 $r$ 行**之前**有多少次阻断。第一次拒绝所在行本身仍然有效，所以它能给出用于替换的 `-`。A 的第 2 行即使局部通过也已失效。B 从自己的起点重新比较阻断计数，不受 A 的影响。最终 A 新交付 `total -`，B 交付 B1 和一个新词，两条合计 4 个，少于本轮 6 个输入行，也不同于调度时的期望 4.78。

[目标采样入口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/target_sampling.py#L497-L552) 把上述标记交给后处理。对照 [finalize_sampling_ref](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/sampler.py#L294-L357)，可以检查这四个输出到底写在哪里。

| 字段 | A 与 B 的结果 | 怎样核对 |
| --- | --- | --- |
| `verified.token_ids` | 只有扁平行 0、4 存有效提议，其余为 −1 | 读连续接受掩码 |
| `sampled_token_ids_gpu` | 取扁平行 1、5 的最终词 | A 的 `-` 就在第一项，它成为下轮锚点 |
| `last_valid_offset` | `[1, 5] − [0, 4] = [1, 1]` | 每条各接受一个草稿 |
| `num_generated_tokens` | `[2, 0, 0]` | 按草稿位置累计通过数，未计每条最后一个词 |
| `num_verified_tokens` | `[2, 1, 1]` | 扁平行 2 虽失效，确实用过一次验证计算 |

这一层只对通过位置和最终行检查停止词。排障时还需核对调用方对首个停止点的截断，尤其不能把上述草稿计数直接当成交付量。可在具备相应设备和依赖的环境里对照[后处理单测](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/sampler.py#L639-L713)里的填充与停止标记。

若运行固定目标的数值对照，源码还允许 `golden_output` 覆盖本行候选结果，再根据目标与提议 ID 是否相同决定通过。它和“本轮有效前缀之后的新锚点”是两个用途不同的字段。强制目标实验不能验证自由采样分布。见[第 19E 章](./19E_训推一致性与数值验收.md)。

### 5.2 已写进 KV 的加号怎么办

设 A 的 `return` 位于绝对位置 126。主干本轮已经处理输入 126–129。只有 126 的 `return`、127 的 `total` 属于最终历史。128 的 `+` 要换成 `-`，129 的 `1` 也无效。于是已确认的主干 KV 结束于 127，下一次读入的锚点在 128。

[位置构造](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/get_kv_index.py#L166-L199) 的关键三步可以直接代入。

- `ftp=0` 是 A 在扁平批中的起点。`positions[ftp]=126` 是绝对位置，两者不在同一坐标系。
- `last_valid_offset=1` 是通过的草稿数。`accepted_pos=126+1=127`。它和新提交的两个输出也不同。
- `draft_positions=accepted_pos+1+[0,1,2]` 得到 128、129、130。实际槽号还要对物理环长取模，加上请求状态起点。

[主干更新草稿缓存的注释](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L207-L237) 允许在结果尚未产生时先写全部位置。被拒绝的草稿位置随后会被 `forward_drafts` 写入的新键覆盖，[注意力读取前](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L1060-L1119)必须满足写完成依赖。该结论只适用于这里的草稿窗口。主干页表、有效长度、语法状态和输出游标都要各自处理，不能靠覆盖几个字节自动恢复。

重叠执行中，[K 长度修正](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/compute_seqlens_k_zos.py#L37-L57) 对存在上一轮映射的请求，从乐观长度扣回 `nextn - accepted`。例中是 2。新请求没有这个历史调整项。对照[第 11 章](./11_DeepInfer推理引擎.md)的预留、确认和回收，再去 [Lab 5 的 S16](#lab:tracer@S16?scene=reject&nextn=3&accepted=1) 验证单条提交数。

### 5.3 为什么开三步却预留十六个位置

[配置上限](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_config_loader.py#L8-L15) 取模型支持的最大宽度。启用推测时，[运行时回退预留](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L232-L235) 按两轮目标和一轮起草考虑，取业务回退量与 `3 × 5 + 1` 的较大值。业务回退为零时，`nextn=3` 和 `nextn=5` 都能得到 `128 + 16 = 144` 的[物理环长](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L90-L94)。关闭推测且业务回退为零则为 129。

再对照 `K=5` 的[索引构造](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/get_kv_index.py#L225-L247)。满窗时每条查询最多读 128 个历史键和 5 个新键。索引张量的行宽向上对齐到 64 的倍数，得到 192 个 int32。**128 是历史可见长度，144 是环容量，192 是索引行宽**。第 12 章生产问答的 134 个主机快照位置另有含义，不能互换。

```layout:draft
草稿输入 K = 5     [x_t, noise, noise, noise, noise]
  │                 一次草稿前向，五步 Markov 修正
  └─► 提议          [d1, d2, d3, d4, d5]
        ├─ 全送检   [x_t, d1, d2, d3, d4, d5] → 最多六个新输出
        └─ 送四个   [x_t, d1, d2, d3, d4]     → 最多五个新输出
验证行在检查下一个提议，末行负责全通过后的额外词。
满窗可见键                 128 个历史 + 5 个当前块键 = 133 个
索引行宽                   ceil(133 / 64) × 64 = 192 个 int32
物理窗口                   业务回退为零且启用推测时 144 个位置
```

## 6. 提议记录怎样跨过一次调度

### 6.1 从最后三层到草稿分布

[主干采集入口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L80-L95) 将三层残差均值分别写到 `dflash_input` 的三段列区间。读 [TileLang 包装和参考函数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/dflash.py#L152-L204) 时，核对输出的列跨度与存储步长。对于 BF16，单段 5,120 个元素占 10 KiB，三段一行 30 KiB。在 [CUDA 实现](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/dflash.py#L85-L120) 中还要核对累加精度。遇到 CP，注意每卡的局部行序和恢复后的全局位置。

[合并 KV 权重](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L126-L145) 让三层历史投影能一起做。主干和草稿计算要求的连续布局不同，源码保留了两份 KV 权重。按逻辑参数量估显存时容易漏掉这类开销。

[run_drafts](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L356-L385) 里，driver 与 CP 跟随者先对齐有效偏移和锚点，再构造块输入。所有参与者执行三层前向，只有持有采样输入的一方执行后面的抽样。沿 [sample_drafts](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L288-L354) 看三个容易读错的下标 [A]。

```python
# 展平顺序 A0 A1 A2 B0 B1 B2，K = 3
logits = logits_next[step_i :: self.max_MTP_value]
w1 = self.markov_w1(draft_token_ids)
logits = self.markov_w2(w1, out_acc=logits)
```

`step_i=1` 时抽出的是 A1 和 B1。表中的 1 表示**从零开始的草稿列**。它们的修正分别使用两条请求各自刚抽到的第一个词。与此同时，置信度头取归一化前的隐藏状态和 `w1`，把结果写进第 1 列。对照上一章 HF 返回的原始分数，这里[融合了温度和 sigmoid](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/dflash.py#L10-L76)。

### 6.2 MTPInfoPool 为什么需要槽 0

请求每轮都可能被重新排序。若只把提议分布放在“上批第 0 行”，下轮排到第 0 行的另一请求就有机会读错。调度器给每条请求分配稳定槽位。`slot × K + j` 才是该请求第 $j$ 个提议在池里的物理行号。`slot=0` 预留给还没有真实提议的占位行。看[池的初始化](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/mtp_info_pool.py#L15-L59)和[写入接口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/mtp_info_pool.py#L61-L90) [A]。

```layout:pool
max_num_seqs = 256，K = 5
├─ 槽 0     → 行 0–4         占位，pad_token_id = 129279，禁止写回
├─ 槽 1     → 行 5–9         请求 A 的 5 个提议
├─ 槽 2     → 行 10–14       请求 B 的 5 个提议
└─ 槽 256   → 行 1280–1284   最后一组可写行

每行有一个 int32 ID，启用置信度时另有一个 FP32 概率。
全词表模式  logprobs        [1285,129280]  FP32
紧凑模式    logprobs        [1285,1024]    FP32
            logprobs_index  [1285,1024]    int32
```

按 256 个可写槽、$K=5$ 算共有 1,285 行。ID 和置信度各 5,140 B。[D] 主载荷按下面的公式计算，暂不计临时区、图池和主机副本。

| 保存方式 | 每行 | 1,285 行合计 |
| --- | ---: | ---: |
| 全词表 FP32 | 129,280 × 4 B | 664,499,200 B，约 633.72 MiB |
| 固定 Top-1024，值与索引各 4 B | 1,024 × 8 B | 10,526,720 B，约 10.04 MiB |

主载荷容量比为 63.125 倍。这不代表实际带宽或吞吐也有同样变化。Top-K 路径还要选候选、存 ID、对齐词表。若只有 `nextn=3`，行数应改成 `257 × 3 = 771`。草稿池按运行宽度分配，上一节的物理环按模型上限留回退空间。

[store_mtp_info](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/store_mtp_info.py#L30-L51) 还说明了一个停止边界。保存原始置信度到池后，若本轮出现停止词，设备和映射主机的相应输出置信度行会被置零。池内留档、下一轮调度输入和结束请求的资源回收是三步。不能只检查其中一份副本。

### 6.3 两边都保留两个词，为什么还需要一次映射

设目标的 Top-2 是 `[A,C]`，草稿的 Top-2 是 `[A,B]`。草稿分布为 `[0.4,0.6]`。若按列号直接比较，就会把 B 当成 C。先按词表 ID 对齐，在目标列上得到 `[0.4,0]`，另外 0.6 的质量在集合外。若这次抽到 B，目标在这个词上的质量为零，必拒。

[remap_draft_topk_ref](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/sampler.py#L116-L135) 用完整词表视图表达映射，集合外候选的局部 ID 为 `-1`。`draft_outside_mass` 保存草稿候选在**当前目标集合之外**的定点质量。它无法恢复已被草稿自身 Top-K 裁掉的原始词表尾部。

进一步读[拒绝采样参考实现](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/random_sampling.py#L226-L285)。令两份离散权重总量为 $Z_p,Z_q$。草稿总量包含集合外质量。对集合内提议 $x$，令整数权重为 $w_p(x),w_q(x)$。源码比较的是交叉相乘后的量 [A]。

$$
s < Z_q w_p(x),\qquad 0\le s < Z_p w_q(x).
$$

归一化后正好对应上一章的接受比。对被拒的位置，参考函数利用两份累计质量之差构造区间，找出需要补质量的词。CUDA 版本[融合候选处理与采样](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py#L491-L531)。上章推导解释边际分布，具体实现未必单独构造一张浮点残差概率表。比较两个后端时还要核对定点舍入、随机数和候选顺序。

## 7. 复现实验和排障

### 7.1 三个问题分别做三次对照

1. **是否保持目标分布。** 固定短前缀、词表掩码、采样温度和候选范围，记录目标分布及提议分布。用上一章三词实验检查零概率、相等和集合不交三种边界。在设备上按独立随机流重复采样，比较首词频率和条件频率。单次相同的输出无法证明分布一致。
2. **相同采样请求能否反复得到相同 ID。** 按 [README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L24-L28) 同时设置下面两个环境变量，另在调用处把 `SamplingParams.seq_seed` 固定到同一整数。冻结输入、模板、采样参数、模型版本和后端。先在同批重放，再改变其他请求。检查首次分歧位置与停止标记。
3. **动态验证能否提升服务产出。** 对同一批自然流量比较关闭推测、固定 $K$、变长验证三组。比较动态与固定时保持起草宽度相同。记录每条提议数、实际送检数、连续接受数、最终提交数、图档、每个 rank 到达时间与用户事件间隔。按总提交数除以总时间，不能只对已通过的请求求平均。

```bash
export DEEPINFER_BATCH_INVARIANT=1
export DEEPINFER_ENABLE_MTP_VARLEN=0
```

这两行仅适用于第二组确定性实验。[抽样接口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/fused_sample.py#L36-L65) 同时接收种子、位置与随机流标记。草稿循环用 [`tag="mtp"` 与位置增量](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L334-L345) 区分起草和目标抽样。若同一绝对位置在拒绝后重新生成，起草轮次和微步也可能不同。只按 token 的绝对位置重建随机数会漏掉这部分信息。

单独设置批不变性不会指定草稿个数，也不会自动把变长开关清零。切换进程前在 [Lab 4](#lab:envptx) 核对实际配置。若想隔离“抽样已分叉”和“相同 ID 下打分已分叉”，转到[第 19E 章](./19E_训推一致性与数值验收.md)。

### 7.2 怎样读官方性能数字

[官方问答的 Open-PerfectBlend 对照](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L301-L316) 采用固定 5 与动态分配两组。每 rank 并发 60 时，估算吞吐从 13,730 到 14,466 token/s/rank，约增加 5.4%。并发 16 时反而下降约 1.5%。这比较的是**两种验证策略**。它没有给出关闭整个 DSpark 模块的通用损失比例 [B][U]。

再看 [15B 章](./15B_基准测试与复现.md) 的固定宽度例子。每卡 64 个请求、CP1、固定 3 个草稿，86.5529 步/秒按满接受记作约 22,158 tok/s/卡，按平均接受比例 75% 则为 18,003。扫描脚本对 P/D 模式[强制关闭变长](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/sweep/run_sweep.sh#L27-L51)。用动态验证的提交量做实测时，要直接数交付，不能再乘一次 3.25。更不能把另一组并发和宽度下的 5.4% 乘到这张图上。

### 7.3 从症状找第一处不同的状态

| 现象 | 最先核对的对象 | 能区分两种原因的实验 |
| --- | --- | --- |
| 改了变长开关，送检数仍然相同 | 进程有效值、曲线是否为空、全验证档是否已胜出 | 固定预测，只增加图档时间斜率，记录每档预计产出与时间 |
| 换批后同一请求分叉 | 输入 ID、`seq_seed`、验证宽度、随机数位置编码 | 先固定目标重放，再独立做自由采样。核对[行位置展开](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/prepare_verification_input.py#L66-L82) |
| 第一次拒绝后下一词就错 | `ftp`、最后有效偏移、窗口槽、草稿 ID 与池槽 | 让拒绝点跨过 128，比较有效 KV 区间和下一次读到的锚点 |
| 整步行数没变，某个请求频繁空等 | 各请求长度、`remap`、最新置信度与排队时间 | 交换 A、B 的排列并同步重排映射，检查同一请求的分配 |
| 本地估计加速，全组反而更慢 | 每卡最优图、同步时间、最后一个参与者 | 先区分最晚到达与到齐后的等待，再对照 [第 15 章](./15_性能分析与Benchmark.md) |
| 输出更多，业务达标数下降 | 连续空档、超时、重复交付、实际完成任务数 | 回放相同到达轨迹，对比 [Lab 3](#lab:roofline) 的流式事件与任务验收 |

最后回到开头，A、B 分到的六行，只要读 `seqlens_q` 就能复算。哪四个输出可以交付，还要检查目标采样和连续前缀。是否真正节省了时间，要继续读设备执行。下一篇从[两份缓存如何分配注意力权重](./06_FlashMLA源码.md)开始。
