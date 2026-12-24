# 附录 B 模型能力与评测方法，换引擎后怎样判断质量

一次引擎优化让输出快了 20%，能否上线？先看同一批输入上的答案是否满足任务要求。如果同时换了权重、分词模板、推理预算和 Agent 工具集，分数变化就不能归给引擎。本附录收录的是**指定版本的模型评测**。推理系统的稳定步速和服务延迟见[第 15B 章](./15B_基准测试与复现.md)。

以下结果来自首发 [DeepSeek-V4.1-Flash 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md#L109-L154)和[技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=24) [B]。它们也不自动代表 DeepInfer 示例默认的 `-1017` 或 `-1214` 权重。比较前核对指标、采样次数、模态与脚手架。表内分数按各自指标报告，排名不能跨行比较。破折号表示没有列出可比数字。

## 1. Base 模型与少样本评测

[技术报告表 1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=24)在约定提示下比较基础模型。EM、F1、Pass@1 和模型裁判分数各有不同的评估单位。不要把不同行的分数相加作为推理框架的排名。

| Benchmark (Metric) | Shots | DS-V4-Flash-Base (284B / 13B act) | DS-V4-Pro-Base (1.6T / 49B act) | DS-V4.1-Flash-Base (552B / 8B–16B act) |
| :--- | :---: | :---: | :---: | :---: |
| MMLU-Pro (EM) | 5-shot | 68.3 | 73.5 | 74.1 |
| SuperGPQA (EM) | 5-shot | 46.5 | 53.9 | 53.1 |
| SimpleQA-Verified (EM) | 25-shot | 30.1 | 55.2 | 42.3 |
| C-Eval (EM) | 5-shot | 92.1 | 93.1 | 92.1 |
| AGIEval (EM) | 3–5-shot | 83.9 | 84.4 | 83.4 |
| MultiLoKo (LLM-Judge) | 5-shot | 42.6 | 50.9 | 45.5 |
| BBH (EM) | 3-shot | 86.9 | 87.5 | 86.1 |
| BBEH (EM) | 1-shot | 25.4 | 29.8 | 27.2 |
| DROP (F1) | 1-shot | 88.6 | 88.7 | 87.9 |
| HellaSwag (EM) | 0-shot | 85.7 | 88.0 | 87.2 |
| BigCodeBench (Pass@1) | 3-shot | 56.8 | 59.2 | 60.6 |
| HumanEval (Pass@1) | 0-shot | 69.5 | 76.8 | 79.4 |
| GSM8K (EM) | 8-shot | 90.8 | 92.6 | 93.0 |
| MATH (EM) | 4-shot | 57.4 | 64.5 | 61.1 |
| MGSM (EM) | 8-shot | 85.7 | 84.4 | 80.2 |
| LongBench-V2 (EM) | 1-shot | 44.7 | 51.5 | 45.2 |
| MMMU-Pro (EM) | 4-shot | — | — | 56.5 |
| CVBench (EM) | 4-shot | — | — | 77.9 |
| DocVQA (LLM-Judge) | 4-shot | — | — | 95.6 |
| RefCOCO-avg (Acc@0.5) | 0-shot | — | — | 86.0 |

## 2. 指令模型与工具任务，先按任务核对采样条件

同一版官方材料有两处差异。对照[模型卡第 109–111 行](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md#L109-L111)、[报告第 32 页](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=32)的分项设置及[第 33 页表 3](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=33)。下面保留两种表述 [B]。

| 任务 | 模型卡 | 报告的分项条件 |
| --- | --- | --- |
| GPQA、HLE、Codeforces、MathArena 等推理任务 | 指令模型汇总说明使用最高档、温度 1、top-p 0.95 | 推理组写明温度 1、top-p 1.0 |
| 代码 Agent | 温度 1、top-p 0.95 | 1M 上下文，通常用 DSH Minimal，DeepSWE 用 mini-SWE |
| 视觉 Agent | 同一汇总设置 | Claude Code、512K 上下文、温度 1、top-p 0.95 |
| 通用 Agent | 同一汇总设置 | AutomationBench 和 ALE 使用各自的官方脚手架 |

第一行的采样差异没有足够信息裁定哪份对应全部原始运行 [U]。复现时分别记录两组条件与实际生效值。这里的最高档对应标量 100，使用公开协议时先检查[档位映射](./18_协议层多模态与约束解码全链路.md)。其他模型的设置需逐项查原始评测，不能把这组参数广播给所有列。

| Benchmark (Metric) | Opus-5.0 | GPT-5.6 Sol | K3 | GLM-5.3 | DS-V4-Pro | DS-V4-Flash | **DS-V4.1-Flash** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPQA Diamond (Pass@1)** | 93.4 | **94.1** | 92.9 | 88.1 | 92.4 | 89.9 | 90.9 |
| **HLE (Pass@1)** *(† text-only)* | **56.3** | 44.5 | 43.5 | 42.0† | 42.7† | 37.8† | 36.8 (39.1†) |
| **Codeforces (Rating)** | — | — | — | — | 3348 | 3289 | **3471** |
| **MathArena Apex (Pass@1)** | — | — | **65.6** | — | 65.3 | 58.6 | **65.6** |
| **Terminal-Bench 2.1 (Pass@1)** | 89.1 | 88.8 | 88.3 | 88.2 | 87.9 | 82.7 | **90.6** |
| Terminal-Bench 3.0 (Pass@1) | 43.3 | 34.4 | 17.7 | 28.3 | 11.8 | 7.6 | 30.0 |
| Terminal-Bench 4.0 (Pass@1) | 51.8 | 39.9 | 12.6 | 37.9 | 12.4 | 7.0 | 31.2 |
| **DeepSWE v1.1 (Resolved)** | 74.0 | 73.0 | 67.5 | 66.9 | 62.7 | 54.4 | **74.2** |
| **ProgramBench (Almost@1)** | **37.0** | 23.0 | 17.5 | 19.0 | 15.5 | — | 20.3 |
| **NL2Repo-Bench (Score)** | **75.3** | 56.8 | 58.0 | 58.0 | 61.5 | 54.2 | 64.0（模型卡） / 65.4（报告） |
| **CyberGym (Pass@1)** | — | 84.5 | 80.0 | 84.5 | 83.3 | 76.7 | **88.1** |
| SEC-Bench Pro (Pass@1) | — | 74.3 | — | — | 56.4 | 30.9 | 62.8 |
| ExploitGym (Pass@1) | 22.1 | 33.7 | — | 15.0 | 5.4 | 1.8 | 15.3 |
| **HLE w/ tools (Pass@1)** | 63.6 | — | 59.8 | 62.5 | 60.0 | 51.5 | **63.9** |
| AutomationBench (Pass@1) | 50.3 | 45.8 | 46.7 | 48.8 | 43.2 | 37.7 | 54.8 |
| ALE (Pass@1) | 28.6 | 26.7 | 27.6 | 28.5 | 25.7 | 25.2 | 31.8 |
| Chartography with tools (Pass@1) | 84.0 | 79.9 | 68.1 | — | — | — | 78.9 |
| BabyVision with tools (Pass@1) | 94.1 | 88.9 | 85.7 | — | — | — | 89.6 |
| ZeroBench-main with tools (Pass@5) | 52.0 | 53.0 | 41.0 | — | — | — | 49.0 |

> **读表时分开看两个指标。** [模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md#L137-L139) 中 ZeroBench-main 的 49.0 按 Pass@5 报告。前两项按 Pass@1 报告。不能把五次机会的结果当成一次尝试的通过率。

> NL2Repo-Bench 在首发模型卡第 130 行为 64.0，技术报告第 33 页表 3 为 65.4。两者分别保留，不合成为一个分数 [B]。

## 3. 同一模型换用不同的 Agent 脚手架

[模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md#L145-L154)与[报告表 4](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=35)固定最高档、温度 1、top-p 0.95、1M 上下文与最多 500 轮模型生成。Terminal-Bench 2.1 禁用网络。N 是每题的采样次数，不等于统计指标里的 k。

| Benchmark | Claude Code (`v2.1.251`) | Codex | OpenCode | Pi | mini-SWE | DSH Minimal | DSH Standard | DSH PTC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepSWE v1.1 (Resolved, N=8)** | 69.8 *(4版均值 68.9)* | 65.6 | 65.5 | 66.2 | **74.2** | 72.6 | 70.5 | 67.6 |
| **Terminal-Bench 2.1 (Pass@1, N=3)** | 88.0 *(4版均值 87.8)* | 84.1 | 85.0 | 86.1 | 90.3 | **90.6** | 85.8 | 85.8 |

同一模型在 DeepSWE 上从 OpenCode 的 65.5 到 mini-SWE 的 74.2，相差 8.7 个百分点。换脚手架会改变提示、工具和交互条件。评估引擎优化时先锁定这些条件。若实验目标恰为对比脚手架，则记录所有随之改变的部分。Claude Code 版本明细见[报告附表](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=48)。

## 4. 推理强度、输出成本与精度

[报告图 9](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=35)与[分项讨论](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=48)涵盖多档实验。部署提供三档预设，`low = 50`、`high = 75`、`max = 100`。从 `effort=25` 提升至 `100` 时：
- 8 项推理基准平均 Pass@1：**`67.1% → 76.3%`**，平均输出长度约放大 **2.0–3.1×**（如 AIME 2026: `4.6k → 11.4k` tokens；MathArena Apex 2025: `29.1k → 86.1k` tokens，分数 **`25.3% → 65.6%`**，+40.3 点）。
- DeepSWE v1.1：**`66.0% → 74.2%`**；Terminal-Bench 2.1：**`82.4% → 90.6%`**（约 **2.5×** 总输出 token）。
- 按[报告第 34 页](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=34)的任务组合，收益主要出现在前段。**`effort 60–80`** 以不到最大档一半的 token 预算即可收回绝大部分精度；最后冲刺到 `100` 会让 Agent 轨迹拉长 **`1.6–1.8×`** 仅换取边际提升。

## 5. 先冻结条件，再独立生成

[报告对推理预算的分析](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=34)给出了选择实验点的依据。对新业务，用相同输入逐档测 effort，保留任务通过率、平均输出与长尾长度、工具错误、总卡时。输出变长会增加 D 池工作量，也可能通过更多工具调用增加新一轮 Prefill。若只用每秒解出的 token 数作分母，就可能把更长的失败轨迹当成进步。

比较两套框架时，先冻结权重、输入 ID、模板、采样参数和工具权限，做固定历史上的数值核验，再用同一组任务独立生成，记录不确定性。最后只在质量与时延目标均通过的配置间比较[每百万达标输出成本](./15C_容量规划与部署优化.md)。

| 环节 | 要保留什么 | 哪种变化会让结论失效 |
| --- | --- | --- |
| 抽样 | 任务 ID、来源、难度、去重组和抽样时点 | 只重试基线失败的任务 |
| 生成 | 模型与分词器版本、实际输入、采样设置、有效上下文、停止原因 | 把强制答案回放计作自由生成质量 |
| 工具 | 脚手架版本、可用动作、初始环境、轮数限制和超时 | 候选多一次重试或额外工具权限 |
| 评分 | 判题器、版本、参考答案、重复次数和争议裁决 | 只让一边接受人工修订 |
| 成本 | 端到端墙钟、占用卡秒、失败与迟到的分母 | 丢弃超时请求消耗的设备时间 |

重复采样要保留题目身份。若一道题生成 8 次，先在题内按目标指标聚合，再对同一道题的两个版本配对。若多个问题来自同一仓库，按仓库划分训练与验收，估计不确定性时也按仓库成组重采样。把 8 条轨迹都当成独立新题，可能低估误差。

## 6. 200 道题多答对四道，为什么还要暂停

**以下是两组教学记录 [D]。** 新旧引擎各自独立生成，每个任务各试一次，使用同一套评分器。预先规定短问答和长工具两个业务桶，各自采用固定的端到端截止时间。迟到指答案正确但未在截止时间内交付。失败消耗的卡时仍计入成本。

| 同一任务上的结果 | 短问答 | 长工具 | 合计 |
| --- | ---: | ---: | ---: |
| 两者均通过 | 96 | 48 | 144 |
| 仅基线通过，候选退化 | 1 | 5 | 6 |
| 仅候选通过，新增成功 | 9 | 1 | 10 |
| 两者均失败 | 14 | 26 | 40 |
| 通过但迟到，基线 / 候选 | 5 / 7 | 5 / 11 | 10 / 18 |
| 全量卡秒，基线 / 候选 | 460 / 490 | 940 / 1,006 | 1,400 / 1,496 |

```widget:ops-quality
```

可在上方下载脚本与样例。将两个文件放在同一目录，运行 `python3 practice.py practice.json`。

**先看谁变了。** 150 道变成 154 道，净增 4 道。真正需要逐题调查的是 16 个结果不一致的任务。短问答净增 8 道，长工具净失 4 道。若工具组承担关键业务，平均分上涨仍可能掩盖重要回归。

**再算不确定性。** 令每题差 $d_i$ 为候选是否通过减基线是否通过。它只能取 −1、0、1。假设各任务独立、从目标混合分布抽样，记 $g$ 为新增成功数，$l$ 为退化数。由于平方和恰为 $g+l$，样本均值与标准误可写成

$$
\bar d=\frac{g-l}{n},\qquad
SE=\sqrt{\frac{(g+l)/n-\bar d^2}{n-1}}.
$$

本例 $\bar d=0.02$，标准误也是 0.02。用 $\bar d\pm1.96\,SE$ 做教学近似，95% 区间为 **−1.92 到 +5.92 个百分点**。若实验前要求区间下界至少为 −1 个百分点，这次还不能放行。也不能反过来说候选确定变差。

这是大样本正态近似。少量不一致对、强相关样本或反复查看中途结果时，应按实验设计使用适当的配对区间或分组重采样。练习对不一致对少于 10 的分组不展示正态区间，这只是演示保护。真实项目需事前选方法、样本量和查看时点。不能从总数表恢复原始任务相关性。

**最后算实际交付。** 达标数从 `150 − 10 = 140` 降到 `154 − 18 = 136`，每个按时成功任务从 `1400 / 140 = 10` 卡秒升到 `1496 / 136 = 11` 卡秒。速度、输出长度和工具往返哪一项导致额外消耗，还需要请求级时间线。卡秒跨不同硬件比较时另列单价。

## 7. 怎样把结果交给发布负责人

从电子书仓库根目录运行 `python3 scripts/practice.py`。样例文件 `scripts/examples/practice.json` 的 `quality` 按业务桶保存四个互斥计数，`late` 与 `cardSeconds` 均按基线、候选排列。脚本输出 `deltaPP`、`approx95PP`、按时达标数与每达标任务卡秒。它也复算[附录 D](./附录D_AI_Infra故障诊断手册.md)的吞吐案例。

这次交接可以写成下面三句话。

> 同题配对的整体通过率提高 2 个百分点，区间下界未满足事先约定。长工具组少通过 4 题，整体按时交付少 4 题，每次达标成本上升 10%。暂停扩流，优先重放长工具组中只有基线通过的 5 题，并核对这组候选迟到的 11 题。

保留所有原始任务和首次运行结果。修复后用新的独立验证集确认，再按[附录 F](./附录F_生产部署验收与回退.md)完成灰度与回退演练。
