# DeepSeek-V4.1-Flash 全栈架构与底层推理系统源码导读教材

> 一套面向 **AI Infrastructure 架构师、GPU Kernel 工程师与 LLM 推理引擎开发者** 的一手源码深度教材：
> 从 Transformer 数学公式与字节级 KV 布局，一路穿透至 **SM100/SM103 `tcgen05` PTX、NCCL GIN `GDAKI`、TileLang 编译管线、DeepInfer 零开销调度与 3FS 存储系统**。

> **在线电子书（GitHub Pages）**：[https://yuancaoyaohw.github.io/deepseek-v41-flash-book/](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/)（支持 `Cmd/Ctrl+K` 或 `/` 全量小节检索直达、右侧常驻系统定位雷达、章节深链与前进/后退、TOC 实时高亮、证据等级筛选、术语悬浮速查卡、Mermaid 缩放灯箱、6 大交互式 AI Infra 工程实验室、移动端抽屉目录与打印/导出 PDF）

## 证据分级与版本说明

- **证据分级**：`[A]` 官方源码直接证实（锁定 Commit SHA 永久链接与行号） · `[B]` 官方论文 / 技术报告 / README 明确说明 · `[C]` 第三方实测或独立分析 · `[D]` 基于公开信息的工程推断 · `[U]` 目前无法验证 / 无公开数据（绝不编造）。
- **版本快照**：主仓版本见 [`sources/commits.md`](./sources/commits.md)，四引擎比较的三个额外版本见 [`sources/engine_commits.json`](./sources/engine_commits.json)（`DeepInfer@cdd32f0c`、`FlashMLA@98cea922`、`DeepGEMM@09e7d8e7`、`DeepEP@009ee50a`、`DeepSelect@e90f1130`、`TileKernels@370fc7fc`、`DeepJIT@735b46b4`、`3FS@1ef19c8e`、`HF:DeepSeek-V4.1-Flash@314113f8` 等）。
- **版本演化**：见 [`CHANGELOG.md`](./CHANGELOG.md)（v1.0 首版全书 → v2.0 精度校准与 AI Infra 三大硬核模块 → v3.0 离线交互式阅读门户与 4 大实验室 → v4.0 真实浏览器渲染质检与工程实战手册 → **v5.0 全栈闭环终版：因果骨架、128K 统一标本、11 张精绘交互 SVG 蓝图、Ch18 协议/多模态/XGrammar、Ch19 训练架构/DSec/1–100 控长/异步 RL & OPD 与 18 道推演题**）。

## 快速阅读入口

- **GitHub Pages 在线电子书（推荐）**：[https://yuancaoyaohw.github.io/deepseek-v41-flash-book/](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/)
- **本地离线阅读门户**：运行 `./open_reader.sh` 或直接打开 [`docs/index.html`](./docs/index.html)（含 `Cmd/Ctrl+K` 全栈搜索、Mermaid 缩放灯箱、证据等级高亮过滤、以及 6 个交互式 AI Infra 工程实验室）。
- **Markdown 直读入口**：从 [`textbook/00_总览与技术地图.md`](./textbook/00_总览与技术地图.md) 开始。

## 全书目录（总览与因果骨架 + 五篇 22 章 + 两份附录，共 26 篇）

### 总览与因果骨架
- [00 总览与技术地图](./textbook/00_总览与技术地图.md)（图 1 整体架构图 · 五层算子依赖总图 · 参数速查 · 15 图总目）
- [00B 全栈因果地图与单请求解剖标本](./textbook/00B_全栈因果地图与单请求解剖标本.md)（10 条全栈因果传导链 `C1–C10` · 128K 多模态 Agent 统一标本 `S1–S16` · 单步微秒瀑布账本 · 10 条 ADR 决策日志）

### 第一篇：模型架构篇（01–05）
- [01 DeepSeek-V4.1-Flash 模型架构](./textbook/01_DeepSeek模型架构.md)（552B 骨干 + 196B Engram · 40L CED · ViT · 8B/16B 激活）
- [02 CED 与 Attention（CSA2）](./textbook/02_CED与Attention.md)（图 2 CED 数据流 · 图 4 CSA2 计算 · `890 B/tok` 字节拆解 · SWA Bounded Replay）
- [03 MoE 与专家路由](./textbook/03_MoE与专家路由.md)（图 3 路由与通信 · 384 MXFP4 + 1 FP8 · `sqrtsoftplus` · EPLB/LPLB）
- [04 Engram 与 mHC](./textbook/04_Engram与mHC.md)（图 8 Engram 查表 · 图 9 Single-Pass/Mega-mHC · 48 素数与 `183.11 GiB` 分层）
- [05 DSpark 推测解码](./textbook/05_DSpark推测解码.md)（图 10 DSpark 执行 · `block_size=5` · Markov 头 · 置信度调度）

### 第二篇 · 底层算子库源码（06–10）

顺读可以从注意力输出追到专家计算。想追踪一次稀疏查询，可按 **10 → 06 → 07 → 08** 读，对照 Lab 5 的 S12–S14。第 09 章单独讲编译器如何处理一次搬运。

- [06 FlashMLA](./textbook/06_FlashMLA源码.md) · 两份缓存怎样共用一个分母？比较 Blackwell 与 Ascend 950 的执行流程。
- [07 DeepGEMM](./textbook/07_DeepGEMM源码.md) · 为什么先求和再缩放会算错？跟踪一个点积、两份 scale 和专家间的数据依赖。
- [08 DeepEP](./textbook/08_DeepEP源码.md) · 6 位专家分布在 5 张卡上，跨机需要发送几份数据？
- [09 TileLang 与 TileKernels](./textbook/09_TileLang与TileKernels.md) · 从采样核的 `T.copy` 看输入宽度、数据搬运与编译选项。
- [10 DeepSelect](./textbook/10_DeepSelect源码.md) · 手算 Top-3，从候选下标 13 追到 FlashMLA 的物理槽 197。

### 第三篇：推理引擎、存储、硬件与分布式系统篇（11–14）
- [11 DeepInfer 推理引擎](./textbook/11_DeepInfer推理引擎.md)（请求准入、跨步调度、输出提交与资源释放，含 19 个源码检查点）
- [12 KV Cache 与存储系统](./textbook/12_KVCache与存储系统.md)（120K 前缀恢复、页池和状态槽、P→D 切片与存储预算）
- [12B 3FS 分布式存储系统](./textbook/12B_3FS分布式存储系统.md)（文件与 KV 两条读写路径、CRAQ 提交、4+2 纠删码、故障恢复与 GC）
- [13 GPU 硬件执行原理](./textbook/13_GPU硬件执行原理.md)（从整步关键路径定位慢核，附 20 个硬件主题与 8 个排查场景）
- [14 分布式推理与通信](./textbook/14_分布式推理与通信.md)（请求放置、单域与跨域 EP64、专家迁移、Mirror CP 与故障恢复）

### 第四篇：性能、演进与全栈索引篇（15–17）
- [15 性能分析方法](./textbook/15_性能分析与Benchmark.md) · 定位 7 ms 停顿，检验计算和访存假设。
- [15B 基准测试与复现](./textbook/15B_基准测试与复现.md) · 从 JSONL 回到 Pareto 坐标，再计算流式延迟与达标吞吐。
- [15C 容量规划与部署优化](./textbook/15C_容量规划与部署优化.md) · 给定速度下限选工作点，核对整数卡组与有效并发。
- [16 技术演进与横向比较](./textbook/16_技术演进与横向比较.md)（V1→V4.1 KV 演进 · DeepInfer / vLLM V1 / SGLang / TensorRT-LLM · [同一条 128K 请求如何恢复、入批与移交](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/#ch:16_技术演进与横向比较@sec-21)）
- [17 源码索引与参考资料](./textbook/17_源码索引与参考资料.md)（21 仓库 Commit 总表 · 分类跳转索引 · 术语表 · 参考资料）

### 第五篇：协议层、多模态与训练栈（18–19）
- [18 协议层、多模态与约束解码全链路](./textbook/18_协议层多模态与约束解码全链路.md)（`deepseek-recipe` 五 Crate 与 `<｜DSML｜>` 状态机 · `SharedTorchMemoryPool` 零拷贝视觉池 · `XGrammar` 与 SM100/Ascend 掩码核）
- [19 训练架构、DSec 沙箱与异步后训练基础设施](./textbook/19_训练架构与异步后训练基础设施.md)（三优化器 Muon/Sinkhorn/AdamW · 45T+64K→1M 课表 · `DualPipeV`/`smallpond` · DSec 百万沙箱 · `1–100` 指数惩罚 · 异步 RL & `>40` 教师 OPD）

### 附录
- [附录 · AI Infra 工程实战手册](./textbook/附录_AI_Infra工程实战手册.md)（三大角色 7/30 天源码精读路线 · 全量 62 个 `DEEPINFER_*` 环境变量表 · **18 道**硬核工程推演题 · 12 项上线红线）

- [附录 B · 模型能力与评测条件](./textbook/附录B_模型能力与评测条件.md) · 对照版本、脚手架与推理预算。

## 目录结构

```text
deepseek_all/
├── README.md                  # 本总入口
├── CHANGELOG.md               # v1.0 → v5.0 版本迭代记录
├── open_reader.sh             # 一键启动本地交互式阅读门户（指向 docs/）
├── textbook/                  # 唯一真相源：00、00B、01..19、12B、15B、15C 和两份附录（共 26 篇）
├── docs/                      # GitHub Pages 在线 & 本地离线双用阅读门户（含 .nojekyll 与 404.html）
├── scripts/                   # 站点构建器与校验脚本（无 repos/ 时自动回退 deepinfer_environ.json）
├── reports/                   # 各版本自动化审计报告（audit_v1.0..v5.0.md）
└── sources/                   # commits.json、deepinfer_environ.json、hf_v41_flash/config.json 与审计脚本
```

## 第二篇的本地检查

更新正文后运行 `python3 scripts/build_site.py`。已安装 Chrome 和可供 Node 解析的 `playwright-core` 时，运行 `node scripts/check_part2.cjs` 检查离线页面、五章图表、交互算例与 Lab 5 跳转。也可以传入已启动的本地站点 URL。全书源码引用的检查见下方第四篇说明。

## 第三篇的本地检查

运行 `python3 scripts/build_site.py` 后，用 `node scripts/check_part3.cjs` 检查五章的导航、图、交互和 Lab 5 跳转。第 16 章的四引擎比较可用 `node scripts/check_engine_comparison.cjs` 回归。两者沿用第二篇的 Chrome 与 Playwright 环境。

第 12B 章另提供 `python3 scripts/check_3fs_rules.py /path/to/3FS`。它使用 C++20 编译器和 `sources/commits.json` 固定的 3FS 源码，检查目标状态转换、分片选取和版本计数。测试用模拟路由和响应，不需要启动集群。

## 第四篇的复算与回归

[曲线数据](./sources/pareto.json)保留固定版本 DeepInfer 五张原图的读数。`prefill` 每行依次为每 rank 的步预算、平均步时（ms）和每卡每秒未命中位置数。`decode` 每行是并发、用户速度和每卡吞吐。`wide` 每行是并发以及 EP8、EP64 各自的用户速度与每卡吞吐。速度与吞吐用 tok/s。原图和读数精度见[第 15B 章](./textbook/15B_基准测试与复现.md)。

`python3 scripts/build_site.py` 同步更新第 15B、15C、17 章的生成表格及站点数据。修改来源时保留 Markdown 中的生成标记，构建后一起检查正文和 `docs/data/book_data.js`。下面三条命令只需要 Python 标准库。`scripts/examples` 中的时间戳为教学样本。

```bash
python3 scripts/performance.py points
python3 scripts/performance.py sweep scripts/examples/decode.jsonl --acceptance 0.75
python3 scripts/performance.py serve scripts/examples/stream.jsonl --window-ms 1000 --ttft 150 --gap 50
```

`serve` 每行记录一条请求，`start_ms`、`end_ms`、`events` 用相对同一个窗口起点的毫秒数。每个事件是 `[到达时刻, 新增 token 数]`。状态可为 `ok`、`error`、`timeout`。脚本会拒绝跨窗、重复 ID 和乱序记录。事件级 ITL 与请求级 TPOT 使用不同样本集合。分位数使用最近秩。

`python3 scripts/check_performance.py` 检查离线算例。传入 DeepInfer Git 仓后，还会用模拟时间戳与固定提交的统计和绘图函数逐项核对。浏览器检查使用 Chrome 和 `playwright-core`，可追加 HTTP 入口，不传时走离线文件。

```bash
python3 scripts/check_performance.py /path/to/DeepInfer
node scripts/check_part4.cjs
node scripts/check_engine_comparison.cjs
python3 sources/audit_textbook.py --version part4 --engine-repos /path/to/engines --strict --out reports/audit_part4.md
```

全量审计需要主仓源码副本位于 `repos/<仓名>`，以及模型文件 `sources/hf_v41_flash` 和 `sources/hf_compare/<模型名>`（包含 `hf_meta.json`、配置、README 和被引用的源码）。比较引擎目录需含 `vllm`、`sglang`、`TensorRT-LLM` 三个仓及[指定提交](./sources/engine_commits.json)的 Git 对象。离线构建和阅读不依赖这些外部仓库。
