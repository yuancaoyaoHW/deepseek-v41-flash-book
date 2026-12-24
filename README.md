# DeepSeek-V4.1-Flash 全栈架构与底层推理系统源码导读教材

> 一套面向 **AI Infrastructure 架构师、GPU Kernel 工程师与 LLM 推理引擎开发者** 的一手源码深度教材：
> 从 Transformer 数学公式与字节级 KV 布局，一路穿透至 **SM100/SM103 `tcgen05` PTX、NCCL GIN `GDAKI`、TileLang 编译管线、DeepInfer 零开销调度与 3FS 存储系统**。

> **在线电子书（GitHub Pages）**：[https://yuancaoyaohw.github.io/deepseek-v41-flash-book/](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/)（支持 `Cmd/Ctrl+K` 或 `/` 全量小节检索直达、右侧系统层级与上下游导航、章节深链与前进/后退、TOC 实时高亮、证据等级筛选、术语悬浮速查卡、Mermaid 缩放灯箱、8 大交互式 AI Infra 工程实验室、移动端抽屉目录与打印/导出 PDF）

## 证据分级与版本说明

- **证据分级**：`[A]` 官方源码直接证实（锁定 Commit SHA 永久链接与行号） · `[B]` 官方论文 / 技术报告 / README 明确说明 · `[C]` 第三方实测或独立分析 · `[D]` 基于公开信息的工程推断 · `[U]` 目前无法验证 / 无公开数据（绝不编造）。
- **版本快照**：主仓版本见 [`sources/commits.md`](./sources/commits.md)，四引擎比较的三个额外版本见 [`sources/engine_commits.json`](./sources/engine_commits.json)（`DeepInfer@cdd32f0c`、`FlashMLA@98cea922`、`DeepGEMM@09e7d8e7`、`DeepEP@009ee50a`、`DeepSelect@e90f1130`、`TileKernels@370fc7fc`、`DeepJIT@735b46b4`、`3FS@1ef19c8e`、`HF:DeepSeek-V4.1-Flash@314113f8` 等）。
- 版本历史见 [CHANGELOG.md](./CHANGELOG.md)。第五篇配有固定源码回放与数值对照。附录 A–F 面向实际操作，覆盖学习、配对评测、配置检查、故障诊断、设计评审和发布验收。

## 快速阅读入口

- **GitHub Pages 在线电子书（推荐）**：[https://yuancaoyaohw.github.io/deepseek-v41-flash-book/](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/)
- **本地离线阅读门户**：运行 `./open_reader.sh` 或直接打开 [`docs/index.html`](./docs/index.html)（含 `Cmd/Ctrl+K` 全栈搜索、Mermaid 缩放灯箱、证据等级高亮过滤、以及 8 个交互式 AI Infra 工程实验室）。
- **Markdown 直读入口**：从 [`textbook/00_总览与技术地图.md`](./textbook/00_总览与技术地图.md) 开始。

## 使用阅读器

- 侧栏的「目录」列出 40 篇，切换到「实验室」可进入 8 个实验。手机点左上角打开全书目录，点顶栏下方的「本章」打开小节目录。两侧箭头切到相邻章节。
- 正文跨章链接、页末翻页和本章目录都支持另开标签页。标题旁的 `#` 复制当前小节，章首「复制链接」复制整章入口。浏览器前进和后退按访问记录返回原位置。按 `Alt+Shift+←/→` 翻章，按 `/` 或 `Cmd/Ctrl+K` 搜索，用上下键和回车选择结果。
- 每章保留一个阅读断点。再次打开书首页会自动续读，目录中选章可接着读。明确指定的章节或小节链接优先定位目标。点击已读计数或侧栏「阅读记录与续读设置」可跳转、关闭自动续读或清除断点。左上角书名返回总览。
- 手机上的宽表默认按内容显示。对比表可换左右两列，长文字逐条读，故障条目可以展开。切换到「整表」可固定首列并横滑，打印时保留全部列。已选表格视图只在当前标签页保留。
- 点顶栏的太阳或月亮切换外观。长按、按方向下键或在侧栏底部选择「跟随系统」。切换主题会保留当前输入、图形、折叠状态和阅读位置。页面刷新后恢复阅读断点，临时实验输入仍按各页说明处理。

断点只记录本浏览器的章节、小节、段落或表格行、折叠和位置数据，和手动勾选的已读状态分开。分享链接不会携带断点。不同设备、浏览器和站点地址不共享这些记录。浏览器限制本地存储时仍可阅读，重新打开时可能需要手动定位。

## 如何从模型读到运行时

在 [00B 三条时间线](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/#ch:00B_全栈因果地图与单请求解剖标本@model-7) 改动同一项工作，再跟随第一篇七章的手算和实验。旧版 00 至 05 章的小节坐标由 `sources/model_bookmarks.json` 转到新位置。书内保存的参数和页面链接不包含上传文件。Lab 3 导入的步时单独显示，不直接充当 Lab 6 的参考步时。

## 八个交互实验室

在阅读器侧栏选择 01–08，或从下面的入口开始。实验参数通过 URL 片段在实验室之间传递，进度和保存记录只在本浏览器内保留。导出 JSON 可在另一浏览器恢复设置。链接与保存记录不包含上传的日志、轨迹和配置文本，接收者需要在本地重新选择原始文件。

| 入口 | 可以直接尝试的对照 |
| --- | --- |
| [01 层间数据流](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/#lab:layers) | 比较 L20、L24、L25，切换 Prefill、Decode 与 DSpark。 |
| [02 容量与并发](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/#lab:kvcalc) | 按每个 DP 副本确定并发，分别核算最忙卡、主机和 3FS。 |
| [03 Benchmark](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/#lab:roofline) | 选择工作点，查看显存与并发约束，导入两组 JSONL 比较服务或固定步速。 |
| [04 配置与 PTX](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/#lab:envptx) | 检查配置差异，尝试六个指令与线程布局演算。 |
| [05 请求追踪](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/#lab:tracer@S1) | 在八个场景里联动观察拓扑、执行时间线、状态与源码。 |
| [06 反事实对照](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/#lab:whatif) | 在相同工作量下改一个结构条件，分开看确定的字节量和需要实测的速度。 |
| [07 训练流水线](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/#lab:pipeline) | 跟踪微批、单跳通信和延后权重梯度。教学时钟不代表 GPU 实测。 |
| [08 训推诊断](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/#lab:parity) | 复现 A4、导入四份固定历史打分、找首个超限位置并检查版本年龄。 |

离线从 `docs/index.html` 打开。基准导入字段同 `scripts/performance.py`，轨迹同 `scripts/compare_trajectory.py`，样例在 `scripts/examples`。Lab 3 的文件按 JSONL 每行一个对象，Lab 8 接受一个包含 R、M、F、C 的 JSON 对象。单个文件最多 12 MiB，数据不离开本页。容量模型使用输入假设及整页对齐，不能替代生产压测。

```bash
python3 -B scripts/build_site.py
node scripts/check_lab_models.cjs
node scripts/check_part1.cjs
node scripts/check_labs.cjs
```

算术回归用 Node 直接核对 256 个开关组合和 108 组流水线参数。若要和上游 DualPipeV 的实际循环及 Python 参考逐项对照，另运行 `node scripts/check_lab_models.cjs /path/to/repos`，需 Python 3.12 和指定提交的 DualPipe 仓库。浏览器测试依赖 Chrome 与 playwright-core，可在命令末尾提供阅读器网址。

## 全书目录（总览与因果骨架 + 五篇 32 章 + 六份附录，共 40 篇）

### 总览与因果骨架
- [00 总览与技术地图](./textbook/00_总览与技术地图.md)（图 1 整体架构图 · 五层算子依赖总图 · 参数速查 · 15 图总目）
- [00B 全栈因果地图与单请求解剖标本](./textbook/00B_全栈因果地图与单请求解剖标本.md)（10 条全栈因果传导链 `C1–C10` · 128K 多模态 Agent 统一标本 `S1–S16` · 三种 11.52 ms 的成因与对照实验）

### 第一篇：模型架构篇（01–05B）
- [01 DeepSeek-V4.1-Flash 模型架构](./textbook/01_DeepSeek模型架构.md)（552B 骨干 + 196B Engram · 40L CED · ViT · 8B/16B 激活）
- [02 CED 与 Attention（CSA2）](./textbook/02_CED与Attention.md)（图 2 CED 数据流 · 图 4 CSA2 计算 · `890 B/tok` 字节拆解 · SWA Bounded Replay）
- [03 MoE 与专家路由](./textbook/03_MoE与专家路由.md)（图 3 路由与通信 · 384 MXFP4 + 1 FP8 · `sqrtsoftplus` · EPLB/LPLB）
- [04 Engram 条件记忆](./textbook/04_Engram与mHC.md)（图 8 · 从短语到表行、门控、分片和预取）
- [04B mHC 与 Mega-mHC](./textbook/04B_mHC与Mega-mHC.md)（图 9 · 四路读写、Sinkhorn、移位与融合边界）
- [05 DSpark 推测解码原理](./textbook/05_DSpark推测解码.md)（图 10 · 残差补采、Markov 条件概率与接受长度）
- [05B DSpark 运行时与调度](./textbook/05B_DSpark运行时与调度.md)（两条请求的验证预算、回填、回退与确定性设置）

### 第二篇 · 底层算子库源码（06–10B）

顺读可以从注意力输出追到专家计算。想追踪一次稀疏查询，可按 **10B → 10 → 06 → 07 → 08** 读，对照 Lab 5 的 S12–S14。第 09 章单独讲编译器如何处理一次搬运。

- [06 FlashMLA](./textbook/06_FlashMLA源码.md) · 两份缓存怎样共用一个分母？比较 Blackwell 与 Ascend 950 的执行流程。
- [07 DeepGEMM](./textbook/07_DeepGEMM源码.md) · 为什么先求和再缩放会算错？跟踪一个点积、两份 scale 和专家间的数据依赖。
- [08 DeepEP](./textbook/08_DeepEP源码.md) · 6 位专家分布在 5 张卡上，跨机需要发送几份数据？
- [09 TileLang 与 TileKernels](./textbook/09_TileLang与TileKernels.md) · 从采样核的 `T.copy` 看输入宽度、数据搬运与编译选项。
- [10 DeepSelect](./textbook/10_DeepSelect源码.md) · 手算 Top-3，从候选下标 13 追到 FlashMLA 的物理槽 197。
- [10B 一次 Decoder Layer 的完整执行](./textbook/10B_Decoder层的完整执行.md) · 从 L20 全局写入、L24 候选重选、L25 复用到窗口、投影、专家与下一次残差合回。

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
- [16 模型架构演进](./textbook/16_技术演进与横向比较.md) · 在同一长度下核对 V1 到 V4.1 的历史记录、索引工作与查询行数。
- [16B 推理引擎横向比较](./textbook/16B_推理引擎横向比较.md) · 固定一条 128K 请求，比较 DeepInfer、vLLM V1、SGLang 与 TensorRT-LLM 的恢复、调度、传输和提交。
- [17 源码与证据中心](./textbook/17_源码索引与参考资料.md) · [按文件反查小节](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/#ch:17_源码索引与参考资料)，检索术语、数字和版本。旧版第 16 章的 57 个小节链接仍可使用。保存过小节编号的旧断点会恢复到对应的新小节开头。

### 第五篇 · 协议层、多模态与训练栈（18–19E）

- [18 API 协议与 Prompt 编译](./textbook/18_协议层多模态与约束解码全链路.md) · 跟一条函数调用走完三种协议、提示和 DSML 事件。
- [18B 多模态推理与视觉服务](./textbook/18B_多模态推理与视觉服务.md) · 从图像网格算位置，检查主机复制、H2D 和取消。
- [18C 结构化输出与约束解码](./textbook/18C_结构化输出与约束解码.md) · 试走草稿，追踪语法状态与设备位图。
- [19 预训练与优化器](./textbook/19_训练架构与异步后训练基础设施.md) · 沿 45T 课表手算一次 Sinkhorn 更新。
- [19B 分布式训练基础设施](./textbook/19B_分布式训练基础设施.md) · 回放 DualPipeV，追踪 CSA2 跨阶段梯度、Engram 和图像分片。
- [19C Agent强化学习与DSec](./textbook/19C_Agent强化学习与DSec.md) · 从验证环境到组内优势与思考长度。
- [19D 异步后训练与多教师OPD](./textbook/19D_异步后训练与多教师OPD.md) · 追一条跨版本回答的调度、恢复、路由与训练信号。
- [19E 训推一致性与数值验收](./textbook/19E_训推一致性与数值验收.md) · 固定目标轨迹，用四份记录拆开执行、缓存和版本差异。

### 附录 · AI Infra 工程实战手册

- [附录 A · 学习路线与能力验收](./textbook/附录_AI_Infra工程实战手册.md) · 六种角色，7 天练习与 30 天里程碑，共 60 项本地进度。
- [附录 B · 模型能力与评测方法](./textbook/附录B_模型能力与评测条件.md) · 核对任务、脚手架和采样口径，用 200 道教学任务复算质量与交付成本。
- [附录 C · DeepInfer 配置与运行时行为](./textbook/附录C_DeepInfer配置与运行时行为.md) · 62 个变量的定义与使用入口，和 Lab 4 共用搜索与配置检查。
- [附录 D · AI Infra 故障诊断手册](./textbook/附录D_AI_Infra故障诊断手册.md) · 12 组从症状、证据到恢复条件的案例，可下载数据与复算脚本。
- [附录 E · 系统设计与工程推演题库](./textbook/附录E_系统设计与工程推演题库.md) · 18 道单项推演、6 道架构评审与按题自评。
- [附录 F · 生产部署、验收与回退](./textbook/附录F_生产部署验收与回退.md) · 12 项放行检查、灰度与回切演练、可导出的 JSON 验收单。

## 目录结构

```text
deepseek_all/
├── README.md                  # 本总入口
├── CHANGELOG.md               # v1.0 → v5.0 版本迭代记录
├── open_reader.sh             # 一键启动本地交互式阅读门户（指向 docs/）
├── textbook/                  # 正文与导读：00、00B、01..19E（含各分章）和六份附录（共 40 篇）
├── docs/                      # GitHub Pages 在线 & 本地离线双用阅读门户（含 .nojekyll 与 404.html）
├── scripts/                   # 站点构建器与校验脚本（无 repos/ 时自动回退 deepinfer_environ.json）
├── reports/                   # 各版本自动化审计报告（audit_v1.0..v5.0.md）
└── sources/                   # commits.json、deepinfer_environ.json、hf_v41_flash/config.json 与审计脚本
```

## 第二篇的本地检查

更新正文后运行 `python3 scripts/build_site.py`。已安装 Chrome 和可供 Node 解析的 `playwright-core` 时，运行 `node scripts/check_part2.cjs` 检查离线页面、第二篇图表、交互算例与 Lab 5 跳转。也可以传入已启动的本地站点 URL。全书源码引用的检查见下方第四篇说明。

`python3 -B scripts/check_decoder.py` 核对第 10B 章的数值与地址。用 `python3.12 -IB scripts/check_decoder.py /path/to/DeepInfer` 可从固定 Git 提交提取控制流，检查 L20–L39 的 6 条路径。设备算子用占位对象代替，不涉及模型质量和性能测量。

`node scripts/check_study.cjs` 切换层号、阶段和专家路径，核对地址转换、等待时间、旧书签和第 17 章的反向链接。可在命令末尾指定在线阅读器网址。

## 第三篇的本地检查

运行 `python3 scripts/build_site.py` 后，用 `node scripts/check_part3.cjs` 检查五章的导航、图、交互和 Lab 5 跳转。第 16B 章的四引擎比较可用 `node scripts/check_engine_comparison.cjs` 回归。两者沿用第二篇的 Chrome 与 Playwright 环境。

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

## 第五篇的复算与回归

构建与离线阅读使用仓库自带的样例。独立复核控制流时，`/path/to/repos` 下需要有 `DeepInfer` 和 `DualPipe` 的 Git 仓库及主清单中的提交。脚本从固定版本读取 Python 源码，用记录器代替设备计算与通信。`--write` 重新生成 `scripts/examples/training.json`。这组检查不加载模型。

```bash
python3 scripts/check_training.py /path/to/repos
python3 scripts/compare_trajectory.py scripts/examples/trajectory.json --atol 0.005
```

第二条命令专门演示异常，预期退出码 1，首个超限位置 4。比较口径和输入字段见[第 19E 章](./textbook/19E_训推一致性与数值验收.md)。用 `python3 scripts/test_trajectory.py` 查看通过、超限与输入不可比的回归测试。完成 `python3 scripts/build_site.py` 后运行 `node scripts/check_part5.cjs`，也可以在命令末尾加上阅读器网址。

在 Python 3.10 及以上、装有 `deepseek-recipe==0.2.0` 的环境里运行 `python3 scripts/check_recipe.py`，可以把第 18 章中的工具示例分别整段和逐字符送给三种协议适配器。脚本不会执行工具。

用 `python3 scripts/training_lab.py` 在 CPU 上模拟缓冲区被提前覆盖和中断后复用历史。加上 `--export binary-6.json` 可以向一个新文件导出四份打分。对其运行 `python3 scripts/compare_trajectory.py binary-6.json --atol 1e-12` 预期通过。小模型使用标准库和双精度标量，仅用来验证原理。

## 工程手册的复算与检查

`python3 scripts/build_site.py` 按照固定版本的变量声明与 [62 条运行时说明](./scripts/environment.py) 生成附录 C 和站点数据。没有外部源码仓时使用 [声明快照](./sources/deepinfer_environ.json)。修改配置注解请保留 Markdown 中的生成标记。未覆盖的变量、重复记录和不一致的来源版本会让构建失败。

```bash
python3 scripts/build_site.py
python3 scripts/practice.py
python3 scripts/check_handbook.py
python3.12 scripts/check_handbook.py /path/to/repos
node scripts/check_handbook.cjs
```

[复算脚本](./scripts/practice.py) 默认使用 [教学输入](./scripts/examples/practice.json)。也可以从阅读器附录 B 或 D 下载两份文件，在同一目录执行 `python3 practice.py practice.json`。输入按任务分组记录配对结果，按相同设备范围统计固定草稿宽度下的完整步。示例不包含生产流量。

不传路径的检查使用 Python 标准库。传入路径时需要 DeepInfer 和 DeepEP-Ascend 在主清单指定的 Git 对象。超时和缓存清理检查均使用模拟对象，不触碰实际缓存目录。浏览器检查使用 Chrome 和 `playwright-core`，可以追加 HTTP 阅读器地址。学习进度与自评只保存在本地浏览器。发布记录只在页面内暂存，请在刷新前导出。

## 阅读器回归

安装 Chrome 和 `playwright-core` 后，在项目根目录执行以下命令。默认直接打开离线入口，也可在每条命令末尾加线上网址或本地 HTTP 地址。

```bash
node scripts/check_reader.cjs
node scripts/check_reader_links.cjs
node scripts/check_reader_tables.cjs
node scripts/check_reader_theme.cjs
```

依次检查断点恢复与前进后退、全书链接与复制、响应式表格与打印、主题和图形状态。复制测试在隔离的页面中检查剪贴板调用参数。

## 图解与布局回归

阅读器从 Mermaid 注释 `%% arch: 图名` 或代码块标记 `layout:图名` 加载图解。原始流程图、布局明细与可复制文本仍保留在教材里。图解与交互逻辑见 `docs/arch_diagrams.js` 和 `docs/figure_guides.js`。

更新教材后运行 `python3 scripts/build_site.py`。安装 Chrome 和可供 Node 解析的 `playwright-core` 后，运行 `node scripts/check_figures.cjs` 检查全书图解、文字边界、图形切换、侧栏导航与实验页。可在命令末尾指定已启动的阅读器网址。
