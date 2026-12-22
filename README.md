# DeepSeek-V4.1-Flash 全栈架构与底层推理系统源码导读教材

> 一套面向 **AI Infrastructure 架构师、GPU Kernel 工程师与 LLM 推理引擎开发者** 的一手源码深度教材：
> 从 Transformer 数学公式与字节级 KV 布局，一路穿透至 **SM100/SM103 `tcgen05` PTX、NCCL GIN `GDAKI`、TileLang 编译管线、DeepInfer 零开销调度与 3FS 存储系统**。

> **在线电子书（GitHub Pages）**：[https://yuancaoyaohw.github.io/deepseek-v41-flash-book/](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/)（支持 `Cmd/Ctrl+K` 或 `/` 全量小节检索直达、右侧常驻系统定位雷达、章节深链与前进/后退、TOC 实时高亮、证据等级筛选、术语悬浮速查卡、Mermaid 缩放灯箱、6 大交互式 AI Infra 工程实验室、移动端抽屉目录与打印/导出 PDF）

## 证据分级与版本说明

- **证据分级**：`[A]` 官方源码直接证实（锁定 Commit SHA 永久链接与行号） · `[B]` 官方论文 / 技术报告 / README 明确说明 · `[C]` 第三方实测或独立分析 · `[D]` 基于公开信息的工程推断 · `[U]` 目前无法验证 / 无公开数据（绝不编造）。
- **版本快照**：所有源码引用均锁定在 [`sources/commits.md`](./sources/commits.md) 记录的精确 Commit Hash（`DeepInfer@cdd32f0c`、`FlashMLA@98cea922`、`DeepGEMM@09e7d8e7`、`DeepEP@009ee50a`、`DeepSelect@e90f1130`、`TileKernels@370fc7fc`、`DeepJIT@735b46b4`、`3FS@1ef19c8e`、`HF:DeepSeek-V4.1-Flash@314113f8` 等）。
- **版本演化**：见 [`CHANGELOG.md`](./CHANGELOG.md)（v1.0 首版全书 → v2.0 精度校准与 AI Infra 三大硬核模块 → v3.0 离线交互式阅读门户与 4 大实验室 → v4.0 真实浏览器渲染质检与工程实战手册 → **v5.0 全栈闭环终版：因果骨架、128K 统一标本、11 张精绘交互 SVG 蓝图、Ch18 协议/多模态/XGrammar、Ch19 训练架构/DSec/1–100 控长/异步 RL & OPD 与 18 道推演题**）。

## 快速阅读入口

- **GitHub Pages 在线电子书（推荐）**：[https://yuancaoyaohw.github.io/deepseek-v41-flash-book/](https://yuancaoyaohw.github.io/deepseek-v41-flash-book/)
- **本地离线阅读门户**：运行 `./open_reader.sh` 或直接打开 [`docs/index.html`](./docs/index.html)（含 `Cmd/Ctrl+K` 全栈搜索、Mermaid 缩放灯箱、证据等级高亮过滤、以及 4 大交互式 AI Infra 工程实验室）。
- **Markdown 直读入口**：从 [`textbook/00_总览与技术地图.md`](./textbook/00_总览与技术地图.md) 开始。

## 全书目录（总览与因果骨架 + 五篇 20 章 + 实战附录，共 22 篇 / 21 仓锁仓）

### 总览与因果骨架
- [00 总览与技术地图](./textbook/00_总览与技术地图.md)（图 1 整体架构图 · 五层算子依赖总图 · 参数速查 · 15 图总目）
- [00B 全栈因果地图与单请求解剖标本](./textbook/00B_全栈因果地图与单请求解剖标本.md)（10 条全栈因果传导链 `C1–C10` · 128K 多模态 Agent 统一标本 `S1–S16` · 单步微秒瀑布账本 · 10 条 ADR 决策日志）

### 第一篇：模型架构篇（01–05）
- [01 DeepSeek-V4.1-Flash 模型架构](./textbook/01_DeepSeek模型架构.md)（552B 骨干 + 196B Engram · 40L CED · ViT · 8B/16B 激活）
- [02 CED 与 Attention（CSA2）](./textbook/02_CED与Attention.md)（图 2 CED 数据流 · 图 4 CSA2 计算 · `890 B/tok` 字节拆解 · SWA Bounded Replay）
- [03 MoE 与专家路由](./textbook/03_MoE与专家路由.md)（图 3 路由与通信 · 384 MXFP4 + 1 FP8 · `sqrtsoftplus` · EPLB/LPLB）
- [04 Engram 与 mHC](./textbook/04_Engram与mHC.md)（图 8 Engram 查表 · 图 9 Single-Pass/Mega-mHC · 48 素数与 `183.11 GiB` 分层）
- [05 DSpark 推测解码](./textbook/05_DSpark推测解码.md)（图 10 DSpark 执行 · `block_size=5` · Markov 头 · 置信度调度）

### 第二篇：底层算子库源码解剖篇（06–10）
- [06 FlashMLA 源码](./textbook/06_FlashMLA源码.md)（双缓存与 Online Softmax · 图 5 Blackwell 执行流程 · Ascend 950 的 Cube 与 Vector 分工 · FP8/FP4 反量化）
- [07 DeepGEMM 源码](./textbook/07_DeepGEMM源码.md)（图 6 Tensor Core 计算 · `tcgen05`+UTCCP · Mega-MoE · DeepJIT · Ascend）
- [08 DeepEP 源码](./textbook/08_DeepEP源码.md)（图 7 EP 通信 · V2.6 NCCL GIN `GDAKI` · Hybrid Dispatch · `engram_fetch`）
- [09 TileLang 与 TileKernels](./textbook/09_TileLang与TileKernels.md)（DSL→TIR→CUDA/PTX 编译管线 · 4 大算子逐行导读 · 对比矩阵）
- [10 DeepSelect 源码](./textbook/10_DeepSelect源码.md)（随机块序阈值筛选 + SMEM Radix-Select · `v3_cluster` · 五层算子依赖图）

### 第三篇：推理引擎、存储、硬件与分布式系统篇（11–14）
- [11 DeepInfer 推理引擎](./textbook/11_DeepInfer推理引擎.md)（图 11 引擎架构 · 图 15 端到端时序 · ZOS · 三段共享 Graph · 19 步调用链）
- [12 KV Cache 与存储系统](./textbook/12_KVCache与存储系统.md)（图 13 生命周期 · `BlockManager`/`StateBlock`/大页 · 3FS `vnext` · 未开源边界表）
- [13 GPU 硬件执行原理](./textbook/13_GPU硬件执行原理.md)（图 14 五流并发时序 · 20 大硬件主题 · 真实 PTX · 8 大反优化陷阱）
- [14 分布式推理与通信](./textbook/14_分布式推理与通信.md)（图 12 EPD 分离部署 · DP+CP+EP+ENP vs TP · `deep_cluster` · SM100 vs Ascend）

### 第四篇：性能、演进与全栈索引篇（15–17）
- [15 性能分析与 Benchmark](./textbook/15_性能分析与Benchmark.md)（Roofline 建模 · 官方 Pareto 像素标定 · SM100 vs Ascend 950DT）
- [16 技术演进与横向比较](./textbook/16_技术演进与横向比较.md)（V1→V4.1 437× KV 演进 · DeepInfer vs vLLM V1 / SGLang / TRT-LLM）
- [17 源码索引与参考资料](./textbook/17_源码索引与参考资料.md)（21 仓库 Commit 总表 · 分类跳转索引 · 术语表 · 参考资料）

### 第五篇：协议层、多模态与训练栈（18–19）
- [18 协议层、多模态与约束解码全链路](./textbook/18_协议层多模态与约束解码全链路.md)（`deepseek-recipe` 五 Crate 与 `<｜DSML｜>` 状态机 · `SharedTorchMemoryPool` 零拷贝视觉池 · `XGrammar` 与 SM100/Ascend 掩码核）
- [19 训练架构、DSec 沙箱与异步后训练基础设施](./textbook/19_训练架构与异步后训练基础设施.md)（三优化器 Muon/Sinkhorn/AdamW · 45T+64K→1M 课表 · `DualPipeV`/`smallpond` · DSec 百万沙箱 · `1–100` 指数惩罚 · 异步 RL & `>40` 教师 OPD）

### 工程实战附录（v5.0）
- [附录 · AI Infra 工程实战手册](./textbook/附录_AI_Infra工程实战手册.md)（三大角色 7/30 天源码精读路线 · 全量 62 个 `DEEPINFER_*` 环境变量表 · **18 道**硬核工程推演题 · 12 项上线红线）

## 目录结构

```text
deepseek_all/
├── README.md                  # 本总入口
├── CHANGELOG.md               # v1.0 → v5.0 版本迭代记录
├── open_reader.sh             # 一键启动本地交互式阅读门户（指向 docs/）
├── textbook/                  # 唯一真相源：00、00B、01..19 + 实战附录（共 22 篇）
├── docs/                      # GitHub Pages 在线 & 本地离线双用阅读门户（含 .nojekyll 与 404.html）
├── scripts/                   # 站点构建器与校验脚本（无 repos/ 时自动回退 deepinfer_environ.json）
├── reports/                   # 各版本自动化审计报告（audit_v1.0..v5.0.md）
└── sources/                   # commits.json、deepinfer_environ.json、hf_v41_flash/config.json 与审计脚本
```
