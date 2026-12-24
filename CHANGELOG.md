# 版本演化日志（CHANGELOG）

> 《DeepSeek-V4.1-Flash 全栈架构与底层推理系统源码导读教材》面向 AI Infra 工程师的四版本持续优化记录。
> 每版均保留自动化审计报告，所有源码链接锁定 [`sources/commits.md`](./sources/commits.md) 中的精确 Commit SHA。

## 单层算子执行、两种比较与源码索引

- 新增第 10B 章。跟随 L20、L24、L25 比较完整前向与紧凑 Prefill，通过层号切换和地址复算检查共享关系。附带固定提交的 CPU 控制流回放。
- 第 16 章专讲模型架构演进。第 16B 章用相同请求比较四个引擎，并提供等待时间对照。保留原第 16 章的文件入口和小节跳转。
- 第 17 章汇集固定版本文件、术语、数字和快照。检索结果可回到正文的引用小节、上游行号和原表。全书现在共 40 篇。

## 阅读器与移动端

- 将全书目录、章内小节和实验室分开。跨章链接支持复制和另开标签页，保留旧小节映射。
- 加入按章节保存的阅读位置、浏览器历史定位、断点清除和自动续读开关。
- 根据可用宽度和表格内容切换对比列、逐行卡片、故障展开和固定首列的整表。打印保留全部字段。
- 新增跟随系统外观。原有亮暗偏好继续有效，换色保留正文、代码、实验和图形状态。

## 导读与模型架构七章

- 重新编写 00 和 00B，沿请求 A 核算新增、重放、验证与实际提交，比较三份等长的教学时间线。
- 第一篇按前向、注意力、专家路由、条件记忆、残差混合、推测原理和运行时组织。保留原文件入口，282 个旧小节地址映射到对应的新内容。
- 统一证据标记、FlashMLA 版本和 Wide-EP 分母。基准导入区分工作负载和拓扑，前缀恢复区分新增与重放。新增回归命令见 README。

## 八个交互实验室

- 统一工作负载、并行组与容量口径。保存、恢复、对照与参数链接兼容离线阅读，保留原有实验室入口与 S1–S16 深链。
- 修复 FP8 行长、每副本并发、EP 与 ENP 分摊、草稿共享专家和主机查表字节。结构变化不再用固定系数推测实际吞吐。
- 新增 Benchmark 双运行导入、六个 PTX 小实验、场景追踪、DualPipeV 流水线与训推一致性诊断。回归命令见 README。

## 附录 A–F 工程实战手册

- 36 篇正文、导读及附录。六条学习路线、配对评测、配置表、12 个故障案例、24 道题与发布验收单各自可独立访问。
- 原手册的 46 个小节地址转向新位置，附录 B 保留前五节地址。Lab 4 与附录 C 共用 62 个变量的定义、默认值、说明与调用入口。
- 复查预填充与解码窗口、ENP 分片、专家取整、编译等待、图捕获前提和曲线缓存清理。新增 CPU 复算、源码与浏览器检查。

## 第五篇重构

- 该版全书 32 篇。原 18、19 章的文件名和旧小节书签继续可用，正文分为 18–18C 与 19–19E。
- 新增分布式训练、异步后训练与训推数值验收的独立导读。交互练习区分固定源码回放与教学数据，配套脚本和复算口径见 README。
- 更新全书导航、参考索引、实验室与附录 Q13–Q18。

## 五版本量化演进总表（历史快照）

| 指标 | v1.0（首版基线） | v2.0（Infra 深度强化） | v3.0（离线交互门户） | v4.0（终版实检发布） | **v5.0（全栈闭环终版）** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 教材文档数（`textbook/*.md`） | 18 | 18 | 18 | 19（+ 实战附录） | **22**（`00B` + `18` + `19` + 附录） |
| 正文总行数 | 11,801 | 13,989 | 13,989 | 14,589 | **15,565** |
| 正文总体积（`textbook/`） | 1.19 MiB | 1.51 MiB | 1.51 MiB | 1.59 MiB | **1.73 MiB** |
| 锁定官方仓库数 | 18 | 18 | 18 | 18 | **21**（+`deepseek-recipe`/`DualPipe`/`smallpond`） |
| GitHub/HF 永久链接总数（`audit` 口径） | 1,225 | 1,465 | 1,465 | 1,666 | **1,821** |
| 永久链接死链 / 越界行号 | 0 | 0 | 0 | 0 | **0** |
| SHA 不一致 / 未知仓库告警 | 0 | 0 | 0 | 0 | **0** |
| 相对跨章链接错误（含 `README.md`） | 37 | 2 | 2 | 0 | **0** |
| Mermaid 图块数（静态隐患） | 32（0） | 32（0） | 32（0） | 33（0） | **43（0）** |
| 精绘交互式 SVG 架构蓝图 | — | — | — | — | **11 张**（`arch_diagrams.js`） |
| 跨章疑似旧口径 / 串代命中 | 1 | 0 | 0 | 0 | **0** |
| 位 / 字节级 ASCII 内存布局图 | 0 | 42 | 42 | 42+ | **49** |
| 60 秒速查卡覆盖率 | 1 / 18 | 18 / 18 | 18 / 18 | 18 / 18（+ 附录） | **21 / 21**（含 `00B/18/19`） |
| 排障 / 精读 Playbook 覆盖率 | 3 / 18 | 18 / 18 | 18 / 18 | 18 / 18（+ 附录） | **21 / 21**（含 `00B/18/19`） |
| 离线交互门户数据体积 | — | — | 1.86 MiB | 1.96 MiB | **2.09 MiB**（6 大实验室 + 176 术语） |
| 全量 `DEEPINFER_*` 环境变量覆盖 | 分散章节 | 分散章节 | 62/62（Lab 4） | 附录全景表 62/62 | **附录全景表 62/62 + 18 道推演题** |
| 证据分级标签总数 | 2,537 | 2,868 | 2,868 | 2,937 | **3,293**（A:1,805 / B:846 / C:210 / D:286 / U:146） |

---

## v5.0 — 全栈闭环终版发布（Phase 3：训练架构、DSec、1–100 控长、异步后训练/OPD 与 18 题实战手册）（2026-12-21）

- **新增 [`textbook/19_训练架构与异步后训练基础设施.md`](./textbook/19_训练架构与异步后训练基础设施.md)**（435 行 / 46.4 KB）：
  - **三优化器解耦（`§2.5 & Alg. 1`）**：`Muon / Head-wise Muon`、`Sinkhorn-Balanced Momentum`（`K=11, τ=10⁻³, γ=0.18, 5× Engram LR`，为 `196.61B` Engram 表省去 ~`732.45 GiB` FP32 二阶矩 `[D]`）与 `AdamW`，并逐行导读 `TileKernels` 的 `engram_sinkhorn_cuda.py`（融合行归一化与确定性 per-CTA 列统计，`use_pdl=False` 规避 `≥2 μs` 回退）；
  - **多模态与分布式训练（`§3.1 & §4`）**：SigLIP 双 `AllGather` 全掩盖重叠、解耦 ViT 三阶段并行、Balanced Image Sharding 带宽判据（$N$ 约去）、CSA2 `Shadow Indexers` + `Pipeline Payload Extensions` 对照 `DualPipe`/`DualPipeV`（`dualpipev.py` 逐行导读）、`smallpond` `7:1` 混比 + `best-fit packing`（`≤10⁻⁴`）+ `45T / 64K→1M@34T` 课表；
  - **DSec 百万沙箱 & `1–100` 可控推理强度（`§5.1.3–5.1.4 & Appendix C`）**：Scale Units + 松弛最终一致性 Placement、Sub-NUMA 分区将单机并发容器从 `~1,000` 提至 `>2,500`、`SCHED_IDLE` + Core Scheduling、AppArmor/eBPF 防 Reward Hacking；严格推导指数惩罚 $k(b)$ 下的仿射最优长度律并回扣 `deepseek-recipe/dsv41.rs`（`50/75/100`）；
  - **异步后训练 / `>40` 教师全词表 OPD & `§6` 局限性（`§5.2 & §6`）**：Colocated 时分复用、Sample-level Dispatch、Concatenated Routing-Replay、Length Bias / Off-Policy Staleness 治理、任意 Token 边界抢占持久化（零重 Prefill），并闭环 `DeepInfer` 五处 `DEEPINFER_BATCH_INVARIANT=1`（+ `MTP_VARLEN=0`）；
- **新增第 11 张精绘交互 SVG 蓝图 `ch19-async-rl-dsec-opd`**（`docs/arch_diagrams.js`）：双 Tab 覆盖「异步后训练与 `>40` 教师 OPD 闭环」与「DSec 三层隔离 & `1–100` 指数惩罚曲线」；
- **升级 [`textbook/附录_AI_Infra工程实战手册.md`](./textbook/附录_AI_Infra工程实战手册.md)**：推演题从 **12 道扩至 18 道**（新增 `Q13–Q18` 覆盖 Phase 2/3 全部核心推导），上线前红线检查表升至 **12 项必检**；
- **术语表与总控收官**：`textbook/17_源码索引与参考资料.md` 术语表新增 `G. 训练栈、优化器与异步后训练` 8 项（阅读门户悬浮术语卡升至 **176 条**）；生成审计报告 [`reports/audit_v5.0.md`](./reports/audit_v5.0.md)（全部硬性门禁清零）。

---

## v5.0-Phase2 — 官方代码仓「最后一公里」全链路补全（2026-12-21）

- **锁仓规模从 18 仓扩至 21 仓**（原有 18 仓 SHA 冻结不变）：新增 `deepseek-recipe@935817c6`、`DualPipe@030ce432`、`smallpond@52ecc5e4`；
- **新增 [`textbook/18_协议层多模态与约束解码全链路.md`](./textbook/18_协议层多模态与约束解码全链路.md)**：打通 `deepseek-recipe` 五 Crate 协议归一化 / `reasoning_effort (50/75/100)` / `<｜DSML｜>` 与 Grounding 流式状态机、`SharedTorchMemoryPool (8 GiB)` 零拷贝视觉池、`XGrammarCompiler`（`CVE-2025-32381` 防护）与双端 `apply_token_bitmask_tl` + `prepare_sample.cpp`；
- **补强第 `09 / 11 / 14` 章**：补齐 `tilelang_ops` CUDA（34）vs Ascend（33，共有 31）双端并排解剖、`FlopsEstimator` / `InputMetadata` / `ProfileServer` / `StatsLogger` 胶水层、`DeepJIT` / `DeepEP-Ascend` / `DeepGEMM-Ascend` 双栈对照，以及 `DualPipe`/`DualPipeV` 与 `smallpond` 前瞻；
- **阅读器集成第 10 张精绘蓝图 `ch18-protocol-multimodal-xgrammar`**，新增「第五篇 · 协议层、多模态与训练栈」，升级版本号至 `v5.0-p2`。

---

## v5.0-Phase1 — 全栈因果骨架、统一解剖标本与交互门户跃迁（2026-12-21）

- **新增 [`textbook/00B_全栈因果地图与单请求解剖标本.md`](./textbook/00B_全栈因果地图与单请求解剖标本.md)**：
  - 建立 **10 条全栈因果传导链（`C1–C10`）**（顶层业务/SLO/RL 约束 → 模型设计 → 引擎调度 → 算子/PTX 指令 → 破坏雪崩后果）；
  - 确立全书唯一 **128K 多模态 Agent 解剖标本（`S1–S16`）**（`120K` 3FS 命中 + `1,024` ViT + `7K` 新输入 → `EP64, B_d=64, nextn=3, τ=3.25`、`t_step=11.52 ms`）与单步微秒级瀑布账本 + 10 条核心 **ADR（Why X Instead of Y）**；
- **全书 01–17 章统一植入「系统定位锚（Macro ↔ Micro）」**：每章开头显式标出全栈 5 层坐标、上下游章节、关联因果链、128K 标本账单与反事实雪崩后果；
- **修复 `Cmd/Ctrl+K` 6KB 截断检索 Bug**：移除 `build_site.py` 的 `plain_snip[:6000]` 截断，改为前端按 H2/H3/H4 建立 **100% 全文小节索引**，支持多关键词、`<mark>` 高亮并点击直达目标小节锚点（含闪光提示）；
- **阅读门户三大宏观↔微观交互升级**：
  - 右侧栏新增可折叠 **「系统定位雷达（Zoom-Out Minimap）」**（5 层高亮、上下游穿梭、因果链徽章与 Lab 5 直达）；
  - 新增 **Lab 5 · 单请求 / 单 Token 全栈步进追踪器**（Prefill 128K 与 Decode EP64 双工况、自动播放、Micro/Macro 双视图与源码永久链接）；
  - 新增 **Lab 6 · 因果约束图谱 & 反事实沙盘**（8 个架构开关实时推演 Global KV、3FS 落盘、EP64/EP4 HBM、相对吞吐与 RL 批不变性）；
  - 新增正文 **术语 / 环境变量 / PTX 悬浮速查卡**（自动解析第 17 章 68 项术语 + 62 个 `DEEPINFER_*` + 核心符号，共 **168 条**）；
- **可移植审计脚本**：修复 `sources/audit_textbook.py` 硬编码旧路径，自动兼容本地仓库与 `repos/` 镜像回退，生成 [`reports/audit_v5.0-p1.md`](./reports/audit_v5.0-p1.md)；
- **纯代码精绘交互原理蓝图引擎（`docs/arch_diagrams.js`）**：为第 `02 / 03 / 04 / 06 / 12` 章重构全部 9 张核心架构图（2D CED 悬崖、CSA2 两级漏斗、MoE 选权解耦、Engram 跨 14 层预取时序、mHC `20d→10d` RAW 依赖对比、FlashMLA SM90 vs SM100 TMEM + 5 角色并发流水、KV 双物种分流、3FS `vnext` 旁路与 `11→10` 削尾），暗/亮双主题自适应，支持 `Mermaid 简图` 懒渲染切换与灯箱全屏；
- **ASCII 布局图等宽网格矢量 SVG 渲染器 + 3 个交互微模型升级**：修复 12 章 ASCII 框线对齐并渲染为响应式矢量 SVG（支持 `原文本/矢量图` 切换与灯箱），并补强 `engram-mhc`（24 槽位 + 图像哨兵拦截）、`flashmla-layout`（4 段 `V41_FP4` vs `V41 FP8` 字节对齐对照）、`kv-3fs-ec`（首轮 `11→10` vs 第 12 盘补读 + `32K–1M` 容量滑块）；
- **第 01 章 `§6.5` 升级**：由 `DeepInfer vs HF 参考实现` 重构为 `DeepInfer vs vLLM V1 vs SGLang` 8 维生产引擎对照（完整保留 16 条 DeepInfer 永久源码链接，HF 语义差异收敛至 `§9.1`）。

---

## v4.0 — 真实渲染质检、工程实战附录与终版发布（2026-12-19）

- **新增 [`textbook/附录_AI_Infra工程实战手册.md`](./textbook/附录_AI_Infra工程实战手册.md)**（600 行 / 87.3 KB）：
  - 三大角色（推理引擎与调度 / GPU Kernel 与 PTX / 分布式通信与存储）7 天冲刺 + 30 天深入源码精读 Checklist；
  - 由 `python3.12` 自动解析 `repos/DeepInfer/deepinfer/environ.py` 生成 **62/62 全量 `DEEPINFER_*` 环境变量全景速查表**（精确类型、默认值、行号永久链接与硬约束说明）；
  - **12 道硬核 AI Infra 工程推演与架构实战题**（含源码锚点与数学推导解答）+ 10 项上线红线检查表 + 1 张全角色学习路径 Mermaid 图。
- **真实引擎全量渲染质检**：
  - 使用 Node + `jsdom` + 真实 `mermaid.parse()` 核验全部 **33/33 张 Mermaid 架构图（0 错误）**；
  - 使用 Node + 真实 `katex.renderToString(..., {throwOnError: true})` 核验全部 **160 个块级 + 1,008 个行内公式（0 错误）**；
  - 通过 DOM 端到端冒烟测试修复 `site/app.js` 内联代码 `` `[A]` `` 证据徽章着色逻辑，实测 19 章侧边栏、4 大实验室、Cmd+K 搜索、暗/亮主题切换零异常。
- **终版审计归档**：生成 [`reports/audit_v4.0.md`](./reports/audit_v4.0.md)，全部硬性门禁清零。

## v3.0 — 离线交互式阅读门户与 4 大 AI Infra 工程实验室（2026-12-19）

- 新增确定性构建器 [`scripts/build_site.py`](./scripts/build_site.py) 与一键启动脚本 [`open_reader.sh`](./open_reader.sh)。
- 本地化全部前端依赖至 `site/vendor/`（`marked`、`katex` 含 62 个本地字体、`mermaid`、`highlight.js` 双主题与 9 语言包），数据打包至 `site/data/book_data.js`（零外网 CDN、双击 `file://` 无 CORS 即可运行）。
- 构建三栏工程阅读器（`site/index.html`、`site/app.css`、`site/app.js`）：暗/亮双主题、阅读进度持久化、滚动监听 TOC、证据等级过滤高亮、代码一键复制与长码折叠、Mermaid 滚轮缩放/拖拽/SVG 导出灯箱、`Cmd/Ctrl+K` 全栈搜索。
- 内嵌 4 大交互式 AI Infra 工程实验室：**40+3 层架构解剖器**、**KV Cache & 显存预算计算器**、**Roofline & P:D 最优配比推演器**、**`DEEPINFER_*` 环境变量 & PTX 速查工作台**。
- 审计归档：[`reports/audit_v3.0.md`](./reports/audit_v3.0.md)。

## v2.0 — 全书精度校准与 AI Infra 三大硬核模块升级（2026-12-19）

- **跨章链接与口径清零**：修复 `audit_v1.0.md` 检出的 Wave 1（第 01–05 章）全部 34 条跨章相对文件名偏差；修正第 06 章 `pybind11` 否定句触发的审计误报；修复 `sources/audit_textbook.py` 代码围栏配对正则 Bug。
- **统一 Wave 2 源码实证口径**：`FlashMLA` 仅限 SM100/SM103 + `dav-3510`（已移除 SM90）与 `STABLE_TORCH_LIBRARY`、`DeepEP V2.6` 统一 NCCL GIN (`GDAKI`)（V2.5 已移除 V1/NVSHMEM/IBGDA）、`DeepSelect` 随机块序阈值筛选 + SMEM Radix-Select、`DeepInfer` 命名映射（`YOCO=CED`、`DFlash=DSpark`）。
- **18/18 章全面植入三大 AI Infra 工程师专属模块**：
  1. 章首「**Infra 工程师 60 秒速查卡（Architecture Cheat Sheet）**」；
  2. **42 幅位/字节级 ASCII/Unicode 盒绘内存与硬件布局图**（含 `288B` FP4 Main KV、`68B` Indexer K、`528B` SWA、`264B` Engram、`227 KiB` FlashMLA SMEM / `512` 列 TMEM、`UTCCP 4×32`、`TokenLayout` / `WQEBB`、`dp4a` nibble `hit_mask`、三段共享 Graph 时间线、`128-tok` Paged Block、`3FS ChunkEngine`、SM100 存储层级、Zigzag CP、双平台对数 Roofline 等）；
  3. **「线上排障、性能剖析与源码精读路线（Debug, Profiling & Reading Playbook）」**。
- 审计归档：[`reports/audit_v2.0.md`](./reports/audit_v2.0.md)。

## v1.0 — 一手资料建库与全书 18 章首版基线（2026-12-19）

- 浅克隆全部 **17 个官方 GitHub 仓库**，提取 **51 页 `DeepSeek_V41_Tech_Report.pdf`** 全文与目录索引，下载 `HF:DeepSeek-V4.1-Flash` 及 5 个对比模型配置/README，锁定精确 Commit SHA 至 [`sources/commits.json`](./sources/commits.json)。
- 完成全部 **18 章**（`00`–`17`）与总入口 [`README.md`](./README.md) 编写，总计 `11,801` 行、`1,225` 条 GitHub/HF 永久链接 **0 死链、0 越界行号、0 SHA 告警**，覆盖全部 **15 张必配核心架构图**。
- 首次全量自动化审计归档：[`reports/audit_v1.0.md`](./reports/audit_v1.0.md)。
