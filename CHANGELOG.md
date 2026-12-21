# 版本演化日志（CHANGELOG）

> 《DeepSeek-V4.1-Flash 全栈架构与底层推理系统源码导读教材》面向 AI Infra 工程师的四版本持续优化记录。
> 每版均保留自动化审计报告，所有源码链接锁定 [`sources/commits.md`](./sources/commits.md) 中的精确 Commit SHA。

## 四版本量化演进总表

| 指标 | v1.0（首版基线） | v2.0（Infra 深度强化） | v3.0（离线交互门户） | v4.0（终版实检发布） |
| :--- | ---: | ---: | ---: | ---: |
| 教材文档数（`textbook/*.md`） | 18 | 18 | 18 | **19**（+ 实战附录） |
| 正文总行数 | 11,801 | 13,989 | 13,989 | **14,589** |
| 正文总体积（`textbook/`） | 1.19 MiB | 1.51 MiB | 1.51 MiB | **1.59 MiB** |
| GitHub/HF 永久链接总数 | 1,225 | 1,465 | 1,465 | **1,666** |
| 永久链接死链 / 越界行号 | 0 | 0 | 0 | **0** |
| SHA 不一致 / 未知仓库告警 | 0 | 0 | 0 | **0** |
| 相对跨章链接错误（含 `README.md`） | 37 | 2 | 2 | **0** |
| Mermaid 图块数（静态隐患） | 32（0） | 32（0） | 32（0） | **33（0）** |
| 真实 `mermaid.parse()` 校验通过 | — | — | — | **33 / 33（0 错误）** |
| 真实 KaTeX 公式解析校验 | — | — | 153+952（0 错误） | **160+1008（0 错误）** |
| 跨章疑似旧口径 / 串代命中 | 1 | 0 | 0 | **0** |
| 位 / 字节级 ASCII 内存布局图 | 0 | 42 | 42 | **42+** |
| 60 秒速查卡覆盖率 | 1 / 18 | **18 / 18** | **18 / 18** | **18 / 18**（+ 附录） |
| 排障 / 精读 Playbook 覆盖率 | 3 / 18 | **18 / 18** | **18 / 18** | **18 / 18**（+ 附录） |
| 离线交互式阅读门户与 4 大实验室 | — | — | **已上线（1.86 MiB）** | **已含附录（1.96 MiB）** |
| 全量 `DEEPINFER_*` 环境变量覆盖 | 分散章节 | 分散章节 | 自动解析 62/62（Lab 4） | **附录全景表 62/62 + Lab 4** |
| 证据分级标签总数 | 2,537 | 2,868 | 2,868 | **2,937**（A:1,673 / B:724 / C:181 / D:223 / U:136） |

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
