# 教材全量自动化审计报告（v1.0）

## 1. 总览指标

- 收录 `textbook/*.md` 文件数：**18**（标准 18 章缺失：**0**）
- 正文总行数：**11,801**
- 正文总字符数：**994,951**
- 正文总大小：**1.19 MiB**
- GitHub/HF 永久链接总数：**1225**
- 永久链接错误（死链/越界行号）：**0**
- SHA 不一致/未知仓库告警：**0**
- 相对跨章链接错误：**37**
- Mermaid 图块总数：**32**（静态初筛隐患：**0**）
- LaTeX 闭合/裸 `$` 隐患：**0**
- 跨章疑似旧口径命中：**1**
- 字节/位级 ASCII 内存布局图：**0**
- v2.0 速查卡覆盖：**1/18**
- v2.0 排障/精读手册覆盖：**3/18**
- 证据标签汇总：`[A]=1464`, `[B]=645`, `[C]=144`, `[D]=168`, `[U]=116`

## 2. 分章明细表

| 文件 | 行数 | KB | 链接 | 链错 | Mermaid | 布局图 | 证据标签 | 10节检查 | 速查卡 | 排障手册 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :---: | :---: |
| `textbook/00_总览与技术地图.md` | 421 | 39.2 | 12 | 0 | 3 | 0 | A:43 B:27 C:3 D:18 U:11 | ✓ | — | — |
| `textbook/01_DeepSeek模型架构.md` | 658 | 64.9 | 53 | 0 | 1 | 0 | A:69 B:50 C:1 D:10 U:1 | ✓ | — | — |
| `textbook/02_CED与Attention.md` | 682 | 65.2 | 79 | 0 | 2 | 0 | A:25 B:29 C:9 D:4 U:2 | ✓ | — | — |
| `textbook/03_MoE与专家路由.md` | 617 | 61.4 | 68 | 0 | 1 | 0 | A:53 B:22 C:10 D:2 U:2 | ✓ | — | — |
| `textbook/04_Engram与mHC.md` | 774 | 68.2 | 32 | 0 | 2 | 0 | A:121 B:36 C:6 D:25 U:4 | ✓ | — | — |
| `textbook/05_DSpark推测解码.md` | 769 | 76.7 | 72 | 0 | 1 | 0 | A:41 B:16 C:15 D:11 U:4 | ✓ | — | — |
| `textbook/06_FlashMLA源码.md` | 823 | 67.9 | 43 | 0 | 1 | 0 | A:78 B:12 C:3 D:1 U:3 | ✓ | — | — |
| `textbook/07_DeepGEMM源码.md` | 530 | 60.6 | 87 | 0 | 1 | 0 | A:43 B:18 C:3 D:1 U:3 | ✓ | — | — |
| `textbook/08_DeepEP源码.md` | 831 | 74.4 | 75 | 0 | 1 | 0 | A:67 B:27 C:5 D:1 U:2 | ✓ | — | — |
| `textbook/09_TileLang与TileKernels.md` | 599 | 62.2 | 49 | 0 | 3 | 0 | A:99 B:1 C:4 D:19 U:2 | ✓ | — | — |
| `textbook/10_DeepSelect源码.md` | 626 | 56.2 | 47 | 0 | 3 | 0 | A:92 B:18 C:5 D:7 U:3 | ✓ | — | — |
| `textbook/11_DeepInfer推理引擎.md` | 766 | 76.8 | 61 | 0 | 2 | 0 | A:101 B:30 C:6 D:1 U:8 | ✓ | — | — |
| `textbook/12_KVCache与存储系统.md` | 610 | 59.4 | 55 | 0 | 2 | 0 | A:64 B:59 C:11 D:4 U:9 | ✓ | — | ✓ |
| `textbook/13_GPU硬件执行原理.md` | 655 | 78.8 | 109 | 0 | 1 | 0 | A:104 B:25 C:13 D:1 U:10 | ✓ | — | — |
| `textbook/14_分布式推理与通信.md` | 572 | 60.8 | 77 | 0 | 1 | 0 | A:78 B:78 C:9 D:1 U:8 | ✓ | — | ✓ |
| `textbook/15_性能分析与Benchmark.md` | 600 | 59.0 | 17 | 0 | 3 | 0 | A:15 B:59 C:7 D:34 U:6 | ✓ | — | — |
| `textbook/16_技术演进与横向比较.md` | 417 | 47.6 | 26 | 0 | 2 | 0 | A:110 B:69 C:18 D:18 U:23 | ✓ | — | — |
| `textbook/17_源码索引与参考资料.md` | 851 | 139.0 | 263 | 0 | 2 | 0 | A:260 B:68 C:15 D:9 U:14 | ✓ | ✓ | ✓ |
| `README.md` | 63 | 5.8 | 0 | 0 | 0 | 1 | A:1 B:1 C:1 D:1 U:1 | ✓ | — | ✓ |

## 3. 15 张核心架构图覆盖

- ✓ **图 1**：DeepSeek-V4.1-Flash 整体架构图
- ✓ **图 2**：CED 数据流图
- ✓ **图 3**：MoE 路由与专家通信图
- ✓ **图 4**：DSA / CSA2 Attention 计算图
- ✓ **图 5**：FlashMLA Kernel 执行图
- ✓ **图 6**：DeepGEMM Tensor Core 计算图
- ✓ **图 7**：DeepEP 通信图
- ✓ **图 8**：Engram 数据读取图
- ✓ **图 9**：mHC 数据流图
- ✓ **图 10**：DSpark 执行图
- ✓ **图 11**：DeepInfer 软件架构图
- ✓ **图 12**：Prefill/Decode 分离部署图
- ✓ **图 13**：KV Cache 生命周期图
- ✓ **图 14**：GPU Kernel 执行时序图
- ✓ **图 15**：端到端请求时序图

## 5. 永久链接错误

- 无（0 条）。

## 6. SHA 告警

- 无（0 条）。

## 7. 相对链接错误（共 37 条）

- textbook/01_DeepSeek模型架构.md: 相对链接失效 `./03_CSA2与FP4_KV缓存.md`
- textbook/01_DeepSeek模型架构.md: 相对链接失效 `./05_SinglePass_mHC与Engram.md`
- textbook/01_DeepSeek模型架构.md: 相对链接失效 `./06_DSpark投机解码与量化.md`
- textbook/01_DeepSeek模型架构.md: 相对链接失效 `./03_CSA2与FP4_KV缓存.md`
- textbook/01_DeepSeek模型架构.md: 相对链接失效 `./04_MoE与负载均衡.md`
- textbook/01_DeepSeek模型架构.md: 相对链接失效 `./05_SinglePass_mHC与Engram.md`
- textbook/01_DeepSeek模型架构.md: 相对链接失效 `./06_DSpark投机解码与量化.md`
- textbook/02_CED与Attention.md: 相对链接失效 `./01_总览与演进.md`
- textbook/02_CED与Attention.md: 相对链接失效 `./03_mHC与Engram.md`
- textbook/02_CED与Attention.md: 相对链接失效 `./04_MoE与负载均衡.md`
- textbook/02_CED与Attention.md: 相对链接失效 `./05_底层Kernel库.md`
- textbook/02_CED与Attention.md: 相对链接失效 `./06_DeepInfer推理引擎.md`
- textbook/02_CED与Attention.md: 相对链接失效 `./07_DSpark投机解码.md`
- textbook/03_MoE与专家路由.md: 相对链接失效 `./07_DSpark投机解码.md`
- textbook/03_MoE与专家路由.md: 相对链接失效 `./02_注意力机制与CED.md`
- textbook/03_MoE与专家路由.md: 相对链接失效 `./04_mHC残差连接.md`
- textbook/03_MoE与专家路由.md: 相对链接失效 `./09_底层通信与算子库.md`
- textbook/03_MoE与专家路由.md: 相对链接失效 `./07_DSpark投机解码.md`
- textbook/03_MoE与专家路由.md: 相对链接失效 `./10_DeepInfer端到端推理系统.md`
- textbook/03_MoE与专家路由.md: 相对链接失效 `./02_注意力机制与CED.md`
- textbook/03_MoE与专家路由.md: 相对链接失效 `./04_mHC残差连接.md`
- textbook/03_MoE与专家路由.md: 相对链接失效 `./07_DSpark投机解码.md`
- textbook/03_MoE与专家路由.md: 相对链接失效 `./09_底层通信与算子库.md`
- textbook/03_MoE与专家路由.md: 相对链接失效 `./10_DeepInfer端到端推理系统.md`
- textbook/04_Engram与mHC.md: 相对链接失效 `./03_MoE与MegaMoE.md`
- textbook/04_Engram与mHC.md: 相对链接失效 `./01_整体架构与参数全景.md`
- textbook/04_Engram与mHC.md: 相对链接失效 `./02_CED与CSA2稀疏注意力.md`
- textbook/04_Engram与mHC.md: 相对链接失效 `./05_DSpark投机解码.md`
- textbook/04_Engram与mHC.md: 相对链接失效 `./06_DeepEP通信与EPD分离.md`
- textbook/05_DSpark推测解码.md: 相对链接失效 `./04_Engram条件记忆与FP4_KV缓存.md`
- textbook/05_DSpark推测解码.md: 相对链接失效 `./02_CSA2与层级稀疏索引器.md`
- textbook/05_DSpark推测解码.md: 相对链接失效 `./03_SinglePass_mHC与DeepSeekMoE.md`
- textbook/05_DSpark推测解码.md: 相对链接失效 `./06_DeepInfer推理引擎与并行调度.md`
- textbook/05_DSpark推测解码.md: 相对链接失效 `./07_TileLang与核心算子库.md`
- README.md: 相对链接失效 `./CHANGELOG.md`
- README.md: 相对链接失效 `./site/index.html`
- README.md: 相对链接失效 `./textbook/附录_AI_Infra工程实战手册.md`

## 8. Mermaid 静态语法隐患

- 无（0 条）。

## 9. LaTeX 公式隐患

- 无（0 条）。

## 10. 疑似跨章旧口径/串代命中（共 1 条，需人工复核）

- textbook/06_FlashMLA源码.md: [FlashMLA误称pybind11绑定] `FlashMLA **不使用 pybind11`
