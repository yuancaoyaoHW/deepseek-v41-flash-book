#!/usr/bin/env python3
"""Deterministic builder for the offline DeepSeek-V4.1-Flash AI Infra Reader Portal.

Reads single-source-of-truth files:
  - textbook/*.md
  - sources/commits.json
  - sources/hf_v41_flash/config.json
  - repos/DeepInfer/deepinfer/environ.py

Outputs:
  - site/data/book_data.js  (window.DEEPSEEK_BOOK_DATA, zero CORS for file:// & http://)
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
import shutil
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEXTBOOK = ROOT / "textbook"
SOURCES = ROOT / "sources"
DOCS_DIR = ROOT / "docs"
DOCS_DATA = DOCS_DIR / "data"
SITE_DIR = ROOT / "site"
ENVIRON_PY = ROOT / "repos" / "DeepInfer" / "deepinfer" / "environ.py"
ENVIRON_SNAPSHOT = SOURCES / "deepinfer_environ.json"
CONFIG_JSON = SOURCES / "hf_v41_flash" / "config.json"
COMMITS_JSON = SOURCES / "commits.json"

PART_DEFS = [
    ("overview", "总览与因果骨架", [
        "00_总览与技术地图.md",
        "00B_全栈因果地图与单请求解剖标本.md",
    ]),
    ("part1", "第一篇 · 模型架构篇", [
        "01_DeepSeek模型架构.md",
        "02_CED与Attention.md",
        "03_MoE与专家路由.md",
        "04_Engram与mHC.md",
        "05_DSpark推测解码.md",
    ]),
    ("part2", "第二篇 · 底层算子库源码篇", [
        "06_FlashMLA源码.md",
        "07_DeepGEMM源码.md",
        "08_DeepEP源码.md",
        "09_TileLang与TileKernels.md",
        "10_DeepSelect源码.md",
    ]),
    ("part3", "第三篇 · 引擎、存储、硬件与分布式", [
        "11_DeepInfer推理引擎.md",
        "12_KVCache与存储系统.md",
        "13_GPU硬件执行原理.md",
        "14_分布式推理与通信.md",
    ]),
    ("part4", "第四篇 · 性能、演进与全栈索引", [
        "15_性能分析与Benchmark.md",
        "16_技术演进与横向比较.md",
        "17_源码索引与参考资料.md",
    ]),
    ("part5", "第五篇 · 协议层、多模态与训练栈", [
        "18_协议层多模态与约束解码全链路.md",
        "19_训练架构与异步后训练基础设施.md",
    ]),
    ("appendix", "附录 · 工程实战手册", [
        "附录_AI_Infra工程实战手册.md",
    ]),
]

SYSTEM_LAYERS = [
    {"id": "L0", "short": "L0 全局/索引", "title": "全局地图、因果链与源码索引", "color": "#8b9ab0"},
    {"id": "L1", "short": "L1 模型架构", "title": "模型算法与数学结构 (01–05)", "color": "#3b82f6"},
    {"id": "L2", "short": "L2 算子/编译", "title": "底层算子库与 TileLang (06–10)", "color": "#a855f7"},
    {"id": "L3", "short": "L3 引擎/存储", "title": "DeepInfer 引擎与 3FS 存储 (11–12)", "color": "#06b6d4"},
    {"id": "L4", "short": "L4 硬件/分布式", "title": "GPU/NPU 微架构、通信与基准 (13–16)", "color": "#10b981"},
]

CHAPTER_SYSTEM_META = {
    "00_总览与技术地图": {
        "layerId": "L0",
        "role": "全书参数账本、五层算子依赖图、版本纠偏与 15 图总目",
        "upstream": [],
        "downstream": ["00B_全栈因果地图与单请求解剖标本", "01_DeepSeek模型架构", "17_源码索引与参考资料"],
        "causalChains": ["C1", "C2", "C3", "C6", "C7", "C8"],
        "traceSteps": ["S1", "S5", "S6", "S13", "S14"],
        "ripple": "若跳过版本纠偏，易将 Hopper SM90 / NVSHMEM / V3 参数错套到当前生产栈。",
    },
    "00B_全栈因果地图与单请求解剖标本": {
        "layerId": "L0",
        "role": "10 条全栈因果传导链、128K 统一解剖标本、单步微秒瀑布账本与 10 条 ADR",
        "upstream": ["00_总览与技术地图"],
        "downstream": ["01_DeepSeek模型架构", "06_FlashMLA源码", "11_DeepInfer推理引擎", "15_性能分析与Benchmark"],
        "causalChains": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10"],
        "traceSteps": ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S12", "S13", "S14", "S15", "S16"],
        "ripple": "脱离统一标本与因果链精读底层代码，极易只见树木不见森林、误判优化 ROI。",
    },
    "01_DeepSeek模型架构": {
        "layerId": "L1",
        "role": "551.88B 骨干 + 196.61B Engram + 40L CED + ViT + DSpark 全景",
        "upstream": ["00_总览与技术地图", "00B_全栈因果地图与单请求解剖标本"],
        "downstream": ["02_CED与Attention", "03_MoE与专家路由", "04_Engram与mHC", "05_DSpark推测解码"],
        "causalChains": ["C1", "C3", "C7"],
        "traceSteps": ["S3", "S5", "S10"],
        "ripple": "混淆 40L CED 与 V3 Decoder-Only 会导致 KV、显存与 Prefill 算力全盘算错。",
    },
    "02_CED与Attention": {
        "layerId": "L1",
        "role": "CED 非对称切分、CSA2 三模式跨层复用、FP4 890 B/tok 与 SWA Bounded Replay",
        "upstream": ["01_DeepSeek模型架构"],
        "downstream": ["06_FlashMLA源码", "10_DeepSelect源码", "12_KVCache与存储系统"],
        "causalChains": ["C1", "C2", "C4"],
        "traceSteps": ["S6", "S7", "S12", "S13"],
        "ripple": "退回全层 FP8 独立 KV 使 128K Global KV 暴涨 ~29×；KEEP_TOKENS 不足破坏回溯采样。",
    },
    "03_MoE与专家路由": {
        "layerId": "L1",
        "role": "384 MXFP4 + 1 FP8、sqrtsoftplus/noaux_tc 与 EPLB/LPLB 三级均衡",
        "upstream": ["01_DeepSeek模型架构"],
        "downstream": ["07_DeepGEMM源码", "08_DeepEP源码", "14_分布式推理与通信"],
        "causalChains": ["C6"],
        "traceSteps": ["S14"],
        "ripple": "取消无辅损偏置与 EPLB 将引发热点专家 Incast 与 EP64 尾延迟雪崩。",
    },
    "04_Engram与mHC": {
        "layerId": "L1",
        "role": "L1/L14 196.61B Engram 48 素数查表与 Single-Pass/Mega-mHC (10d)",
        "upstream": ["01_DeepSeek模型架构"],
        "downstream": ["07_DeepGEMM源码", "08_DeepEP源码", "09_TileLang与TileKernels"],
        "causalChains": ["C3", "C5"],
        "traceSteps": ["S4", "S15"],
        "ripple": "误开 FORCE_GPU_STORAGE 直接多占 ~183 GiB OOM；L1/L14 误进 Mega-mHC 破坏语义。",
    },
    "05_DSpark推测解码": {
        "layerId": "L1",
        "role": "3L 纯 SWA 草稿头、Markov (rank=256) 与置信度动态变长验证",
        "upstream": ["01_DeepSeek模型架构"],
        "downstream": ["11_DeepInfer推理引擎", "15_性能分析与Benchmark"],
        "causalChains": ["C7", "C9"],
        "traceSteps": ["S10", "S11", "S16"],
        "ripple": "关闭 DSpark 使单步有效产出跌至 1/3.25，吞吐重挫 ~55%–65%。",
    },
    "06_FlashMLA源码": {
        "layerId": "L2",
        "role": "SM100/SM103 稀疏注意力核、FP4 反量化、TMEM 与 STABLE_TORCH_LIBRARY",
        "upstream": ["02_CED与Attention", "10_DeepSelect源码"],
        "downstream": ["11_DeepInfer推理引擎", "13_GPU硬件执行原理"],
        "causalChains": ["C1", "C8"],
        "traceSteps": ["S13"],
        "ripple": "误用 SM90/pybind11 直接编译失败；PDL 路径误开 __ldg 引发静默脏读。",
    },
    "07_DeepGEMM源码": {
        "layerId": "L2",
        "role": "tcgen05 + UTCCP、FP8/FP4 1D1D、Mega-MoE/Mega-mHC 与 DeepJIT 编译运行时",
        "upstream": ["03_MoE与专家路由", "04_Engram与mHC"],
        "downstream": ["11_DeepInfer推理引擎", "13_GPU硬件执行原理"],
        "causalChains": ["C5", "C6", "C8"],
        "traceSteps": ["S14", "S15"],
        "ripple": "UTCCP 缩放未预转置或 SMEM Ring 计数失配将导致数值错或核内死锁。",
    },
    "08_DeepEP源码": {
        "layerId": "L2",
        "role": "DeepEP V2.6 NCCL GIN (GDAKI)、Hybrid Dispatch 与单边 RDMA engram_fetch",
        "upstream": ["03_MoE与专家路由", "04_Engram与mHC"],
        "downstream": ["14_分布式推理与通信"],
        "causalChains": ["C3", "C6", "C10"],
        "traceSteps": ["S4", "S14"],
        "ripple": "NCCL_GIN_TYPE!=3 或缺 PCI_ATOMIC_MODE=4 会导致建链失败与 Tail 阻塞。",
    },
    "09_TileLang与TileKernels": {
        "layerId": "L2",
        "role": "TileLang DSL→TIR→CUDA/Ascend 编译管线与双后端融合小算子",
        "upstream": ["02_CED与Attention", "03_MoE与专家路由", "04_Engram与mHC"],
        "downstream": ["11_DeepInfer推理引擎", "14_分布式推理与通信"],
        "causalChains": ["C5", "C8", "C10"],
        "traceSteps": ["S7", "S8", "S11", "S14", "S15"],
        "ripple": "拆分融合小算子回 PyTorch 会重新引入 Launch 气泡与 HBM 重复读写。",
    },
    "10_DeepSelect源码": {
        "layerId": "L2",
        "role": "随机块序阈值预筛 + SMEM Radix-Select + v3_cluster 16-CTA 归约",
        "upstream": ["02_CED与Attention"],
        "downstream": ["06_FlashMLA源码", "13_GPU硬件执行原理"],
        "causalChains": ["C4"],
        "traceSteps": ["S12"],
        "ripple": "退回全量排序或关闭 --ftz=false 会击穿尾延迟或破坏 Top-K 索引正确性。",
    },
    "11_DeepInfer推理引擎": {
        "layerId": "L3",
        "role": "重 C++ 轻 Python、ZOS 零开销调度、三段共享 CUDA Graph 与确定性采样",
        "upstream": ["05_DSpark推测解码", "06_FlashMLA源码", "07_DeepGEMM源码", "09_TileLang与TileKernels"],
        "downstream": ["12_KVCache与存储系统", "14_分布式推理与通信"],
        "causalChains": ["C2", "C7", "C8", "C9"],
        "traceSteps": ["S1", "S6", "S9", "S16"],
        "ripple": "关闭 ZOS/Graph 暴露数百 μs CPU 气泡；误改 slot 0 或 replay_done 引发竞态。",
    },
    "12_KVCache与存储系统": {
        "layerId": "L3",
        "role": "BlockManager/StateBlock 双轨管理、128-tok 页块与 3FS vnext 持久化",
        "upstream": ["02_CED与Attention", "11_DeepInfer推理引擎"],
        "downstream": ["14_分布式推理与通信", "15_性能分析与Benchmark"],
        "causalChains": ["C1", "C2"],
        "traceSteps": ["S2", "S8"],
        "ripple": "StateBlock 切片错位引发前缀 HIT 首 token 发散；慢盘读放大 TTFT 长尾。",
    },
    "13_GPU硬件执行原理": {
        "layerId": "L4",
        "role": "SM100/SM103 五流异步流水线、真实 PTX 原语与 8 大反优化陷阱",
        "upstream": ["06_FlashMLA源码", "07_DeepGEMM源码", "10_DeepSelect源码"],
        "downstream": ["15_性能分析与Benchmark"],
        "causalChains": ["C1", "C4", "C5", "C6", "C8"],
        "traceSteps": ["S12", "S13", "S14", "S15"],
        "ripple": "忽略寄存器零 Spill 门禁或 SW128 布局会因溢出与 Bank Conflict 丢失大半吞吐。",
    },
    "14_分布式推理与通信": {
        "layerId": "L4",
        "role": "EPD 分离部署、DP+EP64 vs TP、ShmBroadcast 与 SM100/950DT 拓扑绑核",
        "upstream": ["08_DeepEP源码", "11_DeepInfer推理引擎", "12_KVCache与存储系统"],
        "downstream": ["15_性能分析与Benchmark"],
        "causalChains": ["C6", "C8", "C10"],
        "traceSteps": ["S9", "S14"],
        "ripple": "1-KV-head 硬上纯 TP64 或缺 NUMA/IB SL 隔离会导致通信掩盖失效。",
    },
    "15_性能分析与Benchmark": {
        "layerId": "L4",
        "role": "Roofline 建模、官方 Pareto 像素标定、SM100 vs Ascend 950DT 与 P:D 配比",
        "upstream": ["11_DeepInfer推理引擎", "12_KVCache与存储系统", "13_GPU硬件执行原理", "14_分布式推理与通信"],
        "downstream": ["16_技术演进与横向比较", "附录_AI_Infra工程实战手册"],
        "causalChains": ["C6", "C10"],
        "traceSteps": ["S5", "S13", "S14"],
        "ripple": "忽视 EP4/EP8 条件差异或脱离 Roofline 拐点调 Batch 将误判集群配比。",
    },
    "16_技术演进与横向比较": {
        "layerId": "L4",
        "role": "V1→V4.1-Flash (-1214) 437× KV 演进与通用推理引擎 11 维对比",
        "upstream": ["01_DeepSeek模型架构", "15_性能分析与Benchmark"],
        "downstream": ["17_源码索引与参考资料"],
        "causalChains": ["C1", "C6", "C10"],
        "traceSteps": ["S6", "S13"],
        "ripple": "混用代际规格或轻信未公开 V4.1-Pro 传闻会导致架构选型失真。",
    },
    "17_源码索引与参考资料": {
        "layerId": "L0",
        "role": "18 仓库锁定 Commit SHA 总表、238+ 条源码跳转索引与 68 项术语表",
        "upstream": ["00_总览与技术地图", "00B_全栈因果地图与单请求解剖标本"],
        "downstream": ["附录_AI_Infra工程实战手册"],
        "causalChains": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10"],
        "traceSteps": [],
        "ripple": "脱离 40 位 Commit SHA 查源码将遭遇快速迭代仓库的行号漂移。",
    },
    "18_协议层多模态与约束解码全链路": {
        "layerId": "L3",
        "role": "deepseek-recipe 协议归一化、8 GiB 多模态零拷贝池、XGrammar 约束解码与 DSML 流式状态机",
        "upstream": ["00B_全栈因果地图与单请求解剖标本", "01_DeepSeek模型架构", "05_DSpark推测解码"],
        "downstream": ["09_TileLang与TileKernels", "11_DeepInfer推理引擎", "14_分布式推理与通信"],
        "causalChains": ["C3", "C5", "C8", "C9"],
        "traceSteps": ["S1", "S3", "S16"],
        "ripple": "XGrammar 无上限缓存将触发 DoS OOM（CVE-2025-32381）；缺失共享内存池会导致多图 IPC 拖爆 TTFT。",
    },
    "19_训练架构与异步后训练基础设施": {
        "layerId": "L4",
        "role": "三优化器(Muon/Sinkhorn/AdamW)、45T+64K→1M 预训练、DSec 百万沙箱、1–100 指数惩罚与异步 RL/OPD",
        "upstream": ["00B_全栈因果地图与单请求解剖标本", "01_DeepSeek模型架构", "04_Engram与mHC", "14_分布式推理与通信", "18_协议层多模态与约束解码全链路"],
        "downstream": ["09_TileLang与TileKernels", "11_DeepInfer推理引擎", "12_KVCache与存储系统", "15_性能分析与Benchmark", "附录_AI_Infra工程实战手册"],
        "causalChains": ["C3", "C8", "C9"],
        "traceSteps": ["S4", "S14", "S16"],
        "ripple": "Engram 强上 AdamW 多占 ~732 GiB 二阶矩；异步 RL 关闭 BATCH_INVARIANT 将放大 off-policy 概率漂移。",
    },
    "附录_AI_Infra工程实战手册": {
        "layerId": "L0",
        "role": "三大角色 7/30 天精读路线、62/62 环境变量表、18 道推演题与 12 项上线红线",
        "upstream": ["15_性能分析与Benchmark", "17_源码索引与参考资料", "18_协议层多模态与约束解码全链路", "19_训练架构与异步后训练基础设施"],
        "downstream": [],
        "causalChains": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10"],
        "traceSteps": [],
        "ripple": "跳过上线前红线检查表极易误触 `BATCH_INVARIANT` / `FORCE_GPU_STORAGE` / XGrammar DoS 等线上雷区。",
    },
}

CAUSAL_CHAINS = [
    {
        "id": "C1",
        "title": "72h Agent 前缀复用 → FP4 890 B/tok",
        "topConstraint": "多轮 Agent 72h 前缀缓存与 3FS ~100 PiB SSD 成本/带宽墙",
        "modelMechanism": "CED 20+20 + CSA2 4 源层 (2.5 槽/tok) + FP4 E2M1 Main KV (去全局 scale)",
        "engineMechanism": "3FS 10+2 EC 法定人数读 + GDR 直写 HBM + 128-tok Paged Block (114,048 B)",
        "kernelPtx": "FlashMLA V41_FP4 extra_k_cache + PRMT scale 广播 + SW128 消 Bank Conflict",
        "rippleFailure": "退回全层 FP8 独立 KV 使 Global KV 暴涨 ~29×，击穿 HBM 与 3FS",
        "chapters": ["02_CED与Attention", "06_FlashMLA源码", "12_KVCache与存储系统"],
    },
    {
        "id": "C2",
        "title": "SWA 零落盘 → Bounded Replay",
        "topConstraint": "SWA 局部窗口全量落盘会瞬间耗尽 SSD 写带宽与寿命",
        "modelMechanism": "SWA (W=128, 528 B/tok/layer) 与 Global KV 彻底解耦",
        "engineMechanism": "SWA Bounded Replay (KEEP_TOKENS=140)，SSD 写 0 B，仅存 Enc 20L 边界 1.35 MiB/seq",
        "kernelPtx": "StateBlock stored/dropped 切片 + clip_prefix TileLang 索引映射",
        "rippleFailure": "KEEP_TOKENS < 128 + MAX_BACKTRACKING 导致回溯采样行缺失或静默精度崩塌",
        "chapters": ["02_CED与Attention", "11_DeepInfer推理引擎", "12_KVCache与存储系统"],
    },
    {
        "id": "C3",
        "title": "196B 记忆外置 → Engram RDMA 预取",
        "topConstraint": "196.61B 静态事实知识堆入 FFN 会爆 HBM 且浪费激活算力",
        "modelMechanism": "L1/L14 挂载 Engram（48 素数分桶，FP8 183.11 GiB + SF 5.72 GiB）",
        "engineMechanism": "主表常驻 CPU Host DRAM，利用仅依赖 Token ID 特性在 L0 前提前异步预取",
        "kernelPtx": "DeepEP engram_fetch 单边 RDMA GET；L1/L14 因干预绕过 Mega-mHC",
        "rippleFailure": "误开 FORCE_GPU_STORAGE 多占 ~183 GiB OOM；NCCL_GIN_TYPE!=3 停顿等网卡",
        "chapters": ["04_Engram与mHC", "08_DeepEP源码"],
    },
    {
        "id": "C4",
        "title": "1M 稀疏选块 → DeepSelect v3_cluster",
        "topConstraint": "1M 上下文全层全序列打分 Top-512 导致 Indexer 退化为 O(L²)",
        "modelMechanism": "层级稀疏索引器：L20 产 2048×8 候选池，L24/28/32/36 池内重打分",
        "engineMechanism": "DEEPINFER_INDEX_ATTN_MEMORY_LIMIT 控制显存峰值并分块索引调度",
        "kernelPtx": "伪随机段长 512 预筛 + dp4a nibble hit_mask + sink 槽 256 + 16-CTA DSMEM 归约",
        "rippleFailure": "改全量 Radix Sort 导致长上下文尾延迟剧烈抖动，抵消稀疏注意力收益",
        "chapters": ["02_CED与Attention", "10_DeepSelect源码", "13_GPU硬件执行原理"],
    },
    {
        "id": "C5",
        "title": "4 路残差访存墙 → Single-Pass Mega-mHC",
        "topConstraint": "hc_mult=4 残差流每层重复读写 5120×4 激活撞 HBM 带宽墙",
        "modelMechanism": "Single-Pass mHC 混合系数前移，访存理论下界从 20d 压至 10d",
        "engineMechanism": "除 L1/L14 外 38 层全部走融合 Mega-mHC，避免独立小算子发射",
        "kernelPtx": "DeepGEMM sm100_mega_mhc_inference (6-WG) + TileKernels pre_big_fuse (96 线程)",
        "rippleFailure": "拆回非融合算子显著增加 HBM 往返与 Launch 开销，压缩 Decode 小批吞吐",
        "chapters": ["04_Engram与mHC", "07_DeepGEMM源码", "09_TileLang与TileKernels"],
    },
    {
        "id": "C6",
        "title": "Decode 内存墙 → Wide-EP64 + Mega-MoE",
        "topConstraint": "低批量 Decode 算术强度极低，TP64 会将 1-KV-head 复制 64 份",
        "modelMechanism": "384 MXFP4 路由专家 + 1 FP8 共享 + Top-6 sqrtsoftplus/noaux_tc",
        "engineMechanism": "Attention DP + MoE Wide-EP64 + EPLB/LPLB 动态冗余均衡",
        "kernelPtx": "DeepGEMM Mega-MoE (tcgen05/UTCCP) + DeepEP V2.6 NCCL GIN GDAKI",
        "rippleFailure": "退回 EP8 官方实测 B=64 降 -19.5%、B=8 降 -27.9%；无 EPLB 热点拖垮尾延迟",
        "chapters": ["03_MoE与专家路由", "07_DeepGEMM源码", "08_DeepEP源码", "14_分布式推理与通信"],
    },
    {
        "id": "C7",
        "title": "Decode 带宽摊薄 → DSpark 变长校验",
        "topConstraint": "每步固定读 ~14 GB 权重，只产 1 token 导致带宽利用率极低",
        "modelMechanism": "DSpark 3L 纯 SWA 草稿头 (14.23B, 128/3) + Markov 头 (rank=256)",
        "engineMechanism": "MTPInfoPool + 动态置信度变长验证 (block_size=5, τ≈3.25)",
        "kernelPtx": "三段顺序共享 CUDA Graph + schedule_mtp_varlen GPU 排序 remap",
        "rippleFailure": "关闭 DSpark 使单步有效产出跌至 1/3.25，吞吐重挫 ~55%–65%",
        "chapters": ["05_DSpark推测解码", "11_DeepInfer推理引擎"],
    },
    {
        "id": "C8",
        "title": "消除 Host 气泡 → ZOS + PDL + DeepJIT",
        "topConstraint": "微秒级 Kernel 间隙暴露 Python 调度与 Launch 气泡",
        "modelMechanism": "—（纯系统层与编译器协同）",
        "engineMechanism": "重 C++ 轻 Python、ZOS 乐观推进、ShmBroadcast 无锁环与 CopyStreams",
        "kernelPtx": "PDL griddepcontrol（禁用 __ldg）+ DeepJIT 模板特化与零 Spill 门禁",
        "rippleFailure": "退回同步 Python 调度暴露数百 μs 气泡；PDL 误开 __ldg 引发静默脏读",
        "chapters": ["07_DeepGEMM源码", "09_TileLang与TileKernels", "11_DeepInfer推理引擎", "13_GPU硬件执行原理"],
    },
    {
        "id": "C9",
        "title": "RL 训推数值一致 → BATCH_INVARIANT",
        "topConstraint": "异步 RL Rollout 与回归测试要求批大小变化不改变输出 token",
        "modelMechanism": "无偏拒绝采样、rms_norm_eps=1e-20、swiglu_limit=10.0",
        "engineMechanism": "DEEPINFER_BATCH_INVARIANT=1 五处协同生效，强互斥禁用 MTP_VARLEN",
        "kernelPtx": "固定归约顺序、确定性 Split-KV 与采样核路径（仅 NVIDIA）",
        "rippleFailure": "忽略互斥约束会引发浮点加法顺序漂移，破坏 RL 训推对齐",
        "chapters": ["05_DSpark推测解码", "11_DeepInfer推理引擎", "附录_AI_Infra工程实战手册"],
    },
    {
        "id": "C10",
        "title": "异构双平台极限 → SM100 vs Ascend 950DT",
        "topConstraint": "多厂商加速卡 Ridge Point 差异悬殊（562.5 vs 216.3 FLOP/B）",
        "modelMechanism": "统一量化与算子契约，不绑定单一指令集",
        "engineMechanism": "EPD 分离独立定标 EP4/EP8 与 P:D 卡数配比",
        "kernelPtx": "TileLang 双后端 + DeepEP-Ascend (UBMEM/URMA) + 2×UE8M0 int16",
        "rippleFailure": "硬套 SM100 参数至 950DT 会触发 FIX-pipe 99% 饱和或 HBM 争用",
        "chapters": ["08_DeepEP源码", "09_TileLang与TileKernels", "14_分布式推理与通信", "15_性能分析与Benchmark"],
    },
]


def build_request_traces(commits: dict) -> dict:
    def gh(repo: str, path: str) -> str:
        c = commits.get(repo, {})
        blob_base = c.get("blob_base", "").rstrip("/")
        if blob_base:
            return f"{blob_base}/{path}"
        url = c.get("remote_url", "").rstrip("/")
        sha = c.get("commit", "")
        if not url or not sha:
            return ""
        return f"{url}/blob/{sha}/{path}"

    prefill = [
        {
            "id": "S1", "phase": "Prefill", "title": "请求准入与前缀哈希匹配",
            "layerId": "L3", "chapterId": "11_DeepInfer推理引擎", "tensorShape": "131,072 token IDs",
            "dtype": "int32", "memoryIo": "元数据查表 (~KB)", "latencyShare": "<0.5% [D]",
            "hardwareUnit": "CPU Host (C++ Scheduler)", "sourceRepo": "DeepInfer",
            "sourcePath": "csrc/engine/scheduler.hpp#L715-L782",
            "sourceUrl": gh("DeepInfer", "csrc/engine/scheduler.hpp#L715-L782"),
            "microDetail": "C++ BlockManager 按 128-tok 块计算前缀哈希链，确认 122,880 tok (960 块) 命中 3FS，剩余 8,192 tok（1,024 图 + 7,168 文本）分配物理槽位并跳过槽位 0 dummy。",
            "macroRole": "决定本次 Prefill 究竟要重算 128K 还是只算 8K，是 72h Agent 缓存经济性的第一道闸门（C1/C8）。",
        },
        {
            "id": "S2", "phase": "Prefill", "title": "3FS 10+2 EC 法定人数读 + GDR 换入",
            "layerId": "L3", "chapterId": "12_KVCache与存储系统", "tensorShape": "960 × 114,048 B 块",
            "dtype": "FP4 E2M1 + MXFP4", "memoryIo": "读 104.30 MiB Global + 1.35 MiB SWA", "latencyShare": "~2% (可与计算重叠) [D]",
            "hardwareUnit": "RDMA NIC → HBM3e (GDR)", "sourceRepo": "3FS",
            "sourcePath": "src/client/kvcache/KvCacheRead.cc#L747-L820",
            "sourceUrl": gh("3FS", "src/client/kvcache/KvCacheRead.cc#L747-L820"),
            "microDetail": "KvCacheRead 按 10+2 纠删码发起“读 11 取先到 10”以消除单盘长尾，经 GPUDirect RDMA 直接写入 GPU HBM，完全绕开低效 CPU memcpy。",
            "macroRole": "以 890 B/tok 极低体积在 ~2 ms 量级唤醒 120K 历史记忆，使长程 Agent 首响成本骤降一个数量级（C1/C2）。",
        },
        {
            "id": "S3", "phase": "Prefill", "title": "DeepSeek-ViT 原生多模态编码",
            "layerId": "L1", "chapterId": "01_DeepSeek模型架构", "tensorShape": "1 图 → [1,024, 5,120]",
            "dtype": "BF16", "memoryIo": "视觉权重 ~0.49B (~1.0 GB)", "latencyShare": "独立 E 池 / 小占比 [D]",
            "hardwareUnit": "SM100 Tensor Core (ViT 32L)", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/models/vision_encoder/vit.py#L33-L151",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/models/vision_encoder/vit.py#L33-L151"),
            "microDetail": "动态分辨率切片经 14×14 patch、2D-RoPE、3×3 downsample 与双层 MLP Projector 压为 1,024 个视觉 token 并拼入主干嵌入序列。",
            "macroRole": "在 EPD 分离架构中作为独立弹性 E 端执行，避免重图片流量阻塞纯文本 Prefill 批调度（C10）。",
        },
        {
            "id": "S4", "phase": "Prefill", "title": "L0 前 Engram 单边 RDMA 异步预取",
            "layerId": "L2", "chapterId": "08_DeepEP源码", "tensorShape": "8,192 × 48 素数哈希槽",
            "dtype": "FP8 E4M3 + UE8M0 SF", "memoryIo": "CPU DRAM 随机 GET (~264 B/row)", "latencyShare": "与 L0 重叠隐藏 [D]",
            "hardwareUnit": "NIC GIN GDAKI ← Host DRAM", "sourceRepo": "DeepEP",
            "sourcePath": "deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L54-L255",
            "sourceUrl": gh("DeepEP", "deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L54-L255"),
            "microDetail": "因 N-gram 哈希仅依赖 token ID，Warp 专职化内核在 L0 计算前通过 NCCL GIN 单边 RDMA GET 从 183.11 GiB Host DRAM 异步拉取 L1/L14 嵌入行。",
            "macroRole": "把原本必爆 B200 显存的 196.61B 记忆外置到廉价 DRAM，并用提前预取把跨机延迟隐藏在主干计算里（C3）。",
        },
        {
            "id": "S5", "phase": "Prefill", "title": "Causal Encoder L0–L19 主干前向 (8B)",
            "layerId": "L1", "chapterId": "01_DeepSeek模型架构", "tensorShape": "[8,192, 4, 5,120]",
            "dtype": "FP8 / MXFP4 MoE", "memoryIo": "EP4 路由权 67.24 GiB/GPU", "latencyShare": "~85%+ Prefill 主耗时 [D]",
            "hardwareUnit": "SM100 tcgen05 + NVLink/RDMA", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/models/decoder_layer.py#L48-L239",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/models/decoder_layer.py#L48-L239"),
            "microDetail": "L0–L1 纯 SWA，L2–L19 按 r=2 压缩（Full 源层 L2/8/14）。L1/L14 融合 Engram 查表且绕过 Mega-mHC，其余层走 Single-Pass mHC (10d) 与 MXFP4 MoE。",
            "macroRole": "仅用全模型一半激活参数 (~8B/tok) 完成新输入 8,192 tok 的全部因果表征构建，奠定 TTFT 减半基础（C1/C3/C5）。",
        },
        {
            "id": "S6", "phase": "Prefill", "title": "L20 Global KV 投影与 YoCo 截断",
            "layerId": "L1", "chapterId": "02_CED与Attention", "tensorShape": "8,192 → 仅保留末尾 140 tok",
            "dtype": "BF16 → FP4 E2M1", "memoryIo": "产 L20 Global KV + 2048×8 候选池", "latencyShare": "~2% [D]",
            "hardwareUnit": "SM100 Tensor Core + TileLang", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/models/v4_modules/yoco.py#L14-L144",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/models/v4_modules/yoco.py#L14-L144"),
            "microDetail": "L20 独占生成供全部 Decoder 层复用的 r=1 Global KV 与共享候选块池 (2048×8)；随即 clip_prefix 丢弃前 8,052 tok，仅留末尾 140 tok 进 Decoder。",
            "macroRole": "实现 Prefill 计算量骤降 98.3% (140/8,192) 的关键剪刀口，使 8B Prefill 与 16B Decode 解耦（C1/C2）。",
        },
        {
            "id": "S7", "phase": "Prefill", "title": "Decoder L20–L39 SWA Bounded Replay",
            "layerId": "L2", "chapterId": "09_TileLang与TileKernels", "tensorShape": "[140, 4, 5,120]",
            "dtype": "FP8 / MXFP4", "memoryIo": "仅重放 140 tok (1.71%)", "latencyShare": "~5% [D]",
            "hardwareUnit": "SM100 + TileLang swa_index", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/layers/tilelang_ops/cuda/swa_index.py#L8-L73",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/layers/tilelang_ops/cuda/swa_index.py#L8-L73"),
            "microDetail": "基于 KEEP_TOKENS=140 >= 128 + MAX_BACKTRACKING 重建 Decoder 20 层局部滑动窗口状态，完全无需从 SSD 读回旧 Decoder SWA。",
            "macroRole": "用 0.67 GF/tok 极小重放成本换取 SSD SWA 写入彻底归零（C2）。",
        },
        {
            "id": "S8", "phase": "Prefill", "title": "量化落盘 + 首 Token 采样 + 移交 Decode",
            "layerId": "L3", "chapterId": "12_KVCache与存储系统", "tensorShape": "1,024 块 (111.38 MiB)",
            "dtype": "FP4 E2M1 + MXFP4 + UE8M0", "memoryIo": "异步写回 3FS (SWA=0 B)", "latencyShare": "~1% (异步) [D]",
            "hardwareUnit": "TileLang store_kv + RDMA", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py#L29-L239",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py#L29-L239"),
            "microDetail": "将新增 8,192 tok 的 Global KV 按 288B+68B 格式写入 128-tok 页块，异步刷入 3FS 并把 Enc 20L 边界 1.35 MiB 留存 DRAM，随后产出首 token 移交 EP64 Decode 池。",
            "macroRole": "完成 Prefill→Decode 解耦移交并沉淀新增前缀供下一轮 Agent 对话瞬间复用（C1/C2/C10）。",
        },
    ]

    decode = [
        {
            "id": "S9", "phase": "Decode", "title": "ZOS 乐观推进与 SHM 无锁广播",
            "layerId": "L3", "chapterId": "11_DeepInfer推理引擎", "tensorShape": "B_d=64 元数据结构体",
            "dtype": "C++ struct / int32", "memoryIo": "POSIX SHM 环形槽 (<1 MB)", "latencyShare": "~2% (200 μs 尾同步) [D]",
            "hardwareUnit": "CPU Host + CUDA Graph", "sourceRepo": "DeepInfer",
            "sourcePath": "csrc/engine/zos.cpp#L1-L307",
            "sourceUrl": gh("DeepInfer", "csrc/engine/zos.cpp#L1-L307"),
            "microDetail": "CPU 在 GPU 执行第 N 步 Graph 时并行打包第 N+1 步输入，并通过 ShmBroadcast 无锁广播至本地 Worker；仅余极短 Graph 重放间隔与同步栅栏。",
            "macroRole": "彻底抹平 Python 调度气泡，保证 11.52 ms 单步墙钟几乎 100% 留给 GPU 计算与通信（C8）。",
        },
        {
            "id": "S10", "phase": "Decode", "title": "DSpark 3L 纯 SWA 草稿 + Markov 头",
            "layerId": "L1", "chapterId": "05_DSpark推测解码", "tensorShape": "B_d=64, block_size=5",
            "dtype": "BF16 / MXFP4 (14.23B)", "memoryIo": "3L 草稿权 (0.95B 激活)", "latencyShare": "~12% (~1,400 μs) [D]",
            "hardwareUnit": "SM100 (Draft CUDA Graph)", "sourceRepo": "DeepSpec",
            "sourcePath": "deepspec/modeling/dspark/markov_head.py#L93-L284",
            "sourceUrl": gh("DeepSpec", "deepspec/modeling/dspark/markov_head.py#L93-L284"),
            "microDetail": "利用主模型 L37–L39 隐藏特征经 3 层纯 SWA + 128/3 MoE 草稿头与低秩 rank=256 Markov 转移头并行吐出候选草稿及置信度。",
            "macroRole": "以 ~12% 额外耗时换取平均 τ≈3.25× 单步 token 产出，大幅摊薄主干 14.27 GB 权重带宽（C7）。",
        },
        {
            "id": "S11", "phase": "Decode", "title": "变长 MTP 置信度排序与 remap",
            "layerId": "L2", "chapterId": "05_DSpark推测解码", "tensorShape": "MTPInfoPool [B_d, 5]",
            "dtype": "fp32 prob / int32 idx", "memoryIo": "片上 GPU 驻留状态", "latencyShare": "~1–2% [D]",
            "hardwareUnit": "SM100 (TileLang 核)", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py#L15-L110",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py#L15-L110"),
            "microDetail": "在 GPU 端对置信度做累乘排序并动态分配每个请求的校验长度；若开启 DEEPINFER_BATCH_INVARIANT=1，本路径被强制互斥禁用。",
            "macroRole": "避免把主模型验证算力浪费在低置信度尾草稿上，同时严格守护 RL 确定性边界（C7/C9）。",
        },
        {
            "id": "S12", "phase": "Decode", "title": "CSA2 Indexer 打分 + DeepSelect Top-512",
            "layerId": "L2", "chapterId": "10_DeepSelect源码", "tensorShape": "16,384 候选 → Top-512",
            "dtype": "MXFP4 Indexer / BF16", "memoryIo": "68 B/slot 索引 K 读压", "latencyShare": "~10% (~1,150 μs) [D]",
            "hardwareUnit": "SM100 16-CTA Cluster DSMEM", "sourceRepo": "DeepSelect",
            "sourcePath": "csrc/cuda_kernels/v3_cluster/topk_select.cuh#L57-L69",
            "sourceUrl": gh("DeepSelect", "csrc/cuda_kernels/v3_cluster/topk_select.cuh#L57-L69"),
            "microDetail": "采用伪随机段长 512 阈值扫描 + dp4a nibble hit_mask + sink 槽 256 免分支 ATOMS.INC，16-CTA 通过 DSMEM 归约输出 Top-512。",
            "macroRole": "将 1M 长上下文的深层注意力索引复杂度解耦到固定 2048×8 候选池内，杜绝尾延迟爆炸（C4）。",
        },
        {
            "id": "S13", "phase": "Decode", "title": "FlashMLA 40L 稀疏解码 + FP4 反量化",
            "layerId": "L2", "chapterId": "06_FlashMLA源码", "tensorShape": "64Q / 1KV, d=512, k=512",
            "dtype": "FP4 E2M1 → BF16/TMEM", "memoryIo": "仅读 Top-512 × 288 B/层", "latencyShare": "~19% (~2,200 μs) [D]",
            "hardwareUnit": "SM100 tcgen05 + TMEM + TMA", "sourceRepo": "FlashMLA",
            "sourcePath": "csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L45-L742",
            "sourceUrl": gh("FlashMLA", "csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L45-L742"),
            "microDetail": "3/4-Warpgroup 特化流水线从 extra_k_cache 读取 V41_FP4，借助 PRMT scale 广播、cvt.rn.bf16x2 与 SW128 写回消除 Bank Conflict，末段执行 Split-KV LSE Combine。",
            "macroRole": "把原本不可能装下或读完的 128K×B64 KV 解码压进 ~2.2 ms 预算内（C1/C8）。",
        },
        {
            "id": "S14", "phase": "Decode", "title": "Mega-MoE + Wide-EP64 NCCL GIN 通信",
            "layerId": "L2", "chapterId": "07_DeepGEMM源码", "tensorShape": "B=64×τ, 384+1 专家 Top-6",
            "dtype": "MXFP4 路由 / FP8 共享", "memoryIo": "单卡权重 4.20 GiB + 5,376 B 报文", "latencyShare": "~42% (~4,840 μs) [D]",
            "hardwareUnit": "tcgen05/UTCCP + NVLink/GDAKI", "sourceRepo": "DeepGEMM",
            "sourcePath": "deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L22-L85",
            "sourceUrl": gh("DeepGEMM", "deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L22-L85"),
            "microDetail": "Persistent Mega-MoE 将 Dispatch/Grouped GEMM/Combine 融合在单核内，利用 UTCCP 4×32 预转置 scale 与 DeepEP GDAKI 单边发包掩盖 EP64 All-to-All。",
            "macroRole": "Decode 单步最大关键路径块（~42%）：优化本模块 10% 可直降整机 TPOT ~4.2%（C6/C10）。",
        },
        {
            "id": "S15", "phase": "Decode", "title": "Single-Pass Mega-mHC 残差流融合",
            "layerId": "L2", "chapterId": "07_DeepGEMM源码", "tensorShape": "[B×τ, 4, 5,120]",
            "dtype": "BF16 / FP8", "memoryIo": "理论下界 10d (非 20d)", "latencyShare": "~10% (~1,150 μs) [D]",
            "hardwareUnit": "SM100 6-WG Persistent CTA", "sourceRepo": "DeepGEMM",
            "sourcePath": "deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L29-L180",
            "sourceUrl": gh("DeepGEMM", "deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh#L29-L180"),
            "microDetail": "除 L1/L14 绕过外，其余 38 层把 Post+Pre+Sinkhorn+RMSNorm+FP8 Cast 全部塞进持久化 Mega-mHC 核，避免 4 路残差多次往返 HBM。",
            "macroRole": "在不牺牲深层流形稳定性的前提下砍掉一半残差带宽墙（C5）。",
        },
        {
            "id": "S16", "phase": "Decode", "title": "目标并行校验、拒绝采样与异步回填",
            "layerId": "L3", "chapterId": "11_DeepInfer推理引擎", "tensorShape": "LM Head vocab=129,280",
            "dtype": "fp32 logits → int32 tokens", "memoryIo": "P50 发射 208 tok/GPU-step", "latencyShare": "~5% (~580 μs 含 S11) [D]",
            "hardwareUnit": "SM100 (Verify/Sample Graph)", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/layers/target_sampling.py#L470-L608",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/layers/target_sampling.py#L470-L608"),
            "microDetail": "在第三段 CUDA Graph 内执行无偏拒绝采样，确定接受长度（均值 τ≈3.25），通过 store_mtp_info 异步回写 Pinned Buffer 供 ZOS 下一轮修正与延迟释放。",
            "macroRole": "完成一次“推测-验证-提交”闭环，以 282 tok/s/u 的速度流式吐出推理与工具调用（C7/C9）。",
        },
    ]

    return {
        "prefill_128k": {
            "id": "prefill_128k",
            "label": "Prefill · 128K + 3FS 80% 命中 + ViT",
            "subtitle": "EP4DP4 SM100 · C=131,072 · 非命中 8,192 tok · yoco_clip=140 · 基准 103.8 ms (79,248 tok/s/GPU) [B]",
            "steps": prefill,
        },
        "decode_ep64": {
            "id": "decode_ep64",
            "label": "Decode · EP64 B_d=64 DSpark",
            "subtitle": "EP64DP64 SM100 · C=131,072 · nextn=3 (τ=3.25) · 官方基准 t_step=11.52 ms (18,003 tok/s/GPU) [B][D]",
            "steps": decode,
        },
    }


def parse_glossary_from_ch17() -> list[dict]:
    """Extract all 68 structured terms from Chapter 17 §7 Glossary tables."""
    ch17 = TEXTBOOK / "17_源码索引与参考资料.md"
    if not ch17.exists():
        return []
    text = ch17.read_text(encoding="utf-8")
    m = re.search(r"## 7\. 全书核心技术术语表.*?\n([\s\S]*?)\n---\s*\n+## 8\.", text)
    if not m:
        return []
    section = m.group(1)
    cat = "核心术语"
    out = []
    seen = set()
    for raw in section.splitlines():
        line = raw.strip()
        hm = re.match(r"^###\s+[A-F]\.\s+(.+?)(?:（\d+\s*项）)?$", line)
        if hm:
            cat = hm.group(1).strip()
            continue
        if not line.startswith("|") or line.startswith("| ---") or line.startswith("| #"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) < 6 or not cols[0].isdigit():
            continue
        raw_term, full_name, definition, formula, ch_links = cols[1], cols[2], cols[3], cols[4], cols[5]
        # Clean **Term**（中文说明） -> primary term + alias
        bm = re.match(r"^\*\*([^*]+)\*\*(?:（([^）]+)）)?", raw_term)
        if bm:
            primary = bm.group(1).strip()
            cn_sub = (bm.group(2) or "").strip()
        else:
            primary = re.sub(r"[*`]", "", raw_term).strip()
            cn_sub = ""
        aliases = [a for a in [cn_sub, full_name] if a and a.lower() != primary.lower()]
        # Split slash terms like "MXFP4 / FP4 E2M1" into extra lookup aliases
        if " / " in primary:
            for part in primary.split(" / "):
                if part.strip() and part.strip() not in aliases:
                    aliases.append(part.strip())
        chs = re.findall(r"\./([^\)\s#]+)\.md", ch_links)
        key = primary.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "key": key,
            "term": primary,
            "aliases": aliases,
            "fullName": full_name.replace("`", ""),
            "definition": definition,
            "formula": formula.replace("`", ""),
            "category": cat,
            "chapters": chs,
            "kind": "glossary",
        })
    return out


PTX_AND_KERNEL_TOKENS = [
    "tcgen05", "wgmma", "tma_gather4", "tma_load", "tma_store",
    "mbarrier", "setmaxnreg", "dp4a", "prmt", "lop3", "red.shared",
    "ATOMS.INC", "UTCCP", "SW128", "cvt.rn.bf16x2", "griddepcontrol",
    "cudaGridDependencySynchronize", "st.async.weak.shared::cluster",
    "ncclGin", "GDAKI", "STABLE_TORCH_LIBRARY", "V41_FP4_FORMAT",
    "FP4_INDEX_KV_FORMAT", "V41_FORMAT", "sqrtsoftplus", "noaux_tc",
    "Mega-mHC", "Mega-MoE", "Mega-Gate", "SWA Bounded Replay",
    "SpillCheckBuildExtension", "COMPACT_PER_JOB_CODE",
    "sm100_fp8_fp4_mega_moe_inference", "sm100_mega_mhc_inference",
    "sm100_bf16_mega_gate", "engram_fetch", "hybrid_dispatch",
    "per_block_cast_cuda", "pre_big_fuse_cuda", "prepare_cp_mirror",
    "shm_broadcast", "copy_streams", "MTPInfoPool", "BlockManager",
    "StateBlock", "ChunkEngine", "ReadQuorum", "zos.cpp",
]

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)
EVIDENCE_RE = re.compile(r"\[([ABCDU])\]")
GITHUB_RE = re.compile(r"https://(?:github\.com|huggingface\.co)/[^\s\)\]>\"']+")
ENV_RE = re.compile(r"\b(DEEPINFER_[A-Z0-9_]+|NCCL_GIN_[A-Z0-9_]+|DG_[A-Z0-9_]+|EP_[A-Z0-9_]+|TL_[A-Z0-9_]+)\b")


def extract_title(md: str, fallback: str) -> str:
    for line in md.splitlines():
        s = line.strip()
        if s.startswith("# "):
            return s[2:].strip()
    return fallback.replace(".md", "")


def short_label(filename: str) -> str:
    if filename.startswith("附录"):
        return "附录 · AI Infra 实战手册"
    base = filename.replace(".md", "")
    parts = base.split("_", 1)
    if len(parts) == 2 and re.match(r"^\d+[A-Z]?$", parts[0]):
        return f"{parts[0]} {parts[1]}"
    return base


def extract_environ_vars(deepinfer_commit: str) -> list[dict]:
    """Parse repos/DeepInfer/deepinfer/environ.py precisely via AST + line comments."""
    src = ENVIRON_PY.read_text(encoding="utf-8")
    lines = src.splitlines()
    tree = ast.parse(src)
    base_url = f"https://github.com/deepseek-ai/DeepInfer/blob/{deepinfer_commit}/deepinfer/environ.py"

    # Build line -> category map from `# -- Category --`
    line_cat = {}
    cur_cat = "General"
    for idx, line in enumerate(lines, 1):
        m = re.match(r"\s*#\s*--\s*(.+?)\s*--\s*$", line)
        if m:
            cur_cat = m.group(1).strip()
        line_cat[idx] = cur_cat

    out = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "envs":
            body = node.body
            i = 0
            while i < len(body):
                stmt = body[i]
                name = None
                kind = ""
                default = ""
                start_l = stmt.lineno
                end_l = getattr(stmt, "end_lineno", start_l)
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    name = stmt.targets[0].id
                    val_src = ast.get_source_segment(src, stmt.value) or ""
                    if val_src.startswith("EnvVar."):
                        m = re.match(r"EnvVar\.(\w+)\((.*)\)$", val_src, re.DOTALL)
                        if m:
                            kind = m.group(1)
                            args_s = m.group(2).strip()
                            if "default=" in args_s:
                                dm = re.search(r"default=([^,)]+)", args_s)
                                default = dm.group(1).strip() if dm else args_s
                            else:
                                default = {"int": "0", "float": "0.0", "bool": "False", "str": '""', "str_or_none": "None", "choice": "None"}.get(kind, "")
                            if kind == "choice":
                                cm = re.search(r"choices=(\([^)]+\))", args_s)
                                if cm:
                                    kind = f"choice {cm.group(1)}"
                        else:
                            kind = "custom"
                            default = val_src[:60]
                    else:
                        kind = "custom"
                        default = val_src.replace("\n", " ")[:90]
                elif isinstance(stmt, ast.FunctionDef) and stmt.decorator_list:
                    name = stmt.name
                    kind = "dynamic (@EnvVar)"
                    doc = ast.get_docstring(stmt) or ""
                    if name == "DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE":
                        default = "1.0"
                    elif name == "DEEPINFER_MAX_TOP_LOGPROBS":
                        default = "1024 (ceil8)"
                    else:
                        default = "see code"

                if name and name.startswith("DEEPINFER_"):
                    doc = ""
                    if isinstance(stmt, ast.FunctionDef):
                        doc = (ast.get_docstring(stmt) or "").replace("\n", " ")
                    elif i + 1 < len(body) and isinstance(body[i + 1], ast.Expr) and isinstance(body[i + 1].value, ast.Constant) and isinstance(body[i + 1].value.value, str):
                        doc = re.sub(r"\s+", " ", body[i + 1].value.value.strip())
                    out.append({
                        "name": name,
                        "category": line_cat.get(start_l, "General"),
                        "type": kind,
                        "default": default,
                        "doc": doc,
                        "line": start_l,
                        "end_line": end_l,
                        "url": f"{base_url}#L{start_l}" + (f"-L{end_l}" if end_l > start_l else ""),
                    })
                i += 1
    return out


def build_layer_architecture(cfg: dict) -> list[dict]:
    tc = cfg["text_config"]
    n_enc = tc["num_hidden_layers"] // 2
    n_total = tc["num_hidden_layers"]
    n_draft = tc["num_nextn_predict_layers"]
    cr = tc["compress_ratios"]
    kv_src = set(tc["kv_source_layer_ids"])
    idx_src = set(tc["index_source_layer_ids"])
    cand_src = tc["candidate_source_layer_id"]
    engram_layers = set(tc["engram_layer_ids"])
    dspark_targets = set(tc["dspark_target_layer_ids"])

    layers = []
    for l in range(len(cr)):
        ratio = cr[l]
        if l < n_enc:
            stage = "Causal Encoder"
        elif l < n_total:
            stage = "Decoder"
        else:
            stage = "DSpark Draft"

        if l >= n_total:
            csa_mode = "SWA-Only (Draft)"
            kv_from = l
            idx_from = None
            global_bytes = 0.0
        elif ratio == 0:
            csa_mode = "SWA-Only (Dense)"
            kv_from = l
            idx_from = None
            global_bytes = 0.0
        elif l in kv_src:
            csa_mode = "Full"
            kv_from = l
            idx_from = l
            global_bytes = (288.0 + 68.0) / ratio
        elif l in idx_src:
            csa_mode = "Reindex"
            # latest kv_source <= l
            kv_from = max(k for k in kv_src if k <= l)
            idx_from = l
            global_bytes = 0.0
        else:
            csa_mode = "Reuse"
            kv_from = max(k for k in kv_src if k <= l)
            idx_from = max(k for k in idx_src if k <= l)
            global_bytes = 0.0

        is_engram = l in engram_layers
        # Per Chapter 04: L1/L14 have hc_post_intervention -> bypass Mega-mHC
        mega_mhc = (l < n_total) and (not is_engram)
        layers.append({
            "id": l,
            "stage": stage,
            "compress_ratio": ratio,
            "csa_mode": csa_mode,
            "is_kv_source": l in kv_src,
            "is_index_source": l in idx_src,
            "is_candidate_source": l == cand_src,
            "kv_source": kv_from,
            "index_source": idx_from,
            "uses_candidate_pool": (l > cand_src and l < n_total and l in idx_src),
            "global_kv_bytes_per_tok": global_bytes,
            "engram": is_engram,
            "mega_mhc": mega_mhc,
            "dspark_target": l in dspark_targets,
            "experts": tc["dspark_n_routed_experts"] if l >= n_total else tc["n_routed_experts"],
            "topk": tc["dspark_num_experts_per_tok"] if l >= n_total else tc["num_experts_per_tok"],
            "shared_experts": tc["n_shared_experts"] if l < n_total else 0,
            "swa_window": tc["sliding_window"],
        })
    return layers


def main() -> int:
    commits = json.loads(COMMITS_JSON.read_text(encoding="utf-8"))
    cfg = json.loads(CONFIG_JSON.read_text(encoding="utf-8"))
    env_vars = extract_environ_vars(commits["DeepInfer"]["commit"]) if ENVIRON_PY.exists() else json.loads(ENVIRON_SNAPSHOT.read_text(encoding="utf-8"))
    if ENVIRON_PY.exists():
        ENVIRON_SNAPSHOT.write_text(json.dumps(env_vars, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    layers = build_layer_architecture(cfg)

    chapters = []
    search_index = []
    env_chapter_map: dict[str, set[str]] = {}
    ptx_chapter_map: dict[str, set[str]] = {}

    parts_out = []
    for part_id, part_title, fnames in PART_DEFS:
        ch_ids = []
        for fname in fnames:
            fpath = TEXTBOOK / fname
            if not fpath.exists():
                continue
            md = fpath.read_text(encoding="utf-8")
            cid = fname.replace(".md", "")
            title = extract_title(md, fname)
            headings = []
            for hm in HEADING_RE.finditer(md):
                lvl = len(hm.group(1))
                htext = hm.group(2).strip()
                if lvl >= 2:
                    headings.append({"level": lvl, "text": htext})
            ev = {k: 0 for k in "ABCDU"}
            for e in EVIDENCE_RE.findall(md):
                ev[e] += 1
            n_mermaid = len(re.findall(r"```mermaid\b", md))
            n_links = len(GITHUB_RE.findall(md))
            n_lines = len(md.splitlines())
            n_bytes = len(md.encode("utf-8"))

            # Map env vars & PTX tokens
            found_envs = sorted(set(ENV_RE.findall(md)))
            for evn in found_envs:
                env_chapter_map.setdefault(evn, set()).add(cid)
            found_ptx = [tok for tok in PTX_AND_KERNEL_TOKENS if tok in md]
            for tok in found_ptx:
                ptx_chapter_map.setdefault(tok, set()).add(cid)

            chapters.append({
                "id": cid,
                "filename": fname,
                "label": short_label(fname),
                "title": title,
                "partId": part_id,
                "partTitle": part_title,
                "lines": n_lines,
                "kb": round(n_bytes / 1024, 1),
                "mermaidCount": n_mermaid,
                "linkCount": n_links,
                "evidence": ev,
                "headings": headings[:160],
                "envs": found_envs,
                "symbols": found_ptx,
                "systemMeta": CHAPTER_SYSTEM_META.get(cid, {
                    "layerId": "L0",
                    "role": title,
                    "upstream": [],
                    "downstream": [],
                    "causalChains": [],
                    "traceSteps": [],
                    "ripple": "",
                }),
                "markdown": md,
            })
            # Lightweight metadata index (full-text section search is built client-side from chapters[].markdown)
            search_index.append({
                "id": cid,
                "label": short_label(fname),
                "title": title,
                "partTitle": part_title,
                "headings": " | ".join(h["text"] for h in headings[:80]),
                "symbols": " ".join(found_ptx + found_envs),
            })
            ch_ids.append(cid)
        if ch_ids:
            parts_out.append({"id": part_id, "title": part_title, "chapters": ch_ids})

    # Attach chapter mentions to env vars
    for item in env_vars:
        item["chapters"] = sorted(env_chapter_map.get(item["name"], set()))

    # Build kernel/PTX catalog for Lab 4
    symbol_catalog = []
    for tok in PTX_AND_KERNEL_TOKENS:
        chs = sorted(ptx_chapter_map.get(tok, set()))
        if chs:
            cat = "PTX / Hardware"
            if tok.startswith(("tcgen", "wgmma", "tma_", "mbarrier", "setmaxnreg", "dp4a", "prmt", "lop3", "red.", "ATOMS", "UTCCP", "SW128", "cvt.", "griddep", "cudaGrid", "st.async")):
                cat = "PTX / ISA / Sync"
            elif tok.startswith(("sm100_", "engram_fetch", "hybrid_", "per_block", "pre_big", "prepare_cp", "shm_", "copy_streams", "zos")):
                cat = "Core Source File"
            elif tok.startswith(("V41", "FP4", "STABLE", "ncclGin", "GDAKI", "Spill", "COMPACT")):
                cat = "Format / ABI / Gate"
            else:
                cat = "Module / Algorithm"
            symbol_catalog.append({"token": tok, "category": cat, "chapters": chs})

    # Extra env vars mentioned in textbook (NCCL_GIN_*, DG_*, EP_*, TL_*)
    extra_envs = []
    for evn, chs in sorted(env_chapter_map.items()):
        if not evn.startswith("DEEPINFER_"):
            extra_envs.append({"name": evn, "chapters": sorted(chs)})

    # Build unified glossary (Ch17 §7 + DEEPINFER_* env vars + key PTX/hardware symbols)
    glossary = parse_glossary_from_ch17()
    glossary_keys = {g["key"] for g in glossary}
    for item in env_vars:
        k = item["name"].lower()
        if k not in glossary_keys:
            glossary_keys.add(k)
            glossary.append({
                "key": k,
                "term": item["name"],
                "aliases": [],
                "fullName": f"DEEPINFER_* 环境变量（{item['category']}）",
                "definition": item.get("doc") or "见 DeepInfer/deepinfer/environ.py。",
                "formula": f"type={item['type']} | default={item['default']}",
                "category": f"环境变量 · {item['category']}",
                "chapters": item.get("chapters", []),
                "kind": "env",
                "url": item.get("url", ""),
            })
    for sym in symbol_catalog:
        k = sym["token"].lower()
        if k not in glossary_keys:
            glossary_keys.add(k)
            glossary.append({
                "key": k,
                "term": sym["token"],
                "aliases": [],
                "fullName": sym["category"],
                "definition": f"全书跨 {len(sym['chapters'])} 章出现的核心 {sym['category']} 符号，点击下方章节直达源码剖析。",
                "formula": "",
                "category": sym["category"],
                "chapters": sym["chapters"],
                "kind": "symbol",
            })

    request_traces = build_request_traces(commits)

    payload = {
        "generatedAt": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "version": "v5.0",
        "stats": {
            "chapterCount": len(chapters),
            "totalLines": sum(c["lines"] for c in chapters),
            "totalKB": round(sum(c["kb"] for c in chapters), 1),
            "totalMermaid": sum(c["mermaidCount"] for c in chapters),
            "totalLinks": sum(c["linkCount"] for c in chapters),
            "envCount": len(env_vars),
            "repoCount": len(commits),
            "glossaryCount": len(glossary),
            "causalChainCount": len(CAUSAL_CHAINS),
        },
        "parts": parts_out,
        "chapters": chapters,
        "searchIndex": search_index,
        "commits": commits,
        "config": cfg["text_config"],
        "visionConfig": cfg.get("vision_config", {}),
        "quantConfig": cfg.get("quantization_config", {}),
        "layers": layers,
        "environVars": env_vars,
        "extraEnvs": extra_envs,
        "symbolCatalog": symbol_catalog,
        "systemLayers": SYSTEM_LAYERS,
        "chapterSystemMeta": CHAPTER_SYSTEM_META,
        "causalChains": CAUSAL_CHAINS,
        "requestTraces": request_traces,
        "glossary": glossary,
    }

    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    out_file = DOCS_DATA / "book_data.js"
    js_content = "window.DEEPSEEK_BOOK_DATA = " + json.dumps(payload, ensure_ascii=False) + ";\n"
    out_file.write_text(js_content, encoding="utf-8")
    print(f"Built {out_file} ({out_file.stat().st_size / 1024 / 1024:.2f} MiB)")
    if SITE_DIR.exists():
        (SITE_DIR / "data").mkdir(parents=True, exist_ok=True)
        for rel in ("index.html", "app.css", "app.js", "arch_diagrams.js", "widgets.js", "layer-lab.css", "layer-lab.js"):
            src = DOCS_DIR / rel
            if src.exists():
                shutil.copy2(src, SITE_DIR / rel)
        shutil.copy2(out_file, SITE_DIR / "data" / "book_data.js")
        print(f"Mirrored to {SITE_DIR} for local legacy compatibility.")
    print(f"Stats: {payload['stats']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
