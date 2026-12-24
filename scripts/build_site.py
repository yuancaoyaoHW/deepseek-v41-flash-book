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

from performance import POINTS
from practice import analyze
from reader_tables import sync_tables
import source_index
from environment import reviewed_environment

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
        "04B_mHC与Mega-mHC.md",
        "05_DSpark推测解码.md",
        "05B_DSpark运行时与调度.md",
    ]),
    ("part2", "第二篇 · 底层算子库源码篇", [
        "06_FlashMLA源码.md",
        "07_DeepGEMM源码.md",
        "08_DeepEP源码.md",
        "09_TileLang与TileKernels.md",
        "10_DeepSelect源码.md",
        "10B_Decoder层的完整执行.md",
    ]),
    ("part3", "第三篇 · 引擎、存储、硬件与分布式", [
        "11_DeepInfer推理引擎.md",
        "12_KVCache与存储系统.md",
        "12B_3FS分布式存储系统.md",
        "13_GPU硬件执行原理.md",
        "14_分布式推理与通信.md",
    ]),
    ("part4", "第四篇 · 性能、演进与全栈索引", [
        "15_性能分析与Benchmark.md",
        "15B_基准测试与复现.md",
        "15C_容量规划与部署优化.md",
        "16_技术演进与横向比较.md",
        "16B_推理引擎横向比较.md",
        "17_源码索引与参考资料.md",
    ]),
    ("part5", "第五篇 · 协议层、多模态与训练栈", [
        "18_协议层多模态与约束解码全链路.md",
        "18B_多模态推理与视觉服务.md",
        "18C_结构化输出与约束解码.md",
        "19_训练架构与异步后训练基础设施.md",
        "19B_分布式训练基础设施.md",
        "19C_Agent强化学习与DSec.md",
        "19D_异步后训练与多教师OPD.md",
        "19E_训推一致性与数值验收.md",
    ]),
    ("appendix", "附录 · AI Infra 工程实战手册", [
        "附录_AI_Infra工程实战手册.md",
        "附录B_模型能力与评测条件.md",
        "附录C_DeepInfer配置与运行时行为.md",
        "附录D_AI_Infra故障诊断手册.md",
        "附录E_系统设计与工程推演题库.md",
        "附录F_生产部署验收与回退.md",
    ]),
]

SYSTEM_LAYERS = [
    {"id": "L0", "short": "L0 全局/索引", "title": "全局地图、因果链与源码索引", "color": "#8b9ab0"},
    {"id": "L1", "short": "L1 模型架构", "title": "模型算法与数学结构 (01–05B)", "color": "#3b82f6"},
    {"id": "L2", "short": "L2 算子/编译", "title": "底层算子库与整层执行 (06–10B)", "color": "#a855f7"},
    {"id": "L3", "short": "L3 引擎/存储", "title": "引擎、存储与协议 (11–12B、18–18C)", "color": "#06b6d4"},
    {"id": "L4", "short": "L4 硬件/分布式", "title": "GPU/NPU 微架构、通信与基准 (13–16)", "color": "#10b981"},
    {"id": "L5", "short": "L5 训练/验收", "title": "预训练、分布式与后训练 (19–19E)", "color": "#d97706"},
]

CHAPTER_SYSTEM_META = {
    "00_总览与技术地图": {
        "layerId": "L0",
        "role": "从一条请求认识五层分工，再选六条阅读路线",
        "upstream": [],
        "downstream": ["00B_全栈因果地图与单请求解剖标本", "01_DeepSeek模型架构", "17_源码索引与参考资料"],
        "causalChains": ["C1", "C2", "C3", "C6", "C7", "C8"],
        "traceSteps": ["S1", "S5", "S6", "S13", "S14"],
        "ripple": "若跳过版本纠偏，易将 Hopper SM90 / NVSHMEM / V3 参数错套到当前生产栈。",
    },
    "00B_全栈因果地图与单请求解剖标本": {
        "layerId": "L0",
        "role": "请求 A 的 16 个交接点、三条等长时间线和十组验证问题",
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
        "downstream": ["02_CED与Attention", "03_MoE与专家路由", "04_Engram与mHC", "04B_mHC与Mega-mHC", "05_DSpark推测解码", "05B_DSpark运行时与调度"],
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
        "ripple": "40 层独立 FP8、每层每位置一条时，全局记录净重约为基线 26.8 倍。",
    },
    "03_MoE与专家路由": {
        "layerId": "L1",
        "role": "逻辑专家、路由权重、物理副本与每专家矩阵行数",
        "upstream": ["01_DeepSeek模型架构"],
        "downstream": ["07_DeepGEMM源码", "08_DeepEP源码", "14_分布式推理与通信"],
        "causalChains": ["C6"],
        "traceSteps": ["S14"],
        "ripple": "先按全组查询行计算每专家负载，再检查热点和通信尾部。",
    },
    "04_Engram与mHC": {
        "layerId": "L1", "role": "L1 与 L14 的条件记忆、48 个哈希区间、门控和预取",
        "upstream": ["01_DeepSeek模型架构"],
        "downstream": ["04B_mHC与Mega-mHC", "08_DeepEP源码", "19B_分布式训练基础设施"],
        "causalChains": ["C3"], "traceSteps": ["S4", "S5"],
        "ripple": "查表量、跨域流量和每卡驻留量要分别计算。"
    },
    "04B_mHC与Mega-mHC": {
        "layerId": "L1", "role": "四路残差、Sinkhorn、移位系数和融合边界",
        "upstream": ["01_DeepSeek模型架构", "04_Engram与mHC"],
        "downstream": ["07_DeepGEMM源码", "09_TileLang与TileKernels", "19B_分布式训练基础设施"],
        "causalChains": ["C5"], "traceSteps": ["S5", "S15"],
        "ripple": "先检查干预点和系数来源，再核对实际融合分支及读写量。"
    },
    "05_DSpark推测解码": {
        "layerId": "L1", "role": "草稿网络、Markov 条件分布、拒绝采样和期望提交量",
        "upstream": ["01_DeepSeek模型架构", "03_MoE与专家路由"],
        "downstream": ["05B_DSpark运行时与调度", "15B_基准测试与复现"],
        "causalChains": ["C7"], "traceSteps": ["S10", "S16"],
        "ripple": "每位置条件接受率与整块平均接受比例使用不同分母。"
    },
    "05B_DSpark运行时与调度": {
        "layerId": "L3", "role": "草稿池、变长预算、目标验证、回填与确定性回放",
        "upstream": ["05_DSpark推测解码", "02_CED与Attention"],
        "downstream": ["11_DeepInfer推理引擎", "15B_基准测试与复现", "19E_训推一致性与数值验收"],
        "causalChains": ["C7", "C8", "C9"], "traceSteps": ["S9", "S10", "S11", "S16"],
        "ripple": "用真实提交量与窗口时长复算速度。验证长度和停止条件要逐请求记录。"
    },
    "06_FlashMLA源码": {
        "layerId": "L2",
        "role": "稀疏注意力、FP8/FP4 双缓存、Blackwell 与 Ascend 950 的执行流程",
        "upstream": ["02_CED与Attention", "10_DeepSelect源码"],
        "downstream": ["10B_Decoder层的完整执行", "11_DeepInfer推理引擎", "13_GPU硬件执行原理"],
        "causalChains": ["C1", "C8"],
        "traceSteps": ["S13"],
        "ripple": "先确认普通或融合解码，再核对索引、缓存格式和分片条件。",
    },
    "07_DeepGEMM源码": {
        "layerId": "L2",
        "role": "tcgen05 + UTCCP、FP8/FP4 1D1D、Mega-MoE/Mega-mHC 与 DeepJIT 编译运行时",
        "upstream": ["03_MoE与专家路由", "04B_mHC与Mega-mHC"],
        "downstream": ["10B_Decoder层的完整执行", "11_DeepInfer推理引擎", "13_GPU硬件执行原理"],
        "causalChains": ["C5", "C6", "C8"],
        "traceSteps": ["S14", "S15"],
        "ripple": "普通 GEMM 在核内重排 scale，Mega-MoE 权重需预先转换。先按实际入口检查布局。",
    },
    "08_DeepEP源码": {
        "layerId": "L2",
        "role": "DeepEP V2.6 NCCL GIN (GDAKI)、Hybrid Dispatch 与单边 RDMA engram_fetch",
        "upstream": ["03_MoE与专家路由", "04_Engram与mHC"],
        "downstream": ["10B_Decoder层的完整执行", "14_分布式推理与通信"],
        "causalChains": ["C3", "C6", "C10"],
        "traceSteps": ["S14", "S4"],
        "ripple": "Engram 建链时指定 GDAKI。PCI_ATOMIC_MODE=4 是硬件支持时的性能建议。",
    },
    "09_TileLang与TileKernels": {
        "layerId": "L2",
        "role": "TileLang DSL→TIR→CUDA/Ascend 编译管线与双后端融合小算子",
        "upstream": ["02_CED与Attention", "03_MoE与专家路由", "04B_mHC与Mega-mHC"],
        "downstream": ["10B_Decoder层的完整执行", "11_DeepInfer推理引擎", "14_分布式推理与通信"],
        "causalChains": ["C5", "C8", "C10"],
        "traceSteps": ["S16", "S7", "S11"],
        "ripple": "拆分融合小算子回 PyTorch 会重新引入 Launch 气泡与 HBM 重复读写。",
    },
    "10_DeepSelect源码": {
        "layerId": "L2",
        "role": "候选下标还原、初始窗口选择与长行的分块筛选",
        "upstream": ["02_CED与Attention"],
        "downstream": ["10B_Decoder层的完整执行", "06_FlashMLA源码", "13_GPU硬件执行原理"],
        "causalChains": ["C4"],
        "traceSteps": ["S12"],
        "ripple": "退回全量排序或关闭 --ftz=false 会击穿尾延迟或破坏 Top-K 索引正确性。",
    },
    "10B_Decoder层的完整执行": {
        "layerId": "L2",
        "role": "跟踪一行输入从延迟残差到专家合并，区分全局记录、候选块和最终下标",
        "upstream": ["02_CED与Attention", "04B_mHC与Mega-mHC", "06_FlashMLA源码", "07_DeepGEMM源码", "08_DeepEP源码", "09_TileLang与TileKernels", "10_DeepSelect源码"],
        "downstream": ["11_DeepInfer推理引擎", "12_KVCache与存储系统", "14_分布式推理与通信", "15_性能分析与Benchmark", "16B_推理引擎横向比较"],
        "causalChains": ["C1", "C2", "C4", "C5", "C6"],
        "traceSteps": ["S6", "S7", "S12", "S13", "S14", "S15"],
        "ripple": "L25 沿用 L24 的全局位置，不沿用它的浮点输出。"
    },
    "11_DeepInfer推理引擎": {
        "layerId": "L3",
        "role": "从排队到提交，追踪在途请求、页表和采样结果的归属",
        "upstream": ["10B_Decoder层的完整执行", "05B_DSpark运行时与调度", "06_FlashMLA源码", "07_DeepGEMM源码", "09_TileLang与TileKernels"],
        "downstream": ["12_KVCache与存储系统", "14_分布式推理与通信"],
        "causalChains": ["C2", "C7", "C8", "C9"],
        "traceSteps": ["S1", "S6", "S9", "S16"],
        "ripple": "预留和实际提交量不同。掩码或页过早复用会影响下一轮结果。",
    },
    "12_KVCache与存储系统": {
        "layerId": "L3",
        "role": "全局 KV 与窗口的寿命、页分配、跨池移交和换入预算",
        "upstream": ["02_CED与Attention", "11_DeepInfer推理引擎"],
        "downstream": ["12B_3FS分布式存储系统", "14_分布式推理与通信", "15_性能分析与Benchmark"],
        "causalChains": ["C1", "C2"],
        "traceSteps": ["S2", "S8"],
        "ripple": "StateBlock 切片错位引发前缀 HIT 首 token 发散；慢盘读放大 TTFT 长尾。",
    },
    "12B_3FS分布式存储系统": {
        "layerId": "L3",
        "role": "从文件与 KV 的两条读写路径，追到副本提交、对象发布和故障恢复",
        "upstream": ["11_DeepInfer推理引擎", "12_KVCache与存储系统"],
        "downstream": ["16B_推理引擎横向比较", "13_GPU硬件执行原理", "15_性能分析与Benchmark", "16_技术演进与横向比较"],
        "causalChains": ["C1"],
        "traceSteps": ["S2", "S8"],
        "ripple": "第 801 块不可读时，连续前缀可能缩短 20,480 个位置。恢复一次读后仍要检查冗余。",
    },
    "13_GPU硬件执行原理": {
        "layerId": "L4",
        "role": "从整步等待定位到 SM100 的数据搬运、计算和同步",
        "upstream": ["06_FlashMLA源码", "07_DeepGEMM源码", "10_DeepSelect源码", "12B_3FS分布式存储系统"],
        "downstream": ["15_性能分析与Benchmark"],
        "causalChains": ["C1", "C4", "C5", "C6", "C8"],
        "traceSteps": ["S12", "S13", "S14", "S15"],
        "ripple": "先确定采样在等谁，再测量慢核内部的资源和同步约束。",
    },
    "14_分布式推理与通信": {
        "layerId": "L4",
        "role": "EPD 分离部署、DP+EP64 vs TP、ShmBroadcast 与 SM100/950DT 拓扑绑核",
        "upstream": ["08_DeepEP源码", "11_DeepInfer推理引擎", "12_KVCache与存储系统"],
        "downstream": ["15_性能分析与Benchmark"],
        "causalChains": ["C6", "C8", "C10"],
        "traceSteps": ["S9", "S14"],
        "ripple": "同为 EP64，跨域和单域要走不同实现。最晚到达的 rank 会拖延整组。",
    },
    "15_性能分析与Benchmark": {
        "layerId": "L4",
        "role": "追踪一次 7 ms 停顿，复算 FLOPs、容量、访存和 Roofline 假设",
        "upstream": ["11_DeepInfer推理引擎", "12_KVCache与存储系统", "12B_3FS分布式存储系统", "13_GPU硬件执行原理", "14_分布式推理与通信"],
        "downstream": ["15B_基准测试与复现", "15C_容量规划与部署优化", "16_技术演进与横向比较"],
        "causalChains": ["C6", "C10"],
        "traceSteps": ["S5", "S13", "S14"],
        "ripple": "要把慢核与最后一个消费者连起来。理想时间与实际步时的差值不能直接归给通信。",
    },
    "15B_基准测试与复现": {
        "layerId": "L4",
        "role": "从原始步速复算两根坐标轴，跟踪一次请求从首段到完成",
        "upstream": ["11_DeepInfer推理引擎", "15_性能分析与Benchmark"],
        "downstream": ["15C_容量规划与部署优化", "16_技术演进与横向比较", "附录B_模型能力与评测条件"],
        "causalChains": ["C7", "C8", "C10"],
        "traceSteps": ["S5", "S10", "S16"],
        "ripple": "变更接受率假设就能改变图上吞吐。实际业务必须另计有效提交数。",
    },
    "15C_容量规划与部署优化": {
        "layerId": "L4",
        "role": "按用户速度筛选测点，按到达率、命中与完整并行组估算卡数",
        "upstream": ["12B_3FS分布式存储系统", "14_分布式推理与通信", "15B_基准测试与复现"],
        "downstream": ["16_技术演进与横向比较", "16B_推理引擎横向比较"],
        "causalChains": ["C1", "C6", "C10"],
        "traceSteps": ["S2", "S5", "S8", "S9"],
        "ripple": "取整以后每卡并发可能低于已测范围，需要回放业务复测。",
    },
    "16_技术演进与横向比较": {
        "layerId": "L1",
        "role": "从 GQA 到 MLA、DSA、CSA 和 CSA2，分别核算槽数、位宽、打分与有效查询",
        "upstream": ["01_DeepSeek模型架构", "02_CED与Attention", "10B_Decoder层的完整执行", "15_性能分析与Benchmark"],
        "downstream": ["16B_推理引擎横向比较", "17_源码索引与参考资料"],
        "causalChains": ["C1", "C2", "C4", "C6", "C7"],
        "traceSteps": ["S6", "S12", "S13"],
        "ripple": "相同历史的逻辑载荷可外推，任务质量、页占用与时延还需独立核对。"
    },
    "16B_推理引擎横向比较": {
        "layerId": "L4",
        "role": "同一条请求在四个引擎中的复用、准入、验证与跨池移交",
        "upstream": ["16_技术演进与横向比较", "01_DeepSeek模型架构", "11_DeepInfer推理引擎", "12_KVCache与存储系统", "12B_3FS分布式存储系统", "14_分布式推理与通信", "15_性能分析与Benchmark"],
        "downstream": ["17_源码索引与参考资料"],
        "causalChains": ["C1", "C2", "C6", "C7", "C8", "C10"],
        "traceSteps": ["S1", "S2", "S8", "S9", "S13", "S16"],
        "ripple": "同一命中长度仍可能产生不同的重放行数。迁移时还要核对输出约定和两端的工作状态。",
    },
    "17_源码索引与参考资料": {
        "layerId": "L0",
        "role": "按文件反查引用小节，检索源码、术语、指标和固定版本",
        "upstream": ["16_技术演进与横向比较", "16B_推理引擎横向比较", "00_总览与技术地图", "00B_全栈因果地图与单请求解剖标本"],
        "downstream": ["附录_AI_Infra工程实战手册"],
        "causalChains": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10"],
        "traceSteps": [],
        "ripple": "脱离 40 位 Commit SHA 查源码将遭遇快速迭代仓库的行号漂移。",
    },
    "18_协议层多模态与约束解码全链路": {
        "layerId": "L3",
        "role": "把三种 API 的工具请求编译成提示，还原 DSML 增量与结束事件",
        "upstream": ["00B_全栈因果地图与单请求解剖标本"],
        "downstream": ["18B_多模态推理与视觉服务", "18C_结构化输出与约束解码", "19C_Agent强化学习与DSec"],
        "causalChains": ["C9"],
        "traceSteps": ["S1", "S16"],
        "ripple": "版本别名、采样选项和特殊标记决定模型实际看到什么。",
    },
    "18B_多模态推理与视觉服务": {
        "layerId": "L3",
        "role": "从图像跨度追到共享池、异步搬运与视觉向量写回",
        "upstream": ["18_协议层多模态与约束解码全链路", "01_DeepSeek模型架构"],
        "downstream": ["11_DeepInfer推理引擎", "19B_分布式训练基础设施"],
        "causalChains": ["C1", "C8"],
        "traceSteps": ["S1", "S3"],
        "ripple": "缓存差一个位置，整图仍可能需要重新编码。",
    },
    "18C_结构化输出与约束解码": {
        "layerId": "L3",
        "role": "跟随一次约束解码，检查语法触发、草稿回滚与词表位图",
        "upstream": ["18_协议层多模态与约束解码全链路", "05_DSpark推测解码"],
        "downstream": ["11_DeepInfer推理引擎", "19E_训推一致性与数值验收"],
        "causalChains": ["C7", "C8", "C9"],
        "traceSteps": ["S10", "S16"],
        "ripple": "把试走当成提交，会让下一轮掩码偏离真实历史。",
    },
    "19_训练架构与异步后训练基础设施": {
        "layerId": "L5",
        "role": "从 45T 训练课表到三种优化器的分工与一次更新",
        "upstream": ["01_DeepSeek模型架构", "04_Engram与mHC"],
        "downstream": ["19B_分布式训练基础设施", "19C_Agent强化学习与DSec"],
        "causalChains": ["C3"],
        "traceSteps": ["S4"],
        "ripple": "一份全表 FP32 状态约 732.44 GiB，单卡峰值还取决于分片与工作区。",
    },
    "19B_分布式训练基础设施": {
        "layerId": "L5",
        "role": "微批怎样折返、共享状态何时释放、梯度归谁",
        "upstream": ["19_训练架构与异步后训练基础设施", "02_CED与Attention", "04_Engram与mHC", "14_分布式推理与通信"],
        "downstream": ["19D_异步后训练与多教师OPD", "19E_训推一致性与数值验收"],
        "causalChains": ["C3", "C4", "C6"],
        "traceSteps": ["S3", "S4", "S14"],
        "ripple": "流水线可能准时结束，仍漏掉一个跨阶段消费者的梯度。",
    },
    "19C_Agent强化学习与DSec": {
        "layerId": "L5",
        "role": "让一次工具交互变成可验证的训练样本，按题目与强度计算优势",
        "upstream": ["18_协议层多模态与约束解码全链路", "19_训练架构与异步后训练基础设施"],
        "downstream": ["19D_异步后训练与多教师OPD", "附录B_模型能力与评测条件"],
        "causalChains": [],
        "traceSteps": ["S1", "S16"],
        "ripple": "环境失败、组内错配和扣分饱和会改变奖励的含义。",
    },
    "19D_异步后训练与多教师OPD": {
        "layerId": "L5",
        "role": "从样本级派发到跨版本恢复、路由重放与多教师蒸馏",
        "upstream": ["19B_分布式训练基础设施", "19C_Agent强化学习与DSec"],
        "downstream": ["19E_训推一致性与数值验收"],
        "causalChains": ["C3", "C6", "C9"],
        "traceSteps": ["S14", "S16"],
        "ripple": "用完成时的版本标记整条回答，会低估前半段的年龄。",
    },
    "19E_训推一致性与数值验收": {
        "layerId": "L5",
        "role": "用同一条 token 轨迹分开执行差异、缓存重算与策略更新",
        "upstream": ["11_DeepInfer推理引擎", "18C_结构化输出与约束解码", "19B_分布式训练基础设施", "19D_异步后训练与多教师OPD"],
        "downstream": ["15B_基准测试与复现", "附录_AI_Infra工程实战手册"],
        "causalChains": ["C4", "C6", "C7", "C9"],
        "traceSteps": ["S12", "S14", "S16"],
        "ripple": "批不变性只回答推理内部的问题，跨端验收另需同版本与同状态。",
    },
    "附录_AI_Infra工程实战手册": {
        "layerId": "L0",
        "role": "沿六条角色路线做七天练习与三十天验收",
        "upstream": ["00_总览与技术地图", "17_源码索引与参考资料"],
        "downstream": ["附录B_模型能力与评测条件", "附录C_DeepInfer配置与运行时行为", "附录D_AI_Infra故障诊断手册", "附录E_系统设计与工程推演题库", "附录F_生产部署验收与回退"],
        "causalChains": ["C1", "C3", "C7", "C9"],
        "traceSteps": [],
        "ripple": "用可复查的记录证明理解了执行路径。",
    },
    "附录B_模型能力与评测条件": {
        "layerId": "L0",
        "role": "核对评测条件，用同一任务上的配对结果检查质量变化",
        "upstream": ["15B_基准测试与复现", "16_技术演进与横向比较", "19C_Agent强化学习与DSec"],
        "downstream": ["15C_容量规划与部署优化", "附录F_生产部署验收与回退"],
        "causalChains": ["C9"],
        "traceSteps": [],
        "ripple": "推理预算会改变通过率、输出长度与工具调用。",
    },
    "附录C_DeepInfer配置与运行时行为": {
        "layerId": "L0",
        "role": "查配置最终生效位置，检查运行模式、窗口、分片与采样条件",
        "upstream": ["11_DeepInfer推理引擎", "12_KVCache与存储系统", "18C_结构化输出与约束解码", "19E_训推一致性与数值验收"],
        "downstream": ["附录D_AI_Infra故障诊断手册", "附录F_生产部署验收与回退"],
        "causalChains": ["C3", "C6", "C7", "C9"],
        "traceSteps": [],
        "ripple": "同一变量声明和实际生效值可能不同。",
    },
    "附录D_AI_Infra故障诊断手册": {
        "layerId": "L0",
        "role": "按现象查第一条证据，设计最小对照并验证恢复",
        "upstream": ["12B_3FS分布式存储系统", "15_性能分析与Benchmark", "19E_训推一致性与数值验收", "附录C_DeepInfer配置与运行时行为"],
        "downstream": ["附录E_系统设计与工程推演题库", "附录F_生产部署验收与回退"],
        "causalChains": ["C1", "C4", "C6", "C7", "C8", "C9"],
        "traceSteps": [],
        "ripple": "复现条件变化会使一次恢复无法归因。",
    },
    "附录E_系统设计与工程推演题库": {
        "layerId": "L0",
        "role": "用 18 道推演题与 6 道系统设计题查验判断",
        "upstream": ["附录_AI_Infra工程实战手册", "附录B_模型能力与评测条件", "附录C_DeepInfer配置与运行时行为", "附录D_AI_Infra故障诊断手册"],
        "downstream": ["附录F_生产部署验收与回退"],
        "causalChains": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10"],
        "traceSteps": [],
        "ripple": "先固定分母与版本，再从反例判断结论是否成立。",
    },
    "附录F_生产部署验收与回退": {
        "layerId": "L0",
        "role": "从发布证据、灰度判定到恢复旧版后的独立复核",
        "upstream": ["附录B_模型能力与评测条件", "附录C_DeepInfer配置与运行时行为", "附录D_AI_Infra故障诊断手册", "15C_容量规划与部署优化", "19E_训推一致性与数值验收"],
        "downstream": ["附录D_AI_Infra故障诊断手册"],
        "causalChains": ["C1", "C6", "C9", "C10"],
        "traceSteps": [],
        "ripple": "把尚未验证的条件算作通过，会遗漏回退风险。",
    },
}

CAUSAL_CHAINS = [
    {
        "id": "C1",
        "title": "72h Agent 前缀复用 → FP4 890 B/tok",
        "topConstraint": "多轮 Agent 72h 前缀缓存与 3FS ~100 PiB SSD 成本/带宽墙",
        "modelMechanism": "CED 20+20 + CSA2 4 源层 (2.5 槽/tok) + FP4 E2M1 Main KV (去全局 scale)",
        "engineMechanism": "3FS 分片读入主机共享内存，再用 GDR 逐层换入 HBM。每页 128 个位置，HBM 步长 114,048 B。",
        "kernelPtx": "FlashMLA V41_FP4 extra_k_cache + PRMT scale 广播 + SW128 消 Bank Conflict",
        "rippleFailure": "按 40 层独立 FP8、每层每位置一条估算约 26.8 倍，需重测容量和带宽。",
        "chapters": ["02_CED与Attention", "06_FlashMLA源码", "12_KVCache与存储系统", "12B_3FS分布式存储系统"],
    },
    {
        "id": "C2",
        "title": "SWA 零落盘 → Bounded Replay",
        "topConstraint": "SWA 局部窗口全量落盘会瞬间耗尽 SSD 写带宽与寿命",
        "modelMechanism": "SWA (W=128, 528 B/tok/layer) 与 Global KV 彻底解耦",
        "engineMechanism": "部署问答的主机窗口约 1.35 MiB。开源 compact 示例保存 1.45 MiB，移交约 3.32 MiB。",
        "kernelPtx": "StateBlock stored/dropped 切片 + clip_prefix TileLang 索引映射",
        "rippleFailure": "开启截断时，若保留长度不足以覆盖窗口和业务回退，初始化检查会失败。",
        "chapters": ["02_CED与Attention", "11_DeepInfer推理引擎", "12_KVCache与存储系统"],
    },
    {
        "id": "C3",
        "title": "196B 记忆外置 → Engram RDMA 预取",
        "topConstraint": "196.61B 静态事实知识堆入 FFN 会爆 HBM 且浪费激活算力",
        "modelMechanism": "L1/L14 挂载 Engram（48 素数分桶，FP8 183.11 GiB + SF 5.72 GiB）",
        "engineMechanism": "在线 GPU 路径可从主机提前查表。报告描述的 RL rollout 将表驻留 GPU。",
        "kernelPtx": "DeepEP engram_fetch 单边 RDMA GET；L1/L14 因干预绕过 Mega-mHC",
        "rippleFailure": "按实际分片与平台核算表、缩放和训练状态占用。",
        "chapters": ["04_Engram与mHC", "08_DeepEP源码", "19_训练架构与异步后训练基础设施", "19B_分布式训练基础设施", "19D_异步后训练与多教师OPD"],
    },
    {
        "id": "C4",
        "title": "稀疏选块 → DeepSelect 按形状分发",
        "topConstraint": "1M 上下文全层全序列打分 Top-512 导致 Indexer 退化为 O(L²)",
        "modelMechanism": "层级稀疏索引器：L20 产 2048×8 候选池，L24/28/32/36 池内重打分",
        "engineMechanism": "DEEPINFER_INDEX_ATTN_MEMORY_LIMIT 控制显存峰值并分块索引调度",
        "kernelPtx": "16,384 个 BF16 候选可在初始窗口内选择。长行才需追加筛选，少量超长行可用 v3_cluster。",
        "rippleFailure": "改全量 Radix Sort 导致长上下文尾延迟剧烈抖动，抵消稀疏注意力收益",
        "chapters": ["02_CED与Attention", "10_DeepSelect源码", "13_GPU硬件执行原理"],
    },
    {
        "id": "C5",
        "title": "4 路残差访存墙 → Single-Pass Mega-mHC",
        "topConstraint": "hc_mult=4 残差流每层重复读写 5120×4 激活撞 HBM 带宽墙",
        "modelMechanism": "Single-Pass mHC 混合系数前移，访存理论下界从 20d 压至 10d",
        "engineMechanism": "根据延迟结果、形状和干预条件确定每个子层能否融合",
        "kernelPtx": "默认移位模式满足条件时用 Mega-mHC。96 线程 pre_big_fuse 用于非移位分支。",
        "rippleFailure": "拆回非融合算子显著增加 HBM 往返与 Launch 开销，压缩 Decode 小批吞吐",
        "chapters": ["04B_mHC与Mega-mHC", "07_DeepGEMM源码", "09_TileLang与TileKernels"],
    },
    {
        "id": "C6",
        "title": "专家并行 → 按通信域选择实现",
        "topConstraint": "低批量 Decode 算术强度极低，TP64 会将 1-KV-head 复制 64 份",
        "modelMechanism": "384 MXFP4 路由专家 + 1 FP8 共享 + Top-6 sqrtsoftplus/noaux_tc",
        "engineMechanism": "Attention DP + MoE EP64，EPLB 按统计窗口调整专家放置",
        "kernelPtx": "同一 NVLink 域可选 Mega-MoE，跨域采用 DeepEP 和分组 GEMM。",
        "rippleFailure": "Wide-EP 图中每卡并发 64 时 EP8 较 EP64 低约 19.5%。两者冗余和全组工作量也不同。",
        "chapters": ["03_MoE与专家路由", "07_DeepGEMM源码", "08_DeepEP源码", "14_分布式推理与通信"],
    },
    {
        "id": "C7",
        "title": "Decode 带宽摊薄 → DSpark 变长校验",
        "topConstraint": "每步固定读 ~14 GB 权重，只产 1 token 导致带宽利用率极低",
        "modelMechanism": "DSpark 3L 纯 SWA 草稿头 (14.23B, 128/3) + Markov 头 (rank=256)",
        "engineMechanism": "MTPInfoPool 与动态验证。固定宽度曲线另假设每步产出 3.25 个 token",
        "kernelPtx": "三段顺序共享 CUDA Graph + schedule_mtp_varlen GPU 排序 remap",
        "rippleFailure": "关闭 DSpark 后每步只提交一个位置。实际吞吐还取决于缩短后的步时",
        "chapters": ["05_DSpark推测解码", "05B_DSpark运行时与调度", "11_DeepInfer推理引擎", "18C_结构化输出与约束解码"],
    },
    {
        "id": "C8",
        "title": "消除 Host 气泡 → ZOS + PDL + DeepJIT",
        "topConstraint": "微秒级 Kernel 间隙暴露 Python 调度与 Launch 气泡",
        "modelMechanism": "—（纯系统层与编译器协同）",
        "engineMechanism": "ZOS 重叠跨步后处理，CopyStreams 合并搬运。同机 CP 多进程还可使用 ShmBroadcast。",
        "kernelPtx": "PDL griddepcontrol（禁用 __ldg）+ DeepJIT 模板特化与零 Spill 门禁",
        "rippleFailure": "主机准备超过可重叠窗口时，后续采样会等待。PDL 消费者还要检查同步和加载方式。",
        "chapters": ["07_DeepGEMM源码", "09_TileLang与TileKernels", "11_DeepInfer推理引擎", "13_GPU硬件执行原理"],
    },
    {
        "id": "C9",
        "title": "批不变性与训推数值验收",
        "topConstraint": "固定同一段历史，区分合批、采样、缓存与模型版本差异",
        "modelMechanism": "无偏拒绝采样、rms_norm_eps=1e-20、swiglu_limit=10.0",
        "engineMechanism": "确定性采样需同时设置 BATCH_INVARIANT=1、ENABLE_MTP_VARLEN=0，并固定 seq_seed。",
        "kernelPtx": "按实际后端核对融合投影、归约、专家通信与采样路径。",
        "rippleFailure": "变长验证可能随批次改变轨迹。逐位置对齐时需锁定历史和验证预算。",
        "chapters": ["05_DSpark推测解码", "05B_DSpark运行时与调度", "11_DeepInfer推理引擎", "附录C_DeepInfer配置与运行时行为", "18_协议层多模态与约束解码全链路", "19D_异步后训练与多教师OPD", "19E_训推一致性与数值验收"],
    },
    {
        "id": "C10",
        "title": "异构双平台极限 → SM100 vs Ascend 950DT",
        "topConstraint": "多厂商加速卡 Ridge Point 差异悬殊（562.5 vs 216.3 FLOP/B）",
        "modelMechanism": "统一量化与算子契约，不绑定单一指令集",
        "engineMechanism": "EPD 分离独立定标 EP4/EP8 与 P:D 卡数配比",
        "kernelPtx": "TileLang 双后端 + DeepEP-Ascend (UBMEM/URMA) + 2×UE8M0 int16",
        "rippleFailure": "两种平台的并行度和算子路径不同，要在相同速度要求下比较已测点。",
        "chapters": ["08_DeepEP源码", "09_TileLang与TileKernels", "14_分布式推理与通信", "15_性能分析与Benchmark", "15B_基准测试与复现", "15C_容量规划与部署优化"],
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
            "dtype": "int32", "memoryIo": "元数据查表 (~KB)", "latencyShare": "入口检查与路由",
            "hardwareUnit": "入口服务与引擎调度器", "sourceRepo": "DeepInfer",
            "sourcePath": "csrc/engine/scheduler.hpp#L715-L782",
            "sourceUrl": gh("DeepInfer", "csrc/engine/scheduler.hpp#L715-L782"),
            "microDetail": "生产入口通过 CHECK 查前缀元数据 [B]。本例全局命中 122,880 个位置，窗口也命中。引擎调度器负责页和状态分配 [A]，不在本地 BlockManager 中实现生产哈希查询。",
            "macroRole": "若仅窗口丢失，编码器处理 8,320 个位置。全局未命中才需要处理完整的 128K。",
        },
        {
            "id": "S2", "phase": "Prefill", "title": "3FS 恢复全局 KV，经主机换入 GPU",
            "layerId": "L3", "chapterId": "12B_3FS分布式存储系统", "tensorShape": "960 页 · HBM 对齐后 104.41 MiB",
            "dtype": "FP4 E2M1 + MXFP4", "memoryIo": "全局净载荷 104.30 MiB，主机窗口约 1.35 MiB [B]", "latencyShare": "比较每层就绪与消费时刻",
            "hardwareUnit": "RDMA NIC → HBM3e (GDR)", "sourceRepo": "3FS",
            "sourcePath": "src/client/kvcache/KvCacheRead.cc#L747-L820",
            "sourceUrl": gh("3FS", "src/client/kvcache/KvCacheRead.cc#L747-L820"),
            "microDetail": "3FS 论文第 6.2 节给 V4.1-Flash 列出的方案是 4+2。每块需四份同组同版的有效片。生产取数进程先从 3FS 读到主机共享内存，之后引擎使用 GDR 按层搬到 HBM。窗口独立从内存恢复。",
            "macroRole": "检查首个消费层是否等待数据。只用净载荷除以峰值带宽无法预测首 token 时间。",
        },
        {
            "id": "S3", "phase": "Prefill", "title": "DeepSeek-ViT 原生多模态编码",
            "layerId": "L1", "chapterId": "01_DeepSeek模型架构", "tensorShape": "1,008 个视觉向量 · 1,024 个位置",
            "dtype": "BF16", "memoryIo": "视觉权重 ~0.49B (~1.0 GB)", "latencyShare": "图像准备可与历史读取重叠",
            "hardwareUnit": "SM100 Tensor Core (ViT 32L)", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/models/vision_encoder/vit.py#L33-L151",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/models/vision_encoder/vit.py#L33-L151"),
            "microDetail": "3024 × 588 横图按 14 × 14 切片、每轴下采样 3 倍。72 × 14 个内容向量，加 14 个换行和首尾两个标记，共 1,024 个位置。",
            "macroRole": "按图片跨度核对整图命中、共享内存句柄与设备读取完成事件。", "relatedChapter": "18B_多模态推理与视觉服务",
        },
        {
            "id": "S4", "phase": "Prefill", "title": "L0 前 Engram 单边 RDMA 异步预取",
            "layerId": "L2", "chapterId": "08_DeepEP源码", "tensorShape": "8,192 × 48 素数哈希槽",
            "dtype": "FP8 E4M3 + UE8M0 SF", "memoryIo": "主机 GET 256 B/行，设备缩放另取 8 B/行", "latencyShare": "检查首次消费前的等待",
            "hardwareUnit": "NIC GIN GDAKI ← Host DRAM", "sourceRepo": "DeepEP",
            "sourcePath": "deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L54-L255",
            "sourceUrl": gh("DeepEP", "deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh#L54-L255"),
            "microDetail": "因 N-gram 哈希仅依赖 token ID，Warp 专职化内核在 L0 计算前通过 NCCL GIN 单边 RDMA GET 从 183.11 GiB Host DRAM 异步拉取 L1/L14 嵌入行。",
            "macroRole": "表按 ENP 分片。需核对首次消费是否仍等待。Ascend 的表在设备上，不使用这条主机读取路径。",
        },
        {
            "id": "S5", "phase": "Prefill", "title": "Causal Encoder L0–L19 主干前向 (8B)",
            "layerId": "L1", "chapterId": "01_DeepSeek模型架构", "tensorShape": "[8,192, 4, 5,120]",
            "dtype": "FP8 / MXFP4 MoE", "memoryIo": "EP4 路由权 67.24 GiB/GPU", "latencyShare": "区分新增行与窗口重放",
            "hardwareUnit": "SM100 tcgen05 + NVLink/RDMA", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/models/decoder_layer.py#L48-L239",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/models/decoder_layer.py#L48-L239"),
            "microDetail": "L0–L1 纯 SWA，L2、L8、L14 按 r=2 写压缩记录。L1/L14 有 Engram 干预，融合条件须逐个子层检查。",
            "macroRole": "仅用全模型一半激活参数 (~8B/tok) 完成新输入 8,192 tok 的全部因果表征构建，整段 TTFT 仍受排队、图像与移交影响。",
        },
        {
            "id": "S6", "phase": "Prefill", "title": "L20 Global KV 投影与 YoCo 截断",
            "layerId": "L1", "chapterId": "02_CED与Attention", "tensorShape": "8,192 → 仅保留末尾 140 tok",
            "dtype": "BF16 → FP4 E2M1", "memoryIo": "产 L20 Global KV + 2048×8 候选池", "latencyShare": "全局投影和查询的行数不同",
            "hardwareUnit": "SM100 Tensor Core + TileLang", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/models/v4_modules/yoco.py#L14-L144",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/models/v4_modules/yoco.py#L14-L144"),
            "microDetail": "L20 为全部新增位置投影全局 KV。compact 后只有末尾 140 个位置发起查询，候选池为 2,048 × 8。",
            "macroRole": "本例解码器查询数缩减约 98.3%。编码器仍处理 8,192 个位置，整段 Prefill 加速比需要独立测量。",
        },
        {
            "id": "S7", "phase": "Prefill", "title": "Decoder L20–L39 SWA Bounded Replay",
            "layerId": "L2", "chapterId": "09_TileLang与TileKernels", "tensorShape": "[140, 4, 5,120]",
            "dtype": "FP8 / MXFP4", "memoryIo": "仅重放 140 tok (1.71%)", "latencyShare": "记录保留查询的实际行数",
            "hardwareUnit": "SM100 + TileLang swa_index", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/layers/tilelang_ops/cuda/swa_index.py#L8-L73",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/layers/tilelang_ops/cuda/swa_index.py#L8-L73"),
            "microDetail": "基于 KEEP_TOKENS=140 >= 128 + MAX_BACKTRACKING 重建 Decoder 20 层局部滑动窗口状态，完全无需从 SSD 读回旧 Decoder SWA。",
            "macroRole": "这段查询重建的是 Decoder 的窗口，Encoder 旧前缀的 128 位置补算是另一件事。",
        },
        {
            "id": "S8", "phase": "Prefill", "title": "首 token、缓存写回与 Decode 移交",
            "layerId": "L3", "chapterId": "12_KVCache与存储系统", "tensorShape": "1,024 页 · 净载荷 111.25 MiB",
            "dtype": "FP4 E2M1 + MXFP4 + UE8M0", "memoryIo": "异步写回 3FS (SWA=0 B)", "latencyShare": "区分首次交付与写回完成",
            "hardwareUnit": "设备状态切片与跨池传输", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/worker/cache_engine.py#L723-L764",
            "sourceUrl": gh("DeepInfer", "deepinfer/worker/cache_engine.py#L723-L764"),
            "microDetail": "生产问答中的约 1.35 MiB 是主机短期快照。开源示例按 compact、nextn=3、业务回退 0 计算，保存区域 1,520,640 B，TO_CE=True 则取完整 3,478,464 B。",
            "macroRole": "下次对话可以重建窗口。立即接手 A 的 Decode 需要完整活动状态和全局 KV。",
        },
    ]

    decode = [
        {
            "id": "S9", "phase": "Decode", "title": "ZOS 预留与跨步回填",
            "layerId": "L3", "chapterId": "11_DeepInfer推理引擎", "tensorShape": "B_d=64 元数据结构体",
            "dtype": "C++ struct / int32", "memoryIo": "页号、长度与 remap", "latencyShare": "从预留到修正，检查后处理是否暴露",
            "hardwareUnit": "CPU Host + CUDA Graph", "sourceRepo": "DeepInfer",
            "sourcePath": "csrc/engine/zos.cpp#L1-L307",
            "sourceUrl": gh("DeepInfer", "csrc/engine/zos.cpp#L1-L307"),
            "microDetail": "CPU 先预留最坏情况所需的位置，提交第 N 步前向后再处理 N−1 的结果。上一步设备输出按序列 ID 重映射。本例 CP=1，无 CP 进程间广播。",
            "macroRole": "若 CPU 后处理超出前向窗口，采样仍会等待。没有下一轮前向时，离线入口通过 flush_inflight_reqs 收尾。",
        },
        {
            "id": "S10", "phase": "Decode", "title": "读取上一轮的 DSpark 草稿",
            "layerId": "L1", "chapterId": "05_DSpark推测解码", "tensorShape": "B_d=64 · nextn=3 · 模型上限 5",
            "dtype": "BF16 / MXFP4 (14.23B)", "memoryIo": "已生成的草稿 ID 与分数", "latencyShare": "上一轮生成，本轮读出",
            "hardwareUnit": "SM100 · 目标验证", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/layers/target_sampling.py#L493-L541",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/layers/target_sampling.py#L493-L541"),
            "microDetail": "稳态下，本轮验证的候选由上一轮目标采样后生成。草稿模型使用 L37–L39 的特征、3 层 SWA、128 选 3 的 MoE 以及低秩 Markov 头。",
            "macroRole": "绘图假定每步 3.25 个输出。实际收益看提交数和整步时长。",
        },
        {
            "id": "S11", "phase": "Decode", "title": "变长 MTP 置信度排序与 remap",
            "layerId": "L3", "chapterId": "05B_DSpark运行时与调度", "tensorShape": "按本轮总 Q 预算分配验证长度",
            "dtype": "fp32 prob / int32 idx", "memoryIo": "片上 GPU 驻留状态", "latencyShare": "仅动态验证需要分配预算",
            "hardwareUnit": "SM100 (TileLang 核)", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py#L15-L110",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py#L15-L110"),
            "microDetail": "启用变长验证时，CPU 选总查询预算，GPU 使用上一轮置信度和 remap 修正各请求的验证长度。确定性采样时需显式关闭变长验证。",
            "macroRole": "比较不同验证预算时，同时观察实际提交量和整步耗时。动态选择不保证每个并发点都有收益。",
        },
        {
            "id": "S12", "phase": "Decode", "title": "L24 从候选池选出 512 个位置",
            "layerId": "L2", "chapterId": "10_DeepSelect源码", "relatedChapter": "06_FlashMLA源码",
            "tensorShape": "每行 16,384 → Top-512",
            "dtype": "FP4 索引 K · BF16 分数 · int32 下标", "memoryIo": "满行 BF16 分数 32 KiB", "latencyShare": "索引打分与选择分开计时",
            "hardwareUnit": "SM100 · v3 单 CTA / 行", "sourceRepo": "DeepSelect",
            "sourcePath": "csrc/cuda_kernels/v3/topk_select.cuh#L58-L81",
            "sourceUrl": gh("DeepSelect", "csrc/cuda_kernels/v3/topk_select.cuh#L58-L81"),
            "microDetail": "L20 提供 2,048 个块号，L24 每块重算 8 个位置。BF16 行宽恰好装入 32 KiB 初始窗口，无后续阈值扫描。有效长度不超过 512 时直接生成下标。16-CTA 分支要求输入宽度至少 524,288、行数不超过 6 且 k 不超过 1,024。",
            "macroRole": "DeepInfer 先还原紧凑下标，再查页表得到 S13 的物理槽号。这里演示 L24，耗时比例是整步 Indexer 与选择的合计估算。",
        },
        {
            "id": "S13", "phase": "Decode", "title": "L24 双缓存融合注意力",
            "layerId": "L2", "chapterId": "06_FlashMLA源码", "relatedChapter": "07_DeepGEMM源码",
            "tensorShape": "64 个头 · 128 窗口 + 512 历史",
            "dtype": "FP8 窗口 + FP4 历史 → FP8 与 scale", "memoryIo": "满行 KV 逻辑量 210 KiB", "latencyShare": "以两路 KV 就绪为起点",
            "hardwareUnit": "SM100 · 融合 Decode", "sourceRepo": "FlashMLA",
            "sourcePath": "csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp#L618-L630",
            "sourceUrl": gh("FlashMLA", "csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp#L618-L630"),
            "microDetail": "64 头稀疏层走融合 Decode。128 × 528 B 的窗口和 512 × 288 B 的压缩记录共同归一化。融合核不做 Split-KV。普通 CUDA 解码即使关闭 batch invariant，也要预留宽度之和超过 640 才启用分片。",
            "macroRole": "输出交给分组 Wv 投影。210 KiB 只计算 L24 一个查询的有效 KV，不代表 HBM 实测量。请分开记录注意力与索引选择耗时。",
        },
        {
            "id": "S14", "phase": "Decode", "title": "跨域 EP64 的专家分发与合并",
            "layerId": "L2", "chapterId": "07_DeepGEMM源码", "relatedChapter": "08_DeepEP源码",
            "tensorShape": "384 个路由专家选 6 个，另有 1 个共享专家",
            "dtype": "FP8 激活 · MXFP4 路由权重", "memoryIo": "FP8 Dispatch 每份 5,376 B", "latencyShare": "分开记录到齐前等待与到齐后尾部",
            "hardwareUnit": "SM100 · 节点内 NVLink / 节点间 RDMA", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/models/v4_modules/mlp.py#L577-L616",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/models/v4_modules/mlp.py#L577-L616"),
            "microDetail": "本例假设 8 机各 8 卡，每机一个 NVLink 域。跨域走 DeepEP Hybrid Dispatch、DeepGEMM 分组矩阵乘及激活、DeepEP Combine。Decode 不等待 CPU 接收计数，尾声由 current_stream_wait 触发。",
            "macroRole": "单一 NVLink 域且精度满足条件时可改走 Mega-MoE。两条路径用不同的缓冲区。第 07 章讲分支和计算，第 08 章跟踪跨机收发。",
        },
        {
            "id": "S15", "phase": "Decode", "title": "子层间的移位 mHC",
            "layerId": "L2", "chapterId": "04B_mHC与Mega-mHC", "relatedChapter": "07_DeepGEMM源码", "tensorShape": "[查询行数, 4, 5,120]",
            "dtype": "BF16 / FP8", "memoryIo": "融合子层边界的理论下界 10d", "latencyShare": "检查融合路径和额外读写",
            "hardwareUnit": "满足条件时用 SM100 6-WG CTA", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/models/v4_modules/hc.py#L185-L219",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/models/v4_modules/hc.py#L185-L219"),
            "microDetail": "默认 hc_shifted=True，当前子层使用前一子层准备的 pre 系数。延迟结果完整且没有中间干预等条件成立时执行 Mega-mHC。首层入口和 Engram 干预等边界需另看分支。",
            "macroRole": "移位把当前混合与下一组系数的计算解耦。第 09 章的 96 线程 pre_big_fuse 是非移位实现的对照。",
        },
        {
            "id": "S16", "phase": "Decode", "title": "目标并行校验、拒绝采样与异步回填",
            "layerId": "L3", "chapterId": "11_DeepInfer推理引擎", "relatedChapter": "09_TileLang与TileKernels",
            "tensorShape": "LM Head vocab=129,280",
            "dtype": "fp32 logits → int32 tokens", "memoryIo": "平均产出约 208 tok/GPU-step", "latencyShare": "从采样开始到结果可见",
            "hardwareUnit": "SM100 (Verify/Sample Graph)", "sourceRepo": "DeepInfer",
            "sourcePath": "deepinfer/model_executor/layers/target_sampling.py#L470-L608",
            "sourceUrl": gh("DeepInfer", "deepinfer/model_executor/layers/target_sampling.py#L470-L608"),
            "microDetail": "CUDA 采样核按输入列数选择一次（≤1,024）或两次启动（>1,024）。执行拒绝采样，确定接受长度（图上假设均值 3.25），通过 store_mtp_info 异步回写 Pinned Buffer 供 ZOS 下一轮修正与延迟释放。",
            "macroRole": "验证当前草稿，按实际提交数修正进度，再为下一轮生成候选。编号用于跳转，各步骤跨轮交错。",
        },
    ]

    return {
        "prefill_128k": {
            "id": "prefill_128k",
            "label": "Prefill · 128K + 3FS 命中 120K / 128K + ViT",
            "subtitle": "EP4DP4 SM100 · C=131,072 · 单条后缀 8,192 · 保留 140 · 实际步时未测。图中 103.8 ms 对应每条后缀 4,096 的批次 [D]",
            "steps": prefill,
        },
        "decode_ep64": {
            "id": "decode_ep64",
            "label": "Decode · EP64 B_d=64 DSpark",
            "subtitle": "SM100 · 8 机 × 8 卡 · 128K · nextn=3 · τ=3.25。11.52 ms 借用单域基准作教学估算，非跨域实测 [D]",
            "steps": decode,
        },
    }


def parse_glossary_from_ch17() -> list[dict]:
    """Extract structured terms from Chapter 17 §7 Glossary tables."""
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
        hm = re.match(r"^###\s+[A-Z]\.\s+(.+?)(?:（\d+\s*项）)?$", line)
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


GITHUB_RE = re.compile(r"https://(?:github\.com|huggingface\.co)/[^\s\)\]>\"']+")
ENV_RE = re.compile(r"\b(DEEPINFER_[A-Z0-9_]+|NCCL_GIN_[A-Z0-9_]+|DG_[A-Z0-9_]+|EP_[A-Z0-9_]+|TL_[A-Z0-9_]+)\b")


def extract_title(md: str, fallback: str) -> str:
    for line in md.splitlines():
        s = line.strip()
        if s.startswith("# "):
            return s[2:].strip()
    return fallback.replace(".md", "")


APPENDIX_LABELS = {
    "附录_AI_Infra工程实战手册": "附录A 工程师学习路线与能力验收",
    "附录B_模型能力与评测条件": "附录B 模型能力与评测方法",
    "附录C_DeepInfer配置与运行时行为": "附录C DeepInfer 配置与运行时行为",
    "附录D_AI_Infra故障诊断手册": "附录D AI Infra 故障诊断手册",
    "附录E_系统设计与工程推演题库": "附录E 系统设计与工程推演题库",
    "附录F_生产部署验收与回退": "附录F 生产部署、验收与回退",
}


def short_label(filename: str) -> str:
    if filename.startswith("10B_"):
        return "10B Decoder 层的完整执行"
    if filename.startswith("16_"):
        return "16 模型架构演进"
    if filename.startswith("16B_"):
        return "16B 推理引擎横向比较"
    if filename.startswith("17_"):
        return "17 源码与证据中心"
    if filename.startswith("04_"):
        return "04 Engram 条件记忆"
    if filename.startswith("05_"):
        return "05 DSpark 推测解码原理"
    if filename.startswith("04B_"):
        return "04B mHC 与 Mega-mHC"
    if filename.startswith("05B_"):
        return "05B DSpark 运行时与调度"
    if filename.startswith("18_"):
        return "18 API 协议与 Prompt 编译"
    if filename.startswith("19_"):
        return "19 预训练与优化器"
    if filename.startswith("15_"):
        return "15 性能分析方法"
    if filename.startswith("附录"):
        return APPENDIX_LABELS[filename[:-3]]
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
            "shared_experts": tc["n_shared_experts"],  # DFlash overrides routed count and top-k only.
            "swa_window": tc["sliding_window"],
        })
    return layers


def main() -> int:
    commits = json.loads(COMMITS_JSON.read_text(encoding="utf-8"))
    cfg = json.loads(CONFIG_JSON.read_text(encoding="utf-8"))
    if ENVIRON_PY.exists():
        declarations = extract_environ_vars(commits["DeepInfer"]["commit"])
    else:
        declarations = json.loads(ENVIRON_SNAPSHOT.read_text(encoding="utf-8"))
    env_vars = reviewed_environment(declarations, commits["DeepInfer"]["blob_base"])
    if ENVIRON_PY.exists():
        ENVIRON_SNAPSHOT.write_text(json.dumps(declarations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    layers = build_layer_architecture(cfg)

    missing = [name for _,_,group in PART_DEFS for name in group if not (TEXTBOOK / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing chapters: {missing}")
    sync_tables(TEXTBOOK, PART_DEFS, commits, short_label, env_vars)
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
            headings = source_index.headings(md)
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

    practice = json.loads((ROOT / "scripts/examples/practice.json").read_text(encoding="utf-8"))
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
        "sources": source_index.collect(chapters, commits, json.loads(
            (SOURCES / "engine_commits.json").read_text(encoding="utf-8"))),
        "parts": parts_out,
        "chapters": chapters,
        "searchIndex": search_index,
        "modelBookmarks": json.loads((SOURCES / "model_bookmarks.json").read_text(encoding="utf-8")),
        "evidenceRules": {
            "A": ["源码", "固定版本的源码、配置或测试直接可查"],
            "B": ["官方说明", "官方技术报告、部署问答、README 或官方文档"],
            "C": ["第三方", "第三方独立分析、复测或社区材料"],
            "D": ["推导", "基于明示前提的计算、教学假设或建议"],
            "U": ["待核实", "公开材料未提供，或本次尚无法验证"],
        },
        "commits": commits,
        "pareto": POINTS,
        "labInputs": {name: (ROOT / f"scripts/examples/{name}.jsonl").read_text(encoding="utf-8")
                      for name in ("stream", "decode")},
        "practice": dict(practice, results=analyze(practice),
                         source=(ROOT / "scripts/practice.py").read_text(encoding="utf-8")),
        "training": json.loads((ROOT / "scripts/examples/training.json").read_text(encoding="utf-8")),
        "trajectory": json.loads((ROOT / "scripts/examples/trajectory.json").read_text(encoding="utf-8")),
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
        for rel in ("index.html", "app.css", "app.js", "arch_diagrams.js", "figure_guides.js", "performance.js", "training.js", "handbook.js", "handbook.css", "widgets.js", "layer-lab.css", "layer-lab.js", "labs.css",
                    "study.css", "decoder.js", "source-finder.js", "reader.css", "reader.js", "reader-tables.css", "reader-tables.js", "reader-theme.css", "reader-theme.js",
                    "part1.css", "part1.js", "part1-mhc.js", "part1-dspark.js", "part1-ced.js",
                    "lab-model.js", "labs.js", "lab-budget.js", "lab-benchmark.js", "lab-ptx.js", "lab-tracer.js", "lab-pipeline.js", "lab-parity.js"):
            src = DOCS_DIR / rel
            if src.exists():
                shutil.copy2(src, SITE_DIR / rel)
        shutil.copy2(out_file, SITE_DIR / "data" / "book_data.js")
        print(f"Mirrored to {SITE_DIR} for local legacy compatibility.")
    print(f"Stats: {payload['stats']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
