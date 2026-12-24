"""Join DeepInfer's declaration snapshot with reviewed consumer locations and operating notes.

The renderer, search index, glossary, and printed appendix all consume the same records.
Paths start inside deepinfer/ unless prefixed with csrc/.
"""
from __future__ import annotations

import ast
from collections import Counter

# Some expressions in the source are not literal defaults. Keep the original
# source in the snapshot. The two defaults set by EngineArgs assume a fresh process.
DISPLAY = {
    "GLOO_TIMEOUT": ("秒 → timedelta", "14400 秒（4 小时）"),
    "PREFILL_MAX_SUM_SEQLEN_K": ("int", "2097152"),
    "INDEX_ATTN_MEMORY_LIMIT": ("int", "10737418240 B（10 GiB）"),
    "XGRAMMAR_CACHE_LIMIT_BYTES": ("int", "10737418240 B（10 GiB）"),
    "DECODE_PERF_CACHE_TTL_SEC": ("int", "3600 秒（1 小时）"),
    "DFLASH_CONFIDENCE_HEAD_TEMPERATURE": ("float 或元组", "1.0"),
    "ENGRAM_FORCE_GPU_STORAGE": ("bool", "NVIDIA 关，Ascend 强制开"),
    "MAX_TOP_LOGPROBS": ("int", "1024"),
    "ZERO_OVERHEAD_SCHEDULING": ("bool", "NORMAL / COMPLETION 开，PROMPT 关"),
    "USE_MULTIMODAL_POOL": ("bool", "NORMAL / PROMPT 开，COMPLETION 关"),
}

INITIAL = {"GLOO_TIMEOUT": 14400, "PREFILL_MAX_SUM_SEQLEN_K": 2 << 20,
           "INDEX_ATTN_MEMORY_LIMIT": 10 << 30, "XGRAMMAR_CACHE_LIMIT_BYTES": 10 << 30,
           "DECODE_PERF_CACHE_TTL_SEC": 3600, "MAX_TOP_LOGPROBS": 1024,
           "ENGRAM_FORCE_GPU_STORAGE": False}

NOTES = {
    "ACCELERATOR": ("__init__.py#L13-L34", "决定扩展模块的平台目录。Ascend 还强制表驻留设备。核对实际加载的后端与设备。"),
    "COMPUTE_SUM_SMALLER_PROBS": ("model_executor/layers/target_sampling.py#L184-L196", "采样诊断。额外统计比所选 token 概率更小的概率质量。对照时固定候选空间。"),
    "JIT_CACHE_DIR": ("worker/runtime_config.py#L42-L48", "冷启动编译缓存根目录。TileLang 与 DeepJIT 各用子目录。核对实际路径、可写性与二次启动命中。"),
    "NCCL_NUM_SMS": ("platform.py#L77-L89", "NVIDIA 进程组把 NCCL 的最小与最大 CTA 数设为该值。用时间线看通信和计算的资源竞争。"),
    "USERBUFFER_COMM_SMS": ("model_executor/parallel_utils/userbuffer.py#L86-L97", "EP 通信 SM 预算。0 时取理论值与扣除计算预留后的设备上限中较小者，回看 EPBuffer 日志。"),
    "GLOO_TIMEOUT": ("worker/base.py#L354-L371", "Gloo 进程组超时。检查各 rank 是否到齐、谁最晚进入初始化，和设备核时长分开计。"),
    "REARRANGE_P2P_GROUPS": ("model_executor/eplb/shuffle.py#L229-L249", "EPLB 专家权重重排使用的 P2P 组数。核对分组与重排时的通信尖峰。"),
    "OVERRIDE_NUM_EXTRA_EXPERTS": ("model_executor/eplb/__init__.py#L24-L31", "每种布局的全组冗余专家总数下限。加到逻辑专家数后向上补齐到 EP 的倍数，再除以 EP 得每卡物理槽数。"),
    "EXPERT_COUNT_WINDOW_SIZE": ("model_executor/eplb/__init__.py#L105-L123", "专家热度统计窗口，单位为步。不能为负。启用周期重排时需在 1 和重排间隔之间，含两端。"),
    "EXPERT_REARRANGEMENT_STEP_INTERVAL": ("model_executor/eplb/__init__.py#L105-L130", "周期重排间隔，0 关闭周期重排。开启时首次延迟按四分之一周期初始化，至少一步。与计数窗口一起核对。"),
    "REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE": ("model_executor/eplb/__init__.py#L82-L89", "仅 NORMAL 处理预填充后的重排策略。把慢步和实际重排事件对齐，区分周期重排。"),
    "MOE_LB_STAT_INTERVAL": ("model_executor/eplb/__init__.py#L128-L134", "MoE 均衡统计间隔，必须为正。比较最慢 rank 时保持聚合窗口相同。"),
    "FORCE_LOAD_BALANCE": ("model_executor/models/v4_modules/engram.py#L175-L191", "压测用合成负载。还会准备替代的 Engram 输入。质量验收和真实流量回放须关，单列合成结果。"),
    "SHOW_EPLB_DETAIL": ("model_executor/eplb/__init__.py#L334-L348", "详细输出专家均衡信息。用来检查热点层和重排前后分布，注意日志开销。"),
    "PREFILL_MAX_SUM_SEQLEN_K": ("engine/llm_engine.py#L306-L324", "预填充批的累计键长度预算，包含上下文。区分已有历史长度和本步新增 query 数。"),
    "INDEX_ATTN_MEMORY_LIMIT": ("model_executor/models/v4_modules/index_attn.py#L110-L121", "索引注意力按部分和行宽反推分块行数，向下对齐到 8，最多 8192 行。连 8 行都放不下会失败。"),
    "USE_NEXTN_DECODE": ("config.py#L89-L96", "推测宽度 nextn。0 关闭，最大值来自检查点的 dspark_block_size。影响采样行数、草稿图与状态容量。"),
    "ENABLE_MTP_VARLEN": ("worker/base.py#L296-L313", "动态分配草稿验证长度。有主图时预热会加载或测量步时曲线。确定性采样要显式关闭。"),
    "MTP_DP_SYNC_ALGORITHM": ("config.py#L212-L221", "所有 rank 的有效策略须一致。auto 和 disable 保留本地 Q，simple 取上中位数，complex 还归约收益和时间。"),
    "MAX_BACKTRACKING_TOKENS": ("worker/model_runner.py#L113-L120", "业务回退上限。用于预填充保留长度下界。解码环形缓冲另按模型最大推测宽度留空间。"),
    "DFLASH_CONFIDENCE_HEAD_TEMPERATURE": ("model_executor/models/mtp/dflash.py#L66-L69", "草稿置信度温度。单值广播，逗号分隔的元组长度必须等于实际 nextn。区别于用户采样温度。"),
    "ENGRAM_PAD_TOKEN": ("model_executor/models/v4_modules/engram.py#L38-L58", "Engram 历史左侧填充 ID。查表位置不一致时先核对序列开头和压缩词表映射。"),
    "ENGRAM_FORCE_GPU_STORAGE": ("model_executor/parallel_utils/userbuffer.py#L132-L170", "决定查表存储是否用主机 RDMA。Ascend 即使传 0 也驻留设备，按 ENP 分片估算表和缩放，另查初始化峰值。"),
    "SAMPLER_FORCE_TOPK": ("model_executor/layers/target_sampling.py#L182-L194", "强制限制候选空间。0 表示不额外截断。改变后检查目标 ID 是否仍在候选内，并重算 logprob 容量。"),
    "MAX_TOP_LOGPROBS": ("model_executor/layers/target_sampling.py#L182-L190", "返回候选分数的静态容量。正值向上取整到 8 的倍数，取整后必须在 0 到实际候选数之间。"),
    "DECODE_TOKEN_BLACKLIST": ("structure_output/mask.py#L37-L44", "解码禁用的词表 ID。和逐行语法位图分别生效。排查无合法候选时检查两者的交集。"),
    "ENFORCE_EAGER": ("worker/model_runner.py#L74-L97", "开启则禁用主图及依赖它的采样图和草稿图。PROMPT 本身不用主图。可作同输入的执行路径对照。"),
    "ENABLE_CUDAGRAPH_TIMER": ("timer.py#L92-L105", "GPU 图内探针计时开关，在启动阶段缓存。分别保留开关前后的步时，评估探针对结果的影响。"),
    "CUDAGRAPH_BATCH_SIZE_INTERVAL": ("worker/cuda_graph_runner.py#L68-L82", "主图批量档距，目标采样图也读取该值。比较有效行、落入档位和补齐行，另测捕获开销。"),
    "TARGET_SAMPLING_ENFORCE_EAGER": ("worker/model_runner.py#L83-L91", "单独让目标采样走 eager。采样图还依赖主图可用和 driver worker 身份。"),
    "DFLASH_ENFORCE_EAGER": ("worker/model_runner.py#L92-L98", "单独让草稿走 eager。仅主图可用且 nextn 大于 0 时才有草稿图。"),
    "DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL": ("worker/dflash_cuda_graph_runner.py#L31-L43", "草稿图按请求数选档。不要把主图验证行数直接当作草稿图批量。"),
    "DECODE_PERF_CACHE_DIR": ("worker/decode_perf_cache.py#L72-L89", "解码步时曲线专用目录。清理会尝试删除目录内名称不合规的普通文件。不要混放 trace、日志、检查点或 JIT 文件。"),
    "DECODE_PERF_CACHE_TTL_SEC": ("worker/decode_perf_cache.py#L126-L144", "曲线读取有效期，单位秒。合规文件清理阈值比读取期限多 2 小时，命名不合规的文件不享受宽限。"),
    "KV_BLOCK_ALLOCATOR": ("engine/llm_engine.py#L261-L273", "全局 KV 页分配可选 freelist 或 buddy。状态槽始终使用 freelist，分开观察两个池的余量。"),
    "NUM_STATE_SLOTS_RATIO": ("worker/cache_engine.py#L137-L144", "状态槽数按最大序列数乘比例取整后加一，0 号保留。提高比例会占显存，不能直接提高调度并发上限。"),
    "PREFILL_STORE_EXTRA_STATE": ("worker/cache_engine.py#L96-L110", "允许 KV 存储视角为落盘重排多留状态空间。启用截断时还会叠加保留长度，区别于实际写盘字节。"),
    "PREFILL_STORE_EXTRA_SIZE": ("worker/cache_engine.py#L101-L110", "仅额外存储状态开启时加入窗口，单位为位置。结合落盘粒度核对跨轮命中。"),
    "XGRAMMAR_DEBUG": ("structure_output/matcher.py#L181-L201", "输出结构化解码的匹配器调试信息。记录第一个失败位置与结束状态。"),
    "XGRAMMAR_TIMEOUT": ("structure_output/matcher.py#L297-L338", "等待语法编译结果的超时秒数。请求中止后，已经运行的任务仍可能继续。分别监控请求超时和线程池积压。"),
    "XGRAMMAR_DISABLE_CACHE": ("structure_output/compiler.py#L14-L39", "关闭已编译语法缓存。测冷编译和热命中时分开记录 Schema 种类和并发。"),
    "XGRAMMAR_CACHE_LIMIT_BYTES": ("structure_output/compiler.py#L17-L39", "编译缓存字节上限。缓存开启且限制非正会告警，独立观察常驻内存与不同 Schema 数。"),
    "SO_BUILDER_CPUS": ("utils.py#L174-L187", "结构化输出构建线程的 CPU 绑定数量。检查容器可用主核，核数不足时可能初始化失败。"),
    "PREFILL_ATTEMPT_INTERVAL": ("csrc/engine/scheduler.hpp#L339-L360", "NORMAL 的 ALL 投票间隔，单位为解码步，至少 1。各 rank 都有预填充工作时才一起尝试。"),
    "PREFILL_ANY_ATTEMPT_INTERVAL": ("csrc/engine/scheduler.hpp#L339-L360", "NORMAL 的 ANY 投票间隔，至少 1。非零解码步上任一 rank 有活就一起尝试。它不保证墙钟等待上限。"),
    "ZERO_OVERHEAD_SCHEDULING": ("engine/arg_utils.py#L48-L60", "零开销调度 ZOS。首次创建 EngineArgs 时按引擎类型补默认值，已有环境值优先。核对启动日志与异步时间线。"),
    "LOGGING_INTERVAL_STEP": ("engine/stats_logger.py#L393-L408", "步统计的日志间隔。换算吞吐前核对计时窗口与新提交 token 数，留意汇总步的影响。"),
    "NCCL_MEMORY_SAMPLE_INTERVAL_STEPS": ("model_executor/parallel_utils/nccl_memory.py#L13-L25", "驱动侧 NCCL 通信器显存采样间隔，必须为正。使用同一周期对比快照。"),
    "GC_INTERVAL_STEP": ("worker/base.py#L94-L101", "worker 的 Python 垃圾回收间隔。COMPLETION 将配置值乘 10。延迟尖峰要和实际回收事件对齐。"),
    "YOCO_PREFILL_TRUNCATION_MODE": ("engine/llm_engine.py#L550-L564", "off 关闭截断。mask 保留查询行并限制窗口，compact 还裁掉部分查询行。开启时核对提示段 logprob 是否可用。"),
    "YOCO_PREFILL_KEEP_TOKENS": ("worker/model_runner.py#L113-L120", "预填充保留的 query 数。mask 和 compact 下至少为窗口加业务回退上限。当前示例建议 140，解码环容量另算。"),
    "BATCH_INVARIANT": ("worker/runtime_config.py#L51-L63", "批不变性会改变内核和部分归约选择。确定性采样另需关闭变长验证、固定 seq_seed。训推一致性要单独验证。"),
    "DISABLE_SYNC_GUARD": ("utils.py#L134-L149", "关闭前向与采样阶段的 CUDA 隐式同步检查。查异常同步时先确认保护仍在生效。"),
    "PROFILE_TORCH_CUDA_MEMORY": ("worker/base.py#L94-L106", "非空配置触发 PyTorch CUDA 内存历史记录。核对记录是否启用和快照写出点，两者分开验证。"),
    "ENABLE_MEMORY_TRACING": ("worker/base.py#L212-L228", "在容量探测阶段由 rank 0 记录并写出 profile_run 内存快照。注意区分启动峰值与运行期峰值。"),
    "PROFILE_HTTP_ENABLE": ("engine/llm_engine.py#L232-L242", "按需启动性能采集 HTTP 服务。检查可达范围和采集条件，实验结束后关闭。"),
    "PROFILE_HTTP_PORT_BASE": ("engine/profile_server.py#L110-L122", "采集服务端口基数。按基数加 driver GPU ID 计算，核对同机进程的端口。"),
    "TORCH_PROFILER_DIR": ("worker/base.py#L219-L226", "性能记录与容量探测快照的输出目录。确认写入权限和可用空间，避免与解码性能缓存共用目录。"),
    "USE_MULTIMODAL_POOL": ("engine/arg_utils.py#L48-L60", "多模态主机共享池。首次创建 EngineArgs 时按引擎模式补默认值，已有环境值优先。异步 H2D 完成后才能归还。"),
    "MULTIMODAL_POOL_SIZE_GB": ("shared_memory.py#L529-L538", "每 rank 的主机共享池容量，按 GiB 换算。估算节点预算时核实实际创建的池数。"),
    "MULTI_MODAL_BUFFER_SIZE": ("ve/multimodal_processor.py#L89-L99", "多模态输出队列容量，按结果条目计。队列满会阻塞 worker，先查消费端。"),
    "MULTI_MODAL_WORKER_TIMEOUT": ("ve/multimodal_processor.py#L263-L277", "存在未完成任务时检测多久没有任何输出，单位秒。非正时不检查。区别于每张图的独立截止时间。"),
}


def reviewed_environment(declarations, source):
    names = [row["name"].removeprefix("DEEPINFER_") for row in declarations]
    if Counter(names) != Counter(NOTES.keys()):
        raise ValueError(f"Environment coverage mismatch: {set(names) ^ set(NOTES)} or duplicate names")
    records = []
    for row, key in zip(declarations, names):
        if not row["url"].startswith(source + "/deepinfer/environ.py#"):
            raise ValueError(f"Version mismatch in snapshot for {key}")
        location, note = NOTES[key]
        if not location.startswith("csrc/"):
            location = "deepinfer/" + location
        kind, default = DISPLAY.get(key, (row["type"], row["default"]))
        # Use typed values in the offline checker. Keep labels and units out of parsing.
        initial = INITIAL[key] if key in INITIAL else ast.literal_eval(row["default"])
        choices = list(ast.literal_eval(kind[7:])) if kind.startswith("choice ") else []
        records.append(dict(row, type=kind, default=default, initial=initial, choices=choices,
                            doc=note, usage=source + "/" + location))
    return records


def environment_tables(records, table):
    groups = [
        ("平台、运行时与通信", ("Platform", "Runtime", "Distributed Communication")),
        ("专家与注意力", ("MoE & Expert Parallelism", "Attention")),
        ("推测解码、模型加载与采样", ("MTP", "Model Loading", "Sampling")),
        ("执行图、缓存与约束解码", ("CUDA Graph", "KV Cache Store", "Structured Output")),
        ("调度、观测、YoCo 与多模态", ("Scheduling", "Logging", "YoCo", "Profiling & Debug", "Multi-Modal")),
    ]
    sections, seen = [], set()
    for i, (title, categories) in enumerate(groups, 1):
        rows = []
        for r in records:
            if r["category"] not in categories:
                continue
            seen.add(r["name"])
            rows.append([f'`{r["name"]}`', f'`{r["type"]}` · {r["default"]}', r["doc"],
                         f'[定义]({r["url"]}) · [调用]({r["usage"]})'])
        sections.append(f"### 3.{i} {title}（{len(rows)} 项）\n\n" +
                        table(["完整变量名", "类型与默认值", "生效条件与核对方法", "源码"], rows))
    if len(seen) != len(records):
        raise ValueError("Missing environment category")
    return "\n\n".join(sections)
