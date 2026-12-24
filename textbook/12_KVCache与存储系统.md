# 第 12 章 KV Cache 与存储系统

A 又发来一轮对话。输入共有 128K 个位置，前 120K 在上轮已经算过，只有末尾 8K 是新的。**如果保存最近窗口的那台机器宕机，120K 历史还用得上吗？**

只要全局 KV 仍然可读，按公开的生产策略，编码器就只需多处理 128 个位置。它会把旧前缀最后一个块和 8K 新输入一起送入前向。本章要解释这个选择为什么成立，以及它如何改变显存、网络和 SSD 的预算。[命中策略](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L235-L245) [B]

## 1. 一次命中有两个答案

### 1.1 先确定可复用的前缀，再确定需要补的窗口

全局 KV（Global KV）保存长历史里供注意力检索的压缩记录。它随上下文增长，重算长前缀很贵。滑动窗口注意力（SWA）还需要最近一段位置的局部状态。这个状态有固定大小，可以用有限的重放代价近似重建。

因此，服务先问“全局记录连续命中了多长”，再问“这个边界附近有没有匹配的滑窗”。以下三种结果对应同一个输入。K 按 1,024 计。假设新后缀一次读入，开源演示设 `compact` 和 `KEEP_TOKENS=140`。

| A 的缓存状态 | 编码器本轮处理 | 新增的全局历史 |
| --- | ---: | ---: |
| 全局命中 120K，窗口也命中 | 8,192 | 8,192 |
| 全局命中 120K，窗口丢失 | 8,192 + 128 = **8,320** | 8,192 |
| 无可用前缀 | 131,072 | 131,072 |

第二行最重要。重新进入编码器的 128 个旧位置只负责恢复窗口，对应的全局 KV 仍然复用。把它们重复记入新增写入量，会同时算错命中收益和存储预算。[部署问答](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L237-L245) [B]

### 1.2 图 13 · 同一条请求的三种恢复路径

切换图中的命中条件，观察**旧前缀末尾**和**新输入末尾**。前者决定编码器要不要补 128 个位置，后者决定解码器在 Prefill 中保留哪些查询。两段通常相距很远。

```mermaid
%% arch: ch12-kv-bifurcation
flowchart TB
  A{"全局 KV 命中 120K？"} -->|否| B["全量读入 131,072"]
  A -->|是| C{"窗口可恢复？"}
  C -->|是| D["读入 8,192"]
  C -->|否| E["补 128，再接 8,192"]
  B --> F["解码器保留末尾查询"]
  D --> F
  E --> F
```

窗口重放有精度代价。设从 $s$ 开始重放，位置 $i$ 只能访问 $[\max(s,i-127),i]$。第一行看到的历史比原来少，多层堆叠后恢复出的状态可能与首次计算不同。验收缓存实现时，应该分别检查**命中区全局 KV 没被重写**与**重放后的输出质量**。两者需要不同的测试。[技术报告第 3.2 节](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=19) [B]

### 1.3 为什么还有 134、140 和 144

| 数字 | 谁使用它 | 约束什么 |
| ---: | --- | --- |
| 128 | 存储系统与注意力 | 前缀块粒度和 SWA 窗口恰好相同，含义分开 |
| 134 | 生产部署问答 | 窗口加 6 个回退位置，用于描述命中上限和保存形态 |
| 140 | 开源推荐的截断设置 | Decoder 在 Prefill 中保留的查询数，受业务回退下限约束 |
| 144 | 本章的开源运行配置 | 每层推理环容量，128 加上 16 个运行时预留 |

[B] 依照[生产命中策略](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L243-L245)，长度 $L$ 最多查到 $L-134$，再按完整的 128 位置块取连续命中长度 $H$。若在 $[H-128,H]$ 找到对应 SWA，直接从 $H$ 恢复。否则在已有前缀内回退一个块。无完整命中块时从零开始，不能得到负的恢复位置。

[A] [开源推荐值](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L23-L27) 需要显式启用，默认截断模式是 `off`。[预填充校验](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L111-L120) 要求保留数至少为窗口加业务回退上限。推理环还要容纳在途推测结果，计算见第 4 节。不能把开源推理环的长度直接代入生产的前缀查询规则。

## 2. 哪些数据要走网络

### 2.1 从元数据查询到最后一次写回

[B] [生产存储分工](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L163-L191)给出了一条可以按时间核对的路径。注意计算节点的主机内存同时承担两项职责，临时中转全局 KV 和短期保留 SWA。

```mermaid
flowchart TB
    C["入口 · CHECK 只读元数据"] -->|"命中长度决定路由"| P["Prefill 引擎接单"]
    S["3FS · 全局 KV"] -->|"异步取数"| H["主机共享内存"]
    H -->|"网卡经 PCIe 逐层换入"| P
    W["主机 DRAM · 滑窗状态"] -->|"命中才取"| P
    P -->|"活动 KV 和完整状态"| D["Decode 引擎"]
    D -.->|"新增全局 KV 异步写回"| S
    D -.->|"短期快照"| W
```

1. **入口先查元数据**。Entrypoint 向本地 `kvcache-store` 的 CHECK 角色查前缀哈希链。命中长度决定后续工作量，完成检查后才能据此路由。
2. **取数可以提前**。独立进程从 3FS 把数据拉入主机共享内存，利用请求排队或其他批次计算的时间。窗口若在别的机器上，由内存目录定位，经 400G VLAN 拉回。
3. **换入要赶在对应层消费之前**。引擎线程利用网卡做 GPUDirect RDMA（GDR），按层将细粒度块从主机内存搬到 HBM。第一层已准备好时，后续层仍可能在传输。晚到的数据会让对应的消费者停下来。
4. **跨池移交与跨请求保存分开进行**。Decode 要接着当前进度计算。下次请求允许从一个较早、对齐的边界重建。两者需要的内容不同。
5. **写失败不等于当前推理失败**。Decode 不依赖把在途 KV 卸载到 SSD 才能继续运行。新增全局 KV 异步写回，读路径必须严格校验，写失败可能表现为下一轮命中率降低。[写回策略与版本隔离](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L181-L201)

### 2.2 何时可以保存一份窗口

按[官方部署说明](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L215-L231) [B]，Prefill 只在最后一块尝试保存。保留末尾一个位置后向下取 128 的倍数。对 A，$(131072-1)$ 向下对齐得到 **130,944**。这说明本次算到了 131,072，不保证下一轮恰好有 131,072 处的窗口快照。

Decode 期间，每跨过一个边界就把设备窗口复制到单独的副本区。请求结束后使用最近完成的副本。投机执行可能越过边界，官方问答在这里解释了 6 个额外位置的用途。主机保留单份窗口，SSD 上只有全局 KV。`state_size_to_disk` 是开源接口的历史命名，不能仅凭变量名判断实际落点。

### 2.3 一个 120K 前缀到底有多大

沿用 [第 2 章的共享关系](./02_CED与Attention.md)。每条 Main KV 有 512 个 FP4 分量和 32 个缩放字节，每条 Indexer K 有 128 个 FP4 分量和 4 个缩放字节。[格式定义](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L95-L120) [A]

| 组成 | 单条记录 | 128 个原始位置 |
| --- | ---: | ---: |
| 主记录 | 256 + 32 = 288 B | 320 × 288 = 92,160 B |
| 索引记录 | 64 + 4 = 68 B | 320 × 68 = 21,760 B |
| 合计 | 356 B | **113,920 B** |

为什么有 320 条？[模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L59-L128)中 L2、L8、L14 每两个位置各存一条，L20 每个位置存一条。`3 × 64 + 128 = 320`。L24、28、32、36 虽然重新打分，仍复用 L20 的 K。[共享映射](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/hugging_face/config.py#L64-L89) 把计算来源与实际存储来源分开。

$$
(288+68)\times(1/2+1/2+1/2+1)=890\ \mathrm{B/token}
$$

这得到的是长历史的平均**有效载荷**。设备上还有分配对齐。`KVCacheManager.process` 依次切出索引与主记录，[finalize](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L424-L437) 将整个块的步长向上对齐至 `lcm(128, 288) = 1,152` 的倍数。于是每块占 **114,048 B**，末尾有 128 B 填充。

| 位置范围 | 页数 | 有效载荷 | HBM 对齐后 |
| --- | ---: | ---: | ---: |
| 命中 120K | 960 | 104.30 MiB | 104.41 MiB |
| 新增 8K | 64 | 6.95 MiB | 6.96 MiB |
| 完整 128K | 1,024 | 111.25 MiB | 111.375 MiB |
| 完整 1M，$2^{20}$ | 8,192 | 890 MiB | 891 MiB |

[D] 以上不含预留页、状态槽、分配器元数据和网络头。3FS 对象如何聚合这些块属于生产实现细节 [U]。用 960 个 HBM 页的步长估算网络载荷时，要明确传输是否包含填充。

## 3. 单机有空闲页，为什么仍接不了请求

### 3.1 两个资源池必须同时有空间

想象一台机器还剩 2,000 个全局 KV 页，却没有可用状态槽。A 的 1,024 个历史页放得下，它仍然不能开始运行。另一个极端是短请求结束后归还了许多槽，剩余页数却装不下一个新的长请求。

[A] [`BlockManagerMutexAcquire`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_manager.hpp#L175-L228) 先锁状态池，再锁页池，在同一临界区检查两个条件。资源暂时不足返回 false。单个请求即使独占池也放不下时，会报告 `can never allocate`。这是两种不同的处置。

- 全局页通过 `block_table` 从逻辑块号映射到物理块号。比如第 257 个位置（零基下标 256）在逻辑页 2、偏移 0。若页表为 `[31,9,42]`，读取物理页 42。
- 每条活动序列单独持有一个 `state_id`。总槽数为 `int(max_num_seqs × ratio) + 1`。`max_num_seqs=64` 且 `ratio=1.2` 时，共有 77 个槽，扣掉 0 号哨兵后有 76 个。它只给状态分配留余量，不会自动提高调度器的并发上限。[槽数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L140-L141) · [哨兵](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_manager.hpp#L29-L36)
- 分叉请求可共享历史页。若末页只填了一部分，两条分支继续写时需要分离末页。克隆完成之前不能复用源页。[分叉路径](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L419-L484)

### 3.2 页怎样分配，何时才算归还

[分配器实现](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_allocator.cpp#L16-L199) 提供 FIFO 和 Buddy 两种策略。FIFO 维护空闲队列，拿一页的成本很低。Buddy 把连续区间按二次幂组织，批量申请更容易取到相邻页，Decode 扩容时会优先尝试物理上的下一页。连续性有利于合并拷贝，逻辑顺序仍由页表决定。

下面保留[引用计数的释放循环](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_manager.hpp#L66-L83)。设两个请求共享 `[31,9]`，各自尾页为 42 和 55。释放第一个请求后，42 可以归还，31 和 9 的引用各从 2 降到 1。

```cpp
void free_blocks_nolock(const std::vector<int> &block_ids) {
    // 从尾部倒序扫。前缀共享块通常集中在数组前段，尾段大概率为独占块
    for (int end = static_cast<int>(block_ids.size()); end > 0;) {
        int start = end;
        while (start > 0) {
            int block_id = block_ids[start - 1];
            check_live(block_id);
            if (--ref_counts_[block_id] != 0) {
                break;                    // 遇到仍被其他序列共享的块，立即截断本段
            }
            --start;
        }
        if (start < end) {
            allocator_->free_batch(block_ids.data() + start, end - start); // 整段批量归还
            num_free_blocks_ += end - start;
        }
        end = start - 1;                  // 跳过上面已经递减过一次 ref_count 的共享块
    }
}
```

遇到共享页时 `break` 结束的是当前连续释放段。外层循环仍要越过刚减过一次的页，继续检查更早的引用。只看内层 `break` 容易在自己实现时漏掉共享前缀的计数。

### 3.3 物理页内部的偏移

下表按[索引与主记录的切片顺序](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L369-L410)列出一个块的字节偏移，区间右端不包含在内。共享层只取源层的视图，不再增加偏移。

| 源层 | 索引区起点 | 主记录区起点 | 末端 |
| --- | ---: | ---: | ---: |
| L2 | 0 | 4,352 | 22,784 |
| L8 | 22,784 | 27,136 | 45,568 |
| L14 | 45,568 | 49,920 | 68,352 |
| L20 | 68,352 | 77,056 | 113,920 |
| 页尾填充 | — | — | 114,048 |

Main 和 SWA 按条目将数据与 scale 紧邻放置。Indexer 在块内先放所有数据，再放所有 scale。以 L2 为例，前 4,096 B 是 64 条数据，接下来 256 B 是缩放因子。若按每行 68 B 交错解读这个区域，**总容量仍然正确，读出的值却会错**。[布局实现](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L255-L270) [A]

## 4. 同一个 StateBlock，三个大小

### 4.1 先选读者，再算字节

假设 A 刚结束 Prefill。把窗口留给下一次对话，可以省去届时的部分重放。把 A 立即交给 Decode，则对端需要全部活动状态，连尚未完成的压缩窗口也要能继续更新。两个读者对应两个切片。

| 消费者与条件 | 每条序列的字节 | 含义 |
| --- | ---: | --- |
| 生产问答的短期复用 [B] | **1,415,040** | 20 × 134 × 528，约 1.35 MiB，保存在主机内存 |
| 开源示例的 `state_size_to_disk` [A][D] | **1,520,640** | 20 × 144 × 528，约 1.45 MiB，可保存的低地址区域 |
| 同一示例的 `total_bytes_inference` [A][D] | **3,478,464** | 43 层窗口、压缩状态及对齐，约 3.32 MiB，供 P→D 移交 |

第一行来自[部署问答](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L217-L227)。后两行使用 [HF 模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L123-L156)，设 `nextn=3`（改成 5 结果相同）、业务回退上限 0、`compact`、保留 140、关闭 `DEEPINFER_PREFILL_STORE_EXTRA_STATE`。数值来自布局计算，不代表实测网络包长。两套公开材料没有说明实现差异来自哪次生产变更 [U]。

```widget:state-layout
```

### 4.2 按开源配置从头算一次

**第一步，计算每层窗口。** [推测宽度上限](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_config_loader.py#L8-L16) 取检查点的 `dspark_block_size=5`。只要开启推测解码，[运行时回退预留](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L232-L235) 就按两轮目标加一轮草稿的**最大宽度**计算。业务上限记为 $b$。

$$
R=\begin{cases}
\max(b,3\times 5+1), & \text{nextn}>0 \\
\max(b,1), & \text{nextn}=0
\end{cases}
$$

单层的每个位置有 512 B FP8 数据和 16 B scale。按 32 B 对齐，每层是 `align32((128 + R) × 528)`。这里 $R=16$，每层 76,032 B。[回归测试](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/tests/worker/test_state_cache_ops.py#L50-L70) 逐个检查了从 1 到最大宽度的布局一致性。把 `nextn` 从 5 降到 3 能减少验证工作，按这个实现不会缩小环。

**第二步，数物理窗口。** [层列表](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/hugging_face/config.py#L140-L159) 包括 40 层主干、1 个空的输出头占位和 3 个草稿层。[运行时迭代器](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layer_utils.py#L6-L16) 跳过空位。[`_has_SWA`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L628-L634) 看 `sink_mode`，得到 43 个窗口。截断开启时，前 20 层在保存区，其余 23 层留给当前推理。关闭截断时，43 层都计入可保存的 SWA 区。

**第三步，数独立的压缩状态。** L2、8、14 各拥有一个压缩比 2 的主压缩器。缓存边界需保留 `2 + 16 − 1 = 17` 行，每行是两组 512 维 FP32，三个合计 `3 × 17 × 2 × 512 × 4 = 208,896 B`。索引 K 确实需要存储，但本配置 [`use_kproj=True`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/hugging_face/config.py#L115-L133)，[`_needs_index_state`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L118-L137) 返回假，独立的 `ica_state` 占 **0 B**。

**第四步，拼装完整槽位。** 对照 [StateBlock 构造函数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L204-L246) 的字段顺序，先算各区长度，再将总步长按 `lcm(32, 528)=1,056 B` 向上对齐。

| 区域 | 字节区间，左闭右开 | 大小 |
| --- | --- | ---: |
| Encoder SWA | [0, 1,520,640) | 1,520,640 B |
| 消费者与草稿层 SWA | [1,520,640, 3,269,376) | 1,748,736 B |
| FP32 压缩状态 | [3,269,376, 3,478,272) | 208,896 B |
| 尾部对齐 | [3,478,272, 3,478,464) | 192 B |

### 4.3 保存接口为什么要传 TO_CE

[`select_state_slice_to_store`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L710-L764) 的两个参数共同说明读者需要哪份状态 [A]。

```python
# 未启用 extra state 时的关键选择，略去目标缓冲分配与复制
if not TO_CE:
    assert last_hit_position % KVSTORE_GRAIN == 0
state_size = cls.total_bytes_inference if TO_CE else cls.state_size_to_disk
src = state_cache[state_id, :state_size]
```

保存位置按 128 对齐，压缩比 2 在这里已形成完整组，下次不依赖半组累加器。P→D 可以发生在非对齐位置，所以要把压缩状态也带过去。开启 [Prefill 额外历史](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L96-L110) 时，源环比推理窗口更长，要先把两组窗口按位置重新排列，再为 CE 复制压缩状态。此时直接取源缓冲区的前若干字节会得到错误的时间顺序。

一个有用的验证是选取会让环绕回的长度，分别检查保存、恢复和继续解码。仓库的 [`test_yoco_swa_disk_and_ce`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/tests/worker/test_state_cache_ops.py#L667-L735) 特意用 385 这个非整块位置测试移交，用另一处对齐位置测保存。比较时要考虑哪些区段按设计没有保存。

### 4.4 从单条序列推到整卡

`max_num_seqs=64`、比例为 1.2 时有 77 个物理槽。按上面的无额外历史配置，[显存规划](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/base.py#L232-L256) 为活动槽和复制缓冲合计预留 `2 × 77 × 3,478,464 B ≈ 510.87 MiB`。这是池的预算，不能把 64 份主机短期快照代进去。

如果 **已扣除** 权重、工作区、图池和状态池后，还剩 $M$ 字节给全局 KV，一个简化的容量检查为 [D]

$$
1+\sum_i\left\lceil\frac{L_i+u_i}{128}\right\rceil
\leq \left\lfloor\frac{M}{114048}\right\rfloor
$$

这里假设没有共享页。1 是保留页，$L_i$ 是该序列已占位置，$u_i$ 是尚需预留的位置。实现按[序列长度、在途量及草稿](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/sequence.hpp#L292-L301)取界。A 在恰好 128K 处有 1,024 页，继续生成时还需新页。即使上式满足，仍要通过状态槽和序列并发限制。

- **NVIDIA**。[分配入口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/cuda_utils.cpp#L80-L92) 把申请量按 4 KiB 向上取整后交给 `cuMemAlloc`。这是内存申请粒度，和 128 个位置的逻辑页不同。
- **Ascend**。[KV 分配](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/asc_utils.cpp#L83-L103) 走设备 1 GiB 大页策略。[启动探测](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/base.py#L261-L289) 先形成统一计划，再按各 rank 可用大页的最小值收缩。单卡余额足够也可能受其他卡限制。
- **主机侧**。[共享内存分配](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/shared_memory.py#L60-L117) 展示了 2 MiB 透明大页和注册的做法。开源多模态池可以核验，生产 KV 换入是否复用相同封装尚未披露 [U]。

## 5. 3FS 怎么让任意 Prefill 节点复用历史

若历史全存在某台计算机上，路由器面对一个取舍。把新请求送回那台机器能命中，但它可能已经满载。换一台空闲机器又要重算。全局 KV 放到独立的共享存储池后，路由器可以按剩余计算预算选机器。存储和计算也能分别扩容。[部署取舍](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L171-L179) [B]

### 5.1 从逻辑键到存储分片

[3FS vnext](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/README.md#L5-L10) 提供面向 KV 的 Chunk API。沿 [KvCacheKey](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/KvCacheKey.h#L51-L129) 和 [KvCacheBlobMeta](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/KvCacheBlobMeta.h#L46-L260) 读一遍，注意元数据查询和读取大对象需要的 I/O 完全不同。

```mermaid
%% arch: ch12-3fs-vnext-arch
flowchart TB
    A["KV 客户端"] --> B["定位元数据和版本"]
    B --> C["按路由选择可用分片"]
    C --> D["凑齐 10 个匹配分片"]
    D --> E["必要时解码并校验"]
```

| 前缀 | 对象 | 在哪一步用到 |
| --- | --- | --- |
| `0x11` | KvMetaChunk | 读长度、校验信息、父键和分片组 |
| `0x10` | KvDataChunk | 小对象可走链式复制 |
| `0x13` | KvECFragmentChunk | 大对象拆成数据与校验分片 |
| `0x12` | KvGcChunk | 跟踪切换期间需要清理的片段 |

[演示配置](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/deploy/demo/kvcache/kvcache.toml#L16-L27) 有直接写 EC 的阈值。不能从这个值推出生产中一个 128 位置的页就对应一个对象。[存储引擎](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/storage/chunk_engine/README.md#L20-L81) 先写新位置，再用 RocksDB 批量提交元数据，读者持有的引用保护旧位置。这里解决的是对象一致性，模型版本能不能共享还要由服务层判断。

### 5.2 慢一个分片，为什么可能不用等

[B] [生产说明](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L105-L115)给出 10+2 纠删码和首轮发 11 取 10。数据被编码成 12 份，恢复要求 10 份有效数据。一次多读 1 份，最慢的 1 份可以不在关键路径上。**慢、超时、不可用**要分开判断。下面的 18 ms 延迟、补读时刻和固定首轮顺序都是教学假设 [D]。

```widget:kv-3fs-ec
```

[A] [KvCacheRead](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/KvCacheRead.cc#L715-L820) 先选可用分片，再建立 `ReadQuorum(k, expectedEtag)`。只有版本匹配的成功响应才有效。缺失原始数据片时需解码，随后校验。完成条件与所有底层 I/O 是否已经结束是两个问题。生产重试定时和调度参数未公开 [U]。

```cpp
  // 从路由表中筛选可用 EC 链，挑选 k + ec_read_extra_fragments 个分片（支持优先数据分片或随机洗牌）
  auto routing = txnClient_->getCurrentRoutingInfo();
  auto selectedResult = selectFragmentsToRead(*routing->raw(),
                                              ecChains,
                                              k, m,
                                              config.ec_read_extra_fragments,
                                              folly::Random::randBool(config.ec_read_prefer_data_fragments),
                                              context.randomSeed);
  CO_RETURN_ON_ERROR(selectedResult);
  auto &selectedIndices = *selectedResult;

  std::vector<ReadIO> reads;
  reads.reserve(selectedIndices.size());
  IOBuffer sharedBuffer(buffer);                   // 共享单个 IOBuffer，避免 N 次 shared_ptr 拷贝
  auto ecChunkId = getKvChunkId(blobId, KvECFragmentChunk);

  // 满足 quorum 需要 k 个 ETag 匹配分片
  ReadQuorum readQuorum(k, ecGroup.group.etag);
  for (auto idx : selectedIndices) {
    uint8_t *data = buffer.ptr() + idx * fragmentLen;
    reads.push_back(context.createGet(ecChains[idx], ecChunkId, fragmentLen, data, &sharedBuffer));
    reads.back().quorum = &readQuorum;
  }

  co_await context.batchRead({reads.begin(), reads.end()},
                             true /*failFastIfChainUnavailable*/,
                             context.ioTagCache.readEC,
                             /*failFastIfBandwidthThrottled=*/true);
```

### 5.3 写入、淘汰和容量要一起算

[B] [生产问答](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L185-L211) 给出的目标是 Agent 流量保留约 3 天、聊天流量约 7 天。回收由 3FS 的 GC 执行。低访问频率的数据能否留到目标时间，取决于水位、访问分布和写入压力，不能据此给单个键承诺固定过期时刻。

[GC 配置](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/gc_worker/service/GcWorkerConfig.h#L167-L313) 和[保留规则](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/gc_worker/service/GcRules.h#L37-L190)可用于追查表级配额、热门根节点、访问时间和优先级。磁盘恢复期间还要检查后台扫描与读请求的 I/O 竞争。生产使用的每张表的阈值未知 [U]。

给容量规划做两个独立校验 [D]。

1. **从写入量算**。令 $U$ 为每天真正新增、需要保留的全局位置数，$D$ 为天数，$w$ 为目标水位。忽略元数据和对象填充，裸容量约为 $890 U D \times 1.2/w$ 字节。若把 155 万亿 token/天中的 5% 作为假设的新增量，每天约 6.13 PiB 有效数据。需要单独测量输入重复、输出新增与写入失败，不能把其他模型的命中率直接代成这台集群的实测值。
2. **从节点规格算**。取[推荐规格](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L99-L105)每台 20 × 30.73 TB、逻辑预算 14.4 TB/GPU，假设水位 0.9。`614.6 × 0.9 ÷ 1.2 ÷ 14.4 ≈ 32` 张卡。还要检查带宽、尾延迟与失效重建时的余量。

[3FS 公布的观测](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/README.md#L54-L59) [B] 来自约 300 节点、100 PiB 的存储部署。日均读 6.3 TiB/s、写 530 GiB/s，单请求读中位延迟 14.7 ms。文中 95.0% 和 97.6% 分别属于 V4-Flash 和 V4-Pro，不能据此给 V4.1-Flash 标注线上命中率。

## 6. 命中率很高，首 token 仍然很慢

先让日志按同一请求串起检查、取数、换入、前向和移交。每一段记录起止时刻与字节数，比较命中、只命中全局历史、完全未命中三组。下表是排查顺序 [D]。

| 看到的现象 | 先做哪个区分 | 回到哪里查 |
| --- | --- | --- |
| 命中后排队前就慢 | 元数据检查慢，还是排队时间长 | 入口 CHECK 完成点和路由决定时刻 |
| 读带宽高但前几层停顿 | 数据到了主机，还是已经到目标层 HBM | 分层换入完成事件和首次读取 |
| 页数够却一直无法调度 | 状态槽耗尽，还是页仍被 pin | [双池分配](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_manager.hpp#L204-L228)和 [DeferredRelease](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L101-L120) |
| 仅恢复后结果异常 | 旧版本被错误复用，还是环偏移错误 | 权重、分词、用户组和布局版本，再查 `last_hit_position` |
| 只在跨池时出错 | 发送了短期快照，还是完整推理态 | `TO_CE`、两端的层数和字节步长 |

**可以从源码证明到哪里？** 单机分配、切片和 3FS 的对象读写机制有独立实现 [A]。入口、共享内存中转、跨机目录与写回策略有[官方描述](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L163-L245) [B]。两者之间的生产服务代码、目录淘汰实现、聚合策略与故障重试协议仍有缺口 [U]。

沿[请求追踪 S2](#lab:tracer@S2)看历史如何到达，再到 [S8](#lab:tracer@S8) 看移交。下一个问题是，A 读了 104.30 MiB 的旧记录，为什么不能直接用这个数除以网卡带宽来预测首 token 延迟？[第 13 章](./13_GPU硬件执行原理.md)从等待关系开始。
