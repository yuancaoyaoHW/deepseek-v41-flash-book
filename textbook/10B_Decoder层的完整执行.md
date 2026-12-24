# 第 10B 章 一次 Decoder Layer 怎样执行，沿 L20、L24、L25 追到底

在 L25 的注意力执行记录里找不到 Top-K。模型仍然能生成文字。这一定是漏算了吗？

先翻到 L24。它确实做了 Top-K，却没有给全局缓存写入新的键。继续往前翻，这组全局记录最后一次写入在 L20。层号从 0 开始。现在要查三件事。**谁写下可以读取的数据，谁决定这一行要读哪些位置，谁拿这些位置做本层的计算？** 在这三个问题上，相邻两层可能给出不同答案。

本章把[注意力核](./06_FlashMLA源码.md)、[矩阵乘](./07_DeepGEMM源码.md)、[跨卡通信](./08_DeepEP源码.md)、[融合小算子](./09_TileLang与TileKernels.md)和[位置选择](./10_DeepSelect源码.md)放回同一次前向。想先跟一行走，可以直接切换下面的层号。再往下读，逐项检查图上的连线能否在源码里找到。

```widget:decoder-walk
```

## 1. 先把一行输入交给下一层

### 1.1 一条请求有很多行，一行也有很多头

沿用[请求 A](./00B_全栈因果地图与单请求解剖标本.md)。我们先看一次**稳态 Decode**，固定 CP1、每卡 64 条请求、每条有 3 个草稿送检。设同一前向中本卡实际处理的行数为 $T$，忽略图回放补行，$T=64\times(1+3)=256$。提议是否被接受要等目标模型完成。即使最终只提交两个词，这四行也已经算过了。

先在第一条请求里挑一个查询，令这行可见的全局位置恰有 131,072 个。其他行的因果边界可能不同。记查询行号为 $t$，序列内位置为 $p$。批内第 0 行完全可能对应第 131,071 个位置。排查时把 `request_id`、本轮行号、逻辑位置和页表同时记下，才能在下一层找到同一行。

再看 **compact Prefill**。单条请求全局历史和窗口都命中，本轮新增 8,192 个位置，一次读入，后段只保留 140 个查询。到了 L20，**写全局记录要用 8,192 行，后半段计算用 140 行**。本章不把 CP 分片、图像编码、采样与草稿前向算进一层。条件改变时先回到第 7 节。

### 1.2 三个层号，各自负责什么

[A] 从 [HF 的共享配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L105-L127)读四个量。全局 KV 源层列表在 20 结束。索引结果的源层列表继续到 24、28、32、36。候选块的源层单独指定为 20。最后还要查[适配器如何建立各张映射](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/hugging_face/config.py#L64-L89)，因为 **索引键 K 的来源和选中下标的来源是两张映射**。这份配置没有另给 `index_k_source_layer_ids`，因此它沿用 KV 源列表。

| 这一层做什么 | L20 · Full | L24 · Reindex | L25 · Reuse |
| --- | --- | --- | --- |
| 读入当前主干 | L19 的输出 | L23 的输出 | L24 的输出 |
| 本层查询 Q、局部窗口 SWA | 自己算 | 自己算 | 自己算 |
| 全局主记录 `ca_cache` | 写 L20 的数据 | 读 L20 | 读 L20 |
| 索引键 `ica_cache` | 另行投影并写入 | 从 L20 读 | 映射到 L20，本层不打分 |
| 候选块号 | 产生，留给后面的重选层 | 读 L20 的块号 | 不读取候选池打分 |
| 本次全局位置 | 自己在全域选 | 自己在候选域选 | 直接取 L24 的结果 |
| 主注意力、输出投影、MoE | 执行 | 执行 | 执行 |

`Full` 指这层同时拥有全局记录和选择职责。L20 的主注意力仍然稀疏。`Reuse` 减少的是索引打分与选择，L25 仍有新的 Q、自己的局部 KV 和不同的专家输入。

```mermaid
%% arch: decoder-owners
flowchart TB
  A["L20 写全局主记录"] --> E["L20–L39 读取共享主记录"]
  A -->|"从旋转前的向量分出"| B["L20 写索引 K"]
  B --> C["L20 全域打分"]
  C --> D["本组 Top-512 供 L20–L23"]
  C --> G["候选块号，最多 2,048 个"]
  G --> H["L24 池内打分"]
  B --> H
  H --> I["新 Top-512 供 L24–L27"]
  G --> J["L28、32、36 也从 L20 取候选"]
  I --> K["L25 用自己的 Q 和窗口计算"]
  E --> K
```

注意图中没有 L20 的最终 Top-512 到 L24 检索域的箭头。若一条记录在 L20 的最终排名是 513，只要它所在块被选中，L24 仍可能把它排到第一。反过来，若块没有入池，即使 L24 给它的理论分数最高也无法选中。可以在[第 02 章](./02_CED与Attention.md)的七位置例子里制造这两类情况。

### 1.3 先查配置映射，再看前向临时值

[A] 这段代码重现[最近源层规则](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/cross_layer.py#L95-L142)。下标从 0 开始。省略了前两层纯窗口和三层草稿，单独看主干的后 20 层。

```python
kv = [2, 8, 14, 20]
pick = kv + [24, 28, 32, 36]
def source(owners, layer):
    return max(i for i in owners if i <= layer)

for layer in (20, 21, 23, 24, 25, 27, 28, 39):
    print(layer, source(kv, layer), source(pick, layer))
```

在 L25 得到 `25 20 24`，到 L28 变成 `28 20 28`。[SharedLayerTopology](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/cross_layer.py#L12-L33) 在初始化时确定关系。[CrossLayerRuntime](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/cross_layer.py#L236-L281) 保存本轮活动值，[外层循环](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L197-L255) 每次前向重新创建它。注意两个“复用”的时间范围。

- **跨生成步。** KV 页要留给后续查询。分配时，消费者的 [主记录和索引键直接引用源层的视图](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L371-L405)。窗口空间按层独立切分。
- **同一轮跨层。** 当前查询的 `topk_indices` 只需服务这一组选址相同的层。下一位选择者改写引用。L28 仍从 L20 的 `block_candidate_idxs` 取候选，不会拿 L24 的最终 512 个位置继续缩小范围。

把上一步的 Top-K 留到下一步复用，会让新查询错读旧选择。把全局 KV 随一组 Top-K 一起释放，会让后面的组失去历史。

## 2. 反过来看函数返回值，四路残差去了哪里

### 2.1 一层调用的外框

在 [DeepseekDecoderLayer.forward](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L97-L175) 下断点，首先会看到一个看似矛盾的现象。四路残差的逻辑状态是 `[T,4,5120]`，而层与层之间传递的第一个参数可能只是 `[T,5120]`。要连第二个参数 `residual` 一起读。

```mermaid
%% arch: decoder-path
flowchart TB
  A["上一层的单路结果和延迟合并数据"] --> B["attention 入口 · 合回、读出与归一化"]
  B --> C["Q 投影与本层 SWA"]
  B --> D["全局 KV 与位置 · 按层分支"]
  C --> E["稀疏注意力，共用归一化分母"]
  D --> E
  E --> F["分组 Wv 与输出投影"]
  F --> G["FFN 入口 · 合回、读出与归一化"]
  G --> H["门控、路由专家与共享专家"]
  H --> I["单路结果与新的延迟数据"]
  I -->|"下一层入口或主干末尾"| J["完成 FFN 的残差合并"]
```

把计时器、类型包装和特殊层钩子暂时收起来，稳态控制流可以这样读。下面的变量名强调对象的所有权，完整签名以原函数为准。

```python
# 阅读伪代码。carry 是下一次合并仍要用的状态。
x, x_bf16, carry = attn_norm_forward(previous_output, carry)
attn_result = attention(x, x_bf16, cache_of_this_layer, meta, shared)
u, u_bf16, carry = ffn_norm_forward(attn_result, carry)
ffn_result = moe(u, u_bf16, meta)
return ffn_result, carry
```

`x` 可能是 FP8 数据和缩放的二元组。`x_bf16` 为仍需高精度输入的投影保留 BF16 视图。`u_bf16` 还要交给路由器。把元组中的缩放当成第二份隐藏状态，会在第一个低精度投影处就比错。

### 2.2 一次延迟合并怎样跨过层边界

[A] [两个入口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L110-L153) 都会调用 `_hc_fused_post_pre`。设上一子层输出为 $y$，合并前四路为 $X$，沿用[第 04B 章](./04B_mHC与Mega-mHC.md)的列向量约定，写回逻辑为 $X'=BX+Cy$。移位读出使用已经准备好的 $A_{\rm prev}$，得到下一子层的单路输入，再做归一化。前一子层留下的混合矩阵、写回系数和残差不能提前覆盖。

[融合门槛](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L184-L219)包含输入为二维单路结果、已有完整延迟数据、结构允许融合，且没有中间干预。满足时可以由 Mega-mHC 承担相邻边界的工作。否则先完成旧的 post，再处理干预和下一次 pre。L20、L24、L25 自身没有 L1/L14 的 Engram 钩子，仍须检查其余条件。`20d → 10d` 讨论的是指定边界的理论读写，不能换算成整层两倍加速。

**跟 L25 多走一步。** L25 的注意力输出在它自己的 `ffn_norm_forward` 处合并。L25 的专家结果通常到 L26 的 `attn_norm_forward` 才合并。主干最后一层没有下一层接手，由[主循环末尾](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L240-L257)收尾。若两份实现一个立即写回、一个延迟写回，比较时应取两边都完成合并的同一条边。

## 3. L20 怎样同时生产数据和两份目录

### 3.1 三条投影线，三种用途

[A] 固定版 [HF 适配器](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/hugging_face/config.py#L41-L49) 设置 `yoco_swa_share_hidden=False`。因此这里的窗口投影使用各层当前输入；不要把全局 KV 的共享推广到 SWA。L20 是后段第一个消费者，也是全局 KV 的源。Decode 时它可以取[自己本轮的归一化输入](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L499-L541)做全局投影。这份配置在后面没有第二个全局 KV 源，是否长期捕获共享 hidden 还需看[消费者检查](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L24-L52)。

| 数据线 | 输入 → 输出，按逻辑形状 | 后续用途 |
| --- | --- | --- |
| 当前查询与 SWA | `[T,5120] → [T,1280+512]` | 前 1,280 维是 Q 的低秩中间量，后 512 维准备本层窗口 |
| Q 的第二次投影 | `[T,1280] → [T,32768+4096]` | 64 × 512 给主注意力，32 × 128 给索引器 |
| 索引头权重 | `[T,5120] → [T,32]` | 将 32 个索引头的匹配分数合成一个分数 |
| 全局主记录 | `[T,5120] → [T,512]` | L20 压缩比为 1，归一化后分出主记录和索引键 |

这里写的是四个可观测结果。后三项中的第二次 Q 投影依赖第一项，另外两路从输入分出。检查 [Q 投影的拼接](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L298-L326)、[压缩器和索引器的创建条件](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L341-L393)。`Wq.A` 后的 RMSNorm 不能省掉。FlashMLA 接口名中的可选 Q-Norm 位于更后的边界，V4.1 关闭的是那一项。

### 3.2 先看共享主记录，再找索引键

L20 每个位置写一条全局记录。用一条 512 维向量 $v$ 表示主分支归一化后的结果。这里的分叉发生在 RoPE 之前。

1. **主支。** 在相应位置旋转，再按每 16 个元素一个 E4M3 scale 做 FP4 打包。512 个四位值和 32 个缩放共 288 B。写进 `ca_cache`。
2. **索引支。** [主压缩器](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/compress.py#L159-L195)按需返回旋转前的 $v$。[KProject 和索引存储](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L130-L159) 用它产生 128 维索引键，做自己的归一化和位置旋转，再按每 32 个数一个 UE8M0 scale 打包。64 B 数值加 4 B 缩放，写入 `ica_cache`。
3. **窗口支。** 来自本层的另一份投影。每行 FP8 数据 512 B，缩放 16 B，写入 `swa_cache` 的指定环槽。[局部记录准备](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L433-L485)区分 Prefill 与 Decode 的落点。

若先把主记录解包再拿去生成 K，输入已经经过旋转和有损量化。即便两个缓存形状都正确，后面的排序也可能偏离。建议优先比对主支旋转前的向量、索引投影结果和两个分支各自的位置编号。

### 3.3 选择两次，不能交换顺序去做串联筛选

把索引器缩到一个查询。对有效位置 $j$，将权重投影和缩放合并到 $a_h$ 中，参考语义可写成

$$
s_j=\sum_{h=1}^{32} a_h\,\max(0,\langle q_h^{\rm idx},k_j^{\rm idx}\rangle).
$$

看 [HF 的打分顺序](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L540-L580)和 [DeepInfer 的索引 Q 量化](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L161-L176)。先对各头的点积做 ReLU，再按头权重合并。这是检索分数，主注意力会用不同的 Q 和键重新计算自己的权重。

在固定的 Decode 入口，L20 走 [`fp8_fp4_paged_mqa_logits`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L418-L451)。接口名允许多种格式，本快照的[索引 Q/K 选择 FP4，权重和部分和用 BF16](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L85-L111)。打分后同一个 `p_sum` 有两个读者。

- **选块。** 每 8 项取有效最大值。最新有效块优先保留，最多选 2,048 个块号。无效位置不参与竞争，见[参考归约](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/candidate_blocks.py#L51-L74)。优先级只作用于块分数。
- **选位置。** 从原始行直接挑最多 512 个位置，交给 L20–L23 的主注意力。不能先把原始行裁成 512 个，再试着恢复那 2,048 个块。

[实际顺序](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L480-L511)先准备块号，再选本组位置。`sorted_index=True` 使下标按位置排列，不能拿返回的第一项当作最高分。`end` 传入的是有效边界。输出中的 `-1` 要一直当成无效槽。

### 3.4 有效长度为什么不同于工作区宽度

对这条 128K 查询，L20 需要考虑 131,072 个有效分数。仅按 BF16 有效项计约 256 KiB。实际 dense 路径还传入 `max_kv_len`，它来自运行时允许的最大长度。配置的最大值、当前行的有效长度、实际分配的行距可能是三个数。不能从第一个数值推得真实显存流量。

[D] 若先只看本轮保存的整数目录，256 行 × 2,048 个块号 × 4 B 为 **2 MiB**；256 行 × 512 个下标 × 4 B 为 **0.5 MiB**。前者跨过多个重选组。后者在进入下一个选择者时由新结果替代。它们都不计进长期历史的 890 B/位置。

## 4. L24 只重选，L25 为什么还要读缓存

### 4.1 L24 用自己的问题重新找证据

在 L24 的[索引判断](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L558-L622)中，`has_local_index` 为真，`is_kv_source` 和 `is_index_k_source` 均为假。这里仍会产生 4,096 维的索引 Q 和 32 个头权重。它读 L20 的索引 K 与候选块，切到 `fp8_fp4_paged_sparse_mqa_logits`。**稀疏发生在打分之前**，有效分数最多 $2048\times8=16384$ 项，满行 32 KiB。

最后一块可能只有一部分有效。若历史长度为 131,069，则最后一块只有 5 项。假设之前的 2,047 个入选块都完整，这行有效宽度是 `2047 × 8 + 5 = 16,381`。这能解释为什么[紧凑长度](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/candidate_blocks.py#L103-L112)也要随行传入。只检查固定容量会让未写满的尾部被误选。

### 4.2 从下标 13 到槽号 453

沿用[上一章](./10_DeepSelect源码.md)的候选块 `[2,8,…]`。L24 在紧凑分数数组中选中下标 13，注意力能直接读缓存第 13 行吗？

```widget:decoder-slot
```

[D] 按零基编号，`13 // 8 = 1`，`13 % 8 = 5`。取第 1 个候选槽里的块号 8，逻辑位置为 `8 × 8 + 5 = 69`。随后才查本请求的页表。

| 约定 | 逻辑页与页内偏移 | 示例映射 | 物理槽 |
| --- | --- | --- | ---: |
| 第 10 章缩小页，每页 64 个位置 | 1、5 | 页 1 → 页 3 | 197 |
| 本章每页 128 个位置 | 0、69 | 页 0 → 页 3 | 453 |

第二行采用本版 [128 个位置的页长](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/model_metadata_utils.py#L133-L139)，物理页 3 是特意选的例子。需要核对的是[紧凑下标还原](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/candidate_blocks.py#L156-L171)和[页表转换](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L491-L511)的次序。L20 的全域位置已经是序列内下标，跳过第一步。L25 读到的已是转换后的结果，两步都不再做。

### 4.3 L25 拿到同一串整数，为什么输出会变

L25 没有自己的索引器。因此 Q 第二投影的输出只剩 `64 × 512 = 32,768` 列，[拆分函数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L487-L497)返回的索引 Q 为空。在 [`_compute_kv_ca_index`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L558-L622) 中，代码沿 `elif self.is_sparse` 分支直接读取 `cross_layer_runtime.topk_indices`，它指向 L24 本轮产生的张量。这里也没有从候选块另取一份 16,384 项分数的操作。

现在只取两个被选中的全局记录，看它们的值向量在某个坐标上分别为 2 和 6。暂时省掉其他记录、局部窗口和 sink，考察缩放后的注意力 logits [D]。

| 层 | 同样的两个位置 | 自己的 logits | softmax 权重 | 输出坐标 |
| --- | --- | --- | --- | ---: |
| L24 | 69、104 | 0、0 | 1/2、1/2 | 4 |
| L25 | 69、104 | 0、ln 3 | 1/4、3/4 | 5 |

这个差别只需要本层 Q 变化就能产生。真实网络中，两层的局部窗口、sink、投影权重也可能不同。若实现把 L24 的浮点输出直接送给 L25 的输出投影，就漏掉了 L25 的主注意力。

### 4.4 从三层推到全部后 20 层

全局数据生产 1 次，索引打分 5 次，其中全域 1 次、候选内 4 次。其余 15 层复用位置。局部窗口与主注意力却各有 20 份工作，层间还有 20 次前馈。

令 $n_t$ 为行 $t$ 的有效历史长度，$c_t$ 为它在候选池里的有效项数。下式统计**合并索引头后的有效分数个数**，没有乘头数、向量维度，也没有算选块归约和 Top-K [D]。

$$
N_{\rm score}=\sum_{t=1}^{T}(n_t+4c_t),\qquad
c_t\leq \min(n_t,16384).
$$

若先把 256 行都看作满 128K、候选满宽，得 `256 × (131072 + 4 × 16384) = 50,331,648` 项。若每条请求四行依次能看到 131,069 到 131,072 个位置，且每行选满块数，三行分别缺 3、2、1 项，按本卡的 64 条请求修正 `64 × (3+2+1) × 5 = 1,920` 项，得到 **50,329,728**。两者与实际运行的 padded 指令数仍可能不同。

## 5. 选址之后，三个层都要走完的路

### 5.1 把整数目录和数据页交给 FlashMLA

[A] [Decode 的调用方](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L687-L729) 给出两对输入。`key_cache` 和 `indices_in_kvcache` 指向本层局部窗口与槽号；`key_cache_extra` 和对应的 extra 下标才指向共享全局记录。`ica_cache` 为检索服务，到这里已经完成职责。

在每个头中，把有效窗口和全局记录放进同一个归一化。令 $z_j=q^\top k_j/\sqrt{512}$，$b$ 为本头的 sink logit，$W,G$ 分别是两路有效记录。把 sink 看成值为零的一项。

$$
o=\frac{\sum_{j\in W}e^{z_j}v_j+\sum_{j\in G}e^{z_j}v_j}
        {e^b+\sum_{j\in W}e^{z_j}+\sum_{j\in G}e^{z_j}}.
$$

[D] 两路分别保存的记录即使覆盖了同一段文本，也不能仅凭时间位置相同就删掉其中一条。两路是不同投影。若窗口贡献未归一化质量 1、全局贡献 3，分别归一化后直接相加会丢失 1∶3 的比例。参见[第 06 章分块合并](./06_FlashMLA源码.md)。

| 满载的一行查询 | 计数 | 有效记录量 |
| --- | ---: | ---: |
| 本层局部窗口 | 128 × 528 B | 66 KiB |
| 全局主记录 | 512 × 288 B | 144 KiB |
| 合计 | 640 条 | 210 KiB |

只有一个 KV 头，表中未把缓存放大 64 份。256 行的逻辑引用量为 52.5 MiB。L25 即使不打分也可能引用这么多。缓存命中、同批复读、分块、索引、缩放搬运和实际事务粒度都会改变硬件计数器读数。

### 5.2 输出为什么要从 32,768 维绕过 8,192 维

[后端](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/attention_backend.py#L73-L137) 区分普通核与融合核。本章的稀疏、64 头路径满足[融合注意力判断](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L89-L101)。在此路径上，主 Q 的位置旋转、注意力、输出的共轭旋转与量化连在一起，返回 FP8 和缩放。普通路径返回 BF16，调用者还得处理输出旋转和类型转换。比较数值时先放到相同的旋转、分组和精度边界。

逻辑上先将 64 个头分成 8 组，每组 8 头，每头 512 维。每组独立做 $4096\to1024$ 的 Wv 投影，拼成 8,192 维后再做 $8192\to5120$ 的输出投影。读[通用实现](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L201-L240)时，`bhr,hdr->bhd` 中的 `h` 对应组，`r` 是一组的 4,096 个输入分量。加载期可能[预排列 Q 和 Wv 权重](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L118-L159)，直接按未重排的头编号比较物理切片会错位。

**拿一张张量快照核对规模。** 设 256 行都有效，把下列中间结果统一换算成 BF16 等价大小，每个数按 2 B 计 [D]。例如 L24 的第二投影比 L25 宽 4,096 列，因此差 `256 × 4096 × 2 = 2 MiB`。这一差值与候选块号恰巧同样大，二者的形状、类型和生存时间完全不同。

| 观察位置 | 每行元素 | 256 行的 BF16 等价大小 | 在哪几层核对 |
| --- | ---: | ---: | --- |
| 单路输入与最终投影输出，各一份 | 5,120 | 各 2.5 MiB | 三层，未计四路残差 |
| 低秩 Q 与窗口投影 | 1,792 | 896 KiB | 三层 |
| 主 Q 加索引 Q | 36,864 | 18 MiB | L20、L24 |
| 仅主 Q | 32,768 | 16 MiB | L25 |
| 八组 Wv 拼接 | 8,192 | 4 MiB | 三层 |

若抓到的张量只有上表一半大小，先看它是否已经转为 FP8，缩放是否单独存放。融合路径可能连中间张量都不落地。按行求和无法得出显存峰值，算峰值还要知道各缓冲区何时分配、何时释放、能否共用空间。

### 5.3 用哪个核，需要同时查看三处开关

| 边界 | 条件成立 | 未采用该捷径时 |
| --- | --- | --- |
| 输入投影 | `v41f_qkv_lora_decode` 产生主 Q、可选索引 Q，并写 SWA | 分开做第一投影、窗口准备和 Q 第二投影 |
| 核心注意力 | `fused_norm_rope_attn_rope_cast` | 普通注意力，核外完成前后处理 |
| 输出投影 | `v41f_wv_o_proj` | 分组 `fp8_einsum` 接 `out_proj` |

[A] 第一处在[初始化时检查维度、权重、量化、归一化和批不变设置](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L53-L86)，到[调用时](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L108-L154)还要检查非空 Decode、窗口和 SM 数。它不会代替 L20 单独的全局主记录投影。第二处有独立的[融合参数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L168-L199)。第三处另看[输出投影门槛](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L35-L51)与[实际分发](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L89-L105)。不能只看到一条 fused 内核就把三处都记成已融合。

沿[分开执行的 Decode 路径](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L846-L917)，辅助 KV 流先等待主流产生输入，窗口准备可与主流的 Q 计算重叠。主流会在往下使用结果前等待辅助流。下断点调试时如果每一步都同步设备，就改变了原来想观察的重叠关系。用事件确定图上的先后，计时另做一轮。

## 6. MoE 如何把一行送出去再收回来

### 6.1 先恢复当前行，再分出专家行

[FFN 入口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py#L132-L153)合并注意力结果，读出归一化输入。对每行得到 384 个逻辑路由分数，模态偏置影响入选名单，权重从未加偏置的分数取回。对照[门控参数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L365-L403)中的 `mask`、`force_random`、`to_physical_map`，先确定走的是自然路由还是合成均衡实验。

把刚才那一行的 5,120 维向量记为 $u$。按[第 03 章的自然路由](./03_MoE与专家路由.md)，门控先算 $s_e=\sqrt{\operatorname{softplus}(W_e u)}$，用 $s_e+b_e$ 选出集合 $S$。对入选专家，权重是 $w_e=1.5s_e/\sum_{j\in S}s_j$。逻辑编号再映射到本轮的物理槽。共享专家不占这六个名额。

[D] 设入选的六个原分是 `[2,1,1,1,1,1]`。第一个权重为 $3/7$，其余各为 $3/14$，合计 1.5。只看一个输出坐标，若六个未乘权的专家输出为 `[7,0,0,0,0,0]`，共享专家输出为 2，合回值为 $7\times3/7+2=5$。若下投影前已乘权，Combine 再乘一次就会得到 $23/7$。因此核对路由时除了记录专家编号和权重，还要记录权重在哪一步生效。

[D] 256 行各选 6 位，源卡共有 1,536 份专家指派，另有一个共享专家处理本地 256 行。固定 DP64 与 EP64 共用 64 张卡，整组产生 98,304 份指派。除以 384 个逻辑专家是平均 256 行；若有 448 个物理槽，按物理槽平均约 219.43 行。真实核还要看每个槽的实际输入和对齐，不应把 1,536 当作某张收件卡的固定行数。

```mermaid
%% arch: decoder-ep
flowchart TB
  A["FFN 读出与门控"] --> B{"平台、精度、互联域是否满足"}
  B -->|"满足"| C["对称缓冲，门控直写槽号与权重"]
  C --> D["Mega-MoE"]
  B -->|"不满足"| E["Dispatch，等接收元数据"]
  E --> F["按专家分组，两次矩阵乘"]
  F --> G["记录 Combine 可开始的事件"]
  G --> H["安排共享专家"]
  H --> I["提交 Combine，等合并结果"]
  D --> J["返回单路结果，延迟合回残差"]
  I --> J
```

### 6.2 同一高速域，核对对称缓冲

[A] [分支条件](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L184-L200) 同时检查平台、乘法精度和专家组是否落在同一高速域。以满足条件的 GPU 路径为例，[Mega-MoE](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L528-L563) 先把 Top-K 和权重写到 `sym_buffer`。若输入是 FP8，还会断言数据和缩放指针都与约定缓冲相同。随后调用融合实现并返回。若某个 rank 的数据指针正确而缩放指针不对，先查上一个归一化出口的缓冲选择。

融合减少了外部调用。查看[DeepGEMM 内部的一处写回](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh#L1270-L1302)，中间激活、缩放和阶段同步仍要占资源。只数 kernel 名称无法确认实际传输了多少字节。

### 6.3 跨域示例，沿事件找到最后一个读者

[A] 同样 64 卡改成跨多个域的组，沿[分离路径](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L571-L623)检查。

1. **分发。** 输入激活、目的槽与权重发出。`current_stream_wait` 后取回展开的输入、权重和句柄。一份 FP8 报文示例为 5,376 B，含 5,120 B 数据、160 B 缩放、96 B 元数据和填充。把它乘 1,536 只得到逐指派各发一份的假设量。本地命中、卡内去重、跨机合并要另计。
2. **专家计算。** [分组矩阵乘](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L408-L462) 读有效段边界。某槽收到 $M_e$ 行，先从 `[M_e,5120]` 变成 `[M_e,4608]`。gate 和 up 各占 2,304 列，经过截断、SwiGLU 和路由乘权，给下投影留下 `[M_e,2304]`。下投影恢复 5,120 列。检查段起点对齐后再算有效行。
3. **合并。** 捕获 `combine_pre_evt`，安排共享专家，再把事件、路由结果、共享结果和句柄传给 `combine`。主机提交顺序不能证明两条设备路径串行，也不能证明已经完全重叠。最后的 `current_stream_wait` 给出后续消费条件。
4. **交还。** 沿原始行顺序得到 `[T,5120]`。下一层的 mHC 合并仍需要这份结果和延迟状态。句柄、临时缓冲和四路残差有不同的最后读者。

沿 [Lab 5 的 S14](#lab:tracer@S14?scene=slow&domain=8) 改成慢卡。若某张卡的 Combine 很长，先量最晚发送者何时到达，再量到齐后的收尾。这两种慢因需要不同证据。

## 7. 切回 Prefill，同一层会改变什么

### 7.1 8,192 和 140 如何同时成立

[A] [外层先切 metadata](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L218-L245)，完整 hidden 到第一个消费者才切。[边界函数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L112-L144) 以同一行表收紧 hidden 和延迟状态，清理旧的合并索引与候选调度缓存。[层入口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L134-L161) 对完整输入调用一次注意力前归一化，取 BF16 结果放进 `consumer_full_hidden`，紧凑输入再走常规归一化。

| 步骤 | L20 | L24 | L25 |
| --- | --- | --- | --- |
| 完整分支 | 8,192 行写主 KV 与索引 K | 不写，读源层 | 不写 |
| 主查询与局部投影 | 140 行 | 140 行 | 140 行 |
| 索引查询 | 140 行，全域 | 140 行，候选域 | 无 |
| 主注意力与专家输入 | 140 行 | 140 行 | 140 行 |

特别留意一个会在 trace 里造成误读的细节。[`_store_yoco_full_kv`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L731-L782) 的公共入口可以在后续层也被调用。L24 持有索引器，所以还能走到 `store_index_kv` 的调用点，但[该函数开头](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L130-L140)检查 `store_index_k` 后直接返回。函数进入次数和真实写入次数不同。查询侧传 `store_kv=False`，避免 L20 再以 140 行覆盖刚写好的完整数据。

### 7.2 把三个地址空间画在一起

Decode 用页表。Prefill 先将数据按本轮布局收集到连续缓冲。这里有两种复用，生命周期不一样。

- **数据复用。** [主记录 gather 缓冲](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L784-L811)按 `[已有窗口 | 当前窗口 | 全局主记录]` 组织。相同共享段中后续层重用全局尾部，窗口区域由每一层重新填充。索引键另有一份[预填充缓存](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L178-L199)。首个数据源加载，L24 直接取已有视图。
- **下标复用。** [Prefill 的索引器](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L324-L373)对序列内位置加上拼接起点 `ks`。随后[合并下标](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L624-L645)再给全局部分加上两段窗口所占行数。若 SWA 索引对象、主索引对象与主区起点都相同，L25 可以直接重用拼好的一张表。L24 产生新 Top-K 之前要让上一组的合并缓存失效。

[D] 单独举一个多请求拼接的例子。若 `ks=4096`，两段窗口一共占 384 行，那么上文的 69 先变成 4,165，再变成 4,549。它和物理槽 453 所在的地址空间不同。转换前若是无效标记，不能简单加偏移使它变成一条有效记录。

### 7.3 为什么先读旧窗口，再写新窗口

[主循环](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L919-L979)先加载需要的旧窗口，再向窗口环写新记录。旧行和新行可能落到同一批槽。若先覆盖，再从这些槽恢复旧行，前面的查询就可能提前看见未来的数据。CP 大于 1 时，还要核对镜像顺序和副流拷贝完成事件。见[第 14 章](./14_分布式推理与通信.md)。

若把一次 Prefill 拆成两块，或开启 `mask`、关闭截断，这里的 140 不能继续套用。第一块甚至可能只留下采样所需的占位。先查真实的 `total_q`、行映射和有效掩码。

## 8. 用源码回放验证，再带着问题去看设备

### 8.1 一次不依赖设备的检查

仓库根目录中运行[配套脚本](https://github.com/yuancaoyaoHW/deepseek-v41-flash-book/blob/main/scripts/check_decoder.py)。第一条只用随书模型配置和 Python 标准库。第二条需要含 `cdd32f0c` 的本地 DeepInfer Git 仓库。

```bash
python3 -B scripts/check_decoder.py
python3.12 -IB scripts/check_decoder.py /path/to/DeepInfer
```

第二条从固定提交提取共享映射、层前向、注意力分发、索引器和 MoE 分叉中的函数。用带形状或身份的对象替代设备张量，指定 CP1、宽度、是否进入投影捷径和专家路径。依次运行 L20 到 L39，覆盖 compact Prefill 及两种 Decode 投影路径，每种又分两种专家路径。

下表是一次 Decode 分离路径的事件摘录。`window` 是窗口准备的观察点。`writeK` 表示索引键写入责任，`page` 表示调用物理槽转换。省略了计时、发射和部分共同操作。

```text
L20  window → writeKV256 → writeK256 → full → select2048 → select512 → page
L24  window → pool → select512 → restore → page
L25  window
三层随后都有 attend → out → norm256 → dispatch → grouped → shared → combine
```

可复核的内容包括调用顺序、同一组是否复用同一个 Top-K 对象、哪几层需要打分。核调用实际读写、指针别名、量化误差、通信重叠和耗时仍需在目标设备上取证 [U]。回放不加载权重，不执行注意力数值核，也不证明当前设备能启用指定捷径。

### 8.2 第一次差异在哪里

对同一行保留 `request_id / step / layer / row / position` 五个键。先比较整型数据，包括有效长度、候选块号、还原后的逻辑位置和物理槽。再对齐旋转、反量化和重排边界，比较主 Q、注意力输出、路由专家与权重、Combine 输出。最后检查下一次 mHC 合回。若专家分派改变了行序，按还原映射回到原行再比。这样可以分清第一个偏差出在选址、数值计算还是数据排列。

| 症状 | 先核对 | 再做一个能区分原因的对照 |
| --- | --- | --- |
| L20 正常，L24 位置偏移 | 对齐行号、候选块、有效长度、还原前后下标 | 只换页表，逻辑位置应不变，物理槽应随映射改变 |
| L24 与 L25 地址相同，向量不同 | 先比本层 Q、窗口和 sink | 固定同一份 Q、两路 KV 与位置后，再比较核输出 |
| Prefill 正常，Decode 首步错误 | 分开打印拼接偏移和页表槽，检查环回绕 | 保持内容相同，换一个跨页长度重试 |
| L25 少了索引核，整步仍然慢 | 对齐目标行、专家行和最后到达者 | 固定路由做计算对照，再恢复自然路由测端到端 |
| 层末残差对不上 | 判断比较点在 post 之前还是之后 | 把两端都移到下一次 pre 之前再比 |

最后再看 [Lab 1 的 L25](#lab:layers?phase=decode&layer=25)。先回答缺少的是哪种 Top-K。专家门控依旧要在 384 位路由专家中选 6 位。消失的是**稀疏注意力的索引选择**。这两次选择的输入、输出和复用周期都不同。

下一章从单层扩到[调度器和执行器](./11_DeepInfer推理引擎.md)。它们负责组装这 256 行、保护被复用的页，并在采样后决定哪几行能留下。
