# 第 01 章 DeepSeek-V4.1-Flash 模型架构，从一张报表到第一个答案

用户发来一张订单报表，问「为什么跨年的订单被算到了同一个月？」上一轮已经给过代码和测试记录。如果要写出回答的第一个字，模型需要把整份代码再读一遍吗？只看报表最后几行，又怎么知道前面用了哪一列日期？

先追踪这条请求，直到它能发出第一个 token。token 是分词器给出的处理单位，一个词可能对应一个或多个 token。再让它多生成一步。两次都用同一套主干权重，**每一层要处理的位置数却很不一样**。这个区别可以解释为什么同一个模型会同时出现 552B、8B 和 16B 三个数字。

## 1. 第一个 token 从哪里来

### 1.1 给每个位置编号

沿用[请求 A](./00B_全栈因果地图与单请求解剖标本.md)。旧历史占 122,880 个位置。去掉重复发送的部分，本轮截图占 1,024 个位置，问题、模板和工具说明占 7,168 个。语言模型看到 131,072 个位置，编号从 0 到 131,071。

把生成过程暂停在用户问题的最后一行。模型要**用位置 131,071 的输出，预测位置 131,072 的内容**。在这个时间点，还没有第一个答案 token 的输入向量。

想象每个位置都能写一条记录，也能带着问题去查已有记录。注意力用一个查询向量（Q）和历史的键（K）比较，根据匹配程度取回值（V）并加权求和。最简单的实现会给每层、每个历史位置都保留记录。这里有两种可以独立复用的东西。

- **全局历史**允许尾部的提问查到很远的代码，存储量随序列增长。
- **局部窗口**保存逐层的近期状态，只要最近的一小段。本模型窗口宽度为 128。

有了两种记录，同样的历史输入也可能产生不同计算量。先猜一下，丢失局部窗口后要多读 128 行，还是多读 122,880 行？

```widget:model-forward
```

实验采用一次读入、单请求、无上下文并行的简化条件。前缀复用依据[生产部署问答](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L205-L234)，末尾保留量采用 [DeepInfer 推荐设置](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L24-L25)。行数是推算量 [B][D]。切到 `off` 只比较不裁剪时的行数，假设所需的历史已准备好。真实引擎切换模式前还需核实保存的窗口与新布局是否兼容。切换到「只缺编码器窗口」，编码器多算 128 行，原来的全局历史仍能复用。再切到「没有可用前缀」，全局记录也要从头建立。

### 1.2 读入和生成各做一次什么

**读入输入，称为 Prefill。** 如果旧历史能复用，就可以直接取回已有的注意力记录。余下 8,192 个位置的内容都已知，各位置可以同时发起计算。为防止后文泄露，每个查询只能看自己及以前的内容。例如在问题末尾可以引用开头的代码，在代码开头不能看到后面的答案。

**逐步生成，称为 Decode。** 假设模型刚选出了第一个答案 token。下一次前向才把它作为位置 131,072 的输入，更新缓存并预测下一个位置。新的 token 确定前，后一步没有一个已经确认的输入。这条依赖限制了同一请求连续多步的并行度。

用一条只含四个位置的序列再走一次。假设没有推测解码，也没有缓存命中 [D]。

| 前向 | 本次输入的编号 | 生成分数用哪一行 | 新得到的 ID 属于哪里 |
| --- | --- | --- | --- |
| Prefill | 0、1、2、3 | 3 | 4 |
| Decode 第一步 | 4 | 4 | 5 |
| Decode 第二步 | 5 | 5 | 6 |

第三行结束时，可以把 6 号 token 发给用户，但主干的 KV 只推进到了 5 号。这一位的偏移在[停止采样与缓存回收](./11_DeepInfer推理引擎.md)中很重要。如果算完 4 号就遇到停止符，还应区分内部选中的 ID 与实际发给用户的内容。

### 1.3 两个阶段都经过 40 层吗

在逐层独立建全局 KV 的因果注意力里，第 39 层要回看第 0 个位置，就需要保存或重建第 39 层自己使用的那份历史。为了让这份历史可用，预填充必须先把第 0 个位置一直算到深处。若能让后 20 层共同使用从中间层生成的长历史，后续就不用为每个老位置重新生成 20 份全局记录。

V4.1-Flash 将前 20 层叫作**因果编码器**，后 20 层叫作**解码器**。这就是 Causal Encoder-Decoder（CED）。编码器在语言序列上仍有因果约束，生成时也照常工作。解码器保留局部窗口，因而 Prefill 还需要处理输入的尾部。[技术报告 §2.2](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=9) [B]

下表追踪 A 在**两种缓存均命中**时的计算，使用 `compact` 并保留最后 140 个查询。为分清额外工作，第三列假设每次只生成一个 token，第四列再加入 3 个待验证草稿 [D]。

| 单请求的工作 | Prefill | 普通 Decode | 固定 3 个草稿的验证 |
| --- | ---: | ---: | ---: |
| 编码器每层查询行 | 8,192 | 1 | 4 |
| L20 全局投影的本轮输入行 | 8,192 | 1 | 4 |
| 解码器每层查询行 | 140 | 1 | 4 |
| 本轮有效推进上限，忽略停止符 | 1 | 1 | 4 |

对照 L20 的投影与查询两行。**位置可以留下供别人查询的记录，同时不再自己发起查询。** L20 写下全部新增位置的全局记录，解码器只对保留下来的末尾发问。验证时的 4 行包含一个已知输入和三个试探输入，被拒绝的位置不能当成有效历史。至于验证 4 行为什么可能只推进 1 步，见[第 05 章](./05_DSpark推测解码.md)。

## 2. 图 1 · 沿着 40 层主干走一遍

### 2.1 一层里流动的三类数据

读图时先沿一条路径走。输入 ID 查表得到一个向量，经过反复的「查历史 → 变换特征」，最后在词表上给出下一步的分数。其次看谁在不同时间使用同一份数据。

- **同一位置，向更深的层传。** 每层把当前表示加工后送给下一层，这份表示叫隐藏状态。
- **同一请求，向将来的生成步传。** 注意力保留历史的键和值（KV）。后面的 token 可以再查它们。
- **同一次前向，向后续几层传。** 某层为当前查询选出历史位置，接下来的几层可能复用这些位置。换一个查询后，旧选择通常就不适用了。

```mermaid
%% arch: architecture-ced
flowchart TB
    subgraph IN["① 输入与嵌入"]
        direction LR
        TXT["文本 Token IDs"] --> TOK["ParallelEmbedding<br/>129,280 × 5120"]:::model --> MERGE["合并图像嵌入"] --> HC["扩展为 4 路残差流"]
        IMGE["图像嵌入<br/>（见下图）"]:::muted --> MERGE
        TXT --> NG["N-gram 哈希<br/>供 Engram 查表"]:::mem
    end

    subgraph ENC["② Causal Encoder · L0–L19 · Prefill 激活约 8B"]
        direction LR
        L01["L0–L1<br/>纯 SWA"]:::model --> G1["L2–L7<br/>CSA2 · m=2"]:::model --> G2["L8–L13<br/>CSA2 · m=2"]:::model --> G3["L14–L19<br/>CSA2 · m=2"]:::model
        E0["Engram #0"]:::mem -.-> L01
        E1["Engram #1"]:::mem -.-> G3
    end

    subgraph BRIDGE["③ CED 桥接"]
        direction LR
        H20["Encoder 输出 H_20"] --> DKV["L20 写新增段<br/>Main KV 与 Indexer K"]:::key --> CAND["候选池<br/>2048 块 × 8 = 16,384"]:::mem
        H20 --> REP["compact 示例<br/>保留末尾 140 行"]:::key
    end

    subgraph DEC["④ Decoder · L20–L39 · 完整生成步合计约 16B"]
        direction LR
        D0["L20–L23<br/>Full + Reuse"]:::model --> D1["L24–L39<br/>4 组 Reindex + Reuse"]:::model
        CP["在候选池内<br/>重选 Top-512"]:::muted -.-> D1
    end

    subgraph OUT["⑤ 输出头"]
        direction LR
        COL["折叠 4 路残差流"] --> NORM["Final RMSNorm"] --> HEAD["LM Head<br/>5120 → 129,280"]:::model --> SAMP["采样"]
    end

    IN --> ENC --> BRIDGE --> DEC --> OUT

    classDef model fill:#3b82f622,stroke:#3b82f6
    classDef mem fill:#10b98122,stroke:#10b981
    classDef key fill:#ef444422,stroke:#ef4444,stroke-width:2px
    classDef muted fill:#64748b14,stroke:#64748b,stroke-dasharray:4 3
```

为便于追踪，记进入 L0 的表示为 $H_0$，第 $l$ 层的输出为 $H_{l+1}$。所以 **$H_{20}$ 是 L19 的输出**。这里忽略单层内的归一化和残差折叠，实际投影读取的是处理后的张量。编号均从 0 起。

### 2.2 去 L20、L24 和 L25 查同一条历史

假设「按月份分组」的代码在第 600 个位置。它已经离最后的问题很远，最近的 128 个位置里找不到。要让回答使用这条线索，需要解决三个问题。

1. **在哪里保存？** L20 从编码器输出生成全局记录，包含用于打分的索引键和供注意力读取的主记录。第 600 个位置的这份记录可以被后面各层共用。
2. **怎样缩小范围？** L20 用问题末尾的查询打分，选出至多 512 个位置，还单独选出若干候选块。第 600 个位置即使没进入头一次的 512 个，只要它所在的块还在候选池就有第二次机会。
3. **谁能改变选择？** L24 在候选范围里用自己的查询重新打分。若 L24 选中了 600，L25 就沿用这个选择。L25 仍会自己算注意力权重，因而两个层分给这条代码的权重可以不同。

这是解释检索机会的假设例子 [D]。要知道真实输入中是否选中 600，需要观察每层的索引记录。打开 [Lab 1 的 L20](#lab:layers?layer=20&phase=prefill)，再点 L24 和 L25，对照 [KV 源、索引源和候选源配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L106-L127) 与 [HF 的共享状态](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1169-L1183) [A]。

| 主干层 | 全局 KV 从哪里来 | 稀疏位置由谁选择 |
| --- | --- | --- |
| L0–1 | 只有各层局部窗口 | 无全局选择 |
| L2–7 | L2 每两行压成一条 | L2 |
| L8–13 | L8 每两行压成一条 | L8 |
| L14–19 | L14 每两行压成一条 | L14 |
| L20–23 | L20 逐行投影 | L20，同时建候选池 |
| L24–39 | 都读 L20 | L24、28、32、36 各自重选，其后三层沿用 |

由此得到 2 层纯局部、4 层写全局记录并选位置（Full）、4 层重新选位置（Reindex）、30 层沿用位置（Reuse）。**Full 描述这一层承担的工作，选完位置后核心注意力仍然是稀疏的。** [第 02 章](./02_CED与Attention.md)会让你手算一次选择。

### 2.3 视觉输入和草稿头各接在哪里

```mermaid
%% arch: architecture-branches

flowchart TB
    subgraph VIS["视觉分支 · DeepSeek-ViT（独立于 LLM 主干）"]
        direction LR
        IMG["图像 RGB"] --> PATCH["PatchEmbed<br/>patch = 14"] --> VIT["32 层 ViT<br/>hidden = 1024"]:::model --> UNSHUF["3×3 Pixel-Unshuffle"] --> PROJ["2 层 MLP<br/>→ 5120"]:::model
    end

    subgraph DSP["DSpark 草稿头 · L40–L42"]
        direction LR
        TGT["取 L37–L39<br/>层入口残差均值"] --> DPROJ["main_proj<br/>15,360 → 5120"] --> DBLK["3 层 DSparkBlock<br/>纯 SWA + MoE Top-3"]:::engine --> DHEAD["Markov 头<br/>+ 置信度头"]:::engine --> DOUT["5 个草稿 Token<br/>交主模型验证"]:::key
    end

    VIS ~~~ DSP

    classDef model fill:#3b82f622,stroke:#3b82f6
    classDef engine fill:#06b6d422,stroke:#06b6d4
    classDef key fill:#ef444422,stroke:#ef4444,stroke-width:2px
```

视觉编码器在语言模型的前面，将图片变成输入向量。L40–42 是单列的草稿网络，使用主干深层特征产生候选。主干计算出下一步分数时已经执行完 L0–39，接下来可以直接采样，也可以用这些特征为后续验证准备草稿。[主干与草稿模块的构造](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1204-L1225) [A]

引擎所说的 E/P/D 分离中，E 指视觉编码服务，P 和 D 分别负责输入处理和生成。L0–19 的语言编码器在 P 和 D 都要运行。读到「把 Encoder 独立部署」时，先看指的是视觉网络还是语言主干的前半部。[部署问答](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L25-L33) [B]

## 3. 同一个输入行怎样经过一个 Block

把 A 的最后一行单独拿出来看。先不做设备分片，隐藏维度 $d=5120$。下文的 `[T, …]` 是把当前有效行展平后的逻辑形状，HF 指 Hugging Face 随权重提供的参考实现。HF 参考程序常用 `[batch, seq, …]`，DeepInfer 还要处理请求打包、占位和并行重排。

### 3.1 图像怎样占用一个语言位置

文本位置按 ID 从 `[129280, 5120]` 的嵌入矩阵中取一行。图像的内容槽由视觉网络提供向量。A 的 3024 × 588 横图刚好能分成 216 列、42 行大小为 14 × 14 的小块。[网格计算](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/image_processor.py#L35-L128) 和 [视觉前向](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/vision.py#L36-L119)给出下面的步骤 [A][D]。

| 步骤 | 张量形状 | 发生了什么 |
| --- | --- | --- |
| 切块 | `[9072, 3, 14, 14]` | 一块有 588 个颜色分量 |
| 视觉嵌入 | `[9072, 1024]` | 用线性层变为向量 |
| 32 层 ViT | `[9072, 1024]` | 图内双向注意力，行与列分别编码位置 |
| 合并 3 × 3 | `[1008, 9216]` | 每组九个向量重排到同一行 |
| 两层投影 | `[1008, 5120]` | 经 GELU 和第二次线性变换，维度与语言输入一致 |

合并后的网格宽 72、高 14。每行有一个换行向量，再加首尾两个边界，合计的语言位置数为 $14(72+1)+2=1024$。因此应检查 **1,008 个内容向量、1,024 个语言位置**。把后一个数当成视觉网络输出行数会把边界也覆盖掉。把报表换成方图后会怎样？[第 18B 章](./18B_多模态推理与视觉服务.md)给出了一个只差 30 行、页数却相同的对照。

<details>
<summary>追到图像预处理、二维旋转位置编码与重排源码</summary>

见 [vision.py#L8-L119](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/vision.py#L8-L119)、[image_processor.py#L35-L173](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/image_processor.py#L35-L173) `[A]`：

```python
# image_processor.py: 网格与 token 预算规划
def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    # 每行 n_llm_w 个 IMAGE + 1 个 IMAGE_NEW_LINE，外加首尾 START/END
    return n_llm_h * (n_llm_w + 1) + 2

def solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token):
    r = height / width
    # 解方程 h*(w+1)+2 <= max_n_token，其中 h = r*w
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio  # 14 * 3 = 42 px / LLM visual token
    ...

# vision.py: 2D-RoPE 频率计算（rope_dim = head_dim // 2 = 64 // 2 = 32）
@lru_cache(8)
def get_vision_cos_sin(n_h: int, n_w: int, dim: int, theta: float):
    # dim=32 -> 16 个频率，h 和 w 各自独立占用一半旋转维度 (16 + 16 = 32 对 = 64 维)
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)

# vision.py: 3x3 Pixel-Unshuffle + Two-Layer MLP Projector
class Aligner(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.downsample_ratio = args.vision_downsample_ratio  # 3
        in_dim = args.vision_dim * self.downsample_ratio**2  # 1024 * 9 = 9216
        self.w1 = nn.Linear(in_dim, args.dim)                # 9216 -> 5120 (含 bias)
        self.w2 = nn.Linear(args.dim, args.dim)              # 5120 -> 5120 (含 bias)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        r = self.downsample_ratio
        x = x.view(n_h, n_w, -1).permute(2, 0, 1)            # [1024, n_h, n_w]
        x = F.pad(x, (0, -n_w % r, 0, -n_h % r))             # 右/下零填充至 3 的倍数
        x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)  # [N_v, 9216]
        return self.w2(F.gelu(self.w1(x)))                   # [N_v, 5120]
```

在 `F.unfold` 前，宽高方向会补齐到 3 的倍数。`vision.py` 中的 2D-RoPE 对行、列分别产生 16 个角度，合成 32 个旋转平面，作用在一个 64 维查询头上。最后 [merge_image_embeddings](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1231-L1242) 只往 `IMAGE` 槽写投影结果，分隔符各用自己的可学习向量。

</details>

### 3.2 进入 L1 时，哪些词已经可以查表

令最后一行的词是「月份」。单独查它的 token 嵌入，看不出前面写着「按订单月份」还是「按付款月份」。Engram 还会拿连续几个 ID 计算行号，读出搭配的特征。把哪部分加入当前位置，则由已经经过前几层的表示决定。

L1、L14 各做一次干预。每次查 2、3、4 三种长度的片段，每种 8 行，每行 256 个数，共 $3\times8\times256=6144$ 个数。一次投影输出 $5\times5120$ 个数，其中四份键分别与四路残差比较，另一份值由四路共用。[门控与掩码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L343-L365) [A]

这解释了查表为什么可以提前。**行号只依赖已知的输入 ID，写入量还要等当前隐藏状态。** 图像跨度要被掩掉，否则文本哈希会跨过图片错误地拼接短语。两次查表的地址生成、冲突和分片见[第 04 章 Engram](./04_Engram与mHC.md)。

### 3.3 为什么残差有四路，进入注意力又只有一路

普通残差层用 $x+F(x)$ 保留旧信息。这里让四份表示沿深度向下传。刚做完嵌入，它们的数值相同。随着每个子层选择不同混合系数，同一行可以在不同路上保留不同的历史。注意力和专家层每次只需要一个 5,120 维输入，因此在子层前折叠，子层后再写回四路。

固定一个位置，把四路记作 $X\in\mathbb R^{4\times d}$。记上一子层留下的四个读出系数为 $A$，本子层的旧流混合矩阵为 $B$，新输出写入系数为 $C$。取 $B_{ji}$ 表示从源流 $i$ 向目的流 $j$ 传递的权重，对应代码中的 `comb[i,j]`。按从 0 开始的编号，一次更新可写成

$$
u=\sum_{i=0}^3 A_i X_i,\qquad
y=F(\mathrm{RMSNorm}(u)),\qquad
X'_j=C_jy+\sum_{i=0}^3 B_{ji}X_i.
$$

例如仅看一个通道，四路数值为 `[2,4,6,8]`，取 $A=(0.5,0,0.5,0)$ 得到 $u=4$。如果本次输出在该通道是 3，$B$ 取单位阵，第 1 路的写入系数 $C_1=0.5$，更新后的第 1 路就是 $4+0.5\times3=5.5$ [D]。这些数只演示读写顺序。公式把归一化写在子层外，第 04B 章的手算把它包含在子层内部。实际系数按输入计算，具体的约束与融合见 [04B · mHC](./04B_mHC与Mega-mHC.md)。

### 3.4 注意力如何找证据，专家如何修改当前表示

注意力回答的是「**当前这一行应从哪些位置取信息**」。在 L25，查询来自 L25 自己的输入。先把 `[T,5120]` 投影并归一化到 `[T,1280]`，再展开成 `[T,64,512]`。64 个查询头可以问不同的问题，读取同一套局部和全局 KV。计算结果按每 8 个头分一组，组内 4,096 维投影到 1,024 维，8 组拼接后从 8,192 维投回 5,120 维。[查询和输出投影](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L766-L791) [A]

专家层接到的是注意力更新后的结果。此时问「**当前这一行该用哪些参数做非线性变换**」。主干每层都有 384 个可路由专家和 1 个共享专家。每个位置选 6 个路由专家，再加共享专家的输出。[路由与合并](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L794-L906) [A]

- 选择时用 $s_i=\sqrt{\mathrm{softplus}(z_i)}$ 加上文本或图像的偏置。$z_i$ 是除以门控温度后的分数。
- 合并时回查选中的**原始** $s_i$，归一化并乘 1.5。共享专家不在这 6 个位置里。
- 每个专家的两条上投影都把 5,120 维变为 2,304 维。对门控分支做 SiLU，再与另一条分支逐元素相乘，最后投回 5,120 维。数值截断和路由权重乘入点见下节。

选 512 个历史位置和选 6 个专家都用到了 Top-K，却作用在不同对象上。改变第一种选择影响读到的上下文，改变第二种选择会改变执行的参数及通信目的地。[第 03 章](./03_MoE与专家路由.md)将跟踪这 6 次指派。

### 3.5 从最后一行到下一个答案

L39 的最后一次前馈子层也给出下一次折叠系数。主干用它把四路折叠成一路，做最终的 RMSNorm，再用独立的词表权重把最后一行变为 129,280 个 logits。logits 是未归一化的分数。贪心生成选择最高分，采样还需要温度和随机数。HF 的[输出头](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L999-L1019) 默认只处理末行，启用 `full_logits` 时才保留其他位置。

同时保留 L37、L38、L39 **进入各自 Block 前**四路残差的均值。它们沿特征轴拼成 15,360 维，交给 DSpark。此处的四路等权平均与用 $A$ 折叠是两个不同运算，张量形状可以完全相同。给上面四路数值求均值是 5，使用示例 $A$ 得 4。只核对 shape 无法发现拿错张量。[特征采集](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1264-L1275) [A]

## 4. 顺着两份实现读同一次前向

### 4.1 在 Transformer.forward 里放四个观察点

HF 的 `inference/model.py` 是理解数据依赖的短路径。运行 `forward` 时所有输入行都走完 40 层，默认只给最后一行做词表投影。它不会自动采用第 1 节的 `compact`。图文输入还要求图片全部放在第一块，不能直接把 A 的历史命中实验照搬成 HF 的分块调用 [A]。

见 [model.py#L1244-L1285](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1244-L1285) [A]。以下沿用原函数结构，注释为本书导读。

```python
    @torch.inference_mode()
    def forward(
        self, input_ids: torch.Tensor, start_pos: int = 0, images=None, token_types: torch.Tensor | None = None
    ):
        # [1] 模态掩码推导：TEXT 为 -1，IMAGE_START/IMAGE/IMAGE_NEW_LINE/IMAGE_END 为 0..3
        #     image_mask[b, s] == True 表示图像跨度内的 token（驱动 MoE bias_vl）
        image_mask = None if token_types is None else token_types >= 0  # TEXT is -1
        # [2] Engram 只对文本 token 生效，图像跨度在哈希回溯时视为 DEAD 屏障并关闭门控
        engram_mask = None if image_mask is None else ~image_mask
        # [3] 一次性算完所有 Engram 层（L1, L14）的哈希桶 ID：[B, S, 2, 24]
        #     注：哈希只依赖 input_ids，在主机驻留的部署里可以提前发起远程取数。
        engram_hashes = self.engram_hash(input_ids, start_pos, engram_mask) if self.engram_hash is not None else None
        # [4] 词表并行查表：[B, S] -> [B, S, 5120]
        h = self.embed(input_ids)
        if images is not None:
            # 参考实现要求所有图像都在首块 (start_pos==0) 内一次性 Prefill
            assert start_pos == 0, "image spans must be prefilled in a single chunk"
            self.merge_image_embeddings(images, h)  # 原地覆写图像 span 对应槽位
        # [5] 扩展为 Single-Pass mHC 的 4 路并行残差流：[B, S, 4, 5120]
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        main_hiddens = []
        # [6] 第 0 层的初始 pre_mix 为 one-hot [1, 0, 0, 0]（仅取第 0 份副本）
        pre_mix = make_identity_pre_mix(h, self.hc_mult)
        for i, layer in enumerate(self.layers):
            # [7] Engram 挂载在对应 Block 的最前面（L1 与 L14 进入 Block 之前）
            if layer.engram is not None:
                h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :], engram_mask)
            # [8] DSpark 采集目标层（L37, L38, L39）的「注意力输入」4 路残差均值
            if i in self.target_layer_ids:
                main_hiddens.append(h.mean(dim=2))
            # [9] 核心注意：传入的 pre_mix 是上一子层算出的系数，返回的 pre_mix 传给下一层
            h, pre_mix = layer(h, start_pos, pre_mix, image_mask)
        # [10] 末层输出仍为 4 路 [B, S, 4, 5120]，用 L39 返回的 ffn_pre 折叠为 [B, S, 5120]
        h = layer.hc_pre(h, pre_mix)
        # [11] Final RMSNorm + LM Head（默认仅取最后 1 个位置做采样）
        logits = self.head(self.norm(h))
        output_ids = sample(logits, self.temperature)
        # [12] 拼接 L37/38/39 特征：[B, S, 15360]，供 forward_spec 使用
        main_hidden = torch.cat(main_hiddens, dim=-1) if main_hiddens else None
        return output_ids, logits, main_hidden
```

| 观察点 | 期望的形状或不变量 | 能抓到什么错误 |
| --- | --- | --- |
| 图像替换后 | `[B,S,5120]`，图像位置走视觉路由偏置，Engram 掩码为假 | 内容数与包含边界的跨度混淆 |
| 进入 L1 前 | 四路残差与 24 个表行号指向同一位置 | 图像两边的文本被错误拼接 |
| 进入 L37–39 前 | 每次保存 `[B,S,5120]`，拼接轴长度 15,360 | 错采层输出或加权折叠 |
| 最后一行 | logits 为 `[B,129280]`，生成 ID 为 `[B]` | 读成新 token 自己的输入行 |

### 4.2 在 Block 里跟踪一次系数的交接

下列两次 `hc_pre` 读取的变量名不同。第一次用入参 `pre_mix`。它执行时，本次的 `attn_pre` 还没有被消费。第二次折叠才使用 `attn_pre`。返回的 `ffn_pre` 将交给下一层。初始向量 [make_identity_pre_mix](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1162-L1166) 只取第 0 路。若某处把 `attn_pre` 提前一行用，所有维度依然能对上 [A]。

见 [model.py#L970-L996](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L970-L996) [A]，注释为本书导读。

```python
    def forward(
        self,
        x: torch.Tensor,          # [B, S, 4, 5120]
        start_pos: int,
        pre_mix: torch.Tensor,    # [B, S, 4]，来自上一子层（移位系数 A_{l-1}）
        image_mask: torch.Tensor | None,
        *attn_args,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = x
        # 同时计算本注意力子层的 (attn_pre, attn_post, attn_comb)
        # 其中 attn_post/attn_comb 用于本子层结束的 hc_post，而 attn_pre 留给后面的 FFN。
        attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        # 注意力输入使用的是入参 pre_mix（来自上一层的 ffn_pre），无需等本子层的新系数。
        x = self.hc_pre(x, pre_mix)          # [B, S, 4, 5120] -> [B, S, 5120]
        x = self.attn_norm(x)
        x = self.attn(x, start_pos, *attn_args)
        x = self.hc_post(x, residual, attn_post, attn_comb)  # -> [B, S, 4, 5120]

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        # FFN 输入使用的是注意力子层刚刚产出的 attn_pre
        x = self.hc_pre(x, attn_pre)         # [B, S, 4, 5120] -> [B, S, 5120]
        x = self.ffn_norm(x)
        x = self.ffn(x, image_mask)
        x = self.hc_post(x, residual, ffn_post, ffn_comb)    # -> [B, S, 4, 5120]
        return x, ffn_pre  # 把 ffn_pre 交给下一层的 Attention（或末层 Collapse）
```

### 4.3 在 MoE 里分清选择、权重与求和

如果路由错了，先保存 Top-K 之前的 `scores` 和偏置。若选中的专家 ID 完全一致，接着核对每个权重与哪一列配对。最后看 `weights` 乘进了哪条路径。数学上，标量乘法可以跨过无偏置线性层。有限精度下移动它可能改变舍入结果，不能只测一次加权求和。

<details>
<summary>核对 Gate、Expert 和分布式合并的源码</summary>

见 [model.py#L811-L906](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L811-L906) [A]，节选两个类的方法并加注。

```python
    # Gate.forward: 模态感知无辅助损失路由（noaux_tc_for_vl）
    def forward(self, x: torch.Tensor, image_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        scores = linear(x.float(), self.weight.float()) / self.gate_temp
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()      # V4.1-Flash 使用 sqrtsoftplus
        bias = self.bias
        if image_mask is not None and self.bias_vl is not None:
            # 图像 token 切换为独立偏置 bias_vl，缓解图文路由负载互相掩盖
            bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl, bias)
        # 偏置只影响 Top-K 索引选择，不参与加权系数本身
        indices = (scores + bias).topk(self.topk, dim=-1)[1]
        weights = scores.gather(1, indices)
        if self.norm_topk_prob and self.topk > 1:
            weights /= weights.sum(dim=-1, keepdim=True) + 1e-20  # 固定 1e-20，对齐训练
        weights *= self.route_scale                 # routed_scaling_factor = 1.5
        return weights, indices

    # Expert.forward: 带钳位的 SwiGLU（参考实现用 Python 逐专家循环）
    def forward(self, x: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        dtype = x.dtype
        gate = self.w1(x).float()                   # FP4/FP8 混合精度 GEMM
        up = self.w3(x).float()
        if self.swiglu_limit > 0:                   # V4.1-Flash: 10.0
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)  # 注意：gate 只钳上界。
        x = F.silu(gate) * up
        if weights is not None:
            x = weights * x                         # 在 down_proj (w2) 前乘路由权重
        return self.w2(x.to(dtype))
```

在 `MoE.forward`（[model.py#L891-L906](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L891-L906)）中，参考实现用 `torch.bincount` + Python `for` 循环逐专家调用 `expert(x[idx], weights[idx, top, None])`，最后做 `dist.all_reduce(y)` 并加上常驻的 `self.shared_experts(x)`（`fp8` 精度）。

参考程序逐个调用本地专家，跨 rank 对路由结果求和。每张卡有相同输入的这种实现，不能拿来直接预算 DeepInfer 的 Dispatch 流量。后者要根据拓扑选执行路径，见[第 08 章](./08_DeepEP源码.md)和[第 14 章](./14_分布式推理与通信.md)。

</details>

### 4.4 换成 DeepInfer，跟踪哪些变量

在没有截断、位置相同、数据精度一致时，可以先逐层比较同一路径中离算子最近的输入输出。启用截断后，先记录被保留的位置，再查数值。特别是首个保留位置的局部历史已经改变。直接拿两个相同形状的张量相减，可能比较了不同位置。

1. **从 ID 到嵌入。** [图像处理](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek_vl.py#L42-L174)会区分已缓存的整图与本次仍要处理的部分。[主干入口](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L178-L217) 在进入循环前准备 N-gram ID 并调用 `fetch`，返回后续要消费的钩子。
2. **在 L1、L14 找到实际写入点。** [decoder_layer.py](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L111-L118) 把 Engram 传给残差更新后的干预钩子。若这两层比其他层多了等待，先看预取完成时刻是否晚于第一次消费。
3. **在 L20 分辨两套行号。** [主干循环](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L218-L246)保存完整元数据，同时拿出压紧的消费者视图。注意力层需要更新全局 KV 时能取到完整输入。具体的行号演算见[第 02 章](./02_CED与Attention.md)。
4. **在 L37–39 找到草稿输入。** [采集位置](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L134-L152) 从残差中取张量。[草稿主缓存更新](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L248-L267) 发生在主干循环之后。压紧时还会同步更换草稿缓冲区行数与元数据。
5. **从验证回到提交。** HF 提供 [forward_spec](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1277-L1285)，其中首次调用只建立窗口。引擎还要完成预算、采样和结果回填。见 [05B · DSpark 运行时](./05B_DSpark运行时与调度.md)。

以上对应固定版本的实现 [A]。要比较不同引擎如何续写同一条历史，可直接进入[第 16 章的四引擎对照](#ch:16_技术演进与横向比较@sec-21)。

## 5. 552B、8B、16B 各自在数什么

### 5.1 先算一个专家，再算一层

本节用 B 表示十亿个参数。它和张量里的批大小 `B`、存储里的字节 B 含义不同。以下从 [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L22-L169) 和 [HF 模块定义](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L794-L946) 算**逻辑参数个数**，不含量化缩放数据、对齐、冗余槽和并行副本 [A][D]。

单个专家有两条上投影和一条下投影。每条投影都有 $5120\times2304$ 个权重，所以一个专家的参数为 $E=35{,}389{,}440$。主干每层存 385 个专家。每行实际经过其中 7 个。

| 统计范围 | 算式 | 结果 |
| --- | --- | ---: |
| 40 层全部路由专家 | $40\times384E$ | 543.5818 B |
| 40 层共享专家 | $40E$ | 1.4156 B |
| 一行在 40 层用到的专家 | $40\times7E$ | 9.9090 B |
| 一行只经过前 20 层的专家 | $20\times7E$ | 4.9545 B |

这解释了**参数多、单行实际计算少**。还有第二种稀疏性。两层 Engram 的大表合计 $(384006168+384016682)\times256=196{,}613{,}849{,}600$ 个数。一个有效文本位置只发起 48 次逻辑行查询，取回 12,288 个数。表很大，后续的门控投影仍然是稠密矩阵乘。

### 5.2 从单层算到整个模型

为防止重复相加，先把不随层角色改变的部分列出来。以不分片的 HF 定义计数，每层共有下列几组参数 [D]。

| 项目 | 个数 | 计入的权重 |
| --- | ---: | --- |
| 注意力基本投影、归一化、sink | 126,617,408 | 低秩 Q、窗口 KV、分组输出两级投影、两处内部归一化和每头 sink |
| 两套 mHC 和子层输入归一化 | 993,334 | 两份 `24 × 20480` 矩阵、偏置、缩放和两次 RMSNorm |
| 主干路由器 | 1,966,848 | 384 行权重和文本、图像两份偏置 |
| 额外的压缩与索引 | 依层而异 | L2、8、14、20 产生记录，另有 4 层重选位置 |

压缩比为 2 的三层各有一份池化门。L20 的压缩比为 1，没有这份门。重选层没有独立的全局索引键投影。这两项差别使前后两段的参数量很接近，但不完全一样。

下方脚本可直接用 Python 3 复算，无需权重。把分配了多少参数与一行命中了哪些专家分开。`half_a`、`half_b` 用 7 个专家计，恢复完整模型时补回每层未选的 378 个。

```python
d, v, w = 5120, 129280, 512
expert = 3*d*2304
attn = d*1280 + 1280*64*w + d*w + 8*4096*1024 + 8192*d + 1280 + w + 64
mix = 2*(24*4*d + 24 + 3 + d)
gate = (d+2)*384
ik = 512*128 + 128              # 仅 KV 源层建索引键
iq = 1280*32*128 + d*32         # 索引查询与头权重
base = attn + mix + gate + 7*expert
half_a = 20*base + 3*(2*d*w + w + ik + iq)
half_b = 20*base + d*w + w + ik + 5*iq
engram_proj = 2*(6144*25600 + 2*4*d)
trunk = half_a + half_b + 40*(384-6)*expert + engram_proj + 2*d*v + d
tables = (384006168 + 384016682)*256
draft = (3*(attn + mix + (d+2)*128 + 129*expert)
         + 3*d*d + 2*d + 2*v*256 + d + 256)
vision = (1024*(3*14**2+1) + 32*(4*1024**2 + 6*1024 + 3*1024*2816)
          + 1024 + (9216+1+d+1)*d + 3*d)
assert trunk == 551880835184
assert trunk + tables + draft + vision == 763205315794
for n in (trunk, tables, draft, vision):
    print(round(n/1e9, 4))
```

得到 `551.8808、196.6138、14.2254、0.4853`。骨干 551.88B 已含 Engram 的 0.3147B 投影，额外相加的只有表。视觉部分包含图像边界向量。草稿部分按 [DSparkBlock](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1103-L1129) 单算新增的权重，主干的输入嵌入与输出头各自独立，草稿层对它们的引用不再计数。这里的 763.21B 是按给定实现得到的参数清单，不能直接当成权重文件的字节数。

### 5.3 为什么长输入平均约 8B，解码约 16B

沿用上述脚本，`half_a` 约 7.5782B，`half_b` 约 7.5758B。给一个足够长的文本请求，忽略少量边界投影、分隔符、查表和草稿工作，估算每一行触及的参数规模。

- **长输入的主体部分。** 编码器加 Engram 投影约 $7.5782+0.3147=7.8929$ B。再计入 L20 的逐行全局主投影，约 7.8955B。
- **一行经过完整主干。** 编码器、解码器、Engram 投影与输出头合计约 $7.5782+7.5758+0.3147+0.6619=16.1306$ B。

以上是解释报告约数的模型 [D]。比如 `ik` 按层计入，实际二合一时只在完整组上写新索引键。参数中还包括归一化向量和偏置。嵌入表中一个 ID 取一行，不能将 0.6619B 个嵌入参数全部当作一行的乘加工作。技术报告的规模口径见[第 4.2.1 节](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=22) [B]。

**短输入反例。** 一条只有 100 个位置的输入若要保留末尾 140 行，解码器就要处理全部 100 行。于是前面的 8B 近似不能直接乘上 100。对长输入也应单列末尾 $K$ 行解码器的额外工作，首 token 通常只需最后一行词表投影。

### 5.4 FLOPs 与真实时间之间还差什么

作量级估算，把一次线性乘加算成两个浮点操作。用上述参数近似主要线性层，每行读入约 15.79 GFLOP，每行完整前向约 32.26 GFLOP。还要加上两类和序列相关的工作 [D]。

1. 核心注意力。局部窗口和稀疏选择都读满时，查询与键做点积，概率与值再相乘。40 层合计约 $4\times64\times512\times(40\times128+38\times512)=3.22$ GFLOP。短序列要按有效长度重算。
2. 选择历史。设已有偶数个可见位置 $S$，按利用候选池的实现估计，每行的索引点积约为 $2\times32\times128\times(2.5S+4\min(S,16384))$ FLOP。64K、128K、1M 分别约为 1.88、3.22、22.01 GFLOP。**最终只看 512 项，并不保证找到这 512 项的代价固定。**

对 128K，把这三项加起来约为 38.70 GFLOP。读[第 15 章](./15_性能分析与Benchmark.md)时要先核对计入了哪些投影和操作。下节将从参数量切换到存储字节，仍然不能仅凭这些总数决定该优化哪一个核。

第 15 章只取 Q、输出投影、专家和词表等主要矩阵，得到的线性项约 31.06 GFLOP，三项合计 37.50 GFLOP。差的约 1.20 GFLOP 来自计入范围。做 Roofline 时应让运算量和字节量覆盖同一批算子。

## 6. 什么时候需要更多显存

### 6.1 先分开模型、会话和临时缓冲

- **模型权重**按参数、格式、分片和副本计。并发变大，已有专家的权重不会随每条请求复制。
- **当前会话**保存全局记录、局部窗口和未完成的压缩状态。历史变长，全局记录增长，环形窗口可以维持固定容量。整页分配使增长呈阶梯状。
- **正在算的这一步**另需残差、投影、分数、通信和图回放缓冲。工作区可以按算子复用，也可能按最大形状提前分配。以 8,192 行 BF16 四路残差为例，单份逻辑张量占 $8192\times4\times5120\times2=320$ MiB。140 行只需 5.47 MiB，却不能推断峰值就少了两者之差，边界仍需同时访问原表示和保留行。

```layout:topology
语言主干与额外分支 · 逻辑参数按十进制 B 计算
    图像 → ViT + Aligner → 合入嵌入
    文本 → 词嵌入  ────────┘
                      │
  L0–L19 因果编码器     │  L1、L14 之前各查一次 Engram
  L2 / L8 / L14       │  三个源层，2 个位置 → 1 条记录
                      ▼
  L20 边界             │  新增段写全局历史，末尾继续发问（compact）
  L21–L39             │  L24、28、32、36 在候选池里重选
                      ├─ L37、38、39 层入口均值 → L40–42 草稿
                      ▼
             折叠残差 → 输出词表 → 采样与验证

  骨干 551.88 B        含 Engram 投影，含独立词嵌入与输出头
  Engram 表 196.61 B   FP8 数据 183.11 GiB，另有缩放 5.72 GiB
  草稿 14.23 B         与主干共用的权重只计一次
  视觉约 0.49 B        包含图像边界向量

  每个有效全局记录       288 B 主记录 + 68 B 索引 = 356 B
  完整压缩组均摊        (3 × 1/2 + 1) × 356 B = 890 B / 位置
  本层滑动窗口          另计 528 B / 位置 / 层，见第 02 章
```

### 6.2 为什么不能用总权重除以卡数

[V4.1 的精度配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L11-L20)指定路由专家采用 FP4。按每个权重半字节、每 32 个权重另加 1 B 缩放计，40 层的 384 个路由专家合计约 $543.5818\times10^9\times17/32\approx288.78$ GB，即约 268.95 GiB。仅算这项，在 64 张卡上按专家分片（EP64）时有如下两种结果 [D]。

| 放置 | 每卡每层份数 | 每卡路由权重 |
| --- | ---: | ---: |
| 384 个逻辑专家各存一份 | 6 | 4.20 GiB |
| 整组另加 64 份物理副本 | 7 | 4.90 GiB |

输入嵌入和共享专家有各自的放置方式。Engram 主表与缩放也可能分处主机和设备。把整模型字节除以 64 会把复制的权重误当成均匀分片，也可能把主机内存算进显存。去 [Lab 2](#lab:kvcalc) 依次改变「整组冗余专家下限」「主机查表」，每次先判断哪一段应该变化。

### 6.3 把 A 的历史放进去

每 128 个位置的完整页，三个编码器源层各写 64 条，L20 写 128 条。每条由主记录与索引组成。单页净载荷 $320\times356=113920$ B，按 [DeepInfer 的步长要求](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L424-L429) 得 114,048 B。A 的 1,024 页净载荷为 111.25 MiB，设备页约 111.38 MiB。若每张卡持有 64 条同样长、互不共享的请求，仅这些页约占 6.96 GiB。局部窗口、状态和后续输出预留另计 [A][D]。

如果只是把报表替换成方图，位置减少 30，A 仍需 1,024 页。如果再多生成足够的 token，跨页时两种图的显存曲线才出现差异。这是检验分配器口径的一个小实验。具体到 1.35 MiB 的短期主机快照和 3.32 MiB 的移交状态，见[第 12 章](./12_KVCache与存储系统.md)。

## 7. 把架构知识变成一次核验

### 7.1 用三个不同的失败现象找入口

| 观察 | 先固定什么 | 第一处应检查什么 |
| --- | --- | --- |
| 短文本正确，插入图片后答案异常 | 同一组 ID、图像、模板和位置 | 内容向量数、换行与边界，图像掩码和 L1 的 Engram 门 |
| 正常前向正确，开启截断后长前缀信息消失 | 同一条历史、同一条目标，记录保留范围 | L20 完整投影是否在，查询行号是否与压紧后的残差一致 |
| 只在开启 DSpark 后偏离 | 固定目标 ID、版本、采样方式和验证宽度 | L37–39 入口特征、草稿缓存位置、实际提交长度 |

正确性实验尽量先强制相同输入。到第 4 个位置已经生成出不同 token 时，第 5 个位置的输入也会改变。若继续逐位置比较输出，分不清模型实现差异和历史变化。[第 19E 章](./19E_训推一致性与数值验收.md)会用一次中断恢复演示如何隔离两者。

### 7.2 三条容易混用的事实

1. **B 个参数、B 字节和每卡峰值**分别属于逻辑模型、编码格式和部署。问「这张卡装得下吗」时，必须写出并行组与实际分配。
2. **索引器选中过**只能说明这个位置进入了核心注意力。要知道答案是否依赖它，还要检查权重和后续层，或做保持其他输入不变的干预实验。
3. **模型结构允许省算**，实际是否省下来取决于入口。比较 HF 和 DeepInfer 时应先报告 `off / mask / compact`，再看有效行数与时间。故障定位可从[附录 D](./附录D_AI_Infra故障诊断手册.md)开始。

## 8. 回到源码与配置

### 8.1 配置键对照

两个配置文件层级不同。下面列出语义对应的字段。外层 `dtype`、权重量化方法和最小推理脚本的 `dtype` 含义也有差别，读取时还要看实际层构造器。[外层配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L1-L60) · [最小推理配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/config.json#L1-L66) [A]

| 语义 | `config.json` (`text_config` / `vision_config`) | `inference/config.json` | 固定配置值 |
| :--- | :--- | :--- | :--- |
| 层数 / 隐藏维 / MoE 中间维 | `num_hidden_layers` / `hidden_size` / `moe_intermediate_size` | `n_layers` / `dim` / `moe_inter_dim` | `40` / `5120` / `2304` |
| 注意力头 / 激活专家数 | `num_attention_heads` / `num_experts_per_tok` | `n_heads` / `n_activated_experts` | `64` / `6` |
| RoPE 维 / Norm eps / 窗口 | `qk_rope_head_dim` / `rms_norm_eps` / `sliding_window` | `rope_head_dim` / `norm_eps` / `window_size` | `64` / `1e-20` / `128` |
| KV / 索引 / 候选源层 | `kv_source_layer_ids` / `index_source_layer_ids` / `candidate_source_layer_id` | `kv_source_layers` / `index_source_layers` / `candidate_source_layer` | `[2,8,14,20]` / `[2,8,14,20,24,28,32,36]` / `20` |
| 路由打分 / 缩放 | `scoring_func` / `routed_scaling_factor` | `score_func` / `route_scale` | `"sqrtsoftplus"` / `1.5` |
| DSpark 层数 / 激活专家 | `num_nextn_predict_layers` / `dspark_num_experts_per_tok` | `n_mtp_layers` / `dspark_n_activated_experts` | `3` / `3` |
| 视觉配置容器 | 嵌套 `vision_config.*` | 扁平 `vision_*` | `32L, 1024d, 16h, 2816i, p=14, r=3` |

### 8.2 源码精读路线

先在 `Transformer.forward` 中标出循环前、L20、采样前三个位置。再跟一层 `Block`，在同一次调用中检查 `pre_mix` 的来源和去向。最后把 HF 的一层对照到 DeepInfer，记录哪些张量被分片、压紧、预取或融合。下表按版本固定入口。

<details>
<summary>展开主干、视觉、Engram 与草稿的文件索引</summary>

| 职责 | 仓库 | 精确永久链接（含行号） |
| :--- | :--- | :--- |
| 全局配置与超参数 | HF | [config.json#L1-L170](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json#L1-L170) |
| 最小推理配置 | HF | [inference/config.json#L1-L66](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/config.json#L1-L66) |
| 主干前向 (`Transformer` / `Block` / `MoE` / `Attention` / `DSpark`) | HF | [inference/model.py#L1-L1312](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1-L1312) |
| DeepSeek-ViT 与 Aligner 参考实现 | HF | [inference/vision.py#L1-L119](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/vision.py#L1-L119) |
| 图像网格规划与 VL 输入拼接 | HF | [inference/image_processor.py#L1-L173](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/image_processor.py#L1-L173) |
| Engram 词表压缩与 N-gram 哈希 | HF | [inference/engram.py#L1-L184](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L1-L184) |
| 权重切分与 `wo_a` / FP4 转换 | HF | [inference/convert.py#L154-L183](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/convert.py#L154-L183) |
| FP4 激活伪量化内核签名 | HF | [inference/kernel.py#L184-L204](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py#L184-L204) |
| DeepInfer 主干 (`DeepseekModel` / `DeepseekForCausalLM`) | DeepInfer | [deepseek.py#L58-L570](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek.py#L58-L570) |
| DeepInfer 单层 (`DeepseekDecoderLayer` / `DFlashDecoderLayer`) | DeepInfer | [decoder_layer.py#L48-L239](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/decoder_layer.py#L48-L239) |
| DeepInfer 多模态封装 (`DeepseekVLForCausalLM`) | DeepInfer | [deepseek_vl.py#L27-L276](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/deepseek_vl.py#L27-L276) |
| DeepInfer  YOCO Prefill 截断 / Compaction | DeepInfer | [v4_modules/yoco.py#L14-L144](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/yoco.py#L14-L144) |
| DeepInfer 跨层拓扑校验 (`SharedLayerTopology`) | DeepInfer | [v4_modules/cross_layer.py#L12-L120](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/cross_layer.py#L12-L120) |
| DeepInfer  V4.1F 融合投影 (`v41f_wv_o_proj`, `v41f_qkv_lora`) | DeepInfer | [v4_modules/v41f_projections.py#L35-L154](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L35-L154) |
| DeepInfer  ViT (`deepseek_vit_opt`) 与下采样/对齐 | DeepInfer | [vision_encoder/vit.py#L33-L151](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/vision_encoder/vit.py#L33-L151), [vl_aligner.py#L11-L162](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/vision_encoder/vl_aligner.py#L11-L162), [downsample.py#L18-L52](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/vision_encoder/downsample.py#L18-L52) |
| DeepInfer  DFlash 投机解码头 | DeepInfer | [mtp/dflash.py#L50-L120](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L50-L120) |

</details>

### 8.3 带着问题读下一章

刚才假设第 600 个位置的代码还能被 L25 查到。如果它在 L20 没进 Top-512，L24 会不会把它找回来？如果没有保留它所在的候选块呢？[下一章](./02_CED与Attention.md)用七个位置算出这两种结果。
