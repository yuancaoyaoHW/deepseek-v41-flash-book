# 第 10 章 DeepSelect 源码导读

在[第 06 章](./06_FlashMLA源码.md)，FlashMLA 拿到物理槽号 197 就能取到一条 KV。现在往前追一步。**谁选中了这条记录？如果上游只返回下标 13，怎么知道应该读第 197 个槽？**

## 1. 一次查询为什么要选两种 Top-K

给定一段 128K 的上下文，先看第 20 层（L20，层号从 0 开始）。Indexer 给每个有效位置打分，得到一行分数。模型用这行分数做两件事。

| 选什么 | 怎样选 | 谁会用 |
| --- | --- | --- |
| 512 个位置 | 直接从这一行取 Top-512 | L20 这一组的注意力 |
| 2,048 个块 | 每 8 个位置归成一块，按块分数选出块号 | L24、28、32、36 的 Indexer 重新打分 |

后面几层拿到的是**候选范围**。每层有自己的查询，最多重新评估 `2048 × 8 = 16,384` 个位置，再选自己的 Top-512。L20 自己的 Top-512 仍来自原行。跟踪 [候选来源判断](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L95-L127)、[块级选择](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L201-L223)和 [Decode 调用顺序](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L480-L511)。`[A]`

### 1.1 从紧凑下标 13 追到物理槽 197

假设 L24 的候选块号开头是 `[2, 8, …]`，每块 8 行。DeepSelect 选中紧凑数组的下标 13。所有下标从零开始。

1. `13 ÷ 8` 得商 1、余 5。选中第 1 号候选块的第 5 行。
2. `candidate_blocks[1] = 8`。还原出的序列内逻辑位置是 `8 × 8 + 5 = 69`。
3. 假设每页 64 个槽，位置 69 属于逻辑页 1，偏移为 5。页表把它映射到物理页 3，于是得到 `3 × 64 + 5 = 197`。

[还原下标](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/candidate_blocks.py#L114-L172)和[查询页表](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L501-L511)由 DeepInfer 完成。无效位置保留 `-1`。Prefill 读取拼接的连续 KV，需加上 `ks` 偏移，不能照搬第三步。[Prefill 的处理](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py#L356-L372) `[A]`

### 1.2 谁决定要读多少行

`input.shape[1]` 决定输入行宽，`end[i]` 决定第 i 行有效前缀，`k` 决定保留多少项。它们在实现里分属三个判断。传入的分数矩阵可能带脏数据，越过 `end[i]` 的位置不能参与竞争。

```python
# 摘自 Decode 调用，保留决定选择结果的参数
_, index = topk(p_sum, 512, sorted=False, sorted_index=True,
                end=topk_lens, indices_type=torch.int32,
                idx_oob_fill_value=-1, return_value=False)
```

`sorted_index=True` 要求按位置升序输出。它不规定同分时必须选最小下标。采样还可能要求按分数降序并返回值，见[第 09 章](./09_TileLang与TileKernels.md)。[Python 接口](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/deep_select/interface.py#L34-L74) `[A]`

## 2. 怎样选出最大的三个数

### 2.1 手算一次保留和压缩

先用 16 个数找 Top-3。一个朴素办法是把所有分数排序。其实看过若干个数后，只要已经有三个数至少为 4，接下来小于 4 的数就没有机会了。

这里把初始窗口缩成 4 个数，每批读 4 个。初始窗口选出 3 个保留项，最小的那个就是门槛。新来的数只有**严格超过门槛**才追加。暂存区累计至少 3 个新项时，将它们与保留项一起压缩回 3 个。最后一批结束时也要处理剩下的新项。这个例子只演示有限数值，真实窗口和触发条件见第 3 节。

| 本轮读入 | 新增候选 | 轮末保留项 | 轮末门槛 |
| --- | --- | --- | ---: |
| 4、9、1、6 | 初始化 | 9、6、4 | 4 |
| 2、7、4、3 | 7，先暂存 | 9、6、4 | 4 |
| 10、8、5、0 | 10、8、5，连同暂存的 7 一起压缩 | 10、9、8 | 8 |
| 7、11、8、3 | 11，收尾压缩 | 11、10、9 | 9 |

第二轮只有一个新数过关，仍有三个旧的保留项。**新候选少，说明很多数可以直接排除，无需降低门槛。** 表中的保留项为方便手算按值列出，算法只要求选对集合。最终按位置返回 `[1, 8, 13]`，对应的分数是 `[9, 10, 11]`。

```widget:deepselect-topk
```

### 2.2 为什么这样不会漏掉答案

每次压缩后，已经保留了看过的数中最大的 k 个。如果没有马上压缩，新候选也都还在暂存区里。旧门槛可能偏低，最多多收一些数。压缩后第 k 大值只能持平或提高。遇到并列值，丢掉与门槛相同的新数不会改变 Top-K 的值多重集。`[D]`

真实内核在初始窗口中先计算分界值和相等项的配额。随后用 `hit_mask` 表示本轮哪些新值通过筛选，新项积累到触发数量或扫描收尾时再执行 `reconstruct`。NaN 有额外的检测和异常处理，详见[第 7 节](#ch:10_DeepSelect源码@sec-28)。[初始化](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L1267-L1311) · [压缩与收尾](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L1489-L1514) `[A]`

## 3. 这次查询到底走哪个内核

### 3.1 先看形状，再读代码

[CUDA 分发器](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/api.cpp#L146-L196)先看 dtype、输入行数、行宽和 k。对于 BF16，只有**行数 ≤ 6、行宽 ≥ 524,288、k ≤ 1,024** 三项同时成立，才走 16-CTA 的 `v3_cluster`。这里的行数来自输入矩阵第一维，一个请求可能有多行查询。`[A]`

| 场景 | 输入行数 × 行宽 | k | 应读的 CUDA 路径 |
| --- | --- | ---: | --- |
| L24 紧凑 BF16 分数 | 64 × 16,384 | 512 | `v3`，有效前缀最多填满初始窗口 |
| 较长的 BF16 原始分数 | 64 × 131,072 | 512 | `v3`，长有效行还会进入筛选主循环 |
| 少量超长 BF16 行 | 4 × 524,288 | 512 | `v3_cluster`，16 个 CTA 合作 |
| 采样 FP32 logits | 4 × 129,280 | 512 | `v3_fp32` |

**为什么第一行看不到 dp4a 主循环？** 初始化容量为 `32768 / sizeof(bfloat16) = 16,384`。若 `end ≤ k` 则直接走短路。否则这一行仍装得进初始窗口，`num_perm_segs = 0`，`num_main_rounds = 0`。在 [Lab 5 的 S12](#lab:tracer@S12) 中就应查这个分支。后面讲的随机块序和 16-CTA 合作各有适用范围。[短路和分段](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3/topk_select.cuh#L58-L81) · [窗口大小](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L313-L325) · [轮数计算](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L1156-L1162) `[A]`

试着把输入改成 6 行、524,288 列。再把行数调到 7，或只把有效前缀改成 512。主机选核时能看到分数矩阵的形状，设备处理具体一行时才会读取 `end`。[Cluster 的短路判断](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh#L74-L103) `[A]`

```widget:deepselect-cluster
```

### 3.2 注意力和采样如何汇合

`DeepSelect` 对外暴露极简的 Python 接口 `deep_select.topk`，在导入期探测 `/dev/davinci_manager` 自动切换 CUDA 后端（`deep_select_cuda`）或昇腾 NPU 后端（`deep_select_npu`），随后经 `csrc/api.cpp` 根据 `dtype`、`batch_size`、`vocab_size`、`topk`、`num_waves` 分发至预生成的模板实例化核函数 `[A]`。

```mermaid
%% arch: select-branches
flowchart TB
    IA["index_attn.py<br/>候选块 / Token Top-K · bf16"]:::model --> PY
    SU["sampler_utils.py<br/>采样 Top-K · fp32"]:::model --> PY
    DF["dflash.py<br/>草稿采样 · fp32"]:::model --> PY
    PY["deep_select.topk()<br/>interface.py · 32B 对齐分配输出"] --> CHK["api.cpp<br/>Shape / Stride / 对齐校验"] --> PLAT{"平台与精度"}

    PLAT -->|"bf16 · batch ≤ 6<br/>行宽 ≥ 524,288 · topk ≤ 1024"| K1["v3_cluster<br/>16 个 CTA 协作"]:::key
    PLAT -->|"其他 bf16"| K2["v3 Normal<br/>按 wave 数与 topk 选配置"]:::kernel
    PLAT -->|"fp32"| K3["v3_fp32<br/>按 topk 分档"]:::kernel
    PLAT -->|"Ascend"| K4["AscendC SIMD<br/>vocab < 2M"]:::muted

    classDef model fill:#3b82f622,stroke:#3b82f6
    classDef kernel fill:#a855f722,stroke:#a855f7
    classDef key fill:#ef444422,stroke:#ef4444,stroke-width:2px
    classDef muted fill:#64748b14,stroke:#64748b,stroke-dasharray:4 3
```

### 3.3 长行的扫描机制

当整行放不进初始窗口，按顺序读递增的分数会怎样？每个新块都可能涌入大量候选。代码按 512 个元素分段，对前缀做固定的仿射置换，尾段先处理。长行的有效尾部为 1 到 4,096 个元素，按 4,096 个槽预留，越界部分填哨兵。短行无需置换。[分段计算](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3/topk_select.cuh#L74-L80) `[A]`

初始窗口完成后，剩余批次只把高于当前门槛的数和需检测的 NaN 写到暂存区。BF16 长行的 `num_main_rounds > 16` 时提前压缩，触发值设为 `RECONSTRUCT_THRESHOLD / 4`。这与 Top-K 的**分数门槛**是两回事，一个管何时压缩，一个管是否入选。[触发条件](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L1388-L1417) `[A]`

### 3.4 什么时候要让多个 CTA 一起选

若只剩四行，每行交给一个线程块就只有四个块工作。Cluster 路径将一行分给 16 个 CTA。每个 CTA 先找出本地候选，再把结果送给 CTA 0。本地第 k 名以后的元素已有至少 k 个同片竞争者不小于它，因此全局归并只需考虑各片保留的候选。`[D]`

```mermaid
%% arch: select-cluster
flowchart TB
    subgraph ROW["① 一行超长 BF16 序列（行宽 ≥ 524,288）切成 16 片"]
        direction LR
        TAIL["尾部<br/>≤ 4096 个元素"]:::muted ~~~ P0["切片 0"] ~~~ P1["切片 1"] ~~~ PD["…"] ~~~ P15["切片 15"]
    end

    subgraph CL["② 16 个 CTA 组成 Cluster，各扫一片"]
        direction LR
        C0["CTA 0 · Leader<br/>尾部 + 切片 0"]:::key ~~~ C1["CTA 1"]:::kernel ~~~ CD["…"] ~~~ C15["CTA 15"]:::kernel
    end

    subgraph GA["③ 结果汇总到 CTA 0"]
        direction LR
        BAR["cluster_barrier"] --> VAL["先写 values<br/>st.async"] --> PIV["CTA 0 提前<br/>建直方图求 pivot"]:::key --> EPI["筛选 Top-K<br/>+ Epilogue"]
        BAR --> PAIR["再写 (val, idx) 对"] --> EPI
    end

    ROW -->|"每片交给一个 CTA"| CL --> GA

    classDef kernel fill:#a855f722,stroke:#a855f7
    classDef key fill:#ef444422,stroke:#ef4444,stroke-width:2px
    classDef muted fill:#64748b14,stroke:#64748b,stroke-dasharray:4 3
```

**两次发送的顺序**：CTA 0~15 先通过 `st.async.weak.shared::cluster.mbarrier::complete_tx::bytes` 发送**纯 16-bit 数值**与 NaN 标志（`gather_val_bar`），再发送完整的 64-bit `(value, index)` 对（`gather_bar`）。CTA0 一旦收到 `gather_val_bar`，立即开始 2-pass Radix Select 求 `pivot`，让 pivot 搜索与跨 SM 的 `(value, index)` 传输有机会重叠 `[A]`（详见 `v3_cluster/topk_select.cuh#L159-L255`）。

## 4. 读懂主循环中的位操作

### 3.2 `distort` / `un_distort`：IEEE-754 到无符号整数的保序双射

Radix Select 依赖按位无符号整数顺序提取直方图桶。IEEE-754 浮点数是“符号位 + 偏置指数 + 尾数”的原码表示，直接转无符号整数会破坏大小顺序（负数反序且排在正数之后）。`bit_utils.cuh` 通过 `distort` 解决该问题 `[A]`：
- 若符号位为 `0`（正数）：仅翻转最高位，映射至 `[0x80..., 0xFF...]`；
- 若符号位为 `1`（负数）：翻转全部比特，映射至 `[0x00..., 0x7F...]`。

对于 `bf16x2` 打包数据，`distort_x2` 使用 `prmt.b32` + `or.b32` + `xor.b32` 三条 PTX 指令同时变换两个 `bfloat16` `[A]`；对于 `fp32`，`distort` 使用 `shr.s32` + `lop3.b32 (lut=0x1e)` 仅需两条指令 `[A]`。更进一步，在第 2..4 轮直方图细化中，由于落入同一个 pivot 桶的所有元素必然同号，无需再次完整 `distort`，只需根据 `pivot_negative` 异或一个常量字节掩码 `0xFF` 或 `0x00` `[A]`（`common_parts.cuh#L938-L942`、`v3_fp32/topk_select.cuh#L152-L158`）。

### 3.3 用 FP32 非规格化加法模拟整数加法

在 `DeepSelect` 热点循环中，比较与位运算指令极其密集，会与整数 `IADD3` 抢占同一执行管道资源；即便改用 `IMAD`，吞吐也只有 FP 管道的一半 `[B]`。源码利用 IEEE-754 非规格化数（subnormal，需编译选项 `--ftz=false`，见 `setup.py#L158`）的性质：当 $0 \le x, y \le 2^{22}$ 时，两个非规格化 FP32 的尾数直接相加无进位舍入误差：

$$x + y = \mathrm{float\_as\_uint}(\mathrm{uint\_as\_float}(x) + \mathrm{uint\_as\_float}(y))$$

因此在 `common_parts.cuh#L1044, L1089` 中指针自增 8 字节被写作：
```ptx
add.f32 %0, %0, 0f00000008;
```
而在 `v3_fp32/topk_select.cuh#L69-L72`、`common_parts.cuh#L1303-L1304` 中索引偏移计算同样走 FP 管道 `[A]`。这也解释了为什么 `structs.h#L20-L22` 强制约束 `MAX_VOCAB_SIZE = 1u << 23` `[A]`。

> **为什么 Cluster 变体退回 `add.u32`？** 因为 `USE_CLUSTER_ADDRESSING = true` 时共享内存地址可能涉及 cluster 空间高位比特，超出非规格化表示安全范围，因此 `common_parts.cuh#L1041-L1042, L1086-L1087` 通过模板分支切回 `add.u32 %0, %0, 8;` `[A]`。

### 3.4 `bf16x2` 四元素 nibble `hit_mask` 打包与稀疏遍历

筛选阶段如果扫描两遍（第一遍计数、第二遍写缓冲），CUDA Core 开销会卡住整体带宽 `[B]`。`DeepSelect` 在第一遍比较的同时直接生成一个 32-bit `hit_mask`（第 `j` 个 bit 表示该线程第 `j` 个元素命中阈值），其中 `bf16` 版本用 5 条内联 PTX 一次打包 4 个 `bfloat16` `[A]`（`common_parts.cuh#L1416-L1431`）：
1. `set.gtu.s32.bf16x2`：每 lane 输出 `0xFFFF`（命中或 NaN）或 `0x0000`；
2. `prmt.b32 ind, r0, r1, 0x7531`：抽取 4 个元素各自最高字节拼成一个 `uint32_t`（每字节为 `0xFF` 或 `0x00`）；
3. `dp4a.s32.s32 nib, ind, 0xF8FCFEFF, 0`：利用有符号字节点积，从高到低字节权重为 `{-8, -4, -2, -1}`，与 `0xFF (-1)` 相乘后恰为 `{8, 4, 2, 1}`！一条 `dp4a` 直接把 4 个布尔值压缩为 4-bit nibble；
4. `mad.lo.u32 hit_mask, hit_mask, 16, nib`：左移 4 位并并入 `hit_mask`。

第二阶段只遍历 `hit_mask` 中为 1 的比特：`__ffs(mask) - 1u` 定位最低置位，`mask &= mask - 1u` 清除它，完全跳过未命中元素 `[A]`。并且源码在 warp 前缀和计算**之前**就预先发射了第一个命中元素的 `ld.shared.u16` / `ld.shared.u32`，将共享内存读取延迟隐藏在 `__ballot_sync` 延迟之下 `[A]`。

### 3.5 `red.shared.add.u32` 与 Sink 槽优化

在 `fp32` 4-pass 以及 `bf16` 第 2 pass 的 LSB 直方图中，只有前缀等于 `pivot_prefix` 的元素需要计入对应桶。若用条件分支跳过不匹配元素，PTXAS 无法生成最快的统一原子指令。因此 `common_parts.cuh#L369, L944` 与 `v3_fp32/topk_select.cuh#L171-L179` 为每行直方图额外分配了下标为 `256` 的 **sink 槽**（总槽数 `260` 以保持 16B 对齐），不匹配的元素无分支地被重定向至 `sink` 槽执行 `red.shared.add.u32`，让 PTXAS 得以生成高吞吐的 `ATOMS.INC` 指令 `[A]`。

## 5. 估算压缩工作量与核对输入

### 5.1 期望压缩处理元素数上界推导

沿用 `DeepSelect/docs/DeepSelect-deep-dive.zh.md` `[B]` 的记号，固定输入且各元素互异，随机性仅来自均匀随机块排列 $p$。设输入长度 $N$，块大小 $B$，触发压缩增量 $B_2$，定义：

$$m = \left\lceil \frac{N}{B} \right\rceil, \qquad L = k + B + B_2, \qquad H_m = \sum_{i=1}^{m} \frac{1}{i}$$

记 $\mathcal{B}_i$ 为第 $i$ 个被访问的块，$C_i$ 为处理前的候选集合（$|C_i| < k + B_2$），$A_i$ 为该块中被追加进候选缓冲区的元素个数。

1. **排名上界**：由于此前未进入 $C_i$ 的元素均 $\le T$，因此从 $\mathcal{B}_i$ 新加入的任意元素在前 $i$ 个已访问块 $U_i = \{\mathcal{B}_1, \dots, \mathcal{B}_i\}$ 中的排名至多为 $|C_i| + |\mathcal{B}_i| \le |C_i| + B < L$。
2. **条件期望**：给定集合 $U_i$ 时，$\mathcal{B}_i$ 在 $U_i$ 中均匀分布。记 $T_i$ 为 $U_i$ 中前 $L$ 大元素（不足则全取），则：

$$\mathbb{E}[A_i \mid U_i] \le \frac{1}{i}\sum_{b \in U_i} |b \cap T_i| = \frac{|T_i|}{i} \le \frac{L}{i}$$

3. **总追加数与压缩次数**：由期望线性性得 $\mathbb{E}[A] = \sum_{i=1}^m \mathbb{E}[A_i] \le L H_m$。每次循环内 `reconstruct` 至少淘汰 $B_2$ 个元素，故压缩次数 $R$ 满足 $R B_2 \le A$。
4. **总处理元素数 $W$**：每个追加元素被处理 1 次，每次循环内压缩保留的 $k$ 个 survivor 后续再被处理 1 次，因此 $W = A + kR$，代入得：

$$\mathbb{E}[W] \le \left(1 + \frac{k}{B_2}\right) L H_m = \left(1 + \frac{k}{B_2}\right) (k + B + B_2) \bigl(\ln m + O(1)\bigr)$$

当 $B, B_2 = \Theta(k)$ 时，片上 Radix-Select 的期望总工作量仅为 $O\!\left(k \log\frac{N}{k}\right)$，远低于全量扫描的 $O(N)$ `[B]`。

> **如何使用这个上界。** 证明假设块序为均匀随机排列。实现采用固定常数的仿射置换并优先读尾段，不能把这一假设直接套到每个具体输入。读取原始分数的工作量仍为线性，上式只估算候选压缩工作。[置换常量](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh#L345-L350) `[A][D]`

### 5.2 字节对齐与 Shared Memory 布局公式

- **CUDA 输入行步长对齐**：`INPUT_STRIDE_ALIGNMENT_REQUIREMENT = 1024` 字节（即 `bf16` 为 512 元素倍数，`fp32` 为 256 元素倍数），输出行步长对齐 `OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT = 32` 字节 `[A]`（`structs.h#L17-L18`）。
- **TMA 3D 描述符维度拆分**：因 128B swizzle 对最内层 box dim 的硬件限制，逻辑形状 `[batch_size, vocab_size]` 被拆分为 3D `[NUM_ELEMS_PER_TMA_ROW, ceil(vocab_size / NUM_ELEMS_PER_TMA_ROW), batch_size]`，其中 `NUM_BYTES_PER_TMA_ROW = 128` 字节（`bf16`: 64 元素，`fp32`: 32 元素），`NUM_TMA_ROWS_PER_SEG = 512 / NUM_ELEMS_PER_TMA_ROW` `[A]`（`common_parts.cuh#L395-L437`）。
- **`vocab_size` 的严格上界（不含）**：CUDA 为 $2^{23} = 8{,}388{,}608$（受限于 FP32 非规格化整数加法精度上限），Ascend 为 $2 \times 1024 \times 1024 = 2\text{M}$ `[A]`（`structs.h#L20-L22, L42`）。

### 5.3 `DeepInfer` 各调用场景张量维度演进表

| 调用场景 | 调用位置 | 输入张量与 `dtype` | `topk` | `sorted` / `sorted_index` / `return_value` | 输出张量 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DSA 候选块粗筛** | `index_attn.py: _topk_candidate_block` (`#L213-L223`) | `block_scores: [M, aligned_num_blocks]`, `bf16`（1024B 行对齐） | `candidate_topk_blocks` ($\le 4096$, 8 的倍数，见下方检查) | `False` / `True` / `False` | `output_idx: [M, topk_blocks]`, `int32` (`-1` 填充) |
| **DSA Prefill/Decode 精筛** | `index_attn.py: _topk_prefill` (`#L358-L369`), `_topk_decode` (`#L491-L500`) | `p_sum: [chunk_q, max_kv_len 或 candidate_tokens]`, `bf16` | `self.topk_tokens`（典型 `512`） | `False` / `True` / `False` | `topk_index: [chunk_q, topk_tokens]`, `int32` (`-1` 填充，Prefill 可直接带 `output_idx_offset=ks`) |
| **Sampler `force_topk` 预筛** | `sampler_utils.py: process_sampling` (`#L166`), `_compute_prompt_logprobs_chunk` (`#L83`) | `logits: [total_q, vocab_size]`, `fp32` | `force_topk` | `False` / `False` / `True` | `logits: [total_q, force_topk]` (`fp32`), `token_index: [total_q, force_topk]` (`int32`) |
| **Top Logprobs 排序导出** | `sampler_utils.py: prepare_top_info` (`#L41`) | `logprobs: [Q, vocab_or_force_topk]`, `fp32` | `max_top_logprobs`（典型 16/32/64） | `True` / `False` / `True` | `top_logprobs` (`fp32`), `top_token_ids` (`int32`, 按值降序) |
| **DSpark 草稿 Top-K 采样** | `dflash.py: sample_drafts` (`#L327-L333`) | `logits: [req_cnt, vocab_size]`, `fp32` | `self.force_topk` | `False` / `False` / `True` | 原地写入 `next_n_token_logprobs_index[:, step_i]` (`int32`) |

候选块配置还需满足[拓扑检查](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/cross_layer.py#L157-L182)。`index_attn.py` 的局部检查只要求 4 的倍数，完整共享配置要求 8 的倍数。`[A]`

## 6. CUDA 代码导读

### 6.1 `distort` 与 `distort_x2`（`csrc/cuda_kernels/bit_utils.cuh#L32-L70`）`[A]`

```cpp
template<typename UIntValueT>
__device__ __forceinline__
UIntValueT distort(const UIntValueT &x) {
    static_assert(sizeof(UIntValueT) == 2 || sizeof(UIntValueT) == 4);
    if constexpr (sizeof(UIntValueT) == 2) {
        // bf16: 负数(MSB=1)全翻转 0xFFFF -> 映射至 [0x0000, 0x7FFF]
        //       正数(MSB=0)仅翻符号位 0x8000 -> 映射至 [0x8000, 0xFFFF]
        UIntValueT mask = (x&0x8000) ? 0xFFFF : 0x8000;
        return x ^ mask;
    } else {
        // fp32: shr.s32 算术右移 31 位得 0x00000000(正) 或 0xFFFFFFFF(负)
        //       lop3.b32 lut=0x1e 计算 x ^ (t | 0x80000000)
        uint32_t t, d;
        asm ("shr.s32 %0, %2, 31;\n"
             "lop3.b32 %1, %2, %0, 0x80000000, 0x1e;\n"
             : "=r"(t), "=r"(d)
             : "r"((uint32_t)x));
        return (UIntValueT)d;
    }
}

template<typename UIntValueT>
__device__ __forceinline__
void distort_x2(UIntValueT result[2], const UIntValueT input[2]) {
    if constexpr (sizeof(UIntValueT) == 2) {
        asm volatile (
            "{"
            ".reg .u32 mask;"
            // 0xbb99: 提取 input 字节 1 和字节 3 的符号位扩展结果(prmt 自动做符号扩展)
            //         若原 bf16 为负，对应 16 位变为 0xFFFF；为正则为 0x0000
            "prmt.b32 mask, %1, 0, 0xbb99;"
            "or.b32 mask, mask, 0x80008000;"  // 保证正数的符号位也被翻转
            "xor.b32 %0, mask, %1;"           // 同时完成两个 bf16 的保序映射
            "}"
            : "=r"(*(uint32_t*)(result))
            : "r"(*(uint32_t*)(input))
        );
    } else {
        result[0] = distort(input[0]);
        result[1] = distort(input[1]);
    }
}
```
> **硬件细节**：`prmt.b32` 选择字节索引 `0x9`（字节 1 的最高位符号扩展）和 `0xb`（字节 3 的最高位符号扩展）——一条指令完成了两个符号位提取 + 掩码广播，无任何分支。

### 6.2 `bf16` 主循环：TMA 等待 → 4-elem nibble `hit_mask` → 并行前缀 → 稀疏追加（`common_parts.cuh#L1410-L1488`）`[A]`

```cpp
uint32_t hit_mask = 0;
if (is_warp_active) {
    // 等待当前槽位 TMA 3D 搬运完成（phase 奇偶翻转实现无重置流水线屏障）
    smem.tma_load_full_bar[tma_buf_idx].wait(tma_buf_phase);
    ValueT values[NUM_ELEMS_PER_THREAD_PER_ROUND]; // 固定 16 个 bf16
    // 按 128B swizzle 逆映射加载 2 个 128-bit 向量（共 16 个 bf16）到寄存器
    Base::template load_swizzled_slice<NUM_128b_PER_THREAD_PER_ROUND>(
        values, buf, smem_read_offset, chunk_swizzle_mask);
    CUTE_UNROLL
    for (int32_t j = NUM_ELEMS_PER_THREAD_PER_ROUND - 4; j >= 0; j -= 4) {
        asm volatile (
            "{\n"
            ".reg .b32 r0, r1, ind, nib;\n"
            // .gtu = unordered greater-than: 命中阈值或任一操作数为 NaN 均置 0xFFFF
            // 从而确保所有 NaN 必定流入 incoming 缓冲区并在后续 census 中被精确捕获！
            "set.gtu.s32.bf16x2 r0, %1, %3;\n"
            "set.gtu.s32.bf16x2 r1, %2, %3;\n"
            // 抽取 4 个结果的低/高字节 {r0.b1, r0.b3, r1.b1, r1.b3} -> 0x00 或 0xFF
            "prmt.b32 ind, r0, r1, 0x7531;\n"
            // 有符号字节点积: (-1)*(-1)=1, (-1)*(-2)=2, (-1)*(-4)=4, (-1)*(-8)=8
            "dp4a.s32.s32 nib, ind, 0xF8FCFEFF, 0;\n"
            // 移位拼入 32-bit hit_mask（低位对应小下标元素）
            "mad.lo.u32 %0, %0, 16, nib;\n"
            "}\n"
            : "+r"(hit_mask)
            : "r"(*(const uint32_t*)(values + j)),
              "r"(*(const uint32_t*)(values + j + 2)),
              "r"(threshold_x2_bits)
        );
    }
}
uint32_t num_new_incomers = __popc(hit_mask);                  // 本线程命中数 (0..16)
uint32_t warp_total_hits = __reduce_add_sync(0xFFFFFFFF, num_new_incomers);
if (lane_idx == 0) smem.warp_cnt[warp_idx] = warp_total_hits;
__syncthreads();

// 关键延迟隐藏：在 lane 前缀和计算之前，先发起首个命中元素的 SMEM 读取
uint32_t first_hit_e = hit_mask != 0 ? __ffs(hit_mask) - 1u : 0u;
uint32_t first_hit_val = 0;
if (is_warp_active && warp_total_hits != 0) {
    asm volatile ("ld.shared.u16 %0, [%1];"
                  : "=r"(first_hit_val)
                  : "r"(elem_addr_base + ((first_hit_e ^ chunk_swizzle_mask) << 1)));
}

// 5 条彼此独立的 __ballot_sync 计算 warp 内排他前缀和，关键路径远短于 5 步依赖的 shfl.up
uint32_t lane_prefix = 0;
CUTE_UNROLL
for (uint32_t k = 0; k < 5; ++k) {
    uint32_t bit = __ballot_sync(0xFFFFFFFF, (num_new_incomers >> k) & 1u)
                 & ((1u << lane_idx) - 1u);
    lane_prefix += (uint32_t)__popc(bit) << k;
}
```
> **对比 `v3_fp32`**：在 `v3_fp32/topk_select.cuh#L515` 中，由于每个线程 16 个元素使用逐元素 `setp.gtu.f32` + `@p or.b32`，lane 前缀使用 `warp_level_exclusive_prefix_sum`（`shfl.sync.up.b32` 5 步迭代）；而 `bf16` 核进一步利用 5 个相互独立的 `__ballot_sync` 压平了关键路径 `[A]`。

#### 6.2.1 位级数据流：`bf16x2` → `set.gtu` → `prmt 0x7531` → `dp4a 0xF8FCFEFF` 生成 4-elem nibble `hit_mask`

下图逐 bit 还原 `common_parts.cuh#L1416-L1431` 中单次迭代（以 4 个 `bf16` 元素 `{e0, e1, e2, e3}` 为例，假设 `e0=命中, e1=未命中, e2=NaN, e3=命中`）的 5 条 PTX 指令变换过程 `[A]`：

```layout:mask
输入寄存器 (per thread, values[j..j+3], 与 threshold_x2_bits = {T, T} 比较)
┌─────────────────────────────────┬─────────────────────────────────┐
│ %1 = { e1 (hi16) , e0 (lo16) }  │ %2 = { e3 (hi16) , e2 (lo16) }  │
│        miss        hit (>T)     │        hit (>T)    NaN (hit!)   │
└──────────────┬──────────────────┴──────────────┬──────────────────┘
               │ set.gtu.s32.bf16x2              │ set.gtu.s32.bf16x2
               │ (.gtu: >T 或 NaN 均置 0xFFFF)   │
               ▼                                 ▼
┌──────┬──────┬──────┬──────┐     ┌──────┬──────┬──────┬──────┐
│r0.B3 │r0.B2 │r0.B1 │r0.B0 │     │r1.B3 │r1.B2 │r1.B1 │r1.B0 │
│ 0x00 │ 0x00 │ 0xFF │ 0xFF │     │ 0xFF │ 0xFF │ 0xFF │ 0xFF │
└──┬───┴──────┴──┬───┴──────┘     └──┬───┴──────┴──┬───┴──────┘
   │ idx=3       │ idx=1             │ idx=7       │ idx=5
   └─────────────┴─────────┬─────────┴─────────────┘
                           │ prmt.b32 ind, r0, r1, 0x7531
                           │ 拼接 {r1, r0} 共 8B，按索引 [7,5,3,1] 抽取高字节
                           ▼
        ┌──────────┬──────────┬──────────┬──────────┐
ind =   │  B3(e3)  │  B2(e2)  │  B1(e1)  │  B0(e0)  │   (每字节仅 0xFF=-1 或 0x00=0)
        │  0xFF    │  0xFF    │  0x00    │  0xFF    │
        │  (-1)    │  (-1)    │  ( 0)    │  (-1)    │
        └────┬─────┴────┬─────┴────┬─────┴────┬─────┘
             │ ×        │ ×        │ ×        │ ×
        ┌────┴─────┬────┴─────┬────┴─────┬────┴─────┐
weight= │  0xF8    │  0xFC    │  0xFE    │  0xFF    │   = 0xF8FCFEFF (signed int8)
        │  (-8)    │  (-4)    │  (-2)    │  (-1)    │
        └────┬─────┴────┬─────┴────┬─────┴────┬─────┘
             │ (+8)     │ (+4)     │ ( 0)     │ (+1)   dp4a.s32.s32 nib, ind, 0xF8FCFEFF, 0
             └──────────┴────┬─────┴──────────┘
                             ▼
nib = (-1)*(-8) + (-1)*(-4) + 0*(-2) + (-1)*(-1) = 13 = 0b1101 (4-bit nibble)
                             │
                             │ 循环 j = 12 → 8 → 4 → 0 (倒序!)
                             │ mad.lo.u32 hit_mask, hit_mask, 16, nib  (左移 4 位 + 并入低 nibble)
                             ▼
bit:   31         16 15     12 11      8 7       4 3  2  1  0
      ┌─────────────┬─────────┬─────────┬─────────┬──┬──┬──┬──┐
mask= │ 0000...0000 │e15..e12 │e11..e8  │ e7..e4  │e3│e2│e1│e0│
      │  (16b unused│ nibble3 │ nibble2 │ nibble1 │ 1│ 1│ 0│ 1│
      └─────────────┴─────────┴─────────┴─────────┴──┴──┴──┴──┘
       └─ __popc(mask) = 命中数     └─ __ffs(mask)-1 定位最低置位，mask &= mask-1 稀疏弹出
```

> **读位序时要注意**：`dp4a` 是四路 8 位整数点积指令，此处将 `0xFF (-1)` 与负数 2 的幂权重 `{-8,-4,-2,-1}` 相乘，**无进位、无分支、1 条指令**同时完成单线程中 4 个元素的布尔值→bitmask 压缩；且循环按 `j = 12, 8, 4, 0` 倒序执行，使得最终 `e0` 落在 bit 0，`__ffs(hit_mask)-1` 直接对应最小下标元素 `[A]`。

### 6.3 `bf16` `histogram_radix_lsb_for_pivot_msb`（`common_parts.cuh#L934-L967`）`[A]`

```cpp
bool bucket_negative = pivot_hi8 < 0x80;
uint32_t orig_pivot_hi8 = bucket_negative ? 0xFF - pivot_hi8 : pivot_hi8 - 0x80; // 反 distort
uint32_t raw_hi8_x2 = (orig_pivot_hi8 << 16) | orig_pivot_hi8;
uint32_t low_byte_xor = bucket_negative ? 0xFFFFFFFFu : 0u;
uint32_t scratch_bucket_idx_x2 = 0x01000100; // 双路均指向 sink 槽 256
// 内联 PTX：
//   prmt.b32 hi, raw, 0, 0x5341;              // 取出两个原始高字节 -> 0x00hh00hh
//   set.eq.s32.bf16x2 sel, hi, raw_hi8_x2;    // 高字节匹配 pivot 桶的 lane 置 0xFFFF
//   lop3.b32 lo, raw, low_byte_xor, 0x00ff00ff, 0x28; // lo = (raw ^ xor) & 0x00ff00ff
//   lop3.b32 t, sel, lo, 0x01000100, 0xca;    // 匹配则取低字节桶号，否则进 sink 槽 256
//   red.shared.add.u32 [a0], 1; red.shared.add.u32 [a1], 1;
```

### 6.4 `find_pivot_in_histogram`（`common_parts.cuh#L532-L585`）`[A]`

由 warp 0 的 32 条 lane 协作完成 256 桶的后缀和查找：每 lane 一次加载 8 个 `uint32_t` 桶计数（两次 `ld.shared.v4`），先求本 lane 局部和 `local_sum`，再通过 `warp_level_exclusive_suffix_sum(local_sum, lane_idx)` 得到大于当前 lane 所有桶的总元素数，随后在寄存器内展开 8 桶后缀和 `suffix_count[0..8]`，满足 `suffix_count[8] < topk <= suffix_count[0]` 的唯一拥有者 lane 使用无分支的 3 层 `SEL` 树直接选出 `pivot_bucket` 和 `num_should_select = topk - suffix_count[j+1]` `[A]`。在 `fp32` 4-pass 路径中，还启用 `CHECK_IF_SHOULD_SELECT_WHOLE_BUCKET = true`：若 `topk == suffix_count[j]`，说明整个桶都应被选中，立刻通过 `__reduce_or_sync` 通知全 warp 提前终止后续字节轮次 `[A]`。

### 6.5 `sorted_index` 窗口偏移重排（`common_parts.cuh#L747-L802`）`[A]`

因为主循环以 512 元素段（window）为单位访问且段内线程按索引升序写出，同一 window 内的幸存者**在局部已经有序且连续**，只是整个 window 组之间处于伪随机访问顺序。因此当 `SORT_BY_INDEX = true` 且 `end_vocab_idx > NUM_ELEMS_IN_INIT_WINDOW` 时，只需复用 `incoming_topk_pairs` 作为 `window_scatter_delta` 数组：
1. `atomicAdd_block` 统计每个 window 被选中的元素个数（`#L760-L762`）；
2. 对 window 计数做排他前缀和，得到每个 window 在最终输出中的起始偏移（`#L766-L786`）；
3. 对每个 window 的**首个元素** `i`（即 `window_idx != prev_elem_window_id`），执行 `window_scatter_delta[window_idx] -= i`（`#L791-L799`）；
4. 拷贝时直接写至 `dst_pos = (i + window_scatter_delta[idx / 512]) & (MAX_TOPK - 1)`（`#L816`）。

该算法完全避免了 $O(k \log k)$ 的排序，代价仅是一次 $O(k + W)$ 的共享内存计数与前缀和 `[A][D]`。

### 6.6 `v3_cluster` 跨 CTA 发送与提前 Pivot（`v3_cluster/topk_select.cuh#L162-L255`）`[A]`

- 先在 `ku::barrier_cluster_arrive_relaxed()` / `barrier_cluster_wait_acquire()` 处做全 Cluster 同步，防止快结束的 CTA 提前覆写慢 CTA（尤其是 CTA0）仍在扫描的 `tma_load_buf` 和 `incoming_topk_pairs`（`#L159-L160`）`[A]`。
- 每个 CTA 使用 `cute::set_block_rank(..., 0)` 获取 CTA0 的 DSMEM 远端地址，第一波 `ku::st_async` 仅发纯 16-bit 数值数组至 CTA0 的 `incoming_topk_pairs` 并绑定 `gather_val_bar`（同时通过 `st_async_32b` 上报 `nan_seen`）；第二波发完整的 64-bit `(val, idx)` 对至 CTA0 的 `tma_load_buf` 并绑定 `gather_bar` `[A]`。
- CTA0 在 `gather_val_bar.wait(0)` 后立刻执行 `histogram_radix_msb` + `compute_pivot_and_quota<true>`，直到需要把最终选中对拷回 `surviving_topk_pairs` 前才执行 `gather_bar.wait(0)`，使两阶段传输与计算有机会重叠 `[A]`。

## 7. 执行流程与内存布局

### 7.1 `SharedMemoryPlanBase` 生命周期与三级复用（`common_parts.cuh#L439-L453`）`[A]`

| 字段 | 类型与大小 | Init 阶段 | Main 扫描阶段 | Epilogue 阶段 |
| :--- | :--- | :--- | :--- | :--- |
| `surviving_topk_pairs[2][MAX_TOPK]` | `uint64_t` (A/B 双缓冲) | 填充 `-INF` 哨兵并写入初始 Top-K | `reconstruct` 乒乓切换存 `(val, idx)` | 另一缓冲拆分为 `smem_value_buf` 与 `smem_index_buf` |
| `incoming_topk_pairs[NUM_EXTRA_SLOTS]` | `uint64_t` (`RT + B`) | **复用 1**：作 `init_buf` 接 TMA `init_window` (32 KiB) | **复用 2**：存阈值命中新增 `(val, idx)` | **复用 3**：存 `window_scatter_delta` 或 `cub::BlockRadixSort::TempStorage` |
| `tma_load_buf[NUM_TMA_LOAD_BUFS][B]` | `ValueT` (`TMA_DEPTH × B`) | 预取前 `TMA_DEPTH-1` 轮 main 数据 | TMA 环形流水线加载（128B swizzle） | `v3_cluster` 阶段复用为 `gather_pairs` 接收区 |
| `reconstruct_bucket_counter[2][260]` | `uint32_t` (2080B) | 两 pass Radix 直方图（含 sink 槽） | 同左；亦临时借作 `eq_pass_warp_cnt` | 闲置 |

> **注意**：`common_parts.cuh#L377-L385` 通过 `static_assert` 严格保障上述复用不越界：例如 `sizeof(BlockRadixSortTempStorageT) <= NUM_EXTRA_SLOTS * 8` 且启用 `sorted_index` 时 `NUM_EXTRA_SLOTS * 8 / 4 >= MAX_VOCAB_SIZE / 512` `[A]`。

#### 7.1.1 字节级内存布局图：32 KiB `init_window`、仿射模 512-elem 段遍历与 `sink` 槽直方图

基于 `common_parts.cuh#L313-L370, L439-L459, L944`，下图展示单行逻辑序列如何被切分为 **Perm 前缀（伪随机段序）+ Tail 后缀（原序 4096 elems）**，以及 `incoming_topk_pairs`（Init 阶段作 32 KiB `init_buf`）与 `reconstruct_bucket_counter[2][260]` 的字节布局 `[A]`：

```layout:segments
逻辑输入行 [0 .. end_vocab_idx)  (段粒度 NUM_ELEMS_PER_SEG = 512 elems; bf16=1024B/seg, fp32=2048B/seg)
┌──────────────────────────────────────────────────────────┬───────────────────────────────┐
│        perm 前缀: num_perm_segs 个 512-elem 段           │ tail 后缀: 末段 ≤4096 个有效值    │
│   (对齐至 NUM_TAIL_SEGS=8 的倍数; 仿射模置换遍历)        │ (NUM_TAIL_SEGS = 8 segs)      │
│   seg_id = ((lin%L)*(0xB559EB75%L)+0x22262226) % L       │ 始终按原序最先加载并扫入      │
└───────────────────┬──────────────────────────────────────┴───────────────┬───────────────┘
                    │ 前 24 segs (bf16) / 8 segs (fp32)                    │ 8 segs (4096 elems)
                    ▼                                                      ▼
init_buf (复用 incoming_topk_pairs 前 32 KiB = 32,768 B; common_parts.cuh#L320,L1192)
┌──────────────────────────────────────┬───────────────────────────────────────────────────┐
│  tail 8 segs = 4096 elems            │  perm 首窗段 (装满 32 KiB 余量; 不足补 -INF)      │
│  bf16: 8 KiB  | fp32: 16 KiB         │  bf16: 24 segs = 12,288 elems (24 KiB, 总 16,384) │
│  (未满 512 的末段尾部填 PLACEHOLDER) │  fp32:  8 segs =  4,096 elems (16 KiB, 总  8,192) │
└──────────────────────────────────────┴───────────────────────────────────────────────────┘
  └──> 主循环继续按 advance_perm_state(state += stride) 遍历剩余 perm 段 (每轮 B=4096/8192 elems)

SharedMemoryPlanBase 关键区字节布局 (1024B / 16B 对齐)
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ surviving_topk_pairs[2][MAX_TOPK]   (CUTE_ALIGNAS(1024))                                 │
│   uint64_t: bf16=[unused(16b)|val(16b)|idx(32b)], fp32=[val(32b)|idx(32b)]               │
│   例 MAX_TOPK=512: 2 × 512 × 8B = 8 KiB (A/B 双缓冲乒乓切换)                             │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│ incoming_topk_pairs[NUM_EXTRA_SLOTS] (NUM_EXTRA_SLOTS = RT + B, CUTE_ALIGNAS(1024))      │
│   例 RT=4096,B=4096: 8192 × 8B = 64 KiB (>=32KiB init_buf; >=64KiB sorted_index delta表) │
│   三阶段复用: [Init] 32KiB init_buf → [Main] 新增命中对 → [Epi] window_scatter_delta/CUB │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│ tma_load_buf[TMA_DEPTH][B]           (CUTE_ALIGNAS(1024), 128B swizzle 环形流水线)       │
│   例 bf16 v3_cluster: 16 × 4096 × 2B = 128 KiB (Epi 复用为 gather_pairs 接收区)          │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│ reconstruct_bucket_counter[2][260]   (CUTE_ALIGNAS(16), 每行 260×4B = 1040B = 65×16B)    │
│   Row 0 (MSB/Pass0..3) & Row 1 (LSB):                                                    │
│   ┌───────────────────────────────────────────────┬──────────┬────────────────────────┐  │
│   │ slots [0 .. 255] : 256 个 Radix 桶 (1024 B)   │ slot 256 │ slots [257..259]       │  │
│   │ 128-bit ld.shared.v4 读取要求 16B 对齐         │  sink 槽 │ 12 B 填充对齐至 16B    │ │
│   │                                               │  (4 B)   │ (0x01000100 写入 256)  │  │
│   └───────────────────────────────────────────────┴──────────┴────────────────────────┘  │
│   total = 2 × 1040 B = 2,080 B                                                           │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

### 7.2 变长序列（`end`）、Shortcut 与 NaN 契约

- **Shortcut 路径（`end_vocab_idx <= args.topk`）**：跳过一切 TMA 扫描与直方图，直接由 `EpilogueRunner::topk_select_epilogue<true>` 生成 `0..end-1` 索引（加 `output_idx_offset`），其余位置填 `idx_oob_fill_value` / `value_oob_fill_value` `[A]`（`v3/topk_select.cuh#L58-L67`）。**注意**：CUDA 后端在 shortcut 路径下**不做 NaN 检查** `[A][B]`。
- **NaN 处理契约差异**：NaN 检测在非 shortcut 路径下常开，通过 `min.NaN.{bf16x2,f32}` 聚合与 `set.nan` 判别 `[A]`。当 `abort_when_nan_found=True`（默认）时调用 `ku::trap()` 中止 kernel；为 `False` 时，**CUDA 仅将 `output_idx[batch_idx][0]` 写为 `0x3F3F3F3F`**（`common_parts.cuh#L848`），而 **Ascend 将整行 `output_idx[batch_idx]` 填充为 `0x3F3F3F3F` 且短行也会检查** `[A][B]`（`interface.py#L68-L70`）。

### 7.3 Ascend NPU 后端实现差异概要

Ascend 后端（`csrc/ascend_kernels/{bf16,fp32}/kernel_body.h`）复用相同的总体算法思想与 `TopkSelectArgs` 结构体，但使用昇腾 `asc_simd.h` 的向量硬件原语实现：`asc_loadalign_deintlv_postupdate` 拆解高低字节平面，`asc_cumulative_histogram_bin0` / `bin1` 直接在两个 128-lane `vector_uint16_t` 寄存器内构建 256 桶**累计直方图**，`find_bucket` 通过向量比较 `asc_ge` 与 `asc_reduce_min` 定位 pivot 桶；在 `fp32` `sorted=True` 分支下使用 `SortType::MERGE_SORT` 降序排列 `[A]`。

---

## 8. 性能数据与瓶颈分析

### 8.1 性能结论与证据边界

- **官方宣称加速比 `[B]`**：`DeepSelect/README.md#L3-L5` 报告相比原生 `torch.topk`，在 Lightning Indexer（`bf16`, `topk=512`）与 Sampling（`fp32`, `vocab_size=129280`, `topk=512`）场景下可实现 **2～20× 加速**。
- **原始基准数据缺失说明 `[U]`**：仓库内 `assets/perf_bf16_cuda.png`、`perf_bf16_ascend.png`、`perf_fp32_cuda.png`、`perf_fp32_ascend.png` 为图片图表，不含文本表格或原始 CSV 数值；不同输入的具体速度需要另测。可以在目标设备上直接运行 `python3 tests/test.py --perf-only` 获取实测有效显存带宽比值 `[B]`。

### 8.2 五大核心性能瓶颈与工程权衡

| 瓶颈维度 | 根因分析 | `DeepSelect` 对应解法 | 证据 |
| :--- | :--- | :--- | :--- |
| **1. HBM 带宽与重复读取** | TopK 无 FLOP，理论上限取决于有效 HBM 带宽 | 单遍 `SM90_TMA_LOAD_3D` + `EVICT_FIRST` 缓存提示 + `sm100` `LDG.256`/`STG.256` | `[A]` |
| **2. 整数流水线拥塞** | 大量位运算/比较/地址自增抢占整数管线 | FP32 非规格化加法替代部分整数加法；`bf16x2` `dp4a` 打包；`bf16x2`/`f32` FP 管线累加 GT/EQ 计数 | `[A][B]` |
| **3. Wave Quantization** | 小 `batch_size` 时活跃 SM 严重不足 | `v3_cluster` 启用 `CLUSTER_SIZE=16` 跨 SM 切分单条长序列；`num_waves==1` 切 `512t/occ1/B=8192/TMA=5` 提升单 CTA 吞吐 | `[A][B]` |
| **4. 寄存器溢写（Spill）** | 寄存器内缓存大量 `init_values` 与直方图缓冲 | `setup.py#L178-L191` 注册 `SpillCheckBuildExtension`，构建后反汇编扫描栈帧，超过基线 `8` 字节直接失败 | `[A]` |
| **5. 输出与排序开销** | `return_value=True` 与 `sorted_index=True` 增加写回与重排 | `DeepInfer` Indexer 全链路置 `return_value=False`（`README.md#L28` 注明约快 10% `[B]`）；`sorted_index` 采用 $O(k+W)$ window-delta 重排 | `[A][B]` |

## 9. 总结与跨库调用表

回到开头，紧凑下标 13 经过候选块号还原成 69，再经页表映射成 197。至此，注意力的整条路径接通了。想复现时先比有效长度和逻辑位置，再比物理槽号。两个缓存分配不同的运行即使读到同一内容，槽号也可能不同。

### 9.1 区分打分、选择和计算

下面按模型模块列出可用入口。表中有可替代的实现，例如同一层的专家计算会根据拓扑走 Mega-MoE 或 DeepEP 分步路径。具体判断见[第 07 章](./07_DeepGEMM源码.md)。

```mermaid
%% arch: select-stack
flowchart TB
    R1["① 模型模块"]:::muted ~~~ R2["② 数学运算"]:::muted ~~~ R3["③ 算子 API"]:::muted ~~~ R4["④ Kernel 仓库"]:::muted ~~~ R5["⑤ 硬件单元"]:::muted

    M1["Attention 四段<br/>QKV · Indexer · MLA · WV/O"]:::model --> O1["QKV GEMM · MQA 打分<br/>稀疏注意力"] --> A1["v41f_qkv_lora · mqa_logits<br/>flash_mla_* · topk"]:::kernel --> K1["DeepGEMM · FlashMLA<br/>DeepSelect"]:::kernel --> H1["Tensor Core + TMEM<br/>TMA · HBM"]:::mem
    M2["MoE<br/>路由 · 分发 · 专家 FFN"]:::model --> O2["Router GEMM + Top-K<br/>Dispatch · FFN · Combine"] --> A2["bf16_mega_gate<br/>fp8_fp4_mega_moe"]:::kernel --> K2["DeepGEMM · DeepEP<br/>TileKernels"]:::kernel --> H2["Tensor Core + TMEM<br/>NVLink · RDMA"]:::comm
    M3["mHC 残差<br/>Engram 记忆"]:::model --> O3["Sinkhorn + RMSNorm<br/>哈希查表 + 门控"] --> A3["mega_mhc<br/>tile_kernels.engram"]:::kernel --> K3["DeepGEMM · DeepEP<br/>TileKernels"]:::kernel --> H3["Tensor Core · CUDA Core<br/>RDMA · HBM"]:::mem
    M4["LM Head · 采样<br/>DSpark"]:::model --> O4["Top-K 筛选<br/>温度 / Top-P / 拒绝采样"] --> A4["topk<br/>fused_sample"]:::kernel --> K4["DeepSelect<br/>DeepInfer tilelang_ops"]:::kernel --> H4["CUDA Core · SMEM<br/>HBM"]:::mem

    classDef model fill:#3b82f622,stroke:#3b82f6
    classDef kernel fill:#a855f722,stroke:#a855f7
    classDef comm fill:#f59e0b22,stroke:#f59e0b
    classDef mem fill:#10b98122,stroke:#10b981
    classDef muted fill:#64748b14,stroke:#64748b,stroke-dasharray:4 3
```

| 模型模块 | 数学运算 | 算子 API | Kernel 实现（仓库与文件） | 主要硬件单元 |
| :--- | :--- | :--- | :--- | :--- |
| mHC 残差与层间规范化（`hc.py`） | Post 残差融合 + Sinkhorn-Knopp + Pre Mix + RMSNorm（可选 FP8 Cast） | `deep_gemm.mega_mhc` | DeepGEMM `sm100_mega_mhc_inference.cuh`；DeepGEMM-Ascend `mega_mhc.hpp` | Tensor Core、TMEM、CUDA Core |
| Attention QKV LoRA 投影（`attn.py` / `v41f_projections.py`） | FP8 QKV GEMM + RMSNorm + RoPE + Q_B GEMM + KV 量化写入 | `deep_gemm.experimental.v41f_qkv_lora`；`tilelang_ops.fused_norm_rope_cast_store_kvcache` | DeepGEMM `experimental/sm100_v41f_qkv_lora.cuh`；DeepGEMM-Ascend `experimental/v41f_qkv_lora.hpp`；DeepInfer `tilelang_ops/{cuda/quant,asc/kv_quant}.py` | Tensor Core、TMEM、HBM |
| Lightning Indexer（`index_attn.py`） | FP4/FP8 ReLU(Q·K)·W + Block Max + Top-K 选择 | `deep_gemm.fp8_fp4_[paged_][sparse_]mqa_logits`；`tilelang_ops.candidate_block_max`；`deep_select.interface.topk` | DeepGEMM `sm100_[sparse_]mqa_logits.cuh`；DeepInfer `tilelang_ops/candidate_blocks.py`；DeepSelect `csrc/cuda_kernels/v3{,_cluster,_fp32}` 与 `csrc/ascend_kernels/{bf16,fp32}` | Tensor Core、TMEM；Top-K 另用 SMEM、CUDA Core、HBM |
| Sparse MLA / CED Attention（`attn.py`） | Sparse Paged Attention：O = softmax(QKᵀ)V | 融合 `.prefill` / `.decode` 或普通 `flash_mla_sparse_fwd` / `flash_mla_with_kvcache` | FlashMLA `csrc/cuda_kernels/sm100/{prefill,decode}/sparse/.../kernel.cuh` | Tensor Core、TMEM、HBM |
| Attention WV + O 投影（`attn.py` / `v41f_projections.py`） | Grouped WV GEMM（8×1024）+ FP8 Cast + O_proj GEMM | `deep_gemm.experimental.v41f_wv_o_proj` | DeepGEMM `experimental/sm100_v41f_wv_o_proj.cuh`；DeepGEMM-Ascend `experimental/v41f_wv_o_proj.hpp` | Tensor Core、TMEM、SMEM |
| MoE 路由（`mlp.py`） | BF16 投影 → sqrtsoftplus → 加偏置选 Top-6 → 原分数归一化 → EPLB 映射 | `deep_gemm.bf16_mega_gate` | DeepGEMM `sm100_bf16_mega_gate.cuh`；DeepGEMM-Ascend `mega_gate.hpp` | Tensor Core、TMEM、CUDA Core |
| MoE 分发与专家 FFN（`mlp.py`） | EP Dispatch + Grouped FP8/FP4 FFN + SwiGLU + EP Combine | `deep_gemm.fp8_fp4_mega_moe`；`deep_ep.EPBuffer`（分步 dispatch / combine） | DeepGEMM `sm100_fp8_fp4_mega_moe_inference.cuh`；DeepEP `csrc/kernels/ep/{dispatch,combine}.hpp`；TileKernels `tile_kernels/{moe,quant,mhc}/` | Tensor Core、TMEM、NVLink / IB RDMA |
| Engram 查表与门控（`engram`） | N-gram 哈希查表 + 门控注入 | `tile_kernels.engram`；DeepEP Engram 通信 | DeepEP `csrc/kernels/engram/engram.hpp`；TileKernels `tile_kernels/engram/` | NVLink / IB RDMA、HBM |
| LM Head / 采样 / DSpark（`sampler_utils.py` / `dflash.py`） | Top-K Logits 筛选 + Temp / Top-P / Top-K + 定点 CDF / 拒绝采样 | `tilelang_ops.fused_sample` / `random_sampling`；`deep_select.interface.topk` | DeepInfer `tilelang_ops/{cuda,asc}/fused_sample.py`；DeepSelect（同上） | CUDA Core、SMEM、HBM |

> DeepGEMM 的 `mega_mhc`、`v41f_qkv_lora`、`v41f_wv_o_proj`、`bf16_mega_gate`、`fp8_fp4_mega_moe` 均经 `deep_jit::Runtime` 运行时编译、缓存与加载（DeepJIT `include/deep_jit/...`，CUDA 走 NVCC CUBIN，Ascend 走 Bisheng + `ld.lld`）。硬件列对应到 Ascend 时：Tensor Core（`tcgen05` MMA）↔ AICore Cube（MAD），TMEM / TMA ↔ L1 / L0C / UB / FixPipe，CUDA Core ↔ AIV SIMD。

对照 [DeepInfer 路由参数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py#L170-L177)和 [Mega-Gate 测试](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/tests/test_mega_gate.py#L119-L155)。常规路由先算 $s=\sqrt{\mathrm{softplus}(z)}$，用 $s+b$ 选择 Top-6，再取原始 $s$ 归一化并乘 1.5。把偏置带进权重会改变专家的相对贡献。`[A]`

例如只剩一个名额，两个专家的 logits 为 0、2，偏置为 0.5、0。正确的排名分数约为 1.333、1.458，第二位入选。若误用 Sigmoid 会得到 1.000、0.881，选择就会反过来。`[D]`

### 9.2 融合算子的调用条件

1. **`Mega-mHC`（`sm100_mega_mhc_inference.cuh` / `mega_mhc.hpp`）**：
   - 将上一子层的 `post` 残差合并、本子层的 `pre` 动态混合（含 Sinkhorn-Knopp 双随机迭代）以及 `RMSNorm (+FP8 Cast)` 三步融合进**单次 launch** `[A]`（`hc.py#L227-L228`）。
   - **CUDA 6-WG 持久化拓扑**：WG0 控制、WG1~2 做 Post（每 WG 136 reg）、WG3 做 Workspace Epilogue（40 reg）、WG4 做 Mix（40 reg）、WG5 做 Norm（96 reg），通过动态寄存器重配严格满足 `kRegisterBudget * 128 <= 64512` `[A]`（`sm100_mega_mhc_inference.cuh#L70-L88`）。
   - **与 `Mega-MoE` 的零拷贝契约**：当下游为 `Mega-MoE` 且启用 FP8 激活时，`hc.py` 将 `sym_buffer.x` / `x_sf` 指针直接传入 `mega_mhc` 作为输出目标，省去把中间激活再次复制进通信缓冲区的操作 `[A]`。

2. **`Mega-Gate`（`sm100_bf16_mega_gate.cuh` / `mega_gate.hpp`）**：
   - 在 `mlp.py#L402` 直接输出 `(topk_idx, topk_weights)`，同样支持直接写入 `sym_buffer.topk_idx` / `topk_weights` `[A]`。内部使用 `tcgen05` 1SM/2SM MMA 计算专家打分，并在 Epilogue 内融合分组 Top-K、偏置修正（含多模态 `image_bias`）以及 EPLB `logical_to_physical_map` 重映射 `[A]`。

3. **`Mega-MoE`（`sm100_fp8_fp4_mega_moe_inference.cuh` / `mega_moe.hpp`）**：
   - 取代传统的 `DeepEP.dispatch → Grouped GEMM × 2 → DeepEP.combine` 多阶段调用，在单核内以 Dispatch / Non-Epilogue MMA / Epilogue+Combine 三类 Warp 分工完成跨卡 `SymBuffer` 拉取、路由专家与共享专家的 L1/L2 GEMM（含 SwiGLU Clamp）及回写 `[A]`。常规多核路径仍保留 `DeepEP` 独立 `dispatch`/`combine` 内核作为互补 `[A]`。

- 两个实验融合核均服务于特定形状的 Decode。Wv 先在 8 组内分别执行 `4096 → 1024`，拼接后 O_proj 执行 **8192 → 5120**。`ready` 计数器协调两段矩阵乘，`mid` 是分配在设备全局内存中的中间张量。另一条 QKV 路径融合投影、归一化、RoPE 和缓存写入。[形状断言与中间分配](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/experimental/v41f_wv_o_proj.hpp#L61-L78) · [测试输入](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/tests/experimental/test_v41_flash.py#L263-L284) `[A]`

- **限制边界 `[A]`**：二者均要求非 `batch_invariant`、Decode 模式（`not is_prompt`）、硬编码 V4.1-Flash 维度，且 CUDA 要求 `sm_100` 偶数 SM 数、Ascend 要求 32 AI Core（`v41f_projections.py#L23-L86`）。

5. **`kv_quant`/`quant` 与 `fused_sample`（`DeepInfer/tilelang_ops`）**：
   - 这类非 GEMM 访存密集型算子不再手写大量 `.cu` 模板，而是采用 **TileLang** 在 `cuda/` 与 `asc/` 分目录实现；其中 `asc/kv_quant.py` 封装了精确的 E4M3 尾数倒数查表与 FP4/FP8 打包宏供 `store_kv_cache` 与 `fused_transform` 复用，而 CUDA 侧仅用 `cuda/quant.py` 提供 `ue8m0_exp_scale` 位操作宏 `[A]`。

### 9.3 排障和验证

#### 9.3.1 四大典型线上排障场景

| 场景 | 典型症状 | 根因与源码锚点 | 排查与修复动作 |
| :--- | :--- | :--- | :--- |
| **1. 误开 `--ftz=true` 破坏非规格化加法** | 编译通过但运行时输出索引大面积错乱/越界（偏移固定不变），小词表也复现 | `--use_fast_math` 隐式开启 FTZ，若丢失显式 `--ftz=false`（[`setup.py#L158`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py#L158)），FP32 非规格化数被 flush 为 `0.0`，导致 `add.f32 %0, %0, 0f00000008`（`common_parts.cuh#L1044,L1089`）与索引偏移（`#L1303-L1304`、`v3_fp32/topk_select.cuh#L69-L72`）全部归零 | 1. 检查构建日志中 `nvcc` 命令行是否同时保留 `--ftz=false` 且在 `--use_fast_math` 之后；<br/>2. 用 `cuobjdump --dump-sass` 确认存在 `FADD` 针对 subnormal 常量且未设置 FTZ 修饰符；<br/>3. 同步确认 `vocab_size < (1 << 23)`（`structs.h#L20-L22`） |
| **2. `SpillCheckBuildExtension` 构建拦截** | `pip install` 报错 `RuntimeError: Register spilling detected. Build failed!` | 改模板超参（如扩大 `B`、`RT`、循环展开度）或升级编译器导致寄存器溢出到 local memory，栈帧超过 `STACK_BASELINE = 8` 字节（[`setup.py#L178-L191`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py#L178-L191)） | 1. 查看 `--ptxas-options=-v,--warn-on-spills` 打印的具体 kernel 实例化名与 `lmem/spill` 字节数；<br/>2. 降低 `NUM_128b_PER_THREAD_PER_ROUND` / `TMA_DEPTH` 或 `occ`；<br/>3. 仅在定位中间版本时临时设 `DEEP_SELECT_DISABLE_REG_SPILL_CHECK=1`，**合入前必须清零 spill** |
| **3. 小 batch 长行未命中 `v3_cluster` 退化** | `batch_size ∈ [7, 16]` 或 `vocab_size = 500K` / `topk = 1025` 时实际 kernel 与预期不一致，应测量带宽及延迟 | 未满足 `csrc/api.cpp#L157` 硬门槛 `batch_size <= 6 && vocab_size >= 512K && topk <= 1024`，回退至 `v3` 单 CTA 核，造成严重 Wave Quantization（SM 大量空置） | 1. 用 Nsight Systems 检查实际 launch 的 kernel 符号是否含 `v3_cluster`（`gridDim.x = 16 * B`）；<br/>2. 若业务集中于 `B=7..16` 且长上下文，需评估放宽阈值（并重跑 `tests/test.py --perf-only` 对比 `v3` `num_waves==1` 拐点）；<br/>3. `topk=1025` 会跌入 correctness-only 4096 覆盖档（`api.cpp#L185-L188`），尽量对齐 `<=1024` |
| **4. 并列值 / `sorted_index=True` 窗口溢出与契约误用** | 开启 `sorted_index=True` 后自定义配置编不过 `static_assert`，或并列值场景与 `torch.topk` 索引集合不一致 | 1. `window_scatter_delta` 复用 `incoming_topk_pairs`，需满足 `NUM_EXTRA_SLOTS * 8 / 4 >= MAX_VOCAB_SIZE / 512`（即 64 KiB，`common_parts.cuh#L383-L385`）；若缩减 `RT`（如 `fp32` 小 `k` 档 `RT=768`）会溢出 delta 表，因此 `api.cpp#L213` 强制 `sorted_index` 切 `RT=4096`；<br/>2. `v3` 显式声明**不保证并列值选最小下标**（`v3/topk_select.cuh#L6`），且 `end <= topk` shortcut 路径跳过 NaN 检查；<br/>3. 若某段在幸存区被非连续拆开（改写 `reconstruct`），`window_scatter_delta[w] -= i` 会被执行两次并被 `& (MAX_TOPK - 1)` 静默回绕（`common_parts.cuh#L791-L816`） | 1. 对齐校验测试时对比 **value 集合/多重集**而非强制与 `torch.topk` 逐位比并列下标；<br/>2. 修改 `Config` 的 `RT` 时保留 `static_assert`，确保 `end_vocab_idx < MAX_VOCAB_SIZE`；<br/>3. 需要确定性 NaN 保护时关注 CUDA 仅写 `output_idx[b][0] = 0x3F3F3F3F` 与 Ascend 整行填充差异 |

> **Nsight Compute 剖析速查**：优先看四项指标——(1) `dram__throughput.avg.pct_of_peak_sustained_elapsed`（目标尽量贴近峰值带宽，远低于峰值说明卡在 ALU/屏障/Wave）；(2) `sm__warps_active` 与 `launch__cluster_size`（确认是否命中 `v3_cluster`）；(3) `l1tex__data_bank_conflicts_pipe_lsu_mem_shared`（确认 `reconstruct` 的 odd stride `| 1u` 与 128B TMA swizzle 是否生效）；(4) `smsp__stall_long_scoreboard` / `barrier`（评估 `TMA_DEPTH` 与 `gather_val_bar` 提前 pivot 的隐藏效果）。

#### 9.3.2 三阶段源码精读路线（建议总计 2～3 小时）

1. **阶段 1（30 min）：入口契约与分档路由** — 通读 [`deep_select/interface.py`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/deep_select/interface.py) → [`csrc/structs.h`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/structs.h) → [`csrc/api.cpp`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/api.cpp) → [`setup.py`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py)，重点掌握 1024B/32B 对齐契约、`--ftz=false`、`SpillCheckBuildExtension` 与 CUDA/Ascend 分档矩阵。
2. **阶段 2（60 min）：核心单核 Scan / Filter / Compact 闭环** — 精读 [`bit_utils.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/bit_utils.cuh) 与 [`common_parts.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh)（按 `#L310-L470` 内存/置换 → `#L1145-L1312` Init → `#L1395-L1488` 主循环 `hit_mask` → `#L934-L967` LSB+sink → `#L532-L585` pivot 查找 → `#L740-L824` `sorted_index` 偏移重排的顺序阅读），结合 `v3/topk_select.cuh` 看完整控制流。
3. **阶段 3（60 min）：高级变体与全栈上下游** — 对比 [`v3_cluster/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh)（DSMEM 双屏障重叠）、[`v3_fp32/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_fp32/topk_select.cuh)（4-pass 提前退出）与 Ascend SIMD 核；最后跳回 `DeepInfer/index_attn.py` 与 `sampler_utils.py`，将第 9.1 节五层全栈图与实际调用点一一对应。

## 10. 速查卡、源码定位与参考资料

| 维度 | 核心事实（源码锚定 @ `e90f1130`） |
| :--- | :--- |
| **算法范式** | **单遍 TMA 流式读取 + 随机块序阈值筛选 + SMEM 定期 Radix-Select 压缩**（Scan → Filter → Compact），均匀随机块序模型下的期望压缩工作量 $O\!\left(k \log\frac{N}{k}\right)$ `[A][B]` |
| **关键窗口常量** | `init_window = 32 KiB`（`NUM_ELEMS_IN_INIT_WINDOW = 32768 / sizeof(ValueT)`）：`bf16` 为 **16,384 elems (32 segs)**，`fp32` 为 **8,192 elems (16 segs)**；放得下时不置换。长行先读尾段（最多 4,096 项），其余段按仿射模置换遍历 `[A]`（注：单段粒度 `NUM_ELEMS_PER_SEG = 512`） |
| **数值/指令铁律** | 编译期强制 **`--ftz=false`**（`setup.py#L158`），利用 FP32 非规格化加法模拟无进位整数加法（`add.f32 %0, %0, 0f00000008`），因此 CUDA 限制 `MAX_VOCAB_SIZE = 1u << 23` `[A]` |
| **编译期护栏** | **`SpillCheckBuildExtension`**（`setup.py#L178-L191`）：构建后反汇编扫描栈帧，超过 `STACK_BASELINE = 8` 字节直接 fail（逃生阀环境变量 `DEEP_SELECT_DISABLE_REG_SPILL_CHECK`）；默认仅编译 `sm_100a` / `sm_103a`（需 NVCC 12.9+） `[A]` |
| **`v3_cluster` 触发条件** | CUDA `bf16` 且 **`batch_size <= 6 && vocab_size >= 512K && topk <= 1024`**（`csrc/api.cpp#L157`）→ 启动 `CLUSTER_SIZE = 16`（`256t`, `occ1`, `B = 4096`, `TMA = 16`），以 `gather_val_bar` / `gather_bar` 双屏障重叠跨 SM 传输与 CTA0 pivot 搜索 `[A]` |
| **主瓶颈象限** | **Memory-Bandwidth Bound（主）+ ALU/INT Issue Bound（次）**：零 FLOP 算子，理论上限受 HBM3e 带宽支配，现实吞吐常被整数比较/位操作/直方图原子冲突拉低；`return_value=False` 省约 10% `[A][B]` |
| **Top-3 锁定 SHA 源码永久链接** | 1. [`common_parts.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh)（核心 Scan/Filter/Reconstruct/Epilogue）<br/>2. [`csrc/api.cpp`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/api.cpp)（对齐校验与分档 Dispatch）<br/>3. [`v3_cluster/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh)（16-CTA DSMEM 跨 SM 归约） |

### 10.1 `DeepSelect` 目录结构与核心文件

| 路径 | 行数 | 职责说明 | 证据 |
| :--- | ---: | :--- | :--- |
| [`deep_select/interface.py`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/deep_select/interface.py) | 111 | Python 入口、平台探测（`/dev/davinci_manager`）、32B 对齐输出分配 | `[A]` |
| [`csrc/api.cpp`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/api.cpp) | 296 | PyBind11 导出、严格校验与 CUDA/Ascend 分档 Dispatch | `[A]` |
| [`csrc/structs.h`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/structs.h) | 83 | `TopkSelectArgs`、对齐常量与 `MAX_VOCAB_SIZE` 编译期断言 | `[A]` |
| [`csrc/dispatch_utils.h`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/dispatch_utils.h) | 66 | `BOOL_SWITCH` / `INTEGER_TYPE_SWITCH` 模板分发宏 | `[A]` |
| [`csrc/cuda_kernels/config.h`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/config.h) | 27 | `TopkSelectConfig` 12 维编译期超参模板 | `[A]` |
| [`csrc/cuda_kernels/bit_utils.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/bit_utils.cuh) | 90 | `distort` / `distort_x2` / `un_distort` IEEE-754 保序双射 | `[A]` |
| [`csrc/cuda_kernels/utils.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/utils.cuh) | 54 | `shfl.sync.{up,down}.b32` Warp 级前后缀和 | `[A]` |
| [`csrc/cuda_kernels/common_parts.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh) | 1520 | `EpilogueRunner`、`TopkSelectKernelBase`、`TopkSelectKernelBF16Base` 核心实现 | `[A]` |
| [`csrc/cuda_kernels/v3/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3/topk_select.cuh) | 149 | CUDA BF16 常规核（40 个预实例化 `.cu`） | `[A]` |
| [`csrc/cuda_kernels/v3_cluster/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh) | 307 | CUDA BF16 16-CTA Cluster 核（8 个预实例化 `.cu`） | `[A]` |
| [`csrc/cuda_kernels/v3_fp32/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_fp32/topk_select.cuh) | 603 | CUDA FP32 4-pass Radix 核（40 个预实例化 `.cu`） | `[A]` |
| [`csrc/ascend_kernels/bf16/kernel_body.h`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/ascend_kernels/bf16/kernel_body.h) | 962 | AscendC BF16 累计直方图 SIMD 核（仅 `int32` 索引，无 `sorted`） | `[A]` |
| [`csrc/ascend_kernels/fp32/kernel_body.h`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/ascend_kernels/fp32/kernel_body.h) | 1152 | AscendC FP32 4-pass Radix + `MERGE_SORT` 降序核 | `[A]` |
| [`setup.py`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/setup.py) | 304 | NVCC 12.9+ `sm_100a`/`sm_103a` 编译、`--ftz=false`、零 spill 编译检查 | `[A]` |

### 10.2 CUDA 分档调度参数表（`csrc/api.cpp#L154-L234`）

| 路径 | 触发条件 | `MAX_TOPK` | `THREADS` | `OCC` | `B` (elems/round) | `B2/RT` | `TMA_DEPTH` | `CLUSTER` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3_cluster` (bf16) | `B<=6 && V>=512K && k<=1024` | 1024 | 256 | 1 | 4096 | 4096 | 16 | 16 |
| `v3` (bf16) | `num_waves == 1 && k<=512` | 512 | 512 | 1 | 8192 | 4096 | 5 | 1 |
| `v3` (bf16) | `num_waves == 1 && k<=1024` | 1024 | 512 | 1 | 8192 | 4096 | 5 | 1 |
| `v3` (bf16) | `num_waves > 1 && k<=512` | 512 | 256 | 2 | 4096 | 4096 | 4 | 1 |
| `v3` (bf16) | `num_waves > 1 && k<=1024` | 1024 | 256 | 2 | 4096 | 4096 | 3 | 1 |
| `v3` (bf16) | `k in (1024, 4096]`（覆盖档） | 4096 | 512 | 1 | 8192 | 4096 | 3 | 1 |
| `v3_fp32` (fp32) | `k<=128` (`sorted_value` 或默认) | 256 | 256 | 2 | 4096 | 768 | 4 | 1 |
| `v3_fp32` (fp32) | `k<=128 && sorted_index` | 256 | 256 | 2 | 4096 | 4096 | 2 | 1 |
| `v3_fp32` (fp32) | `k in (128, 512]` | 512 | 512 | 1 | 8192 | 4096 | 3 | 1 |
| `v3_fp32` (fp32) | `k in (512, 1024]` | 1024 | 512 | 1 | 8192 | 4096 | 3 | 1 |
| `v3_fp32` (fp32) | `k in (1024, 4096]`（覆盖档） | 4096 | 256 | 1 | 4096 | 4096 | 3 | 1 |

> **重要平台与编译说明 `[A]`**：`setup.py#L129-L137` 中 `sm_80` 与 `sm_90a` 编译目标目前处于注释状态，默认仅编译 `compute_100a/sm_100a` 与 `compute_103a/sm_103a`（要求 NVCC 12.9+）。这反映 DeepSelect v1.1.0 面向 Blackwell 世代与昇腾 3510 NPU（`ASCEND_NPU_ARCH` 默认 `dav-3510`）深度定制。

### 10.3 Mega-\* 与其他融合算子开源定位与状态矩阵

| 算子名称 | 模型调用点 (`DeepInfer`) | CUDA 实现仓库 / 文件 | Ascend 实现仓库 / 文件 | 开源状态与说明 |
| :--- | :--- | :--- | :--- | :--- |
| **`Mega-mHC`** | `v4_modules/hc.py#L220-L280` (`deep_gemm.mega_mhc`) | `DeepGEMM`: [`sm100_mega_mhc_inference.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh) (666 行) | `DeepGEMM-Ascend`: [`mega_mhc.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_mhc.hpp) (792 行) | **`[A]` 已开源**（双平台），6-WG 持久化拓扑融合 Post+Pre+RMSNorm(+FP8 Cast) |
| **`Mega-Gate`** | `v4_modules/mlp.py#L402` (`deep_gemm.bf16_mega_gate`) | `DeepGEMM`: [`sm100_bf16_mega_gate.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_gate.cuh) (447 行) | `DeepGEMM-Ascend`: [`mega_gate.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_gate.hpp) (433 行) | **`[A]` 已开源**（双平台），融合 Router GEMM + 偏置 + 分组 Top-K + EPLB 物理映射 |
| **`Mega-MoE`** | `v4_modules/mlp.py#L262, L528-L563` (`fp8_fp4_mega_moe` / `bf16_mega_moe`) | `DeepGEMM`: [`sm100_fp8_fp4_mega_moe_inference.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh) (1629 行) + `sm100_bf16_mega_moe_inference.cuh` (1409 行) | `DeepGEMM-Ascend`: [`mega_moe.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_moe.hpp) (1301 行) | **`[A]` 已开源**（双平台），单核融合 EP Dispatch + L1/L2 专家与共享专家 GEMM + Combine (`SymBuffer`) |
| **`v41f_wv_o_proj`** | `v4_modules/attn.py#L215-L216`, `v41f_projections.py#L35-L105` | `DeepGEMM`: [`experimental/sm100_v41f_wv_o_proj.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/experimental/sm100_v41f_wv_o_proj.cuh) (351 行) | `DeepGEMM-Ascend`: [`experimental/v41f_wv_o_proj.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/experimental/v41f_wv_o_proj.hpp) | **`[A]` 已开源 实验接口**（`deep_gemm.experimental`，仅 Decode 且硬编码 V4.1-Flash 形状 `(8, 4096, 1024, 5120)` 及 SM100 偶数 SM / Ascend 32 AI Core） |
| **`v41f_qkv_lora`** | `v41f_projections.py#L53-L86, L108-L120` | `DeepGEMM`: [`experimental/sm100_v41f_qkv_lora.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/experimental/sm100_v41f_qkv_lora.cuh) (585 行) | `DeepGEMM-Ascend`: [`experimental/v41f_qkv_lora.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/experimental/v41f_qkv_lora.hpp) | **`[A]` 已开源 实验接口**（硬编码 `H=5120, q_lora=1280, heads=64, qk=512, rope=64`，融合 QKV/Q_B/Norm/RoPE/KV 写入） |
| **`kv_quant` / `quant`** | `tilelang_ops/{cuda,asc}/fused_transform.py`, `store_kv_cache.py` | `DeepInfer`: [`tilelang_ops/cuda/quant.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/quant.py) (9 行，`ue8m0_exp_scale`) | `DeepInfer`: [`tilelang_ops/asc/kv_quant.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/kv_quant.py) (272 行，寄存器级查表倒数与 FP4/FP8 打包宏) | **`[A]` 已开源**（注意：`kv_quant.py` 仅在 `asc/` 目录，CUDA 侧量化逻辑内联于 `cuda/quant.py`、`fused_transform.py` 与 `store_kv_cache.py`） |
| **`fused_sample`** | `sampler_utils.py#L84, L185`, `dflash.py#L334` | `DeepInfer`: [`tilelang_ops/cuda/fused_sample.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py) (540 行) | `DeepInfer`: [`tilelang_ops/asc/fused_sample.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/fused_sample.py) | **`[A]` 已开源**（TileLang JIT 编写，融合温度缩放/Top-P/Top-K/Log-Softmax/定点数 CDF/拒绝采样） |
| **`begin` / `hint` 参数** | `deep_select/interface.py#L38, L42, L96-L97` | 未实现（断言必须为 `None`） | 未实现 | **`[A]` 仅保留接口签名** |
| **SM80/SM90 `DeepSelect`** | `DeepSelect/setup.py#L130-L132` | 预编译 target 被注释 | — | **`[A]` 默认不编译** |

### 10.4 一手源码永久链接

1. DeepSelect [`README.md`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/README.md)
2. DeepSelect [`docs/DeepSelect-deep-dive.zh.md`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/docs/DeepSelect-deep-dive.zh.md)
3. DeepSelect [`deep_select/interface.py`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/deep_select/interface.py)
4. DeepSelect [`csrc/api.cpp`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/api.cpp)
5. DeepSelect [`csrc/cuda_kernels/common_parts.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh)
6. DeepSelect [`csrc/cuda_kernels/v3/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3/topk_select.cuh)
7. DeepSelect [`csrc/cuda_kernels/v3_cluster/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh)
8. DeepSelect [`csrc/cuda_kernels/v3_fp32/topk_select.cuh`](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_fp32/topk_select.cuh)
9. DeepInfer [`index_attn.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/index_attn.py)
10. DeepInfer [`sampler_utils.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/sampler_utils.py)
11. DeepInfer [`dflash.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py)
12. DeepInfer [`v41f_projections.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/v41f_projections.py)
13. DeepInfer [`hc.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/hc.py)
14. DeepInfer [`mlp.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/mlp.py)
15. DeepGEMM [`sm100_mega_mhc_inference.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mega_mhc_inference.cuh)
16. DeepGEMM [`sm100_bf16_mega_gate.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_gate.cuh)
17. DeepGEMM [`sm100_fp8_fp4_mega_moe_inference.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh)
18. DeepGEMM [`experimental/sm100_v41f_wv_o_proj.cuh`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/experimental/sm100_v41f_wv_o_proj.cuh)
19. DeepGEMM-Ascend [`mega_mhc.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_mhc.hpp)

### 10.5 跨章索引

- 第 1 章：[DeepSeek 模型架构](./01_DeepSeek模型架构.md) — 整网拓扑与 V4.1-Flash 核心超参。
- 第 2 章：[CED 与 Attention](./02_CED与Attention.md) — DSA / CSA2 Lightning Indexer 与候选块粗细两级筛选语义。
- 第 3 章：[MoE 与专家路由](./03_MoE与专家路由.md) — `Mega-Gate` 与 `Mega-MoE` 路由数学与 EPLB 负载均衡。
- [第 04B 章 mHC](./04B_mHC与Mega-mHC.md) — `Mega-mHC` Sinkhorn-Knopp 双随机约束与残差混合原理。
- [第 05B 章 DSpark 运行时](./05B_DSpark运行时与调度.md) — `dflash.py` 草稿采样对 `DeepSelect` 与 `fused_sample` 的调用。

- [第 11 章 DeepInfer](./11_DeepInfer推理引擎.md) 接着看执行器如何安排这些调用。


**把下标交给下一层。** [第 10B 章](./10B_Decoder层的完整执行.md)把同一行从 L20 追到 L24、L25。换一个页长后，逻辑位置 69 对应的物理槽也会变。
