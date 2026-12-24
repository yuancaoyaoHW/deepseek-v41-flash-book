/* Responsive reading views. The Markdown contains the original Mermaid graphs;
 * complex kernel drawings remain available in the full-screen viewer. */
(() => {
  "use strict";
  const api = window.DEEPSEEK_ARCH_DIAGRAMS;
  const ink = "var(--guide-ink)", muted = "var(--text-muted)";
  const blue = "var(--guide-blue)", teal = "var(--guide-teal)", amber = "var(--guide-amber)";
  const rule = "var(--border-soft)", wire = "var(--guide-wire)";
  const colors = [blue, teal, amber, "var(--ev-c)", wire];
  const escape = str => String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
  const text = (x, y, str, color = ink, size = 14, weight = 450, anchor = "start") =>
    `<text x="${x}" y="${y}" fill="${color}" text-anchor="${anchor}" font-size="${size}" font-weight="${weight}" style="font-family:var(--font-sans)">${escape(str)}</text>`;
  const line = (x, y, x2, y2, color = rule, sw = 1) =>
    `<path d="M${x} ${y} L${x2} ${y2}" stroke="${color}" stroke-width="${sw}"/>`;
  const dot = (x, y, color) => `<circle cx="${x}" cy="${y}" r="5" fill="${color}" stroke="var(--bg-panel)" stroke-width="2"/>`;
  const rect = (x, y, w, h, fill, r = 2) =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" rx="${r}"/>`;
  const at = (y, svg) => `<g transform="translate(0 ${y})">${svg}</g>`;

  // Measure with the reader's font stack. Keep identifiers and numbers intact
  // whenever they fit, and reserve a full line before moving the next row.
  const ctx = document.createElement("canvas").getContext("2d");
  const font = getComputedStyle(document.documentElement).getPropertyValue("--font-sans");
  function wrap(value, width, size, weight) {
    ctx.font = `${weight} ${size}px ${font}`;
    const lines = [];
    let part = "";
    for (const word of value.match(/(?:[a-zA-Z0-9_.+*/−%-]+|.)[。，、；：）]*/gu) || []) {
      if (ctx.measureText(part + word).width > width && part) {
        lines.push(part.trimEnd());
        part = "";
      }
      if (ctx.measureText(word).width > width) {
        for (const ch of word) {
          if (ctx.measureText(part + ch).width > width) { lines.push(part); part = ""; }
          part += ch;
        }
      } else if (part || word !== " ") part += word;
    }
    if (part) lines.push(part);
    return lines;
  }
  const paragraph = (x, y, lines, c, size = 14, weight = 450, anchor = "start") =>
    lines.map((s, i) => text(x, y + 21 * i, s, c, size, weight, anchor)).join("");

  // A single reading path. The same milestones change orientation, not scale.
  const path = (...stops) => w => {
    const cell = w / stops.length;
    let svg = "";
    if (cell >= 131) {
      let height = 0;
      svg += line(cell/2, 20, w-cell/2, 20, "var(--border)", 2);
      stops.forEach(([title, note], i) => {
        const x = cell * (i + .5), c = i === stops.length - 1 ? teal : blue;
        const a = wrap(title, cell - 16, 15, 650), b = wrap(note, cell - 16, 14, 450);
        svg += dot(x, 20, c) + paragraph(x, 51, a, c, 15, 650, "middle") +
          paragraph(x, 56 + a.length * 21, b, muted, 14, 450, "middle");
        height = Math.max(height, 53 + (a.length + b.length) * 21);
      });
      return [height, svg];
    }
    let y = 25, last = y;
    for (const [i, [title, note]] of stops.entries()) {
      const a = wrap(title, w-37, 15, 650), b = wrap(note, w-37, 14, 450);
      const c = i === stops.length - 1 ? teal : blue;
      last = y;
      svg += dot(11, y-5, c) + paragraph(31, y, a, c, 15, 650) +
        paragraph(31, y + a.length*21 + 3, b, muted);
      y += (a.length + b.length)*21 + 18;
    }
    return [y-22, line(11, 20, 11, last-5, "var(--border)", 2) + svg];
  };

  // Parallel routes or comparable records. Each row stays together on phones.
  const compare = (headers, rows) => w => {
    const compact = w < (headers.length === 4 ? 730 : 565);
    const first = Math.min(175, w * .24), col = (w-first)/(headers.length-1);
    const x = i => i === 0 ? 6 : first + (i-1)*col;
    let y = 0, svg = "";
    if (!compact) {
      headers.forEach((name, i) => { svg += text(x(i), 25, name, muted, 13, 550); });
      svg += line(0, 38, w, 38);
      y = 38;
    }
    for (const [r, cells] of rows.entries()) {
      if (r) svg += line(0, y, w, y);
      if (compact) {
        y += 13;
        const lead = wrap(cells[0], w-12, 15, 650);
        svg += paragraph(6, y+14, lead, blue, 15, 650);
        y += lead.length * 21 + 5;
        cells.slice(1).forEach((cell, i) => {
          const lines = wrap(cell, w-100, 14, 450);
          const heading = wrap(headers[i+1], 80, 13, 450);
          svg += paragraph(6, y+14, heading, muted, 13) + paragraph(94, y+14, lines, ink);
          y += 21*Math.max(heading.length, lines.length) + 4;
        });
        y += 9;
      } else {
        let count = 1;
        cells.forEach((cell, i) => {
          const lines = wrap(cell, (i === 0 ? first : col)-16, 14, i ? 450 : 650);
          svg += paragraph(x(i), y+26, lines, i ? ink : blue, 14, i ? 450 : 650);
          count = Math.max(count, lines.length);
        });
        y += count * 21 + 20;
      }
    }
    return [y+5, svg];
  };

  // Lengths are linear. Never enlarge a small field to fit a label.
  const strip = (name, fields, total = fields.reduce((n,f) => n+f[1], 0)) => w => {
    let svg = text(5, 23, name, ink, 15, 650) + rect(5, 38, w-10, 22, rule);
    let pos = 5, x = 5, y = 88;
    fields.forEach(([label, value, index = 0]) => {
      const color = colors[index], width = (w-10)*value/total;
      svg += rect(pos, 38, width, 22, color, 0);
      pos += width;
      if (!label) return;
      ctx.font = `450 14px ${font}`;
      const length = ctx.measureText(label).width + 16;
      if (x + length > w) { x = 5; y += 24; }
      svg += rect(x, y-10, 9, 9, color) + text(x+16, y, label);
      x += length + 22;
    });
    return [y+16, svg];
  };
  const stack = (...parts) => w => {
    let y = 0, body = "";
    for (const draw of parts) {
      const [h, svg] = draw(w);
      if (y) body += line(0, y, w, y);
      body += at(y, svg);
      y += h;
    }
    return [y, body];
  };
  function figure(id, title, tabs) {
    api.registerGuide(id, {
      title, guided: true,
      layout: width => Math.max(300, Math.min(900, Math.floor(width))),
      tabs: tabs.map(([label, takeaway, graphic, key], i) => ({
        label, id: key || "v" + i, takeaway,
        draw(w) {
          const [h, svg] = graphic(w);
          return `<svg xmlns="http://www.w3.org/2000/svg" class="arch-svg reading-figure" role="img" viewBox="0 0 ${w} ${h}" aria-label="${escape(title + " · " + label + "。" + takeaway)}">
            ${rect(0,0,w,h,"var(--bg-panel)")}${svg}</svg>`;
        }
      }))
    });
  }
  const single = (id, title, note, draw) => figure(id, title, [["概览", note, draw]]);

  // The original detailed SVG for each of these tabs is available in the viewer.
  figure("ch03-moe-arch", "图 3 · 一个 token 怎样选专家、算权重", [
    ["路由与权重", "偏置只影响入选名单。计算权重时，用这 6 个索引回查原始分数。", stack(
      path(["Gate", "BF16 权重，FP32 输出"], ["原始分数", "sᵢ = √softplus(zᵢ)"], ["选 6 个专家", "按 sᵢ + bias 排名"], ["计算权重", "归一化原始分数后乘 1.5"]),
      compare(["计算路径", "权重与位置", "结果如何汇合"], [
        ["路由专家", "384 选 6，权重为 MXFP4。EPLB 定位副本。", "分发激活，SwiGLU 后乘路由权重，再经第二次投影和合并。"],
        ["共享专家", "每个 token 都经过本卡的 1 个 FP8 专家。", "共享分支可与 Combine 并行，结果相加后写回残差流。"]
      ])), "flow"],
    ["Prefill 与 Decode", "负载变化会改变瓶颈。图中每专家的 token 数来自本章的 EP64 解码示例。", compare(["阶段", "主要工作", "并行工作"], [
      ["大批量 Prefill", "每个专家处理多行，矩阵乘法更容易占满计算单元。", "两个微批交错推进，用计算覆盖另一个微批的通信。"],
      ["EP64 Decode", "每卡 64 个查询，384 选 6，每逻辑专家平均 64 行。", "共享专家留在本卡，在路由结果返回时并行计算。"]
    ]), "ep"]
  ]);
  figure("ch04-mhc-singlepass", "图 9 · mHC 怎样减少显存读写", [
    ["读写量", "按每个 token 的主干数据量计算，d 为 5,120 个 BF16 元素。读写量减半不代表耗时减半。", stack(
      strip("传统 mHC　·　20d，200 KiB", [["Post　9d",9],["系数　4d",4,2],["Pre　5d",5,3],["归一化　2d",2,4]]),
      strip("两趟融合　·　14d，140 KiB", [["读入　5d",5],["写流　4d",4,2],["重读　4d",4,3],["输出　d",1,1]],20),
      strip("Single-Pass　·　10d，100 KiB", [["读取　5d",5],["写回　5d",5,1]],20)
    ), "both"],
    ["传统路径", "混合系数依赖当前残差，Post 写完后还得回读。", path(
      ["Post", "写回当前残差 Xₗ"], ["计算系数", "重读 Xₗ 并执行 Sinkhorn"], ["Pre", "再读 Xₗ，按 Aₗ 混合"], ["RMSNorm", "得到子层输入"]
    ), "v4"],
    ["单次遍历", "完整主干的 80 个入口逐个判断。L0、L1、L14 的注意力入口单独处理，同层 FFN 仍可融合。", path(
      ["读一遍", "取上一子层残差与输出"], ["更新残差", "在片上得到 Xₗ"], ["使用已有系数", "用 Aₗ₋₁ 混合，同时为下一步积累统计量"], ["写一遍", "写回 Xₗ 和子层输入"]
    ), "sp"]
  ]);

  const tmem = (fields, range) => stack(
    strip("Blackwell TMEM　·　512 列", [["O　256 列",256,1],["Q　128 列",128], ...fields]),
    compare(["片上数据", "占用区间", "用在哪里"], [
      ["输出 O", "[0, 256)", "累加各块的加权和，保留到最后。"],
      ["查询 Q", "[256, 384)", "同一份查询反复与不同块的 K 相乘。"],
      ["点积 P", range, "暂存当前块的点积，交给 Softmax。"]
    ]));
  figure("ch06-sm90-vs-sm100-tmem", "图 5a · 512 列张量内存怎样分配", [
    ["head64 Decode", "普通解码用独立的 TMEM 保存 O、Q 和 P。工程详图还比较了旧版 Hopper 的寄存器压力。", tmem([["间隔 16",16,4],["P　64 列",64,3],["空余 48",48,4]], "[400, 464)"), "dec"],
    ["融合 1-CTA", "每块 64 列，P₀ 和 P₁ 能交替读写。", tmem([["P₀　64 列",64,3],["P₁　64 列",64,2]], "[384, 448)、[448, 512)"), "f1"],
    ["融合 2-CTA", "每块 96 列，空余 32 列放不下第二块。覆盖前要等 bar_tP_empty。", tmem([["P₀　96 列",96,3],["空余 32",32,4]], "[384, 480)"), "f2"]
  ]);

  // Aligned columns represent dependency order only, not measured duration.
  function pipeline(focus) {
    const roles = [["w7","Warp 7","坐标"],["w5","Warp 5","搬运"],["wg2","WG2","还原"],["w4","Warp 4","点积"],["wg0","WG0","权重"],["w4","Warp 4","累加"]];
    return w => {
      const left = w < 490 ? 104 : 150, step = (w-left)/8;
      let s = text(4, 24, "执行角色", muted, 13) + text(left, 24, "依赖顺序 →", muted, 13);
      roles.forEach(([key, worker, job], i) => {
        const y = 37 + i*35, active = focus === "all" || key === focus;
        s += text(4,y+18,worker,active ? ink : muted,14,550) + text(left-12,y+18,job,muted,13,450,"end");
        for (let k = 0; k < 3; k++) {
          const x = left + step*(i+k);
          s += rect(x,y,step-2,27,active ? ["var(--guide-blue-bg)","var(--guide-teal-bg)","var(--guide-amber-bg)"][k] : rule) +
            text(x+(step-2)/2,y+18,k ? "k+" + k : "k",active ? colors[k] : muted,step < 29 ? 12 : 13,550,"middle");
        }
      });
      return [253,s];
    };
  }
  figure("ch06-sm100-pipeline", "图 5b · 三块 KV 怎样交错执行", [
    ["全程","沿同一颜色追踪一块 KV，沿一列看不同块的并行工作。横轴表示依赖顺序，格宽不代表实测耗时。","all"],
    ["坐标","Warp 7 将物理槽号换算成 tma_coord，标记有效位置，通知搬运和 Softmax 线程。","w7"],
    ["搬运","Warp 5 用 tma_gather4 每次取四行。FP4 格式下共 4 × 288 = 1,152 B。","w5"],
    ["还原","WG2 解码并乘缩放因子，把 BF16 向量写入双缓冲。","wg2"],
    ["矩阵乘法","Warp 4 先算 QKᵀ，等 WG0 算出权重 S 后再算 SV，累加到 O。","w4"],
    ["归一化","WG0 计算在线 Softmax、按需缩放输出并写回。Split-KV 可借助 PDL 让 Combine 核提前准备。","wg0"]
  ].map(([label,note,key]) => [label,note,pipeline(key),key]));

  // A fork and join is different from a chain of sequential tasks. On small
  // screens keep the two endpoints and connect each branch to a common spine.
  const fork = (source, branches, target) => w => {
    if (w >= 600) {
      const step = w / branches.length, mid = w/2;
      let svg = text(mid,24,source,blue,15,650,"middle"), bottom = 0;
      branches.forEach(([name,note],i) => {
        const x = (i+.5)*step;
        const a = wrap(name,step-24,15,600), b = wrap(note,step-24,14,450);
        svg += line(mid,34,mid,44,wire) + line(mid,44,x,44,wire) + line(x,44,x,55,wire) + dot(x,55,blue) +
          paragraph(x,79,a,ink,15,600,"middle") + paragraph(x,83+21*a.length,b,muted,14,450,"middle");
        bottom = Math.max(bottom,80+21*(a.length+b.length));
      });
      branches.forEach((_,i) => {
        const x = (i+.5)*step;
        svg += line(x,bottom,x,bottom+11,wire) + line(x,bottom+11,mid,bottom+11,wire) + dot(x,bottom,teal);
      });
      svg += line(mid,bottom+11,mid,bottom+21,wire) + text(mid,bottom+42,target,teal,15,650,"middle");
      return [bottom+60,svg];
    }
    const pad = 10;
    const mid = w/2;
    const title = wrap(source,w-20,15,650), end = wrap(target,w-20,15,650);
    const top = 21*title.length + 21;
    let y = top+10, svg = paragraph(mid,23,title,blue,15,650,"middle");
    let first, last;
    for (const [name,note] of branches) {
      const a = wrap(name,w-2*pad-52,15,600), b = wrap(note,w-2*pad-52,14,450);
      const height = (a.length+b.length)*21+18, cy=y+height/2;
      first ??= cy;
      last = cy;
      svg += line(pad,cy,pad+14,cy,wire) + line(w-pad-14,cy,w-pad,cy,wire) +
        dot(pad+14,cy,blue) + dot(w-pad-14,cy,teal) +
        paragraph(mid,y+22,a,ink,15,600,"middle") + paragraph(mid,y+22+a.length*21,b,muted,14,450,"middle");
      y += height;
    }
    const finish = y+10;
    svg += `<path d="M${mid} ${top-6}v6H${pad+10}q-10 0 -10 10V${last} M${w-pad} ${first}V${finish-10}q0 10 -10 10H${mid}v7" fill="none" stroke="${wire}" stroke-width="1.4"/>` +
      dot(mid, top-6, blue) + dot(mid, finish+7, teal) + paragraph(mid,finish+30,end,teal,15,650,"middle");
    return [finish+25+21*end.length,svg];
  };

  // Model overview and request tracing
  const backbone = strip("40 层主干", [["L0–1　SWA",2,4],["L2–19　CSA2",18],["L20–39　解码器",20,1]]);
  single("overview-model", "图 1 · 从图文输入到下一个 token",
    "L20 同时承担全局 KV 写入和解码器查询。DSpark 的草稿由主模型验证后才能提交。", stack(
      backbone,
      path(["输入", "文本嵌入与视觉投影合入 5,120 维"], ["编码", "展开 4 路残差，L1、L14 读 Engram"],
        ["交界", "全局 KV 平均 890 B/tok"], ["解码", "共享全局历史，各层保留局部窗口"], ["输出", "归一化与 LM Head"])
    ));
  figure("decoder-owners","一份数据，三种选址职责",[
    ["全局数据","L20 的两份缓存寿命长于本轮查询。窗口由各层自己维护。",fork(
      "L20 · 归一化后、位置旋转前",[
        ["主记录 · 288 B","旋转、量化，供后段主注意力读取"],
        ["索引键 · 68 B","独立投影和旋转，供选择层打分"]
      ],"两份记录分开存放，共用来源")],
    ["位置传递","横向比较三个决策。新选择只替换组内下标，候选块不会随它缩小。",compare(
      ["层","读取","交给后面"],
      [["L20 · Full","全域索引 K","本组的 512 个位置，另有 2,048 个候选块"],
       ["L24 · Reindex","L20 的块号与索引 K","自己重选的 512 个位置，供 L24–L27"],
       ["L25 · Reuse","沿用 L24 的位置","用自己的 Q 和窗口得到新的注意力输出"]])],
    ["整段 20 层","每层都要执行主注意力与前馈。下标每四层更新一次。",stack(
      path(["L20–23","全域选一次"],["L24–27","池内重选"],["L28–31","池内重选"],["L32–35","池内重选"],["L36–39","池内重选"]),
      strip("索引器的工作分布",[["全域 1",1],["重选 4",4,1],["沿用 15",15,2]]))]
  ]);
  figure("decoder-path","一次前向的两次残差交接",[
    ["层入口","前一层专家的结果在这里合回。全局分支按层号选择数据来源。",stack(
      path(["上一层","单路结果与延迟状态"],["mHC","合回旧流，读出当前输入"],["归一化","按投影所需精度供数"]),
      fork("本层输入",[["当前行","Q 和局部窗口"],["全局分支","写数据、选位置或沿用位置"]],"两路 KV 共用一次注意力归一化"))],
    ["层出口","L25 的专家输出通常在 L26 的注意力入口完成残差合并。",stack(
      path(["注意力结果","每行 64 × 512"],["分组 Wv","每行 8 × 1,024"],["输出投影","恢复 5,120 维"]),
      path(["FFN 入口","mHC 合并、读出和归一化"],["专家","384 选 6 加共享分支"],["交还","单路结果和下一组延迟数据"]))]
  ]);
  figure("decoder-ep","在派发前确定走哪条专家路径",[
    ["域内融合","还要满足平台和精度条件。调用次数减少，内部仍有数据交换与同步。",path(
      ["Gate","选择逻辑专家和副本"],["对称缓冲","核对数据和缩放指针"],["Mega-MoE","融合分发、计算和合并"],["输出","按原行号返回"])],
    ["分离路径","共享分支与合并的重叠量要用事件判断。",stack(
      path(["Dispatch","发送激活与权重"],["等输入","取句柄和段边界"],["分组计算","上投影、激活、下投影"]),
      path(["准备合并","捕获事件"],["共享专家","限制计算资源"],["Combine","带上句柄与共享结果"],["等输出","交给下层"]))]
  ]);
  single("overview-kernels", "从模型模块查到算子与硬件",
    "按模块核对计算与硬件。第 06–10 章分别展开这些仓库的实现。", compare(["模块","计算与接口","算子仓库","硬件单元"],[
      ["CSA2","反量化与注意力 · flash_mla_*","FlashMLA","tcgen05、TMEM"],
      ["Dense / MoE","低精度矩阵乘 · fp8_fp4_gemm、mega_moe","DeepGEMM、DeepJIT","tcgen05、TMEM"],
      ["Wide-EP / Engram","跨卡通信 · dispatch、combine、engram_fetch","DeepEP V2.6","NVLink、RDMA"],
      ["索引与采样","直方图 Top-K · topk_select","DeepSelect","SMEM、mbarrier"],
      ["量化与门控","UE8M0、Sinkhorn · tilelang_ops","TileKernels","SMEM、mbarrier"]
    ]));
  figure("overview-request", "请求从进入引擎到返回结果", [
    ["读入","命中前缀的全局 KV 可以按层换入，窗口状态单独恢复。",path(
      ["接入","LLM.generate()"],["查前缀","确认可复用长度"],["Prefill","编码新增的输入"],["收尾","重放末尾窗口，写回新增全局 KV"])],
    ["逐步生成","还有位置要生成时，用已提交结果继续下一轮。",path(
      ["DSpark","最多 5 个草稿位置"],["验证","主干 40 层"],["采样","Top-K 与接受判定"],["返回","RequestOutput"])]
  ]);
  figure("overview-causes", "从系统约束追到算子", [
    ["成本与首字延迟","同一套前缀存储支持不同查询策略。C1、C2、C4 对应下文的因果链。",compare(["约束","模型选择","引擎与存储","底层执行"],[
      ["72 小时复用","C1 · CED 20+20，FP4 全局 KV","3FS 4+2，按需取回","FlashMLA · PRMT、SW128、TMEM"],
      ["1M 上下文","C2 / C4 · SWA 重放，2,048 × 8 候选池","前缀恢复与查询截断","DeepSelect 按行宽选内核"]])],
    ["并发与一致性","同一部署约束可引出多条实现路径。",compare(["约束","设计","调度或通信","算子"],[
      ["记忆容量","C3 / C5 · Engram 与单次遍历 mHC","EPD 分离，Wide-EP64 与 DP","DeepEP · engram_fetch"],
      ["低 TBT","C6 / C7 · 384 个路由专家，3 层 DSpark","C8 · ZOS 异步调度与 CUDA Graph","DeepGEMM · tcgen05"],
      ["训推复现","C9 · 固定批次不变性条件","复现时关闭变长调度","DeepGEMM · Mega-MoE / mHC"],
      ["异构部署","跨域通信","C6 / C10 · EPD 与专家并行","DeepEP · GIN 与 GDAKI"]])]
  ]);
  figure("overview-trace", "128K 请求的 16 个阶段", [
    ["S1–S8 · Prefill","120K 命中，新增 8K。生成首个 token 后，移交全局 KV 和完整活动状态。",stack(
      fork("S1　查前缀，安排两路工作", [["S2　恢复历史","全局 KV 经主机换入，窗口从内存取回"],["S3–S4　准备新增输入","图片占 1,024 个位置，预取 Engram"]],"S5　编码新增 8,192 个位置"),
      path(["S6 · L20","写 KV，截到末尾 140 个查询"],["S7 · 解码器","重放局部窗口"],["S8 · 采样","首个 token 与异步写回"]))],
    ["S9–S16 · Decode","EP64，示例批量为 64。S16 回填接受长度后，下一步回到 S9。",stack(
      path(["S9 · ZOS","按序列重映射"],["S10 · 草稿","上轮的 DSpark 结果"],["S11 · 调度","变长时分配预算"],["S12 · 索引","DeepSelect Top-512"]),
      path(["S13 · 注意力","FP8 窗口与 FP4 历史"],["S14 · 专家","跨域分发与分组矩阵乘"],["S15 · mHC","单次遍历"],["S16 · 提交","并行验证，延迟释放"]))]
  ]);
  figure("architecture-ced", "主干的 40 层如何分工", [
    ["输入与编码","文本 ID 也用于 N-gram 哈希。Engram 在 L1 和 L14 插入记忆。",stack(backbone,
      path(["嵌入","129,280 × 5,120"],["合并","按位置放入图像特征"],["扩展","4 路残差流"],["L0–L19","前两层纯 SWA，之后按 2 压缩"]))],
    ["全局历史与输出","候选池最多 2,048 块，每块 8 个位置。后续重选只在池内进行。",path(
      ["H₂₀","编码器输出"],["L20","产生全局 KV 和索引键"],["L21–L23","沿用位置"],["L24–L39","4 组重选与复用"],["输出头","折叠残差，归一化，投影到词表"])]
  ]);
  figure("architecture-branches", "视觉输入和草稿头接在主干的哪里", [
    ["视觉分支","视觉特征投影到与文本嵌入相同的维度，再按位置合入输入。",path(
      ["RGB","切成 14 × 14 的 patch"],["ViT","32 层，隐藏维 1,024"],["重排","3 × 3 Pixel-Unshuffle"],["MLP","两层投影到 5,120 维"])],
    ["DSpark","L40–L42 是独立的草稿层。5 个草稿位置还需要目标模型验证。",path(
      ["L37–L39","取注意力输入"],["main_proj","15,360 → 5,120"],["草稿层","3 层 SWA 和 Top-3 MoE"],["双头输出","Markov 与置信度"])]
  ]);
  figure("dspark-cycle", "DSpark 怎样起草、验证与继续生成", [
    ["准备草稿","主模型在前向中提取特征，草稿层共享 LM Head。",path(
      ["已验证前缀","经过 L0–L36"],["最后三层","拼接注意力输入"],["main_proj","3 × 5,120 → 5,120"],["草稿缓存","写入三层 SWA KV"])],
    ["调度与验证","接受的草稿加一个新 token 构成本次提交。用新锚点开始下一轮。",path(
      ["五个位置","1 个锚点和 4 个噪声输入"],["预测","并行起草，Markov 逐步修正"],["调度","CPU 选总长，GPU 按排名分配"],["验证","打包变长前向，拒绝采样"])]
  ]);

  // Kernels and compiler passes
  single("gemm-warp", "矩阵数据和缩放因子在哪里会合", "MMA 消费完一块后才能复用对应槽位。部分和留在 TMEM，Warp 4–7 负责写回。",
    fork("Warp 0　用 TMA 搬入 A、B 和缩放因子", [
      ["低精度矩阵","A、B 暂存在 SMEM"],
      ["两份 scale","Warp 2 等重排数据，Warp 1 用 UTCCP 送入 TMEM"]
    ],"Warp 1　发射块缩放 MMA"));
  single("ep-forward", "一行激活跨机要发几份", "目的机器 B 和 C 各收到一份。B6 同时承载两个目标专家，在本地再展开成两行。",
    compare(["来源 A0","接力位置","最终接收卡"],[
      ["留在本机","直接分发","A1、A3"],
      ["跨机到 B","B0 接收一份","B2 到专家 60，B6 到专家 84 和 85"],
      ["跨机到 C","C0 接收一份","C4 到专家 120"]
    ]));
  figure("ep-transport", "同一行数据的三种传输路径", [
    ["Hybrid","跨节点先去重，到达目标节点后再按 GPU 分发。",path(
      ["Notify","按 rank 和专家计数"],["Scale-out","每节点发一份"],["RDMA","经 IB 或 RoCE"],["Forward","在 NVLink 域内去重"],["收尾","复制或归约"])],
    ["Direct","直接按目标卡去重，Notify 直接写对端计数器。",fork("Dispatch / Combine",[
      ["同一节点","NVLink P2P"],["跨节点","单跳 RDMA"]],"目标卡")],
    ["Engram","远端存储分片不需要 SM 参与。每层使用之前，等待当前层的取数完成。",fork("发起单边读取",[
      ["权重","Issue Warps 聚合 gin.get，提交 flush_async"],["缩放因子","SF Warps 通过 NVLink 读取"]],"层入口的 Hook 执行 gin.wait")]
  ]);
  figure("tilelang-lower", "一段 TileLang 程序如何生成设备代码", [
    ["公共入口","前端完成语义检查后，按 target 选择降低管线。",path(
      ["DSL","@T.prim_func"],["语义检查","PreLowerSemanticCheck"],["后端上下文","按 target 分派"],["代码生成","拆分 host_mod 和 device_mod"])],
    ["CUDA","cuda/pipeline.py 组织各轮变换，最终可输出 CUDA C++ 或 CuTeDSL。",path(
      ["合法化","绑定 target"],["专职化","拆分 Warp 职责"],["软件流水","PipelinePlanning"],["布局与内存","降低 Tile Op，处理 TMEM 和 mbarrier"],["主机与设备","展平向量化，插入同步和 fence"])],
    ["Ascend / PTO","ascend/pipeline.py 负责目标相关的布局与调度，生成 AscendC 或 PTO。",path(
      ["启动方式","一维 core 网格"],["布局推理","分形存储与 Nd2Nz"],["可选调度","分核、多缓冲与同步"],["指令降低","Vector / Tile 与 UB 合并"])]
  ]);
  single("tilelang-warps", "96 个线程在同步之后怎样分工", "Warp 0 写入 mixes_shared 后，组间同步让 Warp 1–2 读到系数。PDL 同步与触发均可选。",
    stack(path(["Warp 0","读平方和与乘积"],["RMSNorm","计算 mixes"],["共享内存","写 mixes_shared"],["同步","发布系数"]),
      compare(["并行分支","主要工作","写回"],[
        ["Warp 0","先写 post_mix，再做 Sinkhorn-Knopp 归一化。","comb_mix"],
        ["Warp 1–2","按隐藏维分块，双缓冲读取 residual，转为 FP32 后加权累加。","layer_input"]
      ])));
  single("tilelang-libraries", "公共算子和引擎私有算子怎样分派", "训练与验证框架也可调用 TileKernels。tilelang_ops 是 DeepInfer 的私有入口。",
    compare(["算子库","分派入口","CUDA","Ascend"],[
      ["TileKernels","*_kernel.py 调用 config.py 判断平台","*_cuda.py · SM90 / SM100","*_asc.py · Ascend 950"],
      ["DeepInfer","tilelang_ops/ops.py 按平台加载","cuda/ · 34 个文件","asc/ · 33 个文件"]
    ]));
  single("select-branches", "DeepSelect 怎样选择 Top-K 内核", "索引注意力使用 BF16。采样和草稿采样使用 FP32。入口检查形状、步长和对齐。",
    compare(["平台或精度","选择条件","执行方式"],[
      ["BF16 · Cluster","batch ≤ 6，行宽 ≥ 524,288，topk ≤ 1,024","v3_cluster，16 个 CTA 协作"],
      ["其他 BF16","未满足 Cluster 条件","v3，按 wave 数和 topk 选配置"],
      ["FP32","按 topk 分档","v3_fp32"],
      ["Ascend","vocab < 2M","AscendC SIMD"]
    ]));
  single("select-cluster", "16 个 CTA 怎样分扫一条长序列", "CTA 0 还会处理最多 4,096 个尾部元素。先交付值，Leader 就可以提前寻找阈值。",stack(
    strip("BF16 长行　·　每个 CTA 负责一片",Array.from({length:16},(_,i)=>[i===0?"CTA 0 · Leader":i===1?"CTA 1–15":"",1,i===0?1:0])),
    path(["同步","cluster_barrier"],["先写值","st.async"],["CTA 0 建直方图","求 pivot，接收值与索引对"],["输出","筛选 Top-K"])));
  figure("select-stack", "从模型模块定位到硬件单元", [
    ["注意力与 MoE","同一个模型模块往往需要多个仓库协作。",compare(["模块","数学运算","接口与仓库","硬件"],[
      ["Attention","QKV、MQA 打分、稀疏注意力与输出投影","v41f_qkv_lora、mqa_logits、flash_mla_*、topk。DeepGEMM、FlashMLA、DeepSelect","Tensor Core、TMEM、TMA、HBM"],
      ["MoE","路由、Top-K、分发、FFN 与合并","bf16_mega_gate、fp8_fp4_mega_moe。DeepGEMM、DeepEP、TileKernels","Tensor Core、TMEM、NVLink、RDMA"]
    ])],
    ["残差与输出","沿计算、接口和硬件三个维度核对实现。",compare(["模块","数学运算","接口与仓库","硬件"],[
      ["mHC / Engram","Sinkhorn、RMSNorm、哈希查表与门控","mega_mhc、tile_kernels.engram。DeepGEMM、DeepEP、TileKernels","Tensor Core、CUDA Core、RDMA、HBM"],
      ["LM Head / DSpark","Top-K、温度、Top-P 与拒绝采样","topk、fused_sample。DeepSelect 与 DeepInfer 的 tilelang_ops","CUDA Core、SMEM、HBM"]
    ])]
  ]);

  // Inference, communication and reading routes
  single("engine-stages", "异步引擎的首轮、稳态与收尾", "下一轮前向可以先发射，交给调用方的仍然是已提交的结果。最后一轮需要主动排空。",
    compare(["阶段","入口与引擎","Worker"],[
      ["首轮","add_request(A)，调用 step()","发射 Prefill，暂存本轮状态"],
      ["稳态","再次调用 step()，调度前向 N","前向发射后处理 N−1，再发射采样 N"],
      ["收尾","flush_inflight_reqs()","处理最后的在途状态，经引擎返回剩余结果"]
    ]));
  single("mask-reuse", "下一轮什么时候可以覆盖掩码", "只有设备完成读取，CPU 才能重置行标记并写下一轮掩码。",stack(
    path(["主机","写本轮合法词掩码"],["采样图","发射目标采样"],["同一条流","在图外记录 replay_done"]),
    compare(["检查事件","下一步"],[["已完成","直接复用缓冲区。"],["尚未完成","等待读取结束，再复用缓冲区。"]])));
  single("cache-sources", "Prefill 如何取回前缀状态", "Prefill 把全局 KV 和完整活动状态交给 Decode。新增全局 KV 异步写回 3FS，短期快照保存在主机内存。",fork(
    "入口 CHECK　读取元数据，按命中长度路由",[
      ["全局 KV","3FS 异步读到共享内存，网卡经 PCIe 按层换入"],
      ["滑窗状态","只在窗口命中时从主机 DRAM 取回"]
    ],"Prefill 恢复所需状态"));
  single("gpu-overlap", "同一步里，哪些工作可以重叠", "第 1 层消费预取结果。前向和 CPU 准备都完成后，设备才能采样、验证和起草下一轮。",fork(
    "提交本轮前向",[
      ["GPU 前向","先算第 0 层，第 1 层等词表就绪，再继续跨卡计算"],
      ["词表预取","与第 0 层并行发起，数据交给第 1 层"],
      ["CPU 后处理","处理上一轮输出，准备采样并提交"]
    ],"设备执行采样"));
  single("gpu-barriers", "一块 KV 经过哪些同步点", "Warp 4 最后执行 SV，sv_done 归还槽位，供 WG2 继续还原下一块。",path(
    ["Warp 7","生成离散坐标"],["Warp 5","TMA 搬入，发出 raw_ready"],["WG2","还原 BF16，发出 dequant_ready"],["Warp 4","发射 QK，发出 qk_done"],["WG0","更新 Softmax，发出 so_ready"],["Warp 4","加权累加到 O"]));
  single("epd-handoff", "图像、文本和历史状态在哪里汇合", "Decode 均衡器选择目标卡。P 移交全局 KV 和活动状态，D 逐步返回输出。",fork(
    "请求入口", [
      ["E · 视觉编码","图像变为视觉嵌入"],
      ["文本","文本与前缀命中信息一起发送"],
      ["缓存目录","查询可复用前缀，确定历史位置与数据来源"]
    ],"P · 预填充　→　D · 解码　→　流式返回"));
  single("ep-domains", "一个 EP 组能否放在同一 NVLink 域", "判断范围是整个专家并行组。两条路径最后都要把结果交还源卡。",fork(
    "确定专家所在的物理域",[
      ["域内","SymmBuffer 共享数据，执行 Mega-MoE"],
      ["跨域","EPBuffer 分发，分组矩阵乘与激活，再由 DeepEP 合并"]
    ],"结果返回源卡"));
  single("history-evolution", "六种设计分别节省了什么", "先看每条记录多大，再看需要读几条、几层可以共享，以及哪些查询仍要计算。",path(
    ["GQA","多组 K 与 V"],["MLA","缓存联合潜变量"],["DSA","先打分再读取"],["CSA / HCA","压缩历史位置"],["CSA2","跨层共享 KV 和选择结果"],["CED","减少后半段查询"]));
  single("engine-loop", "从接入到提交，每步要留下什么证据", "提交后若还要继续生成，就回到调度。请求结束后归还页面与工作槽。",stack(
    path(["接入","输入和输出要求"],["匹配","可复用的历史"],["恢复","已经可读的状态"]),
    path(["调度","本轮推进的行数"],["设备","实际执行路径"],["提交","接受的 token 数"])));
  single("source-order", "沿一次请求查找源码", "把模型配置、实际执行和服务侧观察到的输出对应到同一条请求。",path(
    ["模型配置","需要哪些记录"],["引擎与存储","记录何时可用"],["算子与通信","执行了什么"],["采样窗口","时间花在哪里"],["服务统计","哪些输出按时到达"]));
  single("source-check", "怎样把源码判断写回实验卡", "版本、分支和测试条件一起记录，单独列出仍未覆盖的路径。",path(
    ["锁定提交","记录运行时版本"],["定位入口","核对调用条件"],["核对分支","形状与精度"],["最小对照","在对应版本执行"],["记录结果","注明未覆盖条件"]));
  single("appendix-roadmap", "六条路线各自要回答什么问题", "用同一份请求或轨迹做对照。交接时写明复现条件、证据位置和还没测的部分。",compare(
    ["方向","第一周的观察","第 30 天的验收"],[
      ["推理引擎与调度","请求在哪一步排队","解释首次错过的调度机会"],
      ["算子与编译器","一次读写搬了多少数据","区分单核加速和整步收益"],
      ["分布式通信","哪个 rank 最晚入场","判断等待来自通信内还是通信前"],
      ["存储系统","命中的分片是否可读","验证降级、修复与重新入组"],
      ["训练与后训练","梯度和动作分别属于哪一版","核对恢复后的下一次更新"],
      ["性能与数值验收","首个分歧在哪个位置","按业务分组判断能否扩流"]
    ]));

  // Compact views for the byte diagrams. Their exact, copyable grids stay
  // in the textbook. IDs come from the code fence, never from chapter order.
  const kvRecord = strip("单个 token 的平均用量", [["L2　178 B",178],["L8　178 B",178,1],["L14　178 B",178,3],["L20　356 B",356,2]]);
  const dispatch = strip("数据区　·　5,376 B", [["激活　5,120 B",5120],["缩放　160 B",160,1],["元数据与填充　96 B",96,2]]);
  const packet = compare(["字节区间","内容","大小"],[
    ["[0, 5120)","5,120 个 FP8 激活","5,120 B"],
    ["[5120, 5280)","UE8M0 缩放因子","160 B"],
    ["[5280, 5376)","索引、权重、来源与链表共 76 B，补齐 20 B","96 B"]
  ]);
  single("kv-total","全局 KV 与局部窗口分别占多少空间",
    "全局 KV 平均 890 B/tok。每层局部窗口的一条记录另占 528 B。布局明细保留各存储层的完整账本。",kvRecord);
  single("budget","三个同为 11.52 ms 的反例",
    "三项并行，最晚完成的决定等待时长。每个场景另有共同准备 2 ms 和交付 2.52 ms。单位为 ms，均为教学假设。",
    compare(["最晚就绪","本地权重","远端输入","主机准备"],[
      ["A · 权重","7","4","5"],["B · 远端","4","7","5"],["C · 主机","5","4","7"]
    ]));
  single("storage","128K 请求的三层存储", "示例复用 120K，新增 8K。路由专家按 EP 分片，不计冗余，窗口快照按请求计算。", compare(["位置","内容","示例用量"],[
    ["GPU HBM","MXFP4 路由专家","每卡 EP4 为 67.24 GiB，EP64 为 4.20 GiB"],
    ["主机 DRAM","Engram 主表与编码器窗口快照","主表合计 183.11 GiB，快照每请求约 1.35 MiB"],
    ["3FS","可复用的全局 KV","120K × 890 B，约 104.30 MiB"]
  ]));
  single("topology","主干与草稿层的分布","主干共 40 层，另有 3 层 DSpark。参数、缓存与设备驻留的拆分见布局明细。",
    strip("按层号从左向右排列",[["L0–19　编码",20],["L20–39　解码",20,1],["L40–42　草稿",3,2]]));
  single("index","Indexer K · 单条 68 B","一页先放完 P 条数据，再放 P 条缩放因子。页尾补齐到 32 B 边界。",
    strip("整页相对占比　·　不含页尾填充",[["E2M1 数据　64 × P B",64],["UE8M0 缩放　4 × P B",4,1]]));
  single("main","全局主缓存 · 单条 288 B","512 个通道按每组 16 个通道共享一个缩放因子。缩放区从偏移 256 B 开始。",
    strip("按字节偏移排列",[["NoPE　224 B",224],["RoPE　32 B",32,1],["NoPE 缩放　28 B",28,3],["RoPE 缩放　4 B",4,2]]));
  single("window","SWA 窗口 · 单条 528 B","每 32 个 FP8 值共享 1 B 缩放因子。连续两条记录共 1,056 B。",
    strip("按字节偏移排列",[["FP8 数据　512 B",512],["UE8M0 缩放　16 B",16,1]]));
  single("tokens","为什么每个 token 平均占 890 B","连续两个 token 产生 5 条记录，共 1,780 B。每条记录由 288 B 主缓存和 68 B 索引组成。",
    stack(kvRecord,strip("按缓存类型拆分",[["主缓存　720 B",720],["索引　170 B",170,1]])));
  single("mxfp4","一个 MXFP4 量化块","平均每个权重占 17 ÷ 32 B，即 4.25 bit。图中展示逻辑用量。",
    strip("连续 32 个权重",[["32 个 E2M1 值　16 B",16],["UE8M0 缩放　1 B",1,1]]));
  single("interleave","Gate 与 Up 如何交错","每 8 行为一组。第一层的权重和缩放因子同步交错，后续按硬件要求重排缩放因子。",
    stack(strip("交错前　·　取前两组示意",[["Gate 0–15",16],["Up 0–15",16,1]]),
      strip("交错后",[["Gate 0–7",8],["Up 0–7",8,1],["Gate 8–15",8],["Up 8–15",8,1]])));
  single("dispatch","一行激活的分发报文","启用 mbarrier 的 SMEM 临时缓冲额外预留 32 B，合计 5,408 B。",dispatch);
  single("engram","Engram 一行的逻辑用量","8 组，每组 32 个 FP8 值。权重和缩放因子可存放在不同设备。",
    strip("每行　·　264 B",[["权重　256 B",256],["缩放　8 B",8,1]]));
  single("residual","一个 token 的四条残差流","每路 5,120 个 BF16 值，四路合计 40 KiB。单次遍历时还要计算读出与写入的数据量。",
    strip("按残差流拆分",Array.from({length:4},(_,i)=>["流 "+i+"　10 KiB",10,i])));
  single("pool","MTPInfoPool 的 1,285 行怎样分配","示例宽度为 5，槽 0 永久保留。其余 256 个槽分别记录草稿 ID 和置信度。",
    compare(["槽位","行号","内容"],[["0","0–4","未就绪请求使用的占位行"],["1","5–9","请求 A 的 5 个草稿位置"],["2","10–14","请求 B 的 5 个草稿位置"],["256","1,280–1,284","最后一组可写行"]]));
  single("draft","一次起草和一次验证的长度","本图取 K=5，使用 1 个锚点和 4 个噪声位置。目标模型验证的实际行数由调度决定。",
    stack(strip("起草　·　5 个位置",[["锚点",1,1],["噪声输入",4]],6),
      strip("验证　·　最多 6 个位置",[["起点",1,1],["最多 5 个草稿",5]],6)));
  single("strides","两种 KV 格式的 SMEM 行步长","FP8 多出 48 B 填充。FP4 不用填充，连续四行是 1,152 B。",
    stack(strip("FP8　·　576 B",[["数据　512 B",512],["缩放　16 B",16,1],["填充　48 B",48,4]]),
      strip("FP4　·　288 B",[["数据　256 B",256],["缩放　32 B",32,1]],576)));
  single("smem","共享内存分配与复用","按本章推算共 218 KiB。Q/O 与 KV 分时复用 union，同一块存储只计一次。",
    strip("以 227 KiB 上限为基准",[["复用区　200 KiB",200],["其余　18 KiB",18,1],["余量　9 KiB",9,4]]));
  single("tmem","三种实现怎样使用最后 128 列","前 384 列由 O 和 Q 占用。图中仅放大 [384, 512) 区间。",
    stack(strip("普通解码",[["间隔 16",16,4],["P　64",64],["空余 48",48,4]]),
      strip("融合 1-CTA",[["P₀　64",64],["P₁　64",64,1]]),strip("融合 2-CTA",[["P₀　96",96],["空余 32",32,4]])));
  single("flash-files","从 FlashMLA 接口找到设备实现","打开布局明细查看完整目录树与头文件。",path(
    ["构建","setup.py"],["Python 接口","flash_mla"],["C++ 入口","csrc"],["按平台查看","SM100 或 Ascend"]));
  single("ue8m0","四个 UE8M0 指数怎样装入一个字","高位在左，低位在右。相邻 4 个指数各占一个字节。",
    strip("32 bit　·　从 bit 31 到 bit 0",Array.from({length:4},(_,i)=>["Byte "+(3-i)+"　8 bit",8,3-i])));
  single("reuse","Mega-MoE 如何复用共享内存","复用区的边界由 reduction 的偏移决定，不能把两个阶段的占用直接相加。",
    compare(["阶段","使用方式","关键数据"],[["计算","Dispatch 与两次线性层使用前部空间","专家计数、发送缓冲、计算暂存"],["合并","等先前使用者完成后复用同一区域","从对称缓冲异步加载的分块数据"]]));
  single("gemm-files","从 Python 入口追到 DeepGEMM 内核","完整文件名和分发条件可在布局明细中核对。",
    path(["Python API","deep_gemm"],["绑定","csrc/python_api.cpp"],["检查与分派","csrc/apis"],["实现","按配置选择设备内核"]));
  single("wire","DeepEP 报文里的字段","元数据从字节 5,280 开始。可选 mbarrier 只用于临时缓冲。",stack(dispatch,packet));
  single("peers","混合路由如何定位链表槽位","最后一维是节点内 rank。同一序列位置下，各发送卡的槽位连续存放。",
    path(["通道","选择 channel_idx"],["序列行","定位 seq_idx"],["节点内卡号","选择 scaleup_rank_idx"],["读取","取回 token_idx"]));
  single("sqe","64 B 队列项如何提交","先写其余 7 个字，再写包含 owner 位的第 0 个字。内存顺序与提交顺序不同。",
    strip("内存中的位置　·　每字 8 B",[["word 0　最后提交",8,2],["word 1–7　先写入",56]]));
  single("ep-files","从 DeepEP 缓冲区追到通信实现","完整目录树包含算子入口、调度分支和设备端头文件。",
    compare(["入口","关注点"],[["deep_ep/buffers","EPBuffer、EngramBuffer 与缓冲区生命周期"],["deep_ep/include/deep_ep","分发、合并与通信算子"],["csrc","Python 绑定与设备端分派"]]));
  single("cast","量化块怎样分给线程","一行有 256 个 BF16 值，分成 8 组。每组由 4 个线程读取，每线程取 8 个值。",
    strip("一行数据　·　512 B",Array.from({length:8},(_,i)=>[i===0?"每块 32 个值":i===1?"相邻块交替标色":"",32,i%2])));
  single("pre-fuse","96 个线程分成两组","共享系数可见以后，两组沿不同路径推进。布局明细列出双缓冲的字节位置。",
    strip("线程分工",[["Warp 0　32 线程，系数归一化",32],["Warp 1–2　64 线程，残差混合",64,1]]));
  single("passes","从 TileLang 前端读到融合算子","阅读时间为建议值，具体文件与指令映射见布局明细。",
    path(["30–45 分钟","DSL 与降低管线"],["60 分钟","布局、搬运与矩阵乘指令"],["60 分钟","对照 TileKernels 与 DeepInfer"]));
  single("mask","四个 BF16 值怎样生成命中掩码","本例的 gtu 比较将 NaN 也算作命中。低四位从高到低是 1101。",
    compare(["位置","比较结果","输出位"],[["e₃","命中","1"],["e₂","NaN","1"],["e₁","未命中","0"],["e₀","命中","1"]]));
  single("segments","一条长行按什么次序扫描","每段 512 个元素。尾部在逻辑行末，扫描时优先处理。",
    compare(["区域","大小","扫描方式"],[["Tail 尾部","最多 8 段，4,096 个有效值","先按原序读取"],["Perm 前缀","段数对齐到 8 的倍数","按仿射置换遍历各段"]]));
})();
