/* Chapter 01 counts causal positions. Chapter 02 applies the selection rules
   to tiny precomputed scores. No weights, random token streams or timing fits. */
"use strict";
window.createCedWidgets = function ({cardShell, stats, esc}) {
  const number = n => n.toLocaleString("en-US");
  function forward(root) {
    const cfg = window.DEEPSEEK_BOOK_DATA.config;
    const full = 131072, hit = 122880, windowSize = cfg.sliding_window;
    root.classList.add("first-demo");
    root.innerHTML = cardShell("01 · 请求 A", "读完输入，到底需要算多少行？", "一次读入 · CP1 · 教学算例");
    const body = root.querySelector(".w-body");
    body.innerHTML = `<div class="w-ctrl-grid">
      <label class="w-ctrl">前缀状态<select class="w-input" data-stage="hit">
        <option value="both">全局和窗口都命中</option>
        <option value="window">只缺编码器窗口</option>
        <option value="cold">没有可用前缀</option>
      </select></label>
      <label class="w-ctrl">解码器查询<select class="w-input" data-stage="clip">
        <option value="compact">compact · 保留 140 行</option>
        <option value="off">off · 保留所有行</option>
      </select></label>
    </div>
    <div class="w-kpi-row" aria-live="polite"></div>
    <div class="w-readout"></div>`;
    const field = k => body.querySelector('[data-stage="' + k + '"]');
    function update() {
      const state = field("hit").value;
      const fresh = full - (state === "cold" ? 0 : hit);
      const replay = state === "window" ? windowSize : 0;
      const rows = fresh + replay;
      const tail = field("clip").value === "off" ? rows : Math.min(rows, 140);
      body.querySelector(".w-kpi-row").innerHTML = stats([
        ["编码器查询 / 层", number(rows)],
        ["新增全局历史 / 位置", number(fresh)],
        ["解码器查询 / 层", number(tail)],
        ["额外重放 / 位置", number(replay)]
      ]);
      const half = cfg.kv_source_layer_ids.at(-1);
      const total = rows * half + tail * (cfg.num_hidden_layers - half);
      body.querySelector(".w-readout").textContent =
        number(fresh) + " 个新位置 + " + replay + " 个重放位置。"
        + (replay ? "重放恢复局部窗口，这段已有的全局记录继续复用。" : "")
        + "前后两段合计 " + number(total) + " 个层查询行。逐层只数 Q，另有 KV 投影、视觉编码、取数和采样等开销。";
    }
    body.addEventListener("change", update);
    update();
  }

  function selectRows(root) {
    const a = [8, 1, 4, 2, 7, 3, 0], b = [1, 6, 9, 3, 8, 2, 4];
    const top = (indices, scores) => indices.slice().sort((x,y) => scores[y]-scores[x]).slice(0,2).sort((x,y)=>x-y);
    const ids = arr => "[" + arr.join(", ") + "]";
    root.classList.add("first-demo");
    root.innerHTML = cardShell("02 · 七个位置", "哪条线索还能被选到？", "教学分数 · 每块 2 项 · 最多选 2 块");
    const body = root.querySelector(".w-body");
    body.innerHTML = `<label class="w-ctrl">查询位置（从 0 开始）
      <input type="range" min="0" max="6" value="6" step="1" data-toy-query><output></output></label>
      <div class="w-ctrl-inline"><label class="w-chk">
        <input type="checkbox" checked data-toy-pin>给最新有效块留一个名额</label></div>
      <div data-toy-blocks class="w-kpi-row"></div>
      <div class="w-kpi-row" data-toy-indices aria-live="polite"></div>
      <div class="w-readout"></div>`;
    const query = body.querySelector("[data-toy-query]");
    const pin = body.querySelector("[data-toy-pin]");
    function update() {
      const pos = Number(query.value), length = pos+1;
      body.querySelector("output").value = pos;
      const visible = Array.from({length},(_,i)=>i);
      const blocks = Array.from({length:Math.ceil(length/2)},(_,i)=>visible.slice(2*i,2*i+2));
      const last = blocks.length-1;
      const maxima = blocks.map(rows=>Math.max(...rows.map(i=>a[i])));
      const ranking = maxima.slice();
      if (pin.checked) ranking[last] = Infinity;
      const keep = top(blocks.map((_,i)=>i),ranking);
      const pool = keep.flatMap(i=>blocks[i]);
      const l20 = top(visible,a), l24 = top(pool,b), exact = top(visible,b);
      body.querySelector("[data-toy-blocks]").innerHTML = blocks.map((rows,i)=>
        `<div class="w-kpi"><span>块 ${i} · 位置 ${esc(ids(rows))}</span>
           <strong style="color:var(--${keep.includes(i)?"guide-teal":"text-muted"})">${keep.includes(i)?"入池":"排除"}${pin.checked && i===last?" · 保留":""}</strong>
           <span>L20 块内最高 ${maxima[i]}</span></div>`).join("");
      body.querySelector("[data-toy-indices]").innerHTML = stats([
        ["L20 全域选", ids(l20)],
        ["L24 池内选", ids(l24)],
        ["L25 沿用", ids(l24)]
      ]);
      const lost = exact.filter(i=>!pool.includes(i));
      const rest = length%2;
      body.querySelector(".w-readout").textContent =
        "当前可见 0 至 " + pos + "。L2 的二合一压缩已完成 " + Math.floor(length/2)
        + " 组，余 " + rest + " 行。L20 逐行保留，分数为 " + ids(a.slice(0,length))
        + "。L24 在 " + ids(pool) + " 上比较 " + ids(pool.map(i=>b[i])) + "。"
        + "若让 L24 在全部可见位置重选，会得到 " + ids(exact) + "。"
        + (lost.length ? "候选池漏掉了 " + ids(lost) + "。" : "这次池内重选与全域重选结果一致。")
        + (pin.checked ? "" : "已关闭保留规则，仅作反事实对照。");
    }
    body.addEventListener("input", update);
    update();
  }
  return {"model-forward": {mount:forward}, "ced-toy": {mount:selectRows}};
};
