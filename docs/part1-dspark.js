// Two independent, offline examples: rejection sampling (05) and a DP-local
// schedule (05B). Timings are editable teaching inputs in arbitrary units.
window.createDSparkWidgets = function (helpers) {
  "use strict";
  const {cardShell, stats, esc} = helpers;
  const num = (n, digits = 3) => Number(n.toFixed(digits)).toString();
  const percent = value => num(value * 100, 2) + "%";
  const cell = (name, value, detail) =>
    `<div class="tr-cell"><span>${esc(name)}</span><b>${esc(value)}</b><small>${esc(detail)}</small></div>`;
  function panel(root, badge, title, body) {
    root.classList.add("perf", "training");
    root.innerHTML = cardShell(badge, title, "教学演算 [D]");
    const content = root.querySelector(".w-body");
    content.innerHTML = body;
    return selector => content.querySelector(selector);
  }

  function verify(root) {
    const $ = panel(root, "05 · 拒绝采样", "同一串草稿，这轮能留下几个词？", `
      <p>词表 A、B、C。三次提议固定为 A B C。各行目标概率均为 (0.5, 0.3, 0.2)，草稿将剩余 80% 分给 A 和 B。</p>
      <div class="pf-controls">
        <label>草稿给 B 的概率<input id="w5-q" type="range" min="30" max="75" value="60"><output for="w5-q"></output></label>
        <label>检验第二个词的随机数 u<input id="w5-u" type="range" min="0" max="99" value="80"><output for="w5-u"></output></label>
      </div>
      <div class="tr-cells" style="grid-template-columns:repeat(3,minmax(0,1fr))" data-ds-mass></div>
      <div id="w5-kpi" class="w-kpi-row" style="grid-template-columns:repeat(2,minmax(0,1fr))"></div>
      <div class="w-readout" aria-live="polite"></div>
      <button type="button" class="w-tab" data-ds-reset>回到手算例</button>`);
    function draw() {
      const qB = +$("#w5-q").value / 100, u = +$("#w5-u").value / 100;
      const q = [.8 - qB, qB, .2], p = [.5, .3, .2];
      const accepted = p.map((a, i) => Math.min(a, q[i]));
      const alpha = accepted.reduce((a,b) => a+b, 0);
      // Compare the slider's exact integer percentages at the boundary.
      const passed = +$("#w5-u").value * +$("#w5-q").value < 3000;
      $('output[for="w5-q"]').textContent = percent(qB);
      $('output[for="w5-u"]').textContent = u.toFixed(2);
      $("[data-ds-mass]").innerHTML = q.map((a,i) =>
        cell("ABC"[i]+" · q = "+num(a), "p = "+num(p[i]),
          "直接保留 "+num(accepted[i])+"，拒绝后补 "+num(p[i]-accepted[i]))
      ).join("");
      $("#w5-kpi").innerHTML = stats([
        ["单行平均接受率 α", percent(alpha)],
        ["给定 B 的接受概率", percent(p[1]/qB)],
        ["本轮提交", passed?"4 个":"2 个"],
        ["重复试验的期望 τ", num(1+alpha+alpha**2+alpha**3,4)]
      ]);
      $(".w-readout").textContent = (passed ?
        "A、B、C 都通过。末行按目标分布另取一词，新提交 A B C 和这个词。" :
        "A 通过，B 被拒绝。短缺的质量全在 A，补一个 A。第三行基于已被拒的 B，丢弃。新提交 A A。") +
        " 这里用严格小于。滑块固定一次试验的提议与随机数，τ 按从 q 重新抽提议、每行分布相同且无提前停止计算。";
    }
    $("#w5-q").oninput = $("#w5-u").oninput = draw;
    $("[data-ds-reset]").onclick = () => {
      $("#w5-q").value = "60"; $("#w5-u").value = "80"; draw();
    };
    draw();
  }

  // The confidence head returns conditional probabilities. The budget is
  // allocated over prefix products with stable flat-index tie-breaking.
  function rank(prefixes, width) {
    const out = [];
    prefixes.forEach((row, req) => {
      let score = 1;
      for (let i=0; i<width; ++i) {
        score *= row[i];
        out.push({req, i, score});
      }
    });
    return out.sort((a,b) => b.score-a.score || a.req-b.req || a.i-b.i);
  }
  const previous = [[.9,.8,.5,.4,.3],[.8,.25,.5,.4,.3]];
  const histories = {
    old: previous,
    new: [previous[0],[.9,.9,.9,.5,.4]],
    tie: [previous[0],previous[0]]
  };
  function schedule(root) {
    const $ = panel(root, "05B · 两条请求", "先选整批预算，再分给 A 和 B", `
      <div class="w-tabs">
        <button type="button" class="w-tab" data-ds-mode="fixed">固定宽度</button>
        <button type="button" class="w-tab" data-ds-mode="adaptive">动态预算</button>
        <button type="button" class="w-tab" data-ds-mode="replay">确定性回放设置</button>
      </div>
      <div class="pf-controls">
        <label>草稿宽度 K<select data-ds-width>${[0,1,2,3,4,5].map(i=>`<option value="${i}" ${i===3?"selected":""}>${i}</option>`).join("")}</select></label>
        <label>最近一轮的置信度<select data-ds-ready>
          <option value="old">和上一份记录相同</option>
          <option value="new">B 的前三项升到 0.9</option>
          <option value="tie">B 与 A 完全相同</option>
        </select></label>
        <label>每行额外时间<input type="range" data-ds-slope min="0" max="0.4" step="0.05" value="0"><output data-ds-slope-out></output></label>
      </div>
      <div class="w-ctrl-inline">
        <label class="w-chk"><input type="checkbox" data-ds-inv>批不变性</label>
        <label class="w-chk"><input type="checkbox" data-ds-seed>固定 seq_seed</label>
      </div>
      <div id="w5-plan" class="w-kpi-row"></div>
      <div class="w-readout" aria-live="polite"></div>
      <details open><summary>第一步 · 用较早一轮的预测选图档</summary>
        <p data-ds-older></p><div class="tr-cells" data-ds-curve></div>
      </details>
      <details open><summary>第二步 · 用最近一轮的预测分配</summary>
        <p data-ds-current></p><div class="tr-cells" data-ds-order></div>
      </details>
      <small>单 rank 上两条有草稿的请求。时间为任意教学单位，起始曲线随图档增大，另加滑块指定的斜率项。未测设备、未执行采样。重复点动态预算可回到初值。</small>`);
    let mode = "adaptive";
    const inv = $("[data-ds-inv]"), seed = $("[data-ds-seed]");
    const width = $("[data-ds-width]"), ready = $("[data-ds-ready]"), slope = $("[data-ds-slope]");
    const buttons = [...root.querySelectorAll("[data-ds-mode]")];
    const explain = (rows, k) => rows.map((r,j)=>("AB"[j]+" = ["+r.slice(0,k).join(", ")+"]")).join("，");
    function draw() {
      const k = +width.value, dynamic = mode==="adaptive" && k>0;
      buttons.forEach(b=>{
        const selected = b.dataset.dsMode===mode;
        b.classList.toggle("active",selected);
        b.setAttribute("aria-pressed",String(selected));
      });
      slope.disabled = ready.disabled = !dynamic;
      $("[data-ds-slope-out]").textContent = slope.value;
      const old = rank(previous,k), current = histories[ready.value], recent = rank(current,k);
      const curve = [1,1.2,1.4,1.8,2.3,3].slice(0,k+1).map((base,i)=>{
        const size = 2*i+2, cost = base + size * +slope.value;
        const expected = old.slice(0,2*i).reduce((n,x)=>n+x.score,2);
        return {size, cost, expected, rate:expected/cost};
      });
      const best = dynamic ? curve.reduce((a,b)=>a.rate>=b.rate?a:b) : curve.at(-1);
      const lengths = [1,1];
      for (const x of recent.slice(0,best.size-2)) lengths[x.req]++;
      $("#w5-plan").innerHTML = stats([
        ["总查询行 Q",best.size],
        ["两条长度","["+lengths.join(", ")+"]"],
        ["半开区间","[0, "+lengths[0]+") · ["+lengths[0]+", "+best.size+")"]
      ]);
      $(".w-readout").textContent = (!k?"不启用推测，每条请求 1 行。":dynamic?
        "先留两行，再分 "+(best.size-2)+" 行。只改最近一轮会改变分配依据，总预算保持不变。":
        "每条的目标查询含 1 个锚点和 "+k+" 个草稿。固定宽度不按预测排名。")+
        (inv.checked && !dynamic && seed.checked ?
          " 已设批不变性、关闭变长并固定种子。还需要相同输入和采样参数下的真实重复运行。" :
          " 确定性采样还缺少以下条件。"+[!inv.checked&&"开启批不变性",dynamic&&"关闭变长",!seed.checked&&"固定种子"].filter(Boolean).join("、")+"。");
      root.querySelectorAll("details").forEach(d=>d.hidden=!dynamic);
      $("[data-ds-older]").textContent = "条件概率 "+explain(previous,k)+"。各档按前缀乘积估算。";
      $("[data-ds-curve]").innerHTML = curve.map(c=>cell(
        "图档 "+c.size+(c===best?" · 选中":""),
        num(c.rate)+" 个 / 单位时间",
        "预计 "+num(c.expected)+" ÷ 时间 "+num(c.cost)
      )).join("");
      $("[data-ds-current]").textContent = "条件概率 "+explain(current,k)+"。下方按前缀概率排序，同分按展平下标先后。";
      $("[data-ds-order]").innerHTML = recent.map((x,i)=>cell(
        "AB"[x.req]+(x.i+1)+" · 排名 "+(i+1),
        num(x.score,5),i<best.size-2?"送检":"不送检"
      )).join("");
    }
    buttons.forEach(b=>b.onclick=()=>{
      mode=b.dataset.dsMode;
      inv.checked=seed.checked=mode==="replay";
      if (mode==="adaptive") {slope.value="0";ready.value="old";width.value="3";}
      draw();
    });
    inv.onchange=seed.onchange=()=>{
      if (mode!=="adaptive") mode=inv.checked&&seed.checked?"replay":"fixed";
      draw();
    };
    width.onchange=ready.onchange=slope.oninput=draw;
    draw();
  }
  return {"dspark-spec":{mount:verify},"dspark-schedule":{mount:schedule}};
};
