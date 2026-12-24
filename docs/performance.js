/* Chapter 15 and Lab 3. Inputs are the same 34 digitized points as the printed tables.
   The other examples are illustrative timings. All calculations are local. */
window.createPerformanceWidgets = function (helpers) {
  "use strict";
  const {cardShell, stats} = helpers;
  const data = window.DEEPSEEK_BOOK_DATA.pareto;
  const platforms = ["sm100", "ascend"];
  const n = value => Number(value).toLocaleString("en-US", {maximumFractionDigits: 2});
  const fmt = value => Math.round(value).toLocaleString("en-US");
  const tags = (items, key) => items.map(([id, name]) =>
    `<button type="button" class="w-tab" data-${key}="${id}">${name}</button>`).join("");
  function card(root, badge, title, note, body) {
    root.classList.add("perf");
    root.innerHTML = cardShell(badge,title,note);
    const content = root.querySelector(".w-body");
    content.innerHTML = body;
    return sel => content.querySelector(sel);
  }
  function mark(root, key, id) {
    for (const b of root.querySelectorAll(`[data-${key}]`)) {
      const active = String(id) === b.dataset[key];
      b.classList.toggle("active", active);
      b.setAttribute("aria-pressed", String(active));
    }
  }
  const kpis = '<div class="w-kpi-row" aria-live="polite"></div>';
  const note = '<div class="w-readout" aria-live="polite"></div>';
  function trace(root) {
    const $ = card(root, "15 · 时间线", "同样慢 7 ms，等的是什么", "教学轨迹", `
      <div class="w-tabs">${tags([["normal","正常"],["peer","对端晚到"],["tail","传输尾部变长"]],"trace")}</div>
      <div class="pf-key"><span>准备与前向</span><span>等最晚参与者</span><span>到齐后处理</span><span>后续工作</span></div>
      <div class="pf-timeline"></div>${kpis}${note}`);
    function draw(mode) {
      mark(root,"trace",mode);
      const ready = mode === "peer" ? 15 : 8;
      const tail = mode === "tail" ? 8 : 1;
      const end = ready + tail;
      const row = (name, blocks) => `<div class="pf-row"><b>${name}</b><div>${blocks.map((v,i) =>
        `<i style="width:${v/21*100}%" title="${v} ms">${v>=3 ? v : ""}</i>`).join("")}</div></div>`;
      $(".pf-timeline").innerHTML = row("rank 0",[7,ready-7,tail,5]) + row("rank 17",[ready,0,tail,5]) +
        '<div class="pf-row"><b>时间</b><div class="pf-axis"><span>0</span><span>7</span><span>14</span><span>21 ms</span></div></div>';
      $(".w-kpi-row").innerHTML = stats([["到达差",ready-7+" ms"],["到齐后等待",tail+" ms"],["输出间隔",end+5+" ms"]]);
      $(".w-readout").textContent = `rank 0 从 7 ms 等到 ${end} ms。` + ({
        normal:"最晚一张卡在第 8 ms 到达，下一段在第 14 ms 可见。",
        peer:"rank 17 在第 15 ms 才就绪。先查它前面的专家行数、收包和前向。",
        tail:"rank 17 仍在第 8 ms 就绪。检查到齐以后的数据量、归约、链路排队和完成通知。",
      })[mode];
    }
    root.querySelectorAll("[data-trace]").forEach(b => b.onclick = () => draw(b.dataset.trace));
    draw("peer");
  }

  function roof(root) {
    const $ = card(root, "15 · Roofline", "访存多算 3 GB，判断会翻转吗", "理想参照 · 每卡每步", `
      <div class="pf-controls">
        <label>计算与带宽参照<select data-field="roof-device">
          <option value="4500,8">SM100 · FP8</option><option value="2250,8">SM100 · BF16</option>
          <option value="865,4">950DT · FP8</option><option value="432,4">950DT · BF16</option>
        </select></label>
        <label>每卡请求数<select data-field="roof-batch">${data.sm100.decode.map(([v])=>`<option ${v===64?"selected":""}>${v}</option>`).join("")}</select></label>
      </div>
      <label class="w-ctrl">额外流量<input type="range" min="0" max="24" step=".1" value="0" data-field="traffic"><output></output></label>
      <div class="w-ctrl-inline">${tags([[0,"基线"],[3,"多 3 GB"],[12,"多 12 GB"]],"traffic")}</div>
      <div class="pf-roof"></div>${kpis}${note}`);
    function draw() {
      const [peak,bw] = $('[data-field="roof-device"]').value.split(",").map(Number);
      const batch = +$('[data-field="roof-batch"]').value;
      const extra = +$('[data-field="traffic"]').value;
      const bytes = 12.52 + .02733*batch + extra, work = batch*.15, intensity = 1000*work/bytes;
      const ridge = peak/bw, compute = work*1000/peak, memory = bytes/bw;
      $("output").textContent = extra.toFixed(1) + " GB";
      mark(root,"traffic",extra);
      const low=Math.min(4,Math.floor(Math.log2(intensity))), high=Math.max(11,Math.ceil(Math.log2(intensity)));
      const ticks=low===4&&high===11 ? [16,64,256,1024,2048] :
        Array.from({length:5},(_,i)=>2**Math.round(low+(high-low)*i/4));
      const x = i => 20 + 320 * (Math.log2(i)-low)/(high-low);
      const y = t => 155 - 114*t/peak;
      const px = x(intensity), py = y(Math.min(peak,intensity*bw));
      $(".pf-roof").innerHTML = `<svg viewBox="0 0 360 196" role="img" aria-label="Roofline 理论上限，交点 ${n(ridge)}，当前强度 ${n(intensity)} FLOP/B">
        <text x="20" y="19">理论上限 · ${fmt(peak)} TFLOP/s</text>
        <path d="M20 30 V155 H340" stroke="var(--border)" fill="none"/>
        <path d="M${x(ridge)} 41 V155" stroke="var(--text-muted)" stroke-dasharray="4 3"/>
        <path d="${Array.from({length:151},(_,j)=>{const i=2**(low+(high-low)*j/150);return (j?"L":"M")+x(i)+" "+y(Math.min(peak,i*bw));}).join(" ")}" stroke="var(--ev-b)" stroke-width="2.5" fill="none"/>
        <text x="${x(ridge)+7}" y="86" text-anchor="start">交点 ${n(ridge)}</text>
        <circle cx="${px}" cy="${py}" r="5" fill="var(--ev-d)" stroke="var(--bg-panel)" stroke-width="1.5"/>
        ${ticks.map(i=>`<text x="${x(i)}" y="171" text-anchor="middle">${i}</text>`).join("")}
        <text x="180" y="190" text-anchor="middle">算术强度 · FLOP/B（对数轴）</text>
      </svg>`;
      $(".w-kpi-row").innerHTML = stats([["基线加额外流量",bytes.toFixed(2)+" GB"],["计算项",compute.toFixed(2)+" ms"],["访存项",memory.toFixed(2)+" ms"]]);
      $(".w-readout").textContent = `圆点为当前强度下的理论上限。${work.toFixed(2)} TFLOP 对应 ${intensity.toFixed(1)} FLOP/B，${compute>memory?"计算项更长":"访存项更长"}。两项在 ${(work*1000/ridge).toFixed(2)} GB 相等。改变参照精度时，仍保留相同工作量和数据布局。`;
    }
    root.querySelectorAll("[data-traffic]").forEach(b=>b.onclick=()=>{ $('[data-field="traffic"]').value=b.dataset.traffic; draw(); });
    root.addEventListener("input",draw);
    draw();
  }

  function sampleWindow(root) {
    const $ = card(root,"15B · 稳态","步速和每步产出，谁改变了吞吐","固定 nextn = 3 · CP1",`
      <div class="w-tabs">${tags([["figure","从图上反推"],["clean","去掉汇总区间"],["all","保留全部区间"]],"sample")}</div>
      <div class="pf-caption"></div>
      <label class="w-ctrl">草稿接受比例<input type="range" min="0" max="100" step="5" value="75"><output></output></label>
      ${kpis}<div class="pf-bars"></div>${note}`);
    let mode = "figure";
    function draw() {
      mark(root, "sample", mode);
      const a = +$("input").value / 100;
      const {nextn,acceptance} = data.assumptions;
      const [batch,,rate] = data.sm100.decode.find(d=>d[0]===64);
      const sps = mode==="figure" ? rate / (batch*(1+nextn*acceptance)) : mode==="clean" ? 3/.033 : 4/.058;
      const tau = 1 + nextn*a;
      const full = sps*batch*(1+nextn), effective = sps*batch*tau;
      $(".pf-caption").textContent = mode==="figure" ? `用 ${fmt(rate)} tok/s 反推步速，再只改变接受比例。` :
        mode==="clean" ? "示例窗口保留 10、11、12 ms 三段。" : "示例窗口四段共 58 ms，含 25 ms 的汇总区间。";
      $("output").textContent = $("input").value + "%";
      $(".w-kpi-row").innerHTML=stats([["每秒步数",sps.toFixed(2)],["每步每请求",tau.toFixed(2)+" tok"],["每用户速度",(sps*tau).toFixed(1)+" tok/s"]]);
      $(".pf-bars").innerHTML = [["满接受",full],["假设折算",effective]].map(([name,value],i)=>
        `<div class="pf-bar"><span>${name}</span><div><i style="width:${value/24000*100}%;background:var(--ev-${i?"a":"b"})"></i></div><b>${fmt(value)}</b></div>`).join("");
      $(".w-readout").textContent = `每卡每秒相差 ${fmt(full-effective)} 个 token。两行共用 ${batch} 条请求和同一个计时窗口。实际提交量要从业务运行另取。`;
    }
    root.querySelectorAll("[data-sample]").forEach(b => b.onclick=()=>{mode=b.dataset.sample;draw();});
    $("input").oninput=draw;
    draw();
  }

  function stream(root) {
    const $ = card(root,"15B · 流式返回","平均速度相同，用户会等多久","五个输出 token", `
      <div class="w-tabs">${tags([["burst","1、3、1 个一批"],["even","逐个到达"],["late","最后才到 4 个"]],"stream")}</div>
      <div class="pf-stream"></div>${kpis}${note}`);
    function draw(mode) {
      mark(root,"stream",mode);
      const times = {burst:[100,140,140,140,180], even:[100,120,140,160,180], late:[100,180,180,180,180]}[mode];
      const ticks = [...new Set(times)];
      const gaps = ticks.slice(1).map((t,i)=>t-ticks[i]);
      $(".pf-stream").innerHTML=[100,120,140,160,180].map(t=>
        `<div><div>${times.map((v,i)=>v===t?`<i>${i+1}</i>`:"").join("")}</div><span>${t} ms</span></div>`).join("");
      $(".w-kpi-row").innerHTML=stats([["首段",times[0]+" ms"],["平均每 token",(times.at(-1)-times[0])/(times.length-1)+" ms"],["最长空档",Math.max(...gaps)+" ms"]]);
      $(".w-readout").textContent = `共有 ${ticks.length} 个非空输出包，实际间隔为 ${gaps.join("、")} ms。${Math.max(...gaps)>50?"超过":"满足"}单次空档不超过 50 ms 的要求。`;
    }
    root.querySelectorAll("[data-stream]").forEach(b=>b.onclick=()=>draw(b.dataset.stream));
    draw("burst");
  }

  function best(rows, predicate) {
    return rows.reduce((hit, row) => predicate(row) && (!hit || hit[2]<row[2]) ? row : hit, null);
  }

  function frontier(speed, selected) {
    const x = s=>40+s*300/400, y = t=>196-t*170/30000;
    const bound = x(speed);
    return `<svg viewBox="0 0 360 236" role="img" aria-label="每卡吞吐和单用户速度，虚线左侧低于每用户 ${speed} tok/s">
      <rect x="40" y="26" width="${bound-40}" height="170" fill="var(--ev-d-bg)"/>
      <text x="8" y="15">每卡 tok/s</text>
      ${[0,10000,20000,30000].map(t=>`<path d="M40 ${y(t)} H340" stroke="var(--border)"/><text x="34" y="${y(t)+4}" text-anchor="end">${t?t/1000+"k":0}</text>`).join("")}
      ${[0,100,200,300,400].map(v=>`<text x="${x(v)}" y="211" text-anchor="middle">${v}</text>`).join("")}
      <path d="M${bound} 26 V196" stroke="var(--ev-d)" stroke-dasharray="4 3" stroke-width="1.6"/>
      <text x="340" y="15" text-anchor="end">下限 ${speed}</text>
      ${platforms.map((key,i)=>{
        const color = i?"var(--ev-a)":"var(--ev-b)";
        const rows = data[key].decode;
        const path = rows.map(([,s,t])=>x(s)+","+y(t)).join(" ");
        return `<polyline points="${path}" fill="none" stroke="${color}" stroke-width="2" ${i?'stroke-dasharray="5 2"':""}/>` +
          rows.map(([batch,s,t])=>{
            const active=selected[i]?.[0]===batch;
            return `<g transform="translate(${x(s)} ${y(t)})" opacity="${s < speed ? .45 : 1}">
              <title>${data[key].label} · B=${batch} · ${s} tok/s/user · ${n(t)} tok/s/device</title>
              ${active?`<circle r="7" fill="var(--bg-panel)" stroke="${color}" stroke-width="2"/>`:""}
              ${i?`<rect x="-3" y="-3" width="6" height="6" fill="${color}"/>`:`<circle r="3.5" fill="${color}"/>`}
            </g>`;
          }).join("");
      }).join("")}
      <text x="190" y="228" text-anchor="middle">每用户 tok/s</text>
    </svg>`;
  }

  function pareto(root) {
    const $ = card(root,"15B · Pareto","相同速度要求，两种平台各选几条","官方图读数 · 假设接受率 75%",`
      <label class="w-ctrl">每用户下限<input type="range" min="0" max="400" step="5" value="200" data-field="floor"><output></output></label>
      <div class="pf-split"><div class="pf-chart"></div><div class="pf-picks"></div></div>${note}`);
    function draw() {
      const floor = +$("input").value;
      const selected = platforms.map(key=>best(data[key].decode,r=>r[1]>=floor));
      $("output").textContent = floor+" tok/s";
      $(".pf-chart").innerHTML=frontier(floor,selected);
      $(".pf-picks").innerHTML = selected.map((r,i)=>`<div class="pf-pick">
        <strong>${i?"■":"●"} ${data[platforms[i]].label}</strong>
        ${r?`<b>${fmt(r[2])} tok/s/卡</b><span>并发 ${r[0]} · 每用户 ${r[1]} tok/s</span>`:"<b>没有达标测点</b>"}</div>`).join("");
      $(".w-readout").textContent=selected.every(Boolean)?
        `只比较虚线右侧及线上的点。SM100 与 950DT 的候选吞吐比为 ${(selected[0][2]/selected[1][2]).toFixed(2)} 倍。连线用于辨认同一组测点。`:
        "至少一边没有满足下限的已知点。应补测，不能用连线外推速度或给出跨平台比值。";
    }
    $("input").oninput=draw;
    draw();
  }

  function planner(root) {
    const $ = card(root,"15C · 容量","先筛选工作点，再按完整组配卡","单域 EP · 图上估值",`
      <div class="w-tabs">${tags([["A","请求 A · 每秒 100 条"],["fixed","固定并发 64"],["reuse","高复用流量"]],"plan")}</div>
      <div class="pf-controls">
        <label>设备平台<select data-field="rf-hw"><option value="sm100">SM100 · P4 / D64</option><option value="ascend">950DT · P8 / D64</option></select></label>
        <label>P 平均步时上限<select data-field="rf-max"><option value="0">不限</option>${[50,100,250,400,600,1200].map(v=>`<option value="${v}">${v} ms</option>`).join("")}</select></label>
        <label>D 选择方式<select data-field="rf-bd"><option value="0">按速度筛选</option>${data.sm100.decode.map(r=>`<option value="${r[0]}">固定并发 ${r[0]}</option>`).join("")}</select></label>
        <label>每用户速度下限（tok/s）<input data-field="rf-min" type="number" min="0" max="10000" step="any"></label>
        <label>输入 / 输出长度比<input data-field="rf-io" type="number" min=".001" max="1000000" step="any"></label>
        <label>输入 token 命中率（%）<input data-field="rf-hit" type="number" min="0" max="100" step="any"></label>
        <label>目标输出（tok/s）<input data-field="rf-target" type="number" min="1" max="1000000000" step="any"></label>
        <label>两池计划负载上限（%）<input data-field="rf-util" type="number" min="1" max="100" step="any"></label>
      </div>
      <div class="pf-caption">P 取步时限制内吞吐最高的一档，并列时取较小预算。D 仅比较满足用户速度的已有点。速度下限为 0 时不筛速度。</div>
      <div class="pf-stages"></div>
      <div data-field="rf-kpis" class="w-kpi-row" aria-live="polite"></div>${note}
      <div class="pf-caption">连续比例没有计入组粒度。估计卡数还未检查显存、网络、长尾和故障接管。输入命中 100% 时，简化模型忽略所有恢复与首段工作。</div>`);
    const presets={A:["sm100",0,0,200,256,93.75,51200,80],
                   fixed:["ascend",0,64,0,10,0,100000,80],
                   reuse:["sm100",0,0,150,10,80,100000,80]};
    const controls = [...root.querySelectorAll("input,select")];
    function draw() {
      const values=controls.map(c=>c.value);
      const preset=Object.keys(presets).find(id=>presets[id].every((v,i)=>String(v)===values[i]));
      mark(root,"plan",preset);
      const result = $('[data-field="rf-kpis"]'), stages=$(".pf-stages"), info=$(".w-readout");
      stages.innerHTML=result.innerHTML="";
      if (controls.some(c=>c.value==="" || !c.validity.valid)) {
        info.textContent="请在允许范围内填写全部参数。命中率为 0–100%，计划负载为 1–100%。";
        return;
      }
      const machine=data[values[0]], [ceiling,batch,floor,ratio,hit,rate,util]=values.slice(1).map(Number);
      const p=best(machine.prefill,r=>!ceiling||r[1]<=ceiling);
      const d=best(machine.decode,r=>(!batch||r[0]===batch)&&r[1]>=floor);
      stages.innerHTML=[["P · 预填充",p],["D · 解码",d]].map(([name,r],i)=>
        `<div class="pf-pick"><strong>${name}</strong>${r?
          `<b>${fmt(r[2])} ${i?"tok":"位置"}/s/卡</b>
           <span>${i?`并发 ${r[0]} · 每用户 ${r[1]} tok/s`:`预算 ${fmt(r[0])} · 每步 ${r[1]} ms`}</span>`:
          "<b>没有达标测点</b>"}</div>`).join("");
      if (!p || !d) {
        info.textContent=`${!p?"P 端平均步时超限。":""}${!d?"D 端现有候选不满足速度要求。":""}请补测配置，暂不计算卡数。`;
        return;
      }
      const gp=machine.pGroup, gd=data.assumptions.dGroup;
      const pin=rate*ratio*(1-hit/100), wp=pin/p[2], wd=rate/d[2];
      const ngp=Math.ceil(wp/(gp*util/100)), ngd=Math.ceil(wd/(gd*util/100));
      const pc=gp*ngp,dc=gd*ngd;
      result.innerHTML=stats([["连续 P ∶ D",(wp/wd).toFixed(2)+" ∶ 1"],["P 设备组 × 组宽",`${ngp} × ${gp} = ${pc}`],["D 设备组 × 组宽",`${ngd} × ${gd} = ${dc}`]]);
      const upper=rate/((floor||d[1])*dc);
      const within=upper>=machine.decode[0][0];
      const warn=(!within?"低于曲线最小并发 8，应补测低并发。":upper<d[0]?"不足以填满所选批量，需要用实际并发复测。":"仍须检查真实并发分布和等待时间。");
      info.textContent=`P 每秒新增 ${fmt(pin)} 个位置。按 ${util}% 负载上限，取整前 P 需 ${(wp*100/util).toFixed(2)} 卡，D 需 ${(wd*100/util).toFixed(2)} 卡。若持续以${floor?"速度下限":"候选速度"}生成，D 平均每卡约 ${n(upper)} 条活跃请求。${warn}`;
    }
    function set(id) {controls.forEach((c,i)=>{c.value=presets[id][i];});draw();}
    root.querySelectorAll("[data-plan]").forEach(b=>b.onclick=()=>set(b.dataset.plan));
    root.addEventListener("input",draw);
    set("A");
  }
  return {
    "perf-trace": {mount:trace}, "perf-roof": {mount:roof}, "perf-window": {mount:sampleWindow},
    "perf-stream": {mount:stream}, "perf-pareto": {mount:pareto}, "perf-plan": {mount:planner},
  };
};
