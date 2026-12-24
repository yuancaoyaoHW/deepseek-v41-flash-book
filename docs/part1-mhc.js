// Small scalar and matrix examples for chapter 04B. No weights or GPU timing.
"use strict";
window.createMhcWidgets = ({cardShell, stats}) => {
  const sum = values => values.reduce((total,v) => total + v, 0);
  const dot = (a,b) => sum(a.map((v,i) => v * b[i]));
  const fmt = x => Number(x.toFixed(5)).toString();
  const show = v => "[" + v.map(fmt).join(", ") + "]";
  const cols = m => m[0].map((_,j) => m.map(row => row[j]));
  const sumCols = m => cols(m).map(sum);
  const error = totals => Math.max(...totals.map(v => Math.abs(v-1)));

  // M[i][j] sends input i to output j. In paper notation B = M^T.
  function path(root) {
    root.innerHTML = cardShell("04B · 一维切片","同一份输入，改变一个索引会怎样","四条残差流");
    const body = root.querySelector(".w-body");
    body.innerHTML = `
      <div class="w-ctrl-inline">
        <label class="w-ctrl flex1">子层输出 y<input type="range" min="-2" max="4" value="2" step=".5"><output></output></label>
        <label class="w-ctrl">对照<select>
          <option value="shifted">按上一子层的 A 读出</option>
          <option value="now">误用刚预测的 A</option>
          <option value="transpose">交换源流与目的流</option>
        </select></label>
        <button type="button" class="w-mini-btn">复位</button>
      </div>
      <div class="w-readout"></div>
      <div class="w-kpi-row" aria-live="polite"></div>
      <p class="w-muted">保持两组示例系数不变。这里只检查读写顺序和矩阵方向，未运行系数网络、归一化或模型前向。</p>`;
    const trunk=[1,2,4,8], c=[.5,1,.5,1], prev=[.5,.25,.125,.125], now=[.125,.125,.25,.5];
    const m=trunk.map((_,i) => trunk.map((_,j) => j===i ? .75 : j===(i+1)%4 ? .25 : 0));
    const slider=body.querySelector("input"), mode=body.querySelector("select");
    function render() {
      const y=Number(slider.value);
      const read=mode.value==="now" ? now : prev;
      const matrix=mode.value==="transpose" ? m : cols(m);
      const carry=matrix.map(row=>dot(row,trunk));
      const result=carry.map((v,j)=>v+c[j]*y);
      const reference=dot(prev,cols(m).map((row,j)=>dot(row,trunk)+c[j]*y));
      body.querySelector("output").value=fmt(y);
      body.querySelector(".w-readout").innerHTML =
        `旧流 ${show(trunk)} → 混合后 ${show(carry)}<br>加上 ${show(c.map(v=>v*y))} → 新流 ${show(result)}<br>下一子层读出系数 ${show(read)}`;
      body.querySelector(".w-kpi-row").innerHTML=stats([
        ["读出，归一化前",fmt(dot(read,result))],["正确读出",fmt(reference)],["有符号差",fmt(dot(read,result)-reference)]]);
    }
    slider.oninput=mode.onchange=render;
    body.querySelector("button").onclick=()=>{slider.value="2";mode.value="shifted";render();};
    render();
  }

  // HF inference/kernel.py, hc_split_sinkhorn_kernel, reduced to one 4x4 matrix.
  // For round 0 show softmax + eps, before the first column division.
  function balance(logits, rounds) {
    const eps=1e-6;
    let matrix=logits.map(row => {
      const v=row.map(x=>Math.exp(x-Math.max(...row)));
      return v.map(x=>x/sum(v)+eps);
    });
    for (let k=0; k<rounds; k++) {
      if (k) matrix=matrix.map(row=>row.map(v=>v/(sum(row)+eps)));
      const totals=sumCols(matrix);
      matrix=matrix.map(row=>row.map((v,j)=>v/(totals[j]+eps)));
    }
    return matrix;
  }

  function sinkhorn(root) {
    root.innerHTML = cardShell("04B · Sinkhorn","列和已接近 1，行和还差多少","4 × 4 · 教学数据");
    const body=root.querySelector(".w-body");
    body.innerHTML=`
      <div class="w-ctrl-inline">
        <label class="w-ctrl flex1">迭代轮数<input id="w4-it" type="range" min="0" max="20" value="1" step="1"><output id="w4-itv" for="w4-it"></output></label>
        <label class="w-ctrl">起点<select><option>正文算例</option><option>四行都偏向同一列</option><option>大分差</option></select></label>
        <button type="button" id="w4-play" class="w-mini-btn">播放 0 → 20</button>
      </div>
      <div id="w4-mat" class="w-mat-wrap" tabindex="0" role="region" aria-label="源流到目标流的混合矩阵及各行各列之和"></div>
      <div class="w-kpi-row"></div>
      <div class="w-readout" id="w4-mhc-bw"></div>`;
    const base=[[4,2,1,1],[2,2,2,2],[1,1,4,2],[1,1,2,4]].map(row=>row.map(Math.log));
    const presets=[base,base.map(()=>[6,0,0,0]),[[14,0,0,0],[14,0,0,0],[0,14,0,0],[0,0,14,0]]];
    const slider=body.querySelector("#w4-it"), pick=body.querySelector("select"), play=body.querySelector("#w4-play");
    let timer=null;
    function draw() {
      const count=Number(slider.value);
      const matrix=balance(presets[pick.selectedIndex],count);
      const rows=matrix.map(sum), columns=sumCols(matrix);
      const data=matrix.map((row,i)=>`<tr><th scope="row">源${i}</th>${row.map(x=>
        `<td class="w-mono" style="background:rgba(57,138,235,${.08+.48*x})">${x.toFixed(3)}</td>`).join("")}<td>${rows[i].toFixed(3)}</td></tr>`).join("");
      body.querySelector("#w4-itv").value=count+" / 20";
      body.querySelector("#w4-mat").innerHTML=`<table class="w-mat">
        <thead><tr><th>流</th>${columns.map((_,j)=>`<th scope="col">到${j}</th>`).join("")}<th>行和</th></tr></thead>
        <tbody>${data}<tr><th scope="row">列和</th>${columns.map(x=>`<td>${x.toFixed(3)}</td>`).join("")}<td>—</td></tr></tbody></table>`;
      body.querySelector(".w-kpi-row").innerHTML=stats([["最大行和误差",error(rows).toExponential(2)],["最大列和误差",error(columns).toExponential(2)]]);
      const note=[
        "起始 logits 取正文整数矩阵的自然对数。试比较第 0、1、2、20 轮。",
        "四行的 logits 均为 [6, 0, 0, 0]。列归一后，每个目标都从四条源流取近似等量。",
        "前两行偏向列 0，后两行分别偏向列 1、2。选中列的 logit 为 14，其余为 0。观察有限轮数留下的行和误差。"
      ];
      body.querySelector("#w4-mhc-bw").textContent=(count ? "本轮已做列归一。" : "第 0 轮只做行 softmax 加 ε。")+
        note[pick.selectedIndex]+" 误差按未显示舍入的数值计算，ε = 10⁻⁶。浏览器采用双精度。";
    }
    function stop() {clearInterval(timer);timer=null;play.textContent="播放 0 → 20";}
    slider.oninput=pick.onchange=()=>{stop();draw();};
    play.onclick=()=>{
      if(timer!==null)return stop();
      slider.value="0";draw();play.textContent="暂停";
      timer=setInterval(()=>{
        if(!root.isConnected||document.hidden)return stop();
        slider.stepUp();draw();
        if(slider.value==="20")stop();
      },330);
    };
    draw();
  }
  return {"mhc-path":{mount:path}, "engram-mhc":{mount:sinkhorn}};
};
