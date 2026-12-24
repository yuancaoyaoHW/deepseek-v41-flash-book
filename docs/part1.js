/* Deterministic counterexamples. The totals are computed from the same rows as the plots. */
window.createPartOneWidgets=({cardShell,stats})=>{
  const mount=(root,title,badge,hint,controls)=>{
    root.innerHTML=cardShell(badge,title,hint);
    const view=root.querySelector(".w-body");
    view.classList.add("first-demo");
    view.innerHTML=controls+'<div class="first-bars"></div><div class="w-kpi-row" aria-live="polite"></div><div class="w-readout"></div>';
    const $=s=>view.querySelector(s);
    return {view,$,draw(rows,kpis,note){
      $(".first-bars").innerHTML=rows.map(([name,label,f,shade,marker])=>`<div><b>${name}</b><span><i style="width:${100*f}%;background:var(--ev-${shade})"></i>${marker?`<em style="left:${marker*100}%"></em>`:""}</span><strong>${label}</strong></div>`).join("");
      $(".w-kpi-row").innerHTML=stats(kpis);
      $(".w-readout").textContent=note;
    }};
  };
  const n=x=>x.toLocaleString("en-US",{maximumFractionDigits:2});
  function paths(root){
    const tasks=["本地权重","远端输入","主机准备"];
    const cases=[[7,4,5],[4,7,5],[5,4,7]];
    const {view,$,draw}=mount(root,"总步时相同，缩短哪一段才有效","00B · 关键路径","教学时间 [D]",
    `<div class="w-tabs">${["A 权重较晚","B 远端较晚","C 主机较晚"].map((s,i)=>`<button type="button" class="w-tab" data-case="${i}">${s}</button>`).join("")}</div>
    <div class="w-ctrl-inline"><label class="w-ctrl">尝试缩短<select data-shorten>${tasks.map((s,i)=>`<option value="${i}">${s}</option>`).join("")}</select></label>
    <label class="w-ctrl flex1">缩短量（ms）<input type="range" value="0" min="0" step=".5" max="4" data-ms><output></output></label></div>
    <small>三项同时开始。横轴显示共同准备之后的 7 ms，竖线标出优化前的完成点。</small>`);
    let scenario=0;
    function update(){
      const source=cases[scenario],change=+$("[data-shorten]").value,delta=+$("[data-ms]").value;
      const times=source.map((v,i)=>v-(change===i?delta:0));
      const critical=Math.max(...times),saved=7-critical,total=11.52-saved;
      $("output").textContent=n(delta);
      for(const btn of view.querySelectorAll("[data-case]")){
        const on=scenario===+btn.dataset.case;
        btn.classList.toggle("active",on);btn.setAttribute("aria-pressed",on);
      }
      const end=tasks.filter((_,i)=>times[i]===critical).join("、");
      draw(times.map((v,i)=>[tasks[i],n(v)+" ms",v/7,v===critical?"d":"b",source[i]/7]),
        [["整步",total.toFixed(2)+" ms"],["用户少等",n(saved)+" ms"],["固定提交量时",n(11.52/total)+"×"]],
        `先准备 2 ms，等最晚的${end}，再用 2.52 ms 交付。${!delta?"把本地权重缩短 3 ms，再保持滑块不动切换场景。":saved===0?"仍有其他分支未就绪，墙钟不变。":saved<delta?"另一项接管了关键路径，局部节省只兑现了一部分。":"本次节省全部体现在墙钟上。"}`);
    }
    view.querySelectorAll("[data-case]").forEach(btn=>btn.onclick=()=>{scenario=+btn.dataset.case;update();});
    view.oninput=update;update();
  }
  function experts(root){
    const {view,$,draw}=mount(root,"把同一批行分给 384 个逻辑专家","03 · Wide-EP","均匀路由 · Top-6 [D]",
      `<div class="w-ctrl-inline"><label class="w-ctrl">保持不变<select data-load-mode><option>每卡 64 条请求</option><option>全组 512 条请求</option></select></label>
      <label class="w-ctrl">验证草稿数<select data-drafts><option>0</option><option>3</option><option>5</option></select></label>
      <label class="w-chk"><input type="checkbox" data-copies>加入图上冗余槽</label></div>
      <small>DP 与 EP 等大，CP1。条长是每个逻辑专家的平均输入行数，按较大值归一。</small>`);
    function update(){
      const fixed=$("[data-load-mode]").selectedIndex===1, k=+$("[data-drafts]").value;
      const rows=[8,64].map(ep=>{
        const total=(fixed?512:64*ep)*(1+k),routes=total*6;
        const slots=384+($("[data-copies]").checked?(ep===8?32:64):0);
        const m=routes/384;
        return {ep,total,m,slots,physical:routes/slots,ai:70778880*m/(18800640+27112*m)};
      });
      const [a,b]=rows;
      draw(rows.map(x=>["EP"+x.ep,n(x.m)+" 行",x.m/b.m,x===a?"b":"a"]),
        [...rows.map(x=>["EP"+x.ep+" · 全组查询",n(x.total)]),["逻辑均值比",n(b.m/a.m)+"×"]],
        rows.map(x=>`EP${x.ep} 有 ${x.slots} 个物理槽，所有槽平均 ${n(x.physical)} 行。`).join("")+
        ($("[data-copies]").checked?"热门专家副本更多，真正的 GEMM 行数要查每个物理槽。":
        `按下文单专家模型，若恰好等分，算术强度分别为 ${n(a.ai)} 与 ${n(b.ai)} FLOP/B。`)+
        (fixed?"固定全组请求，逻辑均值不随卡数变化。":"这里全组查询量也增加了八倍。"));
    }
    view.oninput=update;update();
  }
  return {"step-paths":{mount:paths},"expert-rows":{mount:experts}};
};
