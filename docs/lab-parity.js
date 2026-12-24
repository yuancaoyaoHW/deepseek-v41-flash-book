// Lab 8: an offline counterpart of scripts/compare_trajectory.py.
(() => {
  "use strict";
  const {data,ensure,num,sum,percentile,esc}=window.LabModel;
  const roles=["R","M","F","C"],pairs=["RM","MF","FC","RC"];
  const labels=["同状态 · M−R","重算前缀 · F−M","更换版本 · C−F","总差 · C−R"];
  // Compare the decimal strings from the recording so the .701 − .700 boundary passes.
  function exceeds(a,b,limit){
    const delta=Math.abs(a-b);
    if(Math.abs(delta-limit)>Number.EPSILON*Math.max(1,Math.abs(a),Math.abs(b),limit)*4)return delta>limit;
    const parts=[a,b,limit].map(x=>{
      const [v,e]=String(x).split("e");
      const decimals=(v.split(".")[1]||"").length;
      return [BigInt(v.replace(".","")),Number(e||0)-decimals];
    });
    const min=Math.min(...parts.map(x=>x[1]));
    const [x,y,z]=parts.map(([v,e])=>v*10n**BigInt(e-min));
    return (x<y?y-x:x-y)>z;
  }
  function compare(d,atol) {
    ensure(Number.isFinite(atol)&&atol>=0,"容差应非负。");
    const ref=d?.R;
    ensure(Array.isArray(ref?.tokens)&&ref.tokens.length>0,"R 缺少目标 token。");
    const n=ref.tokens.length;
    const identity=["sample","input_id","tokenizer","score"];
    for(const role of roles) {
      const row=d[role];
      ensure(row&&typeof row==="object",role+" 记录缺失，不能拆出四项。");
      for(const k of identity)ensure(typeof row[k]==="string"&&row[k].trim()&&row[k]===ref[k],role+" · "+k+" 不一致或缺失。");
      for(const k of ["positions","tokens","mask","versions","state","routes","logp"])
        ensure(Array.isArray(row[k])&&row[k].length===n,role+" · "+k+" 长度错误。");
      for(let i=0;i<n;i++){
        const stop=reason=>{throw Error(`${role} · 第 ${i+1} 行，位置 ${ref.positions[i]} · ${reason}`);};
        for(const k of ["positions","tokens","mask"]){
          if(!Number.isSafeInteger(row[k][i])||row[k][i]<0||row[k][i]!==ref[k][i])stop(k+" 错位");
        }
        if(ref.mask[i]>1)stop("mask 只能是 0 或 1");
        if(i>0&&ref.positions[i]!==ref.positions[i-1]+1)stop("位置不连续");
        for(const k of ["routes","versions","state"])
          if(typeof row[k][i]!=="string"||!row[k][i].trim())stop(k+" 缺失");
        if(row.routes[i]!==ref.routes[i])stop("逻辑专家路由不同，恢复该段原始选择再比较");
        if(role!=="C"&&row.versions[i]!==ref.versions[i])stop("源检查点不一致");
        if(role==="C"&&row.versions[i]!==row.versions[0])stop("C 必须使用统一的当前版本");
        if(role==="M"&&row.state[i]!==ref.state[i])stop("M 未复现 R 的缓存状态");
        if((role==="C"||role==="F")&&row.state[i]!=="fresh:"+row.versions[i])stop("F 和 C 要从头重算历史");
        if(!Number.isFinite(row.logp[i])||row.logp[i]>0)stop("logp 无效或候选支持集不一致");
      }
    }
    const rows=ref.positions.map((position,i)=>{
      const diff=pairs.map(([a,b])=>d[b].logp[i]-d[a].logp[i]);
      return {i,position,diff,active:!!ref.mask[i],exceeds:exceeds(ref.logp[i],d.M.logp[i],atol)};
    });
    const active=rows.filter(x=>x.active),bad=active.filter(x=>x.exceeds);
    ensure(active.length,"没有有效监督目标。");
    const stats=pairs.map((_,i)=>{
      const errors=active.map(x=>x.diff[i]),abs=errors.map(Math.abs);
      return {mean:sum(abs)/active.length,signed:sum(errors)/active.length,p95:percentile(abs,95),max:percentile(abs,100)};
    });
    return {rows,active,bad,stats};
  }
  const faults={baseline:"A4 · 两处超限",clean:"同状态通过",route:"路由错位",state:"旧缓存丢失",token:"目标 ID 不同",offset:"位置缺口"};
  function example(id){
    const d=JSON.parse(JSON.stringify(data.trajectory));
    if(id==="clean")d.M.logp=[...d.R.logp];
    if(id==="route")d.M.routes[3]="3,5";
    if(id==="state")d.M.state[3]="fresh:v41";
    if(id==="token")d.M.tokens[3]=56;
    if(id==="offset")roles.forEach(k=>d[k].positions[3]=9);
    return d;
  }
  const fmt=x=>Math.abs(x)>0 && (Math.abs(x)<.00001||Math.abs(x)>10000)?x.toExponential(3):x.toFixed(5);
  const sign=x=>(x>0?"+":"")+fmt(x);
  window.LabModel.parity={compare,exceeds,example};
  window.Labs.mounts.parity=ctx=>{
    const {root,heading,card,tiles,group,mark,grid,message,buttons,chapter,hop,download}=ctx;
    const $=q=>root.querySelector(q);
    root.innerHTML=heading("parity","先证明是同一个目标、同一条历史和同一份路由，再看动作 logprob 的差值。选择故障样例，或导入自己的四份打分。")+
      card("四份记录能否比较",group("fault",Object.entries(faults),ctx.s.fault)+
      `<div class="lx-actions"><label class="lx-file">导入轨迹 JSON<input type="file" accept=".json" data-capture></label><button data-template>下载 A4 模板</button><button data-metrics>导出诊断</button></div>
       <div class="lx-fields">${ctx.field(ctx.s,"atol","同状态绝对误差预算 / nat")}<label>查看位置<input type="number" data-pos min="0" step="1"></label></div>
       <div class="pr-status" role="status"></div><div class="pr-summary"></div>
       <details><summary>记录格式与比较条件</summary>
       <p>与第 19E 章的 compare_trajectory.py 共用格式。R 为原始生成，M 同版本同缓存，F 按生成版本重建，C 按统一当前版本重建。四者都用固定目标与路由，C 仍受历史路由约束。</p>
       <p>每份含 sample、input_id、tokenizer、score 和等长数组 positions、tokens、mask、routes、versions、state、logp。位置连续，掩码为 0 或 1，分数采用自然对数。F 与 C 的状态写作 fresh:版本。比较器核对记录的标识，实际张量和路由需另取证。拿不到 M 时只能报合并差，不能把 F 复制给 M。</p>
       <p>文件仅在当前页面内存分析，最大 12 MiB。切换内置样例或刷新会清除导入内容。参数链接不携带文件。可用 python3 scripts/training_lab.py --export binary-6.json 生成第二组对照。</p></details>`,"A4 为教学记录 [D]")+
      '<div class="pr-content"></div>'+
      card("比较器能定位到哪一层",`<p>先把第一处异常收窄到目标位置，再对照输入行、旋转前后、稀疏选择、专家输出和词表投影。只有动作分数时，不能由一个差值猜出异常算子。</p>
        <div class="lx-links">${chapter("19E","完整核验流程")}${chapter("19D","版本与路由")}${chapter("附录D","故障 D11")}${hop("pipeline","追踪一条梯度")}</div>`);
    let current=ctx.memory.files.trace||example(ctx.s.fault),external=!!ctx.memory.files.trace,result,invalidUpload="";
    function detail(){
      const i=Math.min(ctx.s.token,result.rows.length-1), row=result.rows[i],ref=current.R, position=row.position;
      const scores=roles.map(k=>current[k].logp[i]);
      const summary=roles.map((role,j)=>[role,current[role].versions[i],current[role].state[i],fmt(scores[j])]);
      const max=Math.max(...row.diff.map(Math.abs),1e-10);
      const ratio=Math.exp(row.diff[3]);
      $(".pr-row").innerHTML=`<div class="lx-cardline"><h2>位置 ${position} · ID ${ref.tokens[i]}</h2><div class="lx-actions"><button data-row-prev ${i?"":"disabled"}>上一位</button><button data-row-next ${i<result.rows.length-1?"":"disabled"}>下一位</button></div></div>
        <div class="pr-versions">${result.rows.slice(Math.max(0,i-4),i+5).map(({i:j,position})=>
          `<button type="button" data-route="${j}" aria-pressed="${i===j}"><small>位置 ${position}</small><b>${esc(ref.versions[j])}</b><span>${esc(ref.routes[j])}</span></button>`).join("")}</div>
        <p>${row.active?row.exceeds?"参与监督，M−R 超限":"参与监督，M−R 在预算内":"该位置被屏蔽，保留输入历史，不计入验收"}。输入行的逻辑专家标识为 <code>${esc(ref.routes[i])}</code>。</p>
        ${grid(["记录","版本","前缀状态","logprob"],summary)}
        <div class="pr-deltas">${labels.map((label,j)=>`<div><span>${label}</span><div><i style="width:${Math.abs(row.diff[j])/max*50}%;${row.diff[j]<0?"right":"left"}:50%"></i></div><b>${sign(row.diff[j])}</b></div>`).join("")}</div>
        <small>本位置按最大绝对差缩放，零点在中间。前三项之和等于总差，归因依赖替换顺序。</small>
        ${message(`总概率比 exp(C−R) = ${Number.isFinite(ratio)?fmt(ratio):"超出浮点范围"}。只对 M−R 应用误差预算。选中词的差不能代替全词表 KL。`)}`;
      buttons($(".pr-row"),"data-route",v=>select(+v));
      $("[data-row-prev]").onclick=()=>select(i-1);
      $("[data-row-next]").onclick=()=>select(i+1);
      $("[data-pos]").value=position;
      const selected=$(".pr-strip button[aria-pressed=true]");
      const strip=$(".pr-strip");
      if(selected)strip.scrollLeft=selected.offsetLeft-strip.offsetLeft-strip.clientWidth/2+selected.offsetWidth/2;
    }
    function select(i){
      if(!result||i<0||i>=result.rows.length)return;
      ctx.commit({token:i});drawStrip();detail();
    }
    function drawStrip(){
      const count=result.rows.length, start=Math.max(0,Math.min(ctx.s.token-24,count-50));
      const rows=result.rows.slice(start,start+50);
      const max=result.stats[0].max||1;
      $(".pr-strip").innerHTML=rows.map(r=>`<button type="button" data-token="${r.i}" aria-pressed="${ctx.s.token===r.i}" data-kind="${!r.active?"masked":r.exceeds?"bad":"ok"}" title="位置 ${r.position} · M−R ${sign(r.diff[0])}">
        <span>${r.position}</span><b>${!r.active?"—":r.exceeds?"超":"✓"}</b><i style="height:${r.active?Math.min(38,38*Math.abs(r.diff[0])/max):0}px"></i></button>`).join("");
      buttons($(".pr-strip"),"data-token",v=>select(+v));
    }
    function ageStudy(){
      const versions=current.R.versions;
      if(![...versions,current.C.versions[0]].every(v=>/^v\d{1,8}$/.test(v)))return;
      const age=versions.map(v=>Number(current.C.versions[0].slice(1))-Number(v.slice(1)));
      const host=$(".pr-age");
      const render=()=>{
        const active=result.active.filter(x=>age[x.i]>=0&&age[x.i]<=ctx.s.age);
        const retained=age.filter(v=>v>=0&&v<=ctx.s.age).length;
        host.querySelector(".pr-age-result").innerHTML=tiles([["未来版本",age.filter(v=>v<0).length],["在年龄范围内",retained+" / "+age.length],["再与原掩码取交集",active.length]])+
          message(`演算按版本编号之差计龄，前 ${Math.min(age.length,12)} 个位置为 [${age.slice(0,12).join(", ")}]。改变阈值不改原始监督掩码和上方验收结果。${active.length?"":"没有目标留下，不能做损失均值。"}`);
      };
      host.innerHTML=card("分段陈旧度与监督掩码",ctx.fields(ctx.s,[["age","演练允许的最大年龄 / 更新步"]])+'<div class="pr-age-result"></div>',"独立推演，不回写样本");
      host.querySelector("input").oninput=e=>{if(e.target.value&&e.target.validity.valid){ctx.commit({age:+e.target.value});render();}};
      render();
    }
    function failure(reason){
      result=null;$(".pr-content").replaceChildren();$(".pr-summary").replaceChildren();
      $(".pr-status").innerHTML=message("不可比较 · "+reason,"error");
      $("[data-metrics]").disabled=true;$("[data-pos]").disabled=true;
    }
    function run(){
      mark(root,"fault",external||invalidUpload?"":ctx.s.fault);
      if(invalidUpload){failure(invalidUpload);return;}
      if (!$("[data-param=atol]").validity.valid || !$("[data-param=atol]").value) {failure("请修正误差预算。");return;}
      try{result=compare(current,ctx.s.atol);}catch(e){failure(e.message);return;}
      const {rows,active,bad,stats}=result;
      const name=external?"导入记录":"教学样例";
      $(".pr-status").innerHTML=message(`${name} · ${bad.length?"同状态误差超限，首个异常在位置 "+bad[0].position:"同状态对照通过"}。${current.R.score} · 只覆盖固定的目标序列。`,bad.length?"error":"ok");
      $(".pr-summary").innerHTML=tiles([["参与监督",active.length+" / "+rows.length],["超限数",bad.length],["最大绝对差",fmt(stats[0].max)+" nat"]]);
      $(".pr-content").innerHTML=card("找到首个分歧",`<div class="pr-strip"></div>
        <div class="lx-actions"><button data-first-bad ${bad.length?"":"disabled"}>首个超限</button><button data-next-bad ${bad.length?"":"disabled"}>下一个超限</button></div>
        <small>上方数字是目标位置。— 为屏蔽，超为超限。长序列一次显示最多 50 个位置。</small><div class="pr-row"></div>`)+
        card("只统计参与监督的位置",grid(["差值 / nat","绝对均值","P95 绝对差","最大绝对差","有符号均值"],stats.map((v,j)=>[pairs[j],fmt(v.mean),fmt(v.p95),fmt(v.max),fmt(v.signed)]))+
        "<p>正负误差可以抵消。百分位按最近秩计算，小样本的 P95 可能就是最大值。</p>")+
        '<div class="pr-age"></div>';
      $("[data-metrics]").disabled=false;
      const pos=$("[data-pos]");pos.disabled=false;pos.min=rows[0].position;pos.max=rows.at(-1).position;
      pos.onchange=()=>{if(pos.value&&pos.validity.valid)select(+pos.value-rows[0].position);else pos.reportValidity();};
      $("[data-first-bad]").onclick=()=>select(bad[0].i);
      $("[data-next-bad]").onclick=()=>select((bad.find(r=>r.i>ctx.s.token)||bad[0]).i);
      select(Math.min(rows.length-1,ctx.s.token));ageStudy();
    }
    buttons(root,"data-fault",fault=>{invalidUpload="";external=false;delete ctx.memory.files.trace;current=example(fault);
      ctx.commit({fault,token:3});run();});
    $("[data-param=atol]").oninput=e=>{
      if(!e.target.value||!e.target.validity.valid){failure("请填写非负有限的误差预算。");return;}
      ctx.commit({atol:+e.target.value});run();
    };
    $("[data-template]").onclick=()=>download("trajectory.json",data.trajectory);
    $("[data-metrics]").onclick=()=>{if(result)download("trajectory-report.json",{
      source:external?"import":"demo",atol:ctx.s.atol,total:result.rows.length,active:result.active.length,exceeded:result.bad.length,
      first:result.bad[0]?.position??null,stats:Object.fromEntries(pairs.map((k,i)=>[k,result.stats[i]]))});};
    $("[data-capture]").onchange=async e=>{
      const f=e.target.files[0];if(!f)return;
      try {
        ensure(f.size<=12*1024*1024,"文件过大，请截取完整且对齐的窗口。");
        const d=JSON.parse(await f.text()), test=compare(d,ctx.s.atol);
        invalidUpload="";current=ctx.memory.files.trace=d;external=true;
        ctx.commit({token:(test.bad[0]||test.active[0]).i});run();
      }catch(error){
        invalidUpload=error instanceof SyntaxError?"JSON 解析失败。":error.message;
        delete ctx.memory.files.trace;run();
      }
      e.target.value="";
    };
    run();
  };
})();
