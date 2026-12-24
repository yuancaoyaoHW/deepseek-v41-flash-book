// Local benchmark capture reader. Import files stay in memory and never enter shared links.
(() => {
  "use strict";
  const {ensure,num,pct,esc,normalize,devices,budget,bytes,data,GiB}=window.LabModel;
  const positive=(v,name,zero=false,integer=false)=>{
    ensure(Number.isFinite(v)&&(zero?v>=0:v>0)&&(!integer||Number.isSafeInteger(v)),name+" 数值无效");
    return v;
  };
  function parse(raw){
    ensure(raw.length<=12*1024*1024,"文件过大，请拆分为 12 MiB 以内的窗口。");
    const rows=[];
    raw.split(/\r?\n/).forEach((line,i)=>{
      if(!line.trim())return;
      let row;
      try {row=JSON.parse(line);}catch(_){throw Error("第 "+(i+1)+" 行不是完整 JSON。");}
      ensure(row && typeof row==="object" && !Array.isArray(row),"第 "+(i+1)+" 行需要 JSON 对象");
      rows.push(row);
    });
    ensure(rows.length,"缺少有效数据行。");
    return rows;
  }
  function sweep(r,acceptance){
    const cp=positive(r.cp,"cp",false,true), out={};
    if("prefill_window_steps" in r){
      const steps=positive(r.prefill_window_steps,"prefill steps",false,true), seconds=positive(r.prefill_window_seconds,"seconds");
      out.prefill=positive(r.prefill_window_tokens,"prefill tokens",false,true)/seconds/cp;
      out.pStep=seconds*1000/steps;
    }
    if("decode_avg_sps" in r){
      ensure(r.mtp_varlen===false,"固定宽度换算要求 mtp_varlen=false。变长验证请导入实际服务事件。");
      const b=positive(r.decode_num_requests,"decode_num_requests",false,true),k=positive(r.nextn,"nextn",true,true);
      const sps=positive(r.decode_avg_sps,"decode_avg_sps");
      out.step=1000/sps;
      out.user=sps*(1+k*acceptance/100); out.decode=out.user*b/cp;
      out.full=sps*(1+k)*b/cp;
    }
    ensure(Object.keys(out).length,"缺少完整的 Prefill 或 Decode 窗口。");
    ensure(Object.values(out).every(Number.isFinite),"换算结果超出数值范围");
    return out;
  }
  function serve(rows,ms,ttft,gap){
    const ids=new Set(),first=[],itl=[],tpot=[],endToEnd=[];
    let good=0,goodTokens=0,tokens=0,timeouts=0;
    rows.forEach((r,i)=>{
      const pre="第 "+(i+1)+" 行 · ";
      ensure((typeof r.id==="string"&&r.id.trim()||Number.isSafeInteger(r.id))&&!ids.has(r.id),pre+"请求 ID 缺失或重复");
      ids.add(r.id);
      ensure(Number.isFinite(r.start_ms)&&Number.isFinite(r.end_ms)&&0<=r.start_ms&&r.start_ms<=r.end_ms&&r.end_ms<=ms,pre+"请求跨出观察窗或起止时间无效");
      ensure(["ok","timeout","error"].includes(r.status)&&Array.isArray(r.events),pre+"需要状态与事件数组");
      let last=r.start_ms,count=0,slowest=0;
      const gaps=[];
      r.events.forEach((e,j)=>{
        ensure(Array.isArray(e)&&e.length===2&&Number.isFinite(e[0])&&last<=e[0]&&e[0]<=r.end_ms,pre+"事件次序或时间有误");
        count+=positive(e[1],pre+"事件增量",false,true);
        if(j){gaps.push(e[0]-last);slowest=Math.max(slowest,e[0]-last);}
        last=e[0];
      });
      if(r.status!=="ok"){timeouts+=Number(r.status==="timeout");return;}
      ensure(count,pre+"成功请求没有有效事件");
      const one=r.events[0][0]-r.start_ms;
      first.push(one);gaps.forEach(t=>itl.push(t));endToEnd.push(r.end_ms-r.start_ms);
      if(count>1)tpot.push((r.end_ms-r.events[0][0])/(count-1));
      tokens+=count;
      if(one<=ttft&&slowest<=gap){good++;goodTokens+=count;}
    });
    return {first,itl,tpot,endToEnd,tokens:tokens*1000/ms,good:good*1000/ms,goodTokens:goodTokens*1000/ms,
      success:first.length,timeouts,errors:rows.length-first.length-timeouts,n:rows.length};
  }
  // Only a scalar, reproducible subset crosses labs. Never turn a measured point
  // into a baseline for a different EP group or attach the source JSON to a URL.
  function measurement(row,value){
    const {sizes,valid}=window.LabModel;
    if(!value.step||!valid("observedMs",value.step)||row.mtp_varlen!==false||row.cp!==1||row.nextn!==3||
       row.context_length!==131072||!valid("b",row.decode_num_requests)||
       !sizes.includes(row.ep_size)||(row.dp_size!=null&&row.dp_size!==row.ep_size))return null;
    const patch={ctx:row.context_length,b:row.decode_num_requests,cp:1,dp:row.ep_size,ep:row.ep_size,
      nextn:3,variable:false,observedMs:value.step,measure:0,compareMs:0};
    if(row.cached_tokens!=null||row.non_cached_tokens!=null){
      const cached=row.cached_tokens??row.context_length-row.non_cached_tokens;
      if(!Number.isSafeInteger(cached)||cached<0||cached>row.context_length||
          (row.non_cached_tokens!=null&&cached+row.non_cached_tokens!==row.context_length))return null;
      patch.hit=cached*100/row.context_length;
      patch.scene=cached?"hit":"cold";
    }
    if(row.num_extra_experts!=null){
      if(!valid("redundant",row.num_extra_experts))return null;
      patch.redundant=row.num_extra_experts;
    }
    return patch;
  }
  const runKeys=["model_name","context_length","ep_size","dp_size","cp","nextn","mtp_varlen","decode_num_requests",
    "prefill_batch_size","num_extra_experts","dflash_num_extra_experts","yoco_clip","non_cached_tokens","cached_tokens",
    "prefill_num_requests","prompt_mode","profile","sampler_force_topk","num_nodes","device","dtype","backend","model_revision"];
  const different=(a,b)=>runKeys.filter(k=>a[k]!==b[k]);
  window.LabModel.benchmark={parse,sweep,serve,measurement,different};
  function measurements(ctx){
    const {root,card,message,grid,buttons,download,src,chapter,tiles,hop}=ctx;
    const box=document.createElement("div");
    box.className="bench-data";
    const example=ctx.memory.files.bench||{mode:"decode",raw:[data.labInputs.decode,""],index:[0,0],params:[1000,150,50]};
    ctx.memory.files.bench=example;
    box.innerHTML=card("导入两次运行，比较同一个窗口",
      `<div class="lx-actions"><button data-example="decode">步速样例</button><button data-example="stream">流式样例</button>
      <button data-template>下载当前格式</button><button data-clear>清除两组</button></div>
      <p class="lx-sub">本地解析 DeepInfer 的 Prefill / 固定 nextn Decode JSONL，或本书的流式事件 JSONL。每行一条记录，自动识别。每次导入不超过 12 MiB。可只填 A。</p>
      <div class="lx-two">${["A","B"].map((k,i)=>`<div><div class="lx-cardline"><b>运行 ${k}</b><label class="lx-file">选取 JSONL<input type="file" data-read="${i}" accept=".jsonl,.txt,.json"></label></div>
      <textarea data-run="${i}" aria-label="运行 ${k} 的 JSONL" autocomplete="off" rows="4" placeholder="粘贴原始记录"></textarea><div data-picker="${i}"></div></div>`).join("")}</div>
      <div class="lx-fields">${["观察窗 ms","TTFT 上限 ms","最长事件间隔 ms"].map((t,i)=>`<label>${t}<input data-limit="${i}" type="number" min="${i?0:1}" value="${example.params[i]}" step="any"></label>`).join("")}
      ${ctx.field(ctx.s,"acceptance","草稿接受比例 %")}</div>
      <div class="lx-actions"><button class="lx-primary" data-readout>重新计算</button><button data-report>导出汇总</button></div><div data-analysis aria-live="polite"></div>
      <details><summary>字段、分母与适用条件</summary><p>步速行需要 cp，解码还需 decode_avg_sps、decode_num_requests、nextn、mtp_varlen=false。预填充用 prefill_window_steps、prefill_window_tokens、prefill_window_seconds。每用户速度 = SPS × (1 + nextn × 假设接受比例)，每卡乘请求数再除以 CP。每行是一个独立测点。</p>
      <p>服务行需 id、start_ms、end_ms、status、events。事件为 [相对窗口起点的毫秒，新到 token 数]。成功、超时、失败分别为 ok、timeout、error。仅成功项进时延分布，按最近秩算分位数。ITL 取非空事件间隔，TPOT 用结束到首段的差除以总数减一。达标要求 TTFT 与每个后续间隔均不过限，分母为整个观察窗。</p>
      <p>导入时自行去除敏感内容。当前标签页内可返回继续分析，刷新时清空。${src("DeepInfer","examples/benchmark.py#L394-L420","原始字段")} · ${chapter("15B","基准复现")}</p></details>`,"本地 JSONL · 不上传");
    root.append(box);
    const $=q=>box.querySelector(q), output=$("[data-analysis]");
    let summary=null;
    const fields=[...box.querySelectorAll("textarea")];
    const load=()=>fields.forEach((t,i)=>t.value=example.raw[i]);
    function run(){
      summary=null;
      $("[data-report]").disabled=true;
      try {
        const a=$("[data-param=acceptance]");
        ensure(a.value&&a.validity.valid,"请核对接受比例。");ctx.commit({acceptance:+a.value});
        const inputs=[];
        fields.forEach((el,i)=>{
          const picker=$('[data-picker="'+i+'"]');
          picker.replaceChildren();
          if(!el.value.trim()){ensure(i!==0,"先提供运行 A。");return;}
          const rows=parse(el.value),stream="events" in rows[0];
          example.mode=stream?"stream":"decode";
          ensure(!i||stream===inputs[0].stream,"两次运行的记录类型不同。");
          ensure(rows.every(r=>("events" in r)===stream),"单个文件不能混合两种口径。");
          if(stream){
            const limits=[...box.querySelectorAll("[data-limit]")].map(e=>{
              ensure(e.value&&e.validity.valid,"请检查观察窗和时延上限。");return +e.value;
            });
            example.params=limits;
            inputs.push({stream,value:serve(rows,...limits)});
          }else{
            const n=Math.min(example.index[i],rows.length-1);
            if(rows.length>1){
              picker.innerHTML=`<label>选择测点（共 ${rows.length} 行）<input type="number" min="1" max="${rows.length}" value="${n+1}"></label>`;
              picker.querySelector("input").onchange=e=>{if(e.target.value&&e.target.validity.valid){example.index[i]=+e.target.value-1;run();}};
            }
            inputs.push({stream,row:rows[n],index:n+1,value:sweep(rows[n],+a.value)});
          }
        });
        const labels=["运行 A","运行 B"].slice(0,inputs.length);
        const report=inputs.map(x=>x.value),first=inputs[0];
        let html="";
        if(first.stream){
          const row=(name,key)=>[name,...report.map(r=>num(r[key]))];
          html=grid(["窗口",...labels],[row("到达数","n"),row("成功","success"),row("超时","timeouts"),row("失败","errors"),row("输出 tok/s","tokens"),row("达标请求/s","good"),row("达标 tok/s","goodTokens")])+
            grid(["延迟 ms","样本数","P50","P95","P99"],inputs.flatMap(({value:v},i)=>[["TTFT",v.first],["ITL",v.itl],["TPOT",v.tpot],["E2E",v.endToEnd]].map(([k,x])=>[labels[i]+" "+k,x.length,...[50,95,99].map(n=>pct(x,n))])))+
            message("TTFT、TPOT、E2E 按请求统计，ITL 按相邻事件统计。多 token 的包不补零间隔。比较前需确认同任务、负载和观察窗。");
          summary={mode:"stream",limits:example.params,results:report.map(r=>Object.fromEntries(Object.entries(r).map(([k,v])=>[k,Array.isArray(v)?{n:v.length,quantiles:[50,95,99].map(p=>Mpercent(v,p))}:v])))};
        }else{
          const lines=[["P 步时 ms","pStep"],["P 位置/s/卡","prefill"],["D 步时 ms","step"],["满接受 tok/s/卡","full"],["当前假设 tok/s/卡","decode"],["每用户 tok/s","user"]];
          html=grid(["固定窗口",...labels],lines.filter(([,k])=>report.some(r=>r[k]!=null)).map(([label,k])=>[label,...report.map(r=>r[k]==null?"—":num(r[k]))]));
          if(inputs.length===2){
            const mismatch=different(inputs[0].row,inputs[1].row);
            const absent=["model_name","context_length","ep_size"].filter(k=>first.row[k]==null||first.row[k]==="");
            if(report.every(r=>r.prefill)){
              if(first.row.cached_tokens==null&&first.row.non_cached_tokens==null)absent.push("命中或新增长度");
              if(first.row.prefill_batch_size==null)absent.push("prefill_batch_size");
            }
            const k=report.every(r=>r.decode)?"decode":report.every(r=>r.prefill)?"prefill":null;
            html+=message(!k?"两个窗口没有可比指标。":mismatch.length?"条件不同，不能直接归因 · "+mismatch.join("、"):
              absent.length?"缺少运行身份，暂不报倍率 · "+absent.join("、"):
              `B / A 的${k==="decode"?"有效解码":"预填充"}速率为 ${num(report[1][k]/report[0][k],3)}×。仍须复核设备、路由与实际精度。`,mismatch.length||absent.length?"warn":"");
          }
          html+=`<div class="lx-actions">${inputs.map(({row,value},i)=>measurement(row,value)?
            `<button data-use-point="${i}">把 ${labels[i]} 带入 Roofline</button>`:"").join("")}</div>`+
            `<small>只带入 CP1、128K、固定 3 个草稿、已知且支持的 EP=DP 测点。保留并行组及已知的命中长度、冗余数。设备、ENP 和互联域需手工核实。导入步时不自动参与 Lab 6 的倍率计算。${hop("whatif","检验步时假设")}</small>`;
          summary={mode:"sweep",acceptance:+a.value,selected:inputs.map(i=>i.index),results:report};
        }
        output.innerHTML=html;
        buttons(output,"data-use-point",i=>{
          root.dispatchEvent(new CustomEvent("lab-point",{detail:inputs[i]}));
        });
        $("[data-report]").disabled=false;
      }catch(e){output.innerHTML=message(e.message,"error");}
    }
    const Mpercent=window.LabModel.percentile;
    function input(i,str){
      example.raw[i]=str;example.index[i]=0;load();run();
    }
    fields.forEach((t,i)=>t.onchange=()=>input(i,t.value));
    buttons(box,"data-example",k=>{example.mode=k;example.raw=[data.labInputs[k],""]; example.index=[0,0]; load();run();});
    box.querySelectorAll("[data-read]").forEach((el,i)=>el.onchange=async()=>{
      const f=el.files[0];if(!f)return;
      try{ensure(f.size<=12*1024*1024,"请拆分超过 12 MiB 的文件。");input(i,await f.text());}
      catch(e){summary=null;$("[data-report]").disabled=true;output.innerHTML=message(e.message,"error");}
      el.value="";
    });
    box.querySelectorAll("[data-limit],[data-param]").forEach(el=>el.oninput=run);
    $("[data-report]").onclick=()=>{if(summary)download("benchmark-summary.json",summary);};
    $("[data-template]").onclick=()=>download(example.mode+".jsonl",data.labInputs[example.mode],"application/x-ndjson");
    $("[data-clear]").onclick=()=>{example.raw=["",""];example.index=[0,0];load();run();};
    $("[data-readout]").onclick=run;load();run();
  }

  window.Labs.mounts.roofline=ctx=>{
    const {root,heading,card,hop,tiles,message,perfLab}=ctx;
    perfLab(root);
    root.querySelector(".lab-header").outerHTML=heading("roofline","从固定版本曲线选点，检查组数、实际并发和最忙卡显存。下方支持导入两次运行的原始记录。")+
      '<div class="lx-actions"><button data-scroll="meas">导入 JSONL</button><button data-scroll="roof">检验 Roofline</button></div>';
    const f=k=>root.querySelector('[data-field="'+k+'"]');
    const plan=root.querySelector('[data-widget="perf-plan"]');
    const roof=root.querySelector('[data-widget="perf-roof"]');
    const report=document.createElement("div");
    plan.after(report);
    const measured=document.createElement("div");
    roof.after(measured);
    const map={"rf-hw":"hw","rf-min":"planFloor","rf-io":"planIO","rf-hit":"hit","rf-target":"planRate","rf-util":"planUtil","rf-bd":"planBatch","rf-max":"planCeiling"};
    const apply=(k,v)=>{const el=f(k);el.value=v;el.dispatchEvent(new Event("input",{bubbles:true}));};
    let fromLog=ctx.s.observedMs>0;
    function linkRoof(b){
      const s=ctx.s;
      if(![...f("roof-batch").options].some(o=>+o.value===b))f("roof-batch").add(new Option(String(b),String(b)));
      const device=s.hw==="ascend"?s.precision==="bf16"?"432,4":"865,4":s.precision==="bf16"?"2250,8":"4500,8";
      apply("roof-device",device);apply("roof-batch",b);apply("traffic",s.extra);
      showMeasured();
    }
    function showMeasured(){
      const s=ctx.s,b=+f("roof-batch").value;
      measured.innerHTML=message(`第 15 章的敏感性模型固定 128K、每请求 4 个验证位置。仅计算选定子集，换参照精度不改布局。当前 Roofline 并发 ${b}。`+
        (fromLog&&s.observedMs?`导入 DP${s.dp} / EP${s.ep} 步时 ${num(s.observedMs,3)} ms。理想下界与实测之差不能直接认定为通信开销。`:""));
    }
    function sync(adopt){
      const patch={};
      for(const [k,v] of Object.entries(map)){
        if(!f(k).value||!f(k).validity.valid){report.innerHTML=message("输入未完成，暂停容量联算。","warn");return;}
        patch[v]=k==="rf-hw"?f(k).value:+f(k).value;
      }
      if(patch.hw!==ctx.s.hw){patch.hbm=patch.hw==="ascend"?128:167.64;patch.host=patch.hw==="sm100";patch.measure=0;fromLog=false;}
      const machine=data.pareto[patch.hw];
      const d=machine.decode.filter(r=>(!patch.planBatch||r[0]===patch.planBatch)&&r[1]>=patch.planFloor).sort((a,b)=>b[2]-a[2])[0];
      const p=machine.prefill.find(r=>!patch.planCeiling||r[1]<=patch.planCeiling);
      if(!d||!p){ctx.commit(patch);if(adopt)linkRoof(ctx.s.b);report.innerHTML=message("当前没有满足筛选的测点。下方只保留独立理论参照。","warn");return;}
      if(adopt){patch.b=d[0];patch.observedMs=0;}
      if(adopt&&patch.planFloor<=400&&patch.planFloor%5===0&&+f("floor").value!==patch.planFloor)
        apply("floor",patch.planFloor);
      ctx.commit(patch);
      const s=ctx.s,point=normalize({...s,b:d[0],dp:64,ep:64,enp:64,cp:1,domain:64,ctx:131072,fp4:true,reuse:true,ced:true,swa:true,
        host:s.hw==="sm100",nextn:3,variable:false,acceptance:75,inv:false,redundant:64,keep:140,rollback:0,skew:0,share:0,shortPct:0,precision:"fp8"});
      const memory=budget(point),diff=Object.keys(point).filter(k=>point[k]!==s[k]);
      const groups=Math.ceil(s.planRate/(d[2]*64*s.planUtil/100)), concurrency=s.planRate/((s.planFloor||d[1])*groups*64);
      const low=concurrency<d[0],over=memory.total>s.hbm*GiB;
      report.innerHTML=card("配卡后再做两次检查",
        tiles([["所选 D 点",d[0]+" 条 / 卡",devices[s.hw]+" · 单域 EP64"],["业务并发",num(concurrency)+" 条 / 卡","按速度下限或候选速度"],["测点显存预算",bytes(memory.total),"含预留 · 上限 "+num(s.hbm)+" GiB"]])+
        message((over?"测点显存超过预算。":"测点显存暂未超过预算。")+(low?"业务并发不能填满此点，取整卡数须复测。":"继续检查真实等待与尾部。")+
          (diff.length?"曲线固定 128K、nextn=3、75% 接受率和 EP64，与当前部分实验参数不同。":"图上读数不能代替真实负载。"),over?"error":low?"warn":"")+
        `<div class="lx-actions"><button data-adopt-point>用测点配置检查显存 →</button>${hop("whatif","保留当前设置做对照")}</div>`,"D 池 · 参考曲线");
      report.querySelector("[data-adopt-point]").onclick=()=>{ctx.commit({...point,observedMs:0,measure:0,compareMs:0});ctx.go("kvcalc");};
      if(adopt){fromLog=false;linkRoof(d[0]);}
    }
    for(const [k,v] of Object.entries(map))f(k).value=ctx.s[v];
    apply("rf-min",ctx.s.planFloor);
    apply("floor",Math.min(400,Math.round(ctx.s.planFloor/5)*5));
    sync(false);linkRoof(ctx.s.b);
    let syncingImport=false;
    plan.addEventListener("input",()=>sync(!syncingImport));
    plan.addEventListener("click",e=>{if(e.target.closest("[data-plan]"))sync(true);});
    f("floor").addEventListener("input",e=>{
      if(!e.isTrusted)return;
      f("rf-bd").value=0;apply("rf-min",f("floor").value);
    });
    roof.addEventListener("input",e=>{
      if(!e.isTrusted)return;
      const key=f("roof-device").value;
      const hw=key.endsWith(",4")?"ascend":"sm100";
      ctx.commit({b:+f("roof-batch").value,extra:+f("traffic").value,precision:["2250,8","432,4"].includes(key)?"bf16":"fp8"});
      if(ctx.s.hw!==hw){apply("rf-hw",hw);}
      showMeasured();
    });
    roof.addEventListener("click",e=>{if(e.target.closest("[data-traffic]"))ctx.commit({extra:+f("traffic").value});});
    measurements(ctx);
    const jump=()=>roof.scrollIntoView({block:"start",behavior:"instant"});
    root.querySelector('[data-scroll="meas"]').onclick=()=>root.querySelector(".bench-data").scrollIntoView({block:"start"});
    root.querySelector('[data-scroll="roof"]').onclick=jump;
    const track=e=>{
      // Re-run the independent curve planner after importing a workload.
      const patch=measurement(e.detail.row,e.detail.value);
      ctx.commit(patch);
      f("rf-hit").value=ctx.s.hit;
      syncingImport=true;
      try{apply("rf-hit",ctx.s.hit);}finally{syncingImport=false;}
      fromLog=true;
      linkRoof(ctx.s.b);
      jump();
    };
    root.addEventListener("lab-point",track);
    return ()=>root.removeEventListener("lab-point",track);
  };
})();
