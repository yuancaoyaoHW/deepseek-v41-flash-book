(() => {
  "use strict";
  const {num, GiB, bytes, budget,normalize, defaults,devices, point}=window.LabModel;
  const quick=[["hw","平台",devices],["ctx","上下文 / 位置"],["b","每个 DP 副本请求数"],["hbm","单卡 GiB"],
    ["dp","DP"],["cp","CP"],["ep","EP"],["enp","ENP"]];
  const format=v=>bytes(Math.abs(v));
  const delta=(v,fmt=format)=>v===0?"相同":(v>0?"+":"−")+fmt(Math.abs(v));
  const chip=(data,value,label)=>`<button type="button" data-${data}="${value}">${label}</button>`;
  function stacked(r,s) {
    const part=(n,w,i)=>`<span title="${n}" style="width:${w*100}%;--i:${i}"></span>`;
    const scale=Math.max(s.hbm*GiB,r.total);
    return `<div class="mem-label"><b>最忙卡　${bytes(r.total)}</b><span>预算 ${num(s.hbm)} GiB · 含 ${num(s.reserve)} GiB 余量</span></div>
      <div class="mem-stack" role="img" aria-label="最忙卡各部分的容量占比">
      ${r.parts.map(([n,v],i)=>part(n+" "+bytes(v),v/scale,i)).join("")}
      <b style="left:${s.hbm*GiB/scale*100}%"></b></div>
      <div class="mem-key">${r.parts.map(([n,v],i)=>`<div><i style="--i:${i}"></i>${n}<b>${bytes(v)}</b></div>`).join("")}</div>`;
  }
  const sourceLinks=({src,chapter})=>`<div class="lx-links">${src("DeepInfer","deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L85-L120","KV 格式")}
    ${src("DeepInfer","deepinfer/worker/cache_engine.py#L196-L246","状态槽")}
    ${src("DeepInfer","deepinfer/worker/cache_engine.py#L424-L429","全局页对齐")}
    ${src("DeepEP-Ascend","deep_ep/buffers/engram.py#L98-L136","昇腾分片")}
    ${chapter("12","缓存布局")}${chapter("12B","存储与纠删码")}${chapter("15C","容量规划")}</div>`;
  const ranking=(limits)=>limits.map(([name,v])=>`<div class="lx-meter"><span>${name}</span><div><i style="width:${Math.min(100,v*100)}%;background:var(--${v>1?"danger":"guide-teal"})"></i></div><b>${num(v*100,1)}%</b></div>`).join("");
  window.Labs.mounts.kvcalc = ctx=>{
    const {root,heading,card,fields,tiles,grid,message,hop,buttons}=ctx;
    const s=ctx.s;
    root.innerHTML=heading("kvcalc","固定一组请求，分开核对逻辑字节、物理页、每卡分片和整池容量。先看最忙卡，再看谁先用完。")+
      `<section class="lx-card"><div class="lx-cardline"><h2>工作负载与并行组</h2><div class="lx-actions">${chip("kv-example","d","单域 Decode")}${chip("kv-example","p","昇腾 P8")}${chip("kv-example","l","1M 长请求")}</div></div>
      ${fields(s,quick)}<div class="lx-sub">DP 表示独立数据副本，CP 切分同一请求。ENP 超过 DP × CP 时按并行组复制计算。修改数值后按回车或移出输入框。</div>
      <details><summary>峰值、分片与前缀共享</summary>${fields(s,[["shortCtx","短请求长度 / 位置"],["shortPct","每副本短请求 %"],["share","共用完整前缀 %"],["hit","历史命中 %"],["skew","最忙副本增量 %"],["domain","高速域卡数"],
        ["redundant","整组冗余专家下限"],["graph","图池 GiB"],["temp","临时激活 GiB"],["comm","通信 GiB"],["reserve","安全余量 GiB"],["stateRatio","状态槽比例"],["stateCopies","状态池份数"],["nextn","草稿上限"],["rollback","业务回退量"],["keep","保留行数"],
        ["host","主机查表"],["swa","只持久化全局 KV"],["fp4","FP4 主 KV"],["reuse","跨层复用"]])}</details>
      <details><summary>主机、SSD 水位与读带宽</summary>${fields(s,[["cardsPerNode","每主机卡数"],["hostBudget","每主机预算 GiB"],["mm","每 rank 图像池 GiB"],["ec","3FS 纠删码"],
        ["water","存储水位 %"],["quota","每卡逻辑配额 TB"],["nodes","存储机数量"],["rate","全组请求 / 秒"],["storageRate","每机读 GB/s"],["ttl","保留小时数"],["density","新写中唯一比例 %"]])}</details>
      <div class="lx-validation" role="status"></div></section><div class="mem-result"></div>`;
    const result=root.querySelector(".mem-result");
    const draw=()=>{
      const s=ctx.s, r=budget(s);
      if(r.errors.length){result.innerHTML=message(r.errors.join(" "),"error");return;}
      const limit=r.limits.reduce((a,b)=>b[1]>a[1]?b:a);
      const isBound=limit[1]>1;
      const count=r.requests, rank0=r.busiest, maxSeq=r.peakSeq;
      const hbmRows=[
        ["单条长请求净重",num(s.ctx)+" 个位置",bytes(r.net),"不含填充"],
        ["单条长请求对齐后",num(r.pageCount)+" 页",bytes(r.allocated),num(r.page)+" B / 页"],
        ["所有请求",num(count)+" 条",bytes(r.groupNet),num(r.unique)+" 个不同页实例"],
        ["最忙卡",num(rank0)+" 条",bytes(r.page*r.usedPages),num(r.usedPages)+" 页"],
        ["全组 HBM",num(r.world)+" 卡",bytes(r.unique*r.page*s.cp),"含 CP 完整驻留假设"]];
      const generated=s.rate*s.ttl*3600, nodeCapacity=614.6*s.water/100/r.ec;
      const minNodes=Math.max(r.readNodes,r.storageNodes);
      const history=window.LabModel.historicalKV;
      const labels=[...history(68).slice(0,3),...[68,132].flatMap(index=>history(index).slice(3).map(([name,v])=>[name+" · 索引 "+index+" B",v])),["当前推演",r.bpt]];
      result.innerHTML=tiles([["全组请求",num(count),`${r.ranks} 个副本 × ${s.b} 条`],
        ["长请求 KV 净重",bytes(r.net),`${num(r.bpt)} B / token`],
        ["最忙卡预算",bytes(r.total),`最闲 ${bytes(r.leastBytes)} · 平均 ${bytes(r.average)}`],
        ["每副本并发上界",num(maxSeq),`仅显存估计 · 全组 ${num(maxSeq*r.ranks)} 条`]])+
        message(`${limit[0]}占用比例最高，约 ${num(limit[1]*100,1)}%。${isBound?"有资源超出预算，先处理红色项。":"当前估计没有超出四项预算，还需验证实测峰值和时延。"} ${r.notes.join(" ")}`,isBound?"error":"")+
        card("01　显存放在哪里",stacked(r,s)+
          `<p class="lx-sub">${num(r.physical)} 个物理路由槽，按 EP${s.ep} 均分。主表每 rank ${bytes(r.weight)}，${s.host?"驻留主机":"驻留设备"}。每卡状态槽 ${num(Math.floor(s.stateRatio*rank0)+1)} 个 × ${s.stateCopies} 份，每槽 ${num(r.slotBytes)} B。环长 ${r.ring}。按配置表中的 40 + 3 层留窗口，推测开关改变环长。</p>`+
          `<details><summary>查看算式与适用范围</summary>
          <p>主干路由权重以 384 个逻辑专家共 268.95 GiB 估算，按物理槽比例扩展。共享、注意力及其他权重合计暂取 15 GiB。图池、通信、工作区和余量均为可改的教学输入。启动临时聚合、碎片和框架预留需用现场快照校准。</p>
          <p>全局页每 128 个位置分一页，按主记录长度和 128 B 的最小公倍数 ${num(r.pageAlignment)} B 对齐。每个副本仅把设置为共用的完整前缀页计一次。历史命中不自动减少活跃 KV。CP 保守按完整驻留。最忙副本从其余副本借入额外请求，余者尽量均分。所有 rank 的状态池按最忙值预留。并发上界通过二分搜索求得，忽略没有填写的开销。</p>
          <p>CUDA 的主表按 ENP 切分，设备缩放按高速域分片。Ascend 强制设备驻留，表与缩放按 ENP 分片。关闭共享或改精度只估算全局记录的改变，状态池仍用第 12 章布局。用实测替换开销后再做放行判断。</p></details>`,"按设备分解 · [D]")+
        card("02　从每条记录到全组页表",grid(["范围","计数","KV 容量","分配"],hbmRows)+
          `<p>每条记录 ${r.record} B 主 KV + 68 B 索引，每位置 ${r.slots} 条。对齐页长 ${num(r.page)} B。全组 ${num(r.shortCount)} 条短请求（${num(r.shortLength)} 个位置），其余为长请求。短请求数按各副本比例向下取整。每副本共用 ${r.sharedPages} 个完整页，最多共用到最短序列的整页边界。</p><p>长请求新增 ${num(r.fresh)} 行，恢复窗口重放 ${r.replay} 行，编码器执行 ${num(r.work)} 行。重放部分复用已存的全局记录。</p>`+
          grid(["等长外推","B / tok","每请求净重"],labels.map(([l,b])=>[l,num(b,3),bytes(b*s.ctx)]))+
          '<p class="lx-sub">按第 16 章的两种布局假设估计。V4 的 CSA 槽存 528 B 主记录和一条索引，HCA 槽只存主记录。旧模型未必支持所选长度。</p>',"逻辑量与对齐分开")+
        card("03　哪一项先达到上限",ranking(r.limits)+
          grid(["资源","当前占用","上限或要求"],[
            ["主机 / 节点",bytes(r.hostUse),num(s.hostBudget)+" GiB"],
            ["其中表 / 节点",bytes(r.hostTable),r.hostRanks+" 个本地 rank"],
            ["SWA 短期快照",bytes(rank0*r.hostWindow)+" / rank",s.swa?"部署问答口径":"改为全量写盘"],
            ["SSD / 长请求",bytes(r.persisted),"全长逻辑量"],
            ["活跃保留窗口",bytes(r.logical),"逻辑写入 · "+num(generated)+" 次请求"],
            ["纠删后",bytes(r.storage),s.ec+" · "+num(r.ec)+" 倍"],
            ["聚合有效读",num(r.read*s.rate/1e9)+" GB/s","至少 "+r.readNodes+" 机"],
            ["物理写入估算",num(r.write*s.rate*s.density/100*r.ec/1e9)+" GB/s","需核对写带宽"],
            ["按配额核算",num(nodeCapacity/s.quota)+" 卡 / 机",num(s.quota)+" TB / 卡"],
            ["按保留和读量核算",num(minNodes)+" 机","容量 ≥ "+r.storageNodes+" · 读 ≥ "+r.readNodes]])+
         `<p class="lx-sub">演练采用 614.6 TB 原始容量 / 机，按整页估计命中读取与剩余写入。窗口内新写量乘唯一比例和 EC 倍数，不含元数据、旧版本、GC 与修复。配额与实际写入是两种独立估计。机数只反映容量和读取下限，不保证故障域放置。主机快照用 1,415,040 B / 条举例，本机按最忙并发预留。</p>`+
         sourceLinks(ctx)+`<div class="lx-actions">${hop("roofline","用压测点估配卡")}${hop("whatif","做反事实对照")}</div>`,"容量与带宽分开");
    };
    const inputs=[...root.querySelectorAll("[data-param]")];
    const update=(patch,changed)=>{
      ctx.commit(patch);
      for(const input of inputs){
        const k=input.dataset.param;
        if(k==="host")input.disabled=ctx.s.hw==="ascend";
        if(input.type==="checkbox")input.checked=ctx.s[k];else if(k!==changed)input.value=ctx.s[k];
      }
      draw();
    };
    const change=e=>{
      const el=e.target,k=el.dataset.param;if(!k)return;
      const bad=inputs.find(x=>!x.value||!ctx.valid(x.dataset.param,ctx.fromEl(x)));
      if(bad){result.replaceChildren();root.querySelector(".lx-validation").textContent="请输入范围内的有效值。";return;}
      root.querySelector(".lx-validation").textContent="";
      const all=Object.fromEntries(inputs.map(x=>[x.dataset.param,ctx.fromEl(x)]));
      if(k==="hw"){all.host=all.hw==="sm100";all.hbm=all.host?167.64:128;}
      update(all,k);
    };
    buttons(root,"data-kv-example",key=>ctx.set({...defaults,...(key==="p"?{hw:"ascend",ep:8,dp:8,enp:8,domain:8,b:8,hbm:128,host:false,phase:"prefill",redundant:32}:key==="l"?{ctx:1048576,b:32}:{})}));
    root.addEventListener("input",change);draw();
    return ()=>root.removeEventListener("input",change);
  };

  const switchID={fp4:"fp4_kv",reuse:"csa2_reuse",swa:"swa_replay",host:"engram_dram",inv:"batch_inv"};
  const tests=[
    ["ced","只让解码器查询尾部","02","对照同一批新增位置，记录全量投影、解码器查询和等待时间。"],
    ["reuse","跨层共享全局记录","02","关闭时假设 40 层每层每位置各存一条，属于结构上界，需重新定义模型与核。"],
    ["fp4","FP4 主 KV","06","FP8 存储为 528 B。576 B 只用于一种共享内存布局，不计入页容量。"],
    ["swa","主机只留窗口快照","12","关闭时假定额外持久化 40 层完整 SWA。实际写入还取决于前缀命中。"],
    ["host","Engram 主表放主机","04","按 ENP 分片。Ascend 不支持这一主机卸载路径。"],
    ["dspark","启用推测验证","05","每步提交数和耗时都会变化，比较相同历史和真实提交。"],
    ["wide_ep","解码使用 EP64","14","在 EP8 与 EP64 之间重配，DP 跟随 EP，独立 ENP 可在顶部调整。"],
    ["inv","批不变性","19E","另查动态验证和序列种子。该项不能替代同状态训推验收。"]
  ];
  window.Labs.mounts.whatif=ctx=>{
    const {root,heading,card,fields,tiles,grid,chapter,hop,message,src}=ctx;
    const base=s=>normalize({...s,ep:64,dp:64,enp:64,fp4:true,reuse:true,ced:true,swa:true,host:s.hw!=="ascend",nextn:3,variable:false,inv:false});
    const on=(s,key)=>key==="wide_ep"?s.ep===64:key==="dspark"?s.nextn>0:s[key];
    root.innerHTML=heading("whatif","在相同每副本并发下改变结构。蓝色为当前推演，表中同时保留参考值和差额。性能结论需要匹配的测点。")+
      `<div class="wi-mobile"></div><div class="wi-frame"><section class="lx-card wi-controls"><div class="lx-cardline"><h2>改一个条件</h2><button type="button" id="wi-reset">回到参考</button></div>
        <div id="wi-switches">${tests.map(([key,label])=>`<label><input class="whatif-switch" type="checkbox" data-knob="${key}" data-sw="${switchID[key]||key}"><span>${label}</span><b></b></label>`).join("")}</div>
        <small>参考为 DP64 / EP64 / ENP64，主 KV 用 FP4，固定 3 个草稿。其余工作负载和设备参数沿用上方设置。</small></section>
        <section class="lx-card wi-out"><h2>容量与工作量</h2><div id="wi-kpis" aria-live="polite"></div></section></div>
        ${card("给出步时，检验能否更快",fields(ctx.s,[["measure","参考步时 ms"],["compareMs","候选步时 ms"],["readBW","读取预算 TB/s"]])+'<div class="wi-time"></div>',"0 表示未提供")}
        <div id="wi-ripples"></div>${card("十条因果链",'<div id="wi-chains"></div>',"查看证据与相关章节")}`;
    const $=sel=>root.querySelector(sel);
    let last=ctx.s.nextn||3;
    function update(){
      const s=ctx.s, a=base(s), b=budget(a), r=budget(s);
      const changes=[];
      for(const [key,label,ch,reason] of tests){
        const el=$('[data-knob="'+key+'"]');
        el.checked=on(s,key);el.disabled=key==="host"&&s.hw==="ascend";
        el.closest("label").classList.toggle("selected",el.checked!==on(a,key));
        el.nextElementSibling.nextElementSibling.textContent=key==="wide_ep"?"EP"+s.ep:key==="dspark"?"K="+s.nextn:el.checked?"开":"关";
        if(el.checked!==on(a,key)||key==="dspark"&&s.nextn!==3)changes.push([label,ch,reason]);
      }
      for(const q of [r,b])q.physicalDisk=q.persisted*q.ec;
      const rows=[["全局 B / token","bpt",num],["单条全局 KV 净重","net",bytes],["单条全局 KV 对齐后","allocated",bytes],["整条逻辑存储","persisted",bytes],["EC 物理量 / 条","physicalDisk",bytes],
        ["最忙卡 HBM","total",bytes],["每副本并发上界","peakSeq",num],["全组请求","requests",num],["解码器查询 / 请求","decoder",num],["验证行上限 / 副本","queries",num]];
      const valid=!r.errors.length;
      $(".wi-mobile").textContent=`${num(r.bpt)} B/tok · EP${s.ep} · ${valid?"最忙卡 "+bytes(r.total):"配置冲突"}`;
      $("#wi-kpis").innerHTML=`<div class="wi-focus"><div><small>全局记录 / token</small><strong>${num(r.bpt)} B</strong></div><div><small>DP${s.dp} · EP${s.ep} · ENP${s.enp}</small><strong>${valid?bytes(r.total):"配置冲突"}</strong></div></div>`+
        (valid?grid(["量","参考","当前","差额"],rows.map(([label,k,fmt])=>[label,fmt(b[k]),fmt(r[k]),delta(r[k]-b[k],fmt)])):
        message(r.errors.join(" "),"error"))+
        `<p class="lx-sub">每条主 KV ${r.record} B，索引 68 B，平均 ${r.slots} 条 / 位置。HBM 含预留空间。改变结构时只对列出的项目计差额，图池、临时区、其他权重仍按同一假设估算。</p>${hop("kvcalc","查看完整预算")}`;
      const measured=valid&&s.measure>0&&s.compareMs>0;
      const estimate=measured&&!s.variable?`${num((r.tau/s.compareMs)/(b.tau/s.measure),3)}×`:"待复测";
      const srcPoint=point(s);
      $(".wi-time").innerHTML=(s.observedMs?message(`Lab 3 导入的是 DP${s.dp} / EP${s.ep} 的 ${num(s.observedMs,3)} ms。参考配置固定 DP64 / EP64。导入记录只供核对，请确认平台、权重与验证条件后分别填写两端步时。`,"warn"):"")+tiles([["查询位置变化",num(b.decoder)+" → "+num(r.decoder),"同一条请求的新增段"],["整条 KV 顺序读下界",num(r.net/s.readBW/1e9,4)+" ms","假定每字节只读一次"],["每用户速度比",estimate,"候选 / 参考，固定草稿宽度"]])+
        message(measured&&!s.variable?`分别假设每步有效提交 ${num(b.tau)} 与 ${num(r.tau)} 个。比值采用两次提交量除以对应步时，不代表整组设备吞吐。`:"没有可用的同口径步时对，或已开启动态验证。不能从字节变化推断 TTFT、吞吐和训练精度。")+
        `<p class="lx-sub">${srcPoint.reasons.length?"既有单域图不匹配 · "+srcPoint.reasons.join("，"):"可核对第 15B 章同条件图读数 · "+num(srcPoint.row[2])+" tok/s/卡，仍需业务复测。"} ${hop("roofline","导入实测记录")}</p>`;
      $("#wi-ripples").innerHTML=card("接下来验证什么",changes.length?changes.map(([label,ch,reason])=>`<p><b>${label}</b>　${reason} ${chapter(ch)}</p>`).join(""):"<p>先关闭 FP4 主 KV。看记录从 890 变成 1,490 B，再比较吞吐所需的额外证据。</p>")+sourceLinks(ctx);
    }
    root.querySelectorAll("[data-sw]").forEach(el=>el.onchange=()=>{
      const k=el.dataset.knob,checked=el.checked;
      let patch={[k]:checked};
      if(k==="wide_ep"){const ep=checked?64:8;patch={ep,dp:ep,enp:ep};}
      if(k==="dspark"){if(!checked)last=ctx.s.nextn;patch={nextn:checked?last:0};}
      ctx.commit({...patch,observedMs:0,measure:ctx.s.measure,compareMs:0});$('[data-param="compareMs"]').value=0;update();
    });
    $("#wi-reset").onclick=()=>{ctx.commit({...base(ctx.s),observedMs:0,measure:0,compareMs:0});for(const k of ["compareMs","measure"])$('[data-param="'+k+'"]').value=0;last=3;update();};
    $("#wi-chains").innerHTML=dataChains(ctx);
    bindTimes();
    function bindTimes(){root.querySelectorAll("[data-param]").forEach(input=>input.oninput=()=>{
      if(!input.value||!input.validity.valid){ctx.commit({measure:0,compareMs:0});$(".wi-time").innerHTML=message("请填写有效的步时与带宽。","error");return;}
      const patch={}; for(const el of root.querySelectorAll("[data-param]")){if(!el.value||!el.validity.valid)return;patch[el.dataset.param]=+el.value;}
      ctx.commit(patch);update();
    });}
    update();
    const focus=$(".chain-row.highlight");
    if(focus){focus.open=true;requestAnimationFrame(()=>focus.scrollIntoView({block:"center"}));}
  };
  function dataChains({data,esc,chain}) {
    return data.causalChains.map(c=>`<details class="chain-row ${c.id===chain?"highlight":""}"><summary>${c.id}　${esc(c.title)}</summary>
      <p>${esc(c.topConstraint)}</p><p>${esc(c.modelMechanism)} → ${esc(c.engineMechanism)} → ${esc(c.kernelPtx)}</p>
      <p>${esc(c.rippleFailure)}</p><div class="lx-links">${c.chapters.map(id=>`<a href="#ch:${encodeURIComponent(id)}">${esc(data.chapters.find(ch=>ch.id===id)?.label||id)}</a>`).join("")}</div></details>`).join("");
  }
})();
