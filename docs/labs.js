/* Route, parameter and comparison controls shared by all eight labs.
   Only whitelisted scalar settings enter URLs and saved experiments. */
window.Labs = (() => {
  "use strict";
  const M=window.LabModel, {data,esc,num,bytes,GiB}=M;
  const titles={
    layers:"层间数据流",kvcalc:"容量与并发预算",roofline:"Benchmark 与配卡",envptx:"配置对照与 PTX",
    tracer:"请求与执行时间线",whatif:"架构反事实对照",pipeline:"分布式训练流水线",parity:"训推一致性诊断"
  };
  const keys=Object.keys(titles), mounts={};
  const memory = {files:{}};
  const storageKey="dsv41:labs:v2";
  let state=M.normalize({}), saved=[];
  const pick=(o,fn)=>Object.fromEntries(Object.entries(o).filter(([k,v])=>fn(k,v)));
  const diff=s=>pick(s,(k,v)=>M.valid(k,v)&&v!==M.defaults[k]);
  const sections={
    "工作负载":[["ctx","总上下文 / 位置"],["b","请求 / DP 副本"],["shortCtx","短请求长度"],["shortPct","短请求占比 %"],["hit","前缀命中 %"],["share","副本内共用前缀 %"],["skew","最忙副本增量 %"],["keep","解码器保留行"],["rollback","业务回退 / 位置"]],
    "平台与拓扑":[["hw","平台",M.devices],["precision","Roofline 精度",{fp8:"FP8",bf16:"BF16"}],["hbm","单卡预算 GiB"],["dp","DP 副本数"],["cp","CP 并行度"],["ep","EP 并行度"],["enp","ENP 并行度"],["domain","单高速域卡数"],["redundant","主干全组冗余下限"]],
    "缓存与采样":[["fp4","FP4 主 KV"],["host","主机驻留 Engram"],["ced","截断解码器查询"],["reuse","跨层共享全局 KV"],["swa","窗口仅保留主机快照"],["nextn","草稿上限 / 请求"],["acceptance","平均接受比例 %"],["inv","批不变性"],["variable","动态验证"]]
  };
  function field(s,k,label,map) {
    const def=M.defaults[k], id=`data-param="${k}"`;
    const options=map||M.choices[k];
    if (typeof def==="boolean") return `<label class="lx-check"><input type="checkbox" ${id} ${s[k]?"checked":""} ${k==="host"&&s.hw==="ascend"?"disabled":""}>${esc(label)}</label>`;
    const input=options?`<select ${id}>${(Array.isArray(options)?options.map(x=>[x,x]):Object.entries(options)).map(([v,l])=>`<option value="${esc(v)}" ${String(v)===String(s[k])?"selected":""}>${esc(l)}</option>`).join("")}</select>`:
      `<input type="number" ${id} min="${M.ranges[k][0]}" max="${M.ranges[k][1]}" step="${M.whole.has(k)?1:"any"}" value="${s[k]}">`;
    return `<label>${esc(label)}${input}</label>`;
  }
  const fields=(s,rows)=>`<div class="lx-fields">${rows.map(a=>field(s,...a)).join("")}</div>`;
  const value=(k,x)=>typeof M.defaults[k]==="number"?Number(x):typeof M.defaults[k]==="boolean"?x==="true":x;
  const fromEl=el=>el.type==="checkbox"?el.checked:value(el.dataset.param,el.value);
  const changes=(s,patch)=>{
    if(patch.hw && patch.hw!==s.hw)patch={hbm:patch.hw==="ascend"?128:167.64,host:patch.hw==="sm100",...patch};
    if("hit" in patch && patch.hit!==s.hit && !("scene" in patch) && s.scene==="cold")patch={...patch,scene:"hit"};
    return M.normalize({...s,...patch});
  };
  function decode(params) {
    const inputs={};
    for(const [k,v] of new URLSearchParams(params)) {
      if(!Object.hasOwn(M.defaults,k)||v==="")continue;
      const x=value(k,v);
      if(M.valid(k,x))inputs[k]=x;
    }
    return M.normalize(inputs);
  }
  function route(id,s) {
    const params=diff(s);
    if(id==="tracer")delete params.trace;
    const query=new URLSearchParams(params).toString();
    return "#lab:"+id+(id==="tracer"?"@S"+s.trace:"")+(query?"?"+query:"");
  }
  const src=(repo,path,label)=>`<a class="lx-source" href="${esc(data.commits[repo].blob_base+"/"+path)}" target="_blank" rel="noopener noreferrer">${esc(label)} ↗</a>`;
  const chapter=(n,label)=>`<a href="#ch:${encodeURIComponent(data.chapters.find(c=>c.label.split(" ")[0]===n)?.id||data.chapters[0].id)}">${esc(label||"第 "+n+" 章")}</a>`;
  const hop=(id,label)=>`<button class="lx-link" type="button" data-hop="${id}">${esc(label||titles[id])} →</button>`;
  const tiles=items=>`<div class="lx-tiles">${items.map(([label,note,sub=""])=>`<div><small>${esc(label)}</small><strong>${esc(note)}</strong><span>${esc(sub)}</span></div>`).join("")}</div>`;
  const grid=(headers,rows)=>`<div class="lx-table" tabindex="0" role="region" aria-label="${esc(headers.join("、"))}"><table><thead><tr>${headers.map(x=>`<th>${esc(x)}</th>`).join("")}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(x=>`<td>${esc(x)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  const card=(title,body,tag="")=>`<section class="lx-card"><div class="lx-cardline"><h2>${esc(title)}</h2>${tag?`<span class="lx-tag">${esc(tag)}</span>`:""}</div>${body}</section>`;
  const heading=(id,description)=>`<header class="lx-header"><span>LAB ${String(keys.indexOf(id)+1).padStart(2,"0")}</span><h1>${titles[id]}</h1><p>${esc(description)}</p></header>`;
  const group=(key,items,current)=>`<div class="lx-tabs">${items.map(([id,label])=>`<button type="button" data-${key}="${id}" aria-pressed="${String(id)===String(current)}">${esc(label)}</button>`).join("")}</div>`;
  const mark=(el,key,current)=>el.querySelectorAll("[data-"+key+"]").forEach(b=>b.setAttribute("aria-pressed",String(b.getAttribute("data-"+key)===String(current))));
  const message=(str,type="")=>`<div class="lx-note ${type}" role="status">${esc(str)}</div>`;
  function download(name,obj,type="application/json") {
    const a=document.createElement("a");
    a.href=URL.createObjectURL(new Blob([typeof obj==="string"?obj:JSON.stringify(obj,null,2)],{type}));
    a.download=name; a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  }
  const buttons=(el,attr,fn)=>el.querySelectorAll("["+attr+"]").forEach(b=>b.addEventListener("click",()=>fn(b.getAttribute(attr),b)));
  const api={...M,field,fields,fromEl,src,chapter,hop,tiles,grid,card,heading,group,mark,message,download,buttons};
  function bindFields(el,onchange) {
    const handler=e=>{
      const input=e.target, k=input.dataset.param;
      if(!k||!Object.hasOwn(M.defaults,k))return;
      const v=fromEl(input);
      const ok=input.value!=="" && M.valid(k,v);
      input.setAttribute("aria-invalid",String(!ok));
      if(ok)onchange({[k]:v},k);
    };
    el.addEventListener("change",handler);
    return ()=>el.removeEventListener("change",handler);
  }
  function restore(list) {
    if(!Array.isArray(list))throw Error("需要实验数组");
    return list.slice(0,8).map(r=>{
      if(!r||!keys.includes(r.lab)||!r.settings||typeof r.settings!=="object"||
        !Object.keys(r.settings).length||!Object.entries(r.settings).every(([k,v])=>M.valid(k,v)))throw Error("实验格式或设置不合法");
      return {lab:r.lab,label:String(r.label||titles[r.lab]).slice(0,42),settings:M.normalize(r.settings)};
    });
  }
  try { saved=restore(JSON.parse(localStorage.getItem(storageKey)||"[]")); } catch(_){}
  const sharedLabel=s=>`${M.devices[s.hw]} · ${num(s.ctx)} 位置 · 每副本 ${s.b} 条 · DP${s.dp} / CP${s.cp} / EP${s.ep} / ENP${s.enp}`;
  const variations={
    "128K 单域":{}, "跨域慢卡":{domain:8,scene:"slow",trace:14},
    "昇腾预填充":{hw:"ascend",host:false,ep:8,dp:8,enp:8,domain:8,b:8,hbm:128,phase:"prefill",redundant:32},
    "长上下文":{ctx:1048576,b:16,dp:8,ep:8,enp:8,domain:8,hit:50}
  };
  function mount(root,id,{readHash,initialStep,go,chapterGo,toast,chain,envLab,perfLab}) {
    if(readHash)state=decode(location.hash.split("?")[1]||"");
    // A link to a builtin diagnostic must never silently substitute a previous upload.
    if(id==="parity" && readHash)delete memory.files.trace;
    if(id==="roofline" && readHash)delete memory.files.bench;
    if(initialStep && /^S([1-9]|1[0-6])$/.test(initialStep)) state.trace=+initialStep.slice(1);
    root.innerHTML=`<div class="lx-shared">
      <div class="lx-ribbon"><button type="button" class="lx-toggle" aria-expanded="false"><strong>实验参数</strong><span></span><b>⌄</b></button>
        <div class="lx-actions"><button type="button" data-save>保存</button><button type="button" data-compare>对照</button><button type="button" data-share>复制链接</button></div></div>
      <div class="lx-editor" hidden></div><div class="lx-compare" hidden></div></div>
      <div class="lx-body" data-page="${id}"></div>`;
    const body=root.querySelector(".lx-body"), editor=root.querySelector(".lx-editor"), compare=root.querySelector(".lx-compare");
    const toggle=root.querySelector(".lx-toggle");
    const stateSummary=()=>{
      toggle.querySelector("span").textContent=id==="pipeline"?`DualPipeV · ${state.pp} 个 rank · ${state.micro} 个微批 · m${state.mb}`:
        id==="parity"?`动作 logprob · 容差 ${state.atol} nat · 年龄上限 ${state.age} 步`:sharedLabel(state);
      const target=route(id,state);
      if(location.hash!==target)history.replaceState(history.state,"",target);
    };
    function commit(patch) {
      // Invalidate carried step times when the hardware or load changes.
      const identity=["hw","precision","ctx","b","dp","cp","ep","enp","domain","nextn","shortPct","shortCtx","redundant","fp4","host","reuse","inv","variable","ced","swa","keep","hit","skew","share","rollback"];
      if (identity.some(k=>k in patch && patch[k]!==state[k])) patch={observedMs:0,measure:0,compareMs:0,...patch};
      state=changes(state,patch);stateSummary();
      if(!compare.hidden)showCompare();
    }
    function set(patch) {
      commit(patch);
      if(!editor.hidden)edit();
      render();
    }
    const ctx={...api,id,root:body,get s(){return state;},commit,set,go,chapterGo,toast,chain,envLab,perfLab,memory,
      bindFields:(el,fn=set)=>bindFields(el,fn)};
    let close;
    function render() {
      close?.();body.replaceChildren();
      try { close=mounts[id](ctx); }
      catch (error) {body.innerHTML=message("实验加载失败，请检查离线文件。"+error.message,"error");throw error;}
    }
    function edit() {
      const s=state;
      editor.innerHTML=`<div class="lx-actions">${Object.keys(variations).map(n=>`<button type="button" data-preset-lab="${n}">${n}</button>`).join("")}</div>
        <p class="lx-sub">预设会重置实验参数。各实验只消费适用字段。主干结构由固定模型配置决定。单卡容量按 GiB 输入，昇腾预设为教学预算。</p>
        ${Object.entries(sections).map(([name,rows])=>`<h3>${name}</h3>${fields(s,rows)}`).join("")}
        <div class="lx-actions"><button type="button" data-apply class="lx-primary">应用到实验</button><button type="button" data-cancel>收起</button><button type="button" data-reset>恢复默认</button></div>
        <p class="lx-sub" role="status"></p>`;
      const input=k=>editor.querySelector('[data-param="'+k+'"]');
      const host=()=>{input("host").disabled=input("hw").value==="ascend";if(input("host").disabled)input("host").checked=false;};
      input("hw").onchange=()=>{host();input("hbm").value=input("hw").value==="ascend"?128:167.64;input("host").checked=!input("host").disabled;};
      const apply=s=>{editor.hidden=true;toggle.setAttribute("aria-expanded","false");set(s);};
      editor.querySelector("[data-apply]").onclick=()=>{
        const patch={};
        for(const field of editor.querySelectorAll("[data-param]")){
          const k=field.dataset.param,v=fromEl(field);
          if(!field.value || !M.valid(k,v)){field.focus();field.reportValidity();editor.querySelector('[role="status"]').textContent="请检查取值范围。";return;}
          patch[k]=v;
        }
        apply(patch);
      };
      editor.querySelector("[data-reset]").onclick=()=>apply(M.defaults);
      editor.querySelector("[data-cancel]").onclick=()=>toggle.click();
      buttons(editor,"data-preset-lab",n=>apply({...M.defaults,...variations[n]}));
    }
    toggle.onclick=()=>{editor.hidden=!editor.hidden;toggle.setAttribute("aria-expanded",String(!editor.hidden));if(!editor.hidden){compare.hidden=true;edit();}};
    function persist(){
      try{localStorage.setItem(storageKey,JSON.stringify(saved));}catch(_){toast("浏览器限制存储，请导出实验");}
    }
    function showCompare(){
      const metrics=s=>{
        const r=M.budget(s);
        return [M.devices[s.hw],num(s.ctx),s.b,r.requests,`${s.dp}/${s.cp}/${s.ep}/${s.enp}`,s.hit+"%",s.nextn,r.bpt,
          r.errors.length?"配置冲突":bytes(r.total),bytes(r.persisted),`${s.pp} / ${s.micro}`,s.atol, "L"+s.layer+" · "+s.phase, "S"+s.trace+" · "+s.scene, s.ptx, s.fault, s.ckpt?"开":"关", s.link,
          s.observedMs||"—",s.measure||"—",s.compareMs||"—",s.acceptance+"%",s.planFloor];
      };
      const a=metrics(state);
      const records=saved.slice(0,2), comp=records.map(r=>metrics(r.settings));
      const changed=Object.keys(M.defaults).filter(k=>records.some(r=>r.settings[k]!==state[k]));
      compare.innerHTML=`<div class="lx-cardline"><b>实验对照 · 本机 ${saved.length} / 8</b><button type="button" data-dismiss>收起</button></div>
        <p class="lx-sub">并排显示当前设置与最近两份保存。只保存数值、开关与内置场景，不保存文件、轨迹内容或配置原文。导入数据需重新选择。</p>
        ${grid(["条件","当前",...records.map(r=>r.label)],["平台","上下文","每副本并发","全组请求","DP/CP/EP/ENP","命中","草稿上限","全局 B/tok","最忙卡预算","单请求逻辑存储","PP / 微批","分数容差","层与阶段","追踪步骤","PTX","轨迹样例","激活重算","传输刻度","导入步时 ms","参考步时 ms","候选步时 ms","假设接受率","速度下限"].map((k,i)=>[k,a[i],...comp.map(r=>r[i])]))}
        ${changed.length?`<details><summary>全部差异字段（${changed.length}）</summary>${grid(["键","当前",...records.map(r=>r.label)],changed.map(k=>[k,state[k],...records.map(r=>r.settings[k])]))}</details>`:""}
        <div class="lx-saves">${saved.map((r,i)=>`<div><span>${esc(r.label)}</span><button type="button" data-load="${i}">恢复并打开</button><button type="button" data-base="${i}">放到对照首列</button><button type="button" data-remove="${i}">移除</button></div>`).join("")}</div>
        <div class="lx-actions"><button type="button" data-export-lab>导出实验 JSON</button><label class="lx-file">导入实验 JSON<input type="file" accept=".json" data-import-lab></label></div>`;
      compare.querySelector("[data-dismiss]").onclick=()=>compare.hidden=true;
      buttons(compare,"data-load",i=>{const record=saved[i];state={...record.settings};
        if(record.lab==="parity")delete memory.files.trace;
        if(record.lab==="roofline")delete memory.files.bench;
        go(record.lab);});
      buttons(compare,"data-base",i=>{saved.unshift(...saved.splice(+i,1));persist();showCompare();});
      buttons(compare,"data-remove",i=>{saved.splice(+i,1);persist();showCompare();});
      compare.querySelector("[data-export-lab]").onclick=()=>download("infra-labs.json",[{lab:id,label:"导出时的设置",settings:state},...saved]);
      compare.querySelector("[data-import-lab]").onchange=async e=>{
        const file=e.target.files[0];if(!file)return;
        try {if(file.size>256000)throw Error("实验文件过大");const items=restore(JSON.parse(await file.text()));if(!items.length)throw Error("实验为空");
          saved=[...items,...saved].slice(0,8);persist();showCompare();toast("已导入，选择一条记录恢复");}
        catch(err){toast("无法导入，请核对实验 JSON");}
      };
    }
    root.querySelector("[data-save]").onclick=()=>{
      saved.unshift({lab:id,settings:{...state},label:titles[id]+" · "+new Date().toLocaleTimeString("zh-CN",{hour12:false})});
      saved=saved.slice(0,8);persist();if(!compare.hidden)showCompare();toast("已保存参数，打开对照查看");
    };
    root.querySelector("[data-compare]").onclick=()=>{
      compare.hidden=!compare.hidden;
      if(!compare.hidden){editor.hidden=true;toggle.setAttribute("aria-expanded","false");showCompare();}
    };
    root.querySelector("[data-share]").onclick=async()=>{
      try{await navigator.clipboard.writeText(location.href);toast("已复制当前参数链接，不含导入文件");}
      catch(_){window.prompt("复制当前参数链接（不含导入文件）",location.href);}
    };
    function jump(e){
      const target=e.target.closest("[data-hop]")?.dataset.hop;
      if(target==="parity"&&id==="tracer"&&state.scene==="resume"){
        delete memory.files.trace;
        commit({fault:"baseline",token:3});
      }
      if(keys.includes(target))go(target);
    }
    root.addEventListener("click",jump);
    stateSummary();render();
    return ()=>{close?.();root.removeEventListener("click",jump);root.replaceChildren();};
  }
  return {titles,keys,mounts,mount,route:id=>route(id,state)};
})();
window.Labs.mounts.layers = ctx => window.mountLayerLab(ctx.root,ctx.data,ctx);
