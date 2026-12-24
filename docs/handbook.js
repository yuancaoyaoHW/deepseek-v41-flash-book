// Appendix workbook. The browser never executes pasted commands or reads process.env.
window.Handbook = (() => {
  "use strict";
  const data = window.DEEPSEEK_BOOK_DATA;
  const cfg = data.config;
  const byName = new Map(data.environVars.map(row => [row.name,row]));
  const reference = data.chapters.find(c => c.id.startsWith("附录C_")).id;
  const envId = name => "env-" + name;
  const envHref = name => "#ch:" + encodeURIComponent(reference) + "@" + envId(name);
  const searchText = row => [row.name,row.type,row.default,row.initial,row.category,row.doc,row.usage].join(" ").toLowerCase();
  const matches = (row, query) => query.toLowerCase().trim().split(/\s+/).every(t=>searchText(row).includes(t));
  const progressPrefix = "dsv41:appendix:v1:";
  const temp = new Map();
  // Do not persist release evidence in localStorage. Retain edits across in-book navigation.
  let draft = null;
  function read(key) {
    if (temp.has(key)) return temp.get(key);
    try {return localStorage.getItem(progressPrefix + key);}
    catch (_) {return null;}
  }
  function store(key,value) {
    temp.set(key,value);
    try {localStorage.setItem(progressPrefix + key,value);return true;}
    catch (_) {return false;}
  }

  function prepareTables(container,chapter) {
    if (chapter.partId !== "appendix") return;
    for (const table of container.querySelectorAll("table")) {
      const heads = [...(table.tHead?.rows[0]?.cells || [])].map(e=>e.textContent);
      const variables = heads[0] === "完整变量名";
      if (!variables && !["附录_AI","附录F_"].some(prefix=>chapter.id.startsWith(prefix))) continue;
      table.parentElement.classList.add("ops-list");
      table.parentElement.classList.remove("wide-reference","long-reference");
      if (variables) table.classList.add("ops-env");
      for(const tr of table.tBodies[0].rows) {
        if (variables) {
          const name = tr.cells[0].textContent.trim();
          tr.id = envId(name);
          tr.dataset.envName = name;
        }
        [...tr.cells].forEach((td,i)=>td.dataset.head=heads[i]);
      }
    }
  }

  const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?$/;
  function parseValue(row,raw) {
    const v = raw.trim();
    if (row.choices.length && !row.choices.includes(v)) throw Error("可选值为 " + row.choices.join(" / "));
    if (row.type === "bool") {
      if (!/^(0|1|true|false|)$/i.test(v)) throw Error("期望 0、1、true 或 false");
      return /^(1|true)$/i.test(v);
    }
    if (row.type === "int") {
      if (!/^[+-]?\d+$/.test(v) || !Number.isSafeInteger(+v)) throw Error("请用可精确表示的十进制整数");
      return +v;
    }
    if (row.type.startsWith("float") || row.type.startsWith("秒")) {
      const parts = row.type.includes("元组") ? v.split(",").map(s=>s.trim()) : [v];
      if (!parts.every(n=>decimal.test(n)&&Number.isFinite(+n))) throw Error("需要有限数值");
      return parts.length>1 ? parts.map(Number) : +parts[0];
    }
    return v;
  }
  function inspect(text,mode,ep,enp,driver,seed) {
    const values = Object.fromEntries(data.environVars.map(row=>[row.name.slice(10),row.initial]));
    values.ZERO_OVERHEAD_SCHEDULING = mode!=="PROMPT";
    values.USE_MULTIMODAL_POOL = mode!=="COMPLETION";
    const invalid=[], risks=[], seen=new Set();
    text.split(/\r?\n/).forEach((raw,i)=>{
      const line=raw.trim();
      if (!line || line.startsWith("#")) return;
      const m=line.match(/^(?:export\s+)?(DEEPINFER_[A-Z0-9_]+)\s*=\s*(.*)$/);
      const row=m && byName.get(m[1]);
      if(!row) {invalid.push(`第 ${i+1} 行不是本版已登记的 DEEPINFER_ 名值对。`);return;}
      const key=m[1].slice(10);
      if(seen.has(key)) {invalid.push(key+" 重复，先确定最终赋值。");return;}
      seen.add(key);
      const plain=m[2].replace(/^(['"])(.*)\1$/,"$2");
      if (/[\x60$;]|(?:^|\s)#/.test(plain)) {invalid.push(key+" 仅接受最终字面值，不支持脚本或行尾注释。");return;}
      try {values[key]=parseValue(row,plain);}
      catch(err) {invalid.push(key+" · "+err.message);}
    });
    const v=values;
    if (invalid.length) return {invalid,risks,seen};
    const n=v.USE_NEXTN_DECODE, max=cfg.dspark_block_size;
    if (n<0 || n>max) invalid.push(`草稿宽度应在 0 到 ${max} 之间。`);
    const t=v.DFLASH_CONFIDENCE_HEAD_TEMPERATURE;
    if (Array.isArray(t) && t.length!==n) invalid.push(`置信度温度有 ${t.length} 项，需要 ${n} 项或一个标量。`);
    const history=cfg.sliding_window+v.MAX_BACKTRACKING_TOKENS;
    if (v.MAX_BACKTRACKING_TOKENS<0) invalid.push("本演练只接受非负业务回退量。");
    if (v.YOCO_PREFILL_TRUNCATION_MODE!=="off" && v.YOCO_PREFILL_KEEP_TOKENS<history)
      invalid.push(`预填充保留 ${v.YOCO_PREFILL_KEEP_TOKENS}，至少需要 ${history}。`);
    const ring=cfg.sliding_window+Math.max(v.MAX_BACKTRACKING_TOKENS,n>0?3*max+1:1);
    const slots=Math.ceil((cfg.n_routed_experts+v.OVERRIDE_NUM_EXTRA_EXPERTS)/ep);
    if (v.OVERRIDE_NUM_EXTRA_EXPERTS<0) invalid.push("本演练只接受非负的冗余专家下限。");
    const interval=v.EXPERT_REARRANGEMENT_STEP_INTERVAL, win=v.EXPERT_COUNT_WINDOW_SIZE;
    if (win<0 || (interval!==0 && (win<1 || win>interval))) invalid.push("统计窗口不能为负。开启重排时，窗口须在 1 和重排间隔之间。");
    const top=Math.ceil(v.MAX_TOP_LOGPROBS/8)*8, bound=Math.min(v.SAMPLER_FORCE_TOPK||cfg.vocab_size,cfg.vocab_size);
    if (v.MAX_TOP_LOGPROBS<0 || top>bound) invalid.push(`返回容量取整后为 ${top}，允许的原始配置须非负且取整后不超过 ${bound}。`);
    for (const key of ["PREFILL_ATTEMPT_INTERVAL","PREFILL_ANY_ATTEMPT_INTERVAL","MOE_LB_STAT_INTERVAL","NCCL_MEMORY_SAMPLE_INTERVAL_STEPS"]) {
      if (v[key]<1) invalid.push(key+" 至少为 1。");
    }
    const minimum = cfg.candidate_topk_blocks * cfg.candidate_block_size * 2 * 8;
    if(v.INDEX_ATTN_MEMORY_LIMIT<minimum) invalid.push(`候选索引的 8 行 BF16 至少需要 ${minimum} B，完整位置层可能需要更多。`);
    if(v.USE_MULTIMODAL_POOL && v.MULTIMODAL_POOL_SIZE_GB<=0) invalid.push("多模态池启用时容量必须大于 0。");
    if(!v.ENFORCE_EAGER && mode!=="PROMPT" && (v.CUDAGRAPH_BATCH_SIZE_INTERVAL<=0 ||
       (n>0&&!v.DFLASH_ENFORCE_EAGER&&v.DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL<=0)))
      invalid.push("启用的图档位步长必须大于 0。");
    if(!v.XGRAMMAR_DISABLE_CACHE && v.XGRAMMAR_CACHE_LIMIT_BYTES<=0) risks.push("语法缓存没有正的容量限制。");
    if(v.FORCE_LOAD_BALANCE) risks.push("使用了合成路由，不可作为真实业务和质量结果。");
    if(v.DECODE_PERF_CACHE_DIR!==null) risks.push("检查曲线目录是否独占。清理会尝试移除命名不合规的普通文件。");
    if(v.DISABLE_SYNC_GUARD) risks.push("已关闭同步检查，诊断时核对隐式等待。");
    if(!["nvidia","ascend"].includes(v.ACCELERATOR)) invalid.push("检查器支持 nvidia 和 ascend 两种后端。");
    const graph=!v.ENFORCE_EAGER && mode!=="PROMPT";
    const graphs=[graph,graph && driver && !v.TARGET_SAMPLING_ENFORCE_EAGER,graph && n>0 && !v.DFLASH_ENFORCE_EAGER];
    const deterministic=v.BATCH_INVARIANT && !v.ENABLE_MTP_VARLEN && seed;
    const isAsc=v.ACCELERATOR==="ascend";
    const rows=cfg.engram_num_embeddings.reduce((a,r)=>a+Math.ceil(r/256)*256/enp,0);
    const table=rows*cfg.engram_head_dim/2**30;
    const placement=isAsc ? `Ascend 设备表与缩放约 ${(table*33/32).toFixed(2)} GiB/卡` :
      `NVIDIA ${v.ENGRAM_FORCE_GPU_STORAGE?"设备":"主机"}表约 ${table.toFixed(2)} GiB/rank，缩放另算`;
    const covered = new Set(("ACCELERATOR USE_NEXTN_DECODE DFLASH_CONFIDENCE_HEAD_TEMPERATURE MAX_BACKTRACKING_TOKENS YOCO_PREFILL_TRUNCATION_MODE YOCO_PREFILL_KEEP_TOKENS OVERRIDE_NUM_EXTRA_EXPERTS EXPERT_REARRANGEMENT_STEP_INTERVAL EXPERT_COUNT_WINDOW_SIZE SAMPLER_FORCE_TOPK MAX_TOP_LOGPROBS PREFILL_ATTEMPT_INTERVAL PREFILL_ANY_ATTEMPT_INTERVAL MOE_LB_STAT_INTERVAL NCCL_MEMORY_SAMPLE_INTERVAL_STEPS INDEX_ATTN_MEMORY_LIMIT USE_MULTIMODAL_POOL MULTIMODAL_POOL_SIZE_GB ENFORCE_EAGER CUDAGRAPH_BATCH_SIZE_INTERVAL DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL XGRAMMAR_DISABLE_CACHE XGRAMMAR_CACHE_LIMIT_BYTES FORCE_LOAD_BALANCE DECODE_PERF_CACHE_DIR DISABLE_SYNC_GUARD TARGET_SAMPLING_ENFORCE_EAGER DFLASH_ENFORCE_EAGER BATCH_INVARIANT ENABLE_MTP_VARLEN ENGRAM_FORCE_GPU_STORAGE ZERO_OVERHEAD_SCHEDULING").split(" "));
    const untested=[...seen].filter(k=>!covered.has(k));
    if(untested.length)risks.push("仅完成类型解析，未核验运行约束 · "+untested.join("、"));
    return {invalid,risks,seen,history,ring,graphs,slots,top,placement,deterministic,values:v,untested};
  }

  function widgets({cardShell,stats,esc}) {
    const number = n=>n.toLocaleString("en-US",{maximumFractionDigits:2});
    const control = (name,label,values,initial=0) =>
      `<label>${label}<select data-ops="${name}">${values.map((v,i)=>`<option value="${i}"${i===initial?" selected":""}>${v}</option>`).join("")}</select></label>`;
    const note='<div class="w-readout" aria-live="polite"></div>';
    const kpis='<div class="w-kpi-row"></div>';
    function card(host,badge,title,sub,inner) {
      host.classList.add("perf","ops");
      host.innerHTML=cardShell(badge,title,sub);
      const body=host.querySelector(".w-body");
      body.innerHTML=inner;
      return selector=>body.querySelector(selector);
    }
    function choices(host,items,render) {
      const buttons=host.querySelector(".w-tabs");
      buttons.innerHTML=items.map((t,i)=>`<button type="button" class="w-tab" data-choice="${i}">${esc(t)}</button>`).join("");
      const change=i=>{
        [...buttons.children].forEach((b,j)=>{
          b.classList.toggle("active",i===j);
          b.setAttribute("aria-pressed",String(i===j));
        });
        render(i);
      };
      [...buttons.children].forEach((b,i)=>b.onclick=()=>change(i));
      change(0);
    }
    function config(root) {
      const sizes=[1,2,4,8,16,32,64];
      const examples=[
        ["USE_NEXTN_DECODE=3","YOCO_PREFILL_TRUNCATION_MODE=compact","YOCO_PREFILL_KEEP_TOKENS=140","OVERRIDE_NUM_EXTRA_EXPERTS=8"],
        ["USE_NEXTN_DECODE=3","YOCO_PREFILL_TRUNCATION_MODE=compact","YOCO_PREFILL_KEEP_TOKENS=140","MAX_BACKTRACKING_TOKENS=13","EXPERT_REARRANGEMENT_STEP_INTERVAL=50","SAMPLER_FORCE_TOPK=100","MAX_TOP_LOGPROBS=97"],
        ["ACCELERATOR=ascend","ENGRAM_FORCE_GPU_STORAGE=0","BATCH_INVARIANT=1","ENABLE_MTP_VARLEN=0","USE_NEXTN_DECODE=5"],
        []
      ];
      const $=card(root,"C · 配置检查","从配置值推算执行条件","V4.1-Flash · 本地演算",
        `<div class="pf-controls">${control("mode","引擎",["NORMAL","PROMPT","COMPLETION"])}
        ${control("rank","进程角色",["driver","非 driver"])}
        ${control("ep","EP 组大小",sizes,6)}${control("enp","ENP 组大小",sizes,3)}</div>
        <div class="ops-actions">${["载入常用组合","演示三处冲突","昇腾示例","清空配置"].map((t,i)=>`<button type="button" class="w-tab" data-preset="${i}">${t}</button>`).join("")}</div>
        <label>每行一条 DEEPINFER_变量名=值，不要填写敏感信息
          <textarea rows="5" spellcheck="false" autocomplete="off" data-ops="config"></textarea>
        </label>
        <label class="ops-check"><input type="checkbox" data-ops="seed">调用方另行固定了 seq_seed</label>
        <div class="ops-check-result" aria-live="polite"></div>${kpis}<div class="ops-branch"></div>
        <small>只解析本版的 62 项字面值，联查窗口、重排、采样、推测与图条件。假设使用当前模型和所选进程组，不核验集群拓扑、文件系统、内存峰值或所有参数边界。不会运行脚本、上传或保存输入。</small>`);
      const field=n=>$('[data-ops="'+n+'"]');
      function update() {
        const ep=sizes[+field("ep").value], enp=sizes[+field("enp").value];
        const r=inspect(field("config").value,field("mode").selectedOptions[0].textContent,ep,enp,field("rank").value==="0",field("seed").checked);
        const errors=r.invalid.length;
        const verdict=$(".ops-check-result");
        verdict.dataset.state=errors?"stop":r.risks.length?"hold":"ok";
        verdict.innerHTML=`<b>${errors?errors+" 项需修正":"未发现所列组合冲突"} · ${r.seen.size} 项显式设置</b>`+
          [...r.invalid,...r.risks].map(t=>`<div>${esc(t)}</div>`).join("");
        const v=r.values;
        $(".w-kpi-row").hidden=!v;
        if(!v){$(".ops-branch").replaceChildren();$(".w-kpi-row").replaceChildren();return;}
        const on=x=>x?"开":"关";
        $(".w-kpi-row").innerHTML=stats([
          ["截断保留下限",v.YOCO_PREFILL_TRUNCATION_MODE==="off"?"未开启":r.history],
          ["解码窗口",r.ring],["主干物理槽 / 卡",r.slots]]);
        const rows=[
          ["派生设置","ZOS "+on(v.ZERO_OVERHEAD_SCHEDULING)+"，多模态池 "+on(v.USE_MULTIMODAL_POOL)],
          ["图捕获条件",["主图","采样","草稿"].map((s,i)=>s+" "+on(r.graphs[i])).join(" · ")],
          ["主干冗余",`全组 ${r.slots*ep-cfg.n_routed_experts} 个，EP ${ep}`],
          ["Engram",r.placement+"，ENP "+enp],
          ["候选分数","静态返回容量 "+r.top+"，按 8 向上取整"],
          ["确定性采样",r.deterministic?"三项前提已设置，仍需重复生成验证":"需批不变性开启、关闭变长并固定种子"]
        ];
        $(".ops-branch").innerHTML=(errors?'<small>以下为冲突修正前的局部推算，不代表可启动。</small>':"")+
          rows.map(([label,value])=>`<div><b>${label}</b><span>${esc(value)}</span></div>`).join("");
      }
      const preset=i=>{
        field("config").value=examples[i].map(x=>"DEEPINFER_"+x).join("\n");
        update();
      };
      root.querySelectorAll("[data-preset]").forEach(el=>el.onclick=()=>preset(+el.dataset.preset));
      root.addEventListener("input",update);
      root.addEventListener("change",update);
      preset(0);
    }

    function progress(root) {
      const article=root.closest("article");
      const paths=[...article.querySelectorAll("h2")].filter(h=>/^[2-7]\. /.test(h.textContent));
      const title=h=>h.textContent.replace(/^\d+\.\s*/,"").split("，")[0].replace(/#$/,"");
      const $=card(root,"A · 个人进度","选一条三十天路线","本浏览器记录",
        '<div class="ops-paths"></div>'+note);
      const groups=paths.map((h,i)=>{
        let el=h.nextElementSibling;
        while (el && el.tagName!=="UL" && el.tagName!=="H2") el=el.nextElementSibling;
        if(!el || el.tagName!=="UL") throw Error("未找到学习路线 "+(i+1));
        const boxes=[...el.querySelectorAll("input[type=checkbox]")];
        const anchor=document.createElement("a");
        anchor.href="#ch:"+encodeURIComponent(data.chapters.find(c=>c.id.startsWith("附录_")).id)+"@"+h.id;
        $(".ops-paths").append(anchor);
        el.classList.add("ops-tasks");
        boxes.forEach((box,d)=>{
          const key="path:"+i+":"+d;
          box.disabled=false;
          box.checked=read(key)==="1";
          box.setAttribute("aria-label",title(h)+" "+box.closest("li").querySelector("strong").textContent);
          box.onchange=()=>{
            const saved=store(key,box.checked?"1":"0");
            draw(saved);
          };
        });
        return {boxes,anchor,heading:h};
      });
      function draw(saved=true) {
        let count=0, total=0;
        for(const {boxes,anchor,heading} of groups) {
          const done=boxes.filter(box=>box.checked).length;
          count+=done; total+=boxes.length;
          anchor.innerHTML=`<span>${esc(title(heading))}</span><b>${done} / ${boxes.length}</b><progress max="${boxes.length}" value="${done}"></progress>`;
        }
        $(".w-readout").textContent=`六条路线已完成 ${count} / ${total} 项。`+
          (saved?"点击路线前往对应任务。请在能出示记录后勾选。":"浏览器限制了本地存储，进度只在当前页面保留。");
      }
      draw();
    }

    function download(name,content,type="application/json") {
      const link=document.createElement("a");
      link.href=URL.createObjectURL(new Blob([content],{type}));
      link.download=name;
      link.click();
      setTimeout(()=>URL.revokeObjectURL(link.href),1000);
    }
    function attachExamples(root) {
      const el=document.createElement("div");
      el.className="ops-actions";
      el.innerHTML='<button class="w-tab" type="button">下载样例 JSON</button><button class="w-tab" type="button">下载复算脚本</button>';
      const {quality,windows,source}=data.practice;
      el.children[0].onclick=()=>download("practice.json",JSON.stringify({quality,windows},null,2));
      el.children[1].onclick=()=>download("practice.py",source,"text/plain;charset=utf-8");
      root.querySelector(".w-body").append(el);
    }

    function quality(root) {
      const $=card(root,"B · 同题配对","多答对四题，按时交付怎样变","教学数据 · 每题一次",
        '<div class="w-tabs"></div>'+kpis+'<div class="ops-bars"></div>'+note);
      attachExamples(root);
      const groups=data.practice.quality;
      choices(root,["全部任务",...groups.map(x=>x.name)],i=>{
        const q=data.practice.results.quality[i];
        const group=i?[groups[i-1]]:groups;
        const count=key=>group.reduce((s,r)=>s+r[key],0);
        $(".w-kpi-row").innerHTML=stats([["通过率变化",(q.deltaPP>0?"+":"")+number(q.deltaPP)+" 个百分点"],["新增 / 退化",count("gained")+" / "+count("lost")],["任务数",q.n]]);
        $(".ops-bars").innerHTML=q.passed.map((p,j)=>`<div><b>${j?"候选":"基线"} · 通过 ${p}，按时 ${q.delivered[j]}</b><span>${number(q.cost[j])} 卡秒 / 达标任务</span>
          <div class="ops-track"><i style="width:${100*q.delivered[j]/q.n}%"></i><i style="width:${100*(p-q.delivered[j])/q.n}%"></i></div></div>`).join("")+
          '<small>绿色为按时通过，橙色为迟到通过，其余为未通过。整条为同一组的全部任务。</small>';
        $(".w-readout").textContent=(q.approx95PP ?
          `通过率差的近似 95% 区间为 ${number(q.approx95PP[0])} 到 ${number(q.approx95PP[1])} 个百分点。` :
          `只有 ${q.discordant} 个结果不同的任务，本例不展示正态近似区间。`)+
          ["总体通过数增加，按时成功数反而减少。","短问答收益不能代表长工具。","先重放候选退化的五题，再查迟到的十一题。"][i];
      });
    }

    function activeIndex(items) {
      const anchor=location.hash.split("@")[1];
      return Math.max(0,items.findIndex(el=>el.id===anchor));
    }
    function jump(article,heading,label) {
      const ch=data.chapters.find(x=>x.title===article.querySelector("h1").textContent.trim());
      return `<a class="ops-jump" href="#ch:${encodeURIComponent(ch.id)}@${heading.id}">${esc(label)} ↓</a>`;
    }
    function triage(root) {
      const article=root.closest("article");
      const rows=[...article.querySelectorAll("h2")].filter(h=>/D\d\d /.test(h.textContent));
      const probes=[
        ["9 秒内步数、活跃行、已提交输出","步速和产出都没变时，先查每步活跃数。"],
        ["接收、可调度、获准执行、首采样、可见事件","先定位增加的等待落在哪个区间。"],
        ["空闲页、可用状态槽、等待释放的请求","全局页与状态槽分别做准入。"],
        ["同一轮各 rank 的入场与离场时刻","先追最后到达者在通信之前做了什么。"],
        ["连续前缀、窗口版本、分片、首次消费","命中长度相同仍可能需要重算。"],
        ["编译积压、已提交历史、试探与回退","请求超时后检查工作线程是否仍忙。"],
        ["原图跨度、有效 crop、池句柄和设备读完事件","区分完整命中、迟到取消和异步复制。"],
        ["有效行、图档位、补齐行和工作区峰值","保持同一输入，只替换一段的执行方式。"],
        ["专用目录、缓存键、TTL 和实际设备","先保护既有数据，禁止在混合目录中重复启动。"],
        ["微批号、共享权重的各路梯度、最后读者","检查延后计算引用的激活是否已换成下一条。"],
        ["相同目标、路由、前缀状态、计分空间","拿不到同状态记录时保留合并差异。"],
        ["派发、组完成、版本年龄、实际损失分母","先按互斥原因核对被丢弃和屏蔽的 token。"]
      ];
      const $=card(root,"D · 症状导航","手上应该先拿到哪份记录","12 个案例",
        control("symptom","选择现象",rows.map(h=>esc(h.textContent.replace(/^\d+\.\s*/,"").replace(/#$/,""))))+
        '<div class="ops-probe"></div>'+note);
      const choose=()=>{
        const i=+$("select").value;
        $(".ops-probe").innerHTML=`<b>${probes[i][0]}</b>${jump(article,rows[i],"查看 D"+String(i+1).padStart(2,"0"))}`;
        $(".w-readout").textContent=probes[i][1];
      };
      $("select").selectedIndex=activeIndex(rows);
      $("select").onchange=choose;
      choose();
    }

    function drop(root) {
      const {windows,results}=data.practice;
      const $=card(root,"D01 · 吞吐分解","同样每卡 14,000 tok/s，先查哪一项","固定宽度 · 教学窗口",
        '<div class="w-tabs"></div>'+kpis+'<div class="ops-factor"></div>'+note);
      attachExamples(root);
      choices(root,windows.slice(1).map(r=>"记录 "+r.name),i=>{
        const [base,row]=[results.windows[0],results.windows[i+1]];
        $(".w-kpi-row").innerHTML=stats([["每秒执行步数",number(row.stepsPerSecond)],
          ["每步活跃数",number(row.batch)],["每行提交",row.tokensPerRow.toFixed(4)]]);
        $(".ops-factor").innerHTML=[["步速",row.stepsPerSecond/base.stepsPerSecond],
          ["活跃数",row.batch/base.batch],["每行产出",row.tokensPerRow/base.tokensPerRow]].map(([label,ratio])=>
          `<div><span>${label}</span><div class="ops-track"><i style="width:${ratio*100}%"></i></div><b>${number(100*ratio)}%</b></div>`).join("")+
          '<small>每条按基线的 100% 对齐。三个比例相乘得到总吞吐比。</small>';
        $(".w-readout").textContent=`每卡 ${number(row.tokensPerSecond)} tok/s。只恢复基线步速可达 ${number(base.stepsPerSecond*row.batch*row.tokensPerRow)} tok/s。`+
          ["先定位多出的约 2.86 ms。","单改步速无效，核对首个拒绝点。","步速和每行提交都要查。"][i];
      });
    }

    function questions(root) {
      const article=root.closest("article");
      const headings=[...article.querySelectorAll("h3")].filter(el=>/^Q\d+\./.test(el.textContent));
      const answers=[...article.querySelectorAll("details")];
      const $=card(root,"E · 选题","先答再展开，用四项标准复盘","自评保存在本浏览器",
        control("question","选择题目",headings.map(h=>esc(h.textContent.replace(/#$/,""))))+
        '<div class="ops-probe"></div><div class="ops-rubric"></div>'+note);
      const current=()=>+$("select").value;
      const keys=["对象与分母","可复算过程","失效条件","验证实验"];
      const grade=i=>keys.map((_,k)=>read(`q:${i}:${k}`)==="1");
      function count(saved=true) {
        const i=current(),done=headings.filter((_,j)=>grade(j).every(Boolean)).length;
        $(".w-readout").textContent=`Q${i+1} 得 ${grade(i).filter(Boolean).length} / 4 分，完成四项自评的题目共 ${done} / ${headings.length} 道。`+(saved?"":"当前浏览器未允许保存。");
      }
      function choose() {
        const i=current();
        $(".ops-probe").innerHTML=`<b>${i>=18?"系统设计评审":"单项推演"}</b>${jump(article,headings[i],"前往 Q"+(i+1))}`;
        $(".ops-rubric").innerHTML=keys.map((label,j)=>`<label class="ops-check"><input type="checkbox" ${grade(i)[j]?"checked":""}>${label}</label>`).join("");
        $(".ops-rubric").querySelectorAll("input").forEach((box,k)=>box.onchange=()=>count(store(`q:${i}:${k}`,box.checked?"1":"0")));
        count();
      }
      $("select").selectedIndex=activeIndex(headings);
      $("select").onchange=choose;
      answers.forEach((details,i)=>{
        const button=document.createElement("button");
        button.type="button";
        button.className="w-tab ops-rate";
        button.textContent=`为 Q${i+1} 自评`;
        button.onclick=()=>{$("select").value=String(i);choose();root.scrollIntoView({block:"center"});$("select").focus({preventScroll:true});};
        details.append(button);
      });
      choose();
    }

    function release(root) {
      const rows=[...root.closest("article").querySelectorAll("tbody tr")].filter(tr=>/^\d{2} /.test(tr.cells[0].textContent));
      const optional=new Set(["05","08","11"]);
      const $=card(root,"F · 发布证据","哪些条件仍未核实","仅在本页编辑 · 导出后自行保管",
        `<label>变更编号与基线编号<input type="text" maxlength="100" data-ops="release-id" autocomplete="off" placeholder="只填非敏感标识"></label>
        <div class="ops-gates">${rows.map(tr=>{
          const name=tr.cells[0].textContent;
          return `<div class="ops-gate"><label>${esc(name)}
            <select><option>未核实</option><option>通过</option><option>未通过</option>${optional.has(name.slice(0,2))?"<option>不适用</option>":""}</select></label>
            <label>证据编号或理由<input autocomplete="off" maxlength="120" placeholder="不填写用户数据" type="text"></label></div>`;
        }).join("")}</div>
        <div class="ops-check-result" aria-live="polite"></div>
        <button class="w-tab" type="button" data-export>导出当前记录 · JSON</button>
        <small>仅整理判断依据。切换书内章节时暂存，刷新或关闭标签页会清空。请先导出。</small>`);
      if (draft) {
        $('[data-ops="release-id"]').value=draft.id;
        root.querySelectorAll(".ops-gate").forEach((el,i)=>{
          el.querySelector("select").value=draft.gates[i].status;
          el.querySelector("input").value=draft.gates[i].evidence;
        });
      }
      function update() {
        const id=$('[data-ops="release-id"]').value.trim();
        const gates=[...root.querySelectorAll(".ops-gate")].map((el,i)=>{
          const status=el.querySelector("select").value;
          const evidence=el.querySelector("input").value.trim();
          el.dataset.state=status==="未通过"?"stop":status==="未核实"||!evidence?"hold":"ok";
          return {name:rows[i].cells[0].textContent,status,evidence};
        });
        const failed=gates.filter(g=>g.status==="未通过");
        const missing=gates.filter(g=>g.status==="未核实" || !g.evidence);
        const message=failed.length?`停止推进，${failed.length} 项未通过。按预案判断是否回退。`:
          missing.length || !id || rows.length!==12?"证据不足，暂停扩流。"+(!id?"缺少变更与基线编号。":""):
          "条目已填齐，交负责人独立复核。尚未执行发布。";
        const summary=$(".ops-check-result");
        summary.dataset.state=failed.length?"stop":missing.length || !id?"hold":"ok";
        summary.textContent=message+` 已记录 ${gates.length-missing.length} / 12 项。`;
        draft={id,gates,message};
        return draft;
      }
      root.addEventListener("input",update);
      root.addEventListener("change",update);
      $("[data-export]").onclick=()=>{
        const report={...update(),created:new Date().toISOString(),reference:data.commits.DeepInfer.commit};
        download("release-review.json",JSON.stringify(report,null,2));
      };
      update();
    }

    return Object.fromEntries(Object.entries({
      progress,quality,config,triage,drop,questions,release
    }).map(([name,mount])=>["ops-"+name,{mount}]));
  }
  return {widgets,inspect,prepareTables,envId,envHref,reference,matches};
})();
