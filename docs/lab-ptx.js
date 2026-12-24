// Byte- and lane-level teaching models. No PTX is compiled or dispatched.
(() => {
  "use strict";
  const {num,esc}=window.LabModel;
  const list=n=>Array.from({length:n},(_,i)=>i);
  const hex=(v,n=2)=>v.toString(16).toUpperCase().padStart(n,"0");
  const titles=[["dp4a","点积掩码"],["prmt","字节重排"],["bank","共享内存"],["tmem","MMA 与 TMEM"],["tma","异步屏障"],["warp","线程与集群"]];
  const adr="https://docs.nvidia.com/cuda/parallel-thread-execution/index.html";
  const lane=(a,b,on=false)=>`<div class="pt-cell ${on?"set":""}"><span>${a}</span><b>${b}</b></div>`;
  function render(ctx,el) {
    const {group,mark,buttons,tiles,message,chapter,fields,src}=ctx;
    el.innerHTML=`<div class="lx-cardline"><h2>从输入算出指令结果</h2><span class="lx-tag">浏览器语义模拟</span></div>
      ${group("instruction",titles,ctx.s.ptx)}
      <div class="pt-controls"></div><div class="pt-out" aria-live="polite"></div>
      <small>缩小的标量与布局例子，只解释数据依赖，不生成 GPU 指令，也不测硬件性能。<a href="${adr}" target="_blank" rel="noopener">NVIDIA PTX ISA ↗</a></small>`;
    const panel=el.querySelector(".pt-controls"), out=el.querySelector(".pt-out");
    const set=x=>{ctx.commit(x);draw();};
    const instruction=(label,desc)=>`<h3>${label}</h3><p>${desc}</p>`;
    function draw() {
      const s=ctx.s;
      mark(el,"instruction",s.ptx);
      if(s.ptx==="dp4a"){
        panel.innerHTML=instruction("dp4a.s32.s32　用点积打包 4 个比较结果","从低字节到高字节点击翻转。命中是带符号的 0xFF，权重常量为 0xF8FCFEFF。")+
          group("bit",list(4).map(i=>[i,`字节 ${i} · ${s.nib>>i&1?"FF":"00"}`]),-1);
        panel.querySelectorAll("[data-bit]").forEach((e,i)=>e.setAttribute("aria-pressed",String(!!(s.nib>>i&1))));
        buttons(panel,"data-bit",i=>set({nib:s.nib^(1<<i)}));
        out.innerHTML='<div class="pt-array">'+list(4).map(i=>lane(`${-(s.nib>>i&1)} × −${2**i}`,(s.nib>>i&1)*2**i,s.nib>>i&1)).join("")+'</div>'+
          tiles([["点积",s.nib],["四位掩码",s.nib.toString(2).padStart(4,"0")],["追加到 0xA","0xA"+hex(s.nib,1)]])+
          src("DeepSelect","csrc/cuda_kernels/common_parts.cuh#L1412-L1436","对照 hit_mask")+" · "+chapter("10");
      }else if(s.ptx==="prmt"){
        const inBytes=[17,34,51,68,136,153,170,187],codes=list(4).map(i=>(s.selector>>(4*i))&15);
        panel.innerHTML=instruction("prmt.b32　四个半字节控制四个输出字节","通用模式。输入 A 和 B 均从低字节开始。0–7 直接选择，8–F 对选中字节的符号位进行复制。")+
          '<div class="pt-array pt-eight">'+inBytes.map((v,i)=>lane(`${i<4?"A":"B"} · ${i}`,hex(v),codes.some(c=>(c&7)===i))).join("")+'</div>'+
          '<div class="lx-fields">'+codes.map((n,i)=>`<label>输出 ${i} 的选择码<select data-code="${i}">${list(16).map(j=>`<option value="${j}" ${n===j?"selected":""}>${hex(j,1)} · ${j&7}${j>=8?" 符号":""}</option>`).join("")}</select></label>`).join("")+'</div>';
        panel.querySelectorAll("[data-code]").forEach((f,i)=>f.onchange=()=>set({selector:(s.selector&~(15<<(4*i)))|(+f.value<<(4*i))}));
        const bytes=codes.map(c=>c<8?inBytes[c]:(inBytes[c&7]&128?255:0));
        out.innerHTML=`<div class="pt-array">${bytes.map((v,i)=>lane("源 "+(codes[i]&7),hex(v),true)).join("")}</div>`+
          message(`选择码 0x${hex(s.selector,4)}，输出寄存器 0x${bytes.slice().reverse().map(v=>hex(v)).join("")}。寄存器十六进制按高位在左书写。`)+chapter("06","观察反量化中的字节布局");
      }else if(s.ptx==="bank"){
        const banks=list(32).map(()=>[]);
        list(32).forEach(i=>banks[(i*s.stride)%32].push(i));
        const used=banks.filter(b=>b.length).length, max=s.stride?Math.max(...banks.map(b=>b.length)):1;
        panel.innerHTML=instruction("共享内存　看一次 warp 读落到哪些 bank","每个 lane 读一个 32 位字，起始地址为 0，bank = (lane × 步长) mod 32。每格下方列出命中的 lane 数。")+
          group("stride",[0,1,2,8,32,33].map(n=>[n,n+" 字"]),s.stride)+fields(s,[["stride","自定义步长 / 32 位字"]]);
        buttons(panel,"data-stride",v=>set({stride:+v}));
        out.innerHTML='<div class="pt-array pt-eight">'+banks.map((b,i)=>lane("B"+i,b.length,b.length)).join("")+'</div>'+
          tiles([["使用的 bank",used+" / 32"],["每 bank 最多不同地址",max],["相邻地址差",s.stride*4+" B"]])+
          message(!s.stride?"同一地址读取可广播。32 个 lane 同时命中一个 bank 并不必然发生冲突。":
            `最忙 bank 收到 ${max} 个不同字的请求。这是标量加载模型，不能直接套到向量指令或 swizzle 后的地址。`)+chapter("13");
      }else if(s.ptx==="tmem"){
        const z=s.factor, result=[z+6,2*z+8,3*z+12,6*z+16];
        panel.innerHTML=instruction("tcgen05　先看乘加，再检查列区间","把矩阵乘缩成 A = [[1,2],[3,4]]、B = [[x,2x],[3,4]]，初始累加器为 0。下方另按 head64 的真实列布局试分配。")+
          fields(s,[["factor","B 的 x"],["tile","尝试分配列数"]]);
        const cols=[[0,256,"O"],[256,384,"Q"],[384,400,""],[400,464,"P"],[464,512,""]];
        out.innerHTML=`<div class="pt-array">${result.map((v,i)=>lane(`C[${i>>1},${i%2}]`,num(v),true)).join("")}</div>
          <div class="pt-cols">${cols.map(([a,b,label])=>`<span style="width:${(b-a)/512*100}%" class="${label?"filled":""}">${label}</span>`).join("")}
          <b style="left:${s.tile/512*100}%"></b></div>
          <p>O [0,256)　Q [256,384)　P [400,464)　竖线为分配边界。</p>`+
          message(s.tile<464?`${s.tile} 列覆盖不了末端 464，不能按此布局发射。`:"512 列覆盖这三段。列范围通过不等于硬件执行已验证。",s.tile<464?"error":"")+
          src("FlashMLA","csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L77-L85","head64 布局");
      }else if(s.ptx==="tma"){
        const events=["初始化","到达并登记","完成 1 KiB","完成 2 KiB","消费者读取","交还缓冲"];
        panel.innerHTML=instruction("TMA 与 mbarrier　数据什么时候可读","单次阶段用一个生产者登记两笔 1 KiB 的异步拷贝。抵达计数和待完成字节都归零，等待方才可通过。")+
          group("tma",events.map((x,i)=>[i,x]),s.tma);
        buttons(panel,"data-tma",v=>set({tma:+v}));
        const i=s.tma;
        out.innerHTML=tiles([["本轮未到达",i?0:1],["本轮未完成字节",[0,2048,1024,0,0,0][i]],["缓冲所有者",["生产者","拷贝中","拷贝中","可交接","消费者","可复用"][i]]])+
          message(["初始化时本轮到达计数为 1。","已到达，事务仍在飞行。","只有半块完成，仍不可读。","本轮已完成，等待方核对相位。","消费尚未结束，不可覆写。","显式完成消费后，下一轮可复用槽位。"][i])+
          '<div class="lx-actions"><button data-again>重新开始</button><button data-tma-next>下一事件 →</button></div>'+chapter("06");
        out.querySelector("[data-again]").onclick=()=>set({tma:0});
        out.querySelector("[data-tma-next]").onclick=()=>set({tma:(i+1)%events.length});
      }else{
        panel.innerHTML=instruction("Warp、Warpgroup 和 CTA Cluster","观察每个 CTA 有 512 个线程的示例。一个 warp 为 32 线程，连续 4 个 warp 组成一个 warpgroup。")+
          fields(s,[["thread","CTA 内线程号 0–511"],["cluster","每集群 CTA 数"]]);
        out.innerHTML='<div class="pt-array">'+list(16).map(i=>lane("WG"+(i>>2),"W"+i,i===(s.thread>>5))).join("")+'</div>'+
          tiles([["Lane",s.thread%32],["Warp / 组",(s.thread>>5)+" / "+(s.thread>>7)],["集群线程总数",512*s.cluster]])+
          message("上图只画当前 CTA。跨 CTA 的数据使用要另核对集群同步与目标共享内存的寿命。线程总数不能用于推断实际驻留。")+chapter("13");
      }
      panel.querySelectorAll("[data-param]").forEach(f=>f.onchange=()=>{if(f.value&&f.validity.valid)set({[f.dataset.param]:ctx.fromEl(f)});else f.reportValidity();});
    }
    buttons(el,"data-instruction",ptx=>set({ptx}));
    draw();
  }

  window.Labs.mounts.envptx=ctx=>{
    const {root,heading,group,buttons,mark,grid,message,data,chapter}=ctx;
    ctx.envLab(root);
    const table=root.querySelector(".lab-card");
    const symbols=table.nextElementSibling;
    const header=root.querySelector(".lab-header");
    header.outerHTML=heading("envptx","对照两个启动配置，跟到生效代码。切换到 PTX 面板可逐字节、逐线程做手算。")+
      group("workbench",[["env","62 项配置与差异"],["ptx","PTX 与算子实验"]],ctx.s.ptMode);
    const stage=document.createElement("section");
    stage.className="lx-card pt-body";
    table.before(stage);render(ctx,stage);
    const diff=document.createElement("details");
    diff.className="lx-diff";
    diff.innerHTML=`<summary>对比两份配置 · 声明值与派生结果</summary>
    <p class="lx-sub">同一引擎和进程角色下对照。只粘贴 DEEPINFER_ 开头的名值对，不要填写敏感信息。比较内容不进入保存记录和链接。</p>
    <div class="lx-fields"><label>引擎<select data-diff-engine><option>NORMAL</option><option>PROMPT</option><option>COMPLETION</option></select></label>
    ${ctx.field(ctx.s,"ep","EP") }${ctx.field(ctx.s,"enp","ENP")}</div>
    <div class="lx-two"><label>A · 基线<textarea rows="5" autocomplete="off" spellcheck="false">DEEPINFER_USE_NEXTN_DECODE=3
DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=0</textarea></label>
    <label>B · 变更<textarea rows="5" autocomplete="off" spellcheck="false">DEEPINFER_USE_NEXTN_DECODE=3
DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=8
DEEPINFER_BATCH_INVARIANT=1</textarea></label></div>
    <div class="lx-result" aria-live="polite"></div>${chapter("附录C","核对定义和实际调用")}`;
    table.querySelector(".ops-lab-config").after(diff);
    function compare(){
      const get=k=>+diff.querySelector('[data-param="'+k+'"]').value;
      const mode=diff.querySelector("[data-diff-engine]").value,ep=get("ep"),enp=get("enp");
      const [a,b]=[...diff.querySelectorAll("textarea")].map(input=>window.Handbook.inspect(input.value,mode,ep,enp,true,false));
      const messages=[a,b].map((r,i)=>r.invalid.length||r.risks.length?message((i?"B":"A")+" · "+[...r.invalid,...r.risks].join(" "),"warn"):"").join("");
      const result=diff.querySelector(".lx-result");
      if(a.invalid.length||b.invalid.length){result.innerHTML=messages;return;}
      const value=(r,k)=>String(r.values[k]??"未设置")+(r.seen.has(k)?"":"（默认）");
      const rows=data.environVars.flatMap(e=>{
        const k=e.name.slice(10);
        return value(a,k)===value(b,k)?[]:[[k,value(a,k),value(b,k)]];
      });
      for(const [label,fn] of [["主干物理槽 / 卡",r=>r.slots],["解码环",r=>r.ring],["候选容量",r=>r.top],["设备放置",r=>r.placement],
        ["捕获 · 主 / 采样 / 草稿",r=>r.graphs.map(x=>x?"开":"关").join(" / ")],["GC 间隔",r=>r.values.GC_INTERVAL_STEP*(mode==="COMPLETION"?10:1)]]){
        rows.push([label,fn(a),fn(b)]);
      }
      result.innerHTML=messages+grid(["变量与派生项","A","B"],rows)+message("按 driver 计算。未核验实际设备、环境覆盖与跨 rank 一致性。未通过运行约束检查的字段不能据此放行。");
    }
    const picker=table.querySelector(".ops-lab-config");
    const access=k=>picker.querySelector('[data-ops="'+k+'"]');
    const config=access("config"),actions=document.createElement("div");
    actions.className="lx-actions";
    actions.innerHTML='<button type="button" data-current>读取实验参数</button><button type="button" data-use>采用已核验的数值项</button>';
    picker.append(actions);
    function fromShared(){
      const s=ctx.s;
      const pairs={ACCELERATOR:s.hw==="ascend"?"ascend":"nvidia",USE_NEXTN_DECODE:s.nextn,
        YOCO_PREFILL_TRUNCATION_MODE:s.ced?"compact":"off",YOCO_PREFILL_KEEP_TOKENS:s.keep,
        MAX_BACKTRACKING_TOKENS:s.rollback,OVERRIDE_NUM_EXTRA_EXPERTS:s.redundant,ENGRAM_FORCE_GPU_STORAGE:+!s.host,
        ENABLE_MTP_VARLEN:+s.variable,BATCH_INVARIANT:+s.inv};
      config.value=Object.entries(pairs).map(([k,v])=>"DEEPINFER_"+k+"="+v).join("\n");
      for(const k of ["ep","enp"])access(k).value=ctx.sizes.indexOf(s[k]);
      config.dispatchEvent(new Event("input",{bubbles:true}));
    }
    actions.querySelector("[data-current]").onclick=fromShared;
    actions.querySelector("[data-use]").onclick=()=>{
      const ep=ctx.sizes[+access("ep").value],enp=ctx.sizes[+access("enp").value];
      const result=window.Handbook.inspect(config.value,access("mode").selectedOptions[0].textContent,ep,enp,access("rank").value==="0",access("seed").checked);
      if(result.invalid.length||result.risks.length){ctx.toast("先检查冲突和未核验项");return;}
      const v=result.values;
      if(v.YOCO_PREFILL_TRUNCATION_MODE==="mask"){ctx.toast("容量模型只区分 compact 和 off");return;}
      const patch={hw:v.ACCELERATOR==="ascend"?"ascend":"sm100",ep,enp,host:!v.ENGRAM_FORCE_GPU_STORAGE,
        nextn:v.USE_NEXTN_DECODE,keep:v.YOCO_PREFILL_KEEP_TOKENS,rollback:v.MAX_BACKTRACKING_TOKENS,
        redundant:v.OVERRIDE_NUM_EXTRA_EXPERTS,inv:v.BATCH_INVARIANT,variable:v.ENABLE_MTP_VARLEN,ced:v.YOCO_PREFILL_TRUNCATION_MODE==="compact"};
      if(!Object.entries(patch).every(([k,x])=>ctx.valid(k,x))||ctx.budget(ctx.normalize({...ctx.s,...patch})).errors.length){ctx.toast("核对 DP、CP 整除条件和参数范围");return;}
      ctx.commit(patch);ctx.toast("已更新平台、EP、ENP、驻留、窗口、冗余、推测和批不变性。其余配置仅用于检查。");
    };
    fromShared();
    diff.oninput=compare;compare();
    const mode=value=>{
      ctx.commit({ptMode:value});mark(root,"workbench",value);table.hidden=value!=="env";stage.hidden=value!=="ptx";
      const search=table.querySelector("#ep-q");
      if(value==="ptx"&&search.value){search.value="";search.dispatchEvent(new Event("input"));}
      symbols.hidden=false;
    };
    buttons(root,"data-workbench",mode);mode(ctx.s.ptMode);
  };
})();
