/* Lab 5 follows logical dependencies. The four rows are an illustrative schedule,
   never timestamps measured on the cited machines. */
(() => {
  "use strict";
  const {data,bytes,num,budget}=window.LabModel;
  const source=Object.values(data.requestTraces).flatMap(x=>x.steps);
  const scenes={
    hit:["前缀与窗口命中",1,"先区分逻辑命中、有效读取和设备就绪。"],
    cold:["冷启动",1,"没有可用前缀，从输入开始计算。"],
    window:["只缺 SWA 快照",2,"全局记录仍可复用，补算历史尾部的局部窗口。"],
    shard:["3FS 分片超时",2,"假设一片超时、一片版本落后，等待另外四个同版片。"],
    reject:["草稿部分接受",9,"验证通过的草稿与目标输出按实际数量提交。"],
    slow:["跨域专家慢卡",14,"区分最后到达的 rank 与在通信中等待最久的 rank。"],
    cancel:["图像请求取消",1,"在 worker 回报之前取消，不让迟到的句柄重新入队。"],
    resume:["A4 跨版本恢复",9,"按第 19D 章的六个目标追踪 KV、逻辑专家与模型版本。"]
  };
  const resources=["入口与调度","设备计算","通信与传输","持久状态"];
  const nodeNames=["客户端","调度","3FS","主机","视觉","Prefill","Decode","专家"];
  // The lane, start and span describe deliberately overlapping example intervals.
  const events=[
    [0,0,2,0,1],[2,2,5,2,3],[1,2,4,4,5],[2,7,4,3,5],
    [1,8,7,5,5],[1,15,2,5,5],[1,17,3,5,5],[3,20,5,5,6],
    [0,0,4,1,6],[3,0,2,6,6],[1,4,1,6,6],[1,5,3,6,6],
    [1,8,4,6,6],[2,12,5,6,7],[1,17,2,7,6],[1,19,3,6,6]
  ];
  const recovery=[
    ["接收 A4 的前半段",0,0,2,0,1,0,"记录题目、effort 和工具调用游标。"],
    ["v40 生成目标 1–3",1,2,5,1,6,3,"在输入行上保存专家选择，拒绝的试探位置不算动作。"],
    ["保存本段路由与 KV",3,7,2,6,3,3,"记清已提交目标与下一个待消费 token 的差别。"],
    ["A4 暂停，切给训练",0,9,1,1,5,3,"这次更新消费已经齐备的其他样本，A4 仍在途。"],
    ["训练得到 v41",1,10,5,5,6,3,"相同一组设备分时执行，生成进度仍留在旧状态中。"],
    ["按检查点边界恢复",2,15,2,3,6,3,"重用本条轨迹的历史，不能把它当成新版线上前缀缓存。"],
    ["v41 续写目标 4–6",1,17,5,6,6,6,"第 4 位预测目标为 55。重放时还需还原 v40 生成的历史状态。"],
    ["释放独占缓存，交付轨迹",3,22,2,6,1,6,"拼接逻辑专家记录。v42 计分时按生成段分别核对年龄与损失。"]
  ];
  function sceneModel(s) {
    const active=s.scene, r=budget(s), resume=active==="resume",cancel=active==="cancel";
    const pre=s.trace<=8, first=pre?1:9, end=cancel?3:pre?8:16;
    const B=active==="cold"?0:Math.floor(s.ctx*s.hit/100/128)*128;
    const lost=active==="window"?Math.min(128,B):0, q=s.ctx-B+lost, tail=s.ced?Math.min(s.keep,q):q;
    const arr=[];
    for(let step=first;step<=end;step++){
      const base=source[step-1], rec=resume?recovery[step-9]:null;
      let [lane,start,duration,from,to]=rec?rec.slice(1,6):events[step-1];
      let title=rec?rec[0]:base.title;
      let detail=rec?rec[7]:base.microDetail, meaning=rec?"入训需要可靠的分段路由、奖励和监督位置。":base.macroRole;
      let condition="",skip=false;
      const commit=s.nextn?Math.min(s.nextn,s.accepted)+1:1;
      if(!rec){
        if(step===1) {detail=`生产问答中的 CHECK 查询前缀元数据。本例按 128 对齐，命中 ${num(B)} 个位置。${cancel?"图像处理请求仍在途。":""}`;meaning="缓存身份、窗口快照与普通 KV 页分开判断。";}
        if(step===2){
          detail=`按 ${s.ec} 编码，${B/128} 页全局有效载荷 ${bytes(B*r.bpt)}。先读入主机共享内存，随后分层换入设备。`;
          meaning=lost?`窗口缺失，需要补算 ${lost} 个历史位置。`:"传输完成时间要与第一次消费的时间比较。";
          if(!B){skip=true;detail="没有可恢复的前缀。不需要从 3FS 读取历史页。";}
          if(active==="shard"&&B){
            duration+=4;
            detail+=` 一片超时，一片版本不符，其余 ${s.ec==="4+2"?4:10} 片校验通过后重建。`;
            meaning="若再缺一片，不能拿旧片凑数。停止这次复用，另做冷算容量评估。";
          }
          if(cancel){title="撤销调度资格";from=1;to=4;lane=0;start=2;duration=1;skip=false;detail="从在途集合移除请求，禁止后续迟到结果重新入队。";meaning="尚未交付的池块由结果接收方负责清理。";}
        }
        if(step===3&&cancel){title="迟到结果归还句柄";from=4;to=3;lane=3;start=5;duration=2;detail="检查请求身份。发现已取消后归还迟到的池块，本例没有在途 H2D。";meaning="如已提交异步拷贝，等最后读取完成事件后才可复用。";}
        if(step===3&&!cancel&&s.ctx-B<1024){skip=true;detail="当前新增跨度放不下完整横图。本次按纯文本新增段演算。";meaning="不要截断图像后继续沿用原有位置映射。";}
        if(step===4){
          title=s.host?"L0 前预取主机表分片":"设备上的 Engram 分片查表";
          from=s.host?3:5;
          detail=s.host?"按 token ID 提前算行号。主机 GET 每行 256 B，另从设备侧读取 8 B 缩放。":"表和缩放驻留设备，按 ENP 查找归属，不套用主机 RDMA 估算。";
          meaning="逻辑取数 264 B/行。通信量另受位置和重复行影响，不能直接乘 48 当作网卡负载。";
        }
        if(step===5){detail=`编码器推进 ${num(q)} 个位置，其中 ${lost} 个用于恢复窗口。L2、L8、L14 写入压缩记录。`;meaning="首层与插入 Engram 的边界必须分别判断融合条件。";}
        if(step===6){detail=`L20 投影新增段的 KV。解码器本轮处理 ${num(tail)} 个查询，候选池上限为 2,048 × 8。`;meaning="压缩查询不等于缩短全部历史。";}
        if(step===7){if(!tail)skip=true;detail=s.ced?`解码器末尾 ${num(tail)} 行重新建立局部状态。保留长度下限为 ${128+s.rollback}。`:"关闭截断，解码器对新增行执行完整查询。";}
        if(step===8){
          detail=`主机短期快照与完整活动状态分开理解。当前开源布局推算每槽 ${num(r.slotBytes)} B，整条全局记录净载荷 ${bytes(r.net)}。`;
          meaning="移交时核对缓存版本、页表、状态和下一次消费位置。";
        }
        if(step===9)detail=`CP=${s.cp}。CPU 预留最坏情况需要的 ${1+s.nextn} 个位置，等到实际接受结果到达再修正。`;
        if(step===10&&!s.nextn){skip=true;detail="已关闭推测，不读取上一轮草稿。";meaning="可直接由目标模型预测。";}
        if(step===11&&(!s.variable||!s.nextn)){skip=true;detail="固定宽度路径跳过动态预算与置信度重排。可在实验参数中开启动态验证。";meaning="基准图采用固定验证宽度，不能直接外推动态验证收益。";}
        if(step===14){
          if(s.hw==="ascend"){title="Ascend 专家分发与合并";detail="使用设备通信后端核实实际分发和收回，不能沿用 NVIDIA 的 NVLink 分支。";meaning="记录每个专家的行数和最晚到达时刻。";}
          else if(s.domain>=s.ep){title=`单域 EP${s.ep} 的专家执行`;detail="同一高速域内，布局和精度支持时可使用 Mega-MoE。跨域对照为 DeepEP Hybrid Dispatch → 分组 GEMM → Combine。";meaning="单域与跨域的缓冲、等待点和带宽模型不同。";}
          else {
            title=`跨域 EP${s.ep} 的专家分发与合并`;
            detail=`高速域含 ${s.domain} 卡。本例沿 DeepEP Hybrid Dispatch、DeepGEMM 分组矩阵乘与 DeepEP Combine 追踪收发。实际路径还受后端配置影响。`;
          }
          if(active==="slow"){duration+=6;detail+=" 四个代表 rank 的入场时刻为 2、2、3、10 ms。最后入场者可能在上一层被拖慢。";}
        }
        if(step===16){detail=`一个示例请求确认 ${commit-1} 个草稿和一个目标输出，共 ${commit} 个。未提交的预留不应成为后续历史。`;meaning="全批平均提交量另行统计。固定轨迹的验证不能替代自由采样。";}
        if(step===12&&s.ctx<=512){detail="有效历史不超过 512，直接生成可用下标。较长上下文会对候选池重选。";}
        if(step===13&&s.ctx<512)meaning="210 KiB 是两路都读满的上界。实际有效位置更少。";
        if(active==="shard"&&step>=4&&pre)start+=4;
        if(active==="cold"&&step>=4&&pre)start-=1;
        if(active==="slow"&&step>=15)start+=6;
        if(step===10&&s.nextn)meaning="候选来自上一轮，当前阶段读取已有记录，不能把草稿前向时间再加一次。";
        if(step===11&&s.variable)condition="实际 Q 取决于动态预算";


      }
      const info=rec?[`A4 · ${rec[6]} / 6 个目标`,"版本身份、KV 与动作边界","样本级状态","报告机制示例"]:
        ({1:[num(s.ctx)+" 个输入位置",`命中 ${num(B)}`,"元数据查询","入口服务"],
          2:cancel?["已取消","无输出","请求 ID","调度"]: [B/128+" 个完整页",bytes(B*r.bpt),"逻辑净载荷","3FS 与主机"],
          3:cancel?["句柄回收","未执行前向","主机缓冲","worker"]:skip?["纯文本","无图片","—","跳过"]:null,
          4:[num(q)+" × 48 槽","256 B + 8 B","表值与缩放","ENP"+s.enp],
          5:[`[${num(q)}, 4, 5120]`,"BF16 激活","逻辑形状","CP 重排前"],
          6:[num(q)+" → "+num(tail),"L20 生成候选池","上限 16,384","全局 KV"],
          7:[`[${num(tail)}, 4, 5120]`,"BF16 激活","窗口 128","L20–L39"],
          8:[num(r.pageCount)+" 页",bytes(r.net),"完整状态 "+bytes(r.slotBytes),"活动移交"],
          9:[s.b+" 条 / 副本","长度与 remap","主机元数据","调度"],
          10:[s.b+" × "+s.nextn,"候选位置上限","来自上轮","DSpark"],
          11:[num(r.queries)+" 行上限",condition||"固定宽度","查询行","目标验证"],
          12:["最多 16,384 → 512","满行 32 KiB","v3 单 CTA 参考分支","DeepSelect"],
          13:["64 头 · 128 + 512","满行 210 KiB","单行逻辑读取","融合注意力"],
          14:["384 选 6 + 共享","5,376 B / 份","FP8 派发示例","EP"+s.ep],
          15:["[Q, 4, 5120]","边界下界 10d","BF16","mHC"],
          16:["词表 129,280",commit+" 个提交","单条示例","目标采样"]}[step]||[base.tensorShape,base.memoryIo,base.dtype,base.hardwareUnit]);
      arr.push({step,base,lane,start,duration,from,to,title,detail,meaning,info,skip,done:rec?.[6]});
    }
    return {arr,B,q,lost,pre,r,resume,cancel,first,end};
  }
  function diagram(ev,model){
    const {resume}=model;
    const nodes=resume?["worker","调度","数据","留档","环境","训练","生成","专家"]:nodeNames;
    const active=n=>!ev.skip&&(ev.from===n||ev.to===n);
    const w=320;
    const cells=nodes.map((name,i)=>{
      const x=i%4*81+2,y=6+Math.floor(i/4)*75;
      return `<g transform="translate(${x} ${y})"><rect rx="7" width="72" height="33" class="${active(i)?"lx-hot":""}"/><text x="36" y="21">${name}</text></g>`;
    });
    const a=(ev.from%4)*81+38,b=(ev.to%4)*81+38,y=id=>id<4?39:81;
    const path=a===b&&ev.from===ev.to?`M ${a-14} ${y(ev.from)} Q ${a} 60 ${a+14} ${y(ev.from)}`:`M ${a} ${y(ev.from)} V60 H${b} V${y(ev.to)}`;
    const flow=ev.skip?"本条件下跳过":nodes[ev.from]+" → "+nodes[ev.to];
    return `<div class="lx-topology"><svg viewBox="0 0 ${w} 120" role="img" aria-label="${flow}"><defs><marker id="lx-direction" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 Z" fill="var(--accent)"/></marker></defs>
      ${cells.join("")}${ev.skip?"":`<path class="lx-wire" d="${path}" marker-end="url(#lx-direction)"/>`}</svg><b>${flow}</b></div>`;
  }
  function timing(ev,{arr}){
    const max=Math.max(...arr.map(e=>e.start+e.duration));
    return `<div class="lx-lanes">${resources.map((res,i)=>`<div><small>${res}</small><div>${arr.filter(e=>e.lane===i).map(e=>
      `<button type="button" title="S${e.step} · ${e.title}" class="${e.skip?"skipped":""}" aria-pressed="${e.step===ev.step}" data-line="${e.step}"
        style="left:${e.start/max*100}%;width:${e.duration/max*100}%">${e.step}</button>`).join("")}</div></div>`).join("")}
      <small>教学时序 · 横轴为相对顺序与重叠示意。虚线块表示跳过，宽度不表示实测时长。</small></div>`;
  }

  window.LabModel.trace=sceneModel;
  window.Labs.mounts.tracer=ctx=>{
    const {root,heading,group,mark,buttons,message,hop,chapter,esc}=ctx;
    const $=sel=>root.querySelector(sel);
    root.innerHTML=heading("tracer","跟着一条请求观察数据移动、等待和提交。选场景后逐步前进，也可以直接点时间线上的编号。")+
      `<section class="lx-card"><div class="lx-trace-top">${group("sc",[["prefill_128k","Prefill　S1–S8"],["decode_ep64","Decode　S9–S16"]],ctx.s.trace<=8?"prefill_128k":"decode_ep64")}
      <label>场景<select id="tr-scene">${Object.entries(scenes).map(([k,[name]])=>`<option value="${k}">${name}</option>`).join("")}</select></label></div>
      <p class="lx-sub" id="tr-subtitle"></p>
      <div class="lx-tr-controls"><button id="tr-prev">← 上一步</button><button id="tr-play">播放</button><button id="tr-next">下一步 →</button><button id="tr-reset">重置</button></div>
      <div id="tr-steps"></div>
      <div id="tr-detail" aria-live="polite"></div></section>`;
    if ((ctx.s.scene==="cancel" && ctx.s.trace>3)||(ctx.s.scene==="resume"&&ctx.s.trace<=8))
      ctx.commit({scene:"hit"});
    let timer=null;
    function stop(){clearInterval(timer);timer=null;$("#tr-play").textContent="播放";}
    function draw(){
      const s=ctx.s, m=sceneModel(s), {arr,r,pre,first,end,resume,cancel}=m;
      const ev=arr.find(e=>e.step===s.trace)||arr[0];
      const {base,step}=ev;
      mark(root,"sc",pre?"prefill_128k":"decode_ep64");
      $("#tr-scene").value=s.scene;
      $("#tr-subtitle").textContent=scenes[s.scene][2]+(resume?" 教学轨迹，独立于服务批量。":` 本轮 ${num(s.ctx)} 位置 · CP${s.cp} · EP${s.ep} · ${s.b} 条 / 副本。`);
      $("#tr-steps").innerHTML=arr.map(({step:id,skip,title})=>`<button data-st="${id-first}" aria-label="S${id} ${title}" title="${esc(title)}" aria-pressed="${step===id}" class="${skip?"skipped":""}">S${id}</button>`).join("");
      const count=step===16?1+s.accepted:0, prefix=m.B, newPages=Math.ceil(s.ctx/128);
      const ledger=resume?[["已提交目标",ev.done+" / 6"],["在途样本",step===16?"已完成":"A4"],["当前设备",["接入","v40","v40 暂停","训练","更新到 v41","v41","v41","交付"][step-9]],["归档路由",step<10?"空":step<15?"位置 1–3":"位置 1–6"]]:
        cancel?[["调度资格",step===1?"待处理":"撤销"],["主机句柄",step===3?"已归还":"尚未交付"],["设备前向","未启动"],["输出",0]]:
        pre?[["复用前缀",num(prefix)],["新增与重放",num(m.q)],["本请求页数",num(newPages)],["已交付",step===8?"首个输出":"等待"]]:
        [["历史位置",num(s.ctx)],["本轮预留",s.nextn+1],["已提交",count],["取消预留",step===16?s.nextn-s.accepted:"待验证"]];
      const line=ev.skip?"跳过":resume?"跨版本样本":pre?"Prefill":"Decode";
      const reference=resume?chapter("19D","查看跨版本轨迹"):cancel?chapter("18B","查看图像取消"):step===4&&!s.host?
        (s.hw==="ascend"?ctx.src("DeepEP-Ascend","deep_ep/buffers/engram.py#L98-L147","设备表与缩放"):ctx.src("DeepInfer","deepinfer/model_executor/parallel_utils/userbuffer.py#L132-L170","设备表分配")):
        `<a class="lx-source" href="${esc(base.sourceUrl)}" target="_blank" rel="noopener">${esc(base.sourceRepo+"/"+base.sourcePath)} ↗</a>`;
      $("#tr-detail").innerHTML=`<h2>S${step} · ${ev.title}</h2><div class="lx-sub">${line} · ${ev.info.map(esc).join("　/　")}</div>
        <div class="lx-trace-grid">${diagram(ev,m)}${timing(ev,m)}</div>
        <div class="lx-ledger">${ledger.map(([k,v])=>`<div><small>${k}</small><b>${v}</b></div>`).join("")}</div>
        ${!pre&&!resume?`<label class="lx-slider">本例接受的草稿数 <input type="range" id="tr-accepted" min="0" max="${s.nextn}" value="${s.accepted}" ${s.nextn?"":"disabled"}><b>${s.accepted} / ${s.nextn}</b></label>`:""}
        <div class="lx-two"><div><h3>这一步做什么</h3><p>${esc(ev.detail)}</p></div><div><h3>下游在等什么</h3><p>${esc(ev.meaning)}</p></div></div>
        ${r.errors.length?message(r.errors.join(" "),"error"):""}
        ${s.hw==="ascend"||!s.reuse||!s.fp4?message("算子说明与源码锚点保留 V4.1 标准路径。反事实与替代后端只调整可推算的容量，不代表该核实际可执行。","warn"):""}
        <div class="lx-links">${reference}</div>
        <div class="lx-actions"><button id="tr-go-ch">${esc(resume?"19D 异步后训练":cancel?"18B 多模态推理":data.chapters.find(ch=>ch.id===base.chapterId).label)} →</button>
        ${!resume&&base.relatedChapter?`<button id="tr-go-related">${esc(data.chapters.find(ch=>ch.id===base.relatedChapter)?.label)} →</button>`:""}
        ${resume?hop("parity","检查第 4 个目标"):hop("kvcalc","核算本场景")}${chapter("00B","样本 A")}</div>
        <details><summary>原书参考工况与时间口径</summary><p>${resume?"A4 是教学样本，按位置对照状态和版本，不使用设备耗时。":esc(data.requestTraces[pre?"prefill_128k":"decode_ep64"].subtitle)}</p>
        ${resume?"":`<p>原书阶段估算 · ${esc(base.latencyShare)}。S16 已含 S11，S10 的草稿数据来自上轮。阶段时间可能重叠，不可将各项直接相加。</p>`}</details>`;
      $("#tr-go-ch").onclick=()=>ctx.chapterGo(resume?"19D_异步后训练与多教师OPD":cancel?"18B_多模态推理与视觉服务":base.chapterId);
      if($("#tr-go-related"))$("#tr-go-related").onclick=()=>ctx.chapterGo(base.relatedChapter);
      if($("#tr-accepted"))$("#tr-accepted").onchange=e=>{stop();ctx.commit({accepted:+e.target.value});draw();};
      buttons(root,"data-st",v=>goto(+v+first));buttons(root,"data-line",v=>goto(+v));
      $("#tr-prev").disabled=step===first && (pre||resume);
      $("#tr-next").disabled=step===end&&(!pre||cancel);
      $("#tr-next").textContent=step===8?"到解码 →":"下一步 →";
      $("#tr-play").disabled=step===end&&(!pre||cancel);
      if($("#tr-play").disabled&&timer)stop();
    }
    function goto(step){stop();ctx.commit({trace:step});draw();}
    buttons(root,"data-sc",id=>{stop();const pre=id==="prefill_128k";ctx.commit({trace:pre?1:9,scene:pre&&["slow","resume","reject"].includes(ctx.s.scene)||!pre&&ctx.s.scene==="cancel"?"hit":ctx.s.scene});draw();});
    $("#tr-scene").onchange=e=>{
      stop();const scene=e.target.value;
      const patch={scene,trace:scenes[scene][1]};
      if(["window","shard","hit","cold","cancel"].includes(scene)){patch.hit=scene==="cold"?0:93.75;patch.ctx=131072;}
      if(scene==="shard")patch.ec="4+2";
      if(scene==="slow")Object.assign(patch,{hw:"sm100",dp:64,ep:64,domain:8,cp:1});
      if(scene==="reject")Object.assign(patch,{nextn:3,accepted:1,variable:false});
      if(scene==="resume")Object.assign(patch,{fault:"baseline",token:3});
      ctx.commit(patch);draw();
    };
    $("#tr-prev").onclick=()=>{
      if(ctx.s.trace===9 && ["slow","reject"].includes(ctx.s.scene))ctx.commit({scene:"hit"});
      goto(ctx.s.trace-1);
    };
    $("#tr-next").onclick=()=>goto(ctx.s.trace+1);
    $("#tr-reset").onclick=()=>goto(ctx.s.trace<=8?1:9);
    $("#tr-play").onclick=()=>{
      if(timer)return stop();
      $("#tr-play").textContent="暂停";
      timer=setInterval(()=>{if(document.hidden)return stop();ctx.commit({trace:ctx.s.trace+1});draw();},2400);
    };
    draw();return stop;
  };
})();
