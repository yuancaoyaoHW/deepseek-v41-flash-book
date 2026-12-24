// Lab 7. Transcribe DualPipeV's local loop order. Derive a *separate* dependency
// schedule using assumed compute and message durations, not physical GPU timing.
(() => {
  "use strict";
  const {ensure,num,sum}=window.LabModel;
  function schedule(p,m,rank){
    ensure(p>=2&&rank<p&&rank>=0&&m>=2*p,"微批数至少为 rank 数的两倍");
    const forward=[0,0],back=[0,0],queue=[],ops=[];
    const event=(kind,phase,batch)=>({kind,phase,batch,stage:phase?2*p-1-rank:rank,rank,
      name:kind+phase+"."+batch});
    function f(phase){return event("F",phase,forward[phase]++);}
    function b(phase,defer=false){
      const id=back[phase]++;
      if(defer)queue.push(event("W",phase,id));
      return event(defer?"D":"B",phase,id);
    }
    function w(){ensure(queue.length,"延后梯度队列为空");return queue.shift();}
    function emit(step,...items){ops.push({step,rank,items,name:items.map(x=>x.name).join("+")});}
    const gap=p-1-rank;
    for(let i=0;i<2*gap;i++)emit(1,f(0));
    for(let i=0;i<=rank;i++){emit(2,f(0));emit(2,f(1));}
    for(let i=0;i<gap;i++){emit(3,b(1,true));emit(3,w());emit(3,f(1));}
    for(let i=0;i<m-2*p+rank+1;i++){
      if(i===0&&rank===p-1){emit(4,f(0));emit(4,b(1));}else emit(4,f(0),b(1));
      emit(4,f(1),b(0));
    }
    for(let i=0;i<gap;i++){emit(5,b(1));emit(5,f(1),b(0));}
    for(let i=0;i<=rank;i++){
      const mid=Math.floor((rank+1)/2);
      emit(6,b(1,i>mid||(i===mid&&rank%2===1)));emit(6,b(0,i>=mid));
    }
    for(let i=0;i<gap;i++){emit(7,w());emit(7,b(0,true));}
    for(let i=0;i<=rank;i++)emit(8,w());
    ensure(!queue.length&&[...forward,...back].every(n=>n===m),"流水线未排空");
    return ops;
  }

  function simulate({pp:p,micro:m,link,ckpt,overlap,act}){
    const ranks=Array.from({length:p},(_,r)=>schedule(p,m,r)), tasks=ranks.flat(),registry=new Map();
    const key=(op,stage,batch)=>[op,stage,batch].join("/");
    const index=ev=>key(ev.kind==="D"?"B":ev.kind,ev.stage,ev.batch);
    for(const t of tasks)for(const ev of t.items)registry.set(index(ev),ev);
    // Longest paths on per-rank program order and per-microbatch F/B edges.
    const pending=ranks.map(()=>0),ready=ranks.map(()=>0),wires=[];
    let left=tasks.length;
    while(left){
      const before=left;
      for(let r=0;r<p;r++){
        const t=ranks[r][pending[r]];
        if(!t)continue;
        const dependencies=t.items.map(e=>{
          const {kind,stage,batch}=e;
          if(kind==="F"&&stage>0)return registry.get(key("F",stage-1,batch));
          if(kind==="W")return registry.get(key("B",stage,batch));
          if(kind==="B"||kind==="D")return registry.get(key(stage===2*p-1?"F":"B",Math.min(stage+1,2*p-1),batch));
          return null;
        });
        if(dependencies.some(d=>d&&d.end==null))continue;
        const arrived=dependencies.map(d=>d?d.end+(d.rank===r?0:link):0);
        t.start=Math.max(ready[r],...arrived);
        t.wait=t.start-ready[r];
        let cursor=t.start;
        for(const [i,e] of t.items.entries()){
          const d=dependencies[i];
          if(d&&d.rank!==r)wires.push({from:d.rank,to:r,start:d.end,end:arrived[i],batch:e.batch,consumer:e.name});
          e.start=overlap?t.start:cursor;
          e.replay=ckpt&&["B","D"].includes(e.kind)?4:0;
          e.end=e.start+({F:4,B:6,D:3,W:3}[e.kind])+e.replay;
          e.waitFor=d?`R${d.rank} · ${d.name}`:"输入";
          cursor=Math.max(cursor,e.end);
        }
        t.end=ready[r]=cursor;pending[r]++;left--;
      }
      ensure(before!==left,"调度出现循环依赖");
    }
    const spans=tasks.flatMap(t=>t.items).filter(e=>e.kind==="F").map(f=>{
      const b=registry.get(key("B",f.stage,f.batch)), w=registry.get(key("W",f.stage,f.batch));
      ensure(f.end<=b.start&&(!w||b.end<=w.start),"梯度依赖错误");
      return {rank:f.rank,batch:f.batch,stage:f.stage,start:f.end,end:(w||b).end,
        backward:b.start,release:(w||b).name,stored:act*(ckpt?.25:1)};
    });
    const total=Math.max(...ready),active=(rank,t)=>spans.filter(x=>x.rank===rank&&x.start<=t&&x.end>t);
    const memory=(rank,t)=>sum(active(rank,t).map(x=>x.stored+(ckpt&&t>=x.backward?act*.75:0)));
    const peaks=ranks.map((_,r)=>Math.max(0,...spans.filter(x=>x.rank===r).flatMap(x=>[memory(r,x.start),memory(r,x.backward)])));
    const busy=sum(tasks.map(x=>x.end-x.start));
    return {ranks,tasks,spans,wires,total,active,memory,peaks,idle:1-busy/(p*total)};
  }
  window.LabModel.pipeline={schedule,simulate};

  window.Labs.mounts.pipeline=ctx=>{
    const {root,heading,card,fields,tiles,grid,src,chapter,hop,buttons,message}=ctx;
    const $=sel=>root.querySelector(sel),s=ctx.s;
    const controls=fields(s,[["pp","物理 PP rank"],["micro","微批数"],["link","单跳传输 / 整数刻度"],["act","每段激活 MiB"],
      ["ckpt","保存检查点并重算"],["overlap","允许配对调用重叠"]]);
    const actor=(n,k,v,prefix)=>`<label>${n}<select data-follow="${k}">${Array.from({length:v},(_,i)=>`<option value="${i}" ${s[k]===i?"selected":""}>${prefix}${i}</option>`).join("")}</select></label>`;
    root.innerHTML=heading("pipeline","沿微批看前向折返、输入梯度和延后的权重梯度。拖动游标，看一个激活从何时开始必须保留。")+
      card("控制流与时间假设",controls+'<div class="lx-validation"></div><div class="pp-kpis"></div>',"DualPipeV · 教学时钟")+
      card("每张卡上，此时谁在工作",`<div class="lx-fields">${actor("高亮微批","mb",s.micro,"m")}${actor("检查 rank","rank",s.pp,"R")}</div>
        <div class="pp-controls"><button data-pp-prev>上个事件</button><button data-pp-play>播放</button><button data-pp-next>下个事件</button><button data-pp-restart>从头</button></div>
        <label class="lx-slider">时间<input type="range" min="0" step="1" data-pp-clock><output></output></label>
        <div class="pp-legend"><span>F 前向</span><span>B 反向</span><span>D 先传梯度</span><span>W 补权重梯度</span><span>重算</span><span>在途通信</span></div>
        <div class="pp-overview" role="img" aria-label="整步的计算区间，上方的游标与下方细节同步"></div>
        <div class="pp-chart" tabindex="0" aria-label="各 rank 的执行与通信横向时间线"></div>
        <p class="lx-sub">上方总览的深色段标出选中的微批，点击可定位。下方每个 rank 上排显示 F，下排显示 B、D、W。底部细线是输入消息的传输区间。点击块可定位微批。空白含依赖等待和排空，不等于硬件空闲率。</p>
        <div class="pp-detail"></div>`,"横轴相同 · 纵向可看重叠")+
      card("一条微批的往返与激活寿命",'<div class="pp-story"></div>',"点任一阶段回放")+
      card("源码排程与模型边界",`<div class="pp-source"></div>
      <p>调度器的八段循环决定每个 rank 的本地调用顺序。点号前为 phase，点号后为微批编号。加号表示同一次配对调用。D 先算输入梯度，W 从队列取出延后的权重梯度。最后一个 rank 在本地从 phase 0 折返到 phase 1。</p>
      <p>时间是本书的依赖模型 [D]。F 用 4 刻度，完整反向 B 用 6，拆开后 D 与 W 各 3。跨卡依赖加单跳延迟，假定链路可并行且发送方不阻塞。本地配对等两侧输入就绪后开始，理想重叠取较长者。关闭重叠时先做 F。没有模拟通信争用、优化器和端到端吞吐。</p>
      <p>从前向完成到本段最后的 B 或 W 结束计激活寿命。重算示例只保留原激活的四分之一，反向前增加 4 刻度并把它恢复到全量。未含权重、梯度、收发缓存或框架开销。切换重算后比较峰值与总长，不把节省比例当作生产结论。</p>
      <div class="lx-links">${src("DualPipe","dualpipe/dualpipev.py#L311-L396","step 八段调度")}${src("DualPipe","dualpipe/utils.py#L8-L33","权重梯度队列")}${chapter("19B")}${hop("parity","检查训练分数")}</div>`);
    let model,timer,events;
    const control=key=>root.querySelector('[data-param="'+key+'"]');
    function stop(){clearInterval(timer);timer=null;$("[data-pp-play]").textContent="播放";}
    function seek(t,autoscroll=true){
      ctx.commit({tick:Math.min(model.total,Math.max(0,t))});
      const {rank,mb,tick}=ctx.s;
      $("[data-pp-clock]").value=tick;
      $("output").textContent=tick+" / "+model.total;
      $("[data-pp-prev]").disabled=tick===0;
      $("[data-pp-next]").disabled=tick===model.total;
      const canvas=$(".pp-chart");
      const marker=$(".pp-pointer");
      marker.style.left=100*tick/model.total+"%";
      $(".pp-overview .pp-pointer").style.left=marker.style.left;
      if(autoscroll){
        const x=marker.offsetLeft;
        if(x<canvas.scrollLeft+40||x>canvas.scrollLeft+canvas.clientWidth-40)canvas.scrollLeft=Math.max(0,x-canvas.clientWidth*.4);
      }
      const task=model.ranks[rank].find(x=>x.start<=tick&&tick<x.end);
      const job=task?.items.filter(o=>o.start<=tick&&tick<o.end);
      const status=job?.map(o=>`${o.name}${tick<o.start+o.replay?" 重算":""} · S${o.stage} ← ${o.waitFor}`).join("，")||
        (tick===model.total?"全组完成":tick>=model.ranks[rank].at(-1).end?"已排空":"等待依赖");
      const live=model.active(rank,tick);
      const wires=model.wires.filter(x=>x.start<=tick&&tick<x.end&&x.to===rank);
      $(".pp-detail").innerHTML=message(`R${rank} · ${status}。正在接收 ${wires.length} 份消息。`)+
        tiles([["驻留激活",num(model.memory(rank,tick))+" MiB","R"+rank+" · "+live.length+" 份"],["本卡峰值",num(model.peaks[rank])+" MiB"],["m"+mb+" 仍在使用",live.filter(v=>v.batch===mb).map(v=>"S"+v.stage).join("、")||"无"]]);
      if(tick===model.total)stop();
    }
    function chart(){
      const {mb,rank,pp}=ctx.s;
      const x=t=>100*t/model.total;
      const blocks=model.ranks.map((ops,r)=>{
        const boxes=ops.flatMap(op=>op.items.map(o=>{
          const pos=`left:${x(o.start)}%;width:${x(o.end-o.start)}%`;
          return `<button type="button" style="${pos}" class="pp-block kind-${o.kind} ${o.batch===mb?"picked":""}" data-pt="${o.start}" data-r="${r}" data-m="${o.batch}" title="R${r} · S${o.stage} · ${o.name} · [${o.start}, ${o.end})" aria-label="R${r} S${o.stage} ${o.name}">${o.replay?`<i style="width:${100*o.replay/(o.end-o.start)}%"></i>`:""}<span>${o.kind}${o.batch}</span></button>`;
        })).join("");
        const incoming=model.wires.filter(v=>v.to===r).map(v=>`<i class="pp-incoming ${v.batch===mb?"picked":""}" style="left:${x(v.start)}%;width:${x(v.end-v.start)}%" title="从 R${v.from} 到 R${v.to} · m${v.batch}"></i>`).join("");
        return `<div class="pp-band ${rank===r?"select":""}"><b>R${r}</b>${boxes}${incoming}</div>`;
      }).join("");
      $(".pp-chart").innerHTML=`<div class="pp-inside" style="width:max(100%,${model.total*9+36}px)"><div class="pp-axis">${Array.from({length:Math.floor(model.total/10)+1},(_,i)=>`<small style="left:${x(10*i)}%">${10*i}</small>`).join("")}</div>${blocks}<i class="pp-pointer"></i></div>`;
      $(".pp-overview").innerHTML=model.ranks.map((ops,r)=>`<div class="pp-row">${ops.map(o=>
        `<i class="${o.items.some(e=>e.batch===mb)?"picked":""}" style="left:${x(o.start)}%;width:${x(o.end-o.start)}%" title="R${r} · ${o.name}"></i>`).join("")}</div>`).join("")+'<i class="pp-pointer"></i>';
      const path=model.spans.filter(a=>a.batch===mb).sort((a,b)=>a.stage-b.stage);
      const stages=(xs,backward)=>xs.map(a=>`<button type="button" data-r="${a.rank}" data-pt="${backward?a.backward:a.start-4}" data-m="${a.batch}">S${a.stage} · R${a.rank}</button>`).join("");
      $(".pp-story").innerHTML=`<h3>m${mb} 前向</h3><div class="pp-route">${stages(path,false)}</div>
        <h3>反向</h3><div class="pp-route">${stages([...path].reverse(),true)}</div>`+
        grid(["阶段","rank","存活区间","反向开始","最后读者"],path.map(a=>["S"+a.stage,"R"+a.rank,`[${a.start}, ${a.end})`,a.backward,a.release]))+
        `<p>m${mb} 跨 rank 交接 ${4*pp-4} 次。S${pp-1} 与 S${pp} 同在 R${pp-1}。最后一个读者结束前不能把它的激活借给下一条微批。</p>`;
      $(".pp-source").innerHTML=`<h3>R${rank} · 本地调用顺序</h3><div class="pp-local">${model.ranks[rank].map(t=>`<button data-r="${rank}" data-pt="${t.start}" data-m="${t.items.find(x=>x.batch===mb)?.batch??t.items[0].batch}" class="${t.items.some(x=>x.batch===mb)?"picked":""}">${t.name}</button>`).join("")}</div>`;
      $('[data-follow="rank"]').value=rank;$('[data-follow="mb"]').value=mb;
      root.querySelectorAll("[data-pt]").forEach(b=>b.onclick=()=>{
        stop();const {r,m,pt}=b.dataset;ctx.commit({rank:+r,mb:+m});
        chart();seek(+pt);$(".pp-chart").scrollIntoView({block:"nearest"});
      });
      seek(ctx.s.tick);
    }
    $(".pp-overview").onclick=e=>{
      stop();
      const rect=$(".pp-overview").getBoundingClientRect();
      seek(Math.round((e.clientX-rect.left)/rect.width*model.total));
    };
    function init(){
      model=simulate(ctx.s);events=[...new Set([0,...model.tasks.flatMap(t=>[t.start,t.end])])].sort((x,y)=>x-y);
      $("[data-pp-clock]").max=model.total;
      const other=simulate({...ctx.s,ckpt:!ctx.s.ckpt});
      $(".pp-kpis").innerHTML=tiles([["逻辑阶段",2*ctx.s.pp,ctx.s.micro+" 微批"],["完成时间",model.total+" 刻度","切换重算后 "+other.total],["单卡最大激活峰值",num(Math.max(...model.peaks))+" MiB","切换重算后 "+num(Math.max(...other.peaks))+" MiB"],["计算槽空白",num(model.idle*100,1)+"%","按所有卡总可用时段"]]);
      chart();
    }
    root.querySelectorAll("[data-param]").forEach(el=>el.onchange=()=>{
      stop();const patch={};
      for(const input of root.querySelectorAll("[data-param]")){
        const v=ctx.fromEl(input);
        if(!input.value||!ctx.valid(input.dataset.param,v)){$(".lx-validation").textContent="请检查数值范围，微批数和传输刻度须为整数。保留上一次有效排程。";return;}
        patch[input.dataset.param]=v;
      }
      if(el===control("pp"))patch.micro=Math.max(patch.micro,2*patch.pp);
      if(patch.micro<2*patch.pp){$(".lx-validation").textContent="当前配置不满足 num_chunks ≥ 2 × PP rank，最少 "+(2*patch.pp)+" 个微批。下方保留上一次有效排程。";return;}
      ctx.set({...patch,tick:0});
    });
    root.querySelectorAll("[data-follow]").forEach(el=>el.onchange=()=>{stop();ctx.commit({[el.dataset.follow]:+el.value});chart();});
    $("[data-pp-clock]").oninput=e=>{stop();seek(+e.target.value);};
    $("[data-pp-prev]").onclick=()=>{stop();seek(events.filter(t=>t<ctx.s.tick).at(-1)??0);};
    const next=()=>seek(events.find(t=>t>ctx.s.tick)??model.total);
    $("[data-pp-next]").onclick=()=>{stop();next();};
    $("[data-pp-restart]").onclick=()=>{stop();seek(0);};
    $("[data-pp-play]").onclick=()=>{
      if(timer)return stop();
      if(ctx.s.tick>=model.total)seek(0);
      $("[data-pp-play]").textContent="暂停";
      timer=setInterval(()=>document.hidden?stop():next(),480);
    };
    init();return stop;
  };
})();
