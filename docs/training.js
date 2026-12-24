// Fixed-source CPU traces and explicitly labelled teaching examples, all offline.
window.createTrainingWidgets = function (helpers) {
  "use strict";
  const {cardShell, stats} = helpers;
  const {training, trajectory} = window.DEEPSEEK_BOOK_DATA;
  const range = n => Array.from({length:n}, (_,i)=>i);
  const signed = x => (x > 0 ? "+" : "") + x.toFixed(3);
  const select = (key, label, options, initial=0) =>
    `<label>${label}<select data-field="${key}">${options.map((s,i)=>
      `<option value="${i}"${i===initial ? " selected" : ""}>${s}</option>`).join("")}</select></label>`;
  const slab = (title, value, extra="", state="") =>
    `<div class="tr-cell ${state}"><span>${title}</span><b>${value}</b>${extra ? `<small>${extra}</small>` : ""}</div>`;
  function panel(root, badge, title, source, fields, draw) {
    root.classList.add("perf","training");
    root.innerHTML = cardShell(badge,title,source);
    const body = root.querySelector(".w-body");
    body.innerHTML = `<div class="pf-controls">${fields}</div><div class="tr-view"></div>
      <div class="w-kpi-row"></div><div class="w-readout" aria-live="polite"></div>`;
    const render = () => {
      const values = Object.fromEntries([...body.querySelectorAll("select")].map(el=>[el.dataset.field,+el.value]));
      const {view,kpis,note} = draw(values);
      body.querySelector(".tr-view").innerHTML = view;
      body.querySelector(".w-kpi-row").innerHTML = stats(kpis);
      body.querySelector(".w-readout").textContent = note;
    };
    body.addEventListener("change", render);
    render();
  }

  function image(root) {
    panel(root,"18B · 图像","图片换个方向，序列有多长","DeepInfer 几何函数 · CPU 回放",
      select("image","原图宽 × 高",training.images.map(v=>v.w+" × "+v.h)) +
      select("hit","历史前缀覆盖",["停在图前","差最后一个位置","刚好覆盖整图"]),
      ({image,hit})=>{
        const v=training.images[image], w=v.n_llm_w, h=v.n_llm_h, n=v.num_tokens;
        const start=122880, end=start+n, cached=[start,end-1,end][hit];
        const grid=`<div class="tr-pixels" style="--cols:${w};--rows:${h}" aria-hidden="true"></div>`;
        return {
          view:`<div class="tr-image">${grid}<div>画布 ${v.best_width} × ${v.best_height}<br>
            视觉 patch　${v.n_vit_w} × ${v.n_vit_h}<br>内容网格　${w} 列 × ${h} 行<br>
            <b>${w*h} 内容 + ${h} 换行 + 2 边界</b></div></div>`,
          kpis:[["图像位置",n.toLocaleString("en-US")],["图段末端",end.toLocaleString("en-US")],["命中长度",cached.toLocaleString("en-US")]],
          note:(cached>=end?"整图被覆盖，跳过这张图的编码。":"图段尚未被完整覆盖，仍需处理整张图。")+
            "本例保留原图顺序，图中每个小格代表一个内容位置。"
        };
      });
  }
  function masks(root) {
    panel(root,"18C · 草稿","试走之后，哪几行还能读","上游填行逻辑 · 模拟 matcher",
      select("reject","第一个不符合语法的草稿",training.masks.map(m=>m.reject ?? "全部允许")),
      ({reject})=>{
        const m=training.masks[reject], enabled=m.rows.filter(Boolean).length;
        return {
          view:'<div class="tr-cells">'+m.rows.map((row,i)=>slab("行 "+i,row?row.join(" · "):"跳过",
              row?"填行时的历史":"行开关关闭",row?"on":"")).join("")+'</div>',
          kpis:[["启用行数",enabled+" / 4"],["回退步数",enabled-1],["保留历史","5 · 6"]],
          note:m.events.map(s=>s.replace("try ","试读 ").replace("fill ","填行 ").replace("rollback ","回退 ")).join(" → ")+"。"
        };
      });
  }

  function pipeline(root) {
    panel(root,"19B · DualPipeV","一条微批在同一个 rank 上出现几次","step 控制流 · 非时间比例",
      select("rank","选择 PP rank",training.ranks.map((_,i)=>`R${i} · S${i} 和 S${7-i}`))+
      select("batch","高亮微批",range(10).map(i=>"m"+i)),
      ({rank,batch})=>{
        const steps=training.ranks[rank], trace=[];
        const tile=step=>{
          const pieces=step.split("+");
          const inner=pieces.map(s=>{
            const hit=+s.split(".")[1]===batch;
            if(hit) trace.push(s);
            return hit ? "<mark>"+s+"</mark>" : "<span>"+s+"</span>";
          }).join("");
          return '<div class="tr-slot">'+inner+'</div>';
        };
        const view='<div class="tr-grid">'+steps.map(tile).join("")+'</div>';
        const paired=steps.filter(s=>s.includes("+")).length;
        return {
          view,
          kpis:[["本地前向","20"],["配对调用",paired],["延后 W",steps.filter(s=>s.startsWith("W")).length]],
          note:`m${batch} 在 R${rank} 上依次经过 ${trace.join(" → ")}。从左向右逐行读，同框为一次配对调用。D 表示允许推迟权重梯度，W 取出相应任务。`
        };
      });
  }

  function effort(root) {
    const levels=[25,50,75,100], lengths=[1,1,3,5], scores=[1,0,1,1];
    panel(root,"19C · 组内比较","同样四个答案，长度代价怎样改变优势","教学参数 · 固定答案",
      select("tier","训练档位 b",levels)+select("limit","最大扣分",["0.5","1.0"]),
      ({tier,limit})=>{
        const k=.2*Math.exp(-(levels[tier]-25)/25), cap=(limit+1)/2;
        const penalties=lengths.map(l=>Math.min(cap,l*k));
        const rewards=scores.map((x,i)=>x-penalties[i]), avg=rewards.reduce((a,b)=>a+b,0)/4;
        return {
          view:'<div class="tr-cells">'+rewards.map((r,i)=>slab(`A${i+1} · ${lengths[i]}k`,signed(r-avg),
            "扣 "+penalties[i].toFixed(3),r>=avg?"on":"down")).join("")+'</div>',
          kpis:[["每千 token",k.toFixed(4)],["平均奖励",avg.toFixed(4)],["达到上限",penalties.filter(p=>p>=cap).length]],
          note:"大字显示扣分后奖励减去本组均值。A2 没有通过测试，另三条通过。切换档位只改变扣分，不重新生成回答。"
        };
      });
  }

  function dispatch(root) {
    const groups=[4,3,5];
    panel(root,"19D · 样本级派发","空出了位置，优势组也齐了吗","单次决策 · 在途上限 8",
      select("done","此时完成了哪些样本",["A 3 条、B 1 条","A 4 条、B 0 条","A 3 条、B 0 条","A 4 条、B 2 条"])+
      select("next","下一题 C 的组大小",groups),
      ({done,next})=>{
        const counts=[[3,1],[4,0],[3,0],[4,2]][done], credit=counts[0]+counts[1], size=groups[next];
        const send=credit>=size?size:0, ready=counts.filter(n=>n===4).length;
        const row=(name,n,total,kind)=>`<div class="tr-tasks"><b>${name}</b><div>${range(total).map(i=>
          `<span class="${i<n?kind:""}">${i+1}</span>`).join("")}</div><small>${n} / ${total}</small></div>`;
        return {
          view:row("A 完成",counts[0],4,"on")+row("B 完成",counts[1],4,"on")+row("C 补发",send,size,"sent"),
          kpis:[["完整旧组",ready],["剩余名额",credit-send],["补发后在途",8-credit+send]],
          note:`新完成 ${credit} 条。`+(send ? `可以整组发出 C 的 ${send} 条。` : `还差 ${size-credit} 条才能发 C。`)+
            (ready?"仅 A 组有完整奖励。":"A 和 B 都不能计算完整组的优势。")
        };
      });
  }

  function parity(root) {
    const budgets=[.005,.02,.001], roles=["R","M","F","C"], labels=["生成记录","同状态","重算前缀","当前版本"];
    const active=trajectory.R.mask.flatMap((v,i)=>v?[i]:[]);
    panel(root,"19E · A4","把同一个目标的 logprob 差拆成三段","教学分数 · 自然对数",
      select("target","监督位置与目标",active.map(i=>`位置 ${trajectory.R.positions[i]} · ID ${trajectory.R.tokens[i]}`))+
      select("budget","同状态绝对误差预算",budgets.map(v=>v+" nat")),
      ({target,budget})=>{
        const pos=active[target], eps=budgets[budget];
        const scores=roles.map(k=>trajectory[k].logp[pos]);
        const delta=scores.slice(1).map((x,i)=>x-scores[i]);
        // The six demo scores use three decimal places. Compare integer milli-nats.
        const exceeded=active.filter(i=>Math.round(1000*Math.abs(trajectory.M.logp[i]-trajectory.R.logp[i]))>1000*eps);
        const total=scores[3]-scores[0], fail=exceeded.includes(pos);
        return {
          view:'<div class="tr-cells">'+scores.map((x,i)=>slab(roles[i]+" · "+labels[i],x.toFixed(3),
            i?"差 "+signed(delta[i-1]):trajectory.R.versions[pos],i===1?(fail?"down":"on"):"")).join("")+'</div>',
          kpis:[["总差 C−R",signed(total)],["总概率比",Math.exp(total).toFixed(4)],["同状态 M−R",signed(delta[0])]],
          note:(fail?"该位置同状态误差超限。":"该位置同状态误差在预算内。")+
            `全组 ${active.length} 个监督位置，${exceeded.length} 个超限`+
            (exceeded.length?`，首次在位置 ${trajectory.R.positions[exceeded[0]]}。`:"。")+"前缀重算和权重更新的影响另报。"
        };
      });
  }
  return {
    "train-image":{mount:image}, "train-mask":{mount:masks}, "train-pipe":{mount:pipeline},
    "train-effort":{mount:effort}, "train-dispatch":{mount:dispatch}, "train-parity":{mount:parity}
  };
};
