// Worked examples for 10B and 16B. Display counts, not simulated kernel timings.
window.createDecoderWidgets = ({cardShell,stats}) => {
  const data=window.DEEPSEEK_BOOK_DATA, cfg=data.config;
  const num=x=>x.toLocaleString("en-US");
  const v4="deepinfer/model_executor/models/v4_modules/";
  const source=(file,lines)=>`<a class="ext-link" target="_blank" rel="noopener noreferrer"
    href="${data.commits.DeepInfer.blob_base}/${v4}${file}.py#L${lines}">${file}.py · L${lines}</a>`;
  function card(root,badge,title,content){
    root.classList.add("study-lab","perf");
    root.innerHTML=cardShell(badge,title,"教学推演 [D]");
    root.querySelector(".w-body").innerHTML=content;
    return q=>root.querySelector(q);
  }
  function walk(root) {
    const $=card(root,"10B · 单层追踪","沿一批查询，比较三个层号",`
      <div class="dw-options">
        <div class="dw-tabs">${[20,24,25].map(l=>`<button type="button" data-dw-layer="${l}">L${l} · ${data.layers[l].csa_mode}</button>`).join("")}</div>
        <div class="pf-controls">
          <label>查询阶段<select data-dw="phase"><option value="decode">Decode · 64 条 × 4 行</option><option value="prefill">Prefill · A 保留 140 行</option></select></label>
          <label>专家路径<select data-dw="ep"><option value="cross">跨域 · 分离执行</option><option value="fused">单域 · 满足融合条件</option></select></label>
        </div>
      </div>
      <div class="dw-source"></div><div class="w-kpi-row" aria-live="polite"></div>
      <div class="dw-track"></div>
      <div class="dw-event" aria-live="polite"></div>
      <div class="dw-footer"><button class="w-tab" data-dw-prev>上一步</button><span></span><button class="w-tab" data-dw-next>下一步</button></div>
      <small>切换层号保留当前检查点。按钮展示数据依赖，一步可能由多个核完成，不同步骤也可能融合或重叠。</small>`);
    let layer=20, step=3;
    const labels=["残差读出","投影与窗口","全局写入","选择位置","主注意力","输出投影","专家路由","合回结果"];
    $(".dw-track").innerHTML=labels.map((label,i)=>`<button type="button" data-dw-step="${i}"><span>${i+1}</span>${label}</button>`).join("");
    const render=()=>{
      const row=data.layers[layer];
      const pre=$('[data-dw="phase"]').value==="prefill",fused=$('[data-dw="ep"]').value==="fused";
      const main=row.is_kv_source, picks=row.is_index_source, pool=row.uses_candidate_pool;
      const t=pre?140:256, writes=main?(pre?8192:t):0;
      const width=cfg.num_attention_heads*cfg.head_dim+(picks?cfg.index_n_heads*cfg.index_head_dim:0);
      const scores=!picks?0:pool?cfg.candidate_topk_blocks*cfg.candidate_block_size:131072;
      const steps=[
        ["先把 L"+(layer-1)+" 的专家结果合回四路",
         (pre&&main?"完整输入和紧凑查询各做一次归一化。":"读取上一子层保存的混合系数。")+"本层输入为 "+t+" 行，每行读出 "+cfg.hidden_size+" 维。保留四路状态，供下次合回。","hc","110-L152"],
        ["Q 第二投影有 "+num(width)+" 列",
         "每行产生 64 × 512 维主 Q"+(picks?" 和 32 × 128 维索引 Q。":"，本层没有索引 Q。")+"另有本层 512 维窗口向量。"+(pre?"先读旧窗口再写新行。":"检查投影捷径，或在辅助流准备窗口。"),"attn","298-L326"],
        [main?"写两种记录，分叉点在位置旋转前":"沿用 L"+row.kv_source+" 的两份数据",
         main?`${num(writes)} × (288 + 68) = ${num(writes*356)} B 逻辑载荷。${pre?"完整分支已写，紧凑查询不能再写一遍。":"验证行可能回退，单次写入量不等于持久化增量。"}`:
          "本层新增全局字节为零。"+(picks?"重选仍要读取 L20 的索引键。":"只需读选中的主记录，不给索引键打分。"),"attn",pre?"731-L782":"577-L605"],
        [picks?(pool?"在 L20 给出的候选块中重选":"一次全域打分，留下两份目录"):"直接取 L"+row.index_source+" 的整数下标",
         !picks?"不生成新的索引分数。"+(pre?"索引对象和偏移相同时也可复用拼好的下标。":"槽号已经转换，不能再查一次页表。"):
           (pool?"选中紧凑位置以后先还原块号与块内偏移。":"从全域分数分别选出最多 2,048 个块和 512 个位置。")+
           (pre?"加拼接起点，再为主记录加窗口区域偏移。":"按本请求页表把逻辑下标变成物理槽。"),picks?"index_attn":"attn",!picks?"603-L645":pre?"324-L373":"480-L511"],
        ["L"+layer+" 用自己的 Q 计算新权重",
         pre?"从收集好的连续 BF16 缓冲取数，窗口段按层刷新。两路记录进入同一分母。":
         "每行至多引用 128 × 528 B 和 512 × 288 B，共 210 KiB 的记录。实际流量还受复用与重复搬运影响。","attn",pre?"647-L685":"687-L729"],
        ["八组 Wv，再做一次输出投影",
         "每组将 4,096 维变为 1,024 维。拼接为 8,192 维，再回到 5,120 维。对比后端前先对齐旋转、分组和缩放。","attn","201-L240"],
        [fused?"门控直写对称缓冲":"Dispatch 后检查有效行数",
         `FFN 入口合回注意力结果。${t} × 6 = ${num(t*6)} 份路由指派，另有本地共享分支。${fused?"核对数据和缩放指针，进入 Mega-MoE。":"收到句柄后按专家分组执行两次矩阵乘。"}`,"mlp",fused?"528-L563":"571-L605"],
        ["返回单路结果和延迟合并状态",
         (fused?"融合路径返回后不再进入分离路径。":"记录事件，安排共享分支与 Combine，等结果可用。")+
         "L"+(layer+1)+" 入口消费上一层的专家输出和残差。","mlp",fused?"528-L563":"606-L623"]
      ];
      for(const btn of root.querySelectorAll("[data-dw-layer]"))btn.setAttribute("aria-pressed",+btn.dataset.dwLayer===layer);
      root.querySelectorAll("[data-dw-step]").forEach((btn,i)=>{
        btn.setAttribute("aria-pressed",i===step);
        btn.classList.toggle("dw-reused",i===2&&!main||i===3&&!picks);
      });
      $(".dw-source").textContent=`主 KV 来自 L${row.kv_source}　·　位置来自 L${row.index_source}　·　窗口属于 L${layer}`;
      $(".w-kpi-row").innerHTML=stats([["查询行",num(t)],["新增全局行",num(writes)],["索引打分 / 行上限",num(scores)]]);
      const [title,note,file,range]=steps[step];
      $(".dw-event").innerHTML=`<b>${title}</b><p>${note}</p>${source(file,range)}
        <a href="#lab:layers?phase=${pre?"prefill":"decode"}&layer=${layer}">在 Lab 1 查看 L${layer} →</a>`;
      $(".dw-footer span").textContent=(step+1)+" / "+steps.length;
      $("[data-dw-prev]").disabled=step===0;
      $("[data-dw-next]").disabled=step===steps.length-1;
    };
    for(const btn of root.querySelectorAll("[data-dw-layer]"))btn.onclick=()=>{layer=+btn.dataset.dwLayer;render();};
    for(const btn of root.querySelectorAll("[data-dw-step]"))btn.onclick=()=>{step=+btn.dataset.dwStep;render();};
    $("[data-dw-prev]").onclick=()=>{step--;render();};
    $("[data-dw-next]").onclick=()=>{step++;render();};
    root.onchange=render;render();
  }
  function slots(root) {
    const $=card(root,"10B · 地址还原","同一个下标，走两种地址转换",`
      <div class="pf-controls">
        <label>紧凑下标（−1 表示无效）<input type="number" data-slot="index" min="-1" max="15" value="13" required></label>
        <label>页长<select data-slot="size"><option>128</option><option>64</option></select></label>
        <label>目标逻辑页映射到物理页<input type="number" data-slot="page" min="0" max="9999" value="3" required></label>
      </div>
      <div class="slot-track"></div><div class="w-kpi-row"></div>
      <div class="w-readout" aria-live="polite"></div>
      <small>候选块为 [2, 8]，每块 8 项。Prefill 另设 ks = 4,096、两段窗口共 384 行。</small>`);
    function draw(){
      const inputs=[...root.querySelectorAll("[data-slot]")];
      const [index,size,page]=inputs.map(e=>+e.value);
      const ok=inputs.every(e=>e.validity.valid);
      const block=[2,8][Math.floor(index/8)],off=index%8;
      const logical=index<0?-1:block*8+off;
      const physical=index<0?-1:page*size+logical%size;
      const joined=index<0?-1:4096+logical+384;
      $(".slot-track").innerHTML=[2,8].map((b,i)=>`<div><span>块 ${b}</span>${Array.from({length:8},(_,j)=>`<button type="button" aria-label="紧凑下标 ${i*8+j}" data-slot-id="${i*8+j}" aria-pressed="${ok&&index===8*i+j}">${b*8+j}</button>`).join("")}</div>`).join("");
      $(".w-kpi-row").innerHTML=ok?stats([["序列内逻辑位置",logical],["Decode 物理槽",physical],["Prefill 拼接行",num(joined)]]):"";
      $(".w-readout").textContent=!ok?"请输入范围内的整数。":index<0?"无效下标保留 −1，不能读最后一行或叠加起点。":
        `紧凑下标 ${index} → 块 ${block}，偏移 ${off} → 位置 ${logical}。逻辑页 ${Math.floor(logical/size)} 映射到物理页 ${page}，槽号为 ${page} × ${size} + ${logical%size}。`;
    }
    $(".slot-track").onclick=e=>{
      const key=e.target.closest("[data-slot-id]")?.dataset.slotId;
      if(key==null)return;
      $('[data-slot="index"]').value=key;draw();
      $('[data-slot-id="'+key+'"]').focus({preventScroll:true});
    };
    root.oninput=draw;draw();
  }
  function waits(root){
    const $=card(root,"16B · 等待归因","同样 35 ms，先调哪里",
      `<div class="dw-tabs"><button type="button" data-wait="0">甲 · 取数较晚</button><button type="button" data-wait="1">乙 · 入批较晚</button></div>
      <div class="pf-controls"><label>取数节省（ms）<input type="range" data-saved="io" min="0" max="18" value="0" step="1"></label>
      <label>调度席位提前（ms）<input type="range" data-saved="slot" min="0" max="19" value="0" step="1"></label></div>
      <div class="wait-track"></div><div class="w-kpi-row"></div><div class="w-readout" aria-live="polite"></div>`);
    let run=0;
    function update(){
      const io=$('[data-saved="io"]'),slot=$('[data-saved="slot"]');
      const raw=run?4:20;
      io.max=raw-2;
      const ready=raw-Number(io.value);
      const admit=(run?21:3)-Number(slot.value);
      const start=Math.max(ready+1,admit);
      root.querySelectorAll("[data-wait]").forEach(btn=>btn.setAttribute("aria-pressed",+btn.dataset.wait===run));
      $(".wait-track").innerHTML=[["数据就绪",ready],["调度许可",admit],["开始前向",start],["提交首字",start+14]].map(([s,n])=>
        `<div><span>${s}</span><i><b style="width:${100*n/35}%"></b></i><strong>${n} ms</strong></div>`).join("");
      $(".w-kpi-row").innerHTML=stats([["取数节省",io.value+" ms"],["许可提前",slot.value+" ms"],["首字提前",21-start+" ms"]]);
      $(".w-readout").textContent=`数据就绪后最少准备 1 ms，且要拿到调度许可。max(${ready}+1, ${admit}) + 14 = ${start+14} ms。${ready+1===admit?"两者同时满足，需一起提前。":ready+1>admit?"还在等数据与准备。":"还在等调度许可。"}`;
    }
    for(const btn of root.querySelectorAll("[data-wait]"))btn.onclick=()=>{
      run=+btn.dataset.wait;
      $('[data-saved="slot"]').max=run?19:1;
      root.querySelectorAll("[data-saved]").forEach(input=>input.value=0);update();
    };
    $('[data-saved="slot"]').max=1;
    root.oninput=update;update();
  }
  return {"decoder-walk":{mount:walk},"decoder-slot":{mount:slots},"engine-wait":{mount:waits}};
};
