// Keep one copy of every data cell. The index, math, glossary links, evidence
// filters and appendix deep links all refer to the original DOM nodes.
window.ReaderTables = (() => {
  "use strict";
  function label(cell) {
    if (!cell.querySelector(".katex")) return cell.textContent.trim();
    const copy = cell.cloneNode(true);
    for (const math of copy.querySelectorAll(".katex")) {
      math.replaceWith(math.querySelector("annotation")?.textContent || math.textContent);
    }
    return copy.textContent.replace(/\s+/g," ").trim();
  }

  // Estimate a comfortable line width rather than the browser's minimum
  // width: a column of one Chinese character per line technically fits.
  function units(text) {
    return text.replace(/[^\x00-\x7F]/g,"xx").length;
  }

  function describe(table,heads,rows) {
    const cols = heads.length;
    const source = table.classList.contains("source-list");
    const issue = heads.some(h=>/症状|故障|报错|^现象$/.test(h));
    const values = rows.map(row=>[...row.cells].map(cell=>cell.textContent.trim()));
    const width = heads.reduce((sum,head,i)=>{
      const max = Math.max(units(head)*0.7, ...values.map(row=>units(row[i])));
      return sum + Math.min(218, Math.max(58, 20 + 7*max));
    },0);
    const fields = values.flatMap(row=>row.slice(1));
    const numeric = fields.filter(t=>/^(?:[<>≤≥≈~+−-]?\s*\d|[—–-]$)/.test(t) && units(t)<=32);
    const compare = cols>=4 && !issue && !source && heads[0]!=="#" &&
      (numeric.length>=fields.length*0.55 || /^(?:对比)?维度$|^Benchmark/.test(heads[0]));
    const keyUnique = new Set(values.map(r=>r[0])).size===rows.length;
    return {
      issue,source,compare,
      // A row such as "#Experts=96" can represent several matrix shapes.
      // Show all of its fields first if the identifier alone is ambiguous.
      smallView:compare && keyUnique ? "compare" : "cards",
      threshold:source ? 680 : issue ? 760 :
        Math.min(Math.max(250,cols*136),Math.max(cols>=5?cols*88:0,width))
    };
  }

  function button(text,action) {
    const b=document.createElement("button");
    b.type="button";
    b.textContent=text;
    b.addEventListener("click",action);
    return b;
  }

  function columns(heads,table,tools,state,save) {
    const pick=document.createElement("div");
    pick.className="rt-pick";
    const options=heads.slice(1);
    const pair=Array.isArray(state.pair)&&state.pair.length===2&&state.pair[0]!==state.pair[1]&&
      state.pair.every(i=>Number.isInteger(i)&&i>=1&&i<heads.length)?state.pair:defaultPair(heads);
    const selects=pair.map((_,i)=>{
      const select=document.createElement("select");
      select.setAttribute("aria-label",i?"右侧对比列":"左侧对比列");
      options.forEach((text,j)=>select.add(new Option(text,String(j+1))));
      select.addEventListener("change",()=>{
        const other=1-i;
        if (pair[other]===Number(select.value)) pair[other]=pair[i];
        pair[i]=Number(select.value);
        update();
        state.pair=pair;
        save();
      });
      pick.append(select);
      return select;
    });
    function update() {
      for(const row of table.rows){
        for(const cell of row.cells){
          const pos=pair.indexOf(cell.cellIndex);
          if(pos<0)delete cell.dataset.rtSide;
          else cell.dataset.rtSide=String(pos);
        }
      }
      selects.forEach((sel,i)=>{
        sel.value=String(pair[i]);
        sel.title=heads[pair[i]];
      });
    }
    tools.append(pick);
    update();
  }

  // Prefer pairs of like units (e.g. SM100 每用户 and 950DT 每用户).
  function defaultPair(heads) {
    const first=heads[1]==="Shots"?2:1;
    const suffix=heads[first].replace(/^(?:SM100|950DT|EP\d+|定长-?\d+|动态)\s*/,"");
    const peer=heads.findIndex((s,i)=>i>first && suffix && s.endsWith(suffix));
    return [first,peer>0?peer:first+1];
  }

  function disclosures(table,rows,tools,state,save) {
    const toggles=rows.map((row,i)=>{
      const titleIndex=table.closest(".rt-numbered")?1:0;
      const title=row.cells[titleIndex];
      const toggle=button("",()=>{set(row.dataset.rtOpen!=="yes");refresh();});
      toggle.className="rt-disclosure";
      toggle.setAttribute("aria-label","查看排查详情 · "+title.textContent.trim());
      const ids=[...row.cells].slice(titleIndex+1).map((cell,j)=>{
        if(!cell.id)cell.id=table.id+"-r"+i+"c"+j;
        return cell.id;
      });
      toggle.setAttribute("aria-controls",ids.join(" "));
      function set(open) {
        row.dataset.rtOpen=open?"yes":"no";
        toggle.setAttribute("aria-expanded",String(open));
      }
      set(Array.isArray(state.open)?state.open.includes(i):i===0);
      title.append(toggle);
      title.addEventListener("click",e=>{
        if(row.closest(".rt-shell").dataset.rtView==="cards" && !e.target.closest("button,a,input,select,code"))toggle.click();
      });
      return set;
    });
    const all=button("全部展开",()=>{
      const open=rows.some(row=>row.dataset.rtOpen==="no");
      toggles.forEach(set=>set(open));
      refresh();
    });
    function refresh(store=true) {
      all.textContent=rows.some(row=>row.dataset.rtOpen==="no")?"全部展开":"全部收起";
      if(store){
        state.open=rows.flatMap((row,i)=>row.dataset.rtOpen==="yes"?[i]:[]);
        save();
      }
    }
    all.className="rt-all";
    tools.append(all);
    refresh(false);
  }

  function enhance(shell,table,index,chapter) {
    const header=table.tHead?.rows[0];
    const rows=Array.from(table.tBodies[0]?.rows || []);
    if(!header||!rows.length||header.cells.length<2||
       rows.some(r=>r.cells.length!==header.cells.length))return;
    const heads=[...header.cells].map(label);
    const info=describe(table,heads,rows);
    const count=heads.length;
    if (!table.id) table.id="reader-table-"+index;
    // Explicit roles preserve table semantics when mobile rows use grid layout.
    table.setAttribute("role","table");
    for(const part of [table.tHead,...table.tBodies])part.setAttribute("role","rowgroup");
    for(const row of table.rows){
      row.setAttribute("role","row");
      for(const cell of row.cells){
        const i=cell.cellIndex;
        if(row===header){
          cell.scope="col";
          cell.setAttribute("role","columnheader");
        } else {
          cell.setAttribute("role",i?"cell":"rowheader");
          cell.dataset.rtLabel=heads[i];
        }
      }
    }
    shell.classList.add("rt-shell");
    if(info.issue)shell.classList.add("rt-issue");
    if(info.source)shell.classList.add("rt-source");
    if(heads[0]==="#")shell.classList.add("rt-numbered");
    const view=document.createElement("div");
    view.className="rt-viewport";
    view.setAttribute("role","region");
    view.setAttribute("aria-label",heads.slice(0,3).join("、")+" 等字段");
    view.style.setProperty("--rt-width",Math.max(520,Math.min(1500,count*147))+"px");
    shell.append(view);
    view.append(table);
    // Only the chosen mode and numeric positions are saved, scoped to this
    // browser tab. Restoring them before measuring keeps row bookmarks stable.
    const key="dsv41:table:v1:"+chapter.id+":"+index+":"+count+":"+rows.length;
    let state={};
    try{
      const cached=JSON.parse(sessionStorage.getItem(key));
      if(cached&&typeof cached==="object"&&!Array.isArray(cached))state=cached;
    }catch{ /* Storage may be disabled in an offline reader. */ }
    function save(){
      try{sessionStorage.setItem(key,JSON.stringify(state));}catch{}
    }
    let tools,buttons,compact;
    function show(mode) {
      shell.dataset.rtView=mode;
      view.scrollLeft=0;
      if(mode==="full")view.tabIndex=0;
      else view.removeAttribute("tabindex");
      if(buttons)for(const b of buttons)b.setAttribute("aria-pressed",String(mode===b.dataset.rtMode));
    }
    function createTools(){
      tools=document.createElement("div");
      tools.className="rt-tools";
      tools.setAttribute("role","group");
      tools.setAttribute("aria-label",heads[0]+" · 表格视图");
      const meta=document.createElement("span");
      meta.className="rt-meta";
      meta.textContent=rows.length+" 行 · "+count+" 列";
      tools.append(meta);
      const modes=[["cards",info.issue?"排查":info.source?"条目":"逐条"],["full","整表"]];
      if(info.compare)modes.unshift(["compare","对比"]);
      buttons=modes.map(([mode,text])=>{
        const b=button(text,()=>{state.mode=mode;show(mode);save();});
        b.dataset.rtMode=mode;
        b.setAttribute("aria-controls",table.id);
        tools.append(b);
        return b;
      });
      if(!modes.some(([mode])=>mode===state.mode))delete state.mode;
      if(info.compare)columns(heads,table,tools,state,save);
      if(info.issue)disclosures(table,rows,tools,state,save);
      shell.prepend(tools);
    }
    return width=>{
      if(!width)return;
      const narrow=width<info.threshold;
      if(compact===narrow)return;
      compact=narrow;
      if(narrow&&!tools)createTools();
      if(tools)tools.hidden=!narrow;
      show(narrow?(state.mode||info.smallView):"fit");
    };
  }

  function mount(container,chapter){
    const updates=new Map();
    // The handbook already presents its variable tables as labelled records.
    const shells=[...container.querySelectorAll(".table-scroll:not(.ops-list)")].filter(
      el=>!el.closest(".widget-card") && el.querySelector(":scope > table"));
    const widths=shells.map(el=>el.clientWidth);
    shells.forEach((shell,i)=>{
      const update=enhance(shell,shell.querySelector(":scope > table"),i,chapter);
      if(!update)return;
      updates.set(shell,update);
      update(widths[i]);
    });
    const observer=new ResizeObserver(entries=>{
      for(const e of entries)updates.get(e.target)?.(e.contentRect.width);
    });
    for(const el of updates.keys())observer.observe(el);
    return ()=>observer.disconnect();
  }
  return {mount};
})();
