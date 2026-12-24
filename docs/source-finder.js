/* Chapter 17. Printed tables stay in the article. The finder reads them once,
   then joins them to file/section references collected at build time. */
window.createSourceFinder = function (helpers) {
  "use strict";
  const {cardShell,esc}=helpers;
  const data=window.DEEPSEEK_BOOK_DATA;
  const {versions,files,citations}=data.sources;
  const chapters=new Map(data.chapters.map(ch=>[ch.id.split("_")[0],ch]));
  const panels=[
    ["files","源码","文件名、函数或用途，如 attn.py"],
    ["terms","术语","中英文名或含义，如 Sinkhorn"],
    ["numbers","数字","数值、单位或平台，如 18,003"],
    ["versions","版本","仓库、模型名或提交前缀"]
  ];
  const count=n=>n.toLocaleString("en-US");
  const fold=text=>String(text).toLowerCase().replace(/[,，\s]/g,"");
  const title=text=>text.replace(/\[([^\]]+)\]\([^)]+\)/g,"$1").replace(/[\x60*\\]/g,"").trim();
  const position=(id,i)=>i<0?chapters.get(id).label:title(chapters.get(id).headings[i].text);
  const field=cell=>{
    const copy=cell.cloneNode(true);
    for(const math of copy.querySelectorAll(".katex"))math.replaceWith(math.querySelector("annotation")?.textContent||math.textContent);
    return copy.textContent.trim();
  };
  const external=(url,label)=>`<a class="ext-link" rel="noopener noreferrer" target="_blank" href="${esc(url)}">${esc(label)}</a>`;
  const visit=(ch,anchor="")=>"#ch:"+encodeURIComponent(ch)+(anchor?"@"+anchor:"");
  const local=(href,label)=>`<a href="${esc(href)}">${esc(label)}</a>`;
  const initial=()=>({query:"",repo:"",chapter:"",group:"",page:0});
  const state=Object.fromEntries(panels.map(([id])=>[id,initial()]));
  let tab="files"; // In memory only, so returning from a citation keeps the query.
  function mount(root,{headingId}) {
    root.classList.add("catalog","perf");
    root.innerHTML=cardShell("17 · 全书检索","从结论回到固定版本","本地索引");
    const $=q=>root.querySelector(q), all=q=>[...root.querySelectorAll(q)];
    const article=root.closest("article");
    const rows=q=>[...article.querySelectorAll(q)];
    const groups=new Map();
    const curated=new Map();
    for(const row of rows("table.source-list tbody tr")){
      const [a,,desc,tag]=row.cells;
      const url=a.querySelector("a").href.split("#")[0];
      const folder=row.closest(".ref-folder");
      const section=folder?.previousElementSibling?.previousElementSibling;
      const group=section?.dataset.sectionTitle||"其他";
      if(!groups.has(group))groups.set(group,group.replace(/^5\.\d+ /,""));
      if(!curated.has(url))curated.set(url,[]);
      curated.get(url).push({row,group,desc:field(desc),tag:field(tag)});
    }
    const links=refs=>refs.map(([id,i,fragment,label])=>{
      const ch=chapters.get(id),where=position(id,i);
      return {id,where,label,fragment,hay:fold([where,label].join(" ")),href:visit(ch.id,i<0?"":headingId(ch.id,i))};
    });
    const filesByRepo=new Map();
    const documents=files.map(([repo,path,refs])=>{
      const snapshot=versions[repo];
      const url=snapshot.base+"/"+path;
      const selected=curated.get(url)||[];
      const items=links(refs);
      const hay=fold([repo,path,snapshot.base.split("/").at(-1)].join(" "));
      const entry={repo,path,url,selected,items,hay};
      if(!filesByRepo.has(repo))filesByRepo.set(repo,[]);
      filesByRepo.get(repo).push(entry);
      return entry;
    });
    const records=(selector,skip,group)=>rows(selector).map(row=>{
      const cells=[...row.cells].slice(skip);
      const fields=cells.map(field);
      const related=[...row.querySelectorAll('a[href^="#ch:"]')].map(a=>[a.getAttribute("href"),a.textContent]);
      // Keep rendered math and evidence badges separate from searchable plain text.
      const display=cells.slice(0,4).map(cell=>{
        const body=cell.cloneNode(true);
        for(const a of body.querySelectorAll("a"))a.replaceWith(...a.childNodes);
        for(const node of body.querySelectorAll("[id]"))node.removeAttribute("id");
        return body.innerHTML;
      });
      return {row,display,related,group,hay:fold(fields.join(" "))};
    });
    const terms=records('[data-collection="term"] tbody tr',1,"术语");
    const numerical=[
      ...records('[data-collection="point"] tbody tr',0,"图上工作点"),
      ...records('table[data-index="quantity"] tbody tr',1,"计算口径"),
      ...records('table[data-index="reported"] tbody tr',0,"公开数据")
    ];
    const revisions=Object.entries(versions).map(([repo,{kind,base}])=>{
      const sha=base.split("/").at(-1);
      return {repo,kind,sha,url:base.replace("/blob/","/tree/"),hay:fold([repo,kind,sha].join(" "))};
    });
    const options=values=>values.map(([v,k])=>`<option value="${esc(v)}">${esc(k)}</option>`).join("");
    const names=[...new Set(documents.map(x=>x.repo))].sort((a,b)=>a.localeCompare(b));
    $(".w-body").innerHTML=`
      <div class="ref-tabs">${panels.map(([id,name])=>`<button type="button" data-panel="${id}">${name}</button>`).join("")}</div>
      <div class="ref-query"><input aria-label="检索当前索引" type="search" autocomplete="off" maxlength="140">
        <button type="button" data-reset>清空</button></div>
      <div class="pf-controls" data-filters>
        <label>仓库或模型<select data-ref="repo"><option value="">全部仓库和模型</option>${options(names.map(n=>[n,n]))}</select></label>
        <label>引用章节<select data-ref="chapter"><option value="">全书</option>${options([...chapters].map(([id,c])=>[id,c.label]))}</select></label>
        <label>精选模块<select data-ref="group"><option value="">所有文件</option><option value="all">全部精选</option>${options([...groups])}</select></label>
      </div>
      <div class="ref-quick"></div>
      <div class="pf-caption" role="status"></div>
      <div class="ref-results"></div>
      <div class="dw-footer"><button type="button" class="w-tab" data-before>上一页</button><span></span>
        <button type="button" class="w-tab" data-after>下一页</button></div>
      <small>${count(citations)} 次固定版本文件引用 · ${files.length} 个文件 · ${revisions.length} 份快照。检索范围和用法见下方第 1 节。</small>`;
    const input=$(".ref-query input"), result=$(".ref-results");
    const limit=5;
    const examples={files:["L25","attn.py","benchmark.py","replay","KVCache"],terms:["mHC","DSpark","3FS","RoPE"],
      numbers:["18,003","890","Wide-EP","950DT"],versions:["DeepInfer","1214","比较引擎","FlashMLA"]};

    // scrollIntoView also scrolls the outer viewport on phones, hiding the reader toolbar.
    const pane=article.closest("#main-pane");
    function revealInPane(el,center=false){
      const rect=el.getBoundingClientRect();
      const inset=center?Math.max(12,(pane.clientHeight-rect.height)/2):12;
      pane.scrollBy({top:rect.top-pane.getBoundingClientRect().top-inset,behavior:"instant"});
    }
    function focusRow(row){
      const folder=row.closest("details");
      if(folder)folder.open=true;
      const reveal=()=>{
        row.tabIndex=-1;
        row.focus({preventScroll:true});
        revealInPane(row,true);
      };
      reveal();
      requestAnimationFrame(()=>{if(row.isConnected&&document.activeElement===row)reveal();});
    }
    function chapterRefs(entry,items){
      return items.map(r=>`<li>
        ${local(r.href,r.id+" · "+r.where)}
        ${external(entry.url+(r.fragment?"#"+r.fragment:""),r.fragment||"原文件")}
        ${r.label&&r.label!==r.fragment?`<small>${esc(r.label)}</small>`:""}
      </li>`).join("");
    }
    // L25 is a layer. Use #L25 or L25-L30 for an exact source location.
    const refMatch=(r,w)=>r.hay.includes(w)||(!/^l\d+$/.test(w)&&("#"+r.fragment.toLowerCase()).includes(w));
    function renderFile(card,e,t){
      const relevant=e.selected.find(row=>row.group===state.files.group)||
        e.selected.find(row=>t.length&&t.some(w=>fold(row.desc).includes(w)))||e.selected[0];
      const items=e.items;
      const rank=r=>t.filter(w=>refMatch(r,w)).length;
      if(t.length)items.sort((a,b)=>rank(b)-rank(a));
      const first=items[0];
      const primary=state.files.chapter||rank(first)
        ? e.url+(first.fragment?"#"+first.fragment:"")
        : relevant?.row.cells[0].querySelector("a").href||e.url;
      card.innerHTML=`<div class="ref-kind">${esc(e.repo)} · ${versions[e.repo].base.slice(-40,-32)} · ${items.length} 次引用</div>
        <b>${external(primary,e.path)}</b>
        ${relevant?`<p>${esc(relevant.tag+" "+relevant.desc)}</p><button class="ref-locate" type="button">定位精选条目</button>`:""}
        <details><summary>查看引用小节与行号</summary><ul></ul></details>`;
      if(relevant)card.querySelector("button").onclick=()=>focusRow(relevant.row);
      const detail=card.querySelector("details");
      const list=detail.querySelector("ul");
      const fill=()=>{if(!list.children.length)list.innerHTML=chapterRefs(e,items);};
      detail.ontoggle=()=>{if(detail.open)fill();};
      if(items.length===1||state.files.chapter&&items.length<=4){fill();detail.open=true;}
    }
    function render(){
      const s=state[tab];
      const words=s.query.trim().split(/\s+/).map(fold).filter(Boolean);
      const matches=e=>words.every(t=>e.hay.includes(t));
      let found,unit;
      if(tab==="files"){
        unit="个文件";
        found=[];
        for(const e of documents){
          if(s.repo&&s.repo!==e.repo)continue;
          const selected=e.selected.filter(r=>!s.group||s.group==="all"||r.group===s.group);
          if(s.group&&!selected.length)continue;
          const items=e.items.filter(r=>!s.chapter||s.chapter===r.id);
          if(!items.length)continue;
          if(words.every(w=>e.hay.includes(w)||selected.some(r=>fold(r.desc).includes(w))||
              items.some(r=>refMatch(r,w))))found.push({...e,selected,items});
        }
        const score=e=>(e.selected.length?20:0)+
          words.reduce((sum,w)=>sum+(fold(e.path.split("/").at(-1))===w?200:fold(e.path).includes(w)?40:
            e.selected.some(r=>fold(r.desc).includes(w))?30:0),0);
        found.sort((a,b)=>score(b)-score(a)||b.items.length-a.items.length);
      } else {
        unit={terms:"个术语",numbers:"项数值",versions:"份版本"}[tab];
        found=({terms,numbers:numerical,versions:revisions})[tab].filter(matches);
      }
      const pages=Math.ceil(found.length/limit);
      s.page=Math.min(s.page,Math.max(0,pages-1));
      $(".pf-caption").textContent=`找到 ${found.length} ${unit}${pages>1?" · 每页 "+limit+" 项":""}`;
      result.replaceChildren();
      if(!pages)result.textContent="没有匹配结果。请缩短关键词或清空筛选条件。";
      for(const entry of found.slice(s.page*limit,(s.page+1)*limit)){
        const item=document.createElement("section");
        if(tab==="files")renderFile(item,entry,words);
        else if(tab==="versions"){
          const list=filesByRepo.get(entry.repo)||[];
          item.innerHTML=`<div class="ref-kind">${entry.kind} · ${list.length} 个文件</div>
            <b>${external(entry.url,entry.repo)}</b><code>${entry.sha}</code>
            ${list.length?'<button type="button" class="ref-locate">反查本版文件</button>':""}`;
          if(list.length)item.querySelector("button").onclick=()=>{
            state.files={...initial(),repo:entry.repo};
            select("files");input.focus({preventScroll:true});revealInPane($(".ref-tabs"));
          };
        }else{
          const [name,value,explain,detail]=entry.display;
          item.innerHTML=`<div class="ref-kind">${entry.group}</div><b>${name}</b>
            <p>${value}　${explain}</p><p>${detail||""}</p>
            <div class="ref-related"><button type="button" class="ref-locate">定位原表</button>
            ${entry.related.map(([link,label])=>local(link,"第 "+label+" 章")).join("")}</div>`;
          item.querySelector("button").onclick=()=>focusRow(entry.row);
        }
        result.append(item);
      }
      $(".dw-footer").hidden=pages<2;
      $("[data-before]").disabled=!s.page;
      $("[data-after]").disabled=s.page>=pages-1;
      $(".dw-footer span").textContent=`${s.page+1} / ${pages}`;
    }
    function select(id){
      tab=id;
      const s=state[tab];
      for(const btn of all("[data-panel]"))btn.setAttribute("aria-pressed",btn.dataset.panel===tab);
      $("[data-filters]").hidden=tab!=="files";
      input.placeholder=panels.find(([key])=>tab===key)[2];
      input.value=s.query;
      for(const sel of all("[data-ref]"))sel.value=s[sel.dataset.ref];
      $(".ref-quick").innerHTML=examples[tab].map(x=>`<button type="button">${esc(x)}</button>`).join("");
      render();
    }
    for(const btn of all("[data-panel]"))btn.onclick=()=>select(btn.dataset.panel);
    $(".ref-quick").onclick=e=>{
      if(e.target.tagName==="BUTTON"){
        input.value=e.target.textContent;
        input.oninput();
      }
    };
    for(const sel of all("[data-ref]"))sel.onchange=()=>{
      state.files[sel.dataset.ref]=sel.value;state.files.page=0;render();
    };
    input.oninput=()=>{state[tab].query=input.value;state[tab].page=0;render();};
    $("[data-reset]").onclick=()=>{state[tab]=initial();select(tab);input.focus({preventScroll:true});};
    for(const [key,by] of [["before",-1],["after",1]])$("[data-"+key+"]").onclick=()=>{
      state[tab].page+=by;render();
      revealInPane($(".pf-caption"));
    };
    select(tab);
  }
  return {"reference-finder":{mount}};
};
