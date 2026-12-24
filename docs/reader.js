// Positions belong to chapters. A separate per-entry position lets the browser
// return to different places in a single chapter without rewriting its URL.
window.createReadingState = function (options) {
  "use strict";
  const {chapters, article, pane, onChange}=options;
  const prefix="dsv41_reader_v1:";
  const key=id=>prefix+"pos:"+id;
  const keys=new Set(chapters.map(c=>c.id));
  const memory=new Map();
  // sessionStorage also catches a final scroll immediately followed by reload:
  // the browser may already have frozen history.state when pagehide fires.
  const visits=new Map();
  const visitsKey=prefix+"visits";
  try{
    const entries=JSON.parse(sessionStorage.getItem(visitsKey));
    if(Array.isArray(entries))for(const pair of entries.slice(-50)){
      if(Array.isArray(pair)&&typeof pair[0]==="string")visits.set(pair[0],pair[1]);
    }
  }catch{}
  function saveVisits(){
    try{sessionStorage.setItem(visitsKey,JSON.stringify([...visits].slice(-50)));}catch{}
  }
  let local=true, current=null, timer=0, generation=0;
  const get=k=>{
    try{return localStorage.getItem(k);}catch{local=false;return null;}
  };
  const put=(k,v)=>{
    try{if(v===null)localStorage.removeItem(k);else localStorage.setItem(k,v);return true;}
    catch{local=false;return false;}
  };
  const valid=(point,id)=>point && point.id===id && keys.has(id) &&
      Number.isInteger(point.block) && point.block>=0 && Number.isFinite(point.dy) &&
      Number.isFinite(point.height) && Number.isFinite(point.at) &&
      Number.isFinite(point.fraction) && point.fraction>=0 && point.fraction<=1;
  function read(id){
    try{
      const item=JSON.parse(get(key(id)));
      if(valid(item,id))memory.set(id,item);
    }catch{ /* Corrupt entries should not block offline reading. */ }
  }
  chapters.forEach(c=>read(c.id));
  // Pre-split section IDs can move between chapters. Old percentages, rows and
  // fold indices no longer describe the destination, so resume at its heading.
  function relocate(point){
    const dest=options.legacySection?.(point.id,point.section);
    if(!dest)return point;
    return {...dest,relocated:true,at:point.at,block:0,dy:18,height:0,fraction:0};
  }
  for(const original of [...memory.values()]){
    const point=relocate(original);
    if(point===original)continue;
    const newer=memory.get(point.id);
    const keep=newer?.at>point.at?newer:point;
    memory.set(point.id,keep);
    const saved=put(key(point.id),JSON.stringify(keep));
    if(point.id!==original.id){
      memory.delete(original.id);
      if(saved)put(key(original.id),null);
    }
  }
  let auto=get(prefix+"auto")!=="0";
  try{history.scrollRestoration="manual";}catch{}
  const ordered=()=>[...memory.values()].sort((a,b)=>b.at-a.at);
  const pointFor=id=>memory.get(id);
  const headingName=el=>el?.dataset.sectionTitle||"";
  const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
  const firstVisible=(list,y)=>{
    let lo=0,hi=list.length;
    while(lo<hi) {
      const i=(lo+hi)>>1;
      if(list[i].getBoundingClientRect().bottom<y)lo=i+1;else hi=i;
    }
    return lo;
  };
  function capture(){
    if(!current)return null;
    const {id,blocks,headings}=current;
    const max=pane.scrollHeight-pane.clientHeight;
    const viewport=pane.getBoundingClientRect().top;
    const y=viewport+20;
    const visible=blocks.filter(e=>e.offsetHeight);
    const block=visible[Math.min(firstVisible(visible,y),visible.length-1)];
    if(!block)return null;
    const index=blocks.indexOf(block);
    const h=headings.findLast(el=>el.offsetHeight && el.getBoundingClientRect().top<=viewport+70);
    const open=[...article.querySelectorAll("details")].flatMap((el,i)=>el.open?[i]:[]);
    const expanded=[...article.querySelectorAll("[data-toggle-fold]")].flatMap((btn,i)=>
      !btn.closest(".code-card").classList.contains("collapsed")?[i]:[]);
    // Rows remain stable when the same table becomes a stack of cards.
    const rows=[...block.querySelectorAll(".table-scroll tbody tr")].filter(r=>r.offsetHeight);
    const row=rows[firstVisible(rows,y)];
    const target=row&&row.getBoundingClientRect().top<=y ? row : block;
    const rect=target.getBoundingClientRect();
    return {id,at:Date.now(),section:h?.id||"",title:headingName(h),block:index,
      within:index-blocks.indexOf(h),tag:block.tagName,
      row:target===row?[...block.querySelectorAll(".table-scroll tbody tr")].indexOf(row):-1,
      height:rect.height,dy:rect.top-viewport,width:pane.clientWidth,
      fraction:max>0?clamp(pane.scrollTop/max,0,1):0,open,expanded};
  }
  function rememberEntry(point) {
    if(!current)return;
    if(point){
      visits.delete(current.visit);
      visits.set(current.visit,point);
      if(visits.size>50)visits.delete(visits.keys().next().value);
    }
    if(current.hash!==location.hash)return;
    try{
      history.replaceState({...history.state,readerVisit:current.visit,reading:point},"");
    }catch{ /* Browsers may limit history writes. */ }
  }
  function flush(){
    clearTimeout(timer);
    if(!current||current.reflowing)return;
    const moved=current.aligned!=null&&Math.abs(current.aligned-pane.scrollTop)>=1;
    if(!current.dirty&&!moved)return;
    const point=capture();if(!point)return;
    current.dirty=false;
    rememberEntry(point);
    current.last=point;
    if(pane.scrollTop<=2){
      if(memory.delete(point.id)){put(key(point.id),null);onChange();}
    }else if(pane.scrollTop>90){
      memory.set(point.id,point);
      put(key(point.id),JSON.stringify(point));
      onChange();
    }
  }
  function departed(){
    generation++;
    flush();
    current=null;
  }
  function reopen(point){
    const details=article.querySelectorAll("details");
    if(Array.isArray(point.open))details.forEach((d,i)=>d.open=point.open.includes(i));
    const folds=article.querySelectorAll("[data-toggle-fold]");
    if(Array.isArray(point.expanded))folds.forEach((btn,i)=>{
      if(point.expanded.includes(i)===btn.closest(".code-card").classList.contains("collapsed"))btn.click();
    });
  }
  function restore(point){
    const {headings,blocks}=current;
    if(point.relocated){
      const target=headings.find(h=>h.id===point.section);
      return target?pane.scrollTop+target.getBoundingClientRect().top-pane.getBoundingClientRect().top-18:0;
    }
    let block=blocks[point.block];
    if(point.section){
      const heading=headings.find(h=>h.id===point.section&&headingName(h)===point.title)||
                    headings.find(h=>headingName(h)===point.title);
      if(heading)block=blocks[blocks.indexOf(heading)+point.within]||heading;
      else block=null;
    }
    const max=Math.max(0,pane.scrollHeight-pane.clientHeight);
    if(point.fraction>.9999)return max;
    if(!point.fraction)return 0;
    if(!block?.offsetHeight||block.tagName!==point.tag)return max*point.fraction;
    const row=point.row>=0&&block.querySelectorAll(".table-scroll tbody tr")[point.row];
    const rect=(row?.offsetHeight?row:block).getBoundingClientRect();
    // Keep the same line on reload, or the same fraction of a paragraph after reflow.
    const adjust=point.dy<0&&point.height>0&&Math.abs(point.height-rect.height)>2;
    const offset=adjust?point.dy*rect.height/point.height:point.dy;
    return pane.scrollTop + rect.top - pane.getBoundingClientRect().top - offset;
  }
  function arrive(id,point,target,remount,remember){
    const token=++generation;
    const blocks=Array.from(article.children);
    const visit=history.state?.readerVisit||Date.now().toString(36)+"-"+Math.random().toString(36).slice(2);
    current={id,visit,width:article.clientWidth,last:point,hash:location.hash,blocks,headings:blocks.filter(el=>el.dataset.sectionTitle),dirty:false};
    if(point&&remount)reopen(point);
    if(target){
      for(let el=target.parentElement;el&&el!==article;el=el.parentElement){
        if(el.tagName==="DETAILS")el.open=true;
      }
    }
    function align(){
      const top=point?restore(point):target?
        pane.scrollTop+target.getBoundingClientRect().top-pane.getBoundingClientRect().top-18:0;
      pane.scrollTo({top,behavior:"instant"});
      current.aligned=pane.scrollTop;
    }
    align();
    if((remember&&target)||point?.relocated){
      current.dirty=true;
      flush();
    }else rememberEntry(point||null);
    if(target&&!current.last)current.last=capture();
    // Let KaTeX fonts, responsive diagrams and table views settle. Never snap
    // back after a reader has started scrolling or followed another link.
    function settle(){
      if(generation===token&&current.aligned!=null&&!current.dirty&&Math.abs(current.aligned-pane.scrollTop)<2)align();
    }
    if(point||target){
      requestAnimationFrame(settle);
      document.fonts?.ready.then(()=>requestAnimationFrame(settle));
    }
  }
  // A narrow table can become dozens of cards. Keep the *row*, even if the
  // same vertical offset would now be several sections away.
  const reflow=new ResizeObserver(()=>{
    const ctx=current;
    const width=article.clientWidth;
    if(!ctx||!width||width===ctx.width)return;
    ctx.width=width;
    const mark=ctx.last;
    if(!mark||ctx.dirty)return;
    ctx.reflowing=true;
    requestAnimationFrame(()=>{
      if(current!==ctx||ctx.width!==width)return;
      ctx.reflowing=false;
      pane.scrollTo({top:restore(mark),behavior:"instant"});
      ctx.aligned=pane.scrollTop;
    });
  });
  reflow.observe(article);
  function scroll(){
    if(!current||current.hash!==location.hash||current.reflowing||
       (current.aligned!=null&&Math.abs(current.aligned-pane.scrollTop)<1))return;
    current.aligned=null;
    current.dirty=true;
    clearTimeout(timer);
    timer=setTimeout(flush,180);
  }
  function clear(){
    clearTimeout(timer);
    if(current){current.dirty=false;current.last=null;current.aligned=pane.scrollTop;}
    memory.clear();
    for(const id of keys)put(key(id),null);
    visits.clear();saveVisits();put(prefix+"cleared",String(Date.now()));
    rememberEntry(null);
    onChange();
  }
  function saveOnExit(){
    flush();
    saveVisits();
  }
  document.addEventListener("visibilitychange",()=>{if(document.hidden)saveOnExit();});
  window.addEventListener("pagehide",saveOnExit);
  window.addEventListener("storage",e=>{
    if(e.key===null){memory.clear();auto=true;onChange();return;}
    if(e.key===prefix+"auto")auto=e.newValue!=="0";
    else if(e.key===prefix+"cleared"){visits.clear();saveVisits();rememberEntry(null);}
    else if(e.key.startsWith(prefix+"pos:")){
      const id=e.key.slice((prefix+"pos:").length);
      if(!keys.has(id))return;
      memory.delete(id);read(id);onChange();
    }
  });
  return {
    arrive,departed,scroll,flush,ordered,pointFor,clear,
    entry(id){
      const point=visits.get(history.state?.readerVisit)||history.state?.reading;
      if(!valid(point,point?.id)||point.at<=Number(get(prefix+"cleared")||0))return null;
      const dest=relocate(point);
      return dest.id===id||point.id===id?dest:null;
    },
    get local(){return local;},get auto(){return auto;},
    set auto(v){auto=v;put(prefix+"auto",v?"1":"0");}
  };
};

// The chapter list and the outline are single DOM trees on all screen sizes.
// Only their presentation changes between pinned rails and mobile drawers.
window.createReaderChrome = function (options) {
  "use strict";
  const {chapters,progress,view,positions,go,link,refit}=options;
  const $=id=>document.getElementById(id);
  const workspace=$("workspace"), toc=$("toc-list"), sidebar=$("sidebar");
  const rail=$("right-rail"), backdrop=$("sidebar-backdrop"), historyDialog=$("reading-history");
  const menu=$("btn-sidebar-toggle"), outline=$("btn-toc-toggle");
  const small=window.matchMedia("(max-width:820px)");
  const narrow=window.matchMedia("(max-width:1180px)");
  const book=new Map(chapters.map(c=>[c.id,c]));
  const pct=value=>Math.round(100*value)+"%";
  const active=()=>view().type==="chapter";
  let drawer=null, previousFocus=null, lastTocId=null;
  function layout(){
    workspace.classList.toggle("sidebar-open",drawer===sidebar);
    workspace.classList.toggle("outline-open",drawer===rail);
    backdrop.classList.toggle("hidden",!drawer);
    menu.setAttribute("aria-expanded",String(small.matches?drawer===sidebar:!workspace.classList.contains("sidebar-collapsed")));
    outline.setAttribute("aria-expanded",String(drawer===rail));
    sidebar.inert=small.matches?drawer!==sidebar:workspace.classList.contains("sidebar-collapsed")||!!drawer;
    rail.inert=!active()||(narrow.matches&&drawer!==rail);
    $("main-pane").inert=!!drawer;
    for(const panel of [sidebar,rail]){
      if(panel===drawer){panel.setAttribute("role","dialog");panel.setAttribute("aria-modal","true");}
      else {panel.removeAttribute("role");panel.removeAttribute("aria-modal");}
    }
  }
  function close(returnFocus=true){
    const was=drawer;
    drawer=null;
    layout();
    if(was&&returnFocus)previousFocus?.focus({preventScroll:true});
    previousFocus=null;
  }
  function center(scroller,node,force=false){
    if(!node||!scroller.clientHeight||!node.clientHeight)return;
    const {top,bottom}=scroller.getBoundingClientRect();
    const r=node.getBoundingClientRect();
    if(force||r.top<top||r.bottom>bottom)
      scroller.scrollTop+=r.top-top-(scroller.clientHeight-r.height)/2;
  }
  function locate(){
    const node=sidebar.querySelector(".nav-ch-item.active");
    if(!node)return;
    const list=node.closest(".nav-ch-list");
    list.classList.remove("hidden");
    list.previousElementSibling.setAttribute("aria-expanded","true");
    center(sidebar.querySelector(".sidebar-scroller"),node);
  }
  function toggle(panel){
    if(panel===sidebar&&!small.matches){
      close(false);
      workspace.classList.toggle("sidebar-collapsed");
      layout();locate();requestAnimationFrame(refit);return;
    }
    if(drawer===panel){close();return;}
    previousFocus=panel===sidebar?menu:outline;
    drawer=panel;layout();
    if(panel===rail)rail.scrollTop=0;
    if(panel===rail)center(toc,toc.querySelector(".active"),true);
    else locate();
    const focus=panel.querySelector(panel===rail?".toc-link.active":"#show-labs[aria-pressed=true], #show-chapters[aria-pressed=true]");
    (focus||panel.querySelector(".drawer-close")).focus({preventScroll:true});
  }
  function switchGroup(labs){
    $("show-labs").setAttribute("aria-pressed",String(labs));
    $("show-chapters").setAttribute("aria-pressed",String(!labs));
    $("lab-list").hidden=!labs;
    $("nav-tree").hidden=labs;
    sidebar.querySelector(".sidebar-scroller").scrollTop=0;
    if(!labs)locate();
  }
  const progressLabel=mark=>mark.relocated?"小节":pct(mark.fraction);
  function refresh(){
    const recent=positions.ordered(),item=recent[0];
    const button=$("resume-last");
    button.hidden=!item;
    if(item){
      const name=book.get(item.id).label;
      const title=document.createElement("b"),sub=document.createElement("span");
      title.textContent="继续阅读 · "+name;sub.textContent=progressLabel(item)+"　"+(item.title||"引言");
      button.title=title.textContent+"　"+sub.textContent;
      button.replaceChildren(title,sub);
    }
    sidebar.querySelectorAll(".nav-ch-item").forEach(row=>{
      const pos=positions.pointFor(row.dataset.cid);
      row.querySelector(".ch-position").textContent=pos?progressLabel(pos):"";
    });
  }
  function resume(item){
    if(!item)return;
    if(historyDialog.open)historyDialog.close();
    go(item.id,true,null,{point:item});
  }
  function fillHistory(){
    const recent=positions.ordered();
    $("history-status").textContent=`已读 ${progress()} / ${chapters.length} 章 · ${recent.length} 个阅读位置`;
    $("history-note").textContent=positions.local?
      "每章在本浏览器保留一个位置。分享链接不含个人进度。":"当前浏览器限制存储，断点仅在此页面保留。";
    $("auto-continue").checked=positions.auto;
    $("clear-history").disabled=!recent.length;
    $("confirm-clear").hidden=true;
    const list=$("history-list");
    list.replaceChildren();
    if(!recent.length)list.textContent="向下阅读后会自动保存，随时可以从这里返回。";
    recent.forEach((item,i)=>{
      const b=document.createElement("button"),label=document.createElement("b"),
        sub=document.createElement("span"),value=document.createElement("small");
      label.textContent=(i?"":"继续阅读 · ")+book.get(item.id).label;
      sub.textContent=item.title||"引言";value.textContent=progressLabel(item);
      b.append(label,value,sub);
      b.onclick=()=>resume(item);
      list.appendChild(b);
    });
  }
  function showHistory(){
    positions.flush();close();
    fillHistory();historyDialog.showModal();
  }
  function current(){
    close(false);lastTocId=null;
    document.body.dataset.view=view().type;
    switchGroup(!active());
    if(active()){
      const ch=book.get(view().id), index=chapters.indexOf(ch);
      $("active-section").textContent=ch.label;
      outline.title="本章目录 · "+ch.label;
      outline.setAttribute("aria-label","打开本章目录 · "+ch.label);
      for(const [id,c,name] of [["prev-shortcut",chapters[index-1],"上一章"],["next-shortcut",chapters[index+1],"下一章"]]){
        const a=$(id);
        a.setAttribute("aria-disabled",String(!c));
        a.title=c?name+" · "+c.label:"";
        a.setAttribute("aria-label",a.title||name);
        if(c)a.href=link(c.id);else a.removeAttribute("href");
      }
    }
    if(!narrow.matches)rail.scrollTop=0;
    toc.scrollTop=0;
  }
  function highlight(id,percent){
    if(!active())return;
    for(const n of document.querySelectorAll(".section-pct"))n.textContent=percent;
    if(lastTocId===id)return;
    lastTocId=id;
    const current=toc.querySelector(".active");
    current?.classList.remove("active");current?.removeAttribute("aria-current");
    const el=toc.querySelector('[data-target="'+CSS.escape(id)+'"]');
    if(el){
      el.classList.add("active");el.setAttribute("aria-current","location");
      const label=book.get(view().id).label;
      $("active-section").textContent=id?label.split(" ")[0]+" · "+el.textContent:label;
      if(!drawer&&!toc.matches(":hover")&&!toc.contains(document.activeElement))center(toc,el);
    }
  }
  menu.onclick=()=>toggle(sidebar);
  outline.onclick=()=>toggle(rail);
  backdrop.onclick=()=>close();
  document.querySelectorAll(".drawer-close").forEach(b=>b.onclick=()=>close());
  $("show-labs").onclick=()=>switchGroup(true);
  $("show-chapters").onclick=()=>switchGroup(false);
  $("reading-progress").onclick=$("show-history").onclick=showHistory;
  $("close-history").onclick=()=>historyDialog.close();
  $("resume-last").onclick=()=>resume(positions.ordered()[0]);
  $("auto-continue").onchange=e=>positions.auto=e.target.checked;
  $("clear-history").onclick=()=>{$("confirm-clear").hidden=false;$("cancel-clear").focus();};
  $("cancel-clear").onclick=()=>{$("confirm-clear").hidden=true;$("clear-history").focus();};
  $("erase-history").onclick=()=>{positions.clear();fillHistory();$("close-history").focus();};
  for(const query of [small,narrow])query.addEventListener("change",()=>{close(false);locate();});
  document.addEventListener("keydown",e=>{
    if(!drawer||e.key!=="Tab")return;
    const focusable=[...drawer.querySelectorAll('button,a[href],input,select,[tabindex="0"]')].filter(el=>!el.disabled&&el.offsetHeight);
    const i=focusable.indexOf(document.activeElement);
    if(i<0||(e.shiftKey?i===0:i===focusable.length-1)){
      e.preventDefault();
      focusable[e.shiftKey?focusable.length-1:0]?.focus();
    }
  });
  layout();refresh();
  return {current,highlight,refresh,close,toggle:()=>toggle(sidebar)};
};
