// Check the actual data viewport as well as the article. Full view is the
// only mode where swiping horizontally should be necessary.
const assert=require("node:assert/strict");
const {chromium}=require("playwright-core");
const {pathToFileURL}=require("node:url");
const {resolve}=require("node:path");
const base=process.argv[2]||pathToFileURL(resolve(__dirname,"../docs/index.html")).href;
const widths=[320,390,820,1024,1440];

async function verify(page){
  page.setDefaultTimeout(15000);
  page.setDefaultNavigationTimeout(65000);
  const faults=[];
  page.on("pageerror",e=>faults.push(String(e)));
  await page.goto(base);
  const chapters=await page.evaluate(()=>window.DEEPSEEK_BOOK_DATA.chapters.map(c=>c.id));
  const jump=async id=>{
    await page.goto(base+"#ch:"+encodeURIComponent(id));
    await page.waitForFunction(key=>document.querySelector(".nav-ch-item.active")?.dataset.cid===key,id);
  };
  const dimensions=Object.fromEntries(widths.map(w=>[w,{tables:0,compare:0,cards:0,overflow:0}]));
  for(const id of chapters) {
    await jump(id);
    await page.locator("article details").evaluateAll(els=>els.forEach(el=>el.open=true));
    for(const width of widths){
      await page.setViewportSize({width,height:850});
      const result=await page.evaluate(async()=>{
        await document.fonts.ready;
        await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));
        const issues=[];
        const containers=[...document.querySelectorAll("article .table-scroll")].filter(el=>!el.closest(".widget-card"));
        let overflow=0;
        const modes=containers.map((wrap,index)=>{
          const view=wrap.querySelector(".rt-viewport")||wrap;
          const table=wrap.querySelector("table");
          const mode=wrap.dataset.rtView;
          const note=detail=>issues.push([index,mode,detail,table.rows[0].textContent.slice(0,30)]);
          if(!mode&&!wrap.classList.contains("ops-list"))note("no layout");
          if(!view.clientWidth)note("hidden");
          if(wrap.scrollWidth>wrap.clientWidth+1||view.scrollWidth>view.clientWidth+1){
            overflow++;note("width "+view.clientWidth+"/"+view.scrollWidth);
          }
          if([...table.querySelectorAll("tbody td")].some(td=>td.clientWidth&&td.scrollWidth>td.clientWidth+2))note("cell overflow");
          if(mode==="compare"){
            const cols=[...table.rows[0].cells].filter(td=>td.getBoundingClientRect().width>0);
            if(cols.length!==3||cols[0]!==table.rows[0].cells[0])note("comparison columns");
          }
          if(mode==="cards"&&!wrap.classList.contains("rt-issue")){
            if([...table.tBodies[0].querySelectorAll("td")].some(td=>!td.getBoundingClientRect().width))note("lost content");
          }
          return mode;
        });
        return {issues,counts:{tables:containers.length,cards:modes.filter(m=>m==="cards").length,
          compare:modes.filter(m=>m==="compare").length,overflow}};
      });
      for(const [key,value] of Object.entries(result.counts))dimensions[width][key]+=value;
      faults.push(...result.issues.map(x=>[id,width,...x]));
    }
  }
  console.log(dimensions);
  assert.deepEqual(faults,[]);

  const chapter=key=>jump(chapters.find(id=>id.startsWith(key+"_")));
  await page.setViewportSize({width:390,height:844});
  await chapter("15B");
  const compare = page.locator("article .rt-shell").filter({has:page.locator("th",{hasText:"EP8 每用户"})});
  await compare.locator(".rt-pick select").first().waitFor();
  const picks=compare.locator(".rt-pick select");
  const col=async i=>picks.nth(i).inputValue();
  assert.deepEqual([await col(0),await col(1)],["1","3"]);
  await picks.nth(0).selectOption("3"); // selecting the peer swaps both columns.
  assert.deepEqual([await col(0),await col(1)],["3","1"]);
  await picks.nth(1).selectOption("4");
  const read=()=>compare.locator("tbody tr").first().evaluate(row=>[...row.cells].filter(c=>c.clientWidth)
    .sort((a,b)=>a.offsetLeft-b.offsetLeft).map(c=>c.textContent.trim()));
  assert.deepEqual(await read(),["8","325.3","2,614"]);
  const mode=m=>compare.locator('[data-rt-mode="'+m+'"]').click();
  await mode("cards");
  assert.equal((await read()).length,6);
  await mode("full");
  const fixed=await compare.locator(".rt-viewport").evaluate(el=>{
    const left=()=>el.querySelector("tbody td").getBoundingClientRect().left;
    const before=left();
    el.scrollLeft=el.scrollWidth;
    return el.scrollLeft>0&&Math.abs(before-left())<2;
  });
  assert(fixed,"first column should remain visible");
  await mode("compare");
  await page.emulateMedia({media:"print"});
  assert.equal((await read()).length,6);
  assert(!await compare.locator(".rt-tools").isVisible());
  await page.emulateMedia({media:"screen"});
  assert.deepEqual(await read(),["8","325.3","2,614"]);
  await page.reload();
  await picks.first().waitFor();
  assert.deepEqual([await col(0),await col(1)],["3","4"]);
  await chapter("09");
  const issue=page.locator("article .rt-issue").first();
  const later=issue.locator("tbody tr").nth(1);
  const detail=later.locator("td").last();
  assert(!await detail.isVisible());
  await later.locator(".rt-disclosure").click();
  assert(await detail.isVisible());
  await issue.locator(".rt-all").click();
  assert.equal(await issue.locator('tr[data-rt-open="no"]').count(),0);
  await issue.locator(".rt-all").click();
  assert(!await detail.isVisible());
  await page.reload();
  await later.locator(".rt-disclosure").waitFor();
  assert.equal(await issue.locator('tr[data-rt-open="yes"]').count(),0);
  await page.emulateMedia({media:"print"});
  assert(await detail.isVisible());
  await page.emulateMedia({media:"screen"});
  await issue.locator('[data-rt-mode="full"]').click();
  assert(await detail.isVisible());
  await chapter("17");
  const refs=page.locator('article .source-list tbody tr');
  assert.equal(await refs.count(),250);
  const finder=page.locator('article [data-widget="reference-finder"]');
  await finder.locator("input").fill("benchmark.py");
  await finder.locator(".ref-results button").first().click();
  assert.match(await page.locator("tr:focus").innerText(),/benchmark\.py/);
  await chapter("附录C");
  assert.equal(await page.locator("article tr[data-env-name]").count(),62);
  assert.deepEqual(faults,[]);
  console.log("Column selection, sticky identifiers, complete print, diagnosis, source lookup and appendix OK");
}
(async()=>{
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try{await verify(await browser.newPage());}finally{await browser.close();}
})().catch(err=>{console.error(err);process.exitCode=1;});
