// Reading positions are scoped to the book. Pass a URL to test the served site.
const {chromium}=require("playwright-core");
const assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
const {join}=require("node:path");
const base=process.argv[2]||pathToFileURL(join(__dirname,"../docs/index.html")).href;
const url=(id,anchor="")=>base+"#ch:"+encodeURIComponent(id)+(anchor?"@"+anchor:"");
const pane="#main-pane";
const y=p=>p.locator(pane).evaluate(n=>n.scrollTop);
const getTop=loc=>loc.evaluate(el=>el.getBoundingClientRect().top-document.getElementById("main-pane").getBoundingClientRect().top);
const to=async(loc,offset=24)=>loc.evaluate((el,dy)=>{
  const p=document.getElementById("main-pane");
  p.scrollTo({top:p.scrollTop+el.getBoundingClientRect().top-p.getBoundingClientRect().top-dy,behavior:"instant"});
},offset);
async function settled(page) {
  await page.evaluate(async()=>{
    await document.fonts.ready;
    for(let i=0;i<4;i++)await new Promise(r=>requestAnimationFrame(r));
  });
}
async function at(page,id){
  await page.waitForFunction(id=>document.querySelector(".nav-ch-item.active")?.dataset.cid===id,id);
  await settled(page);
}
async function near(p,value,note){
  await settled(p);
  const pos=await y(p);
  assert(Math.abs(pos-value)<5,note+" · scrollTop "+pos+" vs "+value);
}
async function check(browser,width){
  const context=await browser.newContext({viewport:{width,height:868},hasTouch:width<=820});
  context.setDefaultNavigationTimeout(65000);
  context.setDefaultTimeout(10000);
  const p=await context.newPage();
  const errors=[];p.on("pageerror",e=>errors.push(e.message));
  await p.goto(base);
  const ids=await p.evaluate(()=>Object.fromEntries(window.DEEPSEEK_BOOK_DATA.chapters.map(c=>[c.id.split("_")[0],c.id])));
  const id=ids["00B"];
  await p.goto(url(id));
  await at(p,id);
  await p.fill("[data-ms]","3");
  const node=p.locator('[data-widget="step-paths"]');
  await to(node);
  const origin=await y(p);
  assert(origin>1000);
  if(width<=1180){
    await p.click("#btn-toc-toggle");
    assert(await p.locator("#toc-list").isVisible());
    assert(await p.locator("#right-rail").evaluate(el=>el.contains(document.activeElement)));
    await p.keyboard.press("Escape");
    assert(!await p.locator("#right-rail").isVisible());
    await p.click("#btn-toc-toggle");
  }
  await p.click('#toc-list a[data-target="model-10"]');
  await p.waitForSelector("#model-10.sec-flash");
  assert(p.url().endsWith("@model-10"));
  assert.equal(await p.inputValue("[data-ms]"),"3");
  assert((await getTop(p.locator("#model-10")))>=0);
  await p.goBack();await near(p,origin,"same chapter back");
  assert.equal(await p.inputValue("[data-ms]"),"3");
  await p.goForward();await p.waitForSelector("#model-10.sec-flash");
  await to(node);
  await p.reload();
  await near(p,origin,"reload after moving away from anchor");
  await p.click('#chapter-pager .next');
  await at(p,ids["01"]);
  assert((await y(p))<5);
  await to(p.locator("#model-10"));
  const other=await y(p);
  await p.waitForTimeout(300);
  await p.goBack();
  await at(p,id);
  // Clicking the next button auto-scrolls the pager before leaving.
  assert((await y(p))>origin);
  await p.goForward();await at(p,ids["01"]);
  await near(p,other,"forward to a paragraph");
  await to(p.locator("#model-15"));
  const sec=await y(p);
  await p.waitForFunction(()=>JSON.parse(localStorage.getItem("dsv41_reader_v1:pos:"+document.querySelector(".nav-ch-item.active").dataset.cid))?.section==="model-15");
  const tab=await context.newPage();
  await tab.goto(base);
  await at(tab,ids["01"]);
  await near(tab,sec,"auto resume from root");
  await tab.goto(url(ids["01"],"model-2"));
  await tab.waitForSelector("#model-2.sec-flash");
  assert(Math.abs((await getTop(tab.locator("#model-2")))-18)<5);
  await tab.close();

  if(width<=820)await p.click("#btn-sidebar-toggle");
  await p.click("#show-labs");
  await p.click('[data-lab="parity"]');
  await p.waitForSelector(".pr-status");
  await p.goBack();
  await at(p,ids["01"]);await near(p,sec,"back from lab");
  if(width<=820)await p.click("#btn-sidebar-toggle");
  await p.click("#show-history");
  assert(await p.locator("#reading-history").isVisible());
  assert.match(await p.locator("#history-list").innerText(),/01/);
  await p.uncheck("#auto-continue");
  await p.click("#close-history");
  const tab2=await context.newPage();
  await tab2.goto(base);
  await at(tab2,ids["00"]);assert.equal(await y(tab2),0);
  await tab2.close();
  // A source index row occupies a different fraction of a screen on mobile.
  await p.goto(url(ids["17"]));await at(p,ids["17"]);
  const source=p.locator("table.source-list tbody tr").nth(128);
  await source.evaluate(row=>row.closest("details").open=true);
  await settled(p);
  await to(source,8);
  await p.reload();await at(p,ids["17"]);
  assert(Math.abs(await getTop(source)-8)<5,"row not restored");
  if(width===390){
    for(const w of [1440,390]){
      await p.setViewportSize({width:w,height:868});
      await settled(p);
      assert(Math.abs(await getTop(source)-8)<5,"source row shifted on reflow to "+w);
    }
  }
  await p.click("#btn-search-open");
  await p.fill("#search-input","把截图放回来");
  await p.press("#search-input","ArrowDown");
  assert(await p.locator(".search-hit.keyboard-hit").count());
  await p.press("#search-input","Enter");
  await at(p,ids["16B"]);
  assert(await p.locator("#sec-13.sec-flash").count());
  // Save a partially read code block, including its fold state.
  await p.goto(url(ids["03"]));await at(p,ids["03"]);
  const code=p.locator(".code-card:has([data-toggle-fold])").first();
  await code.locator("[data-toggle-fold]").click();
  await to(code,-131);
  await p.reload();await at(p,ids["03"]);
  assert(!(await code.evaluate(el=>el.classList.contains("collapsed"))));
  assert(Math.abs(await getTop(code)+131)<5,"code not restored");
  await p.click("#btn-mark-read");
  await p.click("#reading-progress");await p.click("#clear-history");await p.click("#erase-history");
  assert.equal(await p.locator("#history-list button").count(),0);
  await p.click("#close-history");await p.reload();
  assert(await p.locator("#btn-mark-read.is-read").count());
  assert.equal(await y(p),0);
  assert.deepEqual(errors,[]);
  await context.close();
  console.log(width,"drawer, jump, back/forward, reload, new tab, deep link, lab, table, code, opt-out and clear OK");
}
(async()=>{
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try{for(const width of [390,1440,320,1024])await check(browser,width);}
  finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
