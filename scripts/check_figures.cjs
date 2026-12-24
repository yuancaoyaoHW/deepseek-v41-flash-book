// Offline by default. Pass the reader URL to check a served copy instead.
const {chromium} = require("playwright-core");
const assert = require("node:assert/strict");
const {join} = require("node:path");
const {pathToFileURL} = require("node:url");

const base = process.argv[2] || pathToFileURL(join(__dirname, "../docs/index.html")).href;
const widths = [1600, 1440, 1280, 1000, 820, 390, 320];

async function inspect(page) {
  const failures = [];
  page.on("pageerror", error => failures.push(error.message));
  page.setDefaultTimeout(10000);
  await page.goto(base);
  const {chapters,labs} = await page.evaluate(() => ({
    chapters: window.DEEPSEEK_BOOK_DATA.chapters.map(c => ({
      id:c.id, layer:c.systemMeta.layerId, diagrams:c.mermaidCount,
      layouts:(c.markdown.match(/^```layout:/gm)||[]).length,
      widgets:(c.markdown.match(/^```widget:/gm)||[]).length
    })),
    labs:[...document.querySelectorAll("button[data-lab]")].map(el => el.dataset.lab)
  }));
  const go = async id => {
    await page.goto(base + "#ch:" + encodeURIComponent(id));
    await page.waitForFunction(cid => document.querySelector(".nav-ch-item.active")?.dataset.cid === cid, id);
  };
  let figures=0, views=0, widgets=0, details=0;
  for (const {id,layer,diagrams,layouts,widgets:count} of chapters) {
    await go(id);
    await page.locator("article details").evaluateAll(list => list.forEach(d => d.open=true));
    assert.equal(await page.locator(".mm-layer.active .mm-level").textContent(),layer,id);
    assert.equal(await page.locator("article .mermaid-card .arch-canvas svg").count(),diagrams,id);
    assert.equal(await page.locator("article .ascii-box .arch-canvas svg").count(),layouts,id);
    assert.equal(await page.locator("article .widget-card").count(),count,id);
    figures+=diagrams+layouts;
    widgets+=count;
    for(const width of widths) {
      await page.setViewportSize({width,height:940});
      const result = await page.evaluate(async theme => {
        document.documentElement.dataset.theme=theme;
        await document.fonts.ready;
        await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
        const errors=[];
        let views=0;
        for(const el of document.querySelectorAll("#main-pane,article,.widget-card,.mermaid-toolbar,.arch-tabs,.arch-canvas,.right-rail")){
          if(el.clientWidth && el.scrollWidth>el.clientWidth+2) errors.push("overflow "+el.className);
        }
        for(const host of document.querySelectorAll("article .arch-svg-host")){
          const tabs=[...host.querySelectorAll("[data-arch-tab]")];
          for(const tab of tabs.length ? tabs : [null]){
            tab?.click();
            views++;
            const key=host.dataset.archId+" "+(tab?.textContent||"");
            if(tab && tab.getAttribute("aria-selected")!=="true")errors.push("inactive "+key);
            const svg=host.querySelector("svg"), box=svg.getBoundingClientRect();
            if(!box.width||!svg.getAttribute("aria-label")||svg.querySelector('[x="NaN"],[y="NaN"],[width="NaN"],[d*="NaN"]')||svg.outerHTML.includes("undefined"))errors.push("invalid "+key);
            const labels=[...svg.querySelectorAll("text")].map(t=>[t.textContent,t.getBoundingClientRect()]);
            for(const [i,[s,r]] of labels.entries()){
              if(r.left<box.left-1||r.right>box.right+1||r.top<box.top-1||r.bottom>box.bottom+1||r.height<10)
                errors.push(key+" clipped or small "+s);
              for(const [other,b] of labels.slice(i+1)){
                if(Math.min(r.right,b.right)-Math.max(r.left,b.left)>2 && Math.min(r.bottom,b.bottom)-Math.max(r.top,b.top)>2)
                  errors.push(key+" collision "+s+" / "+other);
              }
            }
          }
        }
        return {views,errors};
      },width===390||width===1280?"dark":"light");
      views+=result.views;
      failures.push(...result.errors.map(e=>id+" "+width+" "+e));
    }
    // Inspect what the drawing replaced, including copyable code and all detail tabs.
    const refs=await page.evaluate(() => {
      const errors=[];
      let details=0;
      const zoom=(btn,svgClass) => {
        btn.click();
        if(!document.querySelector("#lightbox-modal:not(.hidden) #lightbox-stage svg."+svgClass))errors.push("zoom "+svgClass);
        document.querySelector("#lb-close").click();
      };
      for(const card of document.querySelectorAll("article .ascii-box")){
        const toggle=card.querySelector("[data-toggle-layout]"), raw=card.querySelector("[data-toggle-ascii-raw]");
        const source=card.querySelector(".ascii-raw-pre");
        const btn=card.querySelector("[data-open-ascii-lb]");
        zoom(btn,"reading-figure");
        toggle.click();
        zoom(btn,"ascii-svg");
        raw.click();
        if(!source.clientHeight||source.textContent!==decodeURIComponent(card.querySelector("[data-copy]").dataset.copy)) errors.push("source");
        raw.click();
        toggle.click();
        if(!card.querySelector(".arch-canvas").clientHeight)errors.push("layout return");
      }
      for(const card of document.querySelectorAll("article .mermaid-card")){
        const detail=card.querySelector("[data-open-detail]");
        if(detail) for(const tab of card.querySelectorAll("[data-arch-tab]")){
          tab.click(); zoom(detail,"arch-svg"); details++;
        }
        zoom(card.querySelector("[data-open-arch-lb]"),"arch-svg");
      }
      return {details,errors};
    });
    details+=refs.details;
    failures.push(...refs.errors.map(e=>id+" "+e));
    for(const card of await page.locator("article .mermaid-card").all()) {
      const toggle=card.locator("[data-toggle-arch-mmd]");
      await toggle.evaluate(b=>b.click());
      await card.locator(".mermaid-container svg").waitFor({state:"visible"});
      await toggle.evaluate(b=>b.click());
      await card.locator(".arch-canvas svg").waitFor({state:"visible"});
    }
  }
  for(const name of labs) {
    await page.goto(base+"#lab:"+name);
    await page.waitForSelector('.nav-lab-btn.active[data-lab="'+name+'"]',{state:"attached"});
    for(const width of [390,1440]){
      await page.setViewportSize({width,height:940});
      const ok=await page.locator("#main-pane").evaluate(el=>el.scrollWidth<=el.clientWidth+2);
      if(!ok)failures.push(name+" "+width+" overflow");
    }
  }
  await page.setViewportSize({width:1440,height:940});
  const chapter2=chapters.find(c=>c.id.startsWith("02_")).id;
  await go(chapter2);
  const toggle=page.locator("#btn-minimap-toggle");
  await toggle.click();
  await page.reload();
  await page.waitForSelector("#system-minimap.hidden",{state:"attached"});
  await toggle.click();
  const evidence=page.locator('button[data-ev="A"]');
  await evidence.click();
  assert.equal(await evidence.getAttribute("aria-pressed"),"false");
  await page.check("#chk-focus-evidence");
  assert(await page.locator(".ev-dim-mode .ev-unmatched").count());
  await evidence.click();
  await page.click("[data-mm-trace='S6']");
  await page.waitForURL(/#lab:tracer@S6$/);
  await go(chapter2);
  await page.click("[data-mm-chain='C1']");
  await page.waitForSelector(".chain-row.highlight");
  await go(chapter2);
  await page.click('[data-mm-go^="06_"]');
  await page.waitForFunction(()=>document.title.startsWith("06 "));
  console.log({chapters:chapters.length,labs:labs.length,figures,views,widgets,details,widths});
  assert.deepEqual(failures,[]);
}

(async()=>{
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try { await inspect(await browser.newPage()); }
  finally { await browser.close(); }
})().catch(error=>{ console.error(error); process.exitCode=1; });
