// Built edition by default. Optionally pass the reader's base URL.
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright-core");

const root = join(__dirname, "..");
const base = process.argv[2] || pathToFileURL(join(root,"docs/index.html")).href;
const disk = f => readFileSync(join(root,f),"utf8");
const chapters = ["18","18B","18C","19","19B","19C","19D","19E"];
const legacy = {
  "18":["18","18","18","18B","18","18","18","18","18","18","18B","18C",
        "18B","18","18","18","18C","18C","18C","18B","18C","18C","18","18"],
  "19":["19","19","19","19","19","19D","19","19","19","19B","19B","19B","19","19",
        "19B","19","19C","19","19","19","19B","19D","19C","19D","19D","19C","19",
        "19E","19E","19E","19D","19E","19E"]
};

async function check(browser,width,theme) {
  const page=await browser.newPage({viewport:{width,height:950}});
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  page.setDefaultTimeout(13000);
  await page.addInitScript(t=>localStorage.setItem("dsv41_theme",t), theme);
  await page.goto(base);
  const data=await page.evaluate(()=>window.DEEPSEEK_BOOK_DATA);
  const fifth=data.chapters.filter(c=>c.partId==="part5");
  assert.deepEqual(fifth.map(ch=>ch.id.split("_")[0]),chapters);
  const ids=Object.fromEntries(fifth.map(c=>[c.id.split("_")[0],c.id]));
  assert.deepEqual(data.training,JSON.parse(disk("scripts/examples/training.json")));
  assert.deepEqual(data.trajectory,JSON.parse(disk("scripts/examples/trajectory.json")));
  const locate=async(id,sec="")=>{
    await page.goto(base+"#ch:"+encodeURIComponent(ids[id])+sec);
    if(!sec) await page.waitForFunction(name=>document.title.startsWith(name+" "),id);
  };
  const stats=()=>page.locator("article .training .w-kpi strong").allTextContents();
  const note=()=>page.locator("article .training .w-readout").innerText();
  const field=(key,index)=>page.selectOption('article [data-field="'+key+'"]',String(index));
  let figures=0;
  for(const chapter of fifth) {
    const id=chapter.id.split("_")[0];
    await locate(id);
    assert.equal(disk("textbook/"+chapter.filename).trim(), chapter.markdown.trim());
    await page.waitForFunction(n=>document.querySelectorAll("article .arch-svg-host svg").length===n,chapter.mermaidCount);
    assert.equal(await page.locator("article h2,article h3,article h4").count(),chapter.headings.length,id);
    const faults=await page.evaluate(()=>{
      const issues=[];
      for(const el of document.querySelectorAll("article,.topbar,.training,.pf-controls,.w-body,.tr-view,#main-pane")){
        if(el.scrollWidth>el.clientWidth+1) issues.push("overflow "+el.className);
      }
      for(const a of document.querySelectorAll('article a[href^="#ch:"]')){
        const name=decodeURIComponent(a.getAttribute("href").slice(4).split("@")[0]);
        if(!window.DEEPSEEK_BOOK_DATA.chapters.some(c=>c.id===name)) issues.push("link "+name);
      }
      if(document.querySelector(".katex-err,.katex-error,.mermaid-error")) issues.push("math/diagram");
      const article=document.querySelector("article").cloneNode(true);
      article.querySelectorAll("pre,.katex").forEach(el=>el.remove());
      const raw=article.textContent.match(/.{0,15}(?:未知交互|组件渲染异常|@@CODE|@@MATH|\]\(https?:|\*\*|\$|\(@).{0,25}/);
      if(raw) issues.push(raw[0]);
      return issues;
    });
    assert.deepEqual(faults,[],id+" "+faults.join(", "));
    for(const card of await page.locator("article .mermaid-card").all()) {
      figures++;
      const tabs=await card.locator("[data-arch-tab]").all();
      const verifyLabels=async()=>{
        const bad=await card.locator(".arch-svg-host svg").evaluate(svg=>{
          const bounds=svg.getBoundingClientRect();
          return [...svg.querySelectorAll("text")].filter(t=>{
            const rect=t.getBoundingClientRect();
            return rect.left<bounds.left-1||rect.right>bounds.right+1||rect.height<10;
          }).map(t=>t.textContent);
        });
        assert.deepEqual(bad,[],id+" unreadable labels "+bad.join(", "));
      };
      await verifyLabels();
      for(const tab of tabs){
        await tab.click();
        assert.equal(await tab.getAttribute("aria-selected"),"true");
        await verifyLabels();
      }
      await card.locator("[data-toggle-arch-mmd]").click();
      await card.locator(".mermaid-container svg").waitFor({state:"visible"});
      await card.locator("[data-toggle-arch-mmd]").click();
    }
    if(id==="18B") {
      for (let i=0;i<5;i++) {
        await field("image",i);
        assert.equal((await stats())[0],["994","1,024","422","184","940"][i]);
      }
      await field("hit",1);assert.match(await note(),/仍需处理/);
      await field("hit",2);assert.match(await note(),/跳过/);
    }
    if(id==="18C") {
      for (const [i,n] of [2,1,3,4].entries()) {
        await field("reject",i);
        assert.deepEqual(await stats(),[n+" / 4",String(n-1),"5 · 6"]);
        assert.equal(await page.locator(".tr-cell.on").count(),n);
      }
    }
    if(id==="19B") {
      for (let rank=0;rank<4;rank++) {
        await field("rank",rank);
        const slots=data.training.ranks[rank];
        assert.equal(await page.locator(".tr-slot").count(),slots.length);
        for (let m=0;m<10;m++) {
          await field("batch",m);
          const actual=await page.locator(".tr-slot mark").allTextContents();
          assert.deepEqual(actual,slots.flatMap(step=>step.split("+")).filter(op=>op.endsWith("."+m)));
          assert.deepEqual(actual.filter(s=>!s.startsWith("W")).map(s=>s.slice(0,2).replace("D","B")),
            ["F0","F1","B1","B0"]);
        }
      }
    }
    if(id==="19C") {
      assert.deepEqual(await stats(),["0.2000","0.4000","2"]);
      await field("tier",1);assert.equal((await stats())[0],"0.0736");
      await field("tier",0);await field("limit",1);assert.equal((await stats())[2],"1");
    }
    if(id==="19D") {
      assert.deepEqual(await stats(),["0","0","8"]);
      await field("next",1);assert.deepEqual(await stats(),["0","1","7"]);
      await field("next",2);assert.deepEqual(await stats(),["0","4","4"]);
      await field("done",1);assert.deepEqual(await stats(),["1","4","4"]);
      await field("done",3);assert.deepEqual(await stats(),["1","1","7"]);
    }
    if(id==="19E") {
      assert.deepEqual(await stats(),["+0.200","1.2214","+0.010"]);
      assert.match(await note(),/2 个超限/);
      await field("target",1);await field("budget",2);
      assert.match(await note(),/在预算内/);
      await field("budget",1);assert.match(await note(),/0 个超限/);
    }
    console.log(width,id,"OK");
  }
  assert.equal(figures,10);

  // Visit every pre-split section from another page, so repeated destinations also get tested.
  for (const [source,targets] of Object.entries(legacy)) {
    for(const [i,dest] of targets.entries()) {
      await locate(source,"@sec-"+i);
      await page.waitForFunction(title=>document.title.startsWith(title+" ")&&document.querySelector("article .sec-flash"),dest);
      const info=await page.locator("article .sec-flash").evaluate(el=>[el.id,el.innerText]);
      assert(info[0].startsWith(dest==="18"?"api-":dest==="19"?"pretrain-":"sec-"));
      if(source==="19"&&i===20) assert.match(info[1],/控制流/);
      if(source==="18"&&i===7) assert.match(info[1],/哪个状态/);
    }
  }
  await page.goto(base+"#lab:envptx");
  await page.fill("#ep-q","USE_MULTIMODAL_POOL");
  assert.match(await page.innerText("#ep-tbody"),/NORMAL \/ PROMPT 开，COMPLETION 关/);
  for (const [term,sec] of [["一个模型别名","api-4"],["为什么先屏蔽","pretrain-9"],["同一条回答也有不同年龄","sec-17"]]) {
    await page.click("#btn-search-open");
    await page.fill("#search-input",term);
    await page.locator(".search-hit-title").filter({hasText:term}).first().click();
    await page.waitForSelector("#"+sec+".sec-flash");
    await page.reload();
    await page.waitForSelector("#"+sec+".sec-flash");
  }
  assert.deepEqual(errors,[]);
  console.log(width,"10 figures, 6 widgets, 57 bookmarks, lab, search and reload OK");
  await page.close();
}

(async()=>{
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try {await check(browser,1440,"dark");await check(browser,390,"light");}
  finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
