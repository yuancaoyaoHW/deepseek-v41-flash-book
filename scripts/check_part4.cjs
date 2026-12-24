// Offline by default. Accepts the base URL of a built reader.
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright-core");
const root = join(__dirname, "..");
const base = process.argv[2] || pathToFileURL(join(root, "docs/index.html")).href;
const fromDisk = file => readFileSync(join(root,file),"utf8");

async function verify(browser, width, theme) {
  const page = await browser.newPage({viewport:{width,height:940}});
  page.setDefaultTimeout(13000);
  const errors=[];
  page.on("pageerror", e=>errors.push(e.message));
  await page.addInitScript(t=>localStorage.setItem("dsv41_theme",t), theme);
  await page.goto(base);
  const data = await page.evaluate(()=>window.DEEPSEEK_BOOK_DATA);
  assert.deepEqual(data.pareto,JSON.parse(fromDisk("sources/pareto.json")));
  assert.equal(data.glossary.filter(g=>g.kind==="glossary").length,82);
  const list = data.chapters.filter(c=>c.partId==="part4"||c.id.startsWith("附录B_"));
  const ids = Object.fromEntries(list.map(ch=>[ch.id.split("_")[0],ch.id]));
  assert.deepEqual(list.map(c=>c.id.split("_")[0]),["15","15B","15C","16","16B","17","附录B"]);
  const url = (id, sec="")=>base+"#ch:"+encodeURIComponent(ids[id])+sec;
  const locate = async (id,sec="")=>{
    await page.goto(url(id,sec));
    await page.waitForFunction(s=>document.title.startsWith(s+" "),id);
    if (sec) await page.waitForSelector("#"+sec.slice(1)+".sec-flash");
  };
  const widget = name => page.locator('article [data-widget="'+name+'"]');
  const stats = host => host.locator(".w-kpi strong").allTextContents();
  const text = host => host.locator(".w-readout").innerText();
  const field = (host,key)=>host.locator('[data-field="'+key+'"]');
  for (const ch of list) {
    const id=ch.id.split("_")[0];
    assert.equal(fromDisk("textbook/"+ch.filename).trim(),ch.markdown.trim());
    await locate(id);
    await page.waitForFunction(n=>document.querySelectorAll("article .mermaid-card:has(svg)").length===n,ch.mermaidCount);
    assert.equal(await page.locator(".katex-err,.katex-error,.mermaid-error").count(),0);
    const faults=await page.evaluate(()=>{
      const all=s=>[...document.querySelectorAll(s)];
      const failures=[];
      for (const el of all("article,.topbar,.perf,.pf-controls,.w-body,#main-pane")) {
        if(el.scrollWidth>el.clientWidth+1) failures.push(el.className+" overflows");
      }
      for (const a of all("article a[href]")) {
        const href=decodeURIComponent(a.getAttribute("href"));
        if (href.startsWith("#ch:")) {
          const [target,sec]=href.slice(4).split("@");
          if(!window.DEEPSEEK_BOOK_DATA.chapters.some(c=>c.id===target)) failures.push(href);
          if(sec&&target===window.DEEPSEEK_BOOK_DATA.chapters.find(c=>c.title===document.querySelector("article h1").innerText)?.id && !document.getElementById(sec)) failures.push(href);
        } else if (href.startsWith("#")&&!href.startsWith("#lab:")) failures.push(href);
      }
      const article=document.querySelector("article").cloneNode(true);
      article.querySelectorAll("pre").forEach(el=>el.remove());
      const raw=article.textContent.match(/.{0,16}(?:未知交互|组件渲染异常|@@CODE|@@MATH|\]\(https?:|\*\*|auto:prefill).{0,25}/);
      if (raw) failures.push(raw[0]);
      return failures;
    });
    assert.deepEqual(faults, [],id+" "+faults.join(", "));
    if (id==="15") {
      const t=widget("perf-trace");
      assert.deepEqual(await stats(t),["8 ms","1 ms","21 ms"]);
      await t.locator("[data-trace=tail]").click();
      assert.deepEqual(await stats(t),["1 ms","8 ms","21 ms"]);
      await t.locator("[data-trace=normal]").click();
      assert.equal((await stats(t))[2],"14 ms");
      const r=widget("perf-roof");
      assert.deepEqual(await stats(r),["14.27 GB","2.13 ms","1.78 ms"]);
      await r.locator('[data-traffic="3"]').click();
      assert.match(await text(r),/访存项更长/);
      await field(r,"roof-device").selectOption("2250,8");
      assert.match(await text(r),/计算项更长/);
    }
    if (id==="15B") {
      const w=widget("perf-window");
      assert.deepEqual(await w.locator(".pf-bar b").allTextContents(),["22,158","18,003"]);
      await w.locator("input").fill("50");
      assert.equal(await w.locator(".pf-bar b").last().innerText(),"13,848");
      await w.locator("[data-sample=clean]").click();
      assert.equal((await stats(w))[0],"90.91");
      await w.locator("[data-sample=all]").click();
      assert.equal((await stats(w))[0],"68.97");
      for (const button of await page.locator("[data-arch-tab]").all()) {
        await button.click();assert.equal(await button.getAttribute("aria-selected"),"true");
      }
      await page.click("[data-toggle-arch-mmd]");
      await page.locator(".mermaid-container svg").waitFor({state:"visible"});
      await page.click("[data-toggle-arch-mmd]");
      const f=widget("perf-pareto");
      assert.match(await text(f),/2\.65/);
      await field(f,"floor").fill("150");
      assert.match(await text(f),/3\.51/);
      await field(f,"floor").fill("360");
      assert.equal(await f.locator(".pf-pick b").filter({hasText:"没有达标"}).count(),2);
      const t=widget("perf-stream");
      for(const [mode,gap] of [["even",20],["burst",40],["late",80]]) {
        await t.locator("[data-stream="+mode+"]").click();
        assert.deepEqual(await stats(t),["100 ms","20 ms",gap+" ms"]);
      }
    }
    if (id==="15C") {
      const w=widget("perf-plan");
      assert.deepEqual(await stats(w),["3.28 ∶ 1","3 × 4 = 12","1 × 64 = 64"]);
      assert.match(await text(w), /低于曲线最小并发/);
      await field(w,"rf-hw").selectOption("ascend");
      assert.deepEqual(await stats(w),["3.43 ∶ 1","5 × 8 = 40","1 × 64 = 64"]);
      await w.locator("[data-plan=fixed]").click();
      assert.equal((await stats(w))[0],"2.64 ∶ 1");
      await field(w,"rf-max").selectOption("600");
      assert.equal((await stats(w))[0],"2.69 ∶ 1");
      await field(w,"rf-max").selectOption("50");
      assert.match(await text(w),/步时超限/);
      await field(w,"rf-hit").fill("105");
      assert.match(await text(w),/允许范围/);
      assert.deepEqual(await stats(w),[]);
    }
    if (id==="16") {
      const w=widget("kv-evolution");
      await field(w,"history").selectOption("1048576");
      assert.match(await w.innerText(),/890 MiB/);
      await field(w,"index").selectOption("132");
      assert.match(await w.innerText(),/3,547\.5 B/);
    }
    if (id==="17") {
      const finder=widget("reference-finder");
      assert.equal(await page.locator("table.source-list tbody tr").count(),250);
      await finder.locator('[data-ref="repo"]').selectOption("DeepInfer");
      await finder.locator("input").fill("benchmark.py");
      await finder.locator(".ref-results [type=button]").first().click();
      assert.match(await page.locator("tr:focus").innerText(),/benchmark\.py/);
      const links=page.locator('article .table-scroll a[href^="#ch:17_"][href*="@"]');
      assert.equal(await links.count(),9);
      for (let i=0;i<9;i++) {
        const a=links.nth(i), dst=(await a.getAttribute("href")).split("@")[1];
        const expected=(await a.textContent()).split(" ")[0].replace(/\.$/,"");
        await a.click();
        await page.waitForSelector("#"+dst+".sec-flash");
        assert((await page.locator("#"+dst).innerText()).startsWith(expected));
        assert((await page.title()).startsWith("17 "));
      }
    }
    console.log(width,theme,id,"OK");
  }
  // Old 15 bookmarks have to resolve before the new chapter is rendered.
  for (const [old,id,target] of [[18,"15","perf-17"],[32,"附录B","sec-0"],[44,"15B","sec-18"],[21,"15C","sec-7"]]) {
    await page.goto(url("15","@sec-"+old));
    await page.waitForFunction(s=>document.title.startsWith(s+" "),id);
    await page.waitForSelector("#"+target+".sec-flash");
  }
  await page.goto(base+"#lab:roofline");
  const lab=page.locator("#lab-view [data-widget=perf-plan]");
  await lab.locator("[data-plan=fixed]").click();
  assert.equal((await stats(lab))[0],"2.64 ∶ 1");
  await field(page.locator("#lab-view"),"floor").fill("150");
  await page.click("[data-transfer-speed]");
  assert.equal(await field(lab,"rf-bd").inputValue(),"0");
  assert.equal(await field(lab,"rf-min").inputValue(),"150");
  assert.match(await lab.locator(".pf-stages").innerText(),/6,795/);
  await page.click("#btn-search-open");
  await page.fill("#search-input","2.13 ms 和 11.52 ms");
  await page.locator(".search-hit-title").filter({hasText:"2.13 ms 和 11.52 ms"}).first().click();
  await page.waitForSelector("#perf-15.sec-flash");
  await page.reload();
  await page.waitForSelector("#perf-15.sec-flash");
  assert.deepEqual(errors,[]);
  console.log(width, "old bookmarks, Lab 3, search and reload OK");
  await page.close();
}

(async()=>{
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try {await verify(browser,1440,"dark");await verify(browser,390,"light");}
  finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
