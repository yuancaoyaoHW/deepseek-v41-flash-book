// After python3 scripts/build_site.py, run node scripts/check_part3.cjs [reader URL].
// Uses playwright-core and installed Chrome, including for the offline file:// route.
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright-core");
const root = join(__dirname, "..");
const base = process.argv[2] || pathToFileURL(join(root, "docs/index.html")).href;
const stats = (page, sel) => page.locator(sel + " .w-kpi strong").allTextContents();

async function engine(page) {
  const values = () => stats(page, "#w11-kpi");
  assert.deepEqual(await values(), ["130", "128", "2"]);
  await page.click('[data-phase="0"]');
  assert.deepEqual(await values(), ["130", "126", "0"]);
  await page.click('[data-phase="1"]');
  assert.equal(await page.locator("#w11-pages .held").count(), 4);
  await page.selectOption("#w11-accepted", "3");
  assert.deepEqual(await values(), ["130", "130", "4"]);
  await page.check("#w11-stop");
  assert.deepEqual(await values(), ["130", "127", "1"]);
  await page.click('[data-phase="3"]');
  assert.deepEqual(await values(), ["130", "已释放", "1"]);
  await page.uncheck("#w11-stop");
  await page.selectOption("#w11-accepted", "0");
  assert.deepEqual(await values(), ["130", "127", "1"]);
}

async function storage(page) {
  for (const [mode,n,b,ring,stored,total] of [
    ["compact",3,0,144,"1,520,640","3,478,464"],
    ["mask",5,1,144,"1,520,640","3,478,464"],
    ["off",5,0,144,"3,269,376","3,478,464"],
    ["compact",0,6,134,"1,415,040","3,128,928"],
    ["off",0,6,134,"3,042,336","3,128,928"],
    ["compact",0,0,129,"1,362,560","2,954,688"],
    ["compact",5,20,148,"1,562,880","3,618,912"],
  ]) {
    await page.selectOption("#w12-mode", mode);
    await page.selectOption("#w12-n", String(n));
    await page.selectOption("#w12-back", String(b));
    const v = await stats(page,"#w12-state");
    assert.equal(v[0], ring + " 个位置");
    assert.equal(v[1], stored + " B");
    assert.ok((await page.innerText("#w12-note")).includes(total + " B"), await page.innerText("#w12-note"));
  }
  const result = async () => (await stats(page,"#w12-kpi")).at(-1);
  const cycle = i => page.click('#w12-shards [data-s="' + i + '"]');
  assert.equal(await page.locator("#w12-shards button").count(),6);
  assert.match(await page.innerText("#w12-cap"),/166\.88 MiB/);
  assert.equal(await result(), "2.6 ms");
  await cycle(0);
  assert.equal(await result(), "5.7 ms");
  await page.selectOption("#w12-code","10");
  assert.equal(await page.locator("#w12-shards button").count(),12);
  assert.match(await page.innerText("#w12-cap"),/133\.50 MiB/);
  assert.equal(await result(), "2.6 ms");
  await cycle(0);
  assert.equal(await result(), "5.7 ms");
  await cycle(1);
  assert.equal(await result(), "18.0 ms");
  await page.selectOption("#w12-limit", "10");
  assert.equal(await result(), "超时");
  for (const i of [0,1,3]) await cycle(i);
  assert.equal(await result(), "无法恢复");
  await page.click("#w12-reset");
  assert.equal(await result(), "2.5 ms");
  assert.match(await page.innerText("#w12-cap"), /111\.25 MiB/);
  await page.fill("#w12-ctx","1024");
  assert.match(await page.innerText("#w12-cap"), /890\.00 MiB/);
}

async function filesystem(page) {
  const write = '[data-widget="fs-publish"]';
  const read = '[data-widget="fs-recovery"]';
  const show = i => page.click('[data-publish="' + i + '"]');
  const values = () => stats(page,write);
  const state = () => stats(page,read);
  assert.deepEqual(await values(), ["无","G7","未命中"]);
  await show(0);
  assert.deepEqual(await values(), ["E6","无","可见 E6"]);
  await show(1);
  assert.equal(await page.locator(write+' [data-kind="idle"]').count(),6);
  await show(2);
  assert.equal(await page.locator(write+' [data-kind="ok"]').count(),6);
  await show(3);
  assert.deepEqual(await values(), ["E7","无","可见 E7"]);
  for (const n of [0,1,2]) {
    await page.selectOption("#fs-lost",String(n));
    assert.deepEqual(await page.locator(write+' [data-kind="old"] b').allTextContents(),["D2","D3"].slice(0,n));
    for (const allow of [0,1]) {
      await page.selectOption("#fs-allow",String(allow));
      for (const taken of [true,false]) {
        await page.setChecked("#fs-takeover", taken);
        assert.equal((await values())[0], !taken && n <= allow ? "E7" : "无");
        assert.equal(await page.locator(write+' [data-kind="ok"]').count(),6-n);
      }
    }
  }
  const choose = i => page.click('[data-readcase="' + i + '"]');
  const note = () => page.innerText(read+" .w-readout");
  assert.deepEqual(await state(),["3 / 5","4 / 4","解码后可读"]);
  assert.match(await note(),/只对 D2 尝试条件修复/);
  await page.check("#fs-newer");
  assert.match(await note(),/跳过 E7/);
  await page.uncheck("#fs-newer");
  await choose(1);
  assert.deepEqual(await state(),["2 / 5","3 / 4","暂时不足"]);
  await choose(2);
  assert.deepEqual(await state(),["2 / 5","3 / 4","该版不可恢复"]);
  await choose(3);
  assert.deepEqual(await state(),["5 / 5","5 / 4","直接可读"]);
  await page.click('[data-frag="5"]'); // P2 is stale but was never read.
  assert.match(await note(), /无需写回/);
  await page.selectOption("#fs-extra","2");
  assert.match(await note(), /只对 P2/);
  await page.selectOption("#fs-extra","0");
  assert.deepEqual(await state(),["4 / 4","4 / 4","直接可读"]);
  await page.click('[data-frag="0"]');
  assert.deepEqual(await state(),["3 / 4","4 / 4","解码后可读"]);
  assert.match(await note(), /补查 P1、P2/);
  await page.click("#btn-search-open");
  await page.fill("#search-input","第 801 块的回包");
  await page.locator(".search-hit-title").filter({hasText:"6.3 逐个检查第 801 块的回包"}).first().click();
  await page.waitForSelector("#sec-25.sec-flash");
  await page.reload();
  await page.waitForSelector("#sec-25.sec-flash");
  assert.match(await page.innerText("#sec-25"),/801/);
  const y = await page.locator("#sec-25").evaluate(el=>el.getBoundingClientRect().top);
  assert(y >= 48 && y < 150, "restored heading at " + y);
  assert.deepEqual(await state(),["3 / 5","4 / 4","解码后可读"]);
}

async function hardware(page) {
  const values = () => stats(page,"#w13-kpi");
  assert.deepEqual(await values(), ["7 ms","7 ms","8 ms","4 ms"]);
  await page.fill("#w13-cpu", "1");
  assert.equal((await values())[2], "8 ms");
  await page.fill("#w13-cpu", "9");
  assert.equal((await values())[2], "10 ms");
  await page.uncheck("#w13-zos");
  await page.uncheck("#w13-eng");
  assert.deepEqual(await values(), ["8 ms","17 ms","18 ms","0 ms"]);
  await page.click("#w13-reset");
  assert.deepEqual(await values(), ["7 ms","7 ms","8 ms","4 ms"]);
}

async function cluster(page) {
  assert.match(await page.innerText("#w14-route"), /EPBuffer/);
  assert.match(await page.innerText("#w14-cmp"), /445\.00 GiB/);
  await page.selectOption("#w14-domain","all");
  assert.match(await page.innerText("#w14-route"), /Mega-MoE/);
  assert.equal(await page.locator("#w14-domains i").count(),64);
  await page.selectOption("#w14-n","8");
  await page.fill("#w14-b","8");
  const tp = page.locator("#w14-cmp .sys-budget").last();
  assert.match(await tp.innerText(), /6\.95 GiB/);
  assert.match(await tp.innerText(), /预算内/);
  await page.selectOption("#w14-pool","4");
  assert.match(await tp.innerText(), /超预算/);
  for (const [preset, sums] of [["3,15","39 / 42 / 42 / 42"],["2,15","24 / 42 / 42 / 42"],["2,16","42 / 42 / 42 / 42"]]) {
    await page.click('[data-cp="' + preset + '"]');
    assert.ok((await page.innerText("#w14-sum")).includes(sums));
  }
  // The mirror permutation must preserve every query exactly once, even with padding.
  const problems = await page.evaluate(() => {
    const prefix = document.querySelector("#w14-prefix"), query = document.querySelector("#w14-q");
    const failures = [];
    for (let c=+prefix.min; c<=+prefix.max; c++) {
      prefix.value = c;
      for (let n=+query.min; n<=+query.max; n++) {
        query.value = n;
        query.dispatchEvent(new Event("input", {bubbles:true}));
        const pos = [...document.querySelectorAll("#w14-cp span:not(.pad)")].map(t=>Number(t.textContent.slice(1))).sort((a,b)=>a-b);
        const sum = [...document.querySelectorAll("#w14-cp strong")].reduce((a,x)=>a+Number(x.textContent),0);
        if (pos.length !== n || pos.some((x,i)=>x !== i) || sum !== n*c+n*(n+1)/2) failures.push([c,n]);
      }
    }
    return failures;
  });
  assert.deepEqual(problems, []);
}

async function verify(browser, width, theme) {
  const page = await browser.newPage({viewport: {width,height:900}});
  const errors = [];
  page.on("pageerror", e=>errors.push(e.message));
  page.setDefaultTimeout(10000);
  await page.goto(base + "#ch:11_DeepInfer推理引擎");
  if (await page.getAttribute("html","data-theme") !== theme) await page.click("#btn-theme-toggle");
  const chapters = await page.evaluate(()=>window.DEEPSEEK_BOOK_DATA.chapters.filter(ch=>ch.partId==="part3"));
  assert.deepEqual(chapters.map(c=>c.id.split("_")[0]), ["11","12","12B","13","14"]);
  for (const [i,ch] of chapters.entries()) {
    assert.equal(ch.markdown.trim(), readFileSync(join(root, "textbook", ch.filename),"utf8").trim());
    await page.goto(base + "#ch:" + encodeURIComponent(ch.id));
    await page.waitForFunction(id=>document.title.startsWith(id),ch.id.split("_")[0] + " ");
    await page.waitForFunction(n=>document.querySelectorAll(".mermaid-card:has(svg)").length===n, ch.mermaidCount);
    assert.doesNotMatch(await page.innerText("#markdown-body"),/未知交互微模型|组件渲染异常|@@(?:CODE|MATH)|\]\(https?:|@jump:|\*\*/);
    const issues = await page.evaluate(() => {
      const problems = [];
      const docs = new Set(window.DEEPSEEK_BOOK_DATA.chapters.map(c=>c.filename));
      for (const a of document.querySelectorAll("article a[href]")) {
        const href = a.getAttribute("href");
        if (href.startsWith("./") && docs.has(decodeURIComponent(href.slice(2)))) continue;
        if (!/^(https:\/\/|#lab:tracer@S\d+$)/.test(href)) problems.push(href);
      }
      for (const el of document.querySelectorAll(".topbar,article,.widget-card,.w-body,.table-scroll,#main-pane")) {
        if (el.scrollWidth > el.clientWidth+1) problems.push(el.className+" overflow");
      }
      return problems;
    });
    assert.deepEqual(issues, []);
    for (const host of await page.locator(".mermaid-card.has-arch").all()) {
      for (const button of await host.locator("[data-arch-tab]").all()) {
        await button.click();
        assert.equal(await button.getAttribute("aria-selected"),"true");
        assert.equal(await host.locator(".arch-canvas svg").count(),1);
      }
      await host.locator("[data-toggle-arch-mmd]").click();
      await host.locator(".mermaid-container svg").waitFor({state:"visible"});
      await host.locator("[data-toggle-arch-mmd]").click();
    }
    assert.equal(await page.locator(".mermaid-error,.katex-error").count(),0);
    await [engine,storage,filesystem,hardware,cluster][i](page);
    console.log(width,theme,ch.id, "OK");
  }
  await page.click('article a[href="#lab:tracer@S14"]');
  await page.waitForSelector("#tr-detail h2");
  assert.match(await page.innerText("#tr-detail"),/DeepEP Hybrid Dispatch/);
  await page.goto(base+"#lab:tracer@S2");
  await page.waitForFunction(()=>document.querySelector("#tr-detail h2")?.innerText.startsWith("S2 "));
  assert.match(await page.innerText("#tr-detail"), /4\+2/);
  await page.click("#tr-go-ch");
  await page.waitForSelector("[data-widget=fs-publish]");
  for (const [step,content] of [["S1",/CHECK/],["S2",/主机共享内存/],["S8",/3,478,464/],["S9",/CP=1/]]) {
    await page.goto(base+"#lab:tracer@"+step);
    await page.waitForFunction(step=>document.querySelector("#tr-detail h2")?.innerText.split(" ")[0]===step,step);
    assert.match(await page.innerText("#tr-detail"),content);
  }
  assert.deepEqual(errors,[]);
  await page.close();
}

(async()=>{
  const browser = await chromium.launch({channel:"chrome",headless:true});
  try {
    await verify(browser,1440,"dark");
    await verify(browser,390,"light");
  } finally { await browser.close(); }
})().catch(err=>{console.error(err);process.exitCode=1;});
