// Run after python3 scripts/build_site.py. Requires playwright-core and Chrome.
// node scripts/check_part2.cjs [URL]  (defaults to the offline reader)
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright-core");
const root = join(__dirname, "..");
const base = process.argv[2] || pathToFileURL(join(root, "docs", "index.html")).href;

async function verify(browser, width, theme) {
  const page = await browser.newPage({viewport: {width, height: 900}});
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.setDefaultTimeout(10000);
  await page.goto(base + "#ch:06_FlashMLA源码");
  if (await page.locator("html").getAttribute("data-theme") !== theme) {
    await page.click("#btn-theme-toggle");
  }
  const chapters = await page.evaluate(() => window.DEEPSEEK_BOOK_DATA.chapters.filter(c => c.partId === "part2"));
  assert.deepEqual(chapters.map(c => c.id.split("_")[0]), ["06","07","08","09","10","10B"]);
  const read = selector => page.locator(selector).innerText();
  const stats = selector => page.locator(selector + " .w-kpi strong").allTextContents();
  for (const chapter of chapters) {
    const id = chapter.id;
    assert.equal(chapter.markdown.trim(), readFileSync(join(root, "textbook", chapter.filename), "utf8").trim());
    await page.goto(base + "#ch:" + encodeURIComponent(id));
    await page.waitForFunction(id => document.querySelector("#markdown-body h1")?.innerText.includes(id), id.split("_")[0]+" 章");
    await page.waitForFunction(count => document.querySelectorAll(".mermaid-card:has(svg)").length === count, chapter.mermaidCount);
    assert.equal(await page.locator(".mermaid-error,.katex-error").count(), 0);
    assert.doesNotMatch(await read("#markdown-body"), /未知交互微模型|组件渲染异常|@@(?:CODE|MATH)|@jump:/);
    const problems = await page.evaluate(() => {
      const issues = [];
      const body = document.getElementById("markdown-body");
      for (const el of body.querySelectorAll('a[href^="#ch:"][href*="@"]')) {
        const section = el.getAttribute("href").split("@")[1];
        if (!document.getElementById(section)) issues.push("Unresolved section " + section);
      }
      for (const el of document.querySelectorAll(".topbar,.widget-card,.ex-panel,#main-pane")) {
        if (el.scrollWidth > el.clientWidth + 1) issues.push(el.className + " overflows by " + (el.scrollWidth-el.clientWidth));
      }
      return issues;
    });
    assert.deepEqual(problems, [], id + " " + problems);
    switch (id.split("_")[0]) {
      case "06": {
        const selector = '[data-widget="flashmla-softmax"]';
        assert.deepEqual((await stats(selector)).slice(-2), ["5","ln 4"]);
        await page.check("#w6-sink");
        assert.deepEqual((await stats(selector)).slice(-2), ["4","ln 4"]);
        await page.click("#w6-sw");
        assert.match(await read("#w6-stat"), /1-way/);
        await page.click('[data-tab="byte"]');
        await page.click('[data-bi="3"]');
        assert.match(await read("#w6-binfo"), /284\.\.287/);
        break;
      }
      case "07":
        await page.fill("#w7-st", "1");
        assert.match(await read("#w7-note"), /14\.4/);
        await page.fill("#w7-st", "2");
        assert.match(await read("#w7-note"), /8\.8/);
        await page.click('[data-tab="utccp"]');
        await page.click("#w7-tr");
        assert.deepEqual(await page.locator("#w7-mat tr:nth-child(2) td").allTextContents(), ["1","33","65","97"]);
        break;
      case "08":
        assert.deepEqual(await stats("#w8-route-stats"), ["6","5","3 份","16,128 B"]);
        await page.check('input[value="hybrid"]');
        assert.deepEqual(await stats("#w8-route-stats"), ["6","5","2 份","10,752 B"]);
        await page.click('[data-tab="mean"]');
        assert.deepEqual(await stats("#w8-kpi"), ["5.807","4.430","1.667 MiB","1.272 MiB"]);
        assert.match(await read("#w8-traffic"), /23\.71%/);
        for (const topology of await page.locator("#w8-ep option").evaluateAll(els => els.map(el => el.value))) {
          assert.equal(384 % topology.split("x").reduce((a,b) => a*b), 0);
        }
        await page.selectOption("#w8-ep", "1x8");
        assert.deepEqual((await stats("#w8-kpi")).slice(-2), ["0.000 MiB","0.000 MiB"]);
        await page.selectOption("#w8-packet", "comb");
        assert.match(await read("#w8-total"), /10,304/);
        break;
      case "09":
        for (const [n,launches,chunks,tail] of [[512,1,1,512],[1024,1,1,1024],[1032,2,1,1032],
            [4096,2,1,4096],[8192,2,1,8192],[8200,2,2,8],[129280,2,16,6400]]) {
          await page.selectOption("#w9-cols", String(n));
          const values = await stats("#w9-stats");
          assert.deepEqual([parseInt(values[0]),Number(values[2]),Number(values[3])], [launches,chunks,tail]);
          assert.equal((await read("#w9-path")).includes("共享内存"), chunks > 1);
        }
        break;
      case "10":
        for (const [i, threshold] of ["4","4","8","9"].entries()) {
          if (i > 0) await page.click("#w10-next");
          const values = await stats("#w10-stats");
          assert.equal(values[3], threshold);
          if (i === 1) assert.deepEqual(values.slice(1,3), ["9、6、4","7"]);
        }
        assert.match(await read("#w10-note"), /\[1, 8, 13\]/);
        await page.click("#w10-reset");
        assert.equal(await page.isDisabled("#w10-prev"), true);
        assert.match(await read("#w10-why"), /只需初始窗口/);
        await page.selectOption("#w10-rows", "6");
        await page.selectOption("#w10-width", "523776");
        assert.equal((await stats("#w10-config"))[0], "v3");
        await page.selectOption("#w10-width", "524288");
        await page.selectOption("#w10-k", "1024");
        assert.equal((await stats("#w10-config"))[0], "v3_cluster");
        await page.selectOption("#w10-end", "512");
        assert.equal((await stats("#w10-config"))[0], "v3_cluster");
        assert.match(await read("#w10-why"), /短路/);
        await page.selectOption("#w10-rows", "7");
        assert.equal((await stats("#w10-config"))[0], "v3");
        await page.selectOption("#w10-rows", "4");
        await page.selectOption("#w10-k", "2048");
        assert.equal((await stats("#w10-config"))[0], "v3");
        break;
    }
    console.log(theme, width, id, chapter.mermaidCount + " diagrams OK");
  }

  await page.goto(base+"#ch:10_DeepSelect源码");
  await page.click('#markdown-body a[href="#lab:tracer@S12"]');
  for (const [id,expected] of [["S12",/v3 单 CTA/],["S13",/210 KiB/],["S14",/DeepEP Hybrid Dispatch/],["S15",/hc_shifted=True/]]) {
    await page.waitForSelector("#tr-detail h2");
    assert.match(await read("#tr-detail"), expected);
    const related = {S12:"06", S13:"07", S14:"08"}[id];
    if (related) assert.ok((await read("#tr-go-related")).startsWith(related));
    assert.equal(new URL(page.url()).hash, "#lab:tracer@" + id);
    if (id === "S13") {
      await page.reload();
      assert.match(await read("#tr-detail"), expected);
    }
    assert.equal(await page.locator("#main-pane").evaluate(el => el.scrollWidth <= el.clientWidth + 1), true, id);
    await page.click("#tr-next");
  }
  assert.match(await read("#tr-detail h2"), /^S16/);
  await page.click("#tr-go-related");
  assert.match(await read("#markdown-body h1"), /第 09 章/);
  await page.click('#markdown-body a[href="#lab:tracer@S16"]');
  await page.waitForSelector("#tr-detail h2");
  assert.match(await read("#tr-detail h2"), /^S16/);
  await page.click('[data-sc="prefill_128k"]');
  assert.match(await read("#tr-detail h2"), /^S1\b/);
  assert.deepEqual(errors, []);
  await page.close();
}

(async () => {
  const browser = await chromium.launch({channel:"chrome", headless:true});
  try {
    await verify(browser, 1440, "dark");
    await verify(browser, 390, "light");
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
