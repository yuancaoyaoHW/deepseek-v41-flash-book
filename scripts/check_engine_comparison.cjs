// Run after scripts/build_site.py with playwright-core and a local Chrome.
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright-core");

const root = join(__dirname, "..");
const base = process.argv[2] || pathToFileURL(join(root, "docs/index.html")).href;
const old = "16_技术演进与横向比较";
const chapter = "16B_推理引擎横向比较";

async function check(browser, width, theme) {
  const page = await browser.newPage({viewport: {width, height: 900}});
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.setDefaultTimeout(12000);
  await page.addInitScript(t => localStorage.setItem("dsv41_theme", t), theme);
  await page.goto(base + "#ch:" + encodeURIComponent(old) + "@sec-21");
  await page.waitForSelector("#sec-0.sec-flash");
  assert.match(await page.title(),/^16B /);
  await page.goto(base+"#ch:"+encodeURIComponent(chapter)+"@sec-0");
  await page.waitForSelector("#sec-0.sec-flash");
  assert.match(await page.innerText("#sec-0"), /^1\. .*128K/);
  assert.equal(await page.getAttribute("html", "data-theme"), theme);
  const markdown = await page.evaluate(id => window.DEEPSEEK_BOOK_DATA.chapters.find(c=>c.id===id).markdown, chapter);
  assert.equal(markdown.trim(), readFileSync(join(root,"textbook",chapter + ".md"),"utf8").trim());
  assert.equal(await page.locator(".katex-error,.mermaid-error").count(), 0);
  const issues = await page.evaluate(() => {
    const start = document.querySelector("#sec-0");
    const stop=null;
    const bad = [];
    for (let el=start; el && el!==stop; el=el.nextElementSibling) {
      if (el.matches(".widget-card,.table-scroll") && el.scrollWidth > el.clientWidth+1) bad.push(el.className);
      if (/组件渲染异常|未知交互|@@(?:CODE|MATH)|\]\(https?:|\*\*/.test(el.innerText)) bad.push(el.innerText.slice(0,60));
    }
    for (const a of document.querySelectorAll('article a[href^="#ch:16B_"][href*="@"]')) {
      const id = a.getAttribute("href").split("@")[1];
      if (!document.getElementById(id)?.matches("h2")) bad.push(id);
    }
    return bad;
  });
  assert.deepEqual(issues,[]);
  const values = key => page.locator("#w16-"+key+"-out b").allTextContents();
  assert.deepEqual(await values("di"),["122,880","0","8,192"]);
  await page.click("#w16-no-window");
  for (const key of ["di","vl","sg"]) assert.deepEqual(await values(key),["122,752","128","8,320"]);
  assert.deepEqual(await values("trt"),["122,740","140","8,332"]);
  for (const [key, choice, replay, count] of [
    ["vl","1","0","8,192"],["sg","1","128","8,320"],["sg","2","0","8,192"],
    ["trt","1","64","8,256"],["trt","2","0","8,192"],["trt","3","全量计算","131,072"],
  ]) {
    await page.selectOption("#w16-"+key,choice);
    assert.deepEqual((await values(key)).slice(1),[replay,count]);
  }
  await page.click("#w16-start");
  assert.equal((await values("di"))[2],"8,192");
  assert.equal((await values("trt"))[2],"8,332");
  for (const total of [512,1024,2048,4096]) {
    await page.selectOption("#w16-total",String(total));
    for (const running of [0,64,128,256]) {
      await page.selectOption("#w16-running",String(running));
      for (const replay of [0,128]) {
        await page.setChecked("#w16-replay",replay>0);
        const labels = await page.locator("#w16-bands strong").allTextContents();
        const fresh = total - running - replay;
        assert.deepEqual(labels.map(s=>Number(s.replaceAll(",",""))),[total-replay,fresh,0]);
        const info = await page.innerText("#w16-budget-info");
        assert.ok(info.includes(Math.ceil((8192+replay)/(total-running)) + " 轮"), info);
      }
    }
  }
  await page.click("#btn-search-open");
  await page.fill("#search-input","把截图放回来");
  await page.locator(".search-hit-title").filter({hasText:"5. 把截图放回来"}).first().click();
  await page.waitForSelector("#sec-13.sec-flash");
  assert.match(await page.innerText("#sec-13"),/^5\. /);
  await page.reload();
  await page.waitForSelector("#sec-13.sec-flash");
  const y = await page.locator("#sec-13").evaluate(el=>el.getBoundingClientRect().top);
  assert.ok(y>=48 && y<150,String(y));
  assert.deepEqual(errors,[]);
  console.log(width,theme,"16B, cache recovery, 32 budget cases, search and reload OK");
  await page.close();
}
(async () => {
  const browser = await chromium.launch({channel:"chrome",headless:true});
  try {
    await check(browser,1440,"dark");
    await check(browser,390,"light");
  } finally { await browser.close(); }
})().catch(e => {console.error(e); process.exitCode=1;});
