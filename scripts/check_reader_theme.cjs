// Run with Chrome and playwright-core. Pass the published root URL, or run offline.
const assert = require("node:assert/strict");
const {pathToFileURL} = require("node:url");
const {join} = require("node:path");
const {chromium} = require("playwright-core");
const base = process.argv[2] || pathToFileURL(join(__dirname, "../docs/index.html")).href;
const chapter = id => base + "#ch:" + encodeURIComponent(id);
const toggle = "#btn-theme-toggle";

async function verify(browser, width) {
  const mobile = width <= 820;
  const page = await browser.newPage({viewport:{width,height:890},hasTouch:mobile,isMobile:mobile,colorScheme:"dark"});
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  page.setDefaultTimeout(12000);
  page.setDefaultNavigationTimeout(60000);
  const stable = () => page.evaluate(async () => {
    await document.fonts.ready;
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  });
  const expectTheme = async (theme,mode) => {
    await page.waitForFunction(([t,m]) => {
      const root = document.documentElement;
      return root.dataset.theme === t && root.dataset.themeMode === m &&
        document.querySelector('#reader-theme-options [aria-pressed=true]')?.dataset.themeChoice === m &&
        document.querySelector("#hljs-theme")?.sheet;
    },[theme,mode]);
    assert.equal(await page.evaluate(()=>localStorage.getItem("dsv41_theme")),mode);
    await stable();
  };
  const flip = async theme => {
    await page.click(toggle);
    await expectTheme(theme,theme);
  };
  // An explicit preference from the previous reader must beat the system palette.
  await page.addInitScript(() => {
    if (!localStorage.getItem("dsv41_theme")) localStorage.setItem("dsv41_theme","light");
    document.addEventListener("DOMContentLoaded",()=>{
      window.themeAtLoad = document.documentElement.dataset.theme;
    });
  });
  await page.goto(chapter("05_DSpark推测解码"));
  await expectTheme("light","light");
  assert.equal(await page.evaluate(()=>window.themeAtLoad),"light");
  await page.fill("#w5-u","20");
  await page.locator("#w5-u").evaluate(el=>el.scrollIntoView({block:"center",behavior:"instant"}));
  await stable();
  const position = () => page.locator("#main-pane").evaluate(el=>el.scrollTop);
  const before = await position();
  const field = await page.locator("#w5-u").elementHandle();
  assert(before>100);
  await flip("dark");
  assert.equal(await field.evaluate(el=>el.isConnected),true,"chapter was remounted");
  assert.equal(await page.inputValue("#w5-u"),"20");
  assert.ok(Math.abs(await position()-before)<=2,"chapter position moved");
  await page.reload();
  await expectTheme("dark","dark");
  await page.emulateMedia({colorScheme:"light"});
  await expectTheme("dark","dark");

  // The quick button, alternate picker and sidebar all control one setting.
  await page.focus(toggle);
  await page.keyboard.press("ArrowDown");
  await page.waitForSelector("#reader-theme-picker:not([hidden])");
  await page.keyboard.press("Escape");
  await page.waitForSelector("#reader-theme-picker",{state:"hidden"});
  await page.click(toggle,{delay:650});
  await page.waitForSelector("#reader-theme-picker:not([hidden])");
  assert.equal(await page.getAttribute("html","data-theme"),"dark");
  await page.click(toggle);
  await page.waitForSelector("#reader-theme-picker",{state:"hidden"});
  if(mobile)await page.click("#btn-sidebar-toggle");
  await page.click('#reader-theme-options [data-theme-choice=system]');
  await expectTheme("light","system");
  if(mobile)await page.keyboard.press("Escape");
  await page.emulateMedia({colorScheme:"dark"});
  await expectTheme("dark","system");

  await page.goto(chapter("03_MoE与专家路由"));
  const code=page.locator("article .code-card.collapsed").first();
  const expanded=await code.elementHandle();
  await code.locator("[data-toggle-fold]").click();
  const card=page.locator("article .mermaid-card").first();
  await card.locator(".arch-tab").last().click();
  await card.locator("[data-toggle-arch-mmd]").click();
  await card.locator(".mermaid-container svg").waitFor();
  await stable();
  const record=()=>page.evaluate(()=>{
    const el=document.querySelector("article .mermaid-container");
    const svg=el.querySelector("svg");
    return {id:svg.id, ink:getComputedStyle(svg.querySelector("text")).fill,
      highlight:getComputedStyle(document.querySelector("article code .hljs-keyword")).color,
      tab:el.closest(".mermaid-card").querySelector(".arch-tab.active").textContent,
      x:el.scrollLeft, y:document.querySelector("#main-pane").scrollTop};
  });
  await card.locator(".mermaid-container").evaluate(el=>el.scrollLeft=84);
  const dark=await record();
  await page.emulateMedia({colorScheme:"light"});
  await expectTheme("light","system");
  const light=await record();
  assert.equal(light.id,dark.id);
  assert.equal(light.tab,dark.tab);
  assert.equal(light.x,dark.x);
  assert.ok(Math.abs(light.y-dark.y)<=2,"diagram position moved");
  assert.notEqual(light.ink,dark.ink);
  assert.notEqual(light.highlight,dark.highlight);
  assert.ok(await expanded.evaluate(el=>el.isConnected&&!el.classList.contains("collapsed")));

  // The lightbox and the underlying diagram use the same live variables.
  await card.locator("[data-open-arch-lb]").click();
  await page.click("#lb-zoom-in");
  const stage=page.locator("#lightbox-stage");
  const transform=await stage.evaluate(el=>el.style.transform);
  await page.emulateMedia({colorScheme:"dark"});
  await expectTheme("dark","system");
  assert.equal(await stage.evaluate(el=>el.style.transform),transform);
  assert.equal(await stage.locator("svg text").first().evaluate(el=>getComputedStyle(el).fill),dark.ink);
  await page.click("#lb-close");

  await page.goto(chapter("05B_DSpark运行时与调度"));
  await page.selectOption("[data-ds-ready]","new");
  const details=page.locator('[data-widget="dspark-schedule"] details').first();
  await details.locator("summary").click();
  assert.equal(await details.evaluate(el=>el.open),false);
  await flip("light");
  assert.equal(await details.evaluate(el=>el.open),false);
  assert.equal(await page.inputValue("[data-ds-ready]"),"new");
  if (mobile) {
    await page.goto(chapter("15B_基准测试与复现"));
    const table=page.locator("article .rt-shell").filter({has:page.locator("th",{hasText:"EP8 每用户"})});
    const picks=table.locator(".rt-pick select");
    await picks.first().selectOption("3");
    await picks.last().selectOption("4");
    await table.locator('[data-rt-mode="full"]').click();
    const view=table.locator(".rt-viewport");
    const left=await view.evaluate(el=>{el.scrollLeft=el.scrollWidth;return el.scrollLeft;});
    assert(left>0);
    await flip("dark");
    assert.equal(await view.evaluate(el=>el.scrollLeft),left);
    await table.locator('[data-rt-mode="compare"]').click();
    await flip("light");
    assert.deepEqual(await picks.evaluateAll(els=>els.map(el=>el.value)),["3","4"]);
  }
  await page.goto(base+"#lab:roofline");
  const input=page.locator('[data-run="0"]');
  const line='{"id":"local-fixture","start_ms":0,"events":[[80,1]],"end_ms":80,"status":"ok"}';
  await input.fill(line);
  await input.blur();
  const hash=page.url();
  await flip("dark");
  assert.equal(await input.inputValue(),line);
  assert.equal(page.url(),hash);
  assert.deepEqual(errors,[]);
  console.log(width,"theme preference, chapter state, scroll, code, diagrams, lab OK");
  await page.close();
}

async function originals(browser) {
  const page = await browser.newPage();
  page.setDefaultNavigationTimeout(60000);
  const errors = [];
  page.on("pageerror",e=>errors.push(e.message));
  await page.goto(base);
  const ids = await page.evaluate(()=>window.DEEPSEEK_BOOK_DATA.chapters.filter(c=>c.mermaidCount).map(c=>c.id));
  let diagrams = 0, labels = 0;
  for (const id of ids) {
    await page.goto(chapter(id));
    await page.waitForFunction(n=>document.querySelector(".nav-ch-item.active")?.dataset.cid===n,id);
    for (const card of await page.locator("article .mermaid-card").all()) {
      await card.locator("[data-toggle-arch-mmd]").evaluate(el=>el.click());
      const svg=card.locator(".mermaid-container svg");
      await svg.waitFor({state:"attached"});
      const capture=()=>svg.evaluate(el=>({
        id:el.id, viewBox:el.getAttribute("viewBox"),
        text:[...el.querySelectorAll("text")].map(t=>getComputedStyle(t).fill)
      }));
      const before=await capture();
      await page.locator(toggle).evaluate(el=>el.click());
      const after=await capture();
      assert.equal(after.id,before.id,id);
      assert.equal(after.viewBox,before.viewBox,id);
      assert.notDeepEqual(after.text,before.text,id+" text did not change palette");
      diagrams++;
      labels+=after.text.length;
      await card.locator("[data-toggle-arch-mmd]").evaluate(el=>el.click());
    }
  }
  assert.equal(diagrams,await page.evaluate(()=>window.DEEPSEEK_BOOK_DATA.stats.totalMermaid));
  assert.deepEqual(errors,[]);
  console.log(diagrams,"Mermaid diagrams retained geometry,",labels,"text labels inspected");
  await page.close();
}

async function privateWindow(browser) {
  const page = await browser.newPage({colorScheme:"light"});
  page.setDefaultNavigationTimeout(60000);
  await page.addInitScript(()=>{
    Object.defineProperty(window,"localStorage",{get(){throw new DOMException("disabled","SecurityError");}});
  });
  await page.goto(chapter("05_DSpark推测解码"));
  await page.waitForSelector("#w5-u");
  assert.equal(await page.getAttribute("html","data-theme"),"light");
  await page.click(toggle);
  assert.equal(await page.getAttribute("html","data-theme"),"dark");
  await page.close();
  console.log("session-only theme OK");
}

(async()=>{
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try {
    for(const width of [1440,390,320])await verify(browser,width);
    await privateWindow(browser);
    await originals(browser);
  } finally { await browser.close(); }
})().catch(err=>{console.error(err);process.exitCode=1;});
