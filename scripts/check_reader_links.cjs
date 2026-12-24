// Run with playwright-core and Chrome. Pass a reader root URL for the published version.
const assert = require("node:assert/strict");
const {join} = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright-core");

const base = new URL(process.argv[2] || pathToFileURL(join(__dirname, "../docs/index.html")));
base.hash = "";
const chapter = (id, section) => "#ch:" + encodeURIComponent(id) + (section ? "@" + section : "");

async function atChapter(page, id, section) {
  await page.waitForFunction(({id, section}) =>
    document.querySelector(".nav-ch-item.active")?.dataset.cid === id &&
    document.querySelector("#chapter-view:not(.hidden) article h1") &&
    (!section || document.getElementById(section)?.classList.contains("sec-flash")),
    {id, section});
}

async function copyLink(page, button, expected) {
  const before = page.url();
  await page.evaluate(() => { window.copiedLink = null; });
  await button.click();
  await page.waitForFunction(() => window.copiedLink !== null);
  assert.equal(await page.evaluate(() => window.copiedLink), base.href + expected);
  assert.equal(page.url(), before, "copying a link must not navigate");
}

function collect(links, from, hrefs) {
  const counts = new Map();
  for (const href of hrefs) {
    const url = new URL(href);
    if (url.protocol !== base.protocol || url.origin !== base.origin) continue;
    assert.equal(url.pathname, base.pathname, from + " invalid reader path " + href);
    assert.match(url.hash, /^#(?:ch|lab):/, from + " " + href);
    links.push({from, hash:url.hash});
    counts.set(url.hash, (counts.get(url.hash) || 0) + 1);
  }
  return counts;
}

// Check DOM destinations against the source links, including duplicates and collapsed tables.
// Merely verifying anchor.click() misses .md paths that fail on middle-click or long-press.
async function inspectChapter(page, id, anchors, links) {
  const result = await page.evaluate(id => {
    const data = window.DEEPSEEK_BOOK_DATA.chapters.find(c => c.id === id);
    const targets = [...data.markdown.matchAll(/\]\(\.\/([^()/]+)\.md\)/g)].map(m => m[1]);
    const article = document.getElementById("markdown-body");
    return {
      targets,
      ids: [...article.querySelectorAll("[id]")].map(e => e.id),
      hrefs: [...article.querySelectorAll("a[href]")].map(a => a.href),
      navigation: [...document.querySelectorAll(".topbar a[href], .section-strip a[href], #nav-tree a[href], #chapter-pager a[href], #right-rail a[href]")]
        .map(a => a.href)
    };
  }, id);
  anchors.set(id, new Set(result.ids));
  const actual = collect(links, id, result.hrefs);
  collect(links, id, result.navigation);
  for (const target of result.targets) {
    const hash = chapter(target);
    assert.ok(actual.get(hash) > 0, id + " missing or changed destination " + hash);
    actual.set(hash, actual.get(hash)-1);
  }
  return result.targets.length;
}

async function inspectAll(context) {
  const index = await context.newPage();
  await index.goto(base.href + chapter("17_源码索引与参考资料"));
  const {chapters,labs} = await index.evaluate(() => ({
    chapters: window.DEEPSEEK_BOOK_DATA.chapters.map(c => c.id),
    labs: window.Labs.keys
  }));
  assert.equal(chapters.length, 40);
  assert.equal(labs.length, 8);
  const ids = Object.fromEntries(chapters.map(id => [id.split("_")[0], id]));
  const anchors = new Map(), links = [];
  // Live Pages: reuse the second tab after verifying a true browser middle-click.
  // Offline: exercise cold navigation and independent tab state for every chapter.
  const cold = base.protocol === "file:";
  let child, total = 0, opened = 0;
  for (const id of chapters) {
    const hash = chapter(id);
    const source = index.locator('article a[href="' + hash + '"]').last();
    assert.ok(await source.count(), "missing chapter link from 17 to " + id);
    const targetURL = await source.evaluate(a => a.href);
    assert.equal(targetURL, base.href + hash);
    if (!child || cold) {
      [child] = await Promise.all([
        context.waitForEvent("page"),
        source.click({button:"middle"})
      ]);
      opened++;
    } else {
      await child.goto(targetURL);
    }
    await atChapter(child, id);
    assert.equal(new URL(child.url()).hash, hash);
    assert.equal(new URL(index.url()).hash, chapter(ids["17"]));
    total += await inspectChapter(child, id, anchors, links);
    await copyLink(child, child.locator("#btn-copy-chapter"), hash);
    const title = child.locator("article h2[id]").first();
    const section = await title.getAttribute("id");
    await title.hover();
    await copyLink(child, title.locator(".heading-anchor"), chapter(id, section));
    const outgoing = child.locator('article a[href^="#ch:"]:not([href*="@"]):not([href="' + hash + '"]):visible').first();
    const next = await outgoing.getAttribute("href");
    await outgoing.click();
    await atChapter(child, decodeURIComponent(next.slice(4)));
    assert.equal(new URL(child.url()).hash, next);
    if (cold) await child.close();
  }

  if (!cold) await child.close();
  for (const lab of labs) {
    await index.goto(base.href + "#lab:" + lab);
    await index.waitForSelector('#lab-view [data-page="' + lab + '"] h1');
    const hrefs = await index.locator("#lab-view a[href]").evaluateAll(as => as.map(a => a.href));
    collect(links, lab, hrefs);
  }
  for (const {from, hash} of links) {
    if (hash.startsWith("#lab:")) {
      const [name,step] = hash.slice(5).split("?")[0].split("@");
      assert.ok(labs.includes(name), from + " " + hash);
      if (step) assert.ok(name === "tracer" && /^S([1-9]|1[0-6])$/.test(step), from + " " + hash);
    } else {
      assert.ok(hash.startsWith("#ch:"), from + " " + hash);
      const [id,sec] = decodeURIComponent(hash.slice(4)).split("@");
      assert.ok(anchors.has(id), from + " " + hash);
      if (sec) assert.ok(anchors.get(id).has(sec), from + " missing anchor " + hash);
    }
  }
  console.log("New tabs opened", opened, "·", chapters.length, "chapter routes, article clicks and copy pairs OK ·",
    total, "Markdown references ·", links.length, "internal links including labs");
  await index.close();
  return ids;
}

async function deepLinks(context, ids) {
  const page = await context.newPage();
  await page.setViewportSize({width:390, height:844});
  await page.goto(base.href + chapter(ids["01"]));
  await page.locator('article a[href^="#ch:16B_"][href$="@sec-0"]').click();
  await atChapter(page, ids["16B"], "sec-0");
  assert.match(await page.innerText("#sec-0"), /128K/);
  await page.goBack();
  await atChapter(page, ids["01"]);
  await page.goForward();
  await atChapter(page, ids["16B"], "sec-0");
  await page.reload();
  await atChapter(page, ids["16B"], "sec-0");
  await page.goto(base.href + chapter(ids["00"]));
  await page.locator('article a[href$="@road-7"]').click();
  await atChapter(page, ids["附录"], "road-7");
  assert.match(await page.innerText("#road-7"), /训练与后训练/);

  for (const [source,old,dest,sec] of [
    ["16",21,"16B","sec-0"],["16",34,"16B","sec-13"],["16",14,"16","evo-14"],["04",4,"04B","sec-12"],["05",2,"05B","sec-0"],["15",32,"附录B","sec-0"],
    ["18",11,"18C","sec-3"],["19",20,"19B","sec-6"],["附录",25,"附录E","sec-1"]
  ]) {
    await page.goto(base.href + chapter(ids[source], "sec-"+old));
    await atChapter(page, ids[dest], sec);
  }
  for (const [term,dest,sec] of [
    ["两个 75%","05","model-16"],["第 801 块的回包","12B","sec-25"],
    ["同一条回答也有不同年龄","19D","sec-17"],
    ["DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS","附录C","env-DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS"]
  ]) {
    await page.click("#btn-search-open");
    await page.fill("#search-input", term);
    await page.locator(".search-hit-title").filter({hasText:term}).first().click();
    await atChapter(page, ids[dest], sec);
    assert.equal(await page.locator("article .sec-flash").count(), 1);
    assert.equal(new URL(page.url()).hash, chapter(ids[dest], sec));
    await page.reload();
    await atChapter(page, ids[dest], sec);
  }
  console.log("mobile cross-chapter sections, history, legacy bookmarks, search and reload OK");
}

(async()=>{
  const browser = await chromium.launch({channel:"chrome",headless:true});
  try {
    const context = await browser.newContext({viewport:{width:1440,height:930}});
    const errors = [];
    context.setDefaultTimeout(18000);
    context.setDefaultNavigationTimeout(65000);
    context.on("page", page=>page.on("pageerror", error=>errors.push(error.message)));
    // Inspect the exact copy payload without touching the user's system clipboard.
    await context.addInitScript(() => {
      Object.defineProperty(navigator,"clipboard",{value:{writeText: async text=>{window.copiedLink=text;}}});
    });
    const ids = await inspectAll(context);
    await deepLinks(context, ids);
    assert.deepEqual(errors,[]);
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
