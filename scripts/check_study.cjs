// Offline by default. Pass the published reader root to check the deployed build.
const assert = require("node:assert/strict");
const {join} = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright-core");

const base = new URL(process.argv[2] || pathToFileURL(join(__dirname, "../docs/index.html")));
base.hash = "";
const url = (id, anchor) => base.href + "#ch:" + encodeURIComponent(id) + (anchor ? "@" + anchor : "");
const values = card => card.locator(".w-kpi-row strong").allTextContents();

async function at(page, id, anchor) {
  await page.waitForFunction(({id, anchor}) =>
    document.querySelector(".nav-ch-item.active")?.dataset.cid === id &&
    document.querySelector("#chapter-view:not(.hidden) article h1") &&
    (!anchor || document.getElementById(anchor)?.classList.contains("sec-flash")), {id, anchor});
}
async function visit(page, id) {
  await page.goto(url(id));
  await at(page, id);
}

async function decoder(page, ids) {
  await visit(page, ids["10B"]);
  const walk = page.locator('[data-widget="decoder-walk"]');
  for (const phase of ["decode","prefill"]) {
    const pre = phase === "prefill";
    await walk.locator("[data-dw=phase]").selectOption(phase);
    for (const ep of ["cross","fused"]) {
      await walk.locator("[data-dw=ep]").selectOption(ep);
      for (const layer of [20,24,25]) {
        await walk.locator(`[data-dw-layer="${layer}"]`).click();
        assert.deepEqual(await values(walk), [
          pre ? "140" : "256", layer === 20 ? (pre ? "8,192" : "256") : "0",
          {20:"131,072",24:"16,384",25:"0"}[layer]
        ]);
        const sources = await walk.locator(".dw-source").innerText();
        assert.deepEqual(sources.match(/L\d+/g), ["L20",layer === 20 ? "L20" : "L24","L"+layer]);
        const events = await walk.evaluate(root => Array.from(root.querySelectorAll("[data-dw-step]"), btn => {
          btn.click();
          return [root.querySelector(".dw-event").textContent,
            root.querySelector(".dw-event .ext-link").href,
            root.querySelector('.dw-event a[href^="#lab:"]').hash,
            root.querySelector(".dw-footer span").textContent];
        }));
        assert.equal(events.length, 8);
        for (const [i,[text,link,lab,step]] of events.entries()) {
          assert.doesNotMatch(text, /undefined|NaN/);
          assert.match(link, /\/DeepInfer\/blob\/cdd32f0c[0-9a-f]{32}\/.*\.py#L\d+-L\d+$/);
          assert.equal(lab, `#lab:layers?phase=${phase}&layer=${layer}`);
          assert.equal(step, (i+1)+" / 8");
        }
        assert.match(events[1][0], layer === 25 ? /32,768/ : /36,864/);
        assert.match(events[6][0], ep === "cross" ? /Dispatch/ : /Mega-MoE/);
        assert.equal(await walk.locator("[data-dw-next]").isDisabled(), true);
      }
    }
  }
  await walk.locator("[data-dw-prev]").click();
  assert.match(await walk.locator(".dw-footer span").innerText(), /^7/);
  const slot = page.locator('[data-widget="decoder-slot"]');
  assert.deepEqual(await values(slot), ["69","453","4,549"]);
  await slot.locator("[data-slot=size]").selectOption("64");
  assert.deepEqual(await values(slot), ["69","197","4,549"]);
  await slot.locator("[data-slot=index]").fill("-1");
  assert.deepEqual(await values(slot), ["-1","-1","-1"]);
  await slot.locator("[data-slot=index]").fill("16");
  assert.deepEqual(await values(slot), []);
  await slot.locator('[data-slot-id="0"]').click();
  assert.deepEqual(await values(slot), ["16","208","4,496"]);
  await slot.locator("[data-slot=page]").fill("0");
  assert.deepEqual(await values(slot), ["16","16","4,496"]);
  await walk.locator('a[href^="#lab:layers"]').click();
  const back = page.locator('#lab-view a[href^="#ch:10B_"]').first();
  await back.click();
  await at(page, ids["10B"]);
  await page.goto(base.href+"#lab:tracer@S14");
  await page.locator('#lab-view a[href^="#ch:10B_"]').first().click();
  await at(page, ids["10B"]);
  console.log("10B · 96 layer checkpoints, slot mapping, invalid index and two lab links OK");
}

async function waitCases(page, ids) {
  await visit(page, ids["16B"]);
  const card = page.locator('[data-widget="engine-wait"]');
  for (const run of [0,1]) {
    await card.locator(`[data-wait="${run}"]`).click();
    assert.equal(await card.locator(".wait-track strong").last().innerText(),"35 ms");
    await card.locator("[data-saved=io]").fill("2");
    assert.deepEqual(await values(card), ["2 ms","0 ms",run ? "0 ms" : "2 ms"]);
    if (run) {
      await card.locator("[data-saved=slot]").fill("19");
      assert.equal((await values(card))[2],"18 ms");
    }
  }
  console.log("16B · identical TTFT, different effects of earlier I/O and scheduling OK");
}

async function bookmarks(page, ids) {
  // Old introduction, past models, per-engine cases, migration and bibliography.
  const series = (n,end) => Array.from({length:end-n+1},(_,i)=>n+i);
  const model = n => [ids["16"],"evo-"+n];
  const engine = n => [ids["16B"],"sec-"+n];
  const targets = [
    ...series(0,3).map(model), engine(1),model(4),...series(6,16).map(model),
    ...series(18,21).map(model), engine(0),engine(0), ...series(2,24).map(engine),
    model(22),...series(26,29).map(engine),...[24,24,25,26,26,27].map(model)
  ];
  assert.equal(targets.length,57);
  for (const [i,[id,anchor]] of targets.entries()) {
    await page.goto(url(ids["16"],"sec-"+i));
    await at(page,id,anchor);
    assert.equal(await page.locator("#"+anchor).getAttribute("data-section-title") !== null,true);
  }
  console.log("16 · 57 legacy links to model and engine sections OK");
}

async function finder(page, ids) {
  await visit(page, ids["17"]);
  const ui = page.locator(".catalog");
  const result = ui.locator(".ref-results section").first();
  const search = ui.locator("input");
  const panel = key => ui.locator(`[data-panel="${key}"]`).click();
  const reset = () => ui.locator("[data-reset]").click();
  const count = async n => assert.match(await ui.locator(".pf-caption").innerText(),new RegExp("找到 "+n+" "));
  const onScreen = async target => {
    const rect = await target.boundingBox();
    const pane = await page.locator("#main-pane").boundingBox();
    assert.equal(await page.evaluate(()=>window.scrollY),0,"reader toolbar moved");
    assert.ok(rect.y>=pane.y-1 && rect.y<pane.y+pane.height, "target outside reading pane");
  };
  const locate = async selector => {
    await result.locator(".ref-locate").click();
    const row = page.locator(selector+" tbody tr:focus");
    await row.waitFor();
    await onScreen(row);
  };
  const option = (key,value) => ui.locator(`select[data-ref="${key}"]`).selectOption(value);
  await count(481);
  await ui.locator("[data-after]").click();
  await onScreen(ui.locator(".pf-caption"));
  assert.match(await ui.locator(".dw-footer span").innerText(),/^2 /);
  await ui.locator("[data-before]").click();
  await search.fill("L25");
  assert.match(await result.locator("b").first().textContent(),/\/attn\.py$/);
  await option("repo","DeepInfer");
  await option("chapter","10B");
  await option("group",{index:2});
  await search.fill("attn.py _compute_kv_ca_index");
  await count(1);
  assert.match(await result.locator("b a").getAttribute("href"),/attn\.py#L558-L622$/);
  await locate("details[open].ref-folder");
  await result.locator("summary").click();
  const refs=result.locator("li a:first-child");
  await refs.nth(1).waitFor({state:"visible"});
  assert.ok((await refs.allTextContents()).every(t=>t.startsWith("10B ·")));
  await refs.first().click();
  await at(page,ids["10B"],"sec-15");
  await page.goBack();
  await at(page,ids["17"]);
  assert.equal(await search.inputValue(),"attn.py _compute_kv_ca_index");
  await reset();
  await option("chapter","16B");
  await search.fill("replay");
  for(const repo of ["vllm","sglang","TensorRT-LLM"]){
    await option("repo",repo);
    assert.ok(await result.isVisible(),repo);
  }
  await reset();
  await search.fill("no-such-asset-in-the-book");
  await count(0);
  await panel("terms");
  await count(82);
  await search.fill("Sinkhorn");
  await locate("details[open][data-collection=term]");
  await panel("numbers");
  await count(48);
  await search.fill("18,003");
  assert.match(await result.innerText(),/18,003/);
  await locate("details[open][data-collection=point]");
  await search.fill("890");
  assert.ok(await result.locator(".katex").first().isVisible());
  await locate("table[data-index=quantity]");
  await panel("versions");
  await count(29);
  await search.fill("1589ebaa");
  assert.match(await result.innerText(),/1214/);
  await result.locator(".ref-locate").click();
  await onScreen(search);
  assert.match(await ui.locator("[data-ref=repo]").inputValue(),/1214/);
  assert.ok(await result.isVisible());
  console.log("17 · combined filters, formula rendering, versions, table focus and chapter return OK");
}

async function resumeSplit(browser, ids) {
  for(const [old,dest,anchor] of [[14,"16","evo-14"],[34,"16B","sec-13"]]){
    const page=await browser.newPage({viewport:{width:390,height:844}});
    await page.addInitScript(({old,id})=>{
      const mark={id,at:Date.now()-10000,section:"sec-"+old,title:"旧版标题",fraction:0.65,
        height:10,dy:0,block:12,within:2,tag:"P"};
      localStorage.setItem("dsv41_reader_v1:pos:"+id,JSON.stringify(mark));
    },{old,id:ids["16"]});
    await page.goto(base.href,{timeout:65000});
    await at(page,ids[dest]);
    await page.waitForFunction(anchor=>{
      const heading=document.getElementById(anchor);
      const top=document.getElementById("main-pane").getBoundingClientRect().top;
      return heading && Math.abs(heading.getBoundingClientRect().top-top-18)<5;
    },anchor,{timeout:5000});
    const mark=await page.evaluate(id=>JSON.parse(localStorage.getItem("dsv41_reader_v1:pos:"+id)),ids[dest]);
    assert.equal(mark.section,anchor);
    assert.ok(mark.fraction>0);
    await page.close();
  }
  console.log("16 · old reading positions restored in the correct chapter OK");
}

async function references(page, ids) {
  let total = 0;
  for (const [key,id] of Object.entries(ids)) {
    await visit(page,id);
    const {n,missing} = await page.evaluate(key=>{
      const book = window.DEEPSEEK_BOOK_DATA;
      const source = book.sources;
      const expected = new Map();
      const label = (url,idx)=>idx+" "+url;
      let n=0;
      for (const [repo,path,refs] of source.files) {
        for (const [ch,i,fragment] of refs) {
          if(ch!==key)continue;
          const url=source.versions[repo].base+"/"+path+(fragment?"#"+fragment:"");
          const id=label(url,i);
          expected.set(id,(expected.get(id)||0)+1);
          n++;
        }
      }
      // Compare the rendered anchors with their owning headings, keeping duplicates.
      let i=-1;
      for (const el of document.querySelectorAll("article [data-section-title], article a[href]")) {
        if(el.matches("h2,h3,h4")) { i++; continue; }
        if(el.closest(".widget-card"))continue;
        const id=label(el.getAttribute("href"),i);
        const left=expected.get(id);
        if(left===1)expected.delete(id);
        if(left>1)expected.set(id,left-1);
      }
      return {n,missing:[...expected.keys()].slice(0,4)};
    },key);
    assert.deepEqual(missing,[],id+" · "+missing.join(" / "));
    total+=n;
  }
  assert.equal(total,await page.evaluate(()=>window.DEEPSEEK_BOOK_DATA.sources.citations));
  console.log("17 ·",total,"pinned references checked against all",Object.keys(ids).length,"rendered chapters");
}

(async()=>{
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try {
    const page=await browser.newPage({viewport:{width:390,height:844},hasTouch:true});
    const errors=[];
    page.on("pageerror",err=>errors.push(err.message));
    page.setDefaultTimeout(10000);
    page.setDefaultNavigationTimeout(65000);
    await page.goto(base.href);
    const ids=await page.evaluate(()=>Object.fromEntries(
      window.DEEPSEEK_BOOK_DATA.chapters.map(c=>[c.id.split("_")[0],c.id])));
    await decoder(page,ids);
    await waitCases(page,ids);
    await finder(page,ids);
    await page.setViewportSize({width:1440,height:940});
    await bookmarks(page,ids);
    await resumeSplit(browser,ids);
    await references(page,ids);
    assert.deepEqual(errors,[]);
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
