// Run after build_site.py. Optional first argument is a reader URL instead of file://.
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright-core");
const root=join(__dirname,"..");
const base=process.argv[2]||pathToFileURL(join(root,"docs/index.html")).href;
const disk=name=>readFileSync(join(root,name),"utf8");

async function download(page,button,filename) {
  const ready=page.waitForEvent("download");
  await button.click();
  const item=await ready;
  assert.equal(item.suggestedFilename(),filename);
  return readFileSync(await item.path(),"utf8");
}

async function verify(browser,width,theme) {
  const page=await browser.newPage({viewport:{width,height:950},acceptDownloads:true});
  const errors=[];
  page.setDefaultTimeout(10000);
  page.on("pageerror",e=>errors.push(e.message));
  await page.addInitScript(t=>localStorage.setItem("dsv41_theme",t),theme);
  await page.goto(base);
  const data=await page.evaluate(()=>window.DEEPSEEK_BOOK_DATA);
  const group=data.chapters.filter(ch=>ch.partId==="appendix");
  assert.deepEqual(group.map(ch=>ch.label.slice(0,3)),[..."ABCDEF"].map(k=>"附录"+k));
  const ids=Object.fromEntries(group.map(c=>[c.label[2],c.id]));
  const url=key=>base+"#ch:"+encodeURIComponent(ids[key]);
  const open=async key=>{
    await page.goto(url(key));
    await page.waitForFunction(k=>document.title.startsWith("附录"+k+" "),key);
  };
  const field=name=>page.locator('article [data-ops="'+name+'"]');
  const widget=name=>page.locator('article [data-widget="ops-'+name+'"]');
  const kpis=name=>widget(name).locator(".w-kpi strong").allTextContents();
  const text=async name=>widget(name).innerText();
  for(const c of group) {
    const letter=c.label[2];
    await open(letter);
    assert.equal(disk("textbook/"+c.filename).trim(),c.markdown.trim());
    assert.equal(await page.locator('article h2,article h3,article h4').count(),c.headings.length);
    assert.equal(await page.locator('article .ops').count(),letter==="D"?2:1);
    const faults=await page.evaluate(()=>{
      const qa=sel=>[...document.querySelectorAll(sel)];
      const out=[];
      for(const el of qa("article,.w-body,.widget-card,.ops,.ops-list,.ops-branch,.ops-paths,.ops-env,.ops-rubric,.ops-gates,.topbar,#main-pane")) {
        if(el.scrollWidth>el.clientWidth+1) out.push("overflow "+el.className);
      }
      for(const a of qa('article a[href^="#ch:"]')){
        const [id,anchor]=decodeURIComponent(a.getAttribute("href").slice(4)).split("@");
        if(!window.DEEPSEEK_BOOK_DATA.chapters.some(c=>c.id===id)) out.push(id);
        if(anchor&&!document.getElementById(anchor)) out.push(anchor);
      }
      const body=document.querySelector("article").cloneNode(true);
      body.querySelectorAll("pre,.katex,.ops").forEach(el=>el.remove());
      const bad=body.textContent.match(/.{0,20}(?:未知交互|组件渲染异常|@@CODE|@@MATH|\]\(https?:|\*\*|\$|\(@).{0,20}/);
      if(bad) out.push(bad[0]);
      if(qa(".katex-err,.katex-error,.mermaid-error,article input:disabled").length) out.push("math/figure/checkbox");
      return out;
    });
    assert.deepEqual(faults,[],letter+" "+faults.join(", "));
    if(letter==="A"){
      const boxes=page.locator("article .ops-tasks input");
      assert.equal(await boxes.count(),60);
      await boxes.first().check();
      await boxes.last().check();
      await page.reload();
      assert.equal(await boxes.first().isChecked(),true);
      assert.match(await text("progress"),/2 \/ 60/);
      await widget("progress").locator("a").last().click();
      await page.waitForSelector("#road-8.sec-flash");
    } else if(letter==="B"){
      assert.match(await text("quality"),/−?1.92.*5.92/);
      await widget("quality").locator('[data-choice="2"]').click();
      assert.match(await text("quality"),/按时 38/);
      const files=widget("quality").locator(".ops-actions button");
      assert.deepEqual(JSON.parse(await download(page,files.first(),"practice.json")),JSON.parse(disk("scripts/examples/practice.json")));
      assert.equal(await download(page,files.last(),"practice.py"),disk("scripts/practice.py"));
    } else if(letter==="C"){
      const result=widget("config").locator(".ops-check-result");
      const rows=page.locator("article [data-env-name]");
      assert.equal(await rows.count(),62);
      assert.deepEqual(await kpis("config"),["128","144","7"]);
      await widget("config").locator("[data-preset='1']").click();
      assert.match(await result.innerText(),/3 项需修正/);
      await widget("config").locator("[data-preset='2']").click();
      await field("seed").check();
      assert.match(await text("config"),/23.60 GiB/);
      assert.match(await text("config"),/三项前提已设置/);
      await field("mode").selectOption("1");
      assert.match(await text("config"),/主图 关 · 采样 关 · 草稿 关/);
      await field("config").fill("DEEPINFER_USE_NEXTN_DECODE=0\nDEEPINFER_DECODE_PERF_CACHE_DIR=demo");
      assert.match(await result.innerText(),/独占/);
      assert.equal((await kpis("config"))[1],"129");
      await field("config").fill("DEEPINFER_USE_NEXTN_DECODE=3\nDEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE=1,1");
      assert.match(await result.innerText(),/温度有 2 项/);
      for(const bad of ["DEEPINFER_BAD=1","DEEPINFER_USE_NEXTN_DECODE=abc","DEEPINFER_ENFORCE_EAGER=bad","DEEPINFER_ENFORCE_EAGER=1\nDEEPINFER_ENFORCE_EAGER=0"]){
        await field("config").fill(bad);
        assert.equal(await result.getAttribute("data-state"),"stop");
      }
      const printed=await rows.evaluateAll(els=>els.map(el=>[el.dataset.envName,el.cells[2].textContent,[...el.cells[3].querySelectorAll("a")].map(a=>a.href)]));
      assert.deepEqual(printed,data.environVars.map(v=>[v.name,v.doc,[v.url,v.usage]]));
      if(width<500) assert(await rows.first().locator('td').first().evaluate(el=>el.offsetWidth>260));
    } else if(letter==="D"){
      assert.equal(await field("symptom").locator("option").count(),12);
      for(const [i,expected] of ["18,000","14,000","16,800"].entries()){
        await widget("drop").locator('[data-choice="'+i+'"]').click();
        assert((await text("drop")).includes(expected));
      }
      await field("symptom").selectOption("10");
      await widget("triage").locator("a").click();
      await page.waitForSelector("#sec-13.sec-flash");
      assert.match(await page.innerText("#sec-13"),/D11/);
    } else if(letter==="E"){
      const answers=page.locator("article details");
      assert.equal(await answers.count(),24);
      await field("question").selectOption("23");
      await widget("questions").locator("a").click();
      await page.waitForSelector("#sec-25.sec-flash");
      await answers.last().locator("summary").click();
      await answers.last().locator("button.ops-rate").click();
      const rubric=widget("questions").locator('input[type=checkbox]');
      for(const el of await rubric.all()) await el.check();
      assert.match(await text("questions"),/Q24 得 4 \/ 4/);
      await page.reload();
      await field("question").selectOption("23");
      assert.match(await text("questions"),/1 \/ 24 道/);
    } else if(letter==="F"){
      const gates=page.locator("article .ops-gate");
      assert.equal(await gates.count(),12);
      await field("release-id").fill("trial-12 vs base-11");
      assert.equal(await page.locator('article .ops-gate option[value="不适用"],article .ops-gate option:text-is("不适用")').count(),3);
      for(const [i,el] of (await gates.all()).entries()){
        await el.locator("select").selectOption(i===10?"不适用":"通过");
        if(i!==10) await el.locator("input").fill("evidence-"+i);
      }
      const verdict=widget("release").locator(".ops-check-result");
      assert.match(await verdict.innerText(),/证据不足/);
      await gates.nth(10).locator("input").fill("无训练共享资源");
      assert.match(await verdict.innerText(),/独立复核/);
      await gates.first().locator("select").selectOption("未通过");
      assert.match(await verdict.innerText(),/停止推进/);
      await open("D");
      await open("F");
      assert.match(await verdict.innerText(),/停止推进/);
      const saved=JSON.parse(await download(page,widget("release").locator("[data-export]"),"release-review.json"));
      assert.equal(saved.gates.length,12);
      assert.equal(saved.id,"trial-12 vs base-11");
      assert.equal(saved.gates[10].status,"不适用");
      await page.reload();
      assert.equal(await field("release-id").inputValue(),"");
    }
    console.log(width,letter,"OK");
  }
  await page.goto(base+"#lab:envptx");
  for(const [q,key] of [["3600","DECODE_PERF_CACHE_TTL_SEC"],["冗余专家","OVERRIDE_NUM_EXTRA_EXPERTS"],["超时","XGRAMMAR_TIMEOUT"]]){
    await page.fill("#ep-q",q);
    assert((await page.innerText("#ep-tbody")).includes("DEEPINFER_"+key));
  }
  await page.click(".ops-lab-config summary");
  await page.click("#lab-view [data-preset='1']");
  assert.match(await page.innerText("#lab-view .ops-check-result"),/3 项需修正/);
  await page.fill("#ep-q","XGRAMMAR_TIMEOUT");
  await page.locator("#ep-tbody a").first().click();
  await page.waitForSelector("#env-DEEPINFER_XGRAMMAR_TIMEOUT.sec-flash");
  await page.click("#btn-search-open");
  await page.fill("#search-input","冗余专家");
  await page.locator('.search-hit-title').filter({hasText:'DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS'}).first().click();
  await page.waitForSelector("#env-DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS.sec-flash");
  await page.reload();
  await page.waitForSelector("#env-DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS.sec-flash");
  // Start from a different page so repeated destinations cannot pass on a stale highlight.
  for(let i=0;i<46;i++){
    await open("B");
    await page.goto(url("A")+"@sec-"+i);
    const letter=i<=16||i===45?"A":i<=23?"C":i<=42?"E":"F";
    await page.waitForFunction(k=>document.title.startsWith("附录"+k+" ")&&document.querySelector("article .sec-flash"),letter);
    if(i>=25&&i<=42) assert((await page.innerText("article .sec-flash")).startsWith("Q"+(i-24)+"."));
  }
  assert.deepEqual(errors,[]);
  await page.close();
  console.log(width,theme,"Lab 4, full search, saved state, exports and 46 old bookmarks OK");
}

(async()=>{
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try {await verify(browser,1440,"dark");await verify(browser,390,"light");}
  finally {await browser.close();}
})().catch(err=>{console.error(err);process.exitCode=1;});
