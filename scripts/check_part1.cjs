// Read-only checks against the offline reader, a preview or the published book.
const assert=require("node:assert/strict");
const {chromium}=require("playwright-core");
const {pathToFileURL}=require("node:url");
const {join}=require("node:path");
const {readFileSync}=require("node:fs");
const root=join(__dirname,"..");
const url=process.argv[2]||pathToFileURL(join(root,"docs/index.html")).href;
const legacy=JSON.parse(readFileSync(join(root,"sources/model_bookmarks.json")));
const order=["00","00B","01","02","03","04","04B","05","05B"];
async function check(browser,width){
  const page=await browser.newPage({viewport:{width,height:900},hasTouch:width<500});
  page.setDefaultTimeout(15000);
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  await page.addInitScript(light=>localStorage.setItem("dsv41_theme",light?"light":"dark"),width===390);
  await page.goto(url);
  const book=await page.evaluate(()=>window.DEEPSEEK_BOOK_DATA);
  assert.deepEqual(book.modelBookmarks,legacy);
  assert.deepEqual(book.chapters.slice(0,9).map(c=>c.id.split("_")[0]),order);
  const ids=Object.fromEntries(book.chapters.map(c=>[c.id.split("_")[0],c.id]));
  const go=async (k,s="",target=k)=>{
    await page.goto(url+"#ch:"+encodeURIComponent(ids[k])+s);
    await page.waitForFunction(id=>document.querySelector(".nav-ch-item.active")?.dataset.cid===id,ids[target]);
  };
  const val=q=>page.locator(q).allTextContents();
  const kpis=key=>val('[data-widget="'+key+'"] .w-kpi-row strong');
  const content=key=>page.locator('[data-widget="'+key+'"]').innerText();
  let formulas=0,badges=0;
  for(const key of order){
    await go(key);
    const c=book.chapters.find(c=>c.id===ids[key]);
    assert.equal(c.markdown.trim(),readFileSync(join(root,"textbook",c.filename),"utf8").trim());
    const report=await page.evaluate(()=>{
      const art=document.querySelector("article");
      const counts=Object.keys(window.DEEPSEEK_BOOK_DATA.evidenceRules).map(k=>k+":"+art.querySelectorAll('.ev-badge[data-ev="'+k+'"]').length).join(" ");
      const bad=[...art.querySelectorAll(".katex-err,.katex-error,.mermaid-error")].map(e=>e.outerHTML.slice(0,100));
      for(const e of art.querySelectorAll("code")) if(!e.closest("pre")&&/^(\[[ABCDU]\])+$/.test(e.textContent))bad.push(e.textContent);
      for(const e of art.querySelectorAll(".first-bars,.w-kpi,.w-body,.w-ctrl-inline,.w-head,.tr-cells,.pf-controls"))
        if(e.clientWidth&&e.scrollWidth>e.clientWidth+3)bad.push([e.className,e.innerText.slice(0,39),e.clientWidth,e.scrollWidth]);
      if(/@@MATH|未知交互|组件渲染异常|NaN|undefined/.test(art.innerText))bad.push("render failed");
      if(counts!==document.querySelector("#chapter-evidence").textContent)bad.push(counts);
      return {formulas:art.querySelectorAll(".katex").length,badges:art.querySelectorAll(".ev-badge").length,bad};
    });
    assert.deepEqual(report.bad,[],key+" "+width+" "+JSON.stringify(report.bad));
    formulas+=report.formulas;badges+=report.badges;
    if(key==="00"&&width===1440){
      assert.equal(await page.locator('article a[href*="@road-"]').count(),6);
      await page.click('.ev-chip[data-ev=A]');
      await page.check('#chk-focus-evidence');
      assert(await page.locator("article tr.ev-unmatched").count()>0);
      await page.click('.ev-chip[data-ev=A]');
    }
    if(key==="00B"){
      assert.equal((await kpis("step-paths"))[0],"11.52 ms");
      await page.fill("[data-ms]","3");
      assert.equal((await kpis("step-paths"))[0],"9.52 ms");
      for(const i of [1,2]){
        await page.click('[data-case="'+i+'"]');
        assert.equal((await kpis("step-paths"))[0],"11.52 ms");
      }
      await page.selectOption("[data-shorten]","2");
      assert.equal((await kpis("step-paths"))[0],"9.52 ms");
    }
    if(key==="01"){
      await page.selectOption('[data-stage="hit"]',"window");
      assert.deepEqual(await kpis("model-forward"),["8,320","8,192","140","128"]);
      await page.selectOption('[data-stage="clip"]',"off");
      assert.equal((await kpis("model-forward"))[2],"8,320");
    }
    if(key==="02"){
      assert.deepEqual(await val("[data-toy-indices] strong"),["[0, 4]","[1, 6]","[1, 6]"]);
      await page.uncheck("[data-toy-pin]");
      assert.deepEqual(await val("[data-toy-indices] strong"),["[0, 4]","[1, 4]","[1, 4]"]);
    }
    if(key==="03"){
      const rows=()=>val(".first-bars strong");
      assert.deepEqual(await rows(),["8 行","64 行"]);
      await page.selectOption("[data-drafts]","3");
      assert.deepEqual(await rows(),["32 行","256 行"]);
      await page.selectOption("[data-load-mode]",{index:1});
      await page.check("[data-copies]");
      assert.deepEqual(await rows(),["32 行","32 行"]);
    }
    if(key==="04"){
      const pick=page.locator("#w4-layer");
      assert.equal(await pick.locator("option").count(),2);
      await pick.selectOption({index:1});
      assert.match(await content("engram-lookup"),/14/);
    }
    if(key==="04B"){
      assert.equal((await kpis("mhc-path"))[0],"4.5");
      await page.selectOption('[data-widget="mhc-path"] select',"now");
      assert.equal((await kpis("mhc-path"))[0],"6.5625");
      await page.fill("#w4-it","20");
      assert.match(await content("engram-mhc"),/20/);
    }
    if(key==="05"){
      assert.equal((await kpis("dspark-spec"))[2],"2 个");
      await page.fill("#w5-u","20");
      assert.equal((await kpis("dspark-spec"))[2],"4 个");
    }
    if(key==="05B"){
      const lengths=async()=> (await val("#w5-plan strong"))[1];
      assert.equal(await lengths(),"[4, 2]");
      await page.check("[data-ds-inv]");
      assert.equal(await lengths(),"[4, 2]");
      await page.selectOption("[data-ds-ready]","new");
      assert.equal(await lengths(),"[2, 4]");
      for(const mode of ["fixed","replay"]){
        await page.click('[data-ds-mode="'+mode+'"]');
        assert.equal(await lengths(),"[4, 4]");
      }
      await page.selectOption("[data-ds-width]","0");
      assert.equal(await lengths(),"[1, 1]");
    }
  }
  console.log(width, "overview + seven model chapters", formulas, "formulas",badges,"badges");
  if(width===1440){
    const nav=page.locator('#search-input');
    await page.click("#btn-search-open");await nav.fill("FlashMLA");
    await page.locator(".search-hit-snip").first().filter({hasText:/Hopper SM90 需另查旧版/}).waitFor();
    await page.keyboard.press("Escape");
    let checked=0;
    for(const [k,items] of Object.entries(legacy)){
      for(const [i,ref] of items.entries()){
        const [target,number]=ref.split(":");
        await go(k,"@sec-"+i,target);
        const dest=(legacy[target]?"model-":"sec-")+number;
        await page.locator("#"+dest+".sec-flash").waitFor({state:"attached"});
        checked++;
      }
    }
    console.log(checked,"legacy bookmarks OK");
  }
  assert.deepEqual(errors,[]);
  await page.close();
}
(async()=>{
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try{for(const width of [1440,390,320])await check(browser,width);}
  finally{await browser.close();}
})().catch(err=>{console.error(err);process.exitCode=1;});
