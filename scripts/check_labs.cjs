// Run against docs/index.html (offline) or a local/served root URL.
const {chromium}=require("playwright-core");
const assert=require("node:assert/strict");
const {readFileSync}=require("node:fs");
const {join}=require("node:path");
const {pathToFileURL}=require("node:url");
const root=join(__dirname,"..");
const base=process.argv[2]||pathToFileURL(join(root,"docs/index.html")).href;
const read=name=>readFileSync(join(root,"scripts/examples",name),"utf8");
const upload=(name,data)=>({name,mimeType:"application/json",buffer:Buffer.from(JSON.stringify(data))});
async function verify(browser,width,theme){
  const page=await browser.newPage({viewport:{width,height:940},hasTouch:width<500,acceptDownloads:true});
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  page.setDefaultTimeout(8000);
  await page.addInitScript(t=>localStorage.setItem("dsv41_theme",t),theme);
  const lab=page.locator("#lab-view");
  const $=s=>lab.locator(s);
  const click=s=>$(s).first().click();
  const select=(s,v)=>$(s).first().selectOption(String(v));
  const fill=async(s,v)=>{await $(s).first().fill(String(v));await $(s).first().blur();};
  const text=s=>$(s).first().innerText();
  const param=k=>'.lx-body [data-param="'+k+'"]';
  const field=k=>'[data-field="'+k+'"]';
  const goto=async (id,query="")=>{
    await page.goto(base+"#lab:"+id+query);
    await $('[data-page="'+id+'"] h1').waitFor();
  };
  const audit=async label=>{
    const out=await lab.evaluate(el=>{
      const problems=[];
      for(const x of [document.querySelector("#main-pane"),el,...el.querySelectorAll(".lx-shared,.lx-body,.lx-card,.lx-editor,.lx-ribbon,.ops,.lx-three,.lx-trace-grid,.lab-card,.lx-fields,.pr-deltas,.lx-topology,.widget-card")])
        if(x.clientWidth&&x.scrollWidth>x.clientWidth+2)problems.push([x.className,x.scrollWidth,x.clientWidth]);
      const bad=el.innerText.match(/.{0,24}(NaN|undefined|加载失败|组件渲染异常|未知交互|Infinity).{0,24}/);
      if(bad)problems.push(bad[0]);
      return problems;
    });
    assert.deepEqual(out,[],label+" "+width+" "+JSON.stringify(out));
  };
  const exported=async button=>{
    const event=page.waitForEvent("download");
    await click(button);
    return JSON.parse(readFileSync(await (await event).path(),"utf8"));
  };
  await goto("layers");
  assert.equal(await page.locator(".nav-lab-btn").count(),8);
  assert.equal(await $(".rail .col").count(),43);
  const broken=await lab.evaluate(el=>{
    const errors=[];
    for(const style of ["path","range"]){
      el.querySelector('[data-lens="'+style+'"]').click();
      el.querySelectorAll(".col").forEach(button=>{
        button.click();
        const svg=el.querySelector(".drawing svg"),b=svg.getBoundingClientRect();
        if(!b.width||/NaN|undefined/.test(svg.outerHTML))errors.push(button.dataset.pick);
        for(const t of svg.querySelectorAll("text")){
          const r=t.getBoundingClientRect();
          if(r.left<b.left-1||r.right>b.right+1||r.top<b.top-1||r.bottom>b.bottom+1)errors.push([button.dataset.pick,t.textContent]);
        }
      });
    }
    return errors;
  });
  assert.deepEqual(broken,[]);
  await click('[data-info=detail]');
  assert.match(await text(".extra"),/共享专家\s*1 个/);
  await click('[data-phase=prefill]');await click('[data-layer-jump="20"]');
  assert.match(await text(".lx-layer-exec"),/140, 4, 5120/);
  await click('[data-layer-jump="24"]');await page.reload();
  assert.equal(await $("#dsv41-flow select").inputValue(),"24");
  assert.equal(await $('[data-lens="range"]').getAttribute("aria-pressed"),"true");
  await audit("43 layers");
  await goto("kvcalc");
  await click(".lx-body details summary");await click(param("fp4"));
  assert.match(await text(".mem-result"),/189\.75 MiB/);
  await click('[data-kv-example=d]');
  await fill(param("ctx"),4096);await fill(param("b"),1);
  assert.match(await text(".mem-result"),/3.48 MiB/);
  await click('[data-kv-example=p]');
  assert.match(await text(".mem-result"),/23\.60? GiB/);
  await click(".lx-toggle");await fill('.lx-editor [data-param=ctx]',131072);
  await select('.lx-editor [data-param=ep]',64);await click("[data-apply]");
  assert.match(await text(".mem-result"),/整除/);
  await click('[data-kv-example=d]');
  await click(".lx-body details summary");await fill(param("shortPct"),50);
  assert.match(await text(".mem-result"),/2,048 条短请求/);
  await click("[data-save]");await click("[data-compare]");
  const record=await exported(".lx-compare [data-export-lab]");
  assert.equal(record[0].settings.shortPct,50);
  await $("[data-import-lab]").setInputFiles(upload("saved.json",record));
  await click("[data-dismiss]");await click('[data-kv-example=d]');
  await click("[data-compare]");await click("[data-load]");
  assert.equal(await $(param("shortPct")).inputValue(),"50");
  await audit("capacity and snapshots");

  await goto("roofline");
  await select(field("rf-hw"),"ascend");
  assert.equal(await $(field("roof-batch")).inputValue(),"32");
  assert.equal(await $(field("roof-device")).inputValue(),"865,4");
  await click('[data-example="stream"]');
  assert.match(await text("[data-analysis]"),/TTFT/);
  const report=await exported("[data-report]");
  assert.equal(report.results[0].goodTokens,5);
  await fill('[data-run="1"]',read("stream.jsonl")+read("stream.jsonl"));
  assert.match(await text("[data-analysis]"),/重复/);
  await click('[data-example="decode"]');
  const row={...JSON.parse(read("decode.jsonl")),context_length:131072,model_name:"demo",ep_size:64};
  await fill('[data-run="0"]',JSON.stringify(row));
  await fill('[data-run="1"]',JSON.stringify({...row,decode_avg_sps:row.decode_avg_sps*2}));
  assert.match(await text("[data-analysis]"),/2×/);
  await click("[data-use-point]");
  assert.match(page.url(),/observedMs=/);
  await fill('[data-run="0"]',JSON.stringify({...row,ep_size:8,dp_size:8,non_cached_tokens:4096,decode_avg_sps:100}));
  assert.match(await text("[data-analysis]"),/ep_size/);
  await click('[data-use-point="0"]');
  assert.match(await text(".lx-toggle"),/DP8 .*EP8/);
  assert.equal(await $(field("rf-hit")).inputValue(),"96.875");
  await click("[data-hop=whatif]");
  assert.equal(await $(param("measure")).inputValue(),"0");
  await fill(param("compareMs"),20);
  assert.match(await text(".wi-time"),/待复测/);
  assert.match(await text(".wi-time"),/EP8 的 10 ms/);
  await goto("roofline");
  const pref={model_name:"demo",ep_size:4,cp:1,context_length:131072,prefill_batch_size:8192,
    prefill_window_steps:2,prefill_window_tokens:16384,prefill_window_seconds:.2,non_cached_tokens:4096};
  await fill('[data-run="0"]',JSON.stringify(pref));
  await fill('[data-run="1"]',JSON.stringify({...pref,non_cached_tokens:8192,prefill_window_seconds:.1}));
  assert.match(await text("[data-analysis]"),/non_cached_tokens/);
  assert.doesNotMatch(await text("[data-analysis]"),/2×/);
  await click('[data-example="decode"]');
  await fill('[data-run="0"]',JSON.stringify({...row,mtp_varlen:true}));
  assert.match(await text("[data-analysis]"),/mtp_varlen=false/);
  assert(await $("[data-report]").isDisabled());
  await click("[data-clear]");
  await audit("benchmark");

  await goto("envptx");
  await click(".ops-lab-config summary");
  await fill('[data-ops=config]',"DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=1");
  assert.match(await text(".ops-check-result"),/262144/);
  await fill('[data-ops=config]',"DEEPINFER_XGRAMMAR_TIMEOUT=10");
  assert.match(await text(".ops-check-result"),/未核验/);
  await click(".lx-diff summary");
  assert.match(await text(".lx-result"),/OVERRIDE_NUM_EXTRA_EXPERTS/);
  await click("[data-workbench=ptx]");
  for (const [id,re] of [["dp4a",/1101/],["prmt",/44332211/],["bank",/32 个不同/],["tmem",/覆盖不了/],["tma",/初始化/],["warp",/WG/]]){
    await click('[data-instruction="'+id+'"]');
    assert.match(await text(".pt-out"),re,id);
    if(id==="prmt"){await select('[data-code="0"]',12);assert.match(await text(".pt-out"),/443322FF/);}
    if(id==="bank"){await click('[data-stride="0"]');assert.match(await text(".pt-out"),/广播/);}
    if(id==="tma"){await click('[data-tma="3"]');assert.match(await text(".pt-out"),/可交接/);}
    await audit(id);
  }
  await goto("tracer","@S5?scene=window&phase=prefill&layer=0");
  assert.match(await text("#tr-detail"),/8,320/);
  await click("[data-hop=kvcalc]");
  assert.match(await text(".mem-result"),/新增 8,192 行，恢复窗口重放 128 行，编码器执行 8,320 行/);
  assert.match(await text(".mem-result"),/3,211.5/);
  assert.match(await text(".mem-result"),/3,547.5/);
  await goto("layers","?scene=window&phase=prefill&layer=0");
  assert.match(await text(".lx-layer-exec"),/8,320, 4, 5120/);
  await goto("tracer");
  for(const [scene,step] of Object.entries({cold:1,hit:1,window:2,shard:2,reject:9,slow:14,cancel:1,resume:9})){
    await select("#tr-scene",scene);
    assert((await text("#tr-detail h2")).startsWith("S"+step+" "));
    if(scene==="shard")assert.match(await text("#tr-detail"),/版本不符/);
    if(scene==="cancel"){await click("#tr-next");await click("#tr-next");assert(await $("#tr-next").isDisabled());assert.match(await text("#tr-detail"),/已归还/);}
    if(scene==="resume"){await click('[data-st="5"]');await page.reload();assert.match(await text("#tr-detail h2"),/恢复/);}
    await audit(scene);
  }
  await click('[data-hop=parity]');
  assert.match(await text(".pr-row h2"),/位置 4/);
  assert.match(await text(".pr-status"),/首个异常在位置 4/);
  await goto("whatif");
  await click('[data-sw="fp4_kv"]');assert.match(await text("#wi-kpis"),/1,490 B/);
  assert.match(await text("#wi-kpis"),/189\.75 MiB/);
  await click('[data-sw="wide_ep"]');assert.match(await text(".wi-focus"),/EP8 · ENP8/);
  const hbm=()=>$(".wi-focus strong").last().innerText().then(v=>parseFloat(v));
  const a=await hbm();await click('[data-sw=engram_dram]');assert(Math.abs(await hbm()-a-22.89)<.02);
  assert.match(await text(".wi-time"),/待复测/);
  await fill(param("measure"),10);await fill(param("compareMs"),12);
  assert.match(await text(".wi-time"),/0.833×/);
  await click('[data-hop=kvcalc]');
  assert.equal(await $(param("ep")).inputValue(),"8");
  await page.goBack();await $("#wi-kpis").waitFor();assert.match(await text("#wi-kpis"),/1,490 B/);
  await click("#wi-reset");assert.match(await text("#wi-kpis"),/890 B/);
  await audit("what-if");

  await goto("pipeline");
  assert.equal(await $(".pp-band").count(),4);
  assert.equal(await $(".pp-route button").count(),16);
  await click("[data-pp-next]");assert.equal(await $("[data-pp-clock]").inputValue(),"4");
  await fill(param("link"),1.5);assert.match(await text(".lx-validation"),/整数/);
  await fill(param("link"),2);
  await fill(param("micro"),7);assert.match(await text(".lx-validation"),/最少 8/);
  await fill(param("micro"),10);await select(param("pp"),8);
  assert.equal(await $(".pp-band").count(),8);
  await click(param("ckpt"));await select("[data-follow=mb]",4);
  await click(".pp-route button");await page.reload();
  assert.equal(await $("[data-follow=mb]").inputValue(),"4");
  await audit("DualPipeV");
  await goto("parity");
  assert.match(await text(".pr-status"),/首个异常在位置 4/);
  await click("[data-next-bad]");assert.match(await text(".pr-row h2"),/位置 6/);
  for(const mode of ["token","state","offset","route"]){
    await click('[data-fault="'+mode+'"]');
    assert.match(await text(".pr-status"),/不可比较/);
    assert(await $("[data-metrics]").isDisabled());
  }
  await click("[data-fault=clean]");assert.match(await text(".pr-status"),/通过/);
  const custom=JSON.parse(read("trajectory.json"));
  await $("[data-capture]").setInputFiles(upload("trajectory.json",custom));
  await page.waitForFunction(()=>document.querySelector(".pr-status")?.innerText.includes("导入记录"));
  const metrics=await exported("[data-metrics]");
  assert.equal(metrics.first,4);
  assert.equal(metrics.exceeded,2);
  assert(!page.url().includes("demo-A4"));
  await audit("trajectory");
  await page.close();
  assert.deepEqual(errors,[]);
  console.log(width,theme,"all eight routes, linked state, exports, views and fault cases OK");
}

(async()=>{
  const b=await chromium.launch({channel:"chrome",headless:true});
  try{for(const w of [1440,390,320])await verify(b,w,w===390?"light":"dark");}
  finally{await b.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
