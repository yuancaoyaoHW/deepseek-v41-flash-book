// Shared, deterministic calculations for the offline reader. All capacities use bytes internally.
window.LabModel = (() => {
  "use strict";
  const data=window.DEEPSEEK_BOOK_DATA, cfg=data.config;
  const MiB=2**20, GiB=2**30, align=(n,a)=>Math.ceil(n/a)*a;
  const gcd=(a,b)=>b?gcd(b,a%b):a;
  const lcm=(a,b)=>a/gcd(a,b)*b;
  const sum=xs=>xs.reduce((a,b)=>a+b,0);
  const num=(v,d=2)=>v.toLocaleString("en-US",{maximumFractionDigits:d});
  const bytes=v=>{
    const u=["B","KiB","MiB","GiB","TiB","PiB"];
    let i=0;
    while(Math.abs(v)>=1024 && i<u.length-1){v/=1024;i++;}
    return num(v,2)+" "+u[i];
  };
  const sizes=[1,2,4,8,16,32,64];
  const devices={sm100:"SM100",ascend:"950DT"};
  const defaults={
    hw:"sm100", hbm:167.64, precision:"fp8", ctx:131072, b:64, dp:64, cp:1, ep:64, enp:64, domain:64,
    shortCtx:8192, shortPct:0, hit:93.75, share:0, skew:0, keep:140, rollback:0, nextn:3, acceptance:75, inv:false, variable:false,
    fp4:true, reuse:true, host:true, swa:true, ced:true, redundant:64, graph:3, comm:2, temp:6, reserve:5,
    stateRatio:1.2, stateCopies:2, ec:"4+2", quota:14.4, water:90, nodes:1, storageRate:40, ttl:72,
    rate:1, density:100, hostBudget:1024, cardsPerNode:8, mm:0,
    phase:"decode",layer:34,lens:"path", info:"", scene:"hit", trace:9, accepted:1,
    planFloor:200, planIO:256, planRate:51200, planUtil:80, planBatch:0, planCeiling:0, extra:0,
    ptx:"dp4a", ptMode:"env", nib:13, stride:32, selector:12816, tile:128, tma:0, thread:37, factor:2, cluster:2,
    pp:4, micro:10, mb:0, rank:0, link:2, ckpt:false, overlap:true, act:16, tick:0,
    atol:0.005, token:3, age:1, fault:"baseline", observedMs:0, measure:0, compareMs:0, readBW:8
  };
  const choices={hw:Object.keys(devices),precision:["fp8","bf16"],dp:sizes,cp:[1,2,4,8],ep:sizes,enp:sizes,
    domain:sizes,ec:["4+2","10+2"],stateCopies:[1,2],cardsPerNode:[1,2,4,8,16],
    phase:["prefill","decode","draft"],lens:["path","range"],info:["","detail","budget"],
    scene:["hit","cold","window","shard","reject","slow","cancel","resume"],
    ptMode:["env","ptx"],ptx:["dp4a","prmt","bank","tmem","tma","warp"],tile:[32,64,128,256,512],cluster:[1,2,4,8],
    pp:[2,4,8],fault:["baseline","clean","route","state","token","offset"],
    planBatch:[0,...data.pareto.sm100.decode.map(x=>x[0])],planCeiling:[0,50,100,250,400,600,1200]};
  const ranges={
    shortCtx:[1,1048576],shortPct:[0,100],ctx:[1,1048576], b:[1,4096],hbm:[1,4096],hit:[0,100],share:[0,100],skew:[0,100],keep:[0,1048576],
    rollback:[0,1024],nextn:[0,cfg.dspark_block_size],acceptance:[0,100],redundant:[0,4096],graph:[0,4096],
    comm:[0,4096],temp:[0,4096],reserve:[0,4096],stateRatio:[1,5],quota:[.01,10000],water:[1,100],
    nodes:[1,10000],storageRate:[.01,100000],ttl:[1,720],rate:[0,1000000],density:[0,100],hostBudget:[1,65536],
    mm:[0,1024],layer:[0,data.layers.length-1],trace:[1,16],accepted:[0,cfg.dspark_block_size],
    planFloor:[0,10000],planIO:[.001,1000000],planRate:[1,1000000000],planUtil:[1,100],extra:[0,24],
    nib:[0,15],stride:[0,128],selector:[0,65535],tma:[0,5],thread:[0,511],factor:[-8,8],
    micro:[4,32],mb:[0,31],rank:[0,7],link:[0,12],act:[1,512],tick:[0,99999],
    atol:[0,1000],token:[0,9999999],age:[0,10000],observedMs:[0,100000],measure:[0,100000],compareMs:[0,100000],readBW:[.01,1000]};
  const whole=new Set("ctx shortCtx b keep rollback nextn redundant nodes ttl layer trace accepted nib stride selector tma thread micro mb rank link tick token age".split(" "));
  const valid=(k,v)=>{
    if (!Object.hasOwn(defaults,k)) return false;
    if (choices[k]) return choices[k].includes(v);
    if (typeof defaults[k]==="boolean") return typeof v==="boolean";
    return Number.isFinite(v)&&v>=ranges[k][0]&&v<=ranges[k][1]&&(!whole.has(k)||Number.isInteger(v));
  };
  function normalize(input) {
    const s={...defaults};
    for(const [k,v] of Object.entries(input)) if(valid(k,v))s[k]=v;
    if(s.hw==="ascend")s.host=false;
    if(s.scene==="cold")s.hit=0;
    if(!s.nextn)s.variable=false;
    s.accepted=Math.min(s.accepted,s.nextn);
    s.micro=Math.max(2*s.pp,s.micro);
    s.mb=Math.min(s.micro-1,s.mb);
    s.rank=Math.min(s.rank,s.pp-1);
    return s;
  }
  // A DP replica serves b independent sequences. CP partitions work; this conservative
  // budget does not assume CP partitions resident pages. Common full pages count once per replica.
  function prefixWork(s){
    const full=s.scene==="cold"?0:Math.floor(s.ctx*s.hit/100/128);
    const fresh=s.ctx-128*full;
    const replay=s.scene==="window"&&full?128:0;
    return {hitPages:full,fresh,replay,work:fresh+replay};
  }
  function historicalKV(index){
    return [
      ["V1 · BF16",389120],["V3 · BF16",70272],["V3.2 · 估算",47336],
      ["V4-Pro",30/4*(528+index)+31/128*528],
      ["V4-Flash",21/4*(528+index)+20/128*528]
    ];
  }
  function budget(s,b=s.b) {
    const errors=[], notes=[], group=s.dp*s.cp, world=Math.max(group,s.enp);
    if(group%s.ep || world%group || world%s.enp) errors.push("并行组不满足整除关系，检查 DP × CP、EP 与 ENP。");
    if(s.ced && s.keep<cfg.sliding_window+s.rollback) errors.push("截断保留长度不足，应至少为 "+(cfg.sliding_window+s.rollback)+"。");
    if(s.cp>1) notes.push("CP 按完整请求驻留估上界，实际每卡页数须从页表核实。");
    if(s.inv&&s.variable) notes.push("批不变性不关闭变长验证。确定性回归还要固定种子、关闭变长。");
    const slots=s.reuse?2.5:40, record=s.fp4?288:528, bpt=slots*(record+68);
    // cache_engine.finalize requires a block stride compatible with both main KV and the index.
    const pageAlignment=lcm(128,record);
    const page=align(128*bpt,pageAlignment), pageCount=Math.ceil(s.ctx/128);
    const shortLength=Math.min(s.shortCtx,s.ctx);
    const shortPages=Math.ceil(shortLength/128);
    const sharedPages=Math.min(Math.floor(s.ctx*s.share/100/128),s.shortPct?Math.floor(shortLength/128):pageCount);
    if(s.shortPct&&s.shortCtx>s.ctx)notes.push("短请求长度已按上下文上限截断。");
    const shortN=n=>Math.floor(s.shortPct*n/100);
    const netFor=n=>((n-shortN(n))*s.ctx+shortN(n)*shortLength)*bpt;
    const ranks=world/s.cp, requests=b*ranks, extra=ranks>1?Math.min(requests-b,Math.ceil(b*s.skew/100)):0;
    // Transfer extra sequences to the busiest replica, keeping the group request count fixed.
    const busiest=b+extra, others=requests-busiest;
    const least=ranks>1?Math.floor(others/(ranks-1)):busiest;
    const above=ranks===1?0:others%(ranks-1);
    const pages=count=>count?sharedPages+(pageCount-sharedPages)*count-(pageCount-shortPages)*shortN(count):0;
    const aggregate=fn=>fn(busiest)+above*fn(least+1)+(ranks-1-above)*fn(least);
    const net=s.ctx*bpt, unique=aggregate(pages),groupNet=aggregate(netFor),shortCount=aggregate(shortN);
    const rollback=Math.max(s.rollback,s.nextn?3*cfg.dspark_block_size+1:1);
    const ring=cfg.sliding_window+rollback;
    const slotBytes=align((cfg.num_hidden_layers+cfg.num_nextn_predict_layers)*align(ring*528,32)+
      3*(rollback+1)*2*cfg.head_dim*4,lcm(32,528));
    const physical=align(cfg.n_routed_experts+s.redundant,s.ep);
    const routed=268.95*GiB*physical/cfg.n_routed_experts/s.ep;
    const rows=sum(cfg.engram_num_embeddings.map(r=>align(r,256)/s.enp));
    const weight=rows*cfg.engram_head_dim, scale=weight/32;
    const deviceTable=(s.host?0:weight)+scale*(s.hw==="ascend"?1:Math.max(1,s.enp/s.domain));
    const fixed=routed+deviceTable+(15+s.graph+s.comm+s.temp+s.reserve)*GiB;
    const state=count=>(Math.floor(count*s.stateRatio)+1)*slotBytes*s.stateCopies;
    const resident=count=>fixed+pages(count)*page+state(count);
    const total=resident(busiest),average=fixed+unique*page/ranks+state(busiest);
    // Uniform allocation of state slots at the busiest planned concurrency across all ranks.
    const leastBytes=fixed+pages(least)*page+state(busiest);
    const parts=[
      ["路由专家",routed],["共享与非路由",15*GiB],["Engram 设备",deviceTable],["Global KV",pages(busiest)*page],
      ["状态池",state(busiest)],["图池",s.graph*GiB],["通信",s.comm*GiB],["工作区",s.temp*GiB],["安全余量",s.reserve*GiB]
    ];
    const peak=n=>n+(ranks>1?Math.min(n*(ranks-1),Math.ceil(n*s.skew/100)):0);
    let lo=0,hi=1;
    while(resident(peak(hi))<=s.hbm*GiB)hi*=2;
    while(lo+1<hi){ const mid=Math.floor((lo+hi)/2); if(resident(peak(mid))<=s.hbm*GiB)lo=mid;else hi=mid; }
    const hostRanks=Math.min(world,s.cardsPerNode), hostTable=(s.host?weight:0)*hostRanks;
    const hostWindow=s.swa?1415040:0;
    const hostUse=hostTable+hostRanks*(s.mm*GiB+busiest*hostWindow);
    const ec=s.ec==="4+2"?1.5:1.2, swaDisk=s.swa?0:40*528*s.ctx;
    const persisted=net+swaDisk, {hitPages,fresh,replay,work}=prefixWork(s);
    const shortHit=s.scene==="cold"?0:Math.floor(shortLength*s.hit/100/128), mix=shortCount/requests;
    const write=(1-mix)*((pageCount-hitPages)*128*bpt+swaDisk)+mix*((shortPages-shortHit)*128*bpt+(s.swa?0:40*528*shortLength));
    const read=((1-mix)*hitPages+mix*shortHit)*128*bpt;
    const logical=write*s.rate*s.ttl*3600*s.density/100, storage=logical*ec, available=s.nodes*614.6e12*s.water/100;
    const storageNodes=Math.ceil(storage/(614.6e12*s.water/100));
    const readNodes=Math.ceil(read*s.rate/(s.storageRate*1e9));
    const space=total/(s.hbm*GiB), limits=[["设备显存",space],["节点主机",hostUse/(s.hostBudget*GiB)],["SSD 水位",storage/available],["读带宽",read*s.rate/(s.nodes*s.storageRate*1e9)]];
    return {errors,notes,world,ranks,requests,busiest,least,record,slots,bpt,pageAlignment,page,pageCount,allocated:pageCount*page,net,sharedPages,unique,groupNet,shortCount,shortLength,
      ring,slotBytes,physical,weight,scale,deviceTable,hostRanks,hostTable,hostWindow,hostUse,parts,fixed,total,
      average,leastBytes,usedPages:pages(busiest),peakSeq:lo,ec,persisted,logical,storage,available,storageNodes,readNodes,
      read,write,limits,hitPages,fresh,replay,work,decoder:s.ced?Math.min(work,s.keep):work,queries:b*(1+s.nextn),
      tau:1+s.nextn*s.acceptance/100};
  }

  function point(s) {
    const rows=data.pareto[s.hw].decode;
    const row=rows.find(r=>r[0]===s.b);
    const reasons=[];
    if(!row)reasons.push("并发不在图上");
    if(s.ctx!==131072||s.nextn!==3||s.acceptance!==75||s.variable)reasons.push("长度或验证假设不同");
    if(s.ep!==64||s.dp!==64||s.cp!==1||s.domain<64)reasons.push("并行或通信域不同");
    if(!s.fp4||!s.reuse||!s.ced||!s.swa||s.inv||s.precision!=="fp8"||s.host!==(s.hw==="sm100")||
      s.enp!==64||s.keep!==140||s.shortPct||s.share||s.skew||s.rollback||align(cfg.n_routed_experts+s.redundant,s.ep)!==448)
      reasons.push("模型或运行设置有变");
    return {row,reasons};
  }
  const ratio=(a,b)=>b?num(a/b,3)+"×":"—";
  const percentile=(a,p)=>a.length?a.slice().sort((x,y)=>x-y)[Math.ceil(a.length*p/100)-1]:null;
  const pct=(a,p)=>percentile(a,p)===null?"—":num(percentile(a,p));
  const ensure=(ok,message)=>{if(!ok)throw Error(message);};
  const esc=s=>String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
  return {data,cfg,MiB,GiB,align,sum,num,bytes,sizes,devices,defaults,choices,ranges,whole,valid,normalize,budget,prefixWork,historicalKV,point,ratio,percentile,pct,ensure,esc};
})();
