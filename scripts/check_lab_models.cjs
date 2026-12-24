// Arithmetic and upstream control flow, independent of the browser.
const assert=require("node:assert/strict");
const {execFileSync}=require("node:child_process");
const {resolve}=require("node:path");
global.window={Labs:{mounts:{}}};
require("../docs/data/book_data.js");
for (const name of ["lab-model","lab-benchmark","lab-pipeline","lab-parity","lab-tracer","handbook"])
  require("../docs/"+name+".js");
const m=window.LabModel, {defaults:s,budget,normalize}=m;
const cap=opts=>budget(normalize(opts));
const close=(a,b)=>assert(Math.abs(a-b)<1e-8,"expected "+b+" got "+a);
const baseline=cap({});
assert.equal(baseline.requests,4096);
assert.equal(baseline.pageAlignment,1152);
assert.equal(baseline.page,114048);
assert.equal(baseline.bpt,890);
assert.equal(baseline.slotBytes,3478464);
assert.equal(baseline.usedPages*baseline.page/m.GiB,6.9609375);
assert.equal(cap({b:1}).net/m.MiB,111.25);
assert.equal(cap({fp4:false}).bpt,1490);
const fp8=cap({fp4:false});
assert.equal(fp8.net/m.MiB,186.25);
assert.equal(fp8.pageAlignment,4224);
assert.equal(fp8.page,194304);
assert.equal(fp8.allocated/m.MiB,189.75);
assert.equal(cap({fp4:false,reuse:false}).bpt,23840);
assert.equal(cap({b:1,ctx:4096}).net,3645440);
assert.equal(cap({b:1,ctx:129}).pageCount,2);
assert.equal(cap({dp:8,ep:8,enp:8,hw:"ascend"}).deviceTable.toFixed(0),String((48000800+48002112)*264));
assert.equal(cap({dp:4,ep:8,enp:8}).errors.length,1);
assert.equal(cap({dp:4,cp:2,ep:8,enp:8}).requests,256);
assert.equal(cap({dp:64,b:64,shortPct:50,shortCtx:8192}).shortCount,2048);
assert.equal(cap({dp:64,b:64,shortPct:50,shortCtx:8192}).usedPages,32*(1024+64));
assert.equal(cap({share:100}).usedPages,1024);
assert.equal(cap({skew:50}).busiest,96);
assert.equal(cap({nextn:0}).ring,129);
assert.equal(cap({keep:140,rollback:13}).errors.length,1);
assert.equal(cap({ec:"10+2"}).ec,1.2);
for(let i=0;i<256;i++){
  const ep=(i&64)?64:8;
  const opt={ced:!!(i&1),reuse:!!(i&2),fp4:!!(i&4),swa:!!(i&8),host:!!(i&16),nextn:i&32?3:0,ep,dp:ep,enp:ep,inv:!!(i&128)};
  const r=cap(opt);
  assert.equal(r.bpt,(opt.reuse?2.5:40)*((opt.fp4?288:528)+68));
  assert.equal(r.requests,ep*64);
  assert.equal(r.page%128,0);
  assert.equal(r.page%r.record,0);
  assert.ok(r.page>=128*r.bpt&&r.page-128*r.bpt<r.pageAlignment);
  assert.equal(r.persisted,r.net+(opt.swa?0:40*528*s.ctx));
  assert.equal(r.ring,opt.nextn?144:129);
  assert.equal(r.errors.length,0);
  assert.ok(r.leastBytes<=r.average+1e-4&&r.total+1e-4>=r.average);
  close(r.total/m.GiB,m.sum(r.parts.map(v=>v[1]))/m.GiB);
  assert.ok(cap({...opt,b:r.peakSeq}).total<=s.hbm*m.GiB);
  assert.ok(cap({...opt,b:r.peakSeq+1}).total>s.hbm*m.GiB);
}
assert.equal(cap({hbm:1}).peakSeq,0);
assert.equal(m.data.layers.length,43);
assert.equal(m.sum(m.data.layers.map(l=>l.global_kv_bytes_per_tok)),890);
assert(m.data.layers.slice(40).every(l=>l.shared_experts===1&&l.topk===3&&l.experts===128));
for(const k of Object.keys(s))assert(m.valid(k,s[k]),"invalid default "+k);
const {parse,sweep,serve,different,measurement}=m.benchmark;
const lost=cap({scene:"window"});
assert.deepEqual([lost.fresh,lost.replay,lost.work,lost.decoder],[8192,128,8320,140]);
assert.equal(lost.write,baseline.write);
assert.equal(cap({scene:"cold"}).work,131072);
assert.equal(cap({scene:"cold"}).read,0);
assert.equal(cap({scene:"window",ced:false}).decoder,8320);
assert.equal(m.historicalKV(68).at(-1)[1],3211.5);
assert.equal(m.historicalKV(132).at(-1)[1],3547.5);
assert.equal(m.historicalKV(132).at(-2)[1],5077.875);
const check={mtp_varlen:false,ep_size:8,dp_size:8,context_length:131072,cp:1,nextn:3,decode_num_requests:64,num_extra_experts:32};
const point=measurement(check,{step:10});
assert.deepEqual([point.ep,point.dp,point.observedMs,point.measure,point.redundant],[8,8,10,0,32]);
assert.equal(measurement({...check,dp_size:64},{step:10}),null);
assert.equal(measurement({...check,non_cached_tokens:4096},{step:10}).hit,96.875);
assert.equal(measurement({...check,non_cached_tokens:4096,cached_tokens:4096},{step:10}),null);
assert.equal(measurement({...check,mtp_varlen:true},{step:10}),null);
for (const key of ["cached_tokens","non_cached_tokens","dp_size","profile","device","model_revision","prompt_mode","backend"])
  assert.deepEqual(different(check,{...check,[key]:0}),[key]);
const rows=parse(m.data.labInputs.stream), stream=serve(rows,1000,150,50);
assert.deepEqual([stream.n,stream.success,stream.timeouts,stream.good,stream.goodTokens],[4,3,1,1,5]);
assert.deepEqual(stream.itl,[40,40,70]);
assert.deepEqual(stream.tpot,[20,70]);
assert.throws(()=>serve(rows.concat(rows),1000,150,50));
assert.throws(()=>serve(rows,120,150,50));
const d=parse(m.data.labInputs.decode)[0];
assert.throws(()=>sweep({...d,mtp_varlen:true},75));
close(sweep(d,75).decode,86.5529*3.25*64);
assert.equal(sweep({prefill_window_steps:2,prefill_window_seconds:.1,prefill_window_tokens:200,cp:2},75).prefill,1000);
const {compare,example}=m.parity;
const fault=compare(example("baseline"),.005);
assert.deepEqual(fault.bad.map(row=>row.position),[4,6]);
assert.equal(compare(example("baseline"),.01).bad.length,0);
assert.equal(compare(example("baseline"),.001).bad.length,2);
assert.equal(compare(example("clean"),0).bad.length,0);
for(const key of ["offset","token","route","state"])assert.throws(()=>compare(example(key),1));
const {simulate,schedule}=m.pipeline;
assert.equal(m.valid("link",1.5),false);
const sample=simulate(s);
assert.equal(sample.wires.length,120);
assert.deepEqual(sample.ranks.map(r=>r.map(t=>t.name)),m.data.training.ranks);
assert.throws(()=>schedule(4,7,0));
let cases=0;
for(const pp of [2,4,8])for(const micro of [pp*2,pp*2+1,32])for(const ckpt of [false,true])for(const link of [0,2,12])for(const overlap of [false,true]){
  const t=simulate({...s,pp,micro,ckpt,link,overlap});
  assert.equal(t.spans.length,pp*2*micro);
  assert.equal(t.wires.length,(4*pp-4)*micro);
  assert(t.idle>=0&&t.idle<1);
  t.ranks.forEach((queue,r)=>{
    assert.equal(t.memory(r,t.total),0);
    queue.forEach((item,i)=>assert(item.start>=(queue[i-1]?.end||0)));
  });
  cases++;
}
const env=window.Handbook;
for(const text of ["DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=1","DEEPINFER_MULTIMODAL_POOL_SIZE_GB=0","DEEPINFER_DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL=0"])
  assert(env.inspect(text,"NORMAL",8,8,true,false).invalid.length);
assert.equal(env.inspect("DEEPINFER_MULTIMODAL_POOL_SIZE_GB=0","COMPLETION",8,8,true,false).invalid.length,0);
for(const scene of m.choices.scene){
  const model=m.trace({...s,scene,trace:["reject","slow","resume"].includes(scene)?9:1});
  assert(model.arr.length&&model.arr.every(t=>t.info.length===4&&t.duration>0));
}
console.log("OK · all 256 architecture combinations,",cases,"pipeline variants, byte units, events, config and trajectories");
if(process.argv[2]){
  const py=process.env.PYTHON||"python3.12";
  const code=`
import sys, json
from pathlib import Path
from check_training import schedule
from training_lab import interrupted_trace
from performance import serve, sweep
from compare_trajectory import compare
r=Path(sys.argv[1])
inputs=Path("examples")
def load(name):
 return [json.loads(l) for l in (inputs/name).read_text().splitlines()]
print(json.dumps(dict(schedules=[[p,n,schedule(r,p,n)] for p in (2,4,8) for n in (2*p,2*p+1,2*p+2,32)],
 trajectory=interrupted_trace(), ref=compare(interrupted_trace(),1e-12),
 sweep=sweep(load("decode.jsonl")[0],.75),stream=serve(load("stream.jsonl"),1000,150,50))))
`;
  const ref=JSON.parse(execFileSync(py,["-B","-c",code,resolve(process.argv[2])],{cwd:__dirname,encoding:"utf8"}));
  for(const [p,n,expected] of ref.schedules)assert.deepEqual(simulate({...s,pp:p,micro:n}).ranks.map(r=>r.map(o=>o.name)),expected);
  close(sweep(d,75).decode,ref.sweep.d_tokens_s_device);
  close(stream.goodTokens,ref.stream.good_tokens_s);
  close(m.percentile(stream.itl,95),ref.stream.itl_ms.p95);
  const res=compare(ref.trajectory,1e-12);
  assert.equal(res.bad.length,0);
  for(const [i,k] of ["RM","MF","FC","RC"].entries())close(res.stats[i].max,ref.ref[k].max_abs);
  console.log("OK · 12 pinned DualPipeV schedules and Python reference metrics");
}
