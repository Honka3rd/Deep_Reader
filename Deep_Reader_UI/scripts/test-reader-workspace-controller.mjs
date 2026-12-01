import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import path from 'node:path';
const require = createRequire(import.meta.url);
const build = process.env.READER_WORKSPACE_BUILD_DIR;
assert.ok(build, 'READER_WORKSPACE_BUILD_DIR must name fresh tsc output');
const { ReaderWorkspaceController } = require(path.join(build, 'features/reader-workspace/controller.js'));
const { readerPath, parserMode } = require(path.join(build, 'features/reader-workspace/model.js'));
const { InteractionGenerationTasks } = require(path.join(build, 'features/reading-interactions/generation-tasks.js'));
// Small schema-compatible backend JSON; document_id is opaque and need not equal a filename.
const layout = (title='A', mode='common') => ({document_id:'opaque-document', title,
  chapters:[{chapter_id:'chapter-1',title:'第一章',sections:[{section_id:'section-1',title:'河流',
    task_units:[{unit_id:'unit-1',title:' 河流 🌊 ',source_section_ids:['section-1'],is_fallback_generated:false}]}]}],
  parse_provenance:{requested_parser_mode:mode,effective_parser_mode:mode,fallback_used:false,source:'fixture'}});
function deferred(){let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b;});return{promise,resolve,reject};}
const tick=()=>Promise.resolve();
function fixture(t, read=name=>layout(name)) {
  const calls=[],events=[];let allowed=true;
  const port={fetchTaskLayout:(...args)=>{calls.push(args);return Promise.resolve(read(...args));}};
  const effects={confirmNavigation:()=>{events.push(['guard']);return allowed;},
    resetPresentation:name=>events.push(['reset',name]),navigate:(...args)=>events.push(['navigate',...args]),
    notifyError:message=>events.push(['error',message]),recordRecent:name=>events.push(['recent',name]),
    managedOpened:()=>events.push(['library-close'])};
  const c=new ReaderWorkspaceController(port,effects);c.attach();t.after(()=>c.detach());
  return {c,port,calls,events,effects,setAllowed:value=>{allowed=value;},state:()=>c.getSnapshot()};
}

test('ordinary open reads once and publishes full layout/identity/parser; names are encoded only once',async t=>{
  const expected=layout('中文書','llm_enhanced'),before=structuredClone(expected);
  const f=fixture(t,()=>expected),name='來源/中文%20書.txt';
  await f.c.open(` ${name} `,{navigate:true});
  assert.deepEqual(f.state(),{docName:name,layout:expected,layoutUsable:true,status:'success',error:''});
  assert.equal(parserMode(f.state()),'llm_enhanced');assert.deepEqual(f.c.scope,{docName:name,layout:expected});
  assert.equal(f.calls.length,1);assert.equal(f.calls[0][0],name);assert.ok(f.calls[0][1].signal instanceof AbortSignal);
  assert.deepEqual(f.events,[['guard'],['reset',name],['navigate','/documents/%E4%BE%86%E6%BA%90%2F%E4%B8%AD%E6%96%87%2520%E6%9B%B8.txt',false],['recent',name]]);
  assert.deepEqual(expected,before);assert.equal(readerPath(''),'/' );
  // Optional backend identity remains optional, not a newly invented filename constraint.
  await f.c.open('minimal.txt',{validatedLayout:{chapters:[]}});assert.equal(f.state().status,'success');assert.equal(f.calls.length,1);
});

test('Library validated layout adopts without a second fetch; superseded validation receives abort and cannot publish',async t=>{
  const f=fixture(t),old=deferred(),verified=layout('Library'),validations=[];
  const a=f.c.openManaged('A.txt',(name,signal)=>{validations.push([name,signal]);return old.promise;});
  await f.c.openManaged('B.txt',async(name,signal)=>{validations.push([name,signal]);return verified;});
  assert.equal(validations[0][1].aborted,true);old.resolve(layout('obsolete'));assert.equal(await a,false);
  assert.deepEqual(validations.map(x=>x[0]),['A.txt','B.txt']);assert.equal(f.calls.length,0);
  assert.deepEqual(f.state().layout,verified);assert.equal(f.state().docName,'B.txt');
  assert.deepEqual(f.events.filter(x=>x[0]!=='guard'),[['reset','B.txt'],['library-close'],['navigate','/documents/B.txt',false],['recent','B.txt']]);
  const d=deferred(),g=fixture(t,()=>d.promise),loading=g.c.open('A.txt');await tick();
  assert.equal(await g.c.openManaged('B.txt',async()=>null),false);
  assert.equal(g.state().docName,'A.txt');assert.equal(g.state().status,'error');
  assert.equal(g.state().error,'Document layout is not ready. Select the document again.');
  d.resolve(layout('cancelled'));await loading;assert.equal(g.state().layout,null);
  assert.equal(g.calls.length,1);assert.deepEqual(g.events.filter(x=>x[0]==='recent'),[]);
});

test('empty targets and rejected draft navigation do not read/reset/clear, including same document and root',async t=>{
  const f=fixture(t);await f.c.open('A.txt');const state=f.state(),calls=f.calls.length;f.events.length=0;
  assert.equal(await f.c.open('  '),false);assert.deepEqual(f.events,[]);
  f.setAllowed(false);
  assert.equal(await f.c.open('A.txt'),false);assert.equal(await f.c.open('B.txt',{navigate:true}),false);
  assert.equal(await f.c.openManaged('B.txt',()=>assert.fail('guard precedes Library validation')),false);
  assert.equal(f.c.clear(),false);assert.strictEqual(f.state(),state);assert.equal(f.calls.length,calls);
  assert.deepEqual(f.events,[['guard'],['guard'],['guard'],['guard']]);
});

test('selection route echo is deduplicated; rejected external route restores once without prompting a second time',async t=>{
  const d=deferred(),f=fixture(t,()=>d.promise);const opening=f.c.open('A.txt',{navigate:true});
  await f.c.syncRoute('A.txt');await tick();assert.equal(f.calls.length,1);d.resolve(layout());await opening;
  f.setAllowed(false);f.events.length=0;
  await f.c.syncRoute('B.txt');await f.c.syncRoute('A.txt');
  assert.deepEqual(f.events,[['guard'],['navigate','/documents/A.txt',true]]);assert.equal(f.calls.length,1);
  f.events.length=0;await f.c.syncRoute('');await f.c.syncRoute('A.txt');
  assert.deepEqual(f.events,[['guard'],['navigate','/documents/A.txt',true]]);assert.equal(f.state().docName,'A.txt');
});

test('A to B to A fences old success/error/finally and keeps the newest request busy',async t=>{
  const ds=[deferred(),deferred(),deferred()],f=fixture(t,()=>ds[f.calls.length-1].promise);
  const a=f.c.open('A.txt');await tick();const b=f.c.open('B.txt');await tick();const again=f.c.open('A.txt');await tick();
  ds[0].resolve(layout('old A'));ds[1].reject(new Error('old B failure'));await Promise.all([a,b]);
  assert.equal(f.state().status,'loading');assert.equal(f.state().layout,null);assert.equal(f.state().docName,'A.txt');
  assert.deepEqual(f.events.filter(x=>['error','recent'].includes(x[0])),[]);
  assert.ok(f.calls.slice(0,2).every(x=>x[1].signal.aborted));
  ds[2].resolve(layout('new A'));await again;assert.equal(f.state().layout.title,'new A');
  assert.deepEqual(f.events.filter(x=>x[0]==='recent'),[['recent','A.txt']]);
});

test('same-document newer refresh wins; cancelled transport and source-reload callbacks cannot publish stale layouts',async t=>{
  const f=fixture(t);await f.c.open('A.txt');const old=deferred(),current=deferred();let i=0;
  f.port.fetchTaskLayout=()=>[old,current][i++].promise;
  const first=f.c.refresh('A.txt','reload').then(()=>assert.fail('old refresh accepted'),e=>assert.match(e.message,/stale transport/));
  const second=f.c.refresh('A.txt','reload');old.reject(new Error('stale transport'));await first;
  // A raw stale transport error is propagated only to its old caller, never notified or published.
  assert.equal(f.state().status,'loading');current.resolve(layout('new'));await second;
  const pending=deferred(),abort=new AbortController();f.port.fetchTaskLayout=()=>pending.promise;
  const cancelled=f.c.refresh('A.txt','titles',abort.signal).then(()=>assert.fail('aborted adoption'),e=>assert.match(e.message,/Document changed/));
  abort.abort();pending.resolve(layout('cancelled'));await cancelled;assert.equal(f.state().layout.title,'new');
  assert.deepEqual(f.events.filter(x=>x[0]==='error'),[]);
});

test('root clear and detach prevent late resurrection; StrictMode cleanup resumes only the current read',async t=>{
  for(const action of ['clear','detach']){
    const d=deferred(),f=fixture(t,()=>d.promise),opening=f.c.open('A.txt');await tick();f.c[action]();
    const state=f.state();d.resolve(layout('late'));assert.equal(await opening,false);assert.strictEqual(f.state(),state);
    assert.equal(f.calls[0][1].signal.aborted,true);assert.deepEqual(f.events.filter(x=>x[0]==='recent'),[]);
  }
  const f=fixture(t),first=f.c.syncRoute('A.txt');f.c.detach();f.c.attach();const second=f.c.syncRoute('A.txt');
  await Promise.all([first,second]);assert.equal(f.calls.length,1);assert.equal(f.state().status,'success');
});

test('failed ordinary read has explicit error and retry stays read-only; latest callbacks receive completion',async t=>{
  const f=fixture(t,()=>{throw new Error('layout unavailable');});
  assert.equal(await f.c.open('A.txt'),false);assert.equal(f.state().status,'error');assert.equal(f.state().error,'layout unavailable');
  assert.deepEqual(f.events.filter(x=>x[0]==='error'),[['error','layout unavailable']]);
  const d=deferred();f.port.fetchTaskLayout=()=>d.promise;const retry=f.c.open('A.txt'),events=[];const state=f.state();
  f.c.updateEffects({...f.effects,recordRecent:name=>events.push(['new-recent',name])});assert.strictEqual(f.state(),state);
  d.resolve(layout('retried'));await retry;assert.deepEqual(events,[['new-recent','A.txt']]);assert.equal(f.state().error,'');
});

test('authorized preparation uses a generation lease; failure retains old layout only before replacement',async t=>{
  const f=fixture(t);await f.c.open('A.txt');const initial=f.state().layout;
  const untouched=f.c.beginRepair('A.txt');f.c.failRepair(untouched,false);assert.strictEqual(f.state().layout,initial);assert.equal(f.state().status,'success');
  const lease=f.c.beginRepair('A.txt');f.c.markReplacement(lease);assert.equal(f.c.scope,null);assert.equal(f.state().status,'loading');
  assert.equal(f.c.adoptPrepared(lease,layout('repaired')),true);assert.equal(f.state().layout.title,'repaired');
  const stale=f.c.invalidateSourceLayout('A.txt');await f.c.open('B.txt');assert.equal(f.c.adoptPrepared(stale,layout('late repaired A')),false);
  f.c.failRepair(stale,true);assert.equal(f.state().docName,'B.txt');assert.equal(f.state().status,'success');
  const applied=f.c.beginRepair('B.txt');f.c.failRepair(applied,true);assert.equal(f.state().layout,null);assert.equal(f.state().status,'error');
});

test('ordinary switching retains App-owned pending/unknown generation; explicit source invalidation stays book-scoped',async t=>{
  const tasks=new InteractionGenerationTasks(),a=deferred(),b=deferred();t.after(()=>tasks.dispose());let signalA,signalB;
  const pa=tasks.start('A.txt','summary',signal=>{signalA=signal;return a.promise;});
  const pb=tasks.start('B.txt','summary',signal=>{signalB=signal;return b.promise;});
  const f=fixture(t);await f.c.open('A.txt');await f.c.open('B.txt');await f.c.open('A.txt');
  assert.strictEqual(tasks.find('A.txt','summary',false),pa);assert.strictEqual(tasks.find('B.txt','summary',false),pb);
  assert.equal(tasks.sourceEpoch('A.txt'),0);assert.equal(signalA.aborted,false);assert.equal(signalB.aborted,false);
  a.reject(new Error('unknown generation'));await assert.rejects(pa,/unknown/);
  await f.c.open('B.txt');await f.c.open('A.txt');assert.strictEqual(tasks.find('A.txt','summary',false),pa);
  tasks.invalidateSources('A.txt');f.c.invalidateSourceLayout('A.txt');assert.equal(tasks.sourceEpoch('A.txt'),1);
  assert.equal(signalA.aborted,true);assert.equal(signalB.aborted,false);assert.equal(tasks.sourceEpoch('B.txt'),0);
  b.resolve('retained');await pb;
});

test('title/source callbacks share owner fencing; in-progress body refresh is aborted before a new document is adopted',async t=>{
  const f=fixture(t);await f.c.open('A.txt');const read=deferred(),body=deferred();let bodySignal;
  f.port.fetchTaskLayout=()=>read.promise;
  const refresh=f.c.refresh('A.txt','content',undefined,async(next,signal)=>{assert.equal(next.title,'source change');bodySignal=signal;await body.promise;});
  const rejected=assert.rejects(refresh,/Document changed/);read.resolve(layout('source change'));await tick();await tick();
  await f.c.open('B.txt',{validatedLayout:layout('B')});assert.equal(bodySignal.aborted,true);body.resolve();await rejected;
  assert.equal(f.state().layout.title,'B');assert.equal(f.state().status,'success');
  const old=deferred();f.port.fetchTaskLayout=()=>old.promise;const title=f.c.refresh('B.txt','titles');const titleRejected=assert.rejects(title,/Document changed/);
  await f.c.open('B.txt',{validatedLayout:layout('new B')});old.resolve(layout('obsolete title'));await titleRejected;
  assert.equal(f.state().layout.title,'new B');
});

test('anchor errors preserve accepted layout and report once; obsolete anchor results cannot authorize TOC navigation',async t=>{
  const f=fixture(t);await f.c.open('A.txt');const original=f.state().layout;
  const failure=new Error('evidence unavailable');f.port.fetchTaskLayout=async(name,options)=>{
    assert.equal(name,'A.txt');assert.equal(options.includeAnchorPageEvidence,true);throw failure;};
  await assert.rejects(f.c.refresh('A.txt','anchors'),/evidence unavailable/);
  assert.equal(f.state().status,'success');assert.strictEqual(f.state().layout,original);
  assert.deepEqual(f.events.filter(x=>x[0]==='error'),[['error','evidence unavailable']]);
  const d=deferred();f.port.fetchTaskLayout=()=>d.promise;const pending=f.c.refresh('A.txt','anchors');const rejection=assert.rejects(pending,/Document changed/);
  f.c.clear();d.resolve(layout('late anchors'));await rejection;assert.equal(f.state().docName,'');
});
