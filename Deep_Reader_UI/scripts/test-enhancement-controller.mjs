import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import path from 'node:path';
const require = createRequire(import.meta.url);
const build = process.env.ENHANCEMENT_BUILD_DIR;
assert.ok(build, 'ENHANCEMENT_BUILD_DIR must point at freshly compiled actual sources');
const { EnhancementController } = require(path.join(build, 'features/structure-enhancement/controller.js'));
const { validConfirmation } = require(path.join(build, 'features/structure-enhancement/model.js'));
const NOW = 1800000000000;
const consent = () => ({ ready: true, execution_available: true, reason: null, structure_version: 3,
  interaction_count: 2, includes_user_notes: true, cleanup_scope: 'all_document_interactions_and_local_drafts',
  cleanup_condition: 'structure_changed_only', confirmation_token: 'consent-A-original', expires_at: NOW / 1000 + 60,
  capacity: { status: 'fits', full_source: true }, ocr_cleanup: { enabled: true, eligibility: 'eligible', reason: null,
    scope: 'ocr_cleanup_reading_overlay_v1', policy_version: 'ocr_cleanup_policy_v1', reading_revision: 2,
    invalidation: 'generated_interactions_only_if_reading_content_changed', preserves_notes_when_structure_unchanged: true } });
const cleanup = () => ({ status: 'no_changes', proposed_count: 0, applied_count: 0, skipped_count: 0,
  reason: null, reading_content_changed: false, reading_revision: 2 });
function result(kind = 'unchanged', phase = 'complete', doc = 'A.txt') {
  return { success: true, doc_name: doc, parser_mode: 'llm_enhanced', change_kind: kind,
    committed: kind !== 'unchanged', interactions_cleared: kind === 'structure_changed',
    reading_layout_required: phase === 'superseded' ? null : phase === 'layout', structure_version: 3,
    retryable: phase === 'layout', retry_stage: phase === 'layout' ? 'layout' : null,
    phase, cleanup: cleanup(), review_required: false, pending_review_count: 0 };
}
const reply = payload => ({ok: true, status: 200, payload});
const stored = value => ({status: 'completed', result: value, reason: null, retryable: false, durability: 'persisted_commit'});
function deferred() { let resolve, reject; const promise = new Promise((a,b) => {resolve=a;reject=b;}); return {promise,resolve,reject}; }
function fixture(t, overrides = {}, callbackOverrides = {}) {
  const calls = [], callbacks = [], data = consent(); let now = NOW;
  const handlers = { enhancementActivity: () => 'idle', preflightEnhancement: () => data,
    enhance: () => reply(result()), enhancementResult: () => stored(result()), ...overrides };
  const service = Object.fromEntries(Object.keys(handlers).map(key => [key, async (...args) => {calls.push({key,args});return handlers[key](...args);} ]));
  const cb = { onClose: () => callbacks.push(['close']), onCommitted: async name => {callbacks.push(['committed',name]);},
    onPrepareLayout: async name => {callbacks.push(['layout',name]);}, onStructureChanged: name => callbacks.push(['clear',name]),
    onTitlesChanged: async name => {callbacks.push(['titles',name]);}, ...callbackOverrides };
  const c = new EnhancementController(service, cb, () => now);
  t.after(() => c.detach());
  return {c,calls,callbacks,data,handlers,cb, setNow:n=>{now=n;},state:()=>c.getSnapshot().state,
    count:key=>calls.filter(x=>x.key===key).length};
}
function command(call, name='A.txt', hint='present', cleanupAllowed=true) {
  assert.deepEqual([call.args[0],call.args[1],call.args[2],call.args[4]], [name,hint,'consent-A-original',cleanupAllowed]);
  assert.ok(call.args[3] instanceof AbortSignal);
}

test('preflight is read-only; readiness/expiry/capacity/cleanup consent reject without submit', async t => {
  const mutations = [d=>{d.ready=false;},d=>{d.execution_available=false;},d=>{d.expires_at=NOW/1000;},
    d=>{d.capacity.full_source=false;},d=>{d.capacity.status='exceeded';},d=>{d.cleanup_scope='wrong';},
    d=>{d.cleanup_condition='always';},d=>{d.ocr_cleanup.policy_version='wrong';},d=>{d.confirmation_token=null;}];
  for(const mutate of mutations){ const f=fixture(t);mutate(f.data);await f.c.attach(true,'A.txt','present');
    assert.equal(f.state().phase,'confirm');assert.equal(validConfirmation(f.state().data,NOW),false);
    await f.c.submit();assert.equal(f.count('enhance'),0);assert.deepEqual(f.callbacks,[]); }
  const f=fixture(t);await f.c.attach(true,'A.txt','present');assert.equal(validConfirmation(f.state().data,NOW),true);
  assert.deepEqual(f.calls.map(c=>c.key),['enhancementActivity','preflightEnhancement']);
  f.setNow(NOW+61000);f.c.tick();await f.c.submit();assert.equal(f.count('enhance'),0);
});

test('explicit confirmation is single-flight and sends original hint/token/OCR consent', async t => {
  const pending=deferred(),f=fixture(t,{enhance:()=>pending.promise});await f.c.attach(true,'A.txt','present');
  const original=structuredClone(f.data), first=f.c.submit();await f.c.submit();assert.equal(f.count('enhance'),1);
  command(f.calls.at(-1));assert.equal(f.state().phase,'pending');assert.deepEqual(f.callbacks,[]);
  pending.resolve(reply(result()));await first;assert.equal(f.state().phase,'done');assert.deepEqual(f.data,original);
});

test('three authoritative legacy changes retain no-op/title data; only structure clears and prepares', async t => {
  for(const kind of ['unchanged','titles_only','structure_changed']){
    const payload={success:true,doc_name:'A.txt',parser_mode:'llm_enhanced',change_kind:kind,
      committed:kind!=='unchanged',interactions_cleared:kind==='structure_changed',reading_layout_required:kind==='structure_changed'};
    const f=fixture(t,{enhance:()=>reply(payload)});delete f.data.ocr_cleanup;
    await f.c.attach(true,'A.txt','present');await f.c.submit();
    assert.deepEqual(f.callbacks,kind==='unchanged'?[]:kind==='titles_only'?[['titles','A.txt'],['close']]:[['clear','A.txt'],['layout','A.txt'],['committed','A.txt'],['close']]);
    assert.equal(f.count('enhance'),1);command(f.calls.find(c=>c.key==='enhance'),'A.txt','present',false);
  }
});

test('complete OCR content change refreshes reading without structural deletion; superseded retains everything', async t => {
  for(const superseded of [false,true]){
    const payload=result('unchanged',superseded?'superseded':'complete');
    payload.cleanup={status:'completed',proposed_count:1,applied_count:1,skipped_count:0,reason:null,reading_content_changed:true,reading_revision:3};
    const reads=[],f=fixture(t,{enhance:()=>reply(payload)},{onReadingReady:async(...args)=>reads.push(args.slice(0,2))});
    await f.c.attach(true,'A.txt','present');await f.c.submit();assert.equal(f.state().phase,'done');
    assert.deepEqual(reads,superseded?[]:[['A.txt',true]]);assert.deepEqual(f.callbacks,[]);
  }
});

test('wrong document and contradictory outcome never clear or complete', async t => {
  for(const payload of [{...result(),doc_name:'B.txt'},{...result('titles_only'),interactions_cleared:true},{...result(),cleanup:null}]){
    const f=fixture(t,{enhance:()=>reply(payload)});await f.c.attach(true,'A.txt','present');await f.c.submit();
    assert.equal(f.state().phase,'unknown');assert.deepEqual(f.callbacks,[]);assert.equal(f.count('enhance'),1);
  }
});

test('known rejection, explicit retry and transport unknown remain distinct without automatic resubmission', async t => {
  const f=fixture(t,{enhance:()=>({ok:false,status:503,payload:{success:false,doc_name:'A.txt',retryable:true}})});
  await f.c.attach(true,'A.txt','present');await f.c.submit();assert.equal(f.state().phase,'retry');assert.equal(f.count('enhance'),1);
  f.handlers.enhance=()=>reply(result());await f.c.submit();assert.equal(f.count('enhance'),2);
  for(const [payload,status,phase] of [[{detail:'model_capacity_exceeded',capacity:{status:'exceeded',full_source:true}},413,'failed'],
    [{success:false,doc_name:'A.txt',retryable:false},422,'failed'],[{detail:'enhancement_execution_failed'},502,'unknown']]){
    const g=fixture(t,{enhance:()=>({ok:false,status,payload})});await g.c.attach(true,'A.txt','present');await g.c.submit();
    assert.equal(g.state().phase,phase);assert.deepEqual(g.callbacks,[]);assert.equal(g.count('enhance'),1);
  }
  const g=fixture(t,{enhance:()=>{throw Error('private transport error');}});await g.c.attach(true,'A.txt','present');await g.c.submit();
  assert.equal(g.state().phase,'unknown');assert.ok(!g.state().message.includes('private'));assert.equal(g.count('enhance'),1);
  await g.c.check(true);assert.equal(g.state().phase,'done');assert.equal(g.count('enhance'),1);command(g.calls.find(c=>c.key==='enhancementResult'));
});

test('close and A→B→A retain original submitted consent/hint and reconcile instead of resending', async t => {
  const pending=deferred(), f=fixture(t,{enhance:()=>pending.promise});await f.c.attach(true,'A.txt','present');
  const submitted=f.c.submit();f.c.close();await f.c.attach(false,'A.txt','absent');await f.c.attach(true,'B.txt','auto');
  assert.equal(f.state().phase,'confirm');assert.equal(f.state().hint,'auto');pending.resolve(reply(result('structure_changed')));await submitted;
  assert.equal(f.state().phase,'confirm');assert.deepEqual(f.callbacks,[['close']]);
  await f.c.attach(true,'A.txt','absent');assert.equal(f.state().phase,'done');assert.equal(f.state().hint,'present');
  assert.equal(f.count('enhance'),1);command(f.calls.find(c=>c.key==='enhancementResult'));
});

test('late success/error/finally cannot unlock a newer request even on the same document', async t => {
  for(const reject of [false,true]){
    const old=deferred(),fresh=deferred();let n=0;
    const f=fixture(t,{enhance:()=>++n===1?old.promise:fresh.promise,enhancementResult:()=>({status:'not_started',result:null,reason:null,retryable:true,durability:'process_local'})});
    await f.c.attach(true,'A.txt','present');const first=f.c.submit();f.c.detach();await f.c.attach(true,'A.txt','absent');
    assert.equal(f.state().phase,'retry');const second=f.c.submit();
    if(reject)old.reject(Error('old'));else old.resolve(reply(result('structure_changed')));await first;
    assert.equal(f.state().phase,'pending');await f.c.submit();assert.equal(f.count('enhance'),2);assert.deepEqual(f.callbacks,[]);
    fresh.resolve(reply(result()));await second;assert.equal(f.state().phase,'done');
  }
});

test('layout success followed by reload failure preserves checkpoints across close and callback updates', async t => {
  let fail=true;const legacy={success:true,doc_name:'A.txt',parser_mode:'llm_enhanced',change_kind:'structure_changed',committed:true,interactions_cleared:true,reading_layout_required:true};
  const f=fixture(t,{enhance:()=>reply(legacy)},{onCommitted:async()=>{if(fail)throw Error('read failure');}});delete f.data.ocr_cleanup;
  await f.c.attach(true,'A.txt','present');await f.c.submit();assert.equal(f.state().phase,'reload');
  assert.equal(f.state().layoutPrepared,true);assert.equal(f.state().localCleared,true);
  f.c.detach();await f.c.attach(true,'B.txt','auto');await f.c.attach(true,'A.txt','absent');
  const latest=[];fail=false;f.c.updateCallbacks({...f.cb,onCommitted:async name=>latest.push(name)});await f.c.reload();
  assert.deepEqual(latest,['A.txt']);assert.deepEqual(f.callbacks,[['clear','A.txt'],['layout','A.txt'],['close']]);assert.equal(f.count('enhance'),1);
});

test('phase layout explicitly resumes enhance with original expired token, not a new generation consent', async t => {
  const f=fixture(t,{enhance:()=>reply(result('structure_changed','layout'))});await f.c.attach(true,'A.txt','present');await f.c.submit();
  assert.equal(f.state().phase,'resume');assert.deepEqual(f.callbacks,[]);f.setNow(NOW+120000);
  f.c.detach();await f.c.attach(true,'A.txt','absent');f.handlers.enhance=()=>reply(result('structure_changed'));await f.c.submit();
  assert.equal(f.state().phase,'done');assert.equal(f.count('preflightEnhancement'),1);assert.equal(f.count('enhance'),2);
  f.calls.filter(c=>c.key==='enhance').forEach(c=>command(c));assert.deepEqual(f.callbacks,[['clear','A.txt'],['committed','A.txt']]);
});

test('completed reading refresh checkpoint survives detach during title refresh; latest callbacks are used', async t => {
  const title=deferred(),reads=[];const f=fixture(t,{enhance:()=>reply(result('titles_only'))},{onReadingReady:async name=>reads.push(name),onTitlesChanged:()=>title.promise});
  await f.c.attach(true,'A.txt','present');const submitted=f.c.submit();
  // Resolve through explicit promise notifications, without timers or polling.
  await Promise.resolve();await Promise.resolve();assert.equal(f.state().contentReloaded,true);
  f.c.detach();await f.c.attach(true,'A.txt','present');const latest=[];
  f.c.updateCallbacks({...f.cb,onReadingReady:async()=>{throw Error('already completed');},onTitlesChanged:async name=>latest.push(name)});
  await f.c.reload();title.resolve();await submitted;assert.deepEqual(reads,['A.txt']);assert.deepEqual(latest,['A.txt']);assert.equal(f.state().phase,'done');
});

test('StrictMode attach/cleanup and hint changes fence old checks; callback-only updates do not dispatch', async t => {
  const f=fixture(t);const old=f.c.attach(true,'A.txt','present');f.c.detach();const current=f.c.attach(true,'A.txt','absent');
  await Promise.all([old,current]);assert.deepEqual(f.calls.map(c=>c.key),['enhancementActivity','preflightEnhancement']);assert.equal(f.state().hint,'absent');
  f.c.updateCallbacks({...f.cb,onCommitted:async()=>{}});f.c.tick();assert.equal(f.calls.length,2);
  const held=deferred();f.handlers.preflightEnhancement=()=>held.promise;const checking=f.c.check();await Promise.resolve();await Promise.resolve();
  f.handlers.preflightEnhancement=()=>f.data;await f.c.attach(true,'B.txt','auto');held.reject(Error('old preflight'));await checking;
  assert.equal(f.state().phase,'confirm');assert.equal(f.state().hint,'auto');assert.equal(f.state().message,'');
});
