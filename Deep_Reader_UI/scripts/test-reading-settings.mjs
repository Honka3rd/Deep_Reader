// Standard pure model + real transport-adapter controls. No Python, browser or live API.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
const require=createRequire(import.meta.url),build=process.env.READING_SETTINGS_BUILD_DIR;
assert.ok(build,'READING_SETTINGS_BUILD_DIR must point at freshly compiled production sources');
const m=require(path.join(build,'features/reading-settings/model.js'));
const dto=require(path.join(build,'services/ReadingPreferencesService.js'));
const options=JSON.parse(fs.readFileSync(new URL('./fixtures/reading-options.json',import.meta.url)));
const fixtures=JSON.parse(fs.readFileSync(new URL('./fixtures/reading-preferences.json',import.meta.url)));
const copy=v=>structuredClone(v),book=()=>copy(fixtures.profile_en),overridden=()=>copy(fixtures.override_ja);
const en={mode_id:'language_learning',version:'1',language_code:'en',scheme_id:'cefr_reading',scheme_version:'1',level_id:'B1'};
const issue=code=>({code,field:'settings',message:`Fixed ${code} reason`});
function port(replies){const calls=[];return {calls,service:new dto.ReadingPreferencesService({requestJsonWithStatus:async(...args)=>{
  calls.push(args);assert.ok(replies.length,'Unexpected external call');const reply=replies.shift();if(reply instanceof Error)throw reply;return copy(reply);
}})};}
const ok=payload=>({ok:true,status:200,payload});
const signal=()=>new AbortController().signal;

test('maintained complete 19-language catalog has independent scheme/order expectations and rejects malformed catalogs',()=>{
  const expected={en:'cefr_reading',zh:'tocfl_reading',ja:'jlpt_reading',ko:'topik_reading',es:'cefr_reading',pt:'cefr_reading',fr:'cefr_reading',de:'cefr_reading',it:'cefr_reading',ru:'cefr_reading',ar:'deep_reader_reading',hi:'deep_reader_reading',tr:'cefr_reading',nl:'cefr_reading',pl:'cefr_reading',uk:'cefr_reading',id:'deep_reader_reading',vi:'deep_reader_reading',th:'deep_reader_reading'};
  const levels={cefr_reading:['A1','A2','B1','B2','C1','C2'],tocfl_reading:['1','2','3','4','5','6'],jlpt_reading:['N5','N4','N3','N2','N1'],topik_reading:['1','2','3','4','5','6'],deep_reader_reading:['beginner','elementary','intermediate','advanced','proficient']};
  assert.equal(dto.isOptions(options),true);assert.deepEqual(options.language_codes,Object.keys(expected));assert.equal(options.proficiency_schemes.length,19);
  for(const s of options.proficiency_schemes){assert.equal(s.scheme_id,expected[s.language_code]);assert.equal(s.version,'1');
    assert.deepEqual(s.levels.map(l=>l.level_id),levels[s.scheme_id]);assert.deepEqual(s.levels.map(l=>l.order),s.levels.map((_,i)=>i+1));
    assert.ok(s.scope_note.trim()&&s.label.trim());assert.ok(s.levels.every(l=>l.label.trim()&&l.reading_description.trim()));}
  for(const mutate of [o=>o.language_codes.push('en'),o=>o.proficiency_schemes.pop(),o=>o.proficiency_schemes[0].levels.push(o.proficiency_schemes[0].levels[0]),o=>o.proficiency_schemes[0].levels[0].order=0]){
    const o=copy(options);mutate(o);assert.equal(dto.isOptions(o),false);}
});

test('known source uses its exact catalog; candidate changes are dirty and never rebind old levels',()=>{
  const b=copy(fixtures.normal_en),before=copy(b),context={book:b,options};let d=m.initialDraft(b,'language_learning');
  assert.equal(m.draftChanged(d,b),true);assert.deepEqual(m.draftProblems(d,context),[]);assert.equal(m.selectedLevel(d,context),'B1');
  d=m.withSource(d,'ja');assert.deepEqual(d.learning,en);assert.equal(m.selectedLevel(d,context),'');assert.ok(m.draftProblems(d,context).length);
  d=m.withLevel(d,context,'N3');assert.deepEqual(d.learning,{mode_id:'language_learning',version:'1',language_code:'ja',scheme_id:'jlpt_reading',scheme_version:'1',level_id:'N3'});
  assert.deepEqual(m.draftProblems(d,context),[]);assert.deepEqual(b,before);
});

test('clear ja override preserves draft; explicit en candidate sends one complete null command without pretending to know profile',()=>{
  const b=overridden(),before=copy(b),context={book:b,options};let d=m.withSource(m.initialDraft(b),null);
  assert.deepEqual(d.learning,b.saved_settings[0].selection);assert.equal(m.sourceLanguage(d,b),null);assert.equal(m.needsProfileCheck(d,b),true);
  d=m.withCandidateLanguage(d,'en');assert.equal(d.learning,null);assert.ok(m.draftProblems(d,context).length);
  d=m.withLevel(d,context,'B1');assert.deepEqual(m.draftProblems(d,context),[]);assert.equal(m.sourceLanguage(d,b),null);
  assert.deepEqual(m.bookApplyCommand(d,context),{doc_name:'book.txt',expected_revision:7,expected_workspace_revision:3,selection:en,source_language_override:null});
  assert.equal(m.matchesAppliedDraft(d,b,fixtures.profile_en),true);assert.deepEqual(b,before);
});

test('hidden profile is unknown, while a reported missing profile still requires correction; candidates never become resolved source',()=>{
  const b=overridden(),d={mode:'language_learning',override:null,learning:en};
  assert.equal(m.sourceLanguage(d,b),null);assert.deepEqual(m.learningProblems(d,{book:b,options}),[]);
  const missing=book();missing.effective_mode=null;missing.source_language=null;missing.active_reasons=[issue('profile_missing')];
  missing.modes[1].eligible=false;missing.modes[1].reasons=copy(missing.active_reasons);assert.equal(dto.isBook(missing),true);
  assert.ok(m.draftProblems(m.initialDraft(missing),{book:missing,options}).length);
  assert.deepEqual(m.draftProblems(m.withSource(m.initialDraft(missing),'en'),{book:missing,options}),[]);
});

test('missing, unsupported and same-language inputs stop before command construction',()=>{
  for(const mutate of [d=>d.learning=null,d=>d.learning.language_code='unknown',d=>d.learning.scheme_id='jlpt_reading',d=>d.learning.scheme_version='2',d=>d.learning.level_id='B999',d=>d.learning.version='2',d=>d.learning.mode_id='future']){
    const b=book(),d=m.initialDraft(b);mutate(d);assert.ok(m.draftProblems(d,{book:b,options}).length);assert.throws(()=>m.bookApplyCommand(d,{book:b,options}),/Invalid preference draft/);}
  const b=book();b.workspace.native_language='en';assert.match(m.learningProblems(m.initialDraft(b),{book:b,options}).join(' '),/matches your native language/);
  const o=overridden(),d=m.withCandidateLanguage(m.withSource(m.initialDraft(o),null),'zh');assert.match(m.learningProblems(d,{book:o,options}).join(' '),/different from your native/);
  const missing=copy(fixtures.normal_en);missing.workspace.native_language=null;missing.saved_settings=[];
  assert.equal(m.learningProblems(m.initialDraft(missing,'language_learning'),{book:missing,options}).length,2);
});

test('normal mode has no learning prerequisite and preserves saved learning, including unsupported retained data',()=>{
  const b=overridden(),before=copy(b);b.workspace.native_language=null;
  const d=m.withSource(m.initialDraft(b,'normal'),null);assert.deepEqual(d.learning,b.saved_settings[0].selection);
  assert.deepEqual(m.bookApplyCommand(d,{book:b,options}),{doc_name:'book.txt',expected_revision:7,expected_workspace_revision:3,selection:{mode_id:'normal',version:'1'},source_language_override:null});
  assert.deepEqual(b.saved_settings,before.saved_settings);
  const unsupported=copy(fixtures.normal_en);unsupported.saved_settings=[{mode_id:'language_learning',version:'2',supported:false,selection:null}];
  assert.equal(dto.isBook(unsupported),true);assert.deepEqual(m.draftProblems(m.initialDraft(unsupported),{book:unsupported,options}),[]);
});

test('unknown mode/version/policy remains blocked; known editable reasons and canonical tombstone allow explicit reapply only',()=>{
  for(const kind of ['mode','version','reason']){const b=book();b.effective_mode=null;
    if(kind==='mode'){b.active_mode='future_mode';b.active_reasons=[issue('mode_unknown')];b.modes.push({mode_id:'future_mode',label:'Future',description:'Future feature',settings_version:'1',eligible:false,reasons:copy(b.active_reasons)});}
    else{b.active_reasons=[issue(kind==='version'?'settings_unsupported':'future_policy')];b.modes[1].eligible=false;b.modes[1].reasons=copy(b.active_reasons);
      if(kind==='version'){b.modes[1].settings_version='2';b.saved_settings=[{mode_id:'language_learning',version:'2',supported:false,selection:null}];}}
    assert.equal(dto.isBook(b),true);const before=copy(b);assert.ok(m.draftProblems(m.initialDraft(b),{book:b,options}).length);assert.deepEqual(b,before);}
  const b=copy(fixtures.normal_en);b.effective_mode=null;b.active_reasons=[issue('book_deleted')];b.modes[0].eligible=false;b.modes[0].reasons=copy(b.active_reasons);
  assert.equal(dto.isBook(b),true);assert.deepEqual(m.serverBlockers(b,'normal'),[]);assert.deepEqual(m.draftProblems(m.initialDraft(b),{book:b,options}),[]);
  b.modes[0].reasons.push(issue('future_policy'));assert.deepEqual(m.serverBlockers(b,'normal'),['Fixed future_policy reason']);
});

test('formal DTO validators retain identity/revision/coherence protection and valid fixtures',()=>{
  for(const b of [fixtures.override_ja,fixtures.profile_en,fixtures.normal_en])assert.equal(dto.isBook(b),true);
  assert.equal(dto.isWorkspace(fixtures.workspace),true);assert.equal(dto.isWorkspace({revision:-1,native_language:null}),false);
  for(const mutate of [b=>delete b.revision,b=>b.revision=true,b=>b.effective_mode=null,b=>b.modes.push(copy(b.modes[0])),b=>b.saved_settings.push(copy(b.saved_settings[0])),b=>b.saved_settings[0].selection.language_code='ja',b=>b.modes[1].eligible=false]){
    const b=book();mutate(b);assert.equal(dto.isBook(b),false);}
});

test('real service sends no-store, exact identity/revisions, explicit null versus omitted override, and mutation IDs',async()=>{
  const f=port([ok(options),ok(fixtures.workspace),ok(fixtures.profile_en),ok(fixtures.profile_en),ok(fixtures.profile_en),ok(fixtures.workspace)]),s=signal();
  await f.service.options(s);await f.service.workspace(s);await f.service.book('book.txt',s);
  const command={doc_name:'book.txt',expected_revision:7,expected_workspace_revision:3,selection:en,source_language_override:null};
  await f.service.apply(command,s);const {source_language_override,...omitted}=command;await f.service.apply(omitted,s);await f.service.saveWorkspace('zh',3,s);
  assert.deepEqual(f.calls.map(c=>[c[0],c[1].method]),[['/reading-preferences/options','GET'],['/reading-preferences/workspace','GET'],['/documents/reading-preferences/read','POST'],['/documents/reading-preferences/apply','POST'],['/documents/reading-preferences/apply','POST'],['/reading-preferences/workspace','PUT']]);
  for(const [,args]of f.calls){assert.equal(args.cache,'no-store');assert.strictEqual(args.signal,s);}
  assert.deepEqual(JSON.parse(f.calls[2][1].body),{doc_name:'book.txt'});
  const first=JSON.parse(f.calls[3][1].body),second=JSON.parse(f.calls[4][1].body),workspace=JSON.parse(f.calls[5][1].body);
  assert.match(first.mutation_id,/^[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12}$/i);assert.notEqual(first.mutation_id,second.mutation_id);
  const {mutation_id,...actual}=first;assert.deepEqual(actual,command);assert.equal(Object.hasOwn(second,'source_language_override'),false);
  assert.deepEqual({...workspace,mutation_id:'id'},{native_language:'zh',expected_revision:3,mutation_id:'id'});
});

test('service rejects wrong-book or malformed success and keeps exact conflict/rejected/unknown classifications without retries',async()=>{
  const wrong=book();wrong.doc_name='other.txt';const f=port([ok(wrong)]);await assert.rejects(f.service.book('book.txt',signal()),e=>e.kind==='read');assert.equal(f.calls.length,1);
  for(const [kind,status,expected]of [['conflict',409,'conflict'],['ineligible',422,'rejected'],['unavailable',503,'rejected'],['unknown',503,'unknown']]){
    const f=port([{ok:false,status,payload:{detail:{kind,code:'fixture',reasons:[issue('proficiency_invalid')]}}}]);
    await assert.rejects(f.service.apply({doc_name:'book.txt',expected_revision:7,expected_workspace_revision:3,selection:en},signal()),e=>e.kind===expected&&e.issues[0].code==='proficiency_invalid');assert.equal(f.calls.length,1);}
  for(const reply of [ok(wrong),ok({...book(),revision:undefined}),new Error('private transport details')]){
    const f=port([reply]);await assert.rejects(f.service.apply({doc_name:'book.txt',expected_revision:7,expected_workspace_revision:3,selection:en},signal()),e=>e.kind==='unknown'&&!e.message.includes('private'));assert.equal(f.calls.length,1);}
});

test('a save acknowledgment must match draft and effective mode; wrong legal level/revision or unavailable response cannot become success',()=>{
  const b=overridden(),d={mode:'language_learning',override:null,learning:en,candidateLanguage:'en'},expected=book();
  assert.equal(m.matchesAppliedDraft(d,b,expected),true);
  for(const mutate of [v=>v.saved_settings[0].selection.level_id='A1',v=>v.revision=6,v=>{v.source_language_override='en';v.source_origin='override';},v=>{v.effective_mode=null;v.active_reasons=[issue('profile_missing')];v.modes[1].eligible=false;v.modes[1].reasons=copy(v.active_reasons);}]){
    const value=copy(expected);mutate(value);assert.equal(dto.isBook(value),true);assert.equal(m.matchesAppliedDraft(d,b,value),false);}
});

test('read faults never become defaults; cancelled adapter request preserves abort and does not retry',async()=>{
  const f=port([new Error('private read details')]);await assert.rejects(f.service.book('book.txt',signal()),e=>e.kind==='read'&&!e.message.includes('private'));assert.equal(f.calls.length,1);
  const empty=port([]);await assert.rejects(empty.service.book(' ',signal()),e=>e.kind==='read');assert.equal(empty.calls.length,0);
  const abort=new AbortController(),original=new Error('cancelled boundary');abort.abort();const g=port([original]);
  await assert.rejects(g.service.book('book.txt',abort.signal),e=>e===original);assert.equal(g.calls.length,1);
});
