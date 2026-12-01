/** Opt-in actual hooks/views/typed services, fixed external JSON; never a real API. */
import React, { act, StrictMode, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { ThemeProvider, CssBaseline } from '@mui/material';
import { theme } from '../src/theme';
import { useBlockTranslation, type BlockTranslationController } from '../src/features/block-translation/controller';
import { BlockTranslationView } from '../src/features/block-translation/view';
import { useReadingSettingsController, type ReadingSettingsController } from '../src/features/reading-settings/controller';
import { ReadingSettingsView } from '../src/features/reading-settings/view';
import type { ReaderContentBlock } from '../src/features/reader-content/model';
import type { TranslationReadResponse, TranslationSavedRecord } from '../src/services/TranslationService';
import { isWorkspace, type WorkspacePreferences } from '../src/services/ReadingPreferencesService';
import options from './fixtures/reading-options.json';
import '../src/styles.css';
const clone = <T,>(v:T):T => structuredClone(v);
const calls:{path:string;method:string;body:any;signal?:AbortSignal|null}[]=[], violations:string[]=[];
let stored:WorkspacePreferences={revision:3,native_language:'zh'};
let failWorkspace=false,failSave=false,unknownSave=false,holdWorkspace=false,holdTranslation=false,allowGenerate=false;
let saved:TranslationSavedRecord[]=[];
const held:{kind:'workspace'|'translation';release:()=>void}[]=[];
const record:TranslationSavedRecord={source_language:'en',target_language:'zh',status:'completed',translated_text:'已保存中文。\n第二行 🌊',effective_content_hash:'fixed-hash',revision:4,mutation_id:'saved-mutation',generated_at:'2026-11-30T00:00:00Z',updated_at:'2026-11-30T00:00:00Z'};
const blocks:ReaderContentBlock[]=[{block_id:'block-a',block_type:'paragraph',content:'A short source.',ownerContext:{documentId:'book.txt',taskUnitId:'unit-a',sourceHash:'fixed-hash'}},{block_id:'block-b',block_type:'paragraph',content:'Another source.',ownerContext:{documentId:'book.txt',taskUnitId:'unit-b',sourceHash:'fixed-hash'}}];
let c:BlockTranslationController,s:ReadingSettingsController,doc='book.txt',mounted=true,renderSurface:()=>void;
const reply=(v:unknown,status=200)=>Object.assign(new Response(JSON.stringify(v),{status,headers:{'content-type':'application/json','cache-control':'no-store'}}),{json:async()=>clone(v)});
function check(ok:unknown,message:string):asserts ok {if(!ok)throw Error(message);}
function equal(actual:unknown,expected:unknown,label:string){check(JSON.stringify(actual)===JSON.stringify(expected),`${label}: expected ${JSON.stringify(expected)}, actual ${JSON.stringify(actual)}`);}
window.fetch=async(input,init)=>{
 const path=new URL(String(input),location.href).pathname,body=init?.body?JSON.parse(String(init.body)):null;
 calls.push({path,method:init?.method??'GET',body,signal:init?.signal});
 const hold=(kind:'workspace'|'translation')=>new Promise<void>(release=>held.push({kind,release})); // intentionally ignores abort
 if(path==='/api/reading-preferences/options'&&init?.method==='GET')return reply(options);
 if(path==='/api/reading-preferences/workspace'&&init?.method==='GET'){
  check(init.cache==='no-store'&&init.signal,'Owned no-store workspace read');const value=clone(stored),fail=failWorkspace;
  if(holdWorkspace){holdWorkspace=false;await hold('workspace');}
  return fail?reply({detail:{kind:'unavailable',code:'preference_storage_unavailable'}},503):reply(value);
 }
 if(path==='/api/reading-preferences/workspace'&&init?.method==='PUT'){
  if(failSave)return reply({detail:{kind:'unavailable',code:'preference_storage_unavailable'}},503);
  if(unknownSave)return reply({detail:{kind:'unknown',code:'preference_commit_unknown'}},503);
  equal(body.native_language,'fr','Explicit fixture save');
  stored={revision:4,native_language:'fr'};return reply(stored); // fixed acknowledgment, no fake CAS
 }
 if(path==='/api/documents/reading-interactions/translate/read'&&init?.method==='POST'){
  check(['book.txt','other.txt'].includes(body.doc_name)&&['block-a','block-b'].includes(body.content_block_id),'Read identity');
  equal(Object.keys(body).sort(),['content_block_id','doc_name'],'Minimal read command');
  const value:TranslationReadResponse={target:{doc_name:body.doc_name,document_id:body.doc_name,target_type:'content_block',target_id:body.content_block_id,content_block_id:body.content_block_id},language_codes:['en','zh','fr'],default_source_language:'en',reading_revision:7,effective_content_hash:'fixed-hash',translations:clone(saved)};
  if(holdTranslation){holdTranslation=false;await hold('translation');}return reply(value);
 }
 if(path==='/api/documents/reading-interactions/translate/generate'&&init?.method==='POST'&&allowGenerate)return reply({detail:'unknown-fixture-result'},503);
 if(path==='/api/documents/reading-interactions/translate/status'&&init?.method==='POST')return reply({
  target:{doc_name:body.doc_name,document_id:body.doc_name,target_type:'content_block',target_id:body.content_block_id,content_block_id:body.content_block_id},
  source_language:body.source_language,target_language:body.target_language,effective_content_hash:'fixed-hash',reading_revision:7,
  state:'missing',operation_id:null,outcome_uncertain:false,retry_allowed:false,record:null});
 violations.push(`Forbidden external request: ${path}`);throw Error(violations.at(-1));
};
const count=(suffix:string,method='GET')=>calls.filter(x=>x.path.endsWith(suffix)&&x.method===method).length;
const step=async(action:()=>void)=>{await act(async()=>{action();});};
async function release(kind:'workspace'|'translation'){const i=held.findIndex(x=>x.kind===kind);check(i>=0,`Missing held ${kind}`);await step(()=>held.splice(i,1)[0].release());}
async function fresh(){
 await step(()=>{mounted=false;renderSurface();});await step(()=>held.splice(0).forEach(x=>x.release()));
 stored={revision:3,native_language:'zh'};saved=[];doc='book.txt';failWorkspace=failSave=unknownSave=holdWorkspace=holdTranslation=allowGenerate=false;calls.length=0;violations.length=0;
 await step(()=>{mounted=true;renderSurface();});
}
const open=()=>step(()=>c.open(blocks[0],'translate'));
const results:{name:string;passed:boolean;error?:string}[]=[];
let elapsedMs=0;
const scenarios:[string,()=>Promise<void>][]=[
 ['saved native default, independent From and zero generation',async()=>{
  await open();equal({from:c.from,to:c.to,status:c.status,doc:c.selection?.doc_name,block:c.selection?.content_block_id},{from:'en',to:'zh',status:'ready',doc:'book.txt',block:'block-a'},'Initial selection');
  equal(count('/workspace'),1,'One workspace read');equal(count('/translate/read','POST'),1,'One saved read');equal(count('/translate/generate','POST'),0,'No generation');equal(count('/workspace','PUT'),0,'No save');
  await step(()=>c.setFrom('zh'));equal(c.to,null,'Changed From clears equal To');check(!c.canSubmit,'Equal pair disabled');
 }],
 ['confirmed settings save observed on reopen and remount',async()=>{
  await open();await step(()=>c.close());await step(()=>s.openWorkspace());await step(()=>s.changeNative('fr'));await step(()=>{void s.save();});
  equal(s.workspace,{revision:4,native_language:'fr'},'Formal save acknowledgment');await step(()=>s.close());await open();equal(c.to,'fr','Latest saved');
  await step(()=>{mounted=false;renderSurface();});await step(()=>{mounted=true;renderSurface();});await open();equal(c.to,'fr','Remount authoritative read');
  equal(count('/workspace','PUT'),1,'Only explicit save');equal(count('/translate/generate','POST'),0,'No generation');
 }],
 ['unsaved cancelled failed and unknown drafts never become defaults',async()=>{
  for(const outcome of ['cancel','failed','unknown']){
   await step(()=>s.openWorkspace());await step(()=>s.changeNative('fr'));
   if(outcome!=='cancel'){failSave=outcome==='failed';unknownSave=outcome==='unknown';await step(()=>{void s.save();});}
   equal(s.native,'fr','Draft retained');equal(s.workspace?.native_language,'zh','Saved authority retained');
   await step(()=>s.close());check(s.confirm,'Dirty close guard');await step(()=>s.discard());await open();equal(c.to,'zh',`${outcome} ignores draft`);await step(()=>c.close());failSave=unknownSave=false;
  }equal(count('/workspace','PUT'),2,'No cancel write');equal(count('/translate/generate','POST'),0,'No generation');
 }],
 ['null unsupported same-language and read failure allow manual choice',async()=>{
  for(const native of [null,'unsupported','en']){stored={revision:3,native_language:native};check(isWorkspace(stored),'Valid workspace DTO');await open();equal(c.from,'en','Source preserved');equal(c.to,null,'No invalid default');await step(()=>c.setTo('fr'));check(c.canSubmit,'Manual choice enabled');await step(()=>c.close());}
  failWorkspace=true;await open();equal(c.status,'ready','Preferences do not break saved read');equal(c.to,null,'No guess');await step(()=>c.setTo('zh'));check(c.canSubmit,'Manual choice after failure');equal(count('/translate/generate','POST'),0,'No generation');
 }],
 ['late preferences respect manual selection clear and From changes',async()=>{
  for(const action of ['select','clear','from']){holdWorkspace=true;await open();equal(c.status,'ready','No preference blocking');await step(()=>{if(action==='from')c.setFrom('zh');else c.setTo(action==='select'?'fr':null);});await release('workspace');equal(c.to,action==='select'?'fr':null,`${action} wins`);await step(()=>c.close());}
  holdTranslation=true;await open();equal(c.status,'loading','Saved read held');await release('translation');equal(c.to,'zh','Preference-first order');
 }],
 ['close block book and unmount fence ignored-abort replies',async()=>{
  holdWorkspace=true;await open();const first=calls.find(x=>x.path.endsWith('/workspace'))!;await step(()=>c.close());check(first.signal?.aborted,'Close abort');await release('workspace');equal(c.surface,null,'No reopen');
  holdWorkspace=true;await open();stored={revision:4,native_language:'fr'};await step(()=>c.open(blocks[1],'translate'));await release('workspace');equal(c.to,'fr','New block default');equal(c.selection?.content_block_id,'block-b','New block');
  await step(()=>c.close());stored={revision:3,native_language:'zh'};holdWorkspace=true;await open();await step(()=>{doc='other.txt';renderSurface();});stored={revision:4,native_language:'fr'};await open();await release('workspace');equal(c.to,'fr','New book default');equal(c.selection?.doc_name,'other.txt','New book');
  await step(()=>c.close());holdWorkspace=true;await open();await step(()=>{mounted=false;renderSurface();});check(calls.filter(x=>x.path.endsWith('/workspace')).at(-1)!.signal?.aborted,'Unmount abort');await release('workspace');await step(()=>{mounted=true;renderSurface();});equal(c.surface,null,'No resurrection');
 }],
 ['unconfirmed pair and mutation identity override native default',async()=>{
  await open();await step(()=>c.setTo('fr'));allowGenerate=true;await step(()=>{void c.submit();void c.submit();});equal(count('/translate/generate','POST'),1,'Single flight');const command=clone(calls.find(x=>x.path.endsWith('/generate'))!.body);
  equal({...command,mutation_id:'<id>'},{doc_name:'book.txt',content_block_id:'block-a',target_language:'fr',source_language:'en',mutation_id:'<id>'},'Independent command');check(typeof command.mutation_id==='string'&&command.mutation_id.length>0,'Mutation id');
  await step(()=>c.close());holdWorkspace=true;await open();equal(c.to,'fr','Pending target wins');await release('workspace');equal(c.to,'fr','Late native cannot replace pending');equal(count('/translate/generate','POST'),1,'No automatic retry');await step(()=>{void c.submit();});equal(calls.filter(x=>x.path.endsWith('/generate'))[1].body,command,'Explicit retry preserves exact command');
 }],
 ['saved reuse and Add translation preserve content with zero generate',async()=>{
  saved=[clone(record)];await step(()=>c.open(blocks[0],'view'));equal(count('/workspace'),0,'Saved-only read');equal(c.data?.translations,[record],'Saved record');await step(()=>c.add());equal(c.to,'zh','Add default');await step(()=>{void c.submit();});equal(c.surface,'saved','Saved reuse');equal(c.data?.translations,[record],'Full Unicode content retained');equal(count('/translate/generate','POST'),0,'No generation');
 }],
 ['late saved read and source invalidation cannot revive session',async()=>{
  holdTranslation=true;await open();await step(()=>c.close());await release('translation');equal(c.surface,null,'Old saved read ignored');holdWorkspace=true;await open();await step(()=>c.invalidate({document_id:'book.txt',revision:8,source_token:'updated-token',mutation_id:'edit-a',mutation_revision:8,scope_current:true,generated_invalidated:true,blocks:[],block_page:{total:0,offset:0,limit:50},translation_block_ids:['block-a']}));await release('workspace');equal(c.surface,null,'Source invalidation');equal(count('/translate/generate','POST'),0,'No generation');
 }],
];
function Probe({visible}:{visible:boolean}){
 c=useBlockTranslation({docName:doc,scopeKey:doc,blocks});s=useReadingSettingsController(true);
 return visible?<><button onClick={()=>c.open(blocks[0],'translate')}>Translate fixture block</button><button onClick={()=>s.openWorkspace()}>Workspace preferences</button><BlockTranslationView controller={c}/><ReadingSettingsView controller={s}/><pre id="translation-state">{JSON.stringify({from:c.from,to:c.to,status:c.status,workspace:stored,calls:calls.map(({signal,...x})=>x),violations})}</pre></>:null;
}
function Fixture(){
 const [,render]=useState(0),[running,setRunning]=useState(false),[visible,setVisible]=useState(true);renderSurface=()=>render(n=>n+1);
 async function run(){const started=performance.now();setRunning(true);setVisible(false);results.length=0;Object.assign(globalThis,{IS_REACT_ACT_ENVIRONMENT:true});
  try{for(const [name,body] of scenarios){try{await fresh();await body();equal(violations,[],'No forbidden ports');results.push({name,passed:true});}catch(error){results.push({name,passed:false,error:String(error)+'; state='+JSON.stringify({status:s.status,native:s.native,canSave:s.canSave,notification:s.notification,calls:calls.map(({signal,...x})=>x)})});break;}finally{await step(()=>{mounted=false;renderSurface();});await step(()=>held.splice(0).forEach(x=>x.release()));}}}
  finally{await fresh();Object.assign(globalThis,{IS_REACT_ACT_ENVIRONMENT:false});elapsedMs=performance.now()-started;setRunning(false);setVisible(true);}
 }
 return <><h1>Saved native translation default — isolated JSON</h1><button disabled={running} onClick={()=>void run()}>Run mounted checks</button><pre id="translation-checks">{JSON.stringify({running,elapsedMs,results})}</pre>{mounted&&<Probe visible={visible}/>}</>;
}
createRoot(document.getElementById('root')!).render(<StrictMode><ThemeProvider theme={theme}><CssBaseline/><Fixture/></ThemeProvider></StrictMode>);
