/** Opt-in mounted formal hook/view/service. Every external request is fixed JSON. */
import React, {act,StrictMode,useState} from 'react';
import {createRoot} from 'react-dom/client';
import {ThemeProvider,CssBaseline} from '@mui/material';
import {theme} from '../src/theme';
import {useBlockTranslation,type BlockTranslationController} from '../src/features/block-translation/controller';
import {BlockTranslationView} from '../src/features/block-translation/view';
import type {TranslationOperationStatus,TranslationSavedRecord} from '../src/services/TranslationService';
import type {ReaderContentBlock} from '../src/features/reader-content/model';
import '../src/styles.css';
const clone=<T,>(v:T):T=>structuredClone(v);
const target={doc_name:'book.txt',document_id:'book.txt',target_type:'content_block' as const,target_id:'block-a',content_block_id:'block-a'};
const record:TranslationSavedRecord={source_language:'en',target_language:'zh',translated_text:'保存譯文。\n🌊',status:'completed',effective_content_hash:'hash-a',revision:2,mutation_id:'translation:retry-fixed',generated_at:'2026-12-01T00:00:00Z',updated_at:'2026-12-01T00:01:00Z'};
const unknown:TranslationOperationStatus={target,source_language:'en',target_language:'zh',effective_content_hash:'hash-a',reading_revision:7,state:'unknown',operation_id:'translation:old',outcome_uncertain:true,retry_allowed:true,record:null};
const blocks:ReaderContentBlock[]=[{block_id:'block-a',block_type:'paragraph',content:'Hello.',ownerContext:{documentId:'book.txt',taskUnitId:'unit-1',sourceHash:'hash-a'}}];
const calls:{path:string;body:any;signal?:AbortSignal|null}[]=[],violations:string[]=[];
let response=clone(unknown),statusFailure=false,generateFailure=false,holdStatus=false,holdGenerate=false;
let saved:TranslationSavedRecord[]=[];
let mounted=true,doc='book.txt',c:BlockTranslationController,render:()=>void;
const held:{kind:string;resolve:()=>void}[]=[];
const check=(ok:unknown,label:string)=>{if(!ok)throw Error(label);};
const canonical=(value:unknown):unknown=>Array.isArray(value)?value.map(canonical):value&&typeof value==='object'?Object.fromEntries(Object.entries(value).sort(([a],[b])=>a.localeCompare(b)).map(([key,item])=>[key,canonical(item)])):value;
const equal=(a:unknown,b:unknown,label:string)=>check(JSON.stringify(canonical(a))===JSON.stringify(canonical(b)),`${label}: ${JSON.stringify(a)} != ${JSON.stringify(b)}`);
const reply=(v:unknown,status=200)=>Object.assign(new Response(JSON.stringify(v),{status,headers:{'content-type':'application/json','cache-control':'no-store'}}),{json:async()=>clone(v)});
window.fetch=async(input,init)=>{
 const path=new URL(String(input),location.href).pathname,body=init?.body?JSON.parse(String(init.body)):null;calls.push({path,body,signal:init?.signal});
 const hold=(kind:string)=>new Promise<void>(resolve=>held.push({kind,resolve}));
 if(path==='/api/reading-preferences/workspace'&&init?.method==='GET')return reply({revision:3,native_language:'zh'});
 if(path==='/api/documents/reading-interactions/translate/read'&&init?.method==='POST')return reply({target:{...target,doc_name:body.doc_name,document_id:body.doc_name},language_codes:['en','zh','fr'],default_source_language:'en',effective_content_hash:'hash-a',reading_revision:7,translations:clone(saved)});
 if(path==='/api/documents/reading-interactions/translate/status'&&init?.method==='POST'){
  equal(Object.keys(body).sort(),['content_block_id','doc_name','source_language','target_language'],'Status minimal fields');check(init.cache==='no-store'&&init.signal,'Owned no-store status');
  const value=clone(response),fail=statusFailure;if(holdStatus){holdStatus=false;await hold('status');}return fail?reply({detail:'translation_service_unavailable'},503):reply(value);
 }
 if(path==='/api/documents/reading-interactions/translate/generate'&&init?.method==='POST'){
  const fail=generateFailure;if(holdGenerate){holdGenerate=false;await hold('generate');}
  return fail?reply({detail:'translation_outcome_unconfirmed'},503):reply({envelope:{target,status:'completed',effective_content_hash:'hash-a',reading_revision:7,persisted:true},payload:{source_language:'en',target_language:'zh',translated_text:record.translated_text},record});
 }
 violations.push(path);throw Error('Forbidden external port '+path);
};
const count=(suffix:string)=>calls.filter(x=>x.path.endsWith(suffix)).length;
const step=async(fn:()=>void)=>{await act(async()=>{fn();});};
async function release(kind:string){const i=held.findIndex(x=>x.kind===kind);check(i>=0,'Missing held '+kind);await step(()=>held.splice(i,1)[0].resolve());}
async function fresh(){await step(()=>{mounted=false;render();});await step(()=>held.splice(0).forEach(x=>x.resolve()));response=clone(unknown);saved=[];statusFailure=generateFailure=holdStatus=holdGenerate=false;doc='book.txt';calls.length=0;violations.length=0;await step(()=>{mounted=true;render();});}
const open=()=>step(()=>c.open(blocks[0],'translate'));
const submit=()=>step(()=>{void c.submit();});
const confirm=async()=>{await step(()=>c.setRetryConsent(true));await step(()=>{void c.confirmRetry();});};
const results:{name:string;passed:boolean;error?:string}[]=[];
const scenarios:[string,()=>Promise<void>][]=[
 ['fresh unknown discovered; unchecked/cancel/check never dispatch',async()=>{await open();await submit();equal(c.surface,'recovery','Recovery visible');equal(c.recovery,unknown,'Complete status');equal(count('/generate'),0,'No auto generation');await step(()=>{void c.confirmRetry();});equal(count('/generate'),0,'Consent required');await step(()=>{void c.checkOperation();});equal(count('/status'),2,'Explicit checks only');await step(()=>c.close());equal(c.surface,null,'Cancelled');equal(count('/generate'),0,'Cancel zero generate');}],
 ['consented retry single flight; full source binding and saved success',async()=>{await open();await submit();await step(()=>c.setRetryConsent(true));holdGenerate=true;await step(()=>{void c.confirmRetry();void c.confirmRetry();});equal(count('/generate'),1,'Single flight');const command=calls.find(x=>x.path.endsWith('/generate'))!.body;equal({...command,mutation_id:'<new>'},{doc_name:'book.txt',content_block_id:'block-a',source_language:'en',target_language:'zh',mutation_id:'<new>',retry_operation_id:'translation:old',acknowledge_possible_duplicate_cost:true,expected_content_hash:'hash-a',expected_reading_revision:7},'Exact retry');check(command.mutation_id!=='old','New command');await release('generate');equal(c.data?.translations,[record],'Complete result preserved');equal(c.surface,'saved','Result visible');equal(c.status,'ready','Confirmed');}],
 ['later saved success can be read without retry or charge',async()=>{await open();await submit();response={...unknown,state:'ready',operation_id:null,outcome_uncertain:false,retry_allowed:false,record};await step(()=>{void c.checkOperation();});equal(c.data?.translations,[record],'Saved content');equal(c.surface,'saved','Saved drawer');equal(count('/generate'),0,'Zero generation');}],
 ['lost retry acknowledgment retains exact retry command until result known',async()=>{generateFailure=true;await open();await submit();await confirm();equal(count('/generate'),1,'First explicit retry');const command=clone(calls.find(x=>x.path.endsWith('/generate'))!.body);await step(()=>c.notificationAction());equal(c.surface,'recovery','Check original result');equal(c.retryConsent,false,'New explicit consent');await confirm();equal(calls.filter(x=>x.path.endsWith('/generate'))[1].body,command,'Same retry ID');equal(count('/generate'),2,'No automatic retry');}],
 ['active and stale states prohibit new work; status failure fails closed',async()=>{for(const state of ['claimed','running','partial','stale'] as const){response={...unknown,state,retry_allowed:false,outcome_uncertain:state==='running'};await open();await submit();equal(c.recovery?.state,state,'Formal state');await step(()=>c.setRetryConsent(true));await step(()=>{void c.confirmRetry();});equal(count('/generate'),0,'No active dispatch');await step(()=>c.close());}statusFailure=true;await open();await submit();equal(c.status,'failed','Read error distinct');equal(count('/generate'),0,'No missing fallback');}],
 ['late status success/error and generation cannot reopen or pollute another book',async()=>{for(const fail of [false,true]){statusFailure=fail;holdStatus=true;await open();await submit();const request=calls.filter(x=>x.path.endsWith('/status')).at(-1)!;await step(()=>c.close());check(request.signal?.aborted,'Abort status');await release('status');equal(c.surface,null,'No late reopen');}statusFailure=false;holdStatus=true;await open();await submit();await step(()=>{doc='other.txt';render();});await release('status');equal(c.surface,null,'Book switch fences');doc='book.txt';await step(()=>render());await open();await submit();await step(()=>c.setRetryConsent(true));holdGenerate=true;await step(()=>{void c.confirmRetry();});await step(()=>c.close());await release('generate');equal(c.surface,null,'Late result stays closed');}],
 ['missing permits one ordinary request; existing saved reuse remains zero generation',async()=>{response={...unknown,state:'missing',operation_id:null,outcome_uncertain:false,retry_allowed:false};await open();await step(()=>{void c.submit();void c.submit();});equal(count('/generate'),1,'One ordinary request');const command=calls.find(x=>x.path.endsWith('/generate'))!.body;check(!('retry_operation_id'in command),'No fabricated consent');await step(()=>c.close());saved=[record];await open();await submit();equal(count('/generate'),1,'Saved reuse no new generate');}],
 ['wrong identity/pair/source response never authorizes retry',async()=>{for(const variant of [{...unknown,target:{...target,document_id:'other.txt',doc_name:'other.txt'}},{...unknown,target_language:'fr'},{...unknown,effective_content_hash:'changed'}]){response=variant;await open();await submit();equal(c.status,'failed','Reject response');equal(c.recovery,null,'No recovery authority');await step(()=>c.close());}equal(count('/generate'),0,'No dispatch');}],
];
function Probe(){c=useBlockTranslation({docName:doc,scopeKey:doc,blocks});return <><button onClick={()=>c.open(blocks[0],'translate')}>Open fixture Translate</button><BlockTranslationView controller={c}/><pre id="recovery-state">{JSON.stringify({surface:c.surface,status:c.status,consent:c.retryConsent,recovery:c.recovery,calls:calls.map(({signal,...x})=>x),violations})}</pre></>;}
function Fixture(){const [,update]=useState(0),[running,setRunning]=useState(false);render=()=>update(x=>x+1);const [elapsed,setElapsed]=useState(0);
 async function run(){setRunning(true);results.length=0;Object.assign(globalThis,{IS_REACT_ACT_ENVIRONMENT:true});const start=performance.now();try{for(const [name,test]of scenarios){try{await fresh();await test();equal(violations,[],'Forbidden ports');results.push({name,passed:true});}catch(e){results.push({name,passed:false,error:String(e)});break;}}}finally{await fresh();Object.assign(globalThis,{IS_REACT_ACT_ENVIRONMENT:false});setElapsed(performance.now()-start);setRunning(false);}}
 return <><h1>Translation recovery — fixed JSON only</h1><button disabled={running} onClick={()=>void run()}>Run recovery checks</button><pre id="recovery-checks">{JSON.stringify({running,elapsed,results})}</pre>{mounted&&<Probe/>}</>;}
createRoot(document.getElementById('root')!).render(<StrictMode><ThemeProvider theme={theme}><CssBaseline/><Fixture/></ThemeProvider></StrictMode>);
