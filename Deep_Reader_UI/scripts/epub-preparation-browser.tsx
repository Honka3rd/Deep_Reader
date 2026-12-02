/** Opt-in StrictMode hook + real services/control, fixed JSON only, no backend. */
import React, {act, StrictMode, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {ThemeProvider} from '@mui/material';
import {theme} from '../src/theme';
import {useFileManagementController} from '../src/features/file-management/controller';
import {EpubModeControl} from '../src/features/file-management/EpubModeControl';
import type {DocumentManagementItem, EpubExtractionMode, PreparedTaskLayout} from '../src/types/api';
const item:DocumentManagementItem={docName:'A.epub',title:'中文 🌊',sourceType:'epub',sourceStatus:'available',preparationStatus:'not_prepared'};
const layout=(mode:EpubExtractionMode):PreparedTaskLayout=>({document_id:'A.epub',title:'中文 🌊',chapters:[],epub_extraction:{requested_mode:mode,effective_mode:mode,provenance:'applied'}});
const calls:{path:string;body:unknown;signal?:AbortSignal|null}[]=[],violations:string[]=[];
let capBodyDone:Promise<void>=Promise.resolve();
let capAvailable=true,capHold=false,capReject=false,releaseCap:()=>void=()=>{};
let hold=false,fail=false,release:()=>void=()=>{},onDispatch:()=>void=()=>{};
window.fetch=async(input,init)=>{
 const path=new URL(String(input),location.href).pathname;
 const body=init?.body instanceof FormData ? {filename:(init.body.get('file') as File)?.name,policy:init.body.get('conflict_policy')} : init?.body?JSON.parse(String(init.body)):null;
 calls.push({path,body,signal:init?.signal});
 const json=(value:unknown,status=200)=>new Response(JSON.stringify(value),{status,headers:{'content-type':'application/json'}});
 if(path==='/api/documents/preparation-capabilities') {
  const value={epub:{native:{available:true,reason:null},image_transcription:{available:capAvailable,reason:capAvailable?null:'feature_unavailable'}}};
  if(capHold)return new Promise<Response>((resolve,reject)=>{releaseCap=()=>capReject?reject(Error('late failure')):resolve(json(value));});
  const reply=json(value), parse=reply.json.bind(reply);
  capBodyDone=new Promise<void>(resolve=>{reply.json=async()=>{try{return await parse();}finally{resolve();}};});
  return reply;
 }
 if(path==='/api/documents/management')return json({items:[{doc_name:'A.epub',title:'中文 🌊',source_type:'epub',source_status:'available',preparation_status:'not_prepared'}],total:1,query:null});
 if(path==='/api/documents/upload')return json({doc_name:'A.epub',source_filename:'A.epub',source_type:'epub',source_size_bytes:4,source_status:'uploaded',preparation_status:'not_prepared',conflict_policy:'reject',reason:null},201);
 if(path==='/api/documents/task-layout')return json({detail:'not prepared'},404);
 if(path==='/api/documents/prepare-task-layout'){
  const reply=fail?json({detail:'epub_image_transcription_unavailable'},400):json(layout(body.epub_extraction_mode));
  const pending=hold?new Promise<Response>(resolve=>{release=()=>resolve(reply);}):Promise.resolve(reply);
  onDispatch();return pending;
 }
 violations.push(path);throw Error('Forbidden external request');
};
let c:ReturnType<typeof useFileManagementController>,render:()=>void,mounted=true;
const check=(ok:unknown,message:string)=>{if(!ok)throw Error(message);};
const step=async(fn:()=>unknown)=>{await act(async()=>{await fn();});};
function Probe(){c=useFileManagementController();return <><EpubModeControl capability={c.epubCapability} value={c.prepareState?.epubMode||'native'} disabled={c.prepareState?.status==='loading'} onChange={c.changePrepareEpubMode}/><pre id="epub-state">{JSON.stringify({prepare:c.prepareState,upload:c.uploadResult,canOpen:c.canOpenDocument('A.epub')})}</pre></>;}
async function fresh(){await step(()=>{mounted=false;render();});hold=false;fail=false;capAvailable=true;capHold=false;capReject=false;calls.length=0;violations.length=0;await step(()=>{mounted=true;render();});await step(()=>c.openLibrary());calls.length=0;}
const results:{name:string;passed:boolean;error?:string}[]=[];
const modeLockScenarios:[string,()=>Promise<void>][] = [false, true].flatMap(busy =>
 [false, true].map(available => [`mode controls busy=${busy}, capability=${available}`, async()=>{
  const host=document.createElement('div');document.body.appendChild(host);
  const root=createRoot(host), selections:EpubExtractionMode[]=[];
  try {
   await step(()=>root.render(<StrictMode><ThemeProvider theme={theme}><EpubModeControl
    value="native" disabled={busy} capability={{status:'ready',feature:available
     ?{available:true,reason:null}:{available:false,reason:'feature_unavailable'}}}
    onChange={mode=>selections.push(mode)}/></ThemeProvider></StrictMode>));
   const native=host.querySelector<HTMLButtonElement>('button[value="native"]')!;
   const image=host.querySelector<HTMLButtonElement>('button[value="image_transcription"]')!;
   check(native.disabled===busy,'Native respects operation lock');
   check(image.disabled===(busy||!available),'Image composes operation lock and availability');
   await step(()=>{native.click();image.click();});
   check(JSON.stringify(selections)===JSON.stringify(!busy&&available?['image_transcription']:[]),
    'Only unlocked available image click emits one selection; busy clicks emit none');
  } finally {await step(()=>root.unmount());host.remove();}
 }] as [string,()=>Promise<void>])
);
const scenarios:[string,()=>Promise<void>][]=[
 ...modeLockScenarios,
 ['native EPUB is explicit, prepared readiness uses confirmed response',async()=>{
  await step(()=>c.requestPrepareDocument(item));check(c.prepareState?.epubMode==='native','Native initial');
  check(!c.canOpenDocument('A.epub'),'No preferences/open before ready');
  await step(()=>c.prepareExistingDocument());check(c.prepareState?.readerReady,'Ready');
  check(calls.filter(x=>x.path.endsWith('prepare-task-layout')).length===1,'One prepare only');check((calls.find(x=>x.path.endsWith('prepare-task-layout'))!.body as {epub_extraction_mode:string}).epub_extraction_mode==='native','Native payload');
 }],
 ['actual MUI mode click sends vision; capability rejection stays not ready',async()=>{
  await step(()=>c.requestPrepareDocument(item));
  await step(()=>capBodyDone); // Wait for the fixed transport body, not a timer.
  await step(()=>document.querySelector<HTMLButtonElement>('button[value="image_transcription"]')!.click());
  check(c.prepareState?.epubMode==='image_transcription','MUI event selects vision '+JSON.stringify({cap:c.epubCapability,calls}));fail=true;
  await step(()=>c.prepareExistingDocument());check(c.prepareState?.status==='error'&&!c.prepareState.readerReady,'Refused');
  check(c.prepareState?.message.includes('epub_image_transcription_unavailable'),'Reason preserved');
  check(!c.canOpenDocument('A.epub'),'Still not open');
  check(JSON.stringify(calls.map(x=>x.path))===JSON.stringify(['/api/documents/preparation-capabilities','/api/documents/prepare-task-layout','/api/documents/task-layout','/api/documents/management']),'One explicit prepare + readonly recovery, no preferences');
 }],
 ['upload cancellation fences late EPUB success from next draft',async()=>{
  await step(()=>c.selectUploadFile(new File(['tiny'],'A.epub',{type:'application/epub+zip'})));
  await step(()=>capBodyDone);
  await step(()=>c.changeUploadEpubMode('image_transcription'));
  hold=true;const dispatched=new Promise<void>(resolve=>{onDispatch=resolve;});
  await step(async()=>{await c.uploadSelectedFile();await dispatched;});
  const request=calls.find(x=>x.path.endsWith('prepare-task-layout'))!;
  check((request.body as {epub_extraction_mode:string}).epub_extraction_mode==='image_transcription','Original mode');
  check(!c.canOpenDocument('A.epub'),'Pending blocked');
  await step(()=>c.cancelUploadedPreparation());check(request.signal?.aborted,'Owned signal aborted');
  await step(()=>c.selectUploadFile(new File(['next'],'B.epub',{type:'application/epub+zip'})));
  await step(release);check(c.uploadDraft?.fileName==='B.epub'&&c.uploadResult===null,'Old success cannot replace next draft');
  check(calls.filter(x=>x.path.endsWith('prepare-task-layout')).length===1,'No resubmit');
 }],
 ['unmount fences held preparation and leaves a fresh owner',async()=>{
  await step(()=>c.selectUploadFile(new File(['tiny'],'A.epub',{type:'application/epub+zip'})));
  hold=true;const dispatched=new Promise<void>(resolve=>{onDispatch=resolve;});
  await step(async()=>{await c.uploadSelectedFile();await dispatched;});
  const signal=calls.find(x=>x.path.endsWith('prepare-task-layout'))?.signal;
  await step(()=>{mounted=false;render();});check(signal?.aborted,'Unmount aborts');
  await step(()=>{mounted=true;render();});await step(release);
  check(c.uploadResult===null&&c.uploadDraft===null,'No old result');
 }],
 ['unavailable capability disables only optional mode, with functional labels and no dispatch',async()=>{
  capAvailable=false;await step(()=>c.requestPrepareDocument(item));await step(()=>capBodyDone);
  const button=document.querySelector<HTMLButtonElement>('button[value="image_transcription"]')!;
  check(button.disabled&&button.textContent==='辨識圖片中的文字','Functional optional control disabled');
  check(document.querySelector('button[value="native"]')?.textContent==='擷取文字','Default functional label');
  await step(()=>{button.click();c.changePrepareEpubMode('image_transcription');});
  check(c.prepareState?.epubMode==='native','No fallback selection or unsupported mutation');
  check(calls.length===1&&calls[0].path.endsWith('preparation-capabilities'),'Read only');
  check(!document.body.textContent?.includes('Gemini'),'No vendor instructions');
 }],
 ['close and reopen before old capability success cannot enable a newer unavailable target',async()=>{
  capHold=true;await step(()=>c.requestPrepareDocument(item));
  const old=calls.find(x=>x.path.endsWith('preparation-capabilities'))!;
  const finish=releaseCap;
  await step(()=>c.closeLibrary());check(old.signal?.aborted,'Close aborts capability read');
  capHold=false;capAvailable=false;await step(()=>c.openLibrary());
  await step(()=>c.requestPrepareDocument({...item,docName:'B.epub'}));await step(()=>capBodyDone);
  await step(finish);
  check(c.epubCapability.status==='ready'&&!c.epubCapability.feature?.available,'Old true ignored');
  check(c.prepareState?.item.docName==='B.epub','Target retained');
  check(!calls.some(x=>x.path.endsWith('prepare-task-layout')),'Zero prepares');
 }],
 ['late capability rejection and unmount cannot erase replacement availability',async()=>{
  capHold=true;await step(()=>c.requestPrepareDocument(item));
  const old=calls.find(x=>x.path.endsWith('preparation-capabilities'))!;const finish=releaseCap;
  capHold=false;await step(()=>c.requestPrepareDocument({...item,docName:'B.epub'}));await step(()=>capBodyDone);
  check(old.signal?.aborted,'Target replacement aborts');capReject=true;await step(finish);
  check(c.epubCapability.status==='ready'&&c.epubCapability.feature?.available,'New availability retained');
  capHold=true;await step(()=>c.requestPrepareDocument(item));const last=calls.at(-1)!;const finishUnmount=releaseCap;
  await step(()=>{mounted=false;render();});check(last.signal?.aborted,'Unmount aborts read');
  await step(finishUnmount);await step(()=>{mounted=true;render();});
  check(c.epubCapability.status==='loading'&&c.prepareState===null,'No resurrection');
 }],

];
function Fixture(){const [,update]=useState(0);render=()=>update(n=>n+1);const [running,setRunning]=useState(false),[elapsed,setElapsed]=useState(0);
 async function run(){setRunning(true);results.length=0;Object.assign(globalThis,{IS_REACT_ACT_ENVIRONMENT:true});const start=performance.now();try{for(const [name,test]of scenarios){try{await fresh();await test();check(!violations.length,'Forbidden ports');results.push({name,passed:true});}catch(e){results.push({name,passed:false,error:String(e)});break;}}}finally{await fresh();setElapsed(performance.now()-start);Object.assign(globalThis,{IS_REACT_ACT_ENVIRONMENT:false});setRunning(false);}}
 return <><h1>EPUB preparation — memory JSON</h1><button onClick={()=>{c.openLibrary();c.requestPrepareDocument(item);}}>Open EPUB options</button><button disabled={running} onClick={()=>void run()}>Run EPUB checks</button><pre id="epub-checks">{JSON.stringify({running,elapsed,results})}</pre>{mounted&&<Probe/>}</>;}
createRoot(document.getElementById('root')!).render(<StrictMode><ThemeProvider theme={theme}><Fixture/></ThemeProvider></StrictMode>);
