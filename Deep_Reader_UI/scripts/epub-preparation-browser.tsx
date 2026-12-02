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
let hold=false,fail=false,release:()=>void=()=>{},onDispatch:()=>void=()=>{};
window.fetch=async(input,init)=>{
 const path=new URL(String(input),location.href).pathname;
 const body=init?.body instanceof FormData ? {filename:(init.body.get('file') as File)?.name,policy:init.body.get('conflict_policy')} : init?.body?JSON.parse(String(init.body)):null;
 calls.push({path,body,signal:init?.signal});
 const json=(value:unknown,status=200)=>new Response(JSON.stringify(value),{status,headers:{'content-type':'application/json'}});
 if(path==='/api/documents/management')return json({items:[{doc_name:'A.epub',title:'中文 🌊',source_type:'epub',source_status:'available',preparation_status:'not_prepared'}],total:1,query:null});
 if(path==='/api/documents/upload')return json({doc_name:'A.epub',source_filename:'A.epub',source_type:'epub',source_size_bytes:4,source_status:'uploaded',preparation_status:'not_prepared',conflict_policy:'reject',reason:null},201);
 if(path==='/api/documents/task-layout')return json({detail:'not prepared'},404);
 if(path==='/api/documents/prepare-task-layout'){
  const reply=fail?json({detail:'epub_vision_capability_unavailable'},400):json(layout(body.epub_extraction_mode));
  const pending=hold?new Promise<Response>(resolve=>{release=()=>resolve(reply);}):Promise.resolve(reply);
  onDispatch();return pending;
 }
 violations.push(path);throw Error('Forbidden external request');
};
let c:ReturnType<typeof useFileManagementController>,render:()=>void,mounted=true;
const check=(ok:unknown,message:string)=>{if(!ok)throw Error(message);};
const step=async(fn:()=>unknown)=>{await act(async()=>{await fn();});};
function Probe(){c=useFileManagementController();return <><EpubModeControl value={c.prepareState?.epubMode||'native'} disabled={c.prepareState?.status==='loading'} onChange={c.changePrepareEpubMode}/><pre id="epub-state">{JSON.stringify({prepare:c.prepareState,upload:c.uploadResult,canOpen:c.canOpenDocument('A.epub')})}</pre></>;}
async function fresh(){await step(()=>{mounted=false;render();});hold=false;fail=false;calls.length=0;violations.length=0;await step(()=>{mounted=true;render();});}
const results:{name:string;passed:boolean;error?:string}[]=[];
const scenarios:[string,()=>Promise<void>][]=[
 ['native EPUB is explicit, prepared readiness uses confirmed response',async()=>{
  await step(()=>c.requestPrepareDocument(item));check(c.prepareState?.epubMode==='native','Native initial');
  check(!c.canOpenDocument('A.epub'),'No preferences/open before ready');
  await step(()=>c.prepareExistingDocument());check(c.prepareState?.readerReady,'Ready');
  check(calls.length===1,'One prepare only');check((calls[0].body as {epub_extraction_mode:string}).epub_extraction_mode==='native','Native payload');
 }],
 ['actual MUI mode click sends vision; capability rejection stays not ready',async()=>{
  await step(()=>c.requestPrepareDocument(item));
  await step(()=>document.querySelector<HTMLButtonElement>('button[value="gemini_vision"]')!.click());
  check(c.prepareState?.epubMode==='gemini_vision','MUI event selects vision');fail=true;
  await step(()=>c.prepareExistingDocument());check(c.prepareState?.status==='error'&&!c.prepareState.readerReady,'Refused');
  check(c.prepareState?.message.includes('epub_vision_capability_unavailable'),'Reason preserved');
  check(!c.canOpenDocument('A.epub'),'Still not open');
  check(JSON.stringify(calls.map(x=>x.path))===JSON.stringify(['/api/documents/prepare-task-layout','/api/documents/task-layout']),'One explicit prepare + readonly recovery, no preferences');
 }],
 ['upload cancellation fences late EPUB success from next draft',async()=>{
  await step(()=>c.selectUploadFile(new File(['tiny'],'A.epub',{type:'application/epub+zip'})));
  await step(()=>c.changeUploadEpubMode('gemini_vision'));
  hold=true;const dispatched=new Promise<void>(resolve=>{onDispatch=resolve;});
  await step(async()=>{await c.uploadSelectedFile();await dispatched;});
  const request=calls.find(x=>x.path.endsWith('prepare-task-layout'))!;
  check((request.body as {epub_extraction_mode:string}).epub_extraction_mode==='gemini_vision','Original mode');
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
  const signal=calls.at(-1)?.signal;
  await step(()=>{mounted=false;render();});check(signal?.aborted,'Unmount aborts');
  await step(()=>{mounted=true;render();});await step(release);
  check(c.uploadResult===null&&c.uploadDraft===null,'No old result');
 }],
];
function Fixture(){const [,update]=useState(0);render=()=>update(n=>n+1);const [running,setRunning]=useState(false),[elapsed,setElapsed]=useState(0);
 async function run(){setRunning(true);results.length=0;Object.assign(globalThis,{IS_REACT_ACT_ENVIRONMENT:true});const start=performance.now();try{for(const [name,test]of scenarios){try{await fresh();await test();check(!violations.length,'Forbidden ports');results.push({name,passed:true});}catch(e){results.push({name,passed:false,error:String(e)});break;}}}finally{await fresh();setElapsed(performance.now()-start);Object.assign(globalThis,{IS_REACT_ACT_ENVIRONMENT:false});setRunning(false);}}
 return <><h1>EPUB preparation — memory JSON</h1><button disabled={running} onClick={()=>void run()}>Run EPUB checks</button><pre id="epub-checks">{JSON.stringify({running,elapsed,results})}</pre>{mounted&&<Probe/>}</>;}
createRoot(document.getElementById('root')!).render(<StrictMode><ThemeProvider theme={theme}><Fixture/></ThemeProvider></StrictMode>);
