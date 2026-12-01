/** Opt-in mounted check: fixed JSON and intercepted API only; not a production entry. */
import React, { StrictMode, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { EnhancementDialog } from '../src/features/structure-enhancement/EnhancementDialog';
import { StructureRepairService } from '../src/services/StructureRepairService';
import { RestClient } from '../src/services/RestClient';
import type { EnhancementPreflightResponse, ReparseDocumentStructureResponse, TocHint } from '../src/types/api';
const surface = new URLSearchParams(location.search).has('surface');
const calls: unknown[] = [], callbacks: unknown[] = [], errors: string[] = [];
let release: (() => void) | undefined, completed = false;
const preflight: EnhancementPreflightResponse = { ready: true, execution_available: true, reason: null, structure_version: 3,
  interaction_count: 2, includes_user_notes: true, cleanup_scope: 'all_document_interactions_and_local_drafts',
  cleanup_condition: 'structure_changed_only', confirmation_token: 'fixture-consent', expires_at: 2100000000,
  capacity: {status:'fits',full_source:true}, ocr_cleanup: {enabled:true,eligibility:'eligible',reason:null,
    scope:'ocr_cleanup_reading_overlay_v1',policy_version:'ocr_cleanup_policy_v1',reading_revision:2,
    invalidation:'generated_interactions_only_if_reading_content_changed',preserves_notes_when_structure_unchanged:true} };
const outcome: ReparseDocumentStructureResponse = { success:true,doc_name:'A.txt',parser_mode:'llm_enhanced',
  change_kind:'titles_only',committed:true,interactions_cleared:false,reading_layout_required:false,structure_version:3,
  phase:'complete',retryable:false,retry_stage:null,review_required:false,pending_review_count:0,
  cleanup:{status:'no_changes',proposed_count:0,applied_count:0,skipped_count:0,reason:null,reading_content_changed:false,reading_revision:2} };
function report(){const node=document.getElementById('enhancement-calls');if(node)node.textContent=JSON.stringify({calls,callbacks,errors});}
function fail(message:string):never {errors.push(message);report();throw Error(message);}
window.addEventListener('error',e=>{errors.push(e.message);report();});
window.addEventListener('unhandledrejection',e=>{errors.push(String(e.reason));report();});
if(surface)window.fetch=async(input,init)=>{
  const url=String(input), body=init?.body?JSON.parse(String(init.body)):null;
  if(!url.startsWith('/api/documents/reparse-structure'))return fail('Unexpected API');
  const status=url.startsWith('/api/documents/reparse-structure/status?');
  const operation=status?'activity':url.endsWith('/preflight')?'preflight':url.endsWith('/result')?'result':url==='/api/documents/reparse-structure'?'enhance':null;
  if(!operation)return fail('Unexpected API path');
  const doc=status?new URL(url,location.origin).searchParams.get('doc_name'):body.doc_name;
  if(!['A.txt','B.txt'].includes(doc))return fail('Unexpected identity');
  calls.push({operation,doc,body});report();
  const json=(value:unknown)=>new Response(JSON.stringify(value),{status:200,headers:{'content-type':'application/json'}});
  if(operation==='activity')return json({doc_name:doc,status:'idle'});
  if(operation==='preflight')return json(preflight);
  if(operation==='result')return json({status:completed?'completed':'running',result:completed?outcome:null,reason:null,retryable:false,durability:'process_local'});
  if(body.confirmation_token!=='fixture-consent'||body.toc_hint!=='present'||!body.allow_ocr_cleanup||!body.discard_interactions)return fail('Unexpected consent payload');
  await new Promise<void>(resolve=>{release=()=>{completed=true;resolve();};});return json(outcome);
};
function Surface(){
  const [open,setOpen]=useState(false),[doc,setDoc]=useState('A.txt'),[hint,setHint]=useState<TocHint>('present'),[version,setVersion]=useState(0);
  const [service]=useState(()=>new StructureRepairService(new RestClient()));
  useEffect(()=>{const receive=(event:MessageEvent)=>{if(event.origin!==location.origin)return;
    if(event.data==='close')setOpen(false);
    if(event.data==='reopen')setOpen(true);
    if(event.data==='B'){setDoc('B.txt');setHint('auto');setOpen(true);}
    if(event.data==='A'){setDoc('A.txt');setHint('absent');setOpen(true);}
    if(event.data==='rerender')setVersion(v=>v+1);
    if(event.data==='release'){release?.();release=undefined;report();}
  };window.addEventListener('message',receive);return()=>window.removeEventListener('message',receive);},[]);
  const callback=(name:string,...args:unknown[])=>{callbacks.push({name,args,version});report();};
  return <><h1>Isolated enhancement</h1><p>Memory JSON only. Current {doc}; callback version {version}.</p>
    <button onClick={()=>setOpen(true)}>Open smart structuring</button>
    <output id="enhancement-calls">No calls yet</output>
    <EnhancementDialog open={open} docName={doc} tocHint={hint} service={service} onClose={()=>setOpen(false)}
      onPrepare={()=>fail('Unexpected raw preparation')}
      onStructureChanged={name=>callback('clear',name)} onPrepareLayout={async name=>{callback('layout',name);}}
      onCommitted={async name=>{callback('committed',name);}} onTitlesChanged={async name=>{callback('titles',name);}}
      onReadingReady={async(name,changed)=>{callback('reading',name,changed);}} />
  </>;
}
function Frames(){const [width,setWidth]=useState(1280);const frame=useRef<HTMLIFrameElement>(null);
  return <><button onClick={()=>setWidth(1280)}>Desktop 1280</button><button onClick={()=>setWidth(390)}>Narrow 390</button>
    {['close','reopen','B','A','rerender','release'].map(action=><button key={action} onClick={()=>frame.current?.contentWindow?.postMessage(action,location.origin)}>{action}</button>)}
    <iframe ref={frame} title="Mounted enhancement fixture" key={width} src="?surface=1" style={{display:'block',width,height:900,border:'1px solid #bbb'}} /></>;
}
createRoot(document.getElementById('root')!).render(<StrictMode>{surface?<Surface/>:<Frames/>}</StrictMode>);
