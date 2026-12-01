/** Opt-in real React/Router/Library adapter fixture. All API traffic is fixed memory JSON. */
import React, { StrictMode, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { MemoryRouter, useLocation, useMatch, useNavigate } from 'react-router-dom';
import { useReaderWorkspace } from '../src/features/reader-workspace/useReaderWorkspace';
import { useFileManagementController } from '../src/features/file-management/controller';
import { TaskLayoutService } from '../src/services/TaskLayoutService';
import { RestClient } from '../src/services/RestClient';
import type { DocumentTaskLayout } from '../src/types/api';
const calls: unknown[] = [], events: unknown[] = [], errors: string[] = [];
let holdNext = false;
const pending: {name:string;signal:AbortSignal|null|undefined;finish:(fail:boolean)=>void}[] = [];
const layout = (name:string):DocumentTaskLayout => ({document_id:`opaque-${name}`,title:name,
  chapters:[{chapter_id:`chapter-${name}`,title:'第一章',sections:[{section_id:`section-${name}`,title:'河流',
    task_units:[{unit_id:`unit-${name}`,title:' 河流 🌊 ',source_section_ids:[`section-${name}`]}]}]}],
  parse_provenance:{effective_parser_mode:'common',requested_parser_mode:'common',fallback_used:false}});
function report(){const node=document.getElementById('records');if(node)node.textContent=JSON.stringify({calls,events,errors,pending:pending.map(p=>({name:p.name,aborted:p.signal?.aborted}))});}
const record=(...args:unknown[])=>{events.push(args);report();};
window.addEventListener('error',e=>{errors.push(e.message);report();});
window.addEventListener('unhandledrejection',e=>{errors.push(String(e.reason));report();});
window.fetch=async(input,init)=>{
  const url=String(input),body=init?.body?JSON.parse(String(init.body)):null;
  calls.push({url,method:init?.method,body});report();
  const json=(value:unknown,status=200)=>new Response(JSON.stringify(value),{status,headers:{'content-type':'application/json'}});
  if(url==='/api/documents/management?limit=200'&&init?.method==='GET')return json({items:['A.txt','B.txt'].map(doc_name=>({
    doc_name,title:doc_name,source:'structured',source_type:'txt',source_filename:doc_name,source_status:'available',preparation_status:'ready'})),total:2,query:null});
  if(url!=='/api/documents/task-layout'||init?.method!=='POST'||!['A.txt','B.txt'].includes(body?.doc_name)
    ||body.refresh_task_units!==false||body.task_unit_split_mode!=='progressive'){
    errors.push('Unexpected API');report();throw Error('Unexpected API');
  }
  if(!holdNext)return json(layout(body.doc_name));
  holdNext=false;
  // Deliberately ignore abort at the external boundary, to exercise real owner/Library fences.
  return new Promise<Response>(resolve=>{pending.push({name:body.doc_name,signal:init?.signal,
    finish:fail=>resolve(fail?json({detail:'fixed failure'},503):json(layout(body.doc_name)))});report();});
};
function Workspace(){
  const navigate=useNavigate(),location=useLocation(),route=useMatch('/documents/:doc/*')?.params.doc||'';
  const [draft,setDraft]=useState('保留草稿 🌊\nSecond line'),[dirty,setDirty]=useState(false),[version,setVersion]=useState(0);
  const [port]=useState(()=>new TaskLayoutService(new RestClient()));
  const library=useFileManagementController();
  const {owner,snapshot}=useReaderWorkspace(port,{
    confirmNavigation:()=>{record('guard',dirty,version);return !dirty;},
    resetPresentation:name=>{record('reset',name,version);setDraft('');setDirty(false);},
    navigate:(path,replace)=>{record('navigate',path,replace,version);navigate(path,{replace});},
    notifyError:message=>record('notification',message,version),
    recordRecent:name=>{record('recent',name,version);library.recordRecentDocument(name);},
    managedOpened:()=>{record('library-close',version);library.closeLibrary();}
  },route);
  return <main><h1>Reader workspace</h1><p>Real owner, React StrictMode and MemoryRouter. Fixed API JSON only.</p>
    <nav aria-label="Fixture navigation"><button onClick={()=>void owner.open('A.txt',{navigate:true})}>Open A</button>
      <button onClick={()=>void owner.open('B.txt',{navigate:true})}>Open B</button>
      <button onClick={()=>navigate('/documents/B.txt')}>Route B</button><button onClick={()=>navigate('/')}>Root</button>
      <button onClick={()=>void owner.refresh(owner.currentName,'titles').catch(e=>record('refresh-rejected',String(e)))}>Refresh titles</button>
      <button onClick={()=>setVersion(v=>v+1)}>Update callbacks</button></nav>
    <label>Draft<textarea value={draft} onChange={e=>{setDraft(e.target.value);setDirty(true);}}/></label>
    <label><input type="checkbox" checked={dirty} onChange={e=>setDirty(e.target.checked)}/>Refuse draft navigation</label>
    <button onClick={library.openLibrary}>Open Library</button>
    {library.open&&<section aria-label="Library"><button onClick={library.closeLibrary}>Close Library</button>
      {['A.txt','B.txt'].map(name=><button key={name} disabled={!library.canOpenDocument(name)}
        onClick={()=>void owner.openManaged(name,library.validateDocumentOpen)}>Library {name}</button>)}
      <p>Library error: {library.openError}; opening: {library.openingDocName}; prepare offered: {Boolean(library.prepareState?.item).toString()}</p></section>}
    <pre id="state">{JSON.stringify({route:location.pathname,doc:snapshot.docName,status:snapshot.status,error:snapshot.error,
      title:snapshot.layout?.title,chapter:snapshot.layout?.chapters?.[0].chapter_id,layoutUsable:snapshot.layoutUsable,
      draft,dirty,version,recent:library.recentItems},null,2)}</pre></main>;
}
function Harness(){const [mounted,setMounted]=useState(true);return <>
  <button onClick={()=>{holdNext=true;record('hold-next');}}>Hold next layout</button>
  <button onClick={()=>{pending.shift()?.finish(false);report();}}>Release oldest success</button>
  <button onClick={()=>{pending.shift()?.finish(true);report();}}>Release oldest error</button>
  <button onClick={()=>setMounted(v=>!v)}>{mounted?'Unmount workspace':'Mount workspace'}</button>
  {mounted&&<MemoryRouter><Workspace/></MemoryRouter>}<pre id="records">No requests</pre></>;}
createRoot(document.getElementById('root')!).render(<StrictMode><Harness/></StrictMode>);
