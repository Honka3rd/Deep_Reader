/** Opt-in real preference hook/view/service; canned API JSON, never a fake eligibility policy. */
import React, { StrictMode, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { ThemeProvider, createTheme } from '@mui/material';
import { useReadingSettingsController } from '../src/features/reading-settings/controller';
import { ReadingSettingsView } from '../src/features/reading-settings/view';
import { isBook, isOptions, isWorkspace, type BookPreferences } from '../src/services/ReadingPreferencesService';
import options from './fixtures/reading-options.json';
import data from './fixtures/reading-preferences.json';
import '../src/styles.css';
const surface=new URLSearchParams(location.search).has('surface'),copy=<T,>(value:T):T=>structuredClone(value);
if(!isOptions(options)||!isWorkspace(data.workspace)||!Object.values(data).filter(v=>'doc_name' in v).every(isBook))throw Error('Invalid fixture DTO');
const initial=data.override_ja as BookPreferences, saved=data.profile_en as BookPreferences;
const calls:unknown[]=[],errors:string[]=[];
let scenario='success',stored=copy(initial),hold:'read'|'save'|null=null;
const pending:{operation:string;release:()=>void}[]=[];
function report(){const node=document.getElementById('settings-records');if(node)node.textContent=JSON.stringify({scenario,calls,errors,stored,pending:pending.map(p=>p.operation)});}
function fail(message:string):never{errors.push(message);report();throw Error(message);}
window.addEventListener('error',e=>{errors.push(e.message);report();});
window.addEventListener('unhandledrejection',e=>{errors.push(String(e.reason));report();});
if(surface)window.fetch=async(input,init)=>{
  const url=String(input),body=init?.body?JSON.parse(String(init.body)):null;
  const path=url.replace(/^\/api/,'');const current=scenario;
  calls.push({path,method:init?.method,cache:init?.cache,body});report();
  const json=(payload:unknown,status=200)=>new Response(JSON.stringify(payload),{status,headers:{'content-type':'application/json','Cache-Control':'no-store'}});
  if(init?.cache!=='no-store')return fail('Missing no-store request');
  if(path==='/reading-preferences/options'&&init?.method==='GET')return json(options);
  if(path==='/reading-preferences/workspace'&&init?.method==='GET')return json(data.workspace);
  if(path==='/documents/reading-preferences/read'&&init?.method==='POST'){
    if(!['book.txt','other.txt'].includes(body?.doc_name))return fail('Unexpected book read');
    const result=body.doc_name==='other.txt'?{...copy(data.normal_en),doc_name:'other.txt'}:copy(stored);
    if(hold==='read'){hold=null;await new Promise<void>(release=>{pending.push({operation:'read',release});report();});}
    return json(current==='malformed-read'?{...result,doc_name:'wrong-book.txt'}:result);
  }
  if(path!=='/documents/reading-preferences/apply'||init?.method!=='POST')return fail('Unexpected API');
  // Independently fixed expected command; no CAS, source or eligibility logic in this mock.
  const {mutation_id,...command}=body;
  if(typeof mutation_id!=='string'||!mutation_id)return fail('Missing mutation ID');
  const expected={doc_name:'book.txt',expected_revision:7,expected_workspace_revision:3,
    selection:{mode_id:'language_learning',version:'1',language_code:'en',scheme_id:'cefr_reading',scheme_version:'1',level_id:'B1'},source_language_override:null};
  if(JSON.stringify(command)!==JSON.stringify(expected))return fail('Unexpected apply command');
  if(hold==='save'){hold=null;await new Promise<void>(release=>{pending.push({operation:'save',release});report();});}
  if(current==='rejected')return json({detail:{kind:'ineligible',code:'preference_settings_invalid',reasons:[{code:'proficiency_language_mismatch',field:'proficiency',message:'The selection does not match the saved profile.'}]}},422);
  if(current==='conflict')return json({detail:{kind:'conflict',code:'preference_revision_conflict'}},409);
  // A canned unknown reply may follow a canned committed value; no transaction algorithm is modeled.
  stored=copy(saved);report();
  if(current==='unknown')return json({detail:{kind:'unknown',code:'preference_commit_unknown',recovery:'read_preferences'}},503);
  if(current==='wrong-selection')return json({...copy(saved),saved_settings:[{mode_id:'language_learning',version:'1',supported:true,selection:{...saved.saved_settings[0].selection!,level_id:'A1'}}]});
  return json(saved);
};
function Surface(){const [owner,setOwner]=useState('book.txt'),[mounted,setMounted]=useState(true);
  const receiver=useRef<(action:string)=>void>(()=>{});
  useEffect(()=>{const onMessage=(e:MessageEvent)=>{if(e.origin!==location.origin)return;const action=String(e.data);
    if(action.startsWith('scenario:')){scenario=action.slice(9);stored=copy(initial);calls.length=0;errors.length=0;report();}
    else if(action==='hold read')hold='read';else if(action==='hold save')hold='save';
    else if(action==='release'){pending.shift()?.release();report();}
    else if(action==='other owner')setOwner('other.txt');else if(action==='book owner')setOwner('book.txt');
    else if(action==='unmount')setMounted(false);else if(action==='mount')setMounted(true);else receiver.current(action);
  };window.addEventListener('message',onMessage);return()=>window.removeEventListener('message',onMessage);},[]);
  return <><h1>Isolated reading preferences</h1><p>Fixed JSON only; owner {owner}.</p>
    {mounted&&<Settings owner={owner} receiver={receiver}/>}<pre id="settings-records">No calls</pre></>;}
function Settings({owner,receiver}:{owner:string;receiver:React.MutableRefObject<(action:string)=>void>}){
  const c=useReadingSettingsController(owner);
  useEffect(()=>{receiver.current=action=>{if(action==='open')c.openBook(owner,'Fixed 中文 book 🌊');if(action==='close')c.close();
    if(action==='duplicate save'){void c.save();void c.save();}};return()=>{receiver.current=()=>{};};});
  return <><button onClick={()=>c.openBook(owner,'Fixed 中文 book 🌊')}>Open reading mode</button>
    <ReadingSettingsView controller={c}/><output id="controller-state">{JSON.stringify({draft:c.draft,book:c.book,canSave:c.canSave,busy:c.busy,recovery:c.recovery,dirty:c.dirty})}</output></>;
}
function Frames(){const [width,setWidth]=useState(1280),frame=useRef<HTMLIFrameElement>(null);
  const post=(action:string)=>frame.current?.contentWindow?.postMessage(action,location.origin);
  return <><button onClick={()=>setWidth(1280)}>Desktop 1280</button><button onClick={()=>setWidth(390)}>Narrow 390</button>
    <label>Scenario<select defaultValue="success" onChange={e=>post(`scenario:${e.target.value}`)}>{['success','rejected','conflict','unknown','wrong-selection','malformed-read'].map(s=><option key={s}>{s}</option>)}</select></label>
    {['open','close','hold read','hold save','duplicate save','release','other owner','book owner','unmount','mount'].map(a=><button key={a} onClick={()=>post(a)}>{a}</button>)}
    <iframe ref={frame} key={width} title="Reading preferences fixture" src="?surface=1" style={{display:'block',width,height:900,border:'1px solid #bbb'}}/></>;
}
createRoot(document.getElementById('root')!).render(<StrictMode><ThemeProvider theme={createTheme()}>{surface?<Surface/>:<Frames/>}</ThemeProvider></StrictMode>);
