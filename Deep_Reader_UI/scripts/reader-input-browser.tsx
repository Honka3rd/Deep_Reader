// Opt-in mounted production components; fixed data, no network or business simulation.
import React,{StrictMode,useEffect,useRef,useState} from 'react';
import {createRoot} from 'react-dom/client';
import {flushSync} from 'react-dom';
import {ThemeProvider,createTheme} from '@mui/material';
import {HierarchyNavigationView} from '../src/features/hierarchy-navigation/view';
import {ReaderContentView} from '../src/features/reader-content/view';
import {ReaderWorkspace} from '../src/shared/components/ReaderWorkspace';
import type {DocumentTaskLayout,SectionSelection} from '../src/types/api';
import type {ReaderContentGroup} from '../src/features/reader-content/model';
import '../src/styles.css';
const layouts:DocumentTaskLayout[]=[
 {document_id:'A.txt',title:'Same 中文 title',chapters:[
  {chapter_id:'a-ch',title:'Same chapter',sections:[{section_id:'a-s1',title:'Same section',task_units:[{unit_id:'a-u1'}]},{section_id:'a-empty',title:'Empty section',task_units:[]}]},
  {chapter_id:'a-merged',title:'Same chapter',sections:[{section_id:'a-s2',title:'Same section',task_units:[{unit_id:'a-u2'}]}]}]},
 {document_id:'B.txt',title:'Same 中文 title',chapters:[
  {chapter_id:'b-ch',title:'Same chapter',sections:[{section_id:'b-s1',title:'Same section',task_units:[{unit_id:'b-u1'}]},{section_id:'b-empty',title:'Empty section',task_units:[]}]},
  {chapter_id:'b-merged',title:'Same chapter',sections:[{section_id:'b-s2',title:'Same section',task_units:[{unit_id:'b-u2'}]}]}]},
];
function selection(layout:DocumentTaskLayout):SectionSelection {const chapter=layout.chapters![0],section=chapter.sections![0];return {chapter,section,taskUnits:section.task_units!};}
function groups(layout:DocumentTaskLayout,s:SectionSelection):ReaderContentGroup[]{return [{taskUnitId:s.taskUnits[0].unit_id,chapterId:s.chapter.chapter_id,sectionId:s.section.section_id,title:'Same unit',blocks:[
 {block_id:'block-1',content:'中文 🌊 first.\nOriginal whitespace.',block_type:'paragraph',metadata:{source_hash:'fixture-source'},ownerContext:{documentId:layout.document_id,chapterId:s.chapter.chapter_id,sectionId:s.section.section_id,taskUnitId:s.taskUnits[0].unit_id,sourceHash:'fixture-source'}},
 {block_id:'block-2',content:'Second short block.',block_type:'paragraph',metadata:{source_hash:'fixture-source'},ownerContext:{documentId:layout.document_id,chapterId:s.chapter.chapter_id,sectionId:s.section.section_id,taskUnitId:s.taskUnits[0].unit_id,sourceHash:'fixture-source'}},
]}];}
const calls:unknown[]=[],errors:string[]=[],pointer:unknown[]=[];
function report(){const el=document.getElementById('input-records');if(el)el.textContent=JSON.stringify({calls,errors,pointer});}
window.fetch=async()=>{errors.push('Unexpected fetch');report();throw Error('Unexpected fetch');};
window.addEventListener('error',e=>{errors.push(e.message);report();});
window.addEventListener('unhandledrejection',e=>{errors.push(String(e.reason));report();});
function log(value:unknown){calls.push(value);report();}
function Surface(){const [layout,setLayout]=useState(layouts[0]),[selected,setSelected]=useState(selection(layouts[0]));
 const [content,setContent]=useState(groups(layouts[0],selected)),[mounted,setMounted]=useState(true);
 const blocks=content.flatMap(g=>g.blocks); // Stable prop is provided below via group blocks.
 const receiver=useRef<(action:string)=>void>(()=>{});
 const observeHeld=useRef<(()=>void)|null>(null);
 receiver.current=async action=>{
  if(action==='Switch document'){const next=layout.document_id==='A.txt'?layouts[1]:layouts[0],s=selection(next);setLayout(next);setSelected(s);setContent(groups(next,s));}
  if(action==='Replace layout')setLayout(structuredClone(layout));
  if(action==='Remove target'){setLayout({...layout,chapters:layout.chapters?.filter(c=>c!==selected.chapter)});setContent([]);}
  if(action==='Replace blocks')setContent(structuredClone(content));
  if(action==='Unmount')setMounted(false);if(action==='Mount')setMounted(true);
  if(action==='Clear records'){calls.length=0;errors.length=0;pointer.length=0;report();}
  if(action==='Hold pointer for breakpoint'){
   const el=document.querySelector<HTMLElement>('.reader-pane-resizer');if(!el)return;
   observeHeld.current?.();
   const originals=[el.setPointerCapture,el.hasPointerCapture,el.releasePointerCapture] as const;const captured=new Set<number>();
   el.setPointerCapture=id=>{captured.add(id);};el.hasPointerCapture=id=>captured.has(id);el.releasePointerCapture=id=>{captured.delete(id);};
   flushSync(()=>el.dispatchEvent(new PointerEvent('pointerdown',{bubbles:true,pointerId:31,clientX:400,isPrimary:true,button:0})));
   pointer.push({phase:'held-before-breakpoint',dragging:!!document.querySelector('.reader-workspace-resizing'),capture:[...captured]});report();
   observeHeld.current=()=>{pointer.push({phase:'after-breakpoint',dragging:!!document.querySelector('.reader-workspace-resizing'),capture:[...captured],dividerDisplay:getComputedStyle(el.parentElement!).display});[el.setPointerCapture,el.hasPointerCapture,el.releasePointerCapture]=originals;observeHeld.current=null;report();};
  }
  if(action==='Observe breakpoint cleanup')observeHeld.current?.();
  if(action==='Synthetic pointer isolation'){
   const el=document.querySelector<HTMLElement>('.reader-pane-resizer');if(!el)return;
   // Only the capture port is substituted: synthetic pointers are not browser-active pointers.
   const originals=[el.setPointerCapture,el.hasPointerCapture,el.releasePointerCapture] as const;const captured=new Set<number>();
   el.setPointerCapture=id=>{captured.add(id);};el.hasPointerCapture=id=>captured.has(id);el.releasePointerCapture=id=>{captured.delete(id);};
   const emit=async(type:string,id:number,x:number,primary=true,button=0)=>{
    flushSync(()=>el.dispatchEvent(new PointerEvent(type,{bubbles:true,pointerId:id,clientX:x,isPrimary:primary,button})));
    // Continuous React events may commit after dispatch; observe the next paint, not a timer.
    await new Promise<void>(resolve=>requestAnimationFrame(()=>resolve()));
   };
   const record=(phase:string)=>pointer.push({phase,width:Number(el.getAttribute('aria-valuenow')),dragging:!!document.querySelector('.reader-workspace-resizing'),capture:[...captured]});
   try{record('initial');await emit('pointerdown',21,400);await emit('pointermove',21,450);record('moved');await emit('pointerdown',22,600);await emit('pointermove',22,900);await emit('pointerup',22,900);record('foreign');await emit('pointermove',21,470);record('continued');await emit('pointercancel',21,470);record('cancelled');await emit('pointermove',21,700);record('late');await emit('pointerdown',23,400);await emit('lostpointercapture',24,400);record('foreign-lost');await emit('lostpointercapture',23,400);record('lost');await emit('pointerdown',25,400);flushSync(()=>setMounted(false));pointer.push({phase:'unmounted',capture:[...captured]});}
   finally{[el.setPointerCapture,el.hasPointerCapture,el.releasePointerCapture]=originals;report();}
  }
 };
 useEffect(()=>{const receive=(e:MessageEvent)=>{if(e.origin===location.origin)receiver.current(String(e.data));};window.addEventListener('message',receive);return()=>window.removeEventListener('message',receive);},[]);
 return <div className="app-shell" style={{height:"100dvh"}}><div style={{height:30}}>Document: {layout.document_id} — fixture only</div>{mounted&&<ReaderWorkspace>
  <aside id="document-hierarchy-pane" className="navigation-pane" aria-label="Document hierarchy"><HierarchyNavigationView layout={layout} selectedSectionId={selected.section.section_id} status="success" error=""
   onSelectSection={s=>{log({action:'read',doc:layout.document_id,chapter:s.chapter.chapter_id,section:s.section.section_id,units:s.taskUnits.map(u=>u.unit_id)});setSelected(s);setContent(groups(layout,s));}}
   onSelectDocumentInteraction={kind=>log({action:kind,doc:layout.document_id,level:'document'})}
   onSelectChapterInteraction={(c,kind)=>log({action:kind,doc:layout.document_id,level:'chapter',id:c.chapter_id})}
   onSelectSectionInteraction={(c,s,kind)=>log({action:kind,doc:layout.document_id,level:'section',chapter:c.chapter_id,id:s.section_id})}/></aside>
  <section className="content-pane"><ReaderContentView layoutStatus="success" contentStatus="success" selectedSection={selected} contentGroups={content} contentBlocks={content[0]?.blocks??blocks} error=""
   onSelectTaskUnitInteraction={(s,g,kind)=>log({action:kind,doc:layout.document_id,level:'task_unit',section:s.section.section_id,id:g.taskUnitId})}
   onSelectContentBlockInteraction={(s,b,kind)=>log({action:kind,doc:b.ownerContext.documentId,level:'content_block',section:s.section.section_id,id:b.block_id,source:b.ownerContext.sourceHash})}/></section>
 </ReaderWorkspace>}<pre id="input-records" style={{fontSize:10,maxHeight:80,overflow:"auto",flexShrink:0}}>No calls</pre></div>;
}
function Frames(){const [width,setWidth]=useState(1280),frame=useRef<HTMLIFrameElement>(null);const post=(s:string)=>frame.current?.contentWindow?.postMessage(s,location.origin);
 return <><button onClick={()=>setWidth(1280)}>Desktop</button><button onClick={()=>setWidth(390)}>Narrow</button>
 {['Switch document','Replace layout','Remove target','Replace blocks','Synthetic pointer isolation','Hold pointer for breakpoint','Observe breakpoint cleanup','Unmount','Mount','Clear records'].map(s=><button key={s} onClick={()=>post(s)}>{s}</button>)}
 <iframe ref={frame} title="Reader input fixture" src="?surface=1" style={{display:'block',width,height:900,border:'1px solid #ccc'}}/></>;
}
createRoot(document.getElementById('root')!).render(<StrictMode><ThemeProvider theme={createTheme()}>{location.search?<Surface/>:<Frames/>}</ThemeProvider></StrictMode>);
