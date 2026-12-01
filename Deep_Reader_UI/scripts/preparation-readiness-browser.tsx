/** Opt-in mounted Library with real controllers/services and fixed external JSON only. */
import React, { StrictMode, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { ThemeProvider, CssBaseline } from '@mui/material';
import { MemoryRouter } from 'react-router-dom';
import App from '../src/App';
import { theme } from '../src/theme';
import data from './fixtures/reading-preferences.json';
import { isBook } from '../src/services/ReadingPreferencesService';
import '../src/styles.css';
if (!isBook(data.override_ja)) throw Error('Invalid fixed preference DTO');
let readiness='not_prepared', hold=false;
const calls:string[]=[],errors:string[]=[],releases:(()=>void)[]=[];
function report(){const el=document.getElementById('readiness-records');if(el)el.textContent=JSON.stringify({readiness,calls,errors,pending:releases.length});}
window.fetch=async(input,init)=>{
 const url=new URL(String(input),location.href),body=init?.body?JSON.parse(String(init.body)):null;
 calls.push(`${init?.method||'GET'} ${url.pathname}`);report();
 const json=(value:unknown)=>new Response(JSON.stringify(value),{headers:{'content-type':'application/json','Cache-Control':'no-store'}});
 if(['/api/documents','/api/documents/management'].includes(url.pathname))return json({items:[{doc_name:'book.txt',title:'Preparation fixture',source:'txt',source_type:'txt',source_status:'available',preparation_status:readiness}],total:1});
 if(url.pathname==='/api/documents/reading-preferences/read'&&body.doc_name==='book.txt'){
  if(hold){hold=false;await new Promise<void>(resolve=>{releases.push(resolve);report();});}
  return json(structuredClone(data.override_ja));
 }
 errors.push('Forbidden request: '+url.pathname);report();throw Error(errors.at(-1));
};
window.addEventListener('error',e=>{errors.push(e.message);report();});
window.addEventListener('unhandledrejection',e=>{errors.push(String(e.reason));report();});
function Fixture(){const [,render]=useState(0);return <>
 <aside style={{position:'fixed',bottom:0,left:0,zIndex:2000,background:'white',padding:4}}>
 {['not_prepared','building','failed','ready'].map(value=><button key={value} onClick={()=>{readiness=value;render(n=>n+1);report();}}>{value}</button>)}
 <button onClick={()=>{hold=true;}}>Hold next preference</button>
 <button onClick={()=>{releases.splice(0).forEach(resolve=>resolve());report();}}>Release held preference</button>
 <pre id="readiness-records">{JSON.stringify({readiness,calls,errors,pending:releases.length})}</pre></aside>
 <App/>
 </>;}
createRoot(document.getElementById('root')!).render(<StrictMode><ThemeProvider theme={theme}><CssBaseline/><MemoryRouter><Fixture/></MemoryRouter></ThemeProvider></StrictMode>);
