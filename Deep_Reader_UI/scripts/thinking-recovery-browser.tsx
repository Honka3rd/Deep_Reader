/** Opt-in actual hook/view/service: fixed JSON transport, never a real API. */
import React, {act, StrictMode, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {CssBaseline, ThemeProvider} from '@mui/material';
import {theme} from '../src/theme';
import {useReadingInteractionMenuController} from '../src/features/reading-interactions/controller';
import {CriticalThinkingDrawerCommands, CriticalThinkingDrawerContent, ReadingInteractionsView} from '../src/features/reading-interactions/view';
import {toReadingInteractionTargetRequest, type ReadingInteractionTarget} from '../src/features/reading-interactions/model';
import {ReadingInteractionService} from '../src/services/ReadingInteractionService';
import {RestClient} from '../src/services/RestClient';
import type {CriticalThinkingSessionResponse} from '../src/types/api';
import '../src/styles.css';
const clone=<T,>(x:T):T=>structuredClone(x);
const A:ReadingInteractionTarget={docName:'book.txt',documentId:'book.txt',targetLevel:'chapter',chapterId:'ch-1',displayTitle:'River',breadcrumb:['River']};
const B:ReadingInteractionTarget={...A,docName:'other.txt',documentId:'other.txt'};
const question='How does care change the community?',answer='彼此照顧。\n🌊';
function response(status: 'question_generated'|'answer_submitted'|'evaluation_failed'|'completed',doc='book.txt'):CriticalThinkingSessionResponse {
 return {envelope:{target:{doc_name:doc,document_id:doc,target_type:'chapter',target_id:'ch-1',chapter_id:'ch-1'},interaction_type:'critical_thinking_session',status,session_id:'session-1'},payload:{question,submitted_answer:status==='question_generated'?null:answer,evaluation:status==='completed'?{feedback:'Care connects people.',score:4,suggested_refinement:null}:null,retry_eligible:status==='evaluation_failed'||status==='answer_submitted',session_revision:status==='completed'?'revision-3':'revision-2',retry_requires_confirmation:status==='answer_submitted'}};
}
let readReply=response('answer_submitted'),writeReply=response('completed'),failure='',hold='';
const calls:{action:string;body:Record<string,unknown>;signal?:AbortSignal|null}[]=[],violations:string[]=[],notices:string[]=[],saved:string[]=[],outcomes:string[]=[];
const held:{resolve:()=>void;reject:()=>void}[]=[];
const service=new ReadingInteractionService(new RestClient());
window.fetch=async(input,init)=>{
 const action=String(input).split('/').pop()!;
 if(!String(input).startsWith('/api/documents/reading-interactions/critical-thinking/')||!['read','submit-answer','retry-evaluation'].includes(action)) {violations.push(String(input));throw Error('Forbidden external port');}
 calls.push({action,body:JSON.parse(String(init?.body)),signal:init?.signal});
 const body=clone(action==='read'?readReply:writeReply);
 const make=()=>new Response(JSON.stringify(body),{status:200,headers:{'content-type':'application/json'}});
 if(failure===action)throw Error('PRIVATE transport detail');
 if(hold===action)return new Promise<Response>((resolve,reject)=>held.push({resolve:()=>resolve(make()),reject:()=>reject(Error('PRIVATE late detail'))}));
 return make();
};
let c:ReturnType<typeof useReadingInteractionMenuController>,render:()=>void,mounted=true,draft=answer;
const check=(ok:unknown,label:string)=>{if(!ok)throw Error(label);};
const canonical=(v:unknown):unknown=>Array.isArray(v)?v.map(canonical):v&&typeof v==='object'?Object.fromEntries(Object.entries(v).sort(([a],[b])=>a.localeCompare(b)).map(([k,x])=>[k,canonical(x)])):v;
const equal=(a:unknown,b:unknown,label:string)=>check(JSON.stringify(canonical(a))===JSON.stringify(canonical(b)),label+': '+JSON.stringify(a));
const step=async(fn:()=>unknown)=>{await act(async()=>{await fn();});};
const state=()=>c.criticalThinkingStateByTarget[c.selectedInteraction!.targetKey];
async function open(target=A){let selected:ReturnType<typeof c.selectInteractionAction>;await step(()=>{selected=c.selectInteractionAction('critical_thinking',target);});if(selected!)await step(()=>c.activateInteraction(selected!,toReadingInteractionTargetRequest(target),service,m=>notices.push(m)));}
function action(kind:'check'|'submit'|'retry',consent=false){const session=state();return c.performCriticalThinkingAction(kind,session,toReadingInteractionTargetRequest(session.target),service,{answer:draft,acknowledgePossibleDuplicateCost:consent,onError:m=>notices.push(m),onSavedAnswer:a=>saved.push(a),onResult:r=>outcomes.push(r.envelope.status)});}
const count=(kind:string)=>calls.filter(x=>x.action===kind).length;
async function fresh(){await step(()=>{mounted=false;render();});for(const pending of held.splice(0))await step(pending.resolve);readReply=response('answer_submitted');writeReply=response('completed');failure='';hold='';calls.length=0;violations.length=0;notices.length=0;saved.length=0;outcomes.length=0;draft=answer;await step(()=>{mounted=true;render();});}
const results:{name:string;passed:boolean;error?:string}[]=[];
const scenarios:[string,()=>Promise<void>][]=[
 ['reopen replaces cancelled pending read; late success or error cannot replace completion',async()=>{
  for(const outcome of ['resolve','reject'] as const){
   if(outcome==='reject')await fresh();
   await open();hold='read';let pending:Promise<void>;
   await step(()=>{pending=action('check');});const oldSignal=calls.at(-1)!.signal;
   await step(()=>c.clearSelectedInteraction());check(oldSignal?.aborted,'Closed read aborted');
   hold='';readReply=response('completed');await open();
   equal(state().status,'completed','Replacement read completes before obsolete settlement');
   equal(count('read'),3,'Reopen dispatches replacement');equal(calls.at(-1)!.body.session_id,'session-1','Same session');
   await step(async()=>{held.shift()![outcome]();await pending;});
   equal(state().status,'completed','Obsolete result ignored');equal(count('read'),3,'No extra read');
   equal(notices,[],'No obsolete error');equal(saved,[],'No obsolete draft callback');
   equal(outcomes,[],'Readonly has no mutation outcome');equal(draft,answer,'Draft unchanged');
   equal(calls.map(x=>x.action),['read','read','read'],'Zero writes/generation');
  }
 }],
 ['obsolete finally preserves pending replacement and same-session check single-flight',async()=>{
  for(const outcome of ['resolve','reject'] as const){
   if(outcome==='reject')await fresh();
   await open();hold='read';let obsolete:Promise<void>,replacement:Promise<void>;
   await step(()=>{obsolete=action('check');});await step(()=>c.clearSelectedInteraction());
   readReply=response('completed');let selected:ReturnType<typeof c.selectInteractionAction>;
   await step(()=>{selected=c.selectInteractionAction('critical_thinking',A);});
   await step(()=>{replacement=c.activateInteraction(selected!,toReadingInteractionTargetRequest(A),service,m=>notices.push(m));});
   equal(count('read'),3,'New owned read while old pending');const replacementSignal=calls.at(-1)!.signal;
   await step(()=>action('check'));equal(count('read'),3,'Active replacement deduplicates checks');
   await step(async()=>{held.shift()![outcome]();await obsolete;});
   equal(state().status,'loading','Obsolete settlement cannot clear current busy');
   check(!replacementSignal?.aborted,'Replacement observer remains active');
   await step(()=>action('check'));equal(count('read'),3,'Old finally cannot remove replacement key');
   equal(notices,[],'No obsolete notification');
   await step(async()=>{held.shift()!.resolve();await replacement;});
   equal(state().status,'completed','Replacement publishes');equal(saved,[],'No obsolete callback');
   equal(calls.map(x=>x.action),['read','read','read'],'No additional ports');
  }
 }],
 ['lost submit and failed reopen retain exact-session readback without generation',async()=>{
  readReply=response('question_generated');await open();failure='submit-answer';await step(()=>action('submit'));
  equal(state().status,'evaluation_unknown','Lost submission');await step(()=>c.clearSelectedInteraction());
  failure='read';await open();equal(state().status,'evaluation_unknown','Failed reopen remains recovery');
  equal(state().metadata?.sessionId,'session-1','Original session');equal(draft,answer,'Draft preserved');
  const commands=document.querySelector('.critical-thinking-command-panel')!.textContent!;
  check(commands.includes('Check saved result'),'Readback action present');check(!commands.includes('Generate question'),'No question action');
  equal(calls.at(-1)!.body.session_id,'session-1','Reopen reads exact session');equal(saved,[],'No unconfirmed draft clearing');
  failure='';readReply=response('completed');await step(()=>action('check'));equal(state().status,'completed','Successful readback');
  equal(calls.map(x=>x.action),['read','submit-answer','read','read'],'No extra generation/evaluation');
  equal(calls.at(-1)!.body.session_id,'session-1','Readback same session');equal(saved,[answer],'Only confirmed saved answer callback');
 }],
 ['legacy known failed retry omits revision; submitted without revision remains check-only',async()=>{
  readReply=response('evaluation_failed');readReply.payload!.session_revision=null;await open();
  check(document.querySelector('.critical-thinking-retry'),'Legacy Retry is visible');
  await step(()=>action('retry'));equal(state().status,'completed','Legacy retry succeeds');
  equal(calls.at(-1)!.body,{target:{doc_name:'book.txt',target_type:'chapter',chapter_id:'ch-1',section_id:null,task_unit_id:null,content_block_id:null,source_structure_version:null,source_hash:null},session_id:'session-1',acknowledge_possible_duplicate_cost:false},'Legacy bundle omits revision');
  await step(()=>c.clearSelectedInteraction());readReply=response('answer_submitted');readReply.payload!.session_revision=null;readReply.payload!.retry_eligible=false;await open();
  check(!document.querySelector('.critical-thinking-retry'),'No unversioned submitted Retry');
  await step(()=>action('retry',true));equal(count('retry-evaluation'),1,'No blind submitted retry');
  equal(calls.map(x=>x.action),['read','retry-evaluation','read'],'Bounded dispatch');
 }],
 ['reopening missing recovery session stays unknown; valid stale response stays stale',async()=>{
  await open();await step(()=>c.clearSelectedInteraction());
  readReply={envelope:{...response('answer_submitted').envelope,status:'not_generated',session_id:null},payload:null};await open();
  equal(state().status,'evaluation_unknown','Missing explicit session cannot generate');
  equal(calls.at(-1)!.body.session_id,'session-1','Missing lookup bound to original session');
  await step(()=>c.clearSelectedInteraction());readReply={envelope:{...response('answer_submitted').envelope,status:'stale_target',reason:'source_changed'},payload:null};await open();
  equal(state().status,'stale_target','Source failure remains distinct');
  check(!document.querySelector('.critical-thinking-retry'),'Stale cannot retry');
  equal(calls.map(x=>x.action),['read','read','read'],'No generation/evaluation');
 }],
 ['closed loading recovery retains its identity after aborted read settles',async()=>{
  readReply=response('question_generated');await open();failure='submit-answer';await step(()=>action('submit'));await step(()=>c.clearSelectedInteraction());
  failure='';hold='read';let pending:Promise<void>;let selected:ReturnType<typeof c.selectInteractionAction>;
  await step(()=>{selected=c.selectInteractionAction('critical_thinking',A);});
  await step(()=>{pending=c.activateInteraction(selected!,toReadingInteractionTargetRequest(A),service,m=>notices.push(m));});
  await step(()=>c.clearSelectedInteraction());await step(async()=>{held.shift()!.reject();await pending;});
  hold='';failure='read';await open();equal(state().status,'evaluation_unknown','Aborted loading still recovery');
  equal(calls.at(-1)!.body.session_id,'session-1','Exact retained identity');equal(draft,answer,'Draft retained');
  equal(calls.map(x=>x.action),['read','submit-answer','read','read'],'No implicit work');
 }],
 ['initial question read failure retains its distinct explicit generation action',async()=>{
  failure='read';await open();equal(state().status,'validation_failed','Initial read error remains generic');
  check(document.querySelector('.critical-thinking-command-panel')!.textContent!.includes('Generate question'),'Initial failure action');
  equal(calls.map(x=>x.action),['read'],'No automatic generation');
  equal(state().metadata?.sessionId,undefined,'No invented recovery session');
 }],
 ['submitted read/check returns saved completion without evaluation',async()=>{await open();equal(state().status,'answer_submitted','Submitted');equal(state().submittedAnswer,answer,'Saved answer');readReply=response('completed');await step(()=>action('check'));equal(state().evaluation,{feedback:'Care connects people.',score:4,suggestedRefinement:undefined},'Full feedback');equal(calls.map(x=>x.action),['read','read'],'Read only');equal(calls[1].body,{target:{doc_name:'book.txt',target_type:'chapter',chapter_id:'ch-1',section_id:null,task_unit_id:null,content_block_id:null,source_structure_version:null,source_hash:null},session_id:'session-1'},'Exact read');}],
 ['lost submit response preserves draft and requires readback before consented retry',async()=>{readReply=response('question_generated');await open();failure='submit-answer';await step(()=>action('submit'));equal(state().status,'evaluation_unknown','Unknown');equal(saved,[],'No draft clearing');await step(()=>action('retry',true));equal(count('retry-evaluation'),0,'No blind retry');failure='';readReply=response('answer_submitted');await step(()=>action('check'));await step(()=>action('retry'));equal(count('retry-evaluation'),0,'Consent required');hold='retry-evaluation';let pending:Promise<void>;await step(()=>{pending=action('retry',true);void action('retry',true);});equal(count('retry-evaluation'),1,'Single flight');equal(calls.at(-1)!.body,{target:{doc_name:'book.txt',target_type:'chapter',chapter_id:'ch-1',section_id:null,task_unit_id:null,content_block_id:null,source_structure_version:null,source_hash:null},session_id:'session-1',expected_session_revision:'revision-2',acknowledge_possible_duplicate_cost:true},'Retry binding');await step(async()=>{held.shift()!.resolve();await pending;});equal(state().status,'completed','Recovered');}],
 ['known failed retry lost response reads completed without another retry',async()=>{readReply=response('evaluation_failed');await open();failure='retry-evaluation';await step(()=>action('retry'));equal(state().status,'evaluation_unknown','Unknown');failure='';readReply=response('completed');await step(()=>action('check'));equal(state().status,'completed','Saved completion');equal(count('retry-evaluation'),1,'No automatic resend');}],
 ['close and target switch fence old success/error/finally',async()=>{await open();hold='read';let old:Promise<void>;await step(()=>{old=action('check');});const oldSignal=calls.at(-1)!.signal;await step(()=>c.clearSelectedInteraction());check(oldSignal?.aborted,'Close aborts observer');hold='';readReply=response('answer_submitted','other.txt');await open(B);hold='retry-evaluation';let next:Promise<void>;writeReply=response('completed','other.txt');await step(()=>{next=action('retry',true);});await step(async()=>{held.shift()!.reject();await old;});equal(state().status,'retrying','Old finally cannot clear busy');equal(notices,[],'No old notification');await step(async()=>{held.shift()!.resolve();await next;});equal(state().target.docName,'other.txt','New identity');equal(saved,[answer],'Only current callback');equal(outcomes,['completed'],'Only current result notification');}],
 ['source invalidation fences in-flight feedback and callbacks',async()=>{await open();hold='retry-evaluation';let pending:Promise<void>;await step(()=>{pending=action('retry',true);});await step(()=>c.invalidateInteractionSources('book.txt'));await step(async()=>{held.shift()!.resolve();await pending;});equal(saved,[],'No stale callback');equal(notices,[],'No stale notification');check(state().status!=='completed','No stale publication');}],
 ['wrong session and missing explicit session never trigger a fresh question',async()=>{await open();for(const invalid of [{...response('completed'),envelope:{...response('completed').envelope,session_id:'other-session'}},{envelope:{...response('completed').envelope,status:'not_generated' as const,session_id:null},payload:null}]){readReply=invalid;await step(()=>action('check'));equal(state().status,'evaluation_unknown','Reject incompatible response');}equal(calls.map(x=>x.action),['read','read','read'],'No generation');check(notices.every(x=>!x.includes('PRIVATE')),'Safe errors');}],
 ['unmount/remount ignores old submit success',async()=>{readReply=response('question_generated');await open();hold='submit-answer';let pending:Promise<void>;await step(()=>{pending=action('submit');});const signal=calls.at(-1)!.signal;await step(()=>{mounted=false;render();});check(signal?.aborted,'Unmount abort');hold='';readReply=response('answer_submitted','other.txt');await step(()=>{mounted=true;render();});await open(B);await step(async()=>{held.shift()!.resolve();await pending;});equal(state().target.docName,'other.txt','New mount');equal(state().status,'answer_submitted','Old success ignored');equal(saved,[],'No old draft callback');equal(outcomes,[],'No old result notification');}],
 ['detached pending write cannot block readonly recovery of the same session',async()=>{readReply=response('question_generated');await open();hold='submit-answer';let pending:Promise<void>;await step(()=>{pending=action('submit');});await step(()=>c.clearSelectedInteraction());hold='';readReply=response('answer_submitted');await open();await step(()=>action('retry',true));equal(count('retry-evaluation'),0,'Outstanding write prevents another evaluation');readReply=response('completed');await step(()=>action('check'));equal(state().status,'completed','Readonly recovery remains available');equal(count('read'),3,'Open/reopen/explicit check only');await step(async()=>{held.shift()!.resolve();await pending;});equal(saved,[answer],'Only readback clears confirmed answer');equal(outcomes,[],'No stale result notification');}],
 ['submit is single flight and preserves exact answer/identity',async()=>{readReply=response('question_generated');await open();hold='submit-answer';let pending:Promise<void>;await step(()=>{pending=action('submit');void action('submit');});equal(count('submit-answer'),1,'One submit');equal(calls.at(-1)!.body,{target:{doc_name:'book.txt',target_type:'chapter',chapter_id:'ch-1',section_id:null,task_unit_id:null,content_block_id:null,source_structure_version:null,source_hash:null},session_id:'session-1',answer},'Exact answer');await step(async()=>{held.shift()!.resolve();await pending;});equal(state().status,'completed','Completed');equal(saved,[answer],'One confirmed callback');}],
];
function Probe(){c=useReadingInteractionMenuController();const selection=c.selectedInteraction,session=selection?c.criticalThinkingStateByTarget[selection.targetKey]:null;return <><button onClick={()=>void c.activateInteraction(c.selectInteractionAction('critical_thinking',A)!,toReadingInteractionTargetRequest(A),service,m=>notices.push(m))}>Open thinking fixture</button><ReadingInteractionsView drawerSelection={selection} onCloseDrawer={()=>c.clearSelectedInteraction()} commandSlot={session?<CriticalThinkingDrawerCommands session={session} canSubmitAnswer={Boolean(draft)} onGenerateQuestion={()=>{violations.push("generate-question");throw Error("Forbidden automatic question generation");}} onCheckResult={()=>void action('check')} onRetryEvaluation={(_,consent)=>void action('retry',consent)} onSubmitAnswer={()=>void action('submit')}/>:null} contentSlot={session?<CriticalThinkingDrawerContent session={session} draftAnswer={draft} onDraftAnswerChange={(_,value)=>{draft=value;render();}}/>:null}/><pre id="thinking-state">{JSON.stringify({session,calls:calls.map(({signal,...x})=>x),notices,saved,violations})}</pre></>;}
function Fixture(){const [,update]=useState(0);render=()=>update(x=>x+1);const [running,setRunning]=useState(false),[elapsed,setElapsed]=useState(0);
 async function run(){setRunning(true);results.length=0;Object.assign(globalThis,{IS_REACT_ACT_ENVIRONMENT:true});const start=performance.now();try{for(const [name,test]of scenarios){try{await fresh();await test();equal(violations,[],'Forbidden port calls');results.push({name,passed:true});}catch(e){results.push({name,passed:false,error:String(e)});break;}}}finally{await fresh();Object.assign(globalThis,{IS_REACT_ACT_ENVIRONMENT:false});setElapsed(performance.now()-start);setRunning(false);}}
 return <><h1>Critical-thinking recovery — fixed JSON only</h1><button disabled={running} onClick={()=>void run()}>Run thinking recovery checks</button><pre id="thinking-checks">{JSON.stringify({running,elapsed,results})}</pre>{mounted&&<Probe/>}</>;}
createRoot(document.getElementById('root')!).render(<StrictMode><ThemeProvider theme={theme}><CssBaseline/><Fixture/></ThemeProvider></StrictMode>);
