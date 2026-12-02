import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url),build=process.env.THINKING_BUILD_DIR;
assert.ok(build,'THINKING_BUILD_DIR must contain freshly compiled sources');
const React=require('react'),{renderToStaticMarkup}=require('react-dom/server');
const {mapCriticalThinkingSessionResponseToViewState:map}=require(path.join(build,'features/reading-interactions/model.js'));
const {CriticalThinkingDrawerCommands:Commands}=require(path.join(build,'features/reading-interactions/view.js'));
const {ReadingInteractionService}=require(path.join(build,'services/ReadingInteractionService.js'));
const target={docName:'book.txt',documentId:'book.txt',targetLevel:'chapter',chapterId:'ch-1',displayTitle:'River',breadcrumb:['River']};
const request={doc_name:'book.txt',target_type:'chapter',chapter_id:'ch-1'};
const response=(status='answer_submitted')=>({envelope:{target:{doc_name:'book.txt',document_id:'book.txt',target_type:'chapter',target_id:'ch-1',chapter_id:'ch-1'},interaction_type:'critical_thinking_session',status,session_id:'session-1'},payload:{question:'Why care?',submitted_answer:'彼此照顧。\n🌊',evaluation:status==='completed'?{feedback:'Care connects people.',score:4}:null,retry_eligible:['answer_submitted','evaluation_failed'].includes(status),session_revision:'revision-2',retry_requires_confirmation:status==='answer_submitted'}});
const markup=state=>renderToStaticMarkup(React.createElement(Commands,{session:state,onGenerateQuestion(){},onRetryEvaluation(){},onSubmitAnswer(){},onCheckResult(){}}));
test('submitted response keeps server revision, answer and consent separate',()=>{
 const state=map(target,response());assert.equal(state.status,'answer_submitted');assert.equal(state.sessionRevision,'revision-2');assert.equal(state.submittedAnswer,'彼此照顧。\n🌊');assert.equal(state.retryRequiresConfirmation,true);
 const html=markup(state);assert.match(html,/Check saved result/);assert.match(html,/possible duplicate model cost/);assert.match(html,/disabled=""[^>]*>Retry evaluation/);assert.doesNotMatch(html,/Generate question|Submit answer/);
});
test('unknown result offers readback only, never generation or blind evaluation',()=>{
 const html=markup({...map(target,response()),status:'evaluation_unknown'});assert.match(html,/Check saved result/);assert.doesNotMatch(html,/Retry evaluation|Generate question|Submit answer/);
});
test('failed, completed and stale retain their distinct actions',()=>{
 assert.match(markup(map(target,response('evaluation_failed'))),/>Retry evaluation/);
 assert.doesNotMatch(markup(map(target,response('completed'))),/Retry evaluation|Check saved result/);
 const stale={...response(),envelope:{...response().envelope,status:'stale_target',reason:'source_changed'},payload:null};
 assert.doesNotMatch(markup(map(target,stale)),/Retry evaluation|Submit answer/);
});
test('formal service forwards bounded recovery bundle and owned signal without generating',async()=>{
 const calls=[],service=new ReadingInteractionService({requestJsonWithStatus:async(path,init)=>{calls.push({path,init});return {ok:true,status:200,payload:response()};}});
 const signal=new AbortController().signal;
 await service.readCriticalThinkingSession(request,{sessionId:'session-1',signal});
 await service.retryCriticalThinkingEvaluation(request,{sessionId:'session-1',expectedSessionRevision:'revision-2',acknowledgePossibleDuplicateCost:true,signal});
 assert.deepEqual(calls.map(x=>x.path),['/documents/reading-interactions/critical-thinking/read','/documents/reading-interactions/critical-thinking/retry-evaluation']);
 assert.deepEqual(JSON.parse(calls[0].init.body),{target:request,session_id:'session-1'});
 assert.deepEqual(JSON.parse(calls[1].init.body),{target:request,session_id:'session-1',expected_session_revision:'revision-2',acknowledge_possible_duplicate_cost:true});
 assert.ok(calls.every(x=>x.init.signal===signal));
});

test('legacy known failure may retry without revision; submitted without revision stays check-only',()=>{
 const failed=response('evaluation_failed');failed.payload.session_revision=null;
 const html=markup(map(target,failed));assert.match(html,/>Retry evaluation/);assert.doesNotMatch(html,/Generate question|possible duplicate model cost/);
 const submitted=response();submitted.payload.session_revision=null;submitted.payload.retry_eligible=false;
 const checkOnly=markup(map(target,submitted));assert.match(checkOnly,/Check saved result/);assert.doesNotMatch(checkOnly,/>Retry evaluation|Generate question|Submit answer/);
});
