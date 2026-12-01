// Formal adapter contracts. Mounted hook/view scenarios live in the opt-in fixture.
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { createRequire } from 'node:module';
const require=createRequire(import.meta.url),build=process.env.TRANSLATION_DEFAULT_BUILD_DIR;
assert.ok(build,'TRANSLATION_DEFAULT_BUILD_DIR must contain freshly compiled sources');
const {TranslationService}=require(path.join(build,'services/TranslationService.js'));
const selection={doc_name:'book.txt',content_block_id:'block-a',source_language:'en',target_language:'zh'};
const target={doc_name:'book.txt',document_id:'book.txt',target_type:'content_block',target_id:'block-a',content_block_id:'block-a'};
const unknown={target,source_language:'en',target_language:'zh',effective_content_hash:'hash-a',reading_revision:7,state:'unknown',operation_id:'translation:old',outcome_uncertain:true,retry_allowed:true,record:null};
const retry={...selection,mutation_id:'retry-1',retry_operation_id:'translation:old',acknowledge_possible_duplicate_cost:true,expected_content_hash:'hash-a',expected_reading_revision:7};
function fixture(payload=unknown,status=200){const calls=[];return {calls,service:new TranslationService({requestJsonWithStatus:async(...args)=>{calls.push(args);return {ok:status===200,status,payload:structuredClone(payload)};}})};}

test('status is an owned no-store minimal read with complete verified response',async()=>{
 const {calls,service}=fixture(),signal=new AbortController().signal;
 assert.deepEqual(await service.status({...selection,mutation_id:'must-not-send'},signal),unknown);
 assert.equal(calls.length,1);const [url,init]=calls[0];
 assert.equal(url,'/documents/reading-interactions/translate/status');assert.equal(init.method,'POST');assert.equal(init.cache,'no-store');assert.equal(init.signal,signal);
 assert.deepEqual(JSON.parse(init.body),selection);
});
test('status rejects mismatched identity and incoherent recovery without leaking data',async()=>{
 for(const reply of [{...unknown,target:{...target,target_id:'other-private-block'}},{...unknown,target_language:'fr'},
  {...unknown,operation_id:null},{...unknown,outcome_uncertain:false},{...unknown,retry_allowed:false},
  {...unknown,state:'ready'},{...unknown,reading_revision:true}]){
  const {calls,service}=fixture(reply);await assert.rejects(service.status(selection),{message:'Translation response could not be verified. Reload saved translations.'});assert.equal(calls.length,1);
 }
 const {service}=fixture({detail:'PRIVATE_DIAGNOSTIC'},503);
 await assert.rejects(service.status(selection),{message:'Translation status could not be checked. No new translation was requested.'});
});
test('retry bundle is exact and invalid consent never reaches transport',async()=>{
 const {calls,service}=fixture({detail:'translation_outcome_unconfirmed'},503);
 await assert.rejects(service.generate(retry),{message:'Translation could not be confirmed. Check saved translations before retrying.'});
 assert.equal(calls.length,1);assert.deepEqual(JSON.parse(calls[0][1].body),retry);
 for(const change of [{acknowledge_possible_duplicate_cost:false},{expected_reading_revision:true},{expected_content_hash:''},{mutation_id:'old'}]){
  const f=fixture();await assert.rejects(f.service.generate({...retry,...change}));assert.equal(f.calls.length,0);
 }
});
test('ready status preserves validated saved Unicode without dispatch',async()=>{
 const record={source_language:'en',target_language:'zh',status:'completed',translated_text:'譯文。\n🌊',generated_at:'2026-12-01T00:00:00Z',updated_at:'2026-12-01T00:01:00Z',revision:2,mutation_id:'translation:retry-1',effective_content_hash:'hash-a'};
 const response={...unknown,state:'ready',operation_id:null,outcome_uncertain:false,retry_allowed:false,record};
 const {calls,service}=fixture(response);assert.deepEqual(await service.status(selection),response);assert.equal(calls.length,1);
 const wrong=fixture({...response,record:{...record,effective_content_hash:'old'}});await assert.rejects(wrong.service.status(selection));
});
