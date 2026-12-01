// Pure default-selection and formal preference-adapter checks; mounted lifecycle has its own opt-in fixture.
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { createRequire } from 'node:module';
const require=createRequire(import.meta.url),build=process.env.TRANSLATION_DEFAULT_BUILD_DIR;
assert.ok(build,'TRANSLATION_DEFAULT_BUILD_DIR must contain freshly compiled sources');
const {nativeTranslationTarget,profileFrom,validLanguages}=require(path.join(build,'features/block-translation/model.js'));
const {ReadingPreferencesService,PreferencesFailure}=require(path.join(build,'services/ReadingPreferencesService.js'));

test('saved native default obeys translation catalog without changing profile source',()=>{
 const codes=['en','zh','fr'];
 assert.equal(nativeTranslationTarget(codes,'en','zh'),'zh');
 assert.equal(nativeTranslationTarget(codes,null,'zh'),'zh');
 assert.equal(profileFrom({language_codes:codes,default_source_language:null}),null);
 assert.equal(profileFrom({language_codes:codes,default_source_language:'en'}),'en');
 assert.deepEqual(codes,['en','zh','fr']);
});
test('missing, unsupported and equal native values require manual selection',()=>{
 for(const native of [null,'unknown','de','en'])assert.equal(nativeTranslationTarget(['en','zh'],'en',native),null);
 assert.equal(validLanguages(['en','zh'],'en','zh'),true);
 assert.equal(validLanguages(['en','zh'],'zh','zh'),false);
});
test('formal workspace adapter reads current DTO with no-store and owned signal',async()=>{
 const replies=[{revision:3,native_language:'zh'},{revision:4,native_language:'fr'}],calls=[];
 const service=new ReadingPreferencesService({requestJsonWithStatus:async(...args)=>{calls.push(args);return {ok:true,status:200,payload:replies.shift()};}});
 const signal=new AbortController().signal;
 assert.deepEqual(await service.workspace(signal),{revision:3,native_language:'zh'});
 assert.deepEqual(await service.workspace(signal),{revision:4,native_language:'fr'});
 assert.equal(calls.length,2);
 for(const [route,init] of calls){assert.equal(route,'/reading-preferences/workspace');assert.equal(init.method,'GET');assert.equal(init.cache,'no-store');assert.equal(init.signal,signal);assert.equal(init.body,undefined);}
});
test('malformed workspace and read failures are not successful preference values',async()=>{
 for(const reply of [{ok:true,status:200,payload:{revision:true,native_language:'zh'}},{ok:true,status:200,payload:{revision:3,native_language:42}},{ok:false,status:503,payload:{detail:{kind:'unavailable'}}}]){
  let count=0;const service=new ReadingPreferencesService({requestJsonWithStatus:async()=>{count++;return reply;}});
  await assert.rejects(service.workspace(new AbortController().signal),e=>e instanceof PreferencesFailure&&e.kind==='read');assert.equal(count,1);
 }
});
