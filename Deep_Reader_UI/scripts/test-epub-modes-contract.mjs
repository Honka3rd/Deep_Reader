// Fixed JSON, formal compiled model/services. No backend or browser startup.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createRequire } from 'node:module';
import path from 'node:path';
const build = process.env.EPUB_BUILD_DIR;
if (!build) throw Error('EPUB_BUILD_DIR must name fresh compiled current UI sources');
const require = createRequire(import.meta.url);
const model = require(path.join(build, 'features/file-management/model.js'));
const { TaskLayoutService } = require(path.join(build, 'services/TaskLayoutService.js'));
const { DocumentPreparationService } = require(path.join(build, 'services/DocumentPreparationService.js'));
const layout = (mode='image_transcription', provenance='applied') => ({
  document_id:'A.epub', title:'A', chapters:[],
  epub_extraction:{requested_mode:mode,effective_mode:mode,provenance},
});
function external(response=layout()) {
  const calls=[];
  return { calls, rest:{async requestJson(url,init){calls.push({url,body:JSON.parse(init.body)});return response;}} };
}

test('EPUB source labels and filtering preserve PDF/TXT and exact identity', () => {
  for (const [source,label] of [['epub','EPUB'],['pdf','PDF'],['txt','TXT'],['unknown','Unknown type']])
    assert.equal(model.getDocumentSourceTypeLabel(source),label);
  const items=[{docName:'A.epub',title:'Same',sourceType:'epub',sourceStatus:'available',preparationStatus:'not_prepared'},
    {docName:'B.pdf',title:'Same',sourceType:'pdf',sourceStatus:'available',preparationStatus:'ready'}];
  assert.deepEqual(model.getDocumentManagementFilterOptions(items).sourceTypes,['epub','pdf']);
  assert.deepEqual(model.filterDocumentManagementItems(items,{...model.defaultDocumentManagementFilters,sourceType:'epub'}),[items[0]]);
});

test('selected EPUB mode and toc hint reach preparation, layout-only omits extraction',async()=>{
  const {rest,calls}=external(); const service=new TaskLayoutService(rest);
  await service.prepareTaskLayout('A.epub',{epubExtractionMode:'image_transcription',tocHint:'present'});
  assert.deepEqual(calls[0],{url:'/documents/prepare-task-layout',body:{doc_name:'A.epub',force_rebuild:false,
    layout_only:false,structured_parser_mode:'common',refresh_task_units:false,task_unit_split_mode:'progressive',
    include_anchor_page_evidence:false,toc_hint:'present',epub_extraction_mode:'image_transcription'}});
  await service.prepareTaskLayout('A.epub',{layoutOnly:true,epubExtractionMode:'image_transcription'});
  assert.equal(calls[1].body.layout_only,true);
  assert.equal('epub_extraction_mode' in calls[1].body,false);
  assert.equal('pdf_extraction_mode' in calls[1].body,false);
});

test('applied and reused EPUB confirmation retain formal layout',async()=>{
  for(const provenance of ['applied','reused']) {
    const expected=layout('image_transcription',provenance), {rest,calls}=external(expected);
    assert.deepEqual(await new DocumentPreparationService(rest).prepareReader('A.epub',undefined,undefined,'auto','image_transcription'),expected);
    assert.equal(calls.length,1);
  }
});

test('wrong effective mode and unknown provenance reject without retry',async()=>{
  for(const response of [
    {...layout(),epub_extraction:{requested_mode:'image_transcription',effective_mode:'native',provenance:'applied'}},
    {...layout(),epub_extraction:{requested_mode:'image_transcription',effective_mode:null,provenance:'unknown'}},
  ]) {
    const {rest,calls}=external(response);
    await assert.rejects(()=>new DocumentPreparationService(rest).prepareReader('A.epub',undefined,undefined,'auto','image_transcription'),
      /Preparation did not confirm the selected EPUB mode\./);
    assert.equal(calls.length,1);
  }
});


test('capability read is local API data with owned cancellation and strict coherence',async()=>{
  const expected={epub:{native:{available:true,reason:null},image_transcription:{available:false,reason:'feature_unavailable'}}};
  const calls=[], abort=new AbortController();
  const service=new DocumentPreparationService({async requestJson(url,init){calls.push({url,init});return expected;}});
  assert.deepEqual(await service.capabilities(abort.signal),expected);
  assert.deepEqual(calls,[{url:'/documents/preparation-capabilities',init:{signal:abort.signal,cache:'no-store'}}]);
  for(const bad of [null,{}, {epub:{...expected.epub,image_transcription:{available:true,reason:'feature_unavailable'}}},
      {epub:{...expected.epub,image_transcription:{available:'true',reason:null}}},
      {epub:{...expected.epub,image_transcription:{available:false,reason:'private-provider-diagnostic'}}}]) {
    await assert.rejects(()=>new DocumentPreparationService({async requestJson(){return bad;}}).capabilities(),/Preparation capabilities are unavailable/);
  }
});

test('legacy response is read canonically without changing the saved JSON or sending legacy mode',async()=>{
  const old=layout('gemini_vision','reused'), before=structuredClone(old), {rest,calls}=external(old);
  assert.deepEqual(await new DocumentPreparationService(rest).prepareReader('A.epub',undefined,undefined,'auto','image_transcription'),layout('image_transcription','reused'));
  assert.deepEqual(old,before);
  assert.equal(calls.length,1);
  assert.equal(calls[0].body.epub_extraction_mode,'image_transcription');
});
