"""Prepared-memory reading projections and real overlay mutation callbacks."""
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock,call
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
import app.section_task_coordinator as coordinator_module
from app.section_task_coordinator import SectionTaskCoordinator
from document_structure.structured_document import StructuredDocument
from document_structure.reading_content import ReadingContentService
from language.language_code import LanguageCode
from profile.document_profile import DocumentProfile
from reading_content_routes import router,get_reading_coordinator,get_reading_service
from section_tasks.task_unit_split_mode import TaskUnitSplitMode
from document_structure.enhanced_parse_trigger_evaluator import EnhancedParseTriggerEvaluator
DOC='reading.txt';TEXT='第一段。\n\nSecond paragraph.';OTHER='Protected text.';RAW=TEXT+'\n'+OTHER
BLOCK='unit-1:content:0'

def data():
    return {'document_id':DOC,'title':'Reader','language':'en','raw_text':RAW,'chapters':[
        {'chapter_id':f'chapter-{i}','title':f'Chapter {i}','level':1,'sections':[
            {'section_id':f'section-{i}','section_index':i-1,'title':f'Section {i}','level':2,
             'content':text,'char_start':0,'char_end':len(text),'parent_chapter_id':f'chapter-{i}',
             'task_units':[{'unit_id':f'unit-{i}','title':f'Unit {i}','container_title':f'Section {i}',
               'content':text,'source_section_ids':[f'section-{i}'],'parent_section_id':f'section-{i}',
               'is_fallback_generated':False}]}]} for i,text in enumerate((TEXT,OTHER),1)],
        'parse_provenance':{'storage_structure_version':1,'interaction_epoch':'reading-1'},
        'document_task_artifacts':{'metadata':{'note':{'other-note':{'text':'Keep note'}},
            'unrelated':{'value':[1,2]},'quiz':{'other-quiz':{'text':'Keep quiz'}},
            'task_layout':{'source_hash':sha256(RAW.encode()).hexdigest(),'reading_revision':0,
                'task_unit_split_mode':'progressive','semantic_top_k_candidates':None,
                'resolver_version':'task_unit_resolver_v3_section_scoped'}}}}

def token():
    identity=[DOC,1,'reading-1',RAW,[None,None,None,None],[(f'chapter-{i}',f'Chapter {i}',[
        (f'section-{i}',f'Section {i}',[(f'unit-{i}',f'Unit {i}',f'Section {i}',text,[(f'unit-{i}:content:0',text,None)])])])
        for i,text in enumerate((TEXT,OTHER),1)]]
    return sha256(json.dumps(identity,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


@pytest.fixture
def reading_api(monkeypatch):
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        document=StructuredDocument.from_dict(data());before=deepcopy(document)
        state={'document':document,'other':{'body':'Other book'},'preferences':{'native_language':'zh'}}
        calls=[]
        class Repository:
            def load_document(self,name):
                assert name==DOC;calls.append(('load',name));return deepcopy(state['document'])
            def mutate_reading_content(self,name,callback):
                assert name==DOC and callback.__qualname__=='ReadingContentService.mutate.<locals>.mutation'
                calls.append(('mutation',name));updated,result=callback(deepcopy(state['document']))
                state['document']=deepcopy(updated);return deepcopy(result)
            def resolve_document_name(self,name):pytest.fail('unexpected identity IO')
            def __getattr__(self,name):pytest.fail('unexpected storage '+name)
        class Unused:
            def __getattr__(self,name):pytest.fail('unexpected preparation/generation '+name)
        repo=Repository();unused=Unused();profile=DocumentProfile('literature','Prepared reader.',LanguageCode.EN)
        profiles=SimpleNamespace(exists=Mock(return_value=True),load=Mock(side_effect=lambda config:deepcopy(profile)))
        monkeypatch.setattr(coordinator_module,'FaissStorageConfig',Mock(return_value=SimpleNamespace(doc_name=DOC)))
        class ReadOnlyResolver(Unused):
            split_mode = TaskUnitSplitMode.PROGRESSIVE
        coordinator=SectionTaskCoordinator(unused,repo,profiles,unused,unused,ReadOnlyResolver(),EnhancedParseTriggerEvaluator())
        service=ReadingContentService(repo);app=FastAPI();app.include_router(router)
        app.dependency_overrides[get_reading_coordinator]=lambda:coordinator
        app.dependency_overrides[get_reading_service]=lambda:service
        def cleanup():
            app.dependency_overrides.clear();current=state['document']
            assert current.chapters==before.chapters and current.raw_text==RAW
            for key in ('note','quiz','unrelated'):
                assert current.document_task_artifacts.metadata[key]==before.document_task_artifacts.metadata[key]
            assert state['other']=={'body':'Other book'} and state['preferences']=={'native_language':'zh'}
            banned=('main','faiss','llm','llama_index','openai','learning.worker','document_preparation')
            banned += ('db','psycopg','psycopg2','reading_preferences.file_repository',
                                'document_structure.learning_file_repository','document_structure.structured_document_store',
                                'document_structure.structured_document_artifact_repository')
            assert not [n for n in (sys.modules.keys() - modules_before) if any(n==p or n.startswith(p+'.') for p in banned)]
        stack.callback(cleanup);client=stack.enter_context(TestClient(app))
        yield SimpleNamespace(client=client,state=state,before=before,calls=calls,profiles=profiles)


def read(c,**params):
    r=c.client.get(f'/documents/{DOC}/reading-content',params=params);assert 'cache-control' not in r.headers
    assert r.status_code==200;return r.json()


def test_default_and_selected_read_are_pure(reading_api):
    c=reading_api;body=read(c)
    assert body=={'document_id':DOC,'structure_version':'1','revision':0,'source_token':token(),
        'max_chars':10000,'disposition':'completed','regions':[],'can_undo':False,
        'ocr_review_available':False,'blocks':[]}
    page=read(c,include_blocks=True,block_offset=1)
    assert page['block_page']=={'total':3,'offset':1,'limit':20}
    assert [(b['block_id'],b['content']) for b in page['blocks']]==[('unit-1:content:1','Second paragraph.'),('unit-2:content:0',OTHER)]
    one=read(c,block_id=BLOCK)
    assert [(b['block_id'],b['content']) for b in one['blocks']]==[(BLOCK,'第一段。')]
    assert c.state['document']==c.before and c.calls==[('load',DOC)]*3;c.profiles.load.assert_not_called()


@pytest.mark.parametrize('segmented',[False,True],ids=['default','segmented'])
def test_layout_and_ordered_content_share_identity(reading_api,segmented):
    c=reading_api;r=c.client.post('/documents/task-layout',json={'doc_name':DOC});assert r.status_code==200
    layout=r.json();assert layout['document_id']==DOC and layout['title']=='Reader'
    assert [(v['chapter_id'],v['sections'][0]['section_id'],v['sections'][0]['task_units'][0]['unit_id']) for v in layout['chapters']]==[
        ('chapter-1','section-1','unit-1'),('chapter-2','section-2','unit-2')]
    r=c.client.post(f'/documents/{DOC}/task-units/content',json={'task_unit_ids':['unit-2','unit-1'],'segmented':segmented,'include_raw_content':True})
    assert r.status_code==200;payload=r.json();assert payload['document_id']==DOC
    assert [(v['task_unit_id'],v['chapter_id'],v['section_id'],v['content']) for v in payload['contents']]==[
        ('unit-2','chapter-2','section-2',OTHER),('unit-1','chapter-1','section-1',TEXT)]
    expected=[(BLOCK,'第一段。'),('unit-1:content:1','Second paragraph.')] if segmented else [(f'unit-1:compat:{sha256(BLOCK.encode()).hexdigest()}',TEXT)]
    # Compatibility ID is source-specific; segmented IDs remain stable per paragraph.
    actual=payload['contents'][1]['content_blocks']
    assert [(b['block_id'],b['content']) for b in actual]==expected
    single=c.client.get(f'/documents/{DOC}/task-units/unit-1/content',params={'segmented':segmented,'include_raw_content':True})
    assert single.status_code==200 and single.json()==payload['contents'][1]
    assert c.state['document']==c.before and c.calls==[('load',DOC)]*3


@pytest.mark.parametrize('ids',[[],['unit-1','unit-1'],['x'+str(i) for i in range(21)]],ids=['empty','duplicate','over_limit'])
def test_invalid_batch_has_no_reads(reading_api,ids):
    c=reading_api;r=c.client.post(f'/documents/{DOC}/task-units/content',json={'task_unit_ids':ids})
    assert r.status_code==422 and r.json()['detail'][0]['loc'][0]=='body'
    assert not c.calls;c.profiles.load.assert_not_called()


def test_missing_unit(reading_api):
    c=reading_api;r=c.client.get(f'/documents/{DOC}/task-units/absent/content')
    assert r.status_code==404 and r.json()=={'detail':"task_unit_id 'absent' not found in document 'reading.txt'"}
    assert c.calls==[('load',DOC)] and c.state['document']==c.before


def mutate(c,action,revision,**extra):
    return c.client.post(f'/documents/{DOC}/reading-content',json={'action':action,'expected_revision':revision,
        'source_token':token(),'mutation_id':f'{action}-{revision}','block_id':BLOCK,**extra})


def test_edit_delete_undo_use_formal_callback(reading_api):
    c=reading_api;edited=' 修改後\n保留空白。 '
    r=mutate(c,'edit',0,text=edited,discard_interactions=False);assert r.status_code==200
    assert r.json()['revision']==1 and r.json()['blocks'][0]['content']==edited
    assert read(c,block_id=BLOCK)['blocks'][0]['content']==edited
    r=mutate(c,'delete',1);assert r.status_code==200 and r.json()['revision']==2
    deleted=read(c,block_id=BLOCK)['blocks']
    assert len(deleted)==1 and deleted[0]['deleted'] is True and deleted[0]['content']==edited
    r=mutate(c,'undo',2);assert r.status_code==200 and r.json()['revision']==3
    assert read(c,block_id=BLOCK)['blocks'][0]['content']==edited
    assert c.calls==[('mutation',DOC),('load',DOC)]*3
    assert c.state['document'].parse_provenance['reading_content']['blocks'][BLOCK]['content']==edited


@pytest.mark.parametrize('override',[{'expected_revision':1},{'source_token':'0'*64}],ids=['revision','source_token'])
def test_stale_mutation_preserves_all_data(reading_api,override):
    c=reading_api;r=mutate(c,'edit',0,text='Changed',discard_interactions=False,**override)
    assert r.status_code==409 and r.json()=={'detail':'reading_content_changed_reload_required'}
    assert c.state['document']==c.before and c.calls==[('mutation',DOC)]


@pytest.mark.parametrize('field,bad,reason',[
    ('source_hash','0'*64,'source_hash_mismatch'),
    ('task_unit_split_mode','semantic_safe','task_unit_split_mode_mismatch'),
])
def test_stale_layout_still_rejects_without_repair(reading_api,field,bad,reason):
    c=reading_api
    c.state['document'].document_task_artifacts.metadata['task_layout'][field]=bad
    before=deepcopy(c.state)
    result=c.client.post('/documents/task-layout',json={'doc_name':DOC})
    assert result.status_code==409
    assert result.json()=={'detail':f'Task layout is not ready ({reason}). Prepare the document in Library or call POST /documents/prepare-task-layout with the same split options.'}
    assert c.state==before and c.calls==[('load',DOC)]
    c.profiles.load.assert_not_called()
