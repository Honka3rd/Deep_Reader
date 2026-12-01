"""Critical-thinking API: real sessions and publication over memory external ports."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from uuid import UUID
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
from language.language_code import LanguageCode
from profile.document_profile import DocumentProfile
from section_tasks.critical_thinking_llm_generator import CriticalThinkingLLMGenerator
from section_tasks.critical_thinking_session_service import CriticalThinkingSessionService
from section_tasks.reading_interaction_artifact_store import DocumentReadingInteractionArtifactStore
from thinking_routes import router,get_thinking_coordinator
DOC,OTHER,CHAPTER,SECTION='thinking.txt','other.txt','chapter-1','section-1'
BODY = ('Mira planted an oak beside the river. She watered it every morning and protected its roots '
        'with fallen leaves. During the summer, her neighbors carried water from the well to help '
        'the young tree survive. In autumn, birds rested on its branches while children watched '
        'from the path. Mira explained that patient daily care mattered more than one large effort. '
        'The following spring, new leaves appeared, and the neighbors celebrated the healthy tree '
        'by placing a wooden bench nearby.')
OTHER_BODY = 'The distant town repaired its bridge before the winter storms arrived.'
RAW = BODY+'\n\n'+OTHER_BODY
KEY, OTHER_KEY = 'critical_thinking_session::thinking.txt::chapter::chapter-1', 'critical_thinking_session::thinking.txt::chapter::chapter-2'
BASE = '/documents/reading-interactions/critical-thinking/'
TARGET = {'doc_name': DOC, 'target_type': 'chapter', 'chapter_id': CHAPTER, 'source_structure_version': 1}
TARGET_REPLY = {'doc_name': DOC, 'document_id': DOC, 'document_title': 'River Stories',
    'target_type': 'chapter', 'target_id': CHAPTER, 'chapter_id': CHAPTER, 'section_id': None,
    'task_unit_id': None, 'content_block_id': None, 'title': 'The Oak'}

QUESTION='How does shared care for the oak complicate the idea of individual achievement?'
ANSWER='The neighbors carry water, making the oak a result of shared responsibility.'
EVALUATION={'feedback':'The answer connects shared labor to responsibility.',
 'strengths':'The neighbors carrying water are concrete evidence.',
 'improvements':'Consider how Mira initiates their participation.','score':4}
def document_data():
    chapters = []
    for i, (title, body) in enumerate((('The Oak', BODY), ('The Bridge', OTHER_BODY)), 1):
        chapters.append({'chapter_id': f'chapter-{i}', 'title': title, 'level': 1, 'sections': [
            {'section_id': f'section-{i}', 'section_index': i-1, 'title': title, 'level': 2,
             'content': body, 'char_start': 0, 'char_end': len(body), 'parent_chapter_id': f'chapter-{i}',
             'task_artifacts': {'summary': {'content': 'Protected section summary'}, 'quiz': {'items': [{'question_id':'keep','question_text':'Protected?','answer_text':'Yes'}]}},
             'task_units': [{'unit_id': f'unit-{i}', 'title': title, 'container_title': title, 'content': body,
                'source_section_ids': [f'section-{i}'], 'parent_section_id': f'section-{i}',
                'is_fallback_generated': False}]}]})
    analyses = {OTHER_KEY: {'protected': 'other analysis', 'revision': 19}}
    return {'document_id': DOC, 'title': 'River Stories', 'language': 'en', 'raw_text': RAW,
        'chapters': chapters, 'parse_provenance': {'storage_structure_version': 1,
            'interaction_epoch': 'document-1', 'artifact_generation_epoch': 'artifact-1'},
        'document_task_artifacts': {'chapter_artifacts': {'chapter_id::chapter-1': {
            'summary': {'content': 'Protected chapter summary'}, 'quiz': {'items': [{'question_id':'keep','question_text':'Protected?','answer_text':'Yes'}]}}}, 'metadata': {
            'reading_interaction_artifacts': { 'critical_thinking_session': {'other-session': {
                'artifact_id':'other-session','artifact_type':'critical_thinking_session','status':'question_generated',
                'target':{'document_id':DOC,'target_level':'chapter','target_id':'chapter-2','chapter_id':'chapter-2',
                          'section_id':None,'task_unit_id':None,'content_block_id':None},
                'payload':{'question':'Protected other question?'},'metadata':{'session_id':'other-session'},'reason':None}}, 'quiz': {'keep-quiz': {'protected': True}}},
            'public_summary': {'protected-summary': {'body': 'Keep this summary'}},
            'note': {'protected-note': {'text': 'Keep this note', 'revision': 3}},
            'unrelated': {'nested': [1, 2]},
            'task_layout': {'source_hash': sha256(RAW.encode()).hexdigest(),
                'task_unit_split_mode': 'progressive', 'semantic_top_k_candidates': None,
                'resolver_version': 'task_unit_resolver_v3_section_scoped', 'reading_revision': 0}}}}



class MemoryRepository:
    def __init__(self):
        self.state={'document':StructuredDocument.from_dict(document_data()),
          'other':{'body':'Protected book','session':'untouched'},'preferences':{'native':'zh'}}
        self.events=[];self.commits=0;self.allowed=set()
    def load_document(self,name):
        assert name==DOC;self.events.append('load');return deepcopy(self.state['document'])
    def resolve_document_name(self,name):pytest.fail('filesystem identity discovery')
    def mutate_document_artifacts(self,name,callback):
        assert name==DOC
        assert callback.__qualname__=='DocumentReadingInteractionArtifactStore._save_common_artifact.<locals>.mutation'
        candidate=deepcopy(self.state['document']);artifacts,result=callback(candidate)
        self.state['document']=replace(candidate,document_task_artifacts=deepcopy(artifacts))
        self.commits+=1;self.events.append('save');return result
    def __getattr__(self,name):pytest.fail('unauthorized storage: '+name)


@pytest.fixture
def thinking_api(monkeypatch):
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create():
            repo=MemoryRepository();before=deepcopy(repo.state);profile=DocumentProfile('literature','Care and community.',LanguageCode.EN)
            profiles=SimpleNamespace(exists=Mock(return_value=True),load=Mock(side_effect=lambda config:deepcopy(profile)))
            config=SimpleNamespace(doc_name=DOC);factory=Mock(return_value=config)
            monkeypatch.setattr(coordinator_module,'FaissStorageConfig',factory)
            controls={'evaluation':json.dumps(EVALUATION),'failure':False};qprompts=[];eprompts=[]
            def complete(prompt):
                if 'User answer:\n' in prompt:
                    eprompts.append(prompt);repo.events.append('evaluation')
                    saved=list(repo.state['document'].document_task_artifacts.metadata['reading_interaction_artifacts']['critical_thinking_session'].values())
                    assert any(v['status'] in ('answer_submitted','evaluation_failed') and v['payload']=={'question':QUESTION,'answer':ANSWER} for v in saved)
                    assert QUESTION in prompt and ANSWER in prompt
                    if controls.get('on_evaluation'): controls['on_evaluation']()
                    if controls['failure']:raise RuntimeError('private evaluation failure')
                    return controls['evaluation']
                qprompts.append(prompt);repo.events.append('question')
                assert BODY in prompt and OTHER_BODY not in prompt and 'English' in prompt
                return json.dumps({'question':QUESTION})
            provider=SimpleNamespace(complete_text=Mock(side_effect=complete));adapter=CriticalThinkingLLMGenerator(provider)
            service=CriticalThinkingSessionService(adapter.generate_question,adapter.evaluate_answer)
            class Unused:
                def __getattr__(self,name):pytest.fail('unauthorized generation/preparation: '+name)
            unused=Unused();coordinator=SectionTaskCoordinator(unused,repo,profiles,unused,unused,unused,unused,
                critical_thinking_session_service=service,critical_thinking_session_store=DocumentReadingInteractionArtifactStore(repo))
            app=FastAPI();app.include_router(router);app.dependency_overrides[get_thinking_coordinator]=lambda:coordinator
            def cleanup():
                app.dependency_overrides.clear()
                current=deepcopy(repo.state);original=deepcopy(before)
                metadata=current['document'].document_task_artifacts.metadata
                sessions=metadata['reading_interaction_artifacts']['critical_thinking_session']
                for sid in repo.allowed:sessions.pop(sid,None)
                metadata['reading_interaction_artifacts'].pop('_critical_thinking_current',None)
                assert current==original
                assert profiles.load.call_args_list==[call(config)]*profiles.exists.call_count
                assert factory.call_args_list==[call(namespace=DOC,identity_resolver=repo.resolve_document_name)]*profiles.exists.call_count
                banned=('main','llm','llama_index','openai','faiss','embeddings','document_preparation','config.container','learning.worker','psycopg',
                 'document_structure.structured_document_store','document_structure.structured_document_artifact_repository',
                 'section_tasks.quiz_interaction_llm_generator','section_tasks.analysis_interaction_llm_generator')
                assert not [n for n in (sys.modules.keys() - modules_before) if any(n==p or n.startswith(p+'.') for p in banned)]
            stack.callback(cleanup);client=stack.enter_context(TestClient(app))
            return SimpleNamespace(client=client,repo=repo,before=before,controls=controls,qprompts=qprompts,eprompts=eprompts)
        yield create


def post(c,action,**fields):
    response=c.client.post(BASE+action,json={'target':TARGET,**fields})
    assert 'cache-control' not in response.headers
    return response


def expected(status,sid=None,answer=None,evaluation=None,reason=None,revision=None):
    return {'envelope':{'target':TARGET_REPLY,'interaction_type':'critical_thinking_session','status':status,
      'artifact_id':None,'session_id':sid,'generated_at':None,'updated_at':None,'source_structure_version':None,'source_hash':None,
      'schema_version':None if status=='not_generated' else 'critical_thinking_session_v1',
      'prompt_instruction_version':None if status=='not_generated' else 'critical_thinking_prompt_v3',
      'reason':reason,'artifact_context_metadata':None},'payload':None if status=='not_generated' else {
      'question':QUESTION,'submitted_answer':answer,'evaluation':None if evaluation is None else {**evaluation,'suggested_refinement':None},
      'retry_eligible':status=='evaluation_failed' or (status=='answer_submitted' and revision is not None),
      'session_revision':revision,'retry_requires_confirmation':status=='answer_submitted'}}


def revision(c, sid):
    value=c.repo.state['document'].document_task_artifacts.metadata['reading_interaction_artifacts']['critical_thinking_session'][sid]['metadata']['session_revision']
    UUID(value)  # Dynamic storage receipt, independently checked for shape and origin.
    return value


def generate(c):
    r=post(c,'generate-question');assert r.status_code==200
    sid=r.json()['envelope']['session_id'];assert sid.startswith('critical_thinking_session::thinking.txt::chapter::chapter-1::')
    UUID(sid.split('::')[-1]);c.repo.allowed.add(sid)
    assert r.json()==expected('question_generated',sid,revision=revision(c,sid))
    assert c.repo.events==['load','question','save']
    record=c.repo.state['document'].document_task_artifacts.metadata['reading_interaction_artifacts']['critical_thinking_session'][sid]
    assert record['target']=={'document_id':DOC,'target_level':'chapter','target_id':CHAPTER,'chapter_id':CHAPTER,'section_id':None,'task_unit_id':None,'content_block_id':None}
    assert record['payload']=={'question':QUESTION};UUID(record['metadata']['session_revision'])
    return sid


def test_missing_is_readonly(thinking_api):
    c=thinking_api();r=post(c,'read');assert r.status_code==200 and r.json()==expected('not_generated')
    assert c.repo.events==['load','load'] and c.repo.state==c.before


def test_question_saved_and_read(thinking_api):
    c=thinking_api();sid=generate(c);r=post(c,'read',session_id=sid)
    assert r.status_code==200 and r.json()==expected('question_generated',sid,revision=revision(c,sid))
    assert len(c.qprompts)==1 and not c.eprompts and c.repo.commits==1


def test_answer_saved_before_evaluation(thinking_api):
    c=thinking_api();sid=generate(c);r=post(c,'submit-answer',session_id=sid,answer=ANSWER)
    assert r.status_code==200 and r.json()==expected('completed',sid,ANSWER,EVALUATION,revision=revision(c,sid))
    assert c.repo.events==['load','question','save','load','load','save','evaluation','save']
    read=post(c,'read',session_id=sid);assert read.json()==expected('completed',sid,ANSWER,EVALUATION,revision=revision(c,sid))
    assert (len(c.qprompts),len(c.eprompts),c.repo.commits)==(1,1,3)


def test_failed_evaluation_retains_answer_and_retry_reuses_question(thinking_api):
    c=thinking_api();sid=generate(c);c.controls['failure']=True
    r=post(c,'submit-answer',session_id=sid,answer=ANSWER)
    assert r.status_code==200 and r.json()==expected('evaluation_failed',sid,ANSWER,reason='evaluation_provider_failed',revision=revision(c,sid))
    assert 'private' not in r.text
    c.controls['failure']=False;r=post(c,'retry-evaluation',session_id=sid)
    assert r.status_code==200 and r.json()==expected('completed',sid,ANSWER,EVALUATION,revision=revision(c,sid))
    assert c.repo.events==['load','question','save','load','load','save','evaluation','save','load','load','save','evaluation','save']
    assert (len(c.qprompts),len(c.eprompts),c.repo.commits)==(1,2,5)


@pytest.mark.parametrize('raw',['not JSON',json.dumps({**EVALUATION,'score':6})],ids=['invalid_json','invalid_score'])
def test_invalid_evaluation_keeps_question_answer(thinking_api,raw):
    c=thinking_api();sid=generate(c);c.controls['evaluation']=raw
    r=post(c,'submit-answer',session_id=sid,answer=ANSWER)
    assert r.status_code==200 and r.json()==expected('evaluation_failed',sid,ANSWER,reason='evaluation_invalid_output',revision=revision(c,sid))
    record=c.repo.state['document'].document_task_artifacts.metadata['reading_interaction_artifacts']['critical_thinking_session'][sid]
    assert record['payload']=={'question':QUESTION,'answer':ANSWER} and record['status']=='evaluation_failed'
    assert (len(c.qprompts),len(c.eprompts),c.repo.commits)==(1,1,3)


def test_wrong_target_cannot_overwrite_session(thinking_api):
    c=thinking_api();sid=generate(c);before=deepcopy(c.repo.state)
    r=c.client.post(BASE+'submit-answer',json={'target':{**TARGET,'chapter_id':'chapter-2'},'session_id':sid,'answer':ANSWER})
    assert r.status_code==404 and r.json()=={'detail':f"critical-thinking session not found: '{sid}'"}
    assert 'cache-control' not in r.headers and c.repo.state==before
    assert (len(c.qprompts),len(c.eprompts),c.repo.commits)==(1,0,1)


def test_stale_source_cannot_overwrite_session(thinking_api):
    c=thinking_api();sid=generate(c)
    for state in (c.repo.state,c.before):
        doc=state['document'];state['document']=replace(doc,parse_provenance={**doc.parse_provenance,'artifact_generation_epoch':'changed'})
    before=deepcopy(c.repo.state);r=post(c,'submit-answer',session_id=sid,answer=ANSWER)
    assert r.status_code==409 and r.json()=={'detail':'stale_critical_thinking_session'}
    assert c.repo.state==before and (len(c.qprompts),len(c.eprompts),c.repo.commits)==(1,0,1)
