"""Real QA selection/admission/session logic over prepared memory assets."""
from contextlib import ExitStack
from copy import deepcopy
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock,call
from uuid import UUID
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from app.qa_coordinator import QACoordinator
from context.context_orchestrator import ContextOrchestrator
from context.coverage_oriented_context_builder import CoverageOrientedContextBuilder
from context.document_context_builder import DocumentContextBuilder
from context.token_budget_manager import TokenBudgetManager
from evaluated_answer.question_relevance import QuestionRelevanceEvaluator
from language.language_code import LanguageCode
from profile.document_profile import DocumentProfile
from prompts.prompt_assembler import PromptAssembler
from question.question_scope_resolver import QuestionScopeResolver
from question.question_scope_keywords_provider import QuestionScopeKeywordsProvider
from question.standardized.question_standardizer import QuestionStandardizer
from retrieval.search_metadata import SearchMetadata
from session.session_manager import SessionManager
from qa_routes import router,get_qa_coordinator
DOC='qa.txt';QUERY='What does the whole book say about care?';TEXT='Mira and her neighbors watered the oak every day.';ANSWER='Shared daily care helped the oak grow.'


@pytest.fixture
def qa_api():
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(mode='normal'):
            class Unused:
                def __getattr__(self,name):pytest.fail('unauthorized QA dependency: '+name)
            unused=Unused();sessions=SessionManager();sessions.get_or_create_session('other','other.txt');other=deepcopy(sessions.get_session('other'))
            profile=DocumentProfile('literature','A community cares for an oak.',LanguageCode.EN);profile_before=deepcopy(profile)
            record=SimpleNamespace(chunk_index=lambda:0,node_id=lambda:1,text=lambda:TEXT)
            hits=[SearchMetadata(1,'node1',TEXT,2.0 if mode=='low' else 0.1)]
            search=Mock(side_effect=lambda query,k:deepcopy(hits))
            bundle=SimpleNamespace(document_language='en',profile=profile,id_to_record={1:record},model_capabilities=None,
                max_prompt_tokens=10000,max_context_tokens=8000,reserved_output_tokens=100,search=search,get_node_by_id=lambda identity:record if identity==1 else None)
            assets=SimpleNamespace(structured_document_path='memory',bundle_ready=True,faiss_ready=True,profile_ready=True,errors=[])
            prepared=SimpleNamespace(bundle=bundle,assets=assets)
            if mode in ('missing','not_ready'):
                prepared.bundle=None;assets.errors=['runtime_not_ready:explicit_prepare_required:accepted_document_missing'] if mode=='missing' else ['memory_assets_not_ready']
            prepare=Mock(return_value=prepared)
            path=SimpleNamespace(stat=Mock(side_effect=FileNotFoundError('absent')))
            loader=SimpleNamespace(source_path=Mock(return_value=path));loader_factory=SimpleNamespace(get=Mock(return_value=loader))
            normalizations=[];answers=[]
            def complete(prompt):
                if 'You are a language processor.' in prompt:
                    normalizations.append(prompt);return json.dumps({'user_language':'en','standardized_query':QUERY})
                answers.append(prompt);assert TEXT in prompt and QUERY in prompt
                if mode=='provider':raise RuntimeError('fixed answer failure')
                if mode=='reset':sessions.reset_session('session')
                return ANSWER
            provider=SimpleNamespace(complete_text=Mock(side_effect=complete),count_input_tokens=Mock(return_value=10001 if mode=='capacity' else 100))
            prompts=PromptAssembler();budget=TokenBudgetManager(prompts)
            context=ContextOrchestrator(QuestionStandardizer(provider),QuestionRelevanceEvaluator(),
                QuestionScopeResolver(QuestionScopeKeywordsProvider(),unused,unused),CoverageOrientedContextBuilder(),budget,DocumentContextBuilder(budget))
            container=SimpleNamespace(document_preparation_pipeline=lambda:SimpleNamespace(prepare_and_load=prepare),
                session_manager=lambda:sessions,context_orchestrator=lambda:context,prompt_assembler=lambda:prompts,
                llm_provider=lambda:provider,section_task_coordinator=lambda:unused,document_loader_factory=lambda:loader_factory)
            factory=Mock(return_value=(None,container));coordinator=QACoordinator(runtime_factory=factory)
            app=FastAPI();app.include_router(router);app.dependency_overrides[get_qa_coordinator]=lambda:coordinator
            def cleanup():
                app.dependency_overrides.clear();factory.assert_called_once_with({})
                assert sessions.get_session('other')==other and profile==profile_before
                assert hits==[SearchMetadata(1,'node1',TEXT,2.0 if mode=='low' else 0.1)]
                banned=('main','llm','llama_index','faiss','openai','document_preparation','config.container','embeddings','learning.worker')
                banned += ('db','psycopg','psycopg2','reading_preferences.file_repository',
                                    'document_structure.learning_file_repository','document_structure.structured_document_store',
                                    'document_structure.structured_document_artifact_repository')
                assert not [n for n in (sys.modules.keys() - modules_before) if any(n==p or n.startswith(p+'.') for p in banned)]
            stack.callback(cleanup);client=stack.enter_context(TestClient(app))
            return SimpleNamespace(client=client,sessions=sessions,prepare=prepare,provider=provider,search=search,
                normalized=normalizations,answers=answers,loader=loader,path=path,coordinator=coordinator)
        yield create


def post(c,**overrides):
    r=c.client.post('/documents/ask',json={'doc_name':DOC,'query':QUERY,'session_id':'session',**overrides})
    assert 'cache-control' not in r.headers
    return r


@pytest.mark.parametrize('session_id',['session',None],ids=['existing_id','new_id'])
def test_answer_and_session_identity(qa_api,session_id):
    c=qa_api();r=post(c,session_id=session_id);assert r.status_code==200
    actual_id=r.json()['session_id']
    if session_id:assert actual_id==session_id
    else:UUID(actual_id)
    assert r.json()=={'doc_name':DOC,'query':QUERY,'answer':ANSWER,'session_id':actual_id}
    session=c.sessions.get_session(actual_id);assert session.doc_name==DOC and session.recent_questions==[QUERY]
    assert session.active_chunk_index==0 and session.recent_chunk_indices==[0]
    c.prepare.assert_called_once_with(DOC);c.search.assert_called_once_with(QUERY,8)
    assert (len(c.normalized),len(c.answers))==(1,1)


@pytest.mark.parametrize('mode,status,detail',[
 ('missing',404,'document_not_found'),
 ('not_ready',500,"QACoordinator#ask: preparation finished but runtime bundle is unavailable for doc_name='qa.txt'. errors=memory_assets_not_ready")])
def test_missing_assets_stop_before_models(qa_api,mode,status,detail):
    c=qa_api(mode);r=post(c);assert r.status_code==status and r.json()=={'detail':detail}
    assert not c.normalized and not c.answers;c.search.assert_not_called();c.prepare.assert_called_once_with(DOC)
    assert c.sessions.get_session('session').recent_questions==[]
    if mode=='missing':c.loader.source_path.assert_called_once_with(DOC);c.path.stat.assert_called_once_with()
    else:c.loader.source_path.assert_not_called()


def test_invalid_request_has_no_external_calls(qa_api):
    c=qa_api();r=post(c,top_k=0);assert r.status_code==422
    assert r.json()=={'detail':[{'type':'greater_than_equal','loc':['body','top_k'],'msg':'Input should be greater than or equal to 1','input':0,'ctx':{'ge':1}}]}
    c.prepare.assert_not_called();c.provider.complete_text.assert_not_called();assert c.sessions.get_session('session') is None


@pytest.mark.parametrize('mode,detail',[('capacity','context_capacity_exceeded'),('provider','fixed answer failure')])
def test_answer_failure_does_not_advance_history(qa_api,mode,detail):
    c=qa_api(mode);r=post(c);assert r.status_code==500 and r.json()=={'detail':detail}
    assert c.sessions.get_session('session').recent_questions==[]
    assert len(c.normalized)==1 and len(c.answers)==int(mode=='provider')
    c.prepare.assert_called_once_with(DOC);c.provider.count_input_tokens.assert_called_once()


def test_late_answer_does_not_restore_reset_session(qa_api):
    c=qa_api('reset');r=post(c);assert r.status_code==200
    assert r.json()=={'doc_name':DOC,'query':QUERY,'answer':ANSWER,'session_id':'session'}
    assert c.sessions.get_session('session').recent_questions==[] and len(c.answers)==1


def test_low_value_uses_formal_relevance_rejection(qa_api):
    c=qa_api('low');r=post(c);assert r.status_code==201
    assert r.json()=={'doc_name':DOC,'query':QUERY,'answer':'Not found','session_id':'session'}
    assert len(c.normalized)==1 and not c.answers;c.provider.count_input_tokens.assert_not_called()


def assert_no_question_work(c, before):
    c.prepare.assert_not_called()
    c.search.assert_not_called()
    c.provider.complete_text.assert_not_called()
    c.provider.count_input_tokens.assert_not_called()
    c.loader.source_path.assert_not_called()
    assert c.normalized == [] and c.answers == []
    assert c.sessions.session_store == before


@pytest.mark.parametrize('query', ['', ' \n\t\u3000 '], ids=['empty', 'whitespace'])
def test_blank_query_api_rejected_before_session_and_external_work(qa_api, query):
    c = qa_api()
    # An existing session bound to another document must not be switched/reset.
    c.sessions.get_or_create_session('existing', 'protected.txt')
    before = deepcopy(c.sessions.session_store)
    for session_id in ('existing', None):
        response = post(c, query=query, session_id=session_id)
        assert response.status_code == 422
        assert response.json() == {'detail': [{'type': 'value_error',
            'loc': ['body', 'query'], 'msg': 'Value error, question_empty',
            'input': query, 'ctx': {'error': {}}}]}
        assert_no_question_work(c, before)


@pytest.mark.parametrize('query', ['', ' \n\t\u3000 '], ids=['empty', 'whitespace'])
def test_blank_query_direct_service_rejected_before_side_effects(qa_api, query):
    c = qa_api()
    c.sessions.get_or_create_session('existing', 'protected.txt')
    before = deepcopy(c.sessions.session_store)
    for session_id in ('existing', 'new-session'):
        with pytest.raises(ValueError, match='^question_empty$'):
            c.coordinator.ask(question=query, doc_name=DOC, session_id=session_id)
        assert_no_question_work(c, before)


def test_valid_unicode_question_keeps_original_whitespace(qa_api):
    c = qa_api(); question = '  What does the whole book say about 照顧？ 🐈\n  '
    response = post(c, query=question)
    assert response.status_code == 200
    assert response.json() == {'doc_name': DOC, 'query': question, 'answer': ANSWER, 'session_id': 'session'}
    assert c.sessions.get_session('session').recent_questions == [question]
    assert len(c.normalized) == 1 and f'User query: {question}\n' in c.normalized[0]
    assert len(c.answers) == 1
    c.prepare.assert_called_once_with(DOC)
    c.search.assert_called_once_with(QUERY, 8)
