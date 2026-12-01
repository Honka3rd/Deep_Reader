"""Insight API uses real parsing/cache/publication with only memory external ports."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import app.section_task_coordinator as coordinator_module
from app.section_task_coordinator import SectionTaskCoordinator
from document_structure.structured_document import StructuredDocument
from language.language_code import LanguageCode
from profile.document_profile import DocumentProfile
from section_tasks.analysis_interaction_llm_generator import AnalysisInteractionLLMGenerator
from section_tasks.analysis_interaction_service import AnalysisInteractionService
from section_tasks.analysis_interaction_orchestrator import AnalysisInteractionOrchestrator
from section_tasks.reading_interaction_artifact_store import DocumentReadingInteractionArtifactStore
from insight_routes import get_insight_coordinator, router

DOC, OTHER, CHAPTER, SECTION = 'insight.txt', 'other.txt', 'chapter-1', 'section-1'
BODY = ('Mira planted an oak beside the river. She watered it every morning and protected its roots '
        'with fallen leaves. During the summer, her neighbors carried water from the well to help '
        'the young tree survive. In autumn, birds rested on its branches while children watched '
        'from the path. Mira explained that patient daily care mattered more than one large effort. '
        'The following spring, new leaves appeared, and the neighbors celebrated the healthy tree '
        'by placing a wooden bench nearby.')
OTHER_BODY = 'The distant town repaired its bridge before the winter storms arrived.'
RAW = BODY+'\n\n'+OTHER_BODY
KEY, OTHER_KEY = 'analysis::insight.txt::chapter::chapter-1', 'analysis::insight.txt::chapter::chapter-2'
BASE = '/documents/reading-interactions/insight/'
TARGET = {'doc_name': DOC, 'target_type': 'chapter', 'chapter_id': CHAPTER, 'source_structure_version': 1}
TARGET_REPLY = {'doc_name': DOC, 'document_id': DOC, 'document_title': 'River Stories',
    'target_type': 'chapter', 'target_id': CHAPTER, 'chapter_id': CHAPTER, 'section_id': None,
    'task_unit_id': None, 'content_block_id': None, 'title': 'The Oak'}
OLD = {'summary':'Daily care supports the oak.', 'reasoning':'Mira waters the oak each morning.',
       'explanation':'The oak makes patient care visible.'}
NEW = {'summary':'The oak turns private patience into shared responsibility.',
       'reasoning':'Neighbors carry water during summer, extending Mira’s daily care beyond one person.',
       'explanation':'The wooden bench makes that care a lasting place for the community.'}
OLD_PUBLIC = {**OLD,'interpretation':OLD['reasoning'],'key_points':[]}
NEW_PUBLIC = {**NEW,'interpretation':NEW['reasoning'],'key_points':[]}


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def policy():
    return {'schema': 'interaction_policy_v1', 'interaction_type': 'analysis',
        'prompt': 'analysis_interaction_prompt_v7', 'language_policy': 'profile-first-language-v1',
        'language': 'en', 'guard': 'fragment-evidence-v2', 'source_policy': 'source-mapped-cjk-v1',
        'source_sha256': sha256(BODY.encode()).hexdigest(),
        'target': [DOC, 'chapter', CHAPTER, CHAPTER, None, None, None],
        'document_incarnation': 'document-1', 'artifact_generation_epoch': 'artifact-1',
        'source_structure_version': 1}


def stored_analysis():
    return {'artifact_id': KEY, 'artifact_type': 'analysis', 'status': 'completed',
        'target': {'target_level': 'chapter', 'target_id': CHAPTER, 'document_id': DOC,
            'chapter_id': CHAPTER, 'section_id': None, 'task_unit_id': None, 'content_block_id': None},
        'payload': deepcopy(OLD), 'reason': None, 'source_structure_version': 1, 'source_hash': None,
        'metadata': {'interaction_policy': policy(), 'output_schema_version': 'analysis_interaction_v1',
            'prompt_instruction_version': 'analysis_interaction_prompt_v7',
            'context': {'doc_name': DOC}, 'artifact_id': KEY}}


def document_data(existing):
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
    if existing:
        analyses[KEY] = stored_analysis()
    return {'document_id': DOC, 'title': 'River Stories', 'language': 'en', 'raw_text': RAW,
        'chapters': chapters, 'parse_provenance': {'storage_structure_version': 1,
            'interaction_epoch': 'document-1', 'artifact_generation_epoch': 'artifact-1'},
        'document_task_artifacts': {'chapter_artifacts': {'chapter_id::chapter-1': {
            'summary': {'content': 'Protected chapter summary'}, 'quiz': {'items': [{'question_id':'keep','question_text':'Protected?','answer_text':'Yes'}]}}}, 'metadata': {
            'reading_interaction_artifacts': {'analysis': analyses, 'quiz': {'keep-quiz': {'protected': True}}},
            'public_summary': {'protected-summary': {'body': 'Keep this summary'}},
            'note': {'protected-note': {'text': 'Keep this note', 'revision': 3}},
            'unrelated': {'nested': [1, 2]},
            'task_layout': {'source_hash': sha256(RAW.encode()).hexdigest(),
                'task_unit_split_mode': 'progressive', 'semantic_top_k_candidates': None,
                'resolver_version': 'task_unit_resolver_v3_section_scoped', 'reading_revision': 0}}}}


def protected(state, mode):
    result = deepcopy(state)
    doc = result['document']
    if mode == 'modern':
        doc.document_task_artifacts.metadata['reading_interaction_artifacts']['analysis'].pop(KEY, None)
    return result


class MemoryRepository:
    def __init__(self, existing):
        self.state = {'document': StructuredDocument.from_dict(document_data(existing)),
            'other': {'doc_name': OTHER, 'body': 'Keep other book', 'artifacts': {'analysis': 'Keep'}},
            'preferences': {'workspace': 'zh', 'books': {DOC: 'normal', OTHER: 'learning'}}}
        self.calls = []
        self.attempts = self.commits = 0
        self.fail_commit = False

    def resolve_document_name(self, name):
        pytest.fail('memory profile must not discover filesystem identities')

    def load_document(self, name):
        assert name == DOC
        self.calls.append(('load', name))
        return deepcopy(self.state['document'])

    def mutate_document_artifacts(self, name, callback):
        assert name == DOC
        assert callback.__module__ == 'section_tasks.reading_interaction_artifact_store'
        assert callback.__qualname__ == 'DocumentReadingInteractionArtifactStore._save_common_artifact.<locals>.mutation'
        self.calls.append(('mutation', name))
        self.attempts += 1
        candidate = deepcopy(self.state['document'])
        artifacts, result = callback(candidate)
        if self.fail_commit:
            raise RuntimeError('memory precommit failure')
        self.state['document'] = replace(candidate, document_task_artifacts=deepcopy(artifacts))
        self.commits += 1
        return deepcopy(result)

    def __getattr__(self, name):
        pytest.fail('unauthorized insight storage port: '+name)


@pytest.fixture
def insight_api(monkeypatch):
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(*, existing=True, mode='modern', raw=None, failure=None, short=False):
            repository = MemoryRepository(existing)
            if short:
                doc = repository.state['document']; chapter = doc.chapters[0]; section = chapter.sections[0]
                unit = replace(section.task_units[0], content='Small', content_blocks=[])
                repository.state['document'] = replace(doc, chapters=[replace(chapter, sections=[
                    replace(section, content='Small', task_units=[unit])]), *doc.chapters[1:]])
            expected_state = deepcopy(repository.state)
            profile = DocumentProfile('literature', 'A book about patient care.', LanguageCode.EN)
            profile_before = deepcopy(profile)
            accesses = []

            class Unused:
                def __getattr__(self, name):
                    accesses.append(name)
                    pytest.fail('insight attempted preparation/other generation: '+name)

            unused = Unused()
            config = SimpleNamespace(doc_name=DOC)
            config_factory = Mock(return_value=config)
            monkeypatch.setattr(coordinator_module, 'FaissStorageConfig', config_factory)
            profiles = SimpleNamespace(exists=Mock(return_value=True), load=Mock(side_effect=lambda config: deepcopy(profile)))
            prompts = []

            def complete(prompt):
                prompts.append(prompt)
                assert BODY in prompt and OTHER_BODY not in prompt
                if failure == 'provider':
                    raise RuntimeError('fixed provider failure')
                if failure == 'stale':
                    for state in (repository.state, expected_state):
                        doc = state['document']
                        state['document'] = replace(doc, parse_provenance={**doc.parse_provenance,
                                                                          'artifact_generation_epoch': 'artifact-2'})
                return raw if raw is not None else json.dumps(NEW)

            provider = SimpleNamespace(complete_text=Mock(side_effect=complete))
            repository.fail_commit = failure == 'storage'
            modern = AnalysisInteractionOrchestrator(service=AnalysisInteractionService(AnalysisInteractionLLMGenerator(provider)),
                                                 artifact_store=DocumentReadingInteractionArtifactStore(repository))
            def new_coordinator():
                return SectionTaskCoordinator(unused, repository, profiles, unused, unused, unused, unused,
                                               analysis_interaction_orchestrator=modern)
            coordinator = new_coordinator()
            app = FastAPI()
            app.include_router(router)
            app.dependency_overrides[get_insight_coordinator] = lambda: coordinator

            def cleanup():
                app.dependency_overrides.clear()
                assert protected(repository.state, mode) == protected(expected_state, mode)
                assert profile == profile_before and not accesses
                assert config_factory.call_args_list == [call(namespace=DOC,
                    identity_resolver=repository.resolve_document_name)] * profiles.exists.call_count
                assert profiles.load.call_args_list == [call(config)] * profiles.exists.call_count
                forbidden = ('main', 'llm', 'llama_index', 'openai', 'faiss', 'embeddings', 'psycopg',
                    'psycopg2', 'config.container', 'learning.worker', 'document_preparation',
                    'document_structure.structured_document_store',
                    'document_structure.structured_document_artifact_repository',
                    'section_tasks.quiz_interaction_llm_generator', 'section_tasks.critical_thinking_llm_generator')
                assert not [n for n in (sys.modules.keys() - modules_before) if any(n == p or n.startswith(p+'.') for p in forbidden)]

            stack.callback(cleanup)
            client = stack.enter_context(TestClient(app))
            def rebuild():
                app.dependency_overrides[get_insight_coordinator] = new_coordinator
            return SimpleNamespace(client=client, repository=repository, provider=provider, profiles=profiles,
                before=deepcopy(repository.state), expected_state=expected_state, mode=mode, prompts=prompts, rebuild=rebuild)
        yield create


def post(case, action):
    reply = case.client.post(BASE+action, json={'target': TARGET})
    assert 'cache-control' not in reply.headers
    assert reply.headers['content-type'] == 'application/json'
    return reply


def assert_response(reply, *, status='completed', payload=None, reason=None):
    assert reply.status_code == (502 if status == 'generation_failed' else 200)
    assert reply.json() == {'envelope': {'target': TARGET_REPLY, 'interaction_type': 'analysis', 'status': status,
        'artifact_id': KEY if status in ('completed','insufficient_content') else None, 'session_id': None,
        'generated_at': None, 'updated_at': None, 'source_structure_version': None, 'source_hash': None,
        'schema_version': None if status == 'not_generated' else 'analysis_interaction_v1',
        'prompt_instruction_version': None if status == 'not_generated' else 'analysis_interaction_prompt_v7',
        'reason': reason, 'artifact_context_metadata': None}, 'payload': payload}


def assert_counts(c, calls, *, requests, models, attempts, commits):
    assert c.provider.complete_text.call_count == models == len(c.prompts)
    assert (c.repository.attempts, c.repository.commits) == (attempts, commits)
    assert c.repository.calls == calls
    assert c.profiles.exists.call_count == c.profiles.load.call_count == requests
    if c.mode == 'modern':
        assert all('interpretive reading insight' in p and 'English' in p for p in c.prompts)
        assert all(BODY in p and OTHER_BODY not in p for p in c.prompts)


def assert_saved(c, payload):
    record = c.repository.state['document'].document_task_artifacts.metadata['reading_interaction_artifacts']['analysis'][KEY]
    assert record['payload'] == payload
    assert record['target'] == {'target_level': 'chapter', 'target_id': CHAPTER, 'document_id': DOC,
        'chapter_id': CHAPTER, 'section_id': None, 'task_unit_id': None, 'content_block_id': None}
    assert record['artifact_id'] == record['metadata']['artifact_id'] == KEY
    assert record['artifact_type'] == 'analysis' and record['status'] == 'completed' and record['reason'] is None
    assert record['source_structure_version'] == 1
    assert record['metadata']['interaction_policy'] == policy()
    assert record['metadata']['prompt_instruction_version'] == 'analysis_interaction_prompt_v7'
    assert record['metadata']['context']['doc_name'] == DOC
    assert record['metadata']['output_schema_version'] == 'analysis_interaction_v1'


L = ('load', DOC)
M = ('mutation', DOC)


def test_missing_read_is_pure(insight_api):
    c = insight_api(existing=False)
    assert_response(post(c, 'read'), status='not_generated')
    assert c.repository.state == c.before
    assert_counts(c, [L, L], requests=1, models=0, attempts=0, commits=0)


def test_valid_read_and_generate_reuse(insight_api):
    c = insight_api()
    for action in ('read', 'generate'):
        assert_response(post(c, action), payload=OLD_PUBLIC)
    assert_saved(c, OLD)
    assert c.repository.state == c.before
    assert_counts(c, [L, L, L, L], requests=2, models=0, attempts=0, commits=0)


def test_generate_save_and_new_coordinator_read(insight_api):
    c = insight_api(existing=False)
    assert_response(post(c, 'generate'), payload=NEW_PUBLIC)
    assert_saved(c, NEW)
    c.rebuild()
    assert_response(post(c, 'read'), payload=NEW_PUBLIC)
    assert_counts(c, [L, L, M, L, L], requests=2, models=1, attempts=1, commits=1)


def test_refresh_only_target_analysis(insight_api):
    c = insight_api()
    assert_response(post(c, 'refresh'), payload=NEW_PUBLIC)
    assert_saved(c, NEW)
    assert_response(post(c, 'read'), payload=NEW_PUBLIC)
    assert_counts(c, [L, M, L, L], requests=2, models=1, attempts=1, commits=1)


@pytest.mark.parametrize('raw,reason', [
    ('not JSON','invalid analysis JSON: Expecting value'),
    (json.dumps({'reasoning':'Mira waters the oak.','explanation':'Daily care matters.'}),"analysis output missing non-empty 'summary'"),
    (json.dumps({**NEW,'reasoning':17}),"analysis output missing non-empty 'reasoning'"),
    (json.dumps({**NEW,'explanation':' '}),"analysis output missing non-empty 'explanation'")],
    ids=['invalid_json','missing_field','wrong_type','blank_content'])
def test_invalid_model_output_preserves_old_analysis(insight_api, raw, reason):
    c = insight_api(raw=raw)
    assert_response(post(c, 'refresh'), status='generation_failed', reason=reason)
    assert c.repository.state == c.before
    assert_counts(c, [L], requests=1, models=1, attempts=0, commits=0)


@pytest.mark.parametrize('failure,detail', [('provider', 'fixed provider failure'), ('storage', 'memory precommit failure')])
def test_external_failure_preserves_analysis(insight_api, failure, detail):
    c = insight_api(failure=failure)
    reply = post(c, 'refresh')
    assert reply.status_code == 500 and reply.json() == {'detail': detail}
    assert c.repository.state == c.before
    attempts = int(failure == 'storage')
    assert_counts(c, [L]+[M]*attempts, requests=1, models=1, attempts=attempts, commits=0)


def test_late_source_change_blocks_publication(insight_api):
    c = insight_api(failure='stale')
    reply = post(c, 'refresh')
    assert reply.status_code == 409 and reply.json() == {'detail': 'stale_interaction_write'}
    assert c.repository.state == c.expected_state
    assert c.repository.state['document'].document_task_artifacts == c.before['document'].document_task_artifacts
    assert_counts(c, [L, M], requests=1, models=1, attempts=1, commits=0)



def test_insufficient_source_never_calls_provider(insight_api):
    c=insight_api(existing=False,short=True)
    assert_response(post(c,'generate'),status='insufficient_content',reason='target content is too short for analysis')
    record=c.repository.state['document'].document_task_artifacts.metadata['reading_interaction_artifacts']['analysis'][KEY]
    assert record['status']=='insufficient_content' and record['payload']=={}
    assert_counts(c,[L,L,M],requests=1,models=0,attempts=1,commits=1)


def test_missing_target_never_publishes(insight_api):
    c=insight_api()
    reply=c.client.post(BASE+'generate',json={'target':{**TARGET,'chapter_id':'absent'}})
    assert reply.status_code==404 and 'cache-control' not in reply.headers
    assert reply.json()=={'detail':"chapter_id 'absent' not found in document 'insight.txt'"}
    assert c.repository.state==c.before
    assert_counts(c,[L],requests=0,models=0,attempts=0,commits=0)
