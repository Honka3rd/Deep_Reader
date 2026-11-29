"""Summary API core and minimal legacy flows over raw provider/memory ports."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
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
from document_structure.generated_artifact_source import require_generation_source
from document_structure.structured_document import StructuredDocument
from language.language_code import LanguageCode
from profile.document_profile import DocumentProfile
from section_tasks.chapter_summary_service import ChapterSummaryService
from section_tasks.section_task_context_builder import SectionTaskContextBuilder
from section_tasks.section_task_prompt_builder_factory import SectionTaskPromptBuilderFactory
from section_tasks.section_task_prompt_common import SectionTaskPromptCommon
from section_tasks.summary_interaction_service import SummaryInteractionService
from section_tasks.summary_task_prompt_builder import SummaryTaskPromptBuilder
from section_tasks.topic_guidance_registry import TopicGuidanceRegistry
from shared.task_artifacts import TaskArtifacts
from summary_routes import get_summary_coordinator, router

DOC, OTHER, CHAPTER, SECTION = 'summary.txt', 'other.txt', 'chapter-1', 'section-1'
BODY = 'Mira planted an oak beside the river. She watered it each morning, and the tree grew strong.'
OTHER_BODY = 'The distant town repaired its bridge before the winter storms arrived.'
RAW = BODY + '\n\n' + OTHER_BODY
KEY = 'summary::summary.txt::chapter::chapter-1'
OTHER_KEY = 'summary::summary.txt::chapter::chapter-2'
OLD = {'headline': 'The growing oak', 'body': 'Mira cared for an oak beside the river.',
       'key_points': ['Mira planted the oak.', 'She watered it every morning.']}
NEW = {'headline': 'Daily care', 'body': 'Mira planted and watered an oak that grew strong near the river.',
       'key_points': ['The tree stood by the river.', 'Daily watering helped it grow.']}
LEGACY = 'Mira planted an oak beside the river and watered it every morning.'
LEGACY_NEW = 'Daily watering helped the oak beside the river grow strong.'
FIXED = '2020-01-01T00:00:00+00:00'
TARGET = {'doc_name': DOC, 'target_type': 'chapter', 'chapter_id': CHAPTER, 'source_structure_version': 1}
TARGET_REPLY = {'doc_name': DOC, 'document_id': DOC, 'document_title': 'River Stories',
    'target_type': 'chapter', 'target_id': CHAPTER, 'chapter_id': CHAPTER, 'section_id': None,
    'task_unit_id': None, 'content_block_id': None, 'title': 'The Oak'}
BASE = '/documents/reading-interactions/summary/'


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def policy():
    return {'schema': 'interaction_policy_v1', 'interaction_type': 'summary',
        'prompt': 'summary_interaction_prompt_v1', 'language_policy': 'profile-first-language-v1',
        'language': 'en', 'guard': 'quantity-v1', 'source_policy': 'source-mapped-cjk-v1',
        'source_sha256': sha256(BODY.encode()).hexdigest(),
        'target': [DOC, 'chapter', CHAPTER, CHAPTER, None, None, None],
        'document_incarnation': 'document-1', 'artifact_generation_epoch': 'artifact-1',
        'source_structure_version': 1}


def stored_summary():
    return {'interaction_type': 'summary', 'status': 'completed', 'target_level': 'chapter',
        'target_id': CHAPTER, 'document_id': DOC, 'chapter_id': CHAPTER, 'section_id': None,
        'task_unit_id': None, 'content_block_id': None, 'payload': deepcopy(OLD), 'reason': None,
        'metadata': {'interaction_policy': policy(), 'output_schema_version': 'summary_interaction_v1',
            'prompt_instruction_version': 'summary_interaction_prompt_v1',
            'source_hash': sha256(BODY.encode()).hexdigest(), 'document_language': 'en',
            'context': {'doc_name': DOC}, 'source_structure_version': 1,
            'artifact_id': KEY, 'generated_at': FIXED, 'updated_at': FIXED, 'ancestor_summary_context': {}}}


def document_data(existing):
    chapters = []
    for i, (title, body) in enumerate((('The Oak', BODY), ('The Bridge', OTHER_BODY)), 1):
        chapters.append({'chapter_id': f'chapter-{i}', 'title': title, 'level': 1, 'sections': [
            {'section_id': f'section-{i}', 'section_index': i-1, 'title': title, 'level': 2,
             'content': body, 'char_start': 0, 'char_end': len(body), 'parent_chapter_id': f'chapter-{i}',
             'task_artifacts': {'summary': None, 'quiz': {'items': [{'item_id': 'keep-section', 'prompt': 'Protected?'}]}},
             'task_units': [{'unit_id': f'unit-{i}', 'title': title, 'container_title': title, 'content': body,
                'source_section_ids': [f'section-{i}'], 'parent_section_id': f'section-{i}',
                'is_fallback_generated': False}]}]})
    summaries = {OTHER_KEY: {'protected': 'other summary', 'revision': 19}}
    if existing:
        summaries[KEY] = stored_summary()
    return {'document_id': DOC, 'title': 'River Stories', 'language': 'en', 'raw_text': RAW,
        'chapters': chapters, 'parse_provenance': {'storage_structure_version': 1,
            'interaction_epoch': 'document-1', 'artifact_generation_epoch': 'artifact-1'},
        'document_task_artifacts': {'chapter_artifacts': {'chapter_id::chapter-1': {
            'summary': None, 'quiz': {'items': [{'item_id': 'keep-chapter', 'prompt': 'Protected?'}]}}}, 'metadata': {
            'public_summary': summaries, 'note': {'protected-note': {'text': 'Keep this note', 'revision': 3}},
            'quiz': {'questions': ['keep']}, 'unrelated': {'nested': [1, 2]},
            'task_layout': {'source_hash': sha256(RAW.encode()).hexdigest(),
                'task_unit_split_mode': 'progressive', 'semantic_top_k_candidates': None,
                'resolver_version': 'task_unit_resolver_v3_section_scoped', 'reading_revision': 0}}}}


def protected(state, mode):
    result = deepcopy(state)
    doc = result['document']
    if mode == 'modern':
        doc.document_task_artifacts.metadata['public_summary'].pop(KEY, None)
    elif mode == 'section':
        section = doc.chapters[0].sections[0]
        sections = [replace(section, task_artifacts=replace(section.task_artifacts, summary=None)),
                    *doc.chapters[0].sections[1:]]
        result['document'] = replace(doc, chapters=[replace(doc.chapters[0], sections=sections), *doc.chapters[1:]])
    else:
        artifacts = doc.document_task_artifacts
        chapters = dict(artifacts.chapter_artifacts)
        chapters['chapter_id::chapter-1'] = replace(chapters['chapter_id::chapter-1'], summary=None)
        result['document'] = replace(doc, document_task_artifacts=replace(artifacts, chapter_artifacts=chapters))
    return result


class MemoryRepository:
    def __init__(self, existing):
        self.state = {'document': StructuredDocument.from_dict(document_data(existing)),
            'other': {'doc_name': OTHER, 'body': 'Keep other book', 'artifacts': {'note': 'Keep'}},
            'preferences': {'workspace': 'zh', 'books': {DOC: 'normal', OTHER: 'learning'}}}
        self.calls, self.writes = [], []
        self.attempts = self.commits = 0
        self.fail_commit = False

    def resolve_document_name(self, name):
        pytest.fail('memory profile path must not discover filesystem identities')

    def load_document(self, name):
        assert name == DOC
        self.calls.append(('load', name))
        return deepcopy(self.state['document'])

    def mutate_document_artifacts(self, name, callback):
        assert name == DOC
        assert callback.__module__ == 'section_tasks.summary_interaction_service'
        assert callback.__qualname__ == 'SummaryInteractionService._save.<locals>.mutation'
        self.calls.append(('mutation', name))
        self.attempts += 1
        candidate = deepcopy(self.state['document'])
        artifacts, result = callback(candidate)
        if self.fail_commit:
            raise RuntimeError('memory precommit failure')
        self.state['document'] = replace(candidate, document_task_artifacts=deepcopy(artifacts))
        self.commits += 1
        return deepcopy(result)

    def update_section_summary_artifact(self, *, doc_name, section_id, summary):
        assert (doc_name, section_id) == (DOC, SECTION)
        self.calls.append(('section_save', doc_name, section_id))
        self.attempts += 1
        document = deepcopy(self.state['document'])
        require_generation_source(document, summary, 'section', section_id)
        section = document.chapters[0].sections[0]
        section = replace(section, task_artifacts=replace(section.task_artifacts or TaskArtifacts(), summary=summary))
        self.state['document'] = replace(document, chapters=[replace(document.chapters[0], sections=[section]),
                                                              *document.chapters[1:]])
        self.writes.append(deepcopy(summary))
        self.commits += 1

    def update_chapter_summary_artifact(self, *, doc_name, chapter_key, summary):
        assert (doc_name, chapter_key) == (DOC, 'chapter_id::chapter-1')
        self.calls.append(('chapter_save', doc_name, chapter_key))
        self.attempts += 1
        document = deepcopy(self.state['document'])
        require_generation_source(document, summary, 'chapter', CHAPTER)
        artifacts = document.document_task_artifacts
        chapters = dict(artifacts.chapter_artifacts)
        chapters[chapter_key] = replace(chapters.get(chapter_key) or TaskArtifacts(), summary=summary)
        self.state['document'] = replace(document, document_task_artifacts=replace(artifacts, chapter_artifacts=chapters))
        self.writes.append(deepcopy(summary))
        self.commits += 1

    def __getattr__(self, name):
        pytest.fail('unauthorized summary storage port: ' + name)


@pytest.fixture
def summary_api(monkeypatch):
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(*, existing=True, mode='modern', raw=None, failure=None, stored=None, readonly=False):
            repository = MemoryRepository(existing)
            if stored is not None:
                data = repository.state['document'].to_dict()
                data['document_task_artifacts']['metadata']['public_summary'][KEY] = deepcopy(stored)
                # Metadata accepts raw JSON; only the formal summary domain service
                # may decide whether its persisted payload/identity is reusable.
                repository.state['document'] = StructuredDocument.from_dict(data)
            expected_state = deepcopy(repository.state)
            profile = DocumentProfile('literature', 'A book about patient care.', LanguageCode.EN)
            profile_before = deepcopy(profile)
            accesses = []

            class Unused:
                def __getattr__(self, name):
                    accesses.append(name)
                    pytest.fail('summary attempted preparation/other generation: ' + name)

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
                    raise RuntimeError('private provider failure')
                if failure == 'stale':
                    for state in (repository.state, expected_state):
                        doc = state['document']
                        state['document'] = replace(doc, parse_provenance={**doc.parse_provenance,
                                                                          'artifact_generation_epoch': 'artifact-2'})
                return raw if raw is not None else (json.dumps(NEW) if mode == 'modern' else LEGACY)

            capacity = SimpleNamespace(max_output_tokens=2000, input_token_limit=Mock(return_value=100000))
            provider = SimpleNamespace(complete_text=Mock(side_effect=complete),
                get_model_capabilities=Mock(return_value=capacity), effective_output_budget=2000,
                count_input_tokens=Mock(return_value=100))
            if readonly:
                def forbidden_provider(*args, **kwargs):
                    pytest.fail('read/reuse of stored summary attempted provider work')
                provider.complete_text.side_effect = forbidden_provider
                provider.get_model_capabilities.side_effect = forbidden_provider
                provider.count_input_tokens.side_effect = forbidden_provider
            repository.fail_commit = failure == 'storage'
            modern = SummaryInteractionService(repository, provider)
            common = SectionTaskPromptCommon(TopicGuidanceRegistry(semantic_match_enabled=False))
            legacy = ChapterSummaryService(provider, SectionTaskContextBuilder(),
                SectionTaskPromptBuilderFactory(SummaryTaskPromptBuilder(common), None, None), unused)
            coordinator = SectionTaskCoordinator(unused, repository, profiles, legacy, unused, unused, unused,
                                                  summary_interaction_service=modern)
            app = FastAPI()
            app.include_router(router)
            app.dependency_overrides[get_summary_coordinator] = lambda: coordinator

            def cleanup():
                app.dependency_overrides.clear()
                if readonly:
                    assert repository.state == expected_state, 'stored summary read changed memory data'
                    assert repository.attempts == repository.commits == 0
                    provider.complete_text.assert_not_called()
                    provider.get_model_capabilities.assert_not_called()
                    provider.count_input_tokens.assert_not_called()
                assert protected(repository.state, mode) == protected(expected_state, mode)
                assert profile == profile_before and not accesses
                assert config_factory.call_args_list == [call(namespace=DOC,
                    identity_resolver=repository.resolve_document_name)] * profiles.exists.call_count
                assert profiles.load.call_args_list == [call(config)] * profiles.exists.call_count
                forbidden = ('main', 'llm', 'llama_index', 'openai', 'faiss', 'embeddings', 'psycopg',
                    'psycopg2', 'config.container', 'learning.worker', 'document_preparation',
                    'document_structure.structured_document_store',
                    'document_structure.structured_document_artifact_repository',
                    'section_tasks.analysis_interaction_llm_generator', 'section_tasks.quiz_interaction_llm_generator',
                    'section_tasks.critical_thinking_llm_generator')
                assert not [n for n in (sys.modules.keys() - modules_before) if any(n == p or n.startswith(p+'.') for p in forbidden)]

            stack.callback(cleanup)
            client = stack.enter_context(TestClient(app))
            return SimpleNamespace(client=client, repository=repository, provider=provider, profiles=profiles,
                before=deepcopy(repository.state), expected_state=expected_state, mode=mode, prompts=prompts,
                capacity=capacity)
        yield create


def post(case, action):
    reply = case.client.post(BASE+action, json={'target': TARGET})
    assert 'cache-control' not in reply.headers
    assert reply.headers['content-type'] == 'application/json'
    return reply


def assert_response(reply, *, status='completed', payload=None, reason=None):
    assert reply.status_code == (502 if status == 'generation_failed' else 200)
    result = reply.json()
    envelope = result['envelope']
    when = envelope['generated_at'] if status == 'completed' else None
    if when:
        assert datetime.fromisoformat(when).tzinfo is not None
    assert result == {'envelope': {'target': TARGET_REPLY, 'interaction_type': 'summary', 'status': status,
        'artifact_id': KEY if status == 'completed' else None, 'session_id': None,
        'generated_at': when, 'updated_at': when, 'source_structure_version': 1,
        'source_hash': sha256(BODY.encode()).hexdigest(), 'schema_version': 'summary_interaction_v1',
        'prompt_instruction_version': 'summary_interaction_prompt_v1', 'reason': reason,
        'artifact_context_metadata': None}, 'payload': payload}
    return when


def assert_counts(c, *, requests, models, attempts, commits):
    assert c.provider.complete_text.call_count == models == len(c.prompts)
    assert (c.repository.attempts, c.repository.commits) == (attempts, commits)
    expected_calls = [('load', DOC), ('load', DOC)]
    if attempts:
        expected_calls.append(('mutation', DOC))
    expected_calls += [('load', DOC), ('load', DOC)] * (requests-1)
    assert c.repository.calls == expected_calls
    assert c.profiles.exists.call_count == c.profiles.load.call_count == requests*2
    assert c.provider.get_model_capabilities.call_count == models*2
    assert c.provider.count_input_tokens.call_count == models*2
    assert c.capacity.input_token_limit.call_args_list == [call(2000)]*(models*2)
    assert [x.args[0] for x in c.provider.count_input_tokens.call_args_list] == [p for p in c.prompts for _ in range(2)]
    assert all('Return only JSON:' in p and 'English' in p for p in c.prompts)


def assert_saved(c, payload, when):
    record = c.repository.state['document'].document_task_artifacts.metadata['public_summary'][KEY]
    assert record['payload'] == payload
    assert (record['document_id'], record['target_level'], record['target_id'], record['chapter_id']) == (DOC, 'chapter', CHAPTER, CHAPTER)
    assert record['metadata']['interaction_policy'] == policy()
    assert record['metadata']['generated_at'] == record['metadata']['updated_at'] == when
    assert record['metadata']['source_hash'] == sha256(BODY.encode()).hexdigest()
    assert record['metadata']['context'] == {'doc_name': DOC}
    assert record['metadata']['ancestor_summary_context'] == {}


def test_missing_read_is_pure(summary_api):
    c = summary_api(existing=False)
    assert_response(post(c, 'read'), status='not_generated')
    assert c.repository.state == c.before
    assert_counts(c, requests=1, models=0, attempts=0, commits=0)


def test_saved_read_and_generate_reuse_without_model(summary_api):
    c = summary_api()
    for action in ('read', 'generate'):
        assert assert_response(post(c, action), payload=OLD) == FIXED
    assert c.repository.state == c.before
    assert_counts(c, requests=2, models=0, attempts=0, commits=0)


def test_generate_saves_complete_payload_then_reads(summary_api):
    c = summary_api(existing=False)
    when = assert_response(post(c, 'generate'), payload=NEW)
    assert_saved(c, NEW, when)
    assert assert_response(post(c, 'read'), payload=NEW) == when
    assert_counts(c, requests=2, models=1, attempts=1, commits=1)


def test_refresh_replaces_only_selected_summary(summary_api):
    c = summary_api()
    when = assert_response(post(c, 'refresh'), payload=NEW)
    assert_saved(c, NEW, when)
    assert c.repository.state['document'].document_task_artifacts.metadata['public_summary'][KEY]['payload'] != OLD
    assert_counts(c, requests=1, models=1, attempts=1, commits=1)


@pytest.mark.parametrize('raw,reason', [
    ('not json', 'Expecting value: line 1 column 1 (char 0)'),
    (json.dumps({**NEW, 'body': '  '}), 'summary body must contain 1..12000 characters'),
    (json.dumps({**NEW, 'body': 3}), 'summary body must contain 1..12000 characters'),
], ids=['invalid-json', 'blank-body', 'wrong-type'])
def test_invalid_output_preserves_saved_summary(summary_api, raw, reason):
    c = summary_api(raw=raw)
    assert_response(post(c, 'refresh'), status='generation_failed', reason=reason)
    assert c.repository.state == c.before
    assert_counts(c, requests=1, models=1, attempts=0, commits=0)


@pytest.mark.parametrize('failure', ['provider', 'storage'])
def test_external_failure_preserves_saved_summary(summary_api, failure):
    c = summary_api(failure=failure)
    reply = post(c, 'refresh')
    assert_response(reply, status='generation_failed', reason='summary_generation_failed')
    assert 'private provider' not in reply.text and 'memory precommit' not in reply.text
    assert c.repository.state == c.before
    assert_counts(c, requests=1, models=1, attempts=int(failure == 'storage'), commits=0)


def test_source_change_during_generation_refuses_publication(summary_api):
    c = summary_api(failure='stale')
    assert_response(post(c, 'refresh'), status='generation_failed', reason='summary_target_stale')
    assert c.repository.state == c.expected_state
    assert c.repository.state['document'].parse_provenance['artifact_generation_epoch'] == 'artifact-2'
    assert c.repository.state['document'].document_task_artifacts == c.before['document'].document_task_artifacts
    assert_counts(c, requests=1, models=1, attempts=1, commits=0)


def generation_source(level):
    hierarchy = [(f'chapter-{i}', title, [(f'section-{i}', title, body,
        [(f'unit-{i}', title, title, body, [(f'unit-{i}:content:0', body)])])])
        for i, (title, body) in enumerate((('The Oak', BODY), ('The Bridge', OTHER_BODY)), 1)]
    return {'version': 1, 'document_id': DOC, 'incarnation': 'document-1', 'rename_epoch': 'artifact-1',
        'structure_version': 1, 'reading_revision': 0, 'content_epochs': digest({}),
        'level': level, 'target_id': SECTION if level == 'section' else CHAPTER, 'effective_digest': digest(hierarchy)}


@pytest.mark.parametrize('level', ['section', 'chapter'])
def test_legacy_generate_reuse_and_explicit_refresh(summary_api, level):
    c = summary_api(mode=level)
    endpoint = '/documents/section-summary' if level == 'section' else '/documents/summarize-chapter'
    body = {'doc_name': DOC, 'task_unit_split_mode': 'progressive'}
    if level == 'section':
        body['section_id'] = SECTION
        identity = {'section_id': SECTION}
    else:
        body.update(chapter_id=CHAPTER, chapter_title='Ignored title')
        identity = {'chapter_title': 'Ignored title'}  # Existing route echoes requested title.
    for index, (refresh, text, cache) in enumerate(((False, LEGACY, False), (False, LEGACY, True), (True, LEGACY_NEW, False))):
        if refresh:
            c.provider.complete_text.side_effect = lambda prompt: c.prompts.append(prompt) or LEGACY_NEW
        reply = c.client.post(endpoint, json={**body, 'refresh_summary': refresh})
        assert reply.status_code == 200 and 'cache-control' not in reply.headers
        assert reply.json() == {'doc_name': DOC, **identity, 'success': True, 'result': text, 'reason': None, 'cache_hit': cache}
        doc = c.repository.state['document']
        artifact = (doc.chapters[0].sections[0].task_artifacts.summary if level == 'section'
                    else doc.document_task_artifacts.chapter_artifacts['chapter_id::chapter-1'].summary)
        assert artifact.content == text and artifact.language == 'en'
        assert artifact.source_hash == sha256(BODY.encode()).hexdigest()
        assert artifact.prompt_version == level+'_summary_v1'
        assert artifact.task_unit_split_mode == 'progressive' and artifact.semantic_top_k_candidates is None
        assert artifact.metadata['generation_source'] == generation_source(level)
        assert artifact.metadata['source_section_id'] == SECTION and artifact.metadata['source_task_unit_id'] == 'unit-1'
        if level == 'chapter':
            assert artifact.metadata['chapter_id'] == CHAPTER and artifact.metadata['chapter_title'] == 'The Oak'
        assert datetime.fromisoformat(artifact.generated_at).tzinfo is not None
        expected = 1 if index < 2 else 2
        assert c.provider.complete_text.call_count == c.repository.attempts == c.repository.commits == expected
    assert c.repository.calls == [('load', DOC),
        ('section_save', DOC, SECTION) if level == 'section' else ('chapter_save', DOC, 'chapter_id::chapter-1'),
        ('load', DOC), ('load', DOC),
        ('section_save', DOC, SECTION) if level == 'section' else ('chapter_save', DOC, 'chapter_id::chapter-1')]
    assert c.profiles.exists.call_count == c.profiles.load.call_count == 3
    c.provider.get_model_capabilities.assert_not_called()
    c.provider.count_input_tokens.assert_not_called()
    assert len(c.prompts) == 2 and all(BODY in p and OTHER_BODY not in p for p in c.prompts)
    assert all('Task Type: summary' in p and 'English' in p for p in c.prompts)


@pytest.mark.parametrize('field,value,action', [
    ('document_id', 'private-other-document.txt', 'read'),
    ('target_id', 'private-other-target', 'generate'),
    ('chapter_id', 'private-other-parent', 'generate'),
    ('interaction_type', 'analysis', 'read'),
    ('target_level', 'section', 'read'),
    ('section_id', 'private-unexpected-section', 'read'),
    ('task_unit_id', 'private-unexpected-unit', 'generate'),
    ('content_block_id', 'private-unexpected-block', 'read'),
], ids=['wrong-book', 'wrong-target-reuse', 'wrong-parent-reuse', 'wrong-kind',
        'wrong-level', 'unexpected-section', 'unexpected-unit-reuse', 'unexpected-block'])
def test_saved_summary_identity_is_independent_of_policy(summary_api, field, value, action):
    original = stored_summary()
    record = deepcopy(original)
    record[field] = value
    assert [key for key in original if original[key] != record[key]] == [field]
    assert record['metadata']['interaction_policy'] == policy()
    assert record['payload'] == OLD
    c = summary_api(stored=record, readonly=True)
    assert_corrupt_summary(c, action)


def assert_corrupt_summary(c, action):
    reply = post(c, action)
    assert reply.status_code == 503
    assert reply.json() == {'detail': 'summary_storage_invalid'}
    assert 'private' not in reply.text and 'stored-only-value' not in reply.text
    assert OTHER not in reply.text and BODY not in reply.text
    assert c.repository.state == c.before
    assert_counts(c, requests=1, models=0, attempts=0, commits=0)


@pytest.mark.parametrize('field,value,action', [
    ('body', {'private': 'stored-only-value'}, 'read'),
    ('body', '  \n ', 'generate'),
    ('headline', None, 'read'),
    ('body', 'x' * 12001, 'read'),
    ('key_points', ['valid', {'private': 'stored-only-value'}], 'generate'),
    ('key_points', ['point'] * 13, 'read'),
], ids=['wrong-type', 'blank-reuse', 'missing-headline', 'body-over-limit',
        'wrong-point-reuse', 'too-many-points'])
def test_saved_summary_payload_uses_domain_validation(summary_api, field, value, action):
    original = stored_summary()
    record = deepcopy(original)
    if value is None:
        del record['payload'][field]
    else:
        record['payload'][field] = value
    assert {k: v for k, v in record.items() if k != 'payload'} == {
        k: v for k, v in original.items() if k != 'payload'}
    c = summary_api(stored=record, readonly=True)
    assert_corrupt_summary(c, action)


def test_corrupt_summary_refresh_does_not_implicitly_repair(summary_api):
    record = stored_summary()
    record['payload']['body'] = {'private': 'stored-only-value'}
    c = summary_api(stored=record, readonly=True)
    assert_corrupt_summary(c, 'refresh')


def test_saved_summary_response_validation_does_not_leak_metadata(summary_api):
    record = stored_summary()
    record['metadata']['generated_at'] = {'private': 'stored-only-value'}
    c = summary_api(stored=record, readonly=True)
    # Payload and identity are valid; the real response schema rejects this field.
    assert_corrupt_summary(c, 'read')


@pytest.mark.parametrize('policy_field,old_value', [
    ('prompt', 'summary_interaction_prompt_previous'),
    ('artifact_generation_epoch', 'artifact-previous'),
], ids=['old-prompt', 'old-source-generation'])
def test_valid_but_old_summary_remains_stale_without_repair(summary_api, policy_field, old_value):
    record = stored_summary()
    record['metadata']['interaction_policy'][policy_field] = old_value
    c = summary_api(stored=record, readonly=True)
    reply = post(c, 'read')
    assert reply.status_code == 409
    assert reply.json() == {'envelope': {
        'target': TARGET_REPLY, 'interaction_type': 'summary', 'status': 'stale_target',
        'artifact_id': None, 'session_id': None, 'generated_at': None, 'updated_at': None,
        'source_structure_version': 1, 'source_hash': sha256(BODY.encode()).hexdigest(),
        'schema_version': 'summary_interaction_v1',
        'prompt_instruction_version': 'summary_interaction_prompt_v1',
        'reason': 'summary_source_stale', 'artifact_context_metadata': None}, 'payload': None}
    assert c.repository.state == c.before
    assert_counts(c, requests=1, models=0, attempts=0, commits=0)
