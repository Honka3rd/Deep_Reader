"""Section note API with real coordinator/service/resolver and memory callbacks."""
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
import json
import re
import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.section_task_coordinator import SectionTaskCoordinator
from document_structure.structured_document import StructuredDocument
from note_routes import get_note_coordinator, router


DOC, OTHER, CHAPTER, SECTION = 'book.txt', 'other.txt', 'chapter-1', 'section-1'
BODY = '正文保持完整。\n第二行。'
TEXT = '  中文筆記\n第二行 café 🐈  '
UPDATED = '更新內容\n仍保留前後空白  '
BASE = '/documents/reading-interactions/note/'
TARGET = {'doc_name': DOC, 'target_type': 'section', 'chapter_id': CHAPTER,
          'section_id': SECTION, 'source_structure_version': 1}
IDENTITY = ['section', SECTION, CHAPTER, SECTION, None, None]
KEY = sha256(json.dumps(IDENTITY).encode()).hexdigest()
OTHER_KEY = sha256(json.dumps(['section', 'section-2', CHAPTER, 'section-2', None, None]).encode()).hexdigest()
TARGET_RESPONSE = {'doc_name': DOC, 'document_id': DOC, 'document_title': '測試書籍',
    'target_type': 'section', 'target_id': SECTION, 'chapter_id': CHAPTER, 'section_id': SECTION,
    'task_unit_id': None, 'content_block_id': None, 'title': '第一節'}


def document_json():
    return {'document_id': DOC, 'title': '測試書籍', 'language': 'zh', 'raw_text': BODY,
        'chapters': [{'chapter_id': CHAPTER, 'title': '第一章', 'level': 1, 'sections': [
            {'section_id': SECTION, 'section_index': 0, 'title': '第一節', 'level': 2,
             'content': BODY, 'char_start': 0, 'char_end': len(BODY), 'parent_chapter_id': CHAPTER,
             'task_units': []},
            {'section_id': 'section-2', 'section_index': 1, 'title': '第二節', 'level': 2,
             'content': '其他正文', 'char_start': 20, 'char_end': 24, 'parent_chapter_id': CHAPTER,
             'task_units': []}]}],
        'parse_provenance': {'storage_structure_version': 1, 'interaction_epoch': 'source-1',
                             'artifact_generation_epoch': 'artifact-1'},
        'document_task_artifacts': {'chapter_artifacts': {}, 'metadata': {
            'note': {OTHER_KEY: {'note': {'note_id': 'b'*32, 'text': '另一目標的筆記', 'revision': 3,
                'created_at': '2020-01-01T00:00:00+00:00', 'updated_at': '2020-01-02T00:00:00+00:00'},
                'target': ['section', 'section-2', CHAPTER, 'section-2', None, None],
                'source': 'protected-other-source', 'epoch': 'protected-other-epoch'}},
            'public_summary': {'other-target': {'body': '保護摘要'}},
            'quiz': {'other-target': ['protected-question']}, 'unrelated': {'nested': [1, 2]}}}}


def token(epoch=''):
    # Independent implementation of the documented editor binding, literal source.
    source = sha256(json.dumps([DOC, 1, 'source-1',
        [(CHAPTER, [(SECTION, []), ('section-2', [])])], IDENTITY, BODY],
        ensure_ascii=False).encode()).hexdigest()
    return sha256(json.dumps([source, epoch, '', 'artifact-1', 0]).encode()).hexdigest()


def protected(state):
    value = deepcopy(state)
    document = value['documents'][DOC]
    artifacts = document.document_task_artifacts
    metadata = deepcopy(artifacts.metadata)
    metadata['note'].pop(KEY, None)  # Only this exact target may change.
    value['documents'][DOC] = replace(document, document_task_artifacts=replace(artifacts, metadata=metadata))
    return value


class MemoryRepository:
    def __init__(self):
        self.state = {'documents': {DOC: StructuredDocument.from_dict(document_json()),
            OTHER: {'text': 'Unrelated book', 'notes': ['untouched']}},
            'preferences': {'workspace': 'zh', 'books': {DOC: 'normal', OTHER: 'learning'}},
            'profile': {'language': 'zh', 'summary': 'untouched'}}
        self.calls = []
        self.attempts = self.commits = self.changes = 0
        self.fail_load = False
        self.fail_commit = False

    def load_document(self, doc_name):
        self.calls.append(('load', doc_name))
        if self.fail_load:
            raise FileNotFoundError('note_document_missing')
        return deepcopy(self.state['documents'][doc_name])

    def mutate_document_artifacts(self, doc_name, callback):
        self.attempts += 1
        assert callback.__module__ == 'section_tasks.note_interaction_service'
        assert callback.__qualname__ in ('NoteInteractionService.save.<locals>.mutation',
                                        'NoteInteractionService.delete.<locals>.mutation')
        operation = callback.__qualname__.split('.')[1]
        self.calls.append(('mutation', doc_name, operation))
        previous = deepcopy(self.state['documents'][doc_name])
        artifacts, result = callback(deepcopy(previous))
        if self.fail_commit:
            raise RuntimeError('note_storage_unavailable')
        candidate = replace(previous, document_task_artifacts=deepcopy(artifacts))
        self.commits += 1
        self.changes += candidate != previous
        self.state['documents'][doc_name] = candidate
        return deepcopy(result)

    def __getattr__(self, name):
        pytest.fail('unauthorized repository access: ' + name)


@pytest.fixture
def note_api():
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    repository = MemoryRepository()
    before = deepcopy(repository.state)
    accesses = []

    class UnusedDependency:
        def __getattr__(self, name):
            accesses.append(name)
            pytest.fail('note accessed preparation/model/profile dependency: ' + name)

    unused = UnusedDependency()
    coordinator = SectionTaskCoordinator(
        document_preparation_pipeline=unused, document_artifact_repository=repository,
        document_profile_store=unused, chapter_summary_service=unused, chapter_quiz_service=unused,
        task_unit_resolver=unused, enhanced_parse_trigger_evaluator=unused,
        analysis_interaction_orchestrator=unused, quiz_interaction_orchestrator=unused,
        critical_thinking_session_service=unused, critical_thinking_session_store=unused,
        summary_interaction_service=unused)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_note_coordinator] = lambda: coordinator
    try:
        with TestClient(app) as client:
            yield SimpleNamespace(client=client, repository=repository, before=before)
    finally:
        app.dependency_overrides.clear()
        assert protected(repository.state) == protected(before)
        assert not accesses, "note forbidden dependency calls: " + repr(accesses)
        forbidden = ('main', 'llm', 'llama_index', 'openai', 'faiss', 'psycopg', 'psycopg2',
            'learning.worker', 'config.container', 'document_preparation',
            'section_tasks.learning_translation_service', 'section_tasks.learning_hints_service',
            'section_tasks.summary_interaction_service', 'section_tasks.chapter_summary_service',
            'section_tasks.chapter_quiz_service', 'section_tasks.analysis_generator',
            'reading_preferences.file_repository', 'document_structure.structured_document_store',
            'document_structure.structured_document_artifact_repository')
        assert not [name for name in (sys.modules.keys() - modules_before) if any(name == p or name.startswith(p+'.') for p in forbidden)]


def request(case, action, **fields):
    response = case.client.post(BASE + action, json={'target': deepcopy(TARGET), **fields})
    assert 'cache-control' not in response.headers  # Preserve this route family's current contract.
    assert response.headers['content-type'] == 'application/json'
    return response


def assert_empty(response, expected_token):
    assert response.status_code == 200
    assert response.json() == {'target': TARGET_RESPONSE, 'target_token': expected_token,
                              'note': None, 'max_chars': 10000, 'source_stale': False}


def assert_note(case, response, text, revision, *, previous=None):
    assert response.status_code == 200
    value = response.json()
    note = value['note']
    assert re.fullmatch('[0-9a-f]{32}', note['note_id'])
    created, updated = (datetime.fromisoformat(note[k]) for k in ('created_at', 'updated_at'))
    assert created.tzinfo is not None and updated.tzinfo is not None and updated >= created
    if previous:
        assert note['note_id'] == previous['note_id']
        assert note['created_at'] == previous['created_at']
        assert updated >= datetime.fromisoformat(previous['updated_at'])
    else:
        assert note['created_at'] == note['updated_at']
    expected = {'note_id': note['note_id'], 'text': text, 'revision': revision,
                'created_at': note['created_at'], 'updated_at': note['updated_at']}
    entry = case.repository.state['documents'][DOC].document_task_artifacts.metadata['note'][KEY]
    assert value == {'target': TARGET_RESPONSE, 'target_token': token(entry['epoch']),
                     'note': expected, 'max_chars': 10000, 'source_stale': False}
    assert entry['note'] == expected
    assert entry['target'] == IDENTITY
    assert protected(case.repository.state) == protected(case.before)
    return expected


def seed(case):
    assert_empty(request(case, 'read'), token())
    result = request(case, 'save', text=TEXT, expected_revision=0, mutation_id='create', target_token=token())
    return assert_note(case, result, TEXT, 1)


def assert_counts(case, attempts, commits, changes, calls):
    repo = case.repository
    assert (repo.attempts, repo.commits, repo.changes) == (attempts, commits, changes)
    assert repo.calls == calls


def test_note_crud_preserves_text_and_other_data(note_api):
    c = note_api
    first = seed(c)
    assert_note(c, request(c, 'read'), TEXT, 1, previous=first)
    updated = request(c, 'save', text=UPDATED, expected_revision=1, mutation_id='update', target_token=token())
    second = assert_note(c, updated, UPDATED, 2, previous=first)
    assert_note(c, request(c, 'read'), UPDATED, 2, previous=second)
    deleted = request(c, 'delete', expected_revision=2, target_token=token())
    entry = c.repository.state['documents'][DOC].document_task_artifacts.metadata['note'][KEY]
    assert set(entry) == {'epoch'} and re.fullmatch('[0-9a-f]{32}', entry['epoch'])
    fresh = token(entry['epoch'])
    assert fresh != token()
    assert_empty(deleted, fresh)
    assert_empty(request(c, 'read'), fresh)
    assert_counts(c, 3, 3, 3, [('load', DOC), ('mutation', DOC, 'save'), ('load', DOC),
        ('mutation', DOC, 'save'), ('load', DOC), ('mutation', DOC, 'delete'), ('load', DOC)])


def test_mutation_replay_uses_service_and_conflicting_text_is_rejected(note_api):
    c = note_api
    first = seed(c)
    before = deepcopy(c.repository.state)
    replay = request(c, 'save', text=TEXT, expected_revision=0, mutation_id='create', target_token=token())
    assert_note(c, replay, TEXT, 1, previous=first)
    assert replay.json()['note'] == first
    conflict = request(c, 'save', text=UPDATED, expected_revision=0, mutation_id='create', target_token=token())
    assert conflict.status_code == 409 and conflict.json() == {'detail': 'note_mutation_conflict'}
    assert c.repository.state == before
    assert_counts(c, 3, 2, 1, [('load', DOC)] + [('mutation', DOC, 'save')]*3)


@pytest.mark.parametrize('action', ['save', 'delete'])
def test_old_revision_is_rejected_with_current_token(note_api, action):
    c = note_api
    first = seed(c)
    assert_note(c, request(c, 'save', text=UPDATED, expected_revision=1, mutation_id='update',
                           target_token=token()), UPDATED, 2, previous=first)
    before = deepcopy(c.repository.state)
    # Only revision is stale: token is unchanged by normal saves and still valid.
    assert request(c, 'read').json()['target_token'] == token()
    fields = {'text': TEXT, 'mutation_id': 'stale-save'} if action == 'save' else {}
    reply = request(c, action, expected_revision=1, target_token=token(), **fields)
    assert reply.status_code == 409 and reply.json() == {'detail': 'note_revision_conflict'}
    assert c.repository.state == before
    assert_counts(c, 3, 2, 2, [('load', DOC), ('mutation', DOC, 'save'), ('mutation', DOC, 'save'),
                             ('load', DOC), ('mutation', DOC, action)])


def test_deleted_note_cannot_be_revived_with_old_token(note_api):
    c = note_api
    seed(c)
    request(c, 'delete', expected_revision=1, target_token=token()).raise_for_status()
    entry = c.repository.state['documents'][DOC].document_task_artifacts.metadata['note'][KEY]
    assert 'note' not in entry
    fresh = token(entry['epoch'])
    assert fresh != token()
    assert_empty(request(c, 'read'), fresh)
    before = deepcopy(c.repository.state)
    # Revision0 is correct for the now-empty target; only editor token is stale.
    rejected = request(c, 'save', text=TEXT, expected_revision=0, mutation_id='late-create', target_token=token())
    assert rejected.status_code == 409 and rejected.json() == {'detail': 'note_target_stale'}
    assert c.repository.state == before
    assert_note(c, request(c, 'save', text=TEXT, expected_revision=0,
                          mutation_id='fresh-create', target_token=fresh), TEXT, 1)
    assert_counts(c, 4, 3, 3, [('load', DOC), ('mutation', DOC, 'save'), ('mutation', DOC, 'delete'),
                             ('load', DOC), ('mutation', DOC, 'save'), ('mutation', DOC, 'save')])


@pytest.mark.parametrize('text', [' \n ', 17], ids=['blank', 'wrong-type'])
def test_invalid_text_has_no_repository_calls(note_api, text):
    fields = {'text': text, 'expected_revision': 0, 'mutation_id': 'invalid', 'target_token': token()}
    reply = request(note_api, 'save', **fields)
    assert reply.status_code == 422
    if isinstance(text, str):
        expected = {'type': 'value_error', 'loc': ['body'], 'msg': 'Value error, note_text_empty',
                    'input': {'target': TARGET, **fields}, 'ctx': {'error': {}}}
    else:
        expected = {'type': 'string_type', 'loc': ['body', 'text'],
                    'msg': 'Input should be a valid string', 'input': text}
    assert reply.json() == {'detail': [expected]}
    assert note_api.repository.state == note_api.before
    assert_counts(note_api, 0, 0, 0, [])


def test_invalid_revision_has_no_repository_calls(note_api):
    reply = request(note_api, 'save', text=TEXT, expected_revision=True, mutation_id='invalid', target_token=token())
    assert reply.status_code == 422
    assert reply.json() == {'detail': [{'type': 'int_type', 'loc': ['body', 'expected_revision'],
        'msg': 'Input should be a valid integer', 'input': True}]}
    assert note_api.repository.state == note_api.before
    assert_counts(note_api, 0, 0, 0, [])


def test_missing_document_keeps_existing_error_contract(note_api):
    note_api.repository.fail_load = True
    reply = request(note_api, 'read')
    assert reply.status_code == 404 and reply.json() == {'detail': 'note_document_missing'}
    assert note_api.repository.state == note_api.before
    assert_counts(note_api, 0, 0, 0, [('load', DOC)])


@pytest.mark.parametrize('action', ['save', 'delete'])
def test_precommit_failure_preserves_old_note(note_api, action):
    c = note_api
    first = seed(c)
    before = deepcopy(c.repository.state)
    c.repository.fail_commit = True
    fields = {'text': UPDATED, 'mutation_id': 'fail-save'} if action == 'save' else {}
    reply = request(c, action, expected_revision=1, target_token=token(), **fields)
    assert reply.status_code == 500 and reply.json() == {'detail': 'note_storage_unavailable'}
    assert c.repository.state == before
    assert_note(c, request(c, 'read'), TEXT, 1, previous=first)
    assert_counts(c, 2, 1, 1, [('load', DOC), ('mutation', DOC, 'save'),
                             ('mutation', DOC, action), ('load', DOC)])


@pytest.mark.parametrize('surrogate', ['\ud800', '\udfff'], ids=['high', 'low'])
def test_unpaired_surrogate_returns_safe_validation_error(note_api, surrogate):
    c = note_api
    fields = {'target': deepcopy(TARGET), 'text': 'private-note-marker' + surrogate,
        'expected_revision': 0, 'mutation_id': 'edge-unicode', 'target_token': token()}
    response = c.client.post(BASE + 'save', content=json.dumps(fields, ensure_ascii=True),
        headers={'content-type': 'application/json'})
    assert response.status_code == 422
    assert response.json() == {'detail': [{'type': 'invalid_unicode', 'loc': ['body'],
        'msg': 'Request contains invalid Unicode'}]}
    assert response.headers['content-type'] == 'application/json'
    assert 'cache-control' not in response.headers
    assert 'private-note-marker' not in response.text and 'edge-unicode' not in response.text
    assert '\\ud800' not in response.text and '\\udfff' not in response.text
    assert c.repository.state == c.before
    assert_counts(c, 0, 0, 0, [])


@pytest.mark.parametrize('size,status', [(10000, 200), (10001, 422)])
def test_note_unicode_codepoint_limit_preserves_exact_text(note_api, size, status):
    c = note_api
    # Emoji is one Unicode code point, four UTF-8 bytes and two UTF-16 code units.
    text = '🐈' * size
    response = request(c, 'save', text=text, expected_revision=0,
        mutation_id='edge-length', target_token=token())
    assert response.status_code == status
    if status == 200:
        saved = assert_note(c, response, text, 1)
        assert_note(c, request(c, 'read'), text, 1, previous=saved)
        assert_counts(c, 1, 1, 1, [('mutation', DOC, 'save'), ('load', DOC)])
    else:
        assert response.json() == {'detail': [{'type': 'string_too_long',
            'loc': ['body', 'text'], 'msg': 'String should have at most 10000 characters',
            'input': text, 'ctx': {'max_length': 10000}}]}
        assert c.repository.state == c.before
        assert_counts(c, 0, 0, 0, [])
