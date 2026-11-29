"""Canonical-book preference reads through real routing and business logic."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock, call
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from learning.book_preferences import BookPreferencesReader
from learning_routes import get_learning_runtime, router
from reading_preferences.models import (
    BookPreferences, BookSettings, LanguageLearningSettings, PreferenceStorageError,
    WorkspacePreferences, WorkspaceScope,
)
from reading_preferences.profile_source import ExistingProfileLanguageReader
from reading_preferences.repository import ReadingPreferencesRepository
from reading_preferences.service import ReadingPreferencesService
from reading_preferences.serialization import decode_book, decode_workspace, empty_book


DOC = 'book.txt'
EN_B1 = {
    'mode_id': 'language_learning', 'version': '1', 'language_code': 'en',
    'scheme_id': 'cefr_reading', 'scheme_version': '1', 'level_id': 'B1',
}
JA_N3 = {
    'mode_id': 'language_learning', 'version': '1', 'language_code': 'ja',
    'scheme_id': 'jlpt_reading', 'scheme_version': '1', 'level_id': 'N3',
}


@pytest.fixture
def book_api():
    # A local factory configures state before its immutable pre-request snapshot.
    # ExitStack closes each client before checking state and clearing overrides.
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(*, selection=None, override=None, profile='en', missing=False,
                   storage_failure=False, workspace_replies=None, book_replies=None):
            scope = WorkspaceScope('book-read-api-test')
            state = {
                'documents': {} if missing else {DOC: {'title': 'Fixture', 'chapters': []}},
                'workspace': WorkspacePreferences(scope),
                'books': {},
                'profiles': {DOC: None if profile is None else
                             {'document_language_code': profile}},
            }
            if selection is not None:
                state['workspace'] = WorkspacePreferences(scope, 4, 'zh')
                state['books'][DOC] = BookPreferences(scope, DOC, 7, BookSettings(
                    active_mode='language_learning', source_language_override=override,
                    modes=(LanguageLearningSettings(**{
                        key: value for key, value in selection.items() if key != 'mode_id'
                    }),)))
            state['other_book'] = decode_book(scope, 'protected-other.txt', empty_book())
            state['other_profile'] = {'document_language_code': 'ja'}
            # Ordered port observations are data, not an identity/snapshot policy.
            state['workspace_replies'] = deepcopy(workspace_replies)
            state['book_replies'] = deepcopy(book_replies)
            observations = {'workspace': 0, 'book': 0}
            before = deepcopy(state)
            events = []
            documents = Mock(spec_set=['read_sources', 'save_document', 'mutate_document_artifacts'])
            preferences = Mock(spec_set=ReadingPreferencesRepository)
            preferences.scope = scope

            def read_sources(document_id, *, limit):
                events.append(('document', document_id, limit))
                if document_id not in state['documents']:
                    raise FileNotFoundError('private missing document detail')
                return ()  # Existing canonical document, no source blocks needed.

            def read_workspace():
                events.append(('workspace',))
                if storage_failure:
                    raise PreferenceStorageError('private preference storage diagnostic')
                index = observations['workspace']
                observations['workspace'] += 1
                return deepcopy(state['workspace'] if workspace_replies is None else
                                state['workspace_replies'][index])

            def read_book(document_id):
                events.append(('book', document_id))
                index = observations['book']
                observations['book'] += 1
                return deepcopy(state['books'].get(document_id, BookPreferences(scope, document_id))
                                if book_replies is None else state['book_replies'][index])

            def load_profile(actual_scope, document_id):
                events.append(('profile', document_id))
                assert actual_scope == scope
                data = deepcopy(state['profiles'][document_id])
                return None if data is None else SimpleNamespace(**data)

            def unexpected_write(*args, **kwargs):
                pytest.fail('read-only preference API attempted a write')

            documents.read_sources.side_effect = read_sources
            preferences.read_workspace.side_effect = read_workspace
            preferences.read_book.side_effect = read_book
            writes = [documents.save_document, documents.mutate_document_artifacts,
                      preferences.save_workspace, preferences.save_book,
                      preferences.delete_book, preferences.rename_book]
            for write in writes:
                write.side_effect = unexpected_write
            profiles = Mock(side_effect=load_profile)
            service = ReadingPreferencesService(preferences, ExistingProfileLanguageReader(profiles))
            reader = BookPreferencesReader(documents, service)
            app = FastAPI()
            app.include_router(router)
            app.dependency_overrides[get_learning_runtime] = lambda: SimpleNamespace(service=reader)

            def cleanup():
                app.dependency_overrides.clear()
                assert state == before, 'read changed memory data'
                for write in writes:
                    write.assert_not_called()
                forbidden = (
                    'main', 'llm', 'llama_index', 'openai', 'config', 'db',
                    'psycopg', 'psycopg2', 'learning.worker',
                    'reading_preferences.file_repository',
                    'document_structure.learning_file_repository',
                    'document_structure.structured_document_artifact_repository',
                    'document_structure.structured_document_store',
                )
                assert not [name for name in (sys.modules.keys() - modules_before) if any(
                    name == prefix or name.startswith(prefix + '.') for prefix in forbidden)]

            stack.callback(cleanup)
            client = stack.enter_context(TestClient(app))
            return SimpleNamespace(client=client, documents=documents, preferences=preferences,
                                   profiles=profiles, events=events, scope=scope)
        yield create


def test_default_normal_read_is_repeatable_without_writes(book_api):
    case = book_api()
    first = case.client.post('/documents/reading-preferences/read', json={'doc_name': DOC})
    second = case.client.post('/documents/reading-preferences/read', json={'doc_name': DOC})
    for response in (first, second):
        assert response.status_code == 200
        assert response.headers['cache-control'] == 'no-store'
        body = response.json()
        assert {key: body[key] for key in (
            'doc_name', 'revision', 'workspace', 'active_mode', 'effective_mode',
            'source_language_override', 'source_language', 'source_origin',
            'active_reasons', 'saved_settings',
        )} == {
            'doc_name': DOC, 'revision': 0,
            'workspace': {'revision': 0, 'native_language': None},
            'active_mode': 'normal', 'effective_mode': 'normal',
            'source_language_override': None, 'source_language': 'en',
            'source_origin': 'profile', 'active_reasons': [], 'saved_settings': [],
        }
    assert first.json() == second.json()
    assert case.events == [
        ('document', DOC, 1), ('workspace',), ('book', DOC),
        ('profile', DOC), ('workspace',), ('book', DOC),
    ] * 2


def test_valid_learning_settings_read(book_api):
    case = book_api(selection=EN_B1)
    response = case.client.post('/documents/reading-preferences/read', json={'doc_name': DOC})
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    body = response.json()
    assert body['doc_name'] == DOC
    assert body['revision'] == 7
    assert body['workspace'] == {'revision': 4, 'native_language': 'zh'}
    assert body['source_language'] == 'en'
    assert body['source_origin'] == 'profile'
    assert body['source_language_override'] is None
    assert body['active_mode'] == body['effective_mode'] == 'language_learning'
    assert body['active_reasons'] == []
    assert body['saved_settings'] == [{
        'mode_id': 'language_learning', 'version': '1', 'supported': True, 'selection': EN_B1,
    }]
    case.profiles.assert_called_once_with(case.scope, DOC)
    assert case.events == [('document', DOC, 1), ('workspace',), ('book', DOC),
                           ('profile', DOC), ('workspace',), ('book', DOC)]


def test_explicit_source_override_never_loads_profile(book_api):
    case = book_api(selection=JA_N3, override='ja')
    response = case.client.post('/documents/reading-preferences/read', json={'doc_name': DOC})
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    body = response.json()
    assert body['doc_name'] == DOC and body['revision'] == 7
    assert body['workspace'] == {'revision': 4, 'native_language': 'zh'}
    assert body['source_language'] == body['source_language_override'] == 'ja'
    assert body['source_origin'] == 'override'
    assert body['active_mode'] == body['effective_mode'] == 'language_learning'
    assert body['active_reasons'] == []
    assert body['saved_settings'] == [{
        'mode_id': 'language_learning', 'version': '1', 'supported': True, 'selection': JA_N3,
    }]
    case.profiles.assert_not_called()
    assert case.events == [('document', DOC, 1), ('workspace',), ('book', DOC),
                           ('workspace',), ('book', DOC)]


def test_missing_profile_preserves_saved_learning(book_api):
    case = book_api(selection=EN_B1, profile=None)
    response = case.client.post('/documents/reading-preferences/read', json={'doc_name': DOC})
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    body = response.json()
    assert body['doc_name'] == DOC and body['revision'] == 7
    assert body['workspace'] == {'revision': 4, 'native_language': 'zh'}
    assert body['active_mode'] == 'language_learning'
    assert body['effective_mode'] is None
    assert body['source_language'] is None
    assert body['source_language_override'] is None
    assert body['source_origin'] == 'profile'
    assert body['active_reasons'] == [{
        'code': 'profile_missing', 'field': 'source_language',
        'message': "Choose the book's original language; no saved profile is available.",
    }]
    assert body['saved_settings'] == [{
        'mode_id': 'language_learning', 'version': '1', 'supported': True, 'selection': EN_B1,
    }]
    case.profiles.assert_called_once_with(case.scope, DOC)
    assert case.events == [('document', DOC, 1), ('workspace',), ('book', DOC),
                           ('profile', DOC), ('workspace',), ('book', DOC)]


def test_missing_document_stops_before_preferences_and_profile(book_api):
    case = book_api(missing=True)
    response = case.client.post('/documents/reading-preferences/read', json={'doc_name': DOC})
    assert response.status_code == 404
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {'detail': {'kind': 'not_found', 'code': 'learning_document_missing'}}
    case.documents.read_sources.assert_called_once_with(DOC, limit=1)
    assert case.preferences.mock_calls == []
    case.profiles.assert_not_called()
    assert case.events == [('document', DOC, 1)]


def test_invalid_request_never_reaches_repositories(book_api):
    case = book_api()
    response = case.client.post('/documents/reading-preferences/read', json={'doc_name': True})
    assert response.status_code == 422
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {'detail': {'kind': 'invalid_request', 'code': 'preference_request_invalid'}}
    assert case.documents.mock_calls == case.preferences.mock_calls == []
    case.profiles.assert_not_called()
    assert case.events == []


def test_preference_storage_failure_is_sanitized(book_api):
    case = book_api(selection=EN_B1, storage_failure=True)
    response = case.client.post('/documents/reading-preferences/read', json={'doc_name': DOC})
    assert response.status_code == 503
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {'detail': {
        'kind': 'unavailable', 'code': 'preference_storage_unavailable',
    }}
    assert 'private preference storage diagnostic' not in response.text
    case.preferences.read_workspace.assert_called_once_with()
    case.preferences.read_book.assert_not_called()
    case.profiles.assert_not_called()
    assert case.events == [('document', DOC, 1), ('workspace',)]


# Fixed persisted JSON is decoded by the production codec; these expectations do
# not use the service, effective-settings policy or response projection.
SCOPE = WorkspaceScope('book-read-api-test')
FOREIGN_SCOPE = WorkspaceScope('private-other-namespace')
OTHER = 'private-other-book.txt'
WORKSPACE_JSON = {'revision': 4, 'native_language': 'zh', 'receipt': None}
LEARNING_BOOK_JSON = {
    'revision': 7, 'deleted': False, 'receipt': None,
    'settings': {'active_mode': 'language_learning', 'source_language_override': None,
                 'modes': {'language_learning': {'version': '1',
                            'payload': {'language_code': 'en', 'scheme_id': 'cefr_reading',
                                        'scheme_version': '1', 'level_id': 'B1'}}}},
}
READ_ORDER = [('document', DOC, 1), ('workspace',), ('book', DOC),
              ('profile', DOC), ('workspace',), ('book', DOC)]


def assert_port_order(case, expected):
    assert case.events == expected
    case.documents.read_sources.assert_called_once_with(DOC, limit=1)
    assert case.preferences.mock_calls == [
        call.read_workspace() if event[0] == 'workspace' else call.read_book(DOC)
        for event in expected if event[0] in ('workspace', 'book')]
    assert case.profiles.call_args_list == [call(SCOPE, DOC)
                                          for event in expected if event[0] == 'profile']


@pytest.mark.parametrize('observation', ['initial', 'later'])
@pytest.mark.parametrize('identity', ['document', 'book_scope', 'workspace_scope'])
def test_incompatible_repository_identity_is_rejected(book_api, identity, observation):
    workspace = decode_workspace(SCOPE, WORKSPACE_JSON)
    book = decode_book(SCOPE, DOC, LEARNING_BOOK_JSON)
    foreign_book = decode_book(FOREIGN_SCOPE if identity == 'book_scope' else SCOPE,
                               OTHER if identity == 'document' else DOC, LEARNING_BOOK_JSON)
    foreign_workspace = decode_workspace(
        FOREIGN_SCOPE if identity == 'workspace_scope' else SCOPE, WORKSPACE_JSON)
    # Exactly one independent identity differs, all settings/revisions stay legal
    # and identical. An operation ID or payload difference cannot mask this check.
    expected_book = asdict(book)
    expected_workspace = asdict(workspace)
    if identity == 'document':
        expected_book['document_id'] = OTHER
    elif identity == 'book_scope':
        expected_book['scope'] = asdict(FOREIGN_SCOPE)
    else:
        expected_workspace['scope'] = asdict(FOREIGN_SCOPE)
    assert asdict(foreign_book) == expected_book
    assert asdict(foreign_workspace) == expected_workspace
    assert OTHER != DOC and FOREIGN_SCOPE != SCOPE
    workspaces = [foreign_workspace] if observation == 'initial' else [workspace, foreign_workspace]
    books = [foreign_book] if observation == 'initial' else [book, foreign_book]
    case = book_api(workspace_replies=workspaces, book_replies=books)
    response = case.client.post('/documents/reading-preferences/read', json={'doc_name': DOC})
    assert response.status_code == 503
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {'detail': {
        'kind': 'unavailable', 'code': 'preference_storage_unavailable'}}
    assert all(secret not in response.text for secret in (OTHER, FOREIGN_SCOPE.namespace, 'B1'))
    stop = (2 if identity == 'workspace_scope' else 3) if observation == 'initial' else (
        5 if identity == 'workspace_scope' else 6)
    assert_port_order(case, READ_ORDER[:stop])


@pytest.mark.parametrize('changed', ['workspace', 'book'])
def test_valid_identity_revision_change_remains_snapshot_conflict(book_api, changed):
    workspace = decode_workspace(SCOPE, WORKSPACE_JSON)
    book = decode_book(SCOPE, DOC, LEARNING_BOOK_JSON)
    next_workspace = decode_workspace(SCOPE, {**WORKSPACE_JSON, 'revision': 5})
    next_book = decode_book(SCOPE, DOC, {**LEARNING_BOOK_JSON, 'revision': 8})
    assert workspace.scope == next_workspace.scope == book.scope == next_book.scope == SCOPE
    assert book.document_id == next_book.document_id == DOC
    case = book_api(workspace_replies=[workspace, next_workspace if changed == 'workspace' else workspace],
                    book_replies=[book, next_book if changed == 'book' else book])
    response = case.client.post('/documents/reading-preferences/read', json={'doc_name': DOC})
    assert response.status_code == 409
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {'detail': {'kind': 'conflict', 'code': 'preference_snapshot_changed'}}
    assert_port_order(case, READ_ORDER[:5] if changed == 'workspace' else READ_ORDER)


@pytest.mark.parametrize('legacy', ['deleted', 'unknown_mode', 'unknown_version'])
def test_legacy_settings_remain_readable_without_repair(book_api, legacy):
    raw = empty_book()
    raw['revision'] = 7
    if legacy == 'deleted':
        raw['deleted'] = True
    elif legacy == 'unknown_mode':
        raw['settings']['active_mode'] = 'future-mode'
    else:
        raw['settings']['active_mode'] = 'language_learning'
        raw['settings']['modes'] = {'language_learning': {'version': '999',
                                    'payload': {'private-preserved': 'old-value'}}}
    raw_before = deepcopy(raw)
    book = decode_book(SCOPE, DOC, raw)
    workspace = decode_workspace(SCOPE, WORKSPACE_JSON)
    case = book_api(workspace_replies=[workspace, workspace], book_replies=[book, book])
    response = case.client.post('/documents/reading-preferences/read', json={'doc_name': DOC})
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    deleted_reason = {'code': 'book_deleted', 'field': 'document_id',
                      'message': 'These preferences belong to a deleted book identity. Reload the library.'}
    missing_level = {'code': 'proficiency_required', 'field': 'proficiency',
                     'message': "Choose your reading level for this book's original language."}
    unsupported = {'code': 'settings_unsupported', 'field': 'settings',
                   'message': 'This saved mode settings version is not supported.'}
    unknown_mode = {'code': 'mode_unknown', 'field': 'active_mode',
                    'message': 'This saved reading mode is not supported. Basic source text remains readable.'}
    normal_reasons = [deleted_reason] if legacy == 'deleted' else []
    learning_reasons = normal_reasons + [unsupported if legacy == 'unknown_version' else missing_level]
    assert response.json() == {
        'doc_name': DOC, 'revision': 7, 'workspace': {'revision': 4, 'native_language': 'zh'},
        'active_mode': {'deleted': 'normal', 'unknown_mode': 'future-mode',
                        'unknown_version': 'language_learning'}[legacy],
        'effective_mode': None, 'source_language_override': None,
        'source_language': 'en', 'source_origin': 'profile',
        'active_reasons': [{'deleted': deleted_reason, 'unknown_mode': unknown_mode,
                            'unknown_version': unsupported}[legacy]],
        'saved_settings': ([{'mode_id': 'language_learning', 'version': '999',
                             'supported': False, 'selection': None}]
                           if legacy == 'unknown_version' else []),
        'modes': [
            {'mode_id': 'normal', 'label': 'Normal reading',
             'description': 'Read with the usual reading interactions.', 'settings_version': '1',
             'eligible': legacy != 'deleted', 'reasons': normal_reasons},
            {'mode_id': 'language_learning', 'label': 'Language learning',
             'description': 'Read sentence translations and vocabulary guidance.', 'settings_version': '1',
             'eligible': False, 'reasons': learning_reasons}],
    }
    assert raw == raw_before
    assert 'private-preserved' not in response.text and 'old-value' not in response.text
    assert_port_order(case, READ_ORDER)
