"""Canonical-book preference reads through real routing and business logic."""
from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock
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
                   storage_failure=False):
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
                return deepcopy(state['workspace'])

            def read_book(document_id):
                events.append(('book', document_id))
                return deepcopy(state['books'].get(document_id, BookPreferences(scope, document_id)))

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
