"""Memory API inactive reads; no saved-result, physical lookup or startup acceptance."""
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from document_structure.learning_repository import LearningBlock, LearningRepository, LearningStorageError
from learning.context import LearningContext
from learning_routes import get_learning_runtime, router
from reading_preferences.models import (
    BookPreferences, BookSettings, LanguageLearningSettings, WorkspacePreferences, WorkspaceScope,
)
from reading_preferences.profile_source import ExistingProfileLanguageReader
from reading_preferences.repository import ReadingPreferencesRepository
from reading_preferences.service import ReadingPreferencesService
from shared.learning_source import LearningContractError, LearningSourceBinding


DOC, OTHER = 'book.txt', 'other.txt'
ENDPOINT = '/documents/reading-interactions/learning/read'
PRIVATE = 'private learning storage diagnostic'
EN_B1 = {
    'mode_id': 'language_learning', 'version': '1', 'language_code': 'en',
    'scheme_id': 'cefr_reading', 'scheme_version': '1', 'level_id': 'B1',
}


@pytest.fixture
def learning_api():
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(*, missing_native=False, fifty=False, error=None):
            scope = WorkspaceScope('learning-read-api-test')
            # Literal text/length pairs include whitespace, newline and Unicode.
            texts = ({f'block-{i:02d}': ('x', 1) for i in range(50)} if fifty else
                     {'block-01': (' A\n中 ', 5), 'block-02': ('Hi🙂', 3)})
            blocks = {}
            for block_id, (text, length) in texts.items():
                blocks[block_id] = {
                    'text': text, 'length': length,
                    'source': {
                        'namespace': 'learning-read-api-test', 'scope_kind': 'workspace',
                        'document_id': DOC, 'chapter_id': 'chapter-1', 'section_id': 'section-1',
                        'task_unit_id': 'unit-1', 'content_block_id': block_id,
                        'structure_version': 2, 'document_epoch': 'doc-epoch-3',
                        'content_epoch': 'content-epoch-4',
                        'effective_content_hash': sha256(text.encode('utf-8')).hexdigest(),
                    },
                }
            settings = (BookSettings('language_learning', None, (
                LanguageLearningSettings('en', 'cefr_reading', '1', 'B1'),))
                if missing_native else BookSettings())
            state = {
                'workspace': WorkspacePreferences(scope, 4, None if missing_native else 'zh'),
                'books': {DOC: BookPreferences(scope, DOC, 7, settings),
                          OTHER: BookPreferences(scope, OTHER, 12)},
                'profiles': {DOC: {'document_language_code': 'en'},
                             OTHER: {'document_language_code': 'ja'}},
                'documents': {DOC: {'title': 'Fixture', 'blocks': blocks},
                              OTHER: {'title': 'Protected', 'text': '保留原文'}},
            }
            before = deepcopy(state)
            repository = Mock(spec_set=LearningRepository)
            repository.scope = scope
            preferences = Mock(spec_set=ReadingPreferencesRepository)
            preferences.scope = scope

            def forbidden(*args, **kwargs):
                pytest.fail('inactive learning read used a forbidden dependency')

            # All other repository APIs are forbidden, including read_batch and claims.
            unused = [getattr(repository, name) for name in (
                'read_sources', 'inspect_operation', 'read_sentences', 'read_batch',
                'read_translations', 'save_sentences', 'claim', 'write_operation',
                'lookup_operation', 'lookup_command', 'read_checkpoints')]
            unused += [getattr(preferences, name) for name in (
                'save_workspace', 'save_book', 'delete_book', 'rename_book')]
            for method in unused:
                method.side_effect = forbidden
            translation = Mock(spec_set=['key_for', 'prepare', 'generate', 'execute', 'schedule', 'submit'],
                               side_effect=forbidden)
            hints = Mock(spec_set=['key_for', 'prepare', 'generate', 'execute', 'schedule', 'submit'],
                         side_effect=forbidden)
            for service in (translation, hints):
                for name in ('key_for', 'prepare', 'generate', 'execute', 'schedule', 'submit'):
                    getattr(service, name).side_effect = forbidden

            def resolve_blocks(document_id, block_ids):
                if error is not None:
                    # An injected storage reply, not a fake implementation of lookup policy.
                    raise error
                return tuple(LearningBlock(
                    LearningSourceBinding(**deepcopy(state['documents'][document_id]['blocks'][key]['source'])),
                    state['documents'][document_id]['blocks'][key]['text']) for key in block_ids)

            def load_profile(actual_scope, document_id):
                assert actual_scope == scope
                return SimpleNamespace(**deepcopy(state['profiles'][document_id]))

            repository.resolve_blocks.side_effect = resolve_blocks
            preferences.read_workspace.side_effect = lambda: deepcopy(state['workspace'])
            preferences.read_book.side_effect = lambda document_id: deepcopy(state['books'][document_id])
            profiles = Mock(side_effect=load_profile)
            preference_service = ReadingPreferencesService(preferences, ExistingProfileLanguageReader(profiles))
            context = LearningContext(repository, preference_service, translation, hints)
            app = FastAPI()
            app.include_router(router)
            app.dependency_overrides[get_learning_runtime] = lambda: SimpleNamespace(service=context)

            def cleanup():
                app.dependency_overrides.clear()
                assert state == before, 'learning read changed memory state'
                for method in unused:
                    method.assert_not_called()
                assert translation.mock_calls == hints.mock_calls == []
                forbidden_imports = (
                    'main', 'llm', 'llama_index', 'openai', 'config', 'db', 'psycopg', 'psycopg2',
                    'learning.worker',
                    'section_tasks.learning_translation_service', 'section_tasks.learning_hints_service',
                    'reading_preferences.file_repository', 'document_structure.learning_file_repository',
                    'document_structure.structured_document_artifact_repository',
                    'document_structure.structured_document_store',
                )
                assert not [name for name in (sys.modules.keys() - modules_before) if any(
                    name == prefix or name.startswith(prefix + '.') for prefix in forbidden_imports)]

            stack.callback(cleanup)
            client = stack.enter_context(TestClient(app))
            return SimpleNamespace(client=client, repository=repository, preferences=preferences,
                                   profiles=profiles, scope=scope, state=state, before=before)
        yield create


def request(case, ids):
    return case.client.post(ENDPOINT, json={'doc_name': DOC, 'content_block_ids': ids})


def assert_page(response, case, ids, *, missing_native=False):
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    body = response.json()
    assert set(body) == {'doc_name', 'settings', 'blocks'}
    assert body['doc_name'] == DOC
    expected_settings = {
        'doc_name': DOC, 'revision': 7,
        'workspace': {'revision': 4, 'native_language': None if missing_native else 'zh'},
        'active_mode': 'language_learning' if missing_native else 'normal',
        'effective_mode': None if missing_native else 'normal',
        'source_language_override': None, 'source_language': 'en', 'source_origin': 'profile',
        'active_reasons': ([{'code': 'native_language_required', 'field': 'native_language',
                            'message': 'Set your native language in workspace preferences.'}]
                           if missing_native else []),
        'saved_settings': ([{'mode_id': 'language_learning', 'version': '1', 'supported': True,
                            'selection': EN_B1}] if missing_native else []),
    }
    assert {key: body['settings'][key] for key in expected_settings} == expected_settings
    expected_blocks = []
    for block_id in ids:
        fixture = case.before['documents'][DOC]['blocks'][block_id]
        # Independently apply the public LLRN-14 canonical JSON/SHA-256 contract
        # to literal fixture fields, not source.to_dict(), a response or the helper.
        token = sha256(json.dumps(['learning-api-source-v1', fixture['source']],
                                 ensure_ascii=False, sort_keys=True,
                                 separators=(',', ':')).encode('utf-8')).hexdigest()
        expected_blocks.append({
            'content_block_id': block_id, 'source_token': token,
            'source_length': fixture['length'], 'sentences': None, 'components': [],
        })
    assert body['blocks'] == expected_blocks


def assert_read_calls(case, ids, *, times=1):
    assert case.repository.mock_calls == [call.resolve_blocks(DOC, tuple(ids))] * times
    assert case.preferences.mock_calls == [
        call.read_workspace(), call.read_book(DOC), call.read_workspace(), call.read_book(DOC),
    ] * times
    assert case.profiles.call_args_list == [call(case.scope, DOC)] * times


def assert_error(response, status, kind, code):
    assert response.status_code == status
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {'detail': {'kind': kind, 'code': code}}
    assert PRIVATE not in response.text


def test_normal_two_blocks_preserve_order_and_repeatability(learning_api):
    case = learning_api()
    ids = ['block-02', 'block-01']  # Deliberately differs from fixture insertion order.
    first, second = request(case, ids), request(case, ids)
    assert_page(first, case, ids)
    assert_page(second, case, ids)
    assert first.json() == second.json()
    assert_read_calls(case, ids, times=2)


def test_learning_without_native_language_retains_saved_settings(learning_api):
    case = learning_api(missing_native=True)
    ids = ['block-01', 'block-02']
    assert_page(request(case, ids), case, ids, missing_native=True)
    assert_read_calls(case, ids)


def test_exactly_fifty_unique_blocks(learning_api):
    case = learning_api(fifty=True)
    ids = [f'block-{i:02d}' for i in reversed(range(50))]
    assert_page(request(case, ids), case, ids)
    assert_read_calls(case, ids)


def test_empty_ids_rejected_before_ports(learning_api):
    case = learning_api()
    assert_error(request(case, []), 422, 'invalid_request', 'learning_request_invalid')
    assert case.repository.mock_calls == case.preferences.mock_calls == []
    case.profiles.assert_not_called()


def test_duplicate_ids_rejected_before_ports(learning_api):
    case = learning_api()
    assert_error(request(case, ['block-01', 'block-01']), 422, 'invalid_request', 'learning_request_invalid')
    assert case.repository.mock_calls == case.preferences.mock_calls == []
    case.profiles.assert_not_called()


def test_fifty_one_ids_rejected_before_ports(learning_api):
    case = learning_api()
    assert_error(request(case, [f'block-{i:02d}' for i in range(51)]),
                 422, 'invalid_request', 'learning_request_invalid')
    assert case.repository.mock_calls == case.preferences.mock_calls == []
    case.profiles.assert_not_called()


def test_missing_document_reply_is_not_found_without_retry(learning_api):
    case = learning_api(error=FileNotFoundError(PRIVATE))
    ids = ['block-01']
    assert_error(request(case, ids), 404, 'not_found', 'learning_document_missing')
    assert_read_calls(case, ids)


def test_missing_block_reply_is_not_found_without_retry(learning_api):
    case = learning_api(error=LearningContractError('learning_block_missing'))
    ids = ['missing-block']
    assert_error(request(case, ids), 404, 'not_found', 'learning_block_missing')
    assert_read_calls(case, ids)


def test_storage_failure_is_sanitized_without_retry(learning_api):
    case = learning_api(error=LearningStorageError(PRIVATE))
    ids = ['block-01']
    assert_error(request(case, ids), 503, 'unavailable', 'learning_read_failed')
    assert_read_calls(case, ids)
