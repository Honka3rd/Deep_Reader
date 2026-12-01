"""Generate preconditions only: eleven HTTP refusals and one direct source control."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api_learning_schemas import LearningGenerateRequest
from document_structure.learning_repository import LearningBlock, LearningRepository, LearningStorageError
from learning.context import LearningContext
from learning_routes import get_learning_runtime, router
from reading_preferences.models import WorkspaceScope
from reading_preferences.profile_source import ExistingProfileLanguageReader
from reading_preferences.repository import ReadingPreferencesRepository
from reading_preferences.service import ReadingPreferencesService
from shared.learning_source import LearningSourceBinding


DOC, OTHER = 'book.txt', 'private-other-book.txt'
BLOCK, OTHER_BLOCK = 'block-1', 'private-other-block'
COMMAND, ORIGINAL_OP = 'new-command', 'original-operation'
TEXT = 'Hi. Go!'
PRIVATE = 'private source storage diagnostic'
RAW = 'private raw text must not be echoed'
ENDPOINT = '/documents/reading-interactions/learning/generate'


def source_fields():
    return {'namespace': 'generate-validation-api-test', 'scope_kind': 'workspace',
            'document_id': DOC, 'chapter_id': 'chapter-1', 'section_id': 'section-1',
            'task_unit_id': 'unit-1', 'content_block_id': BLOCK, 'structure_version': 2,
            'document_epoch': 'document-3', 'content_epoch': 'content-4',
            'effective_content_hash': sha256(TEXT.encode('utf-8')).hexdigest()}


def expected_token(fields):
    # Public canonical JSON/SHA-256 contract, not the product token/projection helper.
    return sha256(json.dumps(['learning-api-source-v1', fields], ensure_ascii=False,
        sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def request_json():
    return {'doc_name': DOC, 'content_block_id': BLOCK, 'component': 'translation',
            'command_id': COMMAND, 'expected_source_token': expected_token(source_fields()),
            'expected_workspace_revision': 4, 'expected_book_revision': 7}


@pytest.fixture
def generate_api():
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(*, source_change=None, error=None):
            scope = WorkspaceScope('generate-validation-api-test')
            fields = {**source_fields(), **(source_change or {})}
            source = LearningSourceBinding(**fields)
            state = {
                'source': LearningBlock(source, TEXT),
                'preferences': {'workspace': {'revision': 4, 'native_language': 'zh'},
                                'book': {'revision': 7, 'active_mode': 'language_learning'}},
                'profile': {'document_language_code': 'en'},
                'saved': {'revision': 41, 'text': 'Protected translation.'},
                'receipt': {'command_id': 'protected-command', 'outcome': 'reuse'},
                'operation': {'operation_id': ORIGINAL_OP, 'state': 'partial'},
                'other': {'document_id': OTHER, 'text': 'Protected other text.', 'revision': 13},
            }
            before = deepcopy(state)

            def forbidden(*args, **kwargs):
                pytest.fail('generate precondition attempted an unauthorized port or generation call')

            repository = Mock(spec_set=LearningRepository)
            repository.scope = scope
            preferences = Mock(spec_set=ReadingPreferencesRepository)
            preferences.scope = scope
            unused = []
            for port, contract, allowed in (
                (repository, LearningRepository, ('resolve_blocks',)),
                (preferences, ReadingPreferencesRepository, ()),
            ):
                for name in dir(contract):
                    if not name.startswith('_') and callable(getattr(contract, name)) and name not in allowed:
                        method = getattr(port, name)
                        method.side_effect = forbidden
                        unused.append(method)

            def resolve_blocks(document_id, block_ids):
                if error is not None:
                    raise error
                # Prepared external reply, including deliberately wrong identities.
                return deepcopy((state['source'],))

            repository.resolve_blocks.side_effect = resolve_blocks
            profiles = Mock(side_effect=forbidden)
            methods = ['key_for', 'prepare', 'generate', 'generate_batch', 'assemble',
                       'schedule', 'submit', 'dispatch', 'claim', 'recover']
            translation, hints = (Mock(spec_set=methods, side_effect=forbidden) for _ in range(2))
            for service in (translation, hints):
                for name in methods:
                    getattr(service, name).side_effect = forbidden
            preference_service = ReadingPreferencesService(preferences, ExistingProfileLanguageReader(profiles))
            context = LearningContext(repository, preference_service, translation, hints)
            # No fake request method: each HTTP test must fail before generation.
            # Missing-method fallback would be unknown/learning_commit_unknown,
            # which never matches any of the complete expected errors below.
            app = FastAPI()
            app.include_router(router)
            app.dependency_overrides[get_learning_runtime] = lambda: SimpleNamespace(service=context)

            def cleanup():
                app.dependency_overrides.clear()
                assert state == before, 'generate precondition changed memory data'
                assert all(c == call.resolve_blocks(DOC, (BLOCK,)) for c in repository.mock_calls)
                for method in unused:
                    method.assert_not_called()
                assert preferences.mock_calls == []
                profiles.assert_not_called()
                assert translation.mock_calls == hints.mock_calls == []
                forbidden_imports = (
                    'main', 'llm', 'llama_index', 'openai', 'config', 'db', 'psycopg', 'psycopg2',
                    'learning.worker',
                    'section_tasks.learning_translation_service', 'section_tasks.learning_hints_service',
                    'reading_preferences.file_repository', 'document_structure.learning_file_repository',
                    'document_structure.structured_document_artifact_repository',
                    'document_structure.structured_document_store')
                assert not [name for name in (sys.modules.keys() - modules_before) if any(
                    name == prefix or name.startswith(prefix + '.') for prefix in forbidden_imports)]

            stack.callback(cleanup)
            client = stack.enter_context(TestClient(app))
            return SimpleNamespace(client=client, context=context, repository=repository, state=state)
        yield create


def post(case, payload):
    return case.client.post(ENDPOINT, json=payload)


def assert_reads(case, count=1):
    assert case.repository.mock_calls == [call.resolve_blocks(DOC, (BLOCK,))] * count


def assert_error(response, status, kind, code):
    assert response.status_code == status
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {'detail': {'kind': kind, 'code': code}}
    for secret in (PRIVATE, RAW, OTHER, OTHER_BLOCK):
        assert secret not in response.text


def test_valid_source_direct_dto_context_and_verification(generate_api):
    case = generate_api()
    payload = LearningGenerateRequest.model_validate_json(json.dumps(request_json()))
    assert payload.model_dump() == {
        'doc_name': DOC, 'content_block_id': BLOCK, 'component': 'translation',
        'command_id': COMMAND, 'expected_source_token': expected_token(source_fields()),
        'expected_workspace_revision': 4, 'expected_book_revision': 7,
        'intent': 'get_or_generate', 'retry_operation': None,
        'acknowledge_possible_duplicate_cost': False,
    }
    source = case.context.source_binding(payload.doc_name, payload.content_block_id)
    assert asdict(source) == source_fields()
    assert payload.verify_source(source) is None
    assert_reads(case)


def test_stale_epoch_with_old_token_rejected(generate_api):
    case = generate_api(source_change={'content_epoch': 'content-5'})
    fields = asdict(case.state['source'].source)
    assert fields == {**source_fields(), 'content_epoch': 'content-5'}
    payload = request_json()
    assert payload['expected_source_token'] != expected_token(fields)
    assert_error(post(case, payload), 409, 'conflict', 'learning_source_changed')
    assert_reads(case)


def test_foreign_document_with_matching_token_rejected(generate_api):
    case = generate_api(source_change={'document_id': OTHER})
    fields = asdict(case.state['source'].source)
    payload = {**request_json(), 'expected_source_token': expected_token(fields)}
    assert fields == {**source_fields(), 'document_id': OTHER}
    assert fields['document_id'] == OTHER != payload['doc_name'] == DOC
    assert fields['content_block_id'] == payload['content_block_id'] == BLOCK
    assert payload['expected_source_token'] == expected_token(fields)
    assert_error(post(case, payload), 409, 'conflict', 'learning_source_changed')
    assert_reads(case)


def test_foreign_block_with_matching_token_rejected(generate_api):
    case = generate_api(source_change={'content_block_id': OTHER_BLOCK})
    fields = asdict(case.state['source'].source)
    payload = {**request_json(), 'expected_source_token': expected_token(fields)}
    assert fields == {**source_fields(), 'content_block_id': OTHER_BLOCK}
    assert fields['document_id'] == payload['doc_name'] == DOC
    assert fields['content_block_id'] == OTHER_BLOCK != payload['content_block_id'] == BLOCK
    assert payload['expected_source_token'] == expected_token(fields)
    assert_error(post(case, payload), 409, 'conflict', 'learning_source_changed')
    assert_reads(case)


def test_missing_document_rejected_without_retry(generate_api):
    case = generate_api(error=FileNotFoundError(PRIVATE))
    assert_error(post(case, request_json()), 404, 'not_found', 'learning_document_missing')
    assert_reads(case)


def test_source_storage_failure_uses_generate_error_code(generate_api):
    case = generate_api(error=LearningStorageError(PRIVATE))
    assert_error(post(case, request_json()), 503, 'unavailable', 'learning_storage_unavailable')
    assert_reads(case)


def test_boolean_revision_rejected_before_ports(generate_api):
    case = generate_api()
    payload = {**request_json(), 'expected_book_revision': True}
    assert_error(post(case, payload), 422, 'invalid_request', 'learning_request_invalid')
    assert_reads(case, 0)


def test_extra_raw_source_rejected_without_echo(generate_api):
    case = generate_api()
    payload = {**request_json(), 'raw_source': RAW}
    assert_error(post(case, payload), 422, 'invalid_request', 'learning_request_invalid')
    assert_reads(case, 0)


def test_retry_missing_operation_handle_rejected(generate_api):
    case = generate_api()
    payload = {**request_json(), 'intent': 'retry'}
    assert_error(post(case, payload), 422, 'invalid_request', 'learning_request_invalid')
    assert_reads(case, 0)


def test_retry_foreign_document_handle_rejected(generate_api):
    case = generate_api()
    payload = {**request_json(), 'intent': 'retry',
               'retry_operation': {'doc_name': OTHER, 'operation_id': ORIGINAL_OP}}
    assert_error(post(case, payload), 422, 'invalid_request', 'learning_request_invalid')
    assert_reads(case, 0)


def test_retry_reusing_original_operation_id_as_command_rejected(generate_api):
    case = generate_api()
    payload = {**request_json(), 'intent': 'retry', 'command_id': ORIGINAL_OP,
               'retry_operation': {'doc_name': DOC, 'operation_id': ORIGINAL_OP}}
    assert_error(post(case, payload), 422, 'invalid_request', 'learning_request_invalid')
    assert_reads(case, 0)


def test_nonretry_duplicate_cost_acknowledgment_rejected(generate_api):
    case = generate_api()
    payload = {**request_json(), 'intent': 'get_or_generate', 'acknowledge_possible_duplicate_cost': True}
    assert_error(post(case, payload), 422, 'invalid_request', 'learning_request_invalid')
    assert_reads(case, 0)
