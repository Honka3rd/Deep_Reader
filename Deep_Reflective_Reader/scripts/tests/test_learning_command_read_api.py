"""Original command receipts over memory ports; no status/recovery or dispatch."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, replace
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from document_structure.learning_repository import LearningRepository, LearningStorageError
from learning.context import LearningContext
from learning_routes import get_learning_runtime, router
from reading_preferences.models import WorkspaceScope
from reading_preferences.profile_source import ExistingProfileLanguageReader
from reading_preferences.repository import ReadingPreferencesRepository
from reading_preferences.service import ReadingPreferencesService
from section_tasks.learning_cache import TranslationKey
from section_tasks.learning_generation_policy import (
    BatchPlan, CommandReceipt, GenerationBinding, GenerationCommand, GenerationOperation,
)
from shared.learning_source import LearningSourceBinding, SentenceResourceRef


DOC, OTHER = 'book.txt', 'private-other-book.txt'
COMMAND_ID, OTHER_COMMAND = 'command-1', 'private-other-command'
OP, NEW_OP = 'original-operation', 'newer-operation'
PRIVATE = 'private command storage diagnostic'
ENDPOINT = '/documents/reading-interactions/learning/commands/read'


@pytest.fixture
def command_api():
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(*, outcome='claimed', missing=False, storage_failure=False,
                   wrong_book=False, wrong_command=False, incomplete_reuse=False):
            scope = WorkspaceScope('command-read-api-test')
            source = LearningSourceBinding(
                namespace=scope.namespace, scope_kind='workspace', document_id=DOC,
                chapter_id='chapter-1', section_id='section-1', task_unit_id='unit-1',
                content_block_id='block-1', structure_version=2, document_epoch='document-3',
                content_epoch='content-4', effective_content_hash='a'*64)
            key = TranslationKey(SentenceResourceRef(source, 'b'*64), 'en', 'zh',
                                 'learning-translation-2', 'learning-translation-prompt-2')
            binding = GenerationBinding(key, 4, 7)
            original = CommandReceipt(
                GenerationCommand(COMMAND_ID, binding), outcome,
                OP if outcome == 'claimed' else None,
                73 if outcome == 'reuse' else None,
                'generation_budget_denied' if outcome == 'denied' else None)
            receipt = original
            if wrong_book:
                foreign_key = replace(key, resource=replace(key.resource,
                    source=replace(source, document_id=OTHER)))
                receipt = replace(receipt, command=replace(receipt.command,
                    binding=replace(binding, key=foreign_key)))
            if wrong_command:
                receipt = replace(receipt, command=replace(receipt.command, command_id=OTHER_COMMAND))
            if incomplete_reuse:
                receipt = replace(receipt, result_revision=None)
            newer = GenerationOperation(
                NEW_OP, binding, 2, 40, BatchPlan((('sentence-1',),)), 'succeeded',
                1000, 2000, 3000, checkpoints=('c'*64,), result_revision=41)
            state = {
                'receipts': {(DOC, COMMAND_ID): None if missing else receipt},
                'operations': {NEW_OP: newer},
                'sources': {DOC: source, OTHER: replace(source, document_id=OTHER)},
                'preferences': {'workspace': {'revision': 4, 'native_language': 'zh'},
                                'books': {DOC: {'revision': 7}, OTHER: {'revision': 13}}},
                'profiles': {DOC: {'document_language_code': 'en'},
                             OTHER: {'document_language_code': 'ja'}},
            }
            before = deepcopy(state)

            def forbidden(*args, **kwargs):
                pytest.fail('command lookup attempted an unauthorized port or generation call')

            repository = Mock(spec_set=LearningRepository)
            repository.scope = scope
            preferences = Mock(spec_set=ReadingPreferencesRepository)
            preferences.scope = scope
            # All port methods are denied except the one explicit receipt read below.
            for port, contract in ((repository, LearningRepository),
                                   (preferences, ReadingPreferencesRepository)):
                for name in dir(contract):
                    if not name.startswith('_') and callable(getattr(contract, name)):
                        getattr(port, name).side_effect = forbidden

            def lookup(document_id, command_id):
                if storage_failure:
                    raise LearningStorageError(PRIVATE)
                return deepcopy(state['receipts'][(document_id, command_id)])

            repository.lookup_command.side_effect = lookup
            profiles = Mock(side_effect=forbidden)
            preference_service = ReadingPreferencesService(preferences, ExistingProfileLanguageReader(profiles))
            methods = ['key_for', 'prepare', 'generate', 'generate_batch', 'assemble',
                       'schedule', 'submit', 'dispatch', 'claim', 'recover']
            translation, hints = (Mock(spec_set=methods, side_effect=forbidden) for _ in range(2))
            for service in (translation, hints):
                for name in methods:
                    getattr(service, name).side_effect = forbidden
            context = LearningContext(repository, preference_service, translation, hints)
            app = FastAPI()
            app.include_router(router)
            app.dependency_overrides[get_learning_runtime] = lambda: SimpleNamespace(service=context)

            def cleanup():
                app.dependency_overrides.clear()
                assert state == before, 'command read changed memory data'
                assert all(item == call.lookup_command(DOC, COMMAND_ID)
                           for item in repository.mock_calls)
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
            return SimpleNamespace(client=client, repository=repository, state=state, original=original)
        yield create


def request(case, command_id=COMMAND_ID):
    return case.client.post(ENDPOINT, json={'doc_name': DOC, 'command_id': command_id})


def assert_lookup(case, times=1):
    assert case.repository.mock_calls == [call.lookup_command(DOC, COMMAND_ID)] * times


def assert_response(response, outcome=None, *, revision=None, reason=None):
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    receipt = None if outcome is None else {
        'doc_name': DOC, 'command_id': COMMAND_ID, 'outcome': outcome,
        'operation': {'doc_name': DOC, 'operation_id': OP} if outcome == 'claimed' else None,
        'replay': True, 'reason': reason, 'result_revision': revision,
    }
    assert response.json() == {'doc_name': DOC, 'command_id': COMMAND_ID,
                               'found': outcome is not None, 'receipt': receipt}


def assert_error(response, status=503, kind='unavailable', code='learning_read_failed'):
    assert response.status_code == status
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {'detail': {'kind': kind, 'code': code}}
    for private in (PRIVATE, OTHER, OTHER_COMMAND):
        assert private not in response.text


def test_missing_receipt_is_not_found(command_api):
    case = command_api(missing=True)
    assert_response(request(case))
    assert_lookup(case)


def test_claimed_receipt_is_original_even_with_newer_success(command_api):
    case = command_api()
    assert case.state['operations'][NEW_OP].state == 'succeeded'
    assert NEW_OP != OP
    first, second = request(case), request(case)
    assert_response(first, 'claimed')
    assert_response(second, 'claimed')
    assert first.json() == second.json()
    assert_lookup(case, 2)


def test_reuse_returns_exact_saved_revision(command_api):
    case = command_api(outcome='reuse')
    assert_response(request(case), 'reuse', revision=73)
    assert_lookup(case)


def test_denied_retains_safe_reason_without_admission(command_api):
    case = command_api(outcome='denied')
    assert_response(request(case), 'denied', reason='generation_budget_denied')
    assert_lookup(case)


def test_no_content_is_still_a_found_receipt(command_api):
    case = command_api(outcome='no_content')
    assert_response(request(case), 'no_content')
    assert_lookup(case)


def test_boolean_command_id_rejected_before_ports(command_api):
    case = command_api()
    assert_error(request(case, True), 422, 'invalid_request', 'learning_request_invalid')
    assert_lookup(case, 0)


def test_lookup_storage_failure_is_not_missing_or_retried(command_api):
    case = command_api(storage_failure=True)
    assert_error(request(case))
    assert_lookup(case)


def test_foreign_document_with_matching_command_is_rejected(command_api):
    case = command_api(wrong_book=True)
    receipt = case.state['receipts'][(DOC, COMMAND_ID)]
    assert receipt.command.command_id == COMMAND_ID
    assert receipt.command.binding.key.resource.source.document_id == OTHER != DOC
    expected = asdict(case.original)
    expected['command']['binding']['key']['resource']['source']['document_id'] = OTHER
    assert asdict(receipt) == expected, 'only document identity may differ'
    assert_error(request(case))
    assert_lookup(case)


def test_foreign_command_with_matching_document_is_rejected(command_api):
    case = command_api(wrong_command=True)
    receipt = case.state['receipts'][(DOC, COMMAND_ID)]
    assert receipt.command.binding.key.resource.source.document_id == DOC
    assert receipt.command.command_id == OTHER_COMMAND != COMMAND_ID
    expected = asdict(case.original)
    expected['command']['command_id'] = OTHER_COMMAND
    assert asdict(receipt) == expected, 'only command identity may differ'
    assert_error(request(case))
    assert_lookup(case)


def test_reuse_without_revision_rejected_by_response_validation(command_api):
    case = command_api(outcome='reuse', incomplete_reuse=True)
    receipt = case.state['receipts'][(DOC, COMMAND_ID)]
    assert receipt.outcome == 'reuse' and receipt.result_revision is None
    assert_error(request(case))
    assert_lookup(case)
