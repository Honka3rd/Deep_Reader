"""Operation status API over prepared memory replies; no expiry/recovery or generation."""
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

from document_structure.learning_repository import (
    LearningBlock, LearningRepository, LearningStorageError, OperationSnapshot,
)
from learning.context import LearningContext
from learning_routes import get_learning_runtime, router
from reading_preferences.models import (
    BookPreferences, BookSettings, LanguageLearningSettings, WorkspacePreferences, WorkspaceScope,
)
from reading_preferences.profile_source import ExistingProfileLanguageReader
from reading_preferences.repository import ReadingPreferencesRepository
from reading_preferences.service import ReadingPreferencesService
from section_tasks.learning_cache import HintsKey, TranslationKey
from section_tasks.learning_generation_policy import BatchPlan, GenerationBinding, GenerationOperation
from section_tasks.learning_sentence_segmenter import SEGMENTATION_VERSION
from shared.learning_results import LearningProficiencyRef
from shared.learning_source import LearningSourceBinding, SentenceResource, SourceSpan


DOC, OTHER = 'book.txt', 'private-other-book.txt'
OP, BLOCK = 'operation-1', 'block-1'
ENDPOINT = '/documents/reading-interactions/learning/operations/read'
PRIVATE = 'private operation storage diagnostic'
TEXT = 'Hi. Go!'
# Fixed historical timestamps (2000-01-01); status must not consult time or expire.
CREATED, UPDATED, LEASE = 946684800000, 946684801000, 946684802000


def source_fields(document_id=DOC):
    return {'namespace': 'operation-read-api-test', 'scope_kind': 'workspace',
            'document_id': document_id, 'chapter_id': 'chapter-1', 'section_id': 'section-1',
            'task_unit_id': 'unit-1', 'content_block_id': BLOCK, 'structure_version': 2,
            'document_epoch': 'document-3', 'content_epoch': 'content-4',
            'effective_content_hash': sha256(TEXT.encode('utf-8')).hexdigest()}


def expected_token(document_id=DOC):
    # Public canonical JSON contract, independently applied to literal fixture fields.
    return sha256(json.dumps(['learning-api-source-v1', source_fields(document_id)],
                             ensure_ascii=False, sort_keys=True,
                             separators=(',', ':')).encode('utf-8')).hexdigest()


@pytest.fixture
def operation_api():
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(*, durable='running', component='translation', entry_revision=9,
                   missing=False, source_changed=False, settings_changed=False,
                   storage_failure=False, wrong_book=False):
            scope = WorkspaceScope('operation-read-api-test')
            bound_source = LearningSourceBinding(**source_fields(OTHER if wrong_book else DOC))
            resource = SentenceResource.from_spans(
                source=bound_source, effective_text=TEXT, segmentation_version=SEGMENTATION_VERSION,
                segmentation_language='en', spans=(SourceSpan(0, 3), SourceSpan(4, 7)))
            if component == 'hints':
                key = HintsKey(resource.reference, 'en', 'zh', 'learning-hints-6',
                               'learning-hints-prompt-4', LearningProficiencyRef('cefr_reading', '1', 'B1'))
            else:
                key = TranslationKey(resource.reference, 'en', 'zh', 'learning-translation-2',
                                     'learning-translation-prompt-2')
            checkpoints = {'running': (), 'partial': ('a'*64,), 'succeeded': ('a'*64, 'b'*64),
                           'unknown': ('a'*64,)}[durable]
            operation = GenerationOperation(
                operation_id=OP,
                binding=GenerationBinding(key, 4, 7), fence=3, base_result_revision=41,
                plan=BatchPlan(tuple((sentence.sentence_id,) for sentence in resource.sentences)),
                state=durable, created_at_ms=CREATED, updated_at_ms=UPDATED, lease_until_ms=LEASE,
                checkpoints=checkpoints,
                failure_code='provider_outcome_unknown' if durable == 'unknown' else None,
                result_revision=42 if durable == 'succeeded' else None,
                outcome_uncertain=durable in ('running', 'unknown'))
            current_source = LearningSourceBinding(**source_fields())
            if source_changed:
                current_source = replace(current_source, content_epoch='content-5')
            current_book = BookPreferences(scope, DOC, 8 if settings_changed else 7,
                BookSettings('language_learning', None, (LanguageLearningSettings(
                    'en', 'cefr_reading', '1', 'B2' if settings_changed else 'B1'),)))
            state = {
                'operation_reply': None if missing else OperationSnapshot(operation, entry_revision),
                'other_operation': {'operation_id': 'protected-operation', 'state': 'claimed'},
                'sources': {DOC: LearningBlock(current_source, TEXT),
                            OTHER: LearningBlock(LearningSourceBinding(**source_fields(OTHER)), TEXT)},
                'workspace': WorkspacePreferences(scope, 4, 'zh'),
                'books': {DOC: current_book, OTHER: BookPreferences(scope, OTHER, 13)},
                'profiles': {DOC: {'document_language_code': 'en'},
                             OTHER: {'document_language_code': 'ja'}},
            }
            before = deepcopy(state)
            repository = Mock(spec_set=LearningRepository)
            repository.scope = scope
            preferences = Mock(spec_set=ReadingPreferencesRepository)
            preferences.scope = scope

            def forbidden(*args, **kwargs):
                pytest.fail('operation status attempted an unauthorized read/write or generation')

            unused = [getattr(repository, name) for name in (
                'read_sources', 'read_sentences', 'read_batch', 'read_translations', 'save_sentences',
                'claim', 'write_operation', 'lookup_operation', 'lookup_command', 'read_checkpoints')]
            unused += [getattr(preferences, name) for name in ('save_workspace', 'save_book', 'delete_book', 'rename_book')]
            for method in unused:
                method.side_effect = forbidden
            translation = Mock(spec_set=['key_for', 'prepare', 'generate', 'generate_batch', 'assemble', 'schedule', 'submit'],
                               side_effect=forbidden)
            hints = Mock(spec_set=['key_for', 'prepare', 'generate', 'generate_batch', 'assemble', 'schedule', 'submit'],
                         side_effect=forbidden)
            for service in (translation, hints):
                for name in ('key_for', 'prepare', 'generate', 'generate_batch', 'assemble', 'schedule', 'submit'):
                    getattr(service, name).side_effect = forbidden

            def inspect_operation(document_id, operation_id):
                if storage_failure:
                    raise LearningStorageError(PRIVATE)
                # Prepared port reply only, including the deliberate wrong-book fixture.
                return deepcopy(state['operation_reply'])

            def resolve_blocks(document_id, block_ids):
                assert block_ids == (BLOCK,)
                return (deepcopy(state['sources'][document_id]),)

            def load_profile(actual_scope, document_id):
                assert actual_scope == scope
                return SimpleNamespace(**deepcopy(state['profiles'][document_id]))

            repository.inspect_operation.side_effect = inspect_operation
            repository.resolve_blocks.side_effect = resolve_blocks
            preferences.read_workspace.side_effect = lambda: deepcopy(state['workspace'])
            preferences.read_book.side_effect = lambda doc: deepcopy(state['books'][doc])
            profiles = Mock(side_effect=load_profile)
            preference_service = ReadingPreferencesService(preferences, ExistingProfileLanguageReader(profiles))
            context = LearningContext(repository, preference_service, translation, hints)
            app = FastAPI()
            app.include_router(router)
            app.dependency_overrides[get_learning_runtime] = lambda: SimpleNamespace(service=context)

            def cleanup():
                app.dependency_overrides.clear()
                assert state == before, 'operation read changed memory data'
                for method in unused:
                    method.assert_not_called()
                assert translation.mock_calls == hints.mock_calls == []
                forbidden_imports = ('main', 'llm', 'llama_index', 'openai', 'config', 'db', 'psycopg', 'psycopg2',
                                     'learning.worker',
                                     'section_tasks.learning_translation_service', 'section_tasks.learning_hints_service',
                                     'reading_preferences.file_repository', 'document_structure.learning_file_repository',
                                     'document_structure.structured_document_artifact_repository',
                                     'document_structure.structured_document_store')
                assert not [name for name in (sys.modules.keys() - modules_before) if any(
                    name == prefix or name.startswith(prefix + '.') for prefix in forbidden_imports)]

            stack.callback(cleanup)
            client = stack.enter_context(TestClient(app))
            return SimpleNamespace(client=client, repository=repository, preferences=preferences,
                                   profiles=profiles, scope=scope, state=state, before=before)
        yield create


def request(case, operation_id=OP):
    return case.client.post(ENDPOINT, json={'handle': {'doc_name': DOC, 'operation_id': operation_id}})


def assert_status(response, *, state='running', durable='running', component='translation',
                  source_current=True, settings_current=True, owns=True, completed=0,
                  revision=None, uncertain=True, failure=None):
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {
        'handle': {'doc_name': DOC, 'operation_id': OP}, 'state': state, 'durable_state': durable,
        'component': component, 'content_block_id': BLOCK, 'source_token': expected_token(),
        'source_current': source_current, 'settings_current': settings_current, 'owns_current_slot': owns,
        'completed_batches': completed, 'total_batches': 2, 'result_revision': revision,
        'outcome_uncertain': uncertain, 'failure_code': failure,
    }


def assert_reads(case, *, times=1, operation_only=False):
    expected = [call.inspect_operation(DOC, OP)]
    if not operation_only:
        expected.append(call.resolve_blocks(DOC, (BLOCK,)))
    assert case.repository.mock_calls == expected * times
    if operation_only:
        assert case.preferences.mock_calls == []
        case.profiles.assert_not_called()
    else:
        assert case.preferences.mock_calls == [call.read_workspace(), call.read_book(DOC),
                                              call.read_workspace(), call.read_book(DOC)] * times
        assert case.profiles.call_args_list == [call(case.scope, DOC)] * times


def assert_error(response, status, kind, code):
    assert response.status_code == status
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {'detail': {'kind': kind, 'code': code}}
    assert PRIVATE not in response.text


def test_missing_operation_has_complete_empty_response(operation_api):
    case = operation_api(missing=True)
    response = request(case)
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {
        'handle': {'doc_name': DOC, 'operation_id': OP}, 'state': 'missing', 'durable_state': None,
        'component': None, 'content_block_id': None, 'source_token': None,
        'source_current': False, 'settings_current': False, 'owns_current_slot': False,
        'completed_batches': 0, 'total_batches': 0, 'result_revision': None,
        'outcome_uncertain': False, 'failure_code': None,
    }
    assert_reads(case, operation_only=True)


def test_running_with_historical_lease_is_not_expired(operation_api):
    case = operation_api()
    first, second = request(case), request(case)
    assert_status(first)
    assert_status(second)
    assert first.json() == second.json()
    assert case.before['operation_reply'].operation.lease_until_ms == 946684802000
    assert_reads(case, times=2)


def test_partial_reports_exact_progress_without_completion(operation_api):
    case = operation_api(durable='partial', component='hints')
    assert_status(request(case), state='partial', durable='partial', component='hints', completed=1, uncertain=False)
    assert_reads(case)


def test_succeeded_without_current_slot_retains_receipt(operation_api):
    case = operation_api(durable='succeeded', entry_revision=None)
    assert_status(request(case), state='succeeded', durable='succeeded', owns=False,
                  completed=2, revision=42, uncertain=False)
    assert_reads(case)


def test_unknown_retains_uncertainty_and_safe_failure_code(operation_api):
    case = operation_api(durable='unknown')
    assert_status(request(case), state='unknown', durable='unknown', completed=1,
                  failure='provider_outcome_unknown')
    assert_reads(case)


def test_source_change_projects_stale_but_retains_durable_result(operation_api):
    case = operation_api(durable='succeeded', source_changed=True)
    assert_status(request(case), state='stale', durable='succeeded', source_current=False,
                  completed=2, revision=42, uncertain=False)
    assert_reads(case)


def test_settings_change_projects_stale_without_repair(operation_api):
    case = operation_api(durable='partial', component='hints', settings_changed=True)
    assert_status(request(case), state='stale', durable='partial', component='hints',
                  settings_current=False, completed=1, uncertain=False)
    assert case.before['books'][DOC].revision == 8
    assert case.before['books'][DOC].settings.modes[0].level_id == 'B2'
    assert_reads(case)


def test_invalid_handle_rejected_before_ports(operation_api):
    case = operation_api()
    assert_error(request(case, True), 422, 'invalid_request', 'learning_request_invalid')
    assert case.repository.mock_calls == case.preferences.mock_calls == []
    case.profiles.assert_not_called()


def test_operation_storage_failure_is_sanitized_without_retry(operation_api):
    case = operation_api(storage_failure=True)
    assert_error(request(case), 503, 'unavailable', 'learning_read_failed')
    assert_reads(case, operation_only=True)


def test_wrong_book_operation_rejected_by_projection(operation_api):
    case = operation_api(wrong_book=True)
    operation = case.state['operation_reply'].operation
    assert operation.operation_id == OP
    assert operation.binding.key.resource.source.document_id == OTHER
    assert OTHER != DOC
    response = request(case)
    assert_error(response, 503, 'unavailable', 'learning_read_failed')
    for private_value in (OTHER, expected_token(OTHER)):
        assert private_value not in response.text
    assert_reads(case)
