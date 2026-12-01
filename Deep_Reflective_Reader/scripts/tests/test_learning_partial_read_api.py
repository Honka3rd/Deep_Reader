"""Bounded checkpoint API reads over prepared ports, not storage/concurrency tests."""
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
    BatchPayload, LearningBlock, LearningRepository, LearningStorageError, OperationSnapshot,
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
from shared.learning_hint_assessment import HintAssessment, HintIssue
from shared.learning_results import GenerationProvenance, LearningProficiencyRef, TranslatedSentence
from shared.learning_source import LearningSourceBinding, SentenceResourceRef


DOC, OTHER, OP, BLOCK = 'book.txt', 'other-book.txt', 'operation-1', 'block-1'
TEXT = 'Hi. Go!'
PRIVATE = 'private checkpoint storage diagnostic'
ENDPOINT = '/documents/reading-interactions/learning/operations/partial'


def source_fields():
    return {'namespace': 'partial-read-api-test', 'scope_kind': 'workspace',
            'document_id': DOC, 'chapter_id': 'chapter-1', 'section_id': 'section-1',
            'task_unit_id': 'unit-1', 'content_block_id': BLOCK, 'structure_version': 2,
            'document_epoch': 'document-3', 'content_epoch': 'content-4',
            'effective_content_hash': sha256(TEXT.encode('utf-8')).hexdigest()}


def expected_token():
    # Independent application of the public canonical JSON/SHA-256 contract.
    value = ['learning-api-source-v1', source_fields()]
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':')).encode('utf-8')).hexdigest()


@pytest.fixture
def partial_api():
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(*, component='translation', scenario='stable'):
            scope = WorkspaceScope('partial-read-api-test')
            source = LearningSourceBinding(**source_fields())
            reference = SentenceResourceRef(source, 'b'*64)
            if component == 'translation':
                key = TranslationKey(reference, 'en', 'zh', 'learning-translation-2',
                                     'learning-translation-prompt-2')
                groups, checkpoints = (('sentence-1',), ('sentence-2',)), ('c'*64, 'd'*64)
                provenance = GenerationProvenance('fixture', 'fixed-model', 'learning-translation-prompt-2')
                batches = (
                    BatchPayload('translation', provenance, rows=(TranslatedSentence('sentence-1', '你好。'),)),
                    BatchPayload('translation', provenance, rows=(TranslatedSentence('sentence-2', '走吧！'),)),
                )
                pages = {(0, 1): (batches[0],), (1, 1): (batches[1],), (2, 1): (),
                         (0, 50): batches}
            else:
                key = HintsKey(reference, 'en', 'zh', 'learning-hints-6', 'learning-hints-prompt-4',
                               LearningProficiencyRef('cefr_reading', '1', 'B1'))
                groups, checkpoints = (('sentence-1',),), ('c'*64,)
                provenance = GenerationProvenance('fixture', 'fixed-model', 'learning-hints-prompt-4')
                batches = (BatchPayload('hints', provenance, items=(),
                    assessment=HintAssessment(1, 0, 1, 0, 0, (HintIssue('known_level', 1),))),)
                pages = {(0, 50): batches}
            operation = GenerationOperation(
                OP, GenerationBinding(key, 4, 7), 3, 41, BatchPlan(groups), 'partial',
                1000, 2000, 3000, checkpoints=checkpoints)
            snapshot = OperationSnapshot(operation, 9)
            book = BookPreferences(scope, DOC, 7, BookSettings('language_learning', None,
                (LanguageLearningSettings('en', 'cefr_reading', '1', 'B1'),)))
            changed_book = replace(book, revision=8)
            current_source = replace(source, content_epoch='content-5') if scenario == 'source_stale' else source
            snapshots = (snapshot,) * 6
            book_replies = (book,) * 12
            if scenario == 'missing':
                snapshots = (None,)
            elif scenario == 'settings_stale':
                book_replies = (changed_book,) * 12
            elif scenario == 'operation_changed':
                snapshots = (snapshot, replace(snapshot, operation=replace(operation, updated_at_ms=2001)))
            elif scenario == 'settings_changed':
                # Each service read has a coherent pair; only the two statuses differ.
                book_replies = (book, book, changed_book, changed_book)
            elif scenario == 'empty_checkpoint':
                pages[(0, 50)] = ()
            state = {
                'operation': operation, 'snapshot_replies': snapshots, 'batches': batches, 'pages': pages,
                'source': LearningBlock(current_source, TEXT),
                'workspace': WorkspacePreferences(scope, 4, 'zh'), 'book_replies': book_replies,
                'profile': {'document_language_code': 'en'},
                'other': {'document_id': OTHER, 'text': 'Protected text.',
                          'profile': {'document_language_code': 'ja'},
                          'preferences': BookPreferences(scope, OTHER, 13), 'artifact': 'unchanged'},
            }
            before = deepcopy(state)
            repository = Mock(spec_set=LearningRepository)
            repository.scope = scope
            preferences = Mock(spec_set=ReadingPreferencesRepository)
            preferences.scope = scope

            def forbidden(*args, **kwargs):
                pytest.fail('partial read attempted an unauthorized port or generation call')

            unused = []
            for port, contract, allowed in (
                (repository, LearningRepository, ('inspect_operation', 'resolve_blocks', 'read_checkpoints')),
                (preferences, ReadingPreferencesRepository, ('read_workspace', 'read_book')),
            ):
                for name in dir(contract):
                    if not name.startswith('_') and callable(getattr(contract, name)) and name not in allowed:
                        method = getattr(port, name)
                        method.side_effect = forbidden
                        unused.append(method)
            # Mock iterators/call records are not mutable business state. These are
            # prepared replies only; all consistency checks execute in production.
            repository.inspect_operation.side_effect = deepcopy(state['snapshot_replies'])
            repository.resolve_blocks.side_effect = [deepcopy((state['source'],)) for _ in range(6)]
            preferences.read_workspace.side_effect = [deepcopy(state['workspace']) for _ in range(12)]
            preferences.read_book.side_effect = deepcopy(state['book_replies'])
            profiles = Mock(side_effect=[SimpleNamespace(**deepcopy(state['profile'])) for _ in range(6)])

            def read_checkpoints(document_id, operation_id, *, offset, limit):
                if scenario == 'storage_failure':
                    raise LearningStorageError(PRIVATE)
                return deepcopy(state['pages'][(offset, limit)])

            repository.read_checkpoints.side_effect = read_checkpoints
            methods = ['key_for', 'prepare', 'generate', 'generate_batch', 'assemble',
                       'schedule', 'submit', 'dispatch', 'claim', 'recover']
            translation, hints = (Mock(spec_set=methods, side_effect=forbidden) for _ in range(2))
            for service in (translation, hints):
                for name in methods:
                    getattr(service, name).side_effect = forbidden
            preference_service = ReadingPreferencesService(preferences, ExistingProfileLanguageReader(profiles))
            context = LearningContext(repository, preference_service, translation, hints)
            events = Mock()
            events.attach_mock(repository, 'repository')
            events.attach_mock(preferences, 'preferences')
            events.attach_mock(profiles, 'profiles')
            app = FastAPI()
            app.include_router(router)
            app.dependency_overrides[get_learning_runtime] = lambda: SimpleNamespace(service=context)

            def cleanup():
                app.dependency_overrides.clear()
                assert state == before, 'partial read changed memory data'
                for method in unused:
                    method.assert_not_called()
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
            return SimpleNamespace(client=client, events=events, scope=scope, state=state)
        yield create


def request(case, **pagination):
    return case.client.post(ENDPOINT, json={
        'handle': {'doc_name': DOC, 'operation_id': OP}, **pagination})


def status_calls(case):
    return [call.repository.inspect_operation(DOC, OP),
            call.repository.resolve_blocks(DOC, (BLOCK,)),
            call.preferences.read_workspace(), call.preferences.read_book(DOC),
            call.profiles(case.scope, DOC),
            call.preferences.read_workspace(), call.preferences.read_book(DOC)]


def full_read_calls(case, *, offset=0, limit=50):
    return status_calls(case) + [call.repository.read_checkpoints(DOC, OP, offset=offset, limit=limit)] + status_calls(case)


def assert_response(response, batches, *, component='translation', offset=0, next_offset=None,
                    completed=2, total=2):
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {
        'handle': {'doc_name': DOC, 'operation_id': OP}, 'component': component,
        'source_token': expected_token(), 'offset': offset, 'completed_batches': completed,
        'total_batches': total, 'batches': batches, 'next_offset': next_offset,
    }


def assert_error(response, code, *, status=409, kind='conflict'):
    assert response.status_code == status
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {'detail': {'kind': kind, 'code': code}}
    assert PRIVATE not in response.text


def test_translation_batches_first_second_and_end(partial_api):
    case = partial_api()
    first = request(case, offset=0, limit=1)
    assert_response(first, [{'component': 'translation', 'batch_index': 0,
        'rows': [{'sentence_id': 'sentence-1', 'translated_text': '你好。'}]}], next_offset=1)
    assert case.events.mock_calls == full_read_calls(case, offset=0, limit=1)
    second = request(case, offset=1, limit=1)
    assert_response(second, [{'component': 'translation', 'batch_index': 1,
        'rows': [{'sentence_id': 'sentence-2', 'translated_text': '走吧！'}]}], offset=1)
    assert case.events.mock_calls == full_read_calls(case, offset=0, limit=1) + full_read_calls(case, offset=1, limit=1)
    assert_response(request(case, offset=2, limit=1), [], offset=2)
    assert case.events.mock_calls == sum((full_read_calls(case, offset=i, limit=1) for i in range(3)), [])


def test_empty_hints_checkpoint_is_not_a_complete_saved_result(partial_api):
    case = partial_api(component='hints')
    operation = case.state['operation']
    assert len(operation.checkpoints) == len(operation.plan.groups) == 1
    assert operation.state == 'partial' and operation.result_revision is None
    assert_response(request(case), [{'component': 'hints', 'batch_index': 0, 'items': [],
        'assessment': {'candidate_count': 1, 'accepted_count': 0, 'filtered_count': 1,
                       'rejected_count': 0, 'omitted_sentences': 0,
                       'issues': [{'code': 'known_level', 'count': 1}]}}],
        component='hints', completed=1, total=1)
    assert case.events.mock_calls == full_read_calls(case)


def test_missing_operation_stops_before_checkpoints(partial_api):
    case = partial_api(scenario='missing')
    assert_error(request(case), 'learning_source_changed')
    assert case.events.mock_calls == [call.repository.inspect_operation(DOC, OP)]


def test_initial_source_stale_stops_before_checkpoints(partial_api):
    case = partial_api(scenario='source_stale')
    assert_error(request(case), 'learning_source_changed')
    assert case.events.mock_calls == status_calls(case)


def test_initial_settings_stale_stops_before_checkpoints(partial_api):
    case = partial_api(scenario='settings_stale')
    assert_error(request(case), 'learning_source_changed')
    assert case.events.mock_calls == status_calls(case)


def test_changed_operation_discards_read_batches_without_retry(partial_api):
    case = partial_api(scenario='operation_changed')
    assert_error(request(case), 'learning_operation_conflict')
    assert case.events.mock_calls == full_read_calls(case)


def test_settings_change_between_coherent_status_reads_is_conflict(partial_api):
    case = partial_api(scenario='settings_changed')
    replies = case.state['book_replies']
    assert replies[0] == replies[1] and replies[2] == replies[3] and replies[0] != replies[2]
    assert_error(request(case), 'learning_operation_conflict')
    assert case.events.mock_calls == full_read_calls(case)


def test_negative_offset_rejected_before_ports(partial_api):
    case = partial_api()
    assert_error(request(case, offset=-1), 'learning_request_invalid', status=422, kind='invalid_request')
    assert case.events.mock_calls == []


def test_zero_limit_rejected_before_ports(partial_api):
    case = partial_api()
    assert_error(request(case, limit=0), 'learning_request_invalid', status=422, kind='invalid_request')
    assert case.events.mock_calls == []


def test_limit_101_rejected_before_ports(partial_api):
    case = partial_api()
    assert_error(request(case, limit=101), 'learning_request_invalid', status=422, kind='invalid_request')
    assert case.events.mock_calls == []


def test_checkpoint_storage_failure_stops_without_second_status_or_retry(partial_api):
    case = partial_api(scenario='storage_failure')
    assert_error(request(case), 'learning_read_failed', status=503, kind='unavailable')
    assert case.events.mock_calls == status_calls(case) + [
        call.repository.read_checkpoints(DOC, OP, offset=0, limit=50)]


def test_empty_reply_with_remaining_checkpoints_is_rejected(partial_api):
    case = partial_api(scenario='empty_checkpoint')
    assert len(case.state['operation'].checkpoints) == 2
    assert case.state['pages'][(0, 50)] == ()
    assert_error(request(case), 'learning_read_failed', status=503, kind='unavailable')
    assert case.events.mock_calls == full_read_calls(case)
