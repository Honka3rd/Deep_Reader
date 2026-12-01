"""Formal generate receipt replay over memory ports, never worker execution."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from document_structure.learning_repository import LearningBlock, LearningRepository, LearningStorageError
from learning.service import LearningService
from learning_routes import get_learning_runtime, router
from reading_preferences.models import (
    BookPreferences, BookSettings, LanguageLearningSettings, WorkspacePreferences, WorkspaceScope,
)
from reading_preferences.profile_source import ExistingProfileLanguageReader
from reading_preferences.repository import ReadingPreferencesRepository
from reading_preferences.service import ReadingPreferencesService
from section_tasks.learning_cache import HintsKey, TranslationKey, hints_key_for, translation_key_for
from section_tasks.learning_generation_policy import CommandReceipt, GenerationBinding, GenerationCommand
from section_tasks.learning_sentence_segmenter import SEGMENTATION_VERSION
from shared.learning_results import LearningProficiencyRef
from shared.learning_source import LearningSourceBinding, SentenceResource, SourceSpan


DOC, OTHER, BLOCK = 'book.txt', 'other-book.txt', 'block-1'
COMMAND, OP = 'command-1', 'original-operation'
TEXT, PRIVATE = 'Hi. Go!', 'private command receipt diagnostic'
ENDPOINT = '/documents/reading-interactions/learning/generate'
VERSIONS = {'translation': ('learning-translation-2', 'learning-translation-prompt-2'),
            'hints': ('learning-hints-6', 'learning-hints-prompt-4')}


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':')).encode('utf-8')).hexdigest()


def source_fields():
    return {'namespace': 'generate-replay-api-test', 'scope_kind': 'workspace',
            'document_id': DOC, 'chapter_id': 'chapter-1', 'section_id': 'section-1',
            'task_unit_id': 'unit-1', 'content_block_id': BLOCK, 'structure_version': 2,
            'document_epoch': 'document-3', 'content_epoch': 'content-4',
            'effective_content_hash': sha256(TEXT.encode('utf-8')).hexdigest()}


def expected_resource():
    # Fixed independently reviewed spans, not segmenter/service output.
    sentences = []
    for index, span in enumerate(({'start': 0, 'end': 3}, {'start': 4, 'end': 7})):
        sentence_id = 'sentence:' + digest(['learning-sentence-v1', source_fields(),
                                           SEGMENTATION_VERSION, 'en', index, span])
        sentences.append({'sentence_id': sentence_id, 'span': span})
    return {'source': source_fields(), 'segmentation_version': SEGMENTATION_VERSION,
            'segmentation_language': 'en', 'source_length': 7, 'sentences': sentences,
            'schema_version': 1}


def expected_command(component, *, intent='get_or_generate'):
    policy, prompt = VERSIONS[component]
    key = {'resource': {'source': source_fields(),
                       'resource_id': digest(['learning-resource-v1', expected_resource()])},
           'source_language': 'en', 'explanation_language': 'zh',
           'policy_version': policy, 'prompt_version': prompt}
    if component == 'hints':
        key['proficiency'] = {'scheme_id': 'cefr_reading', 'scheme_version': '1', 'level_id': 'B1'}
    return {'command_id': COMMAND, 'binding': {'key': key, 'workspace_revision': 4,
             'book_revision': 7, 'active_mode': 'language_learning'}, 'intent': intent,
            'retry_operation_id': None, 'acknowledge_possible_duplicate_cost': False}


@pytest.fixture
def replay_api():
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(*, component='translation', outcome='claimed', source_changed=False,
                   storage_failure=False, incomplete_reuse=False):
            scope = WorkspaceScope('generate-replay-api-test')
            source = LearningSourceBinding(**source_fields())
            resource = SentenceResource.from_spans(source=source, effective_text=TEXT,
                segmentation_version=SEGMENTATION_VERSION, segmentation_language='en',
                spans=(SourceSpan(0, 3), SourceSpan(4, 7)))
            assert resource.to_dict() == expected_resource()
            if component == 'translation':
                key = TranslationKey(resource.reference, 'en', 'zh', *VERSIONS[component])
            else:
                key = HintsKey(resource.reference, 'en', 'zh', *VERSIONS[component],
                               LearningProficiencyRef('cefr_reading', '1', 'B1'))
            command = GenerationCommand(COMMAND, GenerationBinding(key, 4, 7))
            assert key.component == component
            assert asdict(command) == expected_command(component)
            complete_receipt = CommandReceipt(command, outcome, OP if outcome == 'claimed' else None,
                42 if outcome == 'reuse' else None, 'generation_budget_denied' if outcome == 'denied' else None)
            receipt = replace(complete_receipt, result_revision=None) if incomplete_reuse else complete_receipt
            first = LearningBlock(source, TEXT)
            second = LearningBlock(replace(source, content_epoch='content-5'), TEXT) if source_changed else first
            book = BookPreferences(scope, DOC, 7, BookSettings('language_learning', None,
                (LanguageLearningSettings('en', 'cefr_reading', '1', 'B1'),)))
            state = {'sources': (first, second), 'resource': resource, 'receipt': receipt,
                     'workspace': WorkspacePreferences(scope, 4, 'zh'), 'book': book,
                     'profile': {'document_language_code': 'en'},
                     'operation': {'operation_id': OP, 'state': 'claimed'},
                     'saved': {'revision': 42, 'text': 'Protected saved text.'},
                     'other': {'document_id': OTHER, 'text': 'Other protected text.',
                               'profile': {'document_language_code': 'ja'}, 'revision': 13}}
            before = deepcopy(state)

            def forbidden(*args, **kwargs):
                pytest.fail('receipt replay attempted generation or an unauthorized port')

            worker_accesses = []

            class ForbiddenWorker:
                def __getattribute__(self, name):
                    worker_accesses.append(name)
                    pytest.fail('receipt replay accessed worker attribute: ' + name)

            worker = ForbiddenWorker()
            factory = Mock(side_effect=lambda *args, **kwargs: worker)
            clock = Mock(side_effect=forbidden)
            repository = Mock(spec_set=LearningRepository)
            repository.scope = scope
            preferences = Mock(spec_set=ReadingPreferencesRepository)
            preferences.scope = scope
            unused = []
            for port, contract, allowed in (
                (repository, LearningRepository, ('resolve_blocks', 'lookup_command')),
                (preferences, ReadingPreferencesRepository, ('read_workspace', 'read_book')),
            ):
                for name in dir(contract):
                    if not name.startswith('_') and callable(getattr(contract, name)) and name not in allowed:
                        method = getattr(port, name)
                        method.side_effect = forbidden
                        unused.append(method)
            repository.resolve_blocks.side_effect = [deepcopy((block,)) for block in (first, second, first, second)]

            def lookup(document_id, command_id):
                if storage_failure:
                    raise LearningStorageError(PRIVATE)
                return deepcopy(state['receipt'])

            repository.lookup_command.side_effect = lookup
            preferences.read_workspace.side_effect = lambda: deepcopy(state['workspace'])
            preferences.read_book.side_effect = lambda doc: deepcopy(state['book'])
            profiles = Mock(side_effect=lambda actual_scope, doc: SimpleNamespace(**deepcopy(state['profile'])))
            preference_service = ReadingPreferencesService(preferences, ExistingProfileLanguageReader(profiles))
            translation, hints = SimpleNamespace(key_for=translation_key_for), SimpleNamespace(key_for=hints_key_for)
            for port in (translation, hints):
                for name in ('prepare', 'generate', 'generate_batch', 'assemble', 'schedule', 'submit', 'dispatch'):
                    method = Mock(side_effect=forbidden)
                    setattr(port, name, method)
                    unused.append(method)
            service = LearningService(repository, preference_service, translation, hints,
                lease_ms=4321, max_workers=2, clock=clock, worker_factory=factory)
            assert service.worker is worker
            factory.assert_called_once_with(service.context, clock=clock, lease_ms=4321, max_workers=2)
            clock.assert_not_called()
            events = Mock()
            events.attach_mock(repository, 'repository')
            events.attach_mock(preferences, 'preferences')
            events.attach_mock(profiles, 'profiles')
            app = FastAPI()
            app.include_router(router)
            app.dependency_overrides[get_learning_runtime] = lambda: SimpleNamespace(service=service)

            def cleanup():
                app.dependency_overrides.clear()
                assert state == before, 'receipt replay changed memory data'
                factory.assert_called_once_with(service.context, clock=clock, lease_ms=4321, max_workers=2)
                assert worker_accesses == []
                clock.assert_not_called()
                for method in unused:
                    method.assert_not_called()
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
            return SimpleNamespace(client=client, events=events, scope=scope, state=state,
                                   complete_receipt=complete_receipt, component=component)
        yield create


def payload(case):
    return {'doc_name': DOC, 'content_block_id': BLOCK, 'component': case.component,
            'command_id': COMMAND, 'expected_source_token': digest(['learning-api-source-v1', source_fields()]),
            'expected_workspace_revision': 4, 'expected_book_revision': 7,
            'intent': 'get_or_generate'}


def post(case, body=None):
    body = payload(case) if body is None else body
    assert body['expected_source_token'] == digest(['learning-api-source-v1', asdict(case.state['sources'][0].source)])
    return case.client.post(ENDPOINT, json=body)


def read_calls(case, *, lookups=1):
    return [call.repository.resolve_blocks(DOC, (BLOCK,)),
            call.preferences.read_workspace(), call.preferences.read_book(DOC),
            call.profiles(case.scope, DOC),
            call.preferences.read_workspace(), call.preferences.read_book(DOC),
            call.repository.resolve_blocks(DOC, (BLOCK,))] + [call.repository.lookup_command(DOC, COMMAND)] * lookups


def assert_success(response, outcome='claimed', *, revision=None, reason=None):
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {
        'doc_name': DOC, 'command_id': COMMAND, 'outcome': outcome,
        'operation': {'doc_name': DOC, 'operation_id': OP} if outcome == 'claimed' else None,
        'replay': True, 'reason': reason, 'result_revision': revision,
    }


def assert_error(response, code, *, status=409, kind='conflict', recovery=None):
    assert response.status_code == status
    assert response.headers['cache-control'] == 'no-store'
    detail = {'kind': kind, 'code': code}
    if recovery is not None:
        detail['recovery'] = recovery
    assert response.json() == {'detail': detail}
    assert PRIVATE not in response.text


def test_translation_claimed_replay_twice_without_execution(replay_api):
    case = replay_api()
    first = post(case)
    assert_success(first)
    assert case.events.mock_calls == read_calls(case)
    second = post(case)
    assert_success(second)
    assert first.json() == second.json()
    assert case.events.mock_calls == read_calls(case) * 2


def test_hints_claimed_replay_uses_formal_proficiency_key(replay_api):
    case = replay_api(component='hints')
    assert asdict(case.state['receipt'].command) == expected_command('hints')
    assert_success(post(case))
    assert case.events.mock_calls == read_calls(case)


def test_reuse_replays_exact_revision_with_projection_lookup(replay_api):
    case = replay_api(outcome='reuse')
    assert_success(post(case), 'reuse', revision=42)
    assert case.events.mock_calls == read_calls(case, lookups=2)


def test_denied_replays_safe_reason_without_admission(replay_api):
    case = replay_api(outcome='denied')
    assert_success(post(case), 'denied', reason='generation_budget_denied')
    assert case.events.mock_calls == read_calls(case)


def test_same_command_with_only_intent_changed_conflicts(replay_api):
    case = replay_api()
    body = {**payload(case), 'intent': 'regenerate'}
    original = asdict(case.state['receipt'].command)
    requested = expected_command('translation', intent='regenerate')
    assert original == expected_command('translation')
    assert requested == {**original, 'intent': 'regenerate'}
    assert body == {**payload(case), 'intent': requested['intent']}
    assert_error(post(case, body), 'learning_command_conflict')
    assert case.events.mock_calls == read_calls(case)


def test_stale_workspace_revision_stops_before_lookup(replay_api):
    case = replay_api()
    body = {**payload(case), 'expected_workspace_revision': 3}
    assert body['expected_book_revision'] == case.state['book'].revision == 7
    assert body['expected_workspace_revision'] != case.state['workspace'].revision == 4
    assert_error(post(case, body), 'learning_settings_changed')
    assert case.events.mock_calls == read_calls(case, lookups=0)


def test_stale_book_revision_stops_before_lookup(replay_api):
    case = replay_api()
    body = {**payload(case), 'expected_book_revision': 6}
    assert body['expected_workspace_revision'] == case.state['workspace'].revision == 4
    assert body['expected_book_revision'] != case.state['book'].revision == 7
    assert_error(post(case, body), 'learning_settings_changed')
    assert case.events.mock_calls == read_calls(case, lookups=0)


def test_source_epoch_changes_between_route_and_selection(replay_api):
    case = replay_api(source_changed=True)
    first, second = case.state['sources']
    assert asdict(first.source) == source_fields()
    assert asdict(second.source) == {**source_fields(), 'content_epoch': 'content-5'}
    assert first.effective_text == second.effective_text == TEXT
    assert_error(post(case), 'learning_source_changed')
    assert case.events.mock_calls == read_calls(case, lookups=0)


def test_lookup_storage_failure_is_private_and_not_retried(replay_api):
    case = replay_api(storage_failure=True)
    assert_error(post(case), 'learning_storage_unavailable', status=503, kind='unavailable')
    assert case.events.mock_calls == read_calls(case)


def test_incomplete_reuse_receipt_maps_unknown_without_write(replay_api):
    case = replay_api(outcome='reuse', incomplete_reuse=True)
    assert case.complete_receipt.result_revision == 42
    assert asdict(case.state['receipt']) == {**asdict(case.complete_receipt), 'result_revision': None}
    assert_error(post(case), 'learning_commit_unknown', status=503, kind='unknown', recovery='lookup_command')
    assert case.events.mock_calls == read_calls(case, lookups=2)
