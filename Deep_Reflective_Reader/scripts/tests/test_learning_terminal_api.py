"""Immediate learning termination through real services; no wait or execution policy."""
from concurrent.futures import Future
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

from document_structure.learning_repository import (
    LearningBlock, LearningRepository, LearningStorageError, OperationSnapshot, SavedLearning,
)
from learning.context import LearningContext
from learning.service import LearningService
from learning_routes import get_learning_runtime, router
from reading_preferences.models import (
    BookPreferences, BookSettings, LanguageLearningSettings, WorkspacePreferences, WorkspaceScope,
)
from reading_preferences.profile_source import ExistingProfileLanguageReader
from reading_preferences.repository import ReadingPreferencesRepository
from reading_preferences.service import ReadingPreferencesService
from section_tasks.learning_cache import TranslationKey, hints_key_for, translation_key_for
from section_tasks.learning_generation_policy import (
    BatchPlan, CommandReceipt, GenerationBinding, GenerationCommand, GenerationOperation, ReadView, RequestDecision,
)
from section_tasks.learning_sentence_segmenter import SEGMENTATION_VERSION
from shared.learning_source import LearningSourceBinding, SentenceResource, SourceSpan


DOC, OTHER, BLOCK = 'book.txt', 'other-book.txt', 'block-1'
COMMAND, OP = 'empty-command', 'original-operation'
TEXT, BLANK = 'Hi. Go!', ' \n\t '
NOW, LEASE = 946684800000, 4321
PRIVATE = 'private terminal read diagnostic'
BASE = '/documents/reading-interactions/learning/'


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':')).encode('utf-8')).hexdigest()


def source_fields(text=TEXT):
    return {'namespace': 'learning-terminal-api-test', 'scope_kind': 'workspace',
            'document_id': DOC, 'chapter_id': 'chapter-1', 'section_id': 'section-1',
            'task_unit_id': 'unit-1', 'content_block_id': BLOCK, 'structure_version': 2,
            'document_epoch': 'document-3', 'content_epoch': 'content-4',
            'effective_content_hash': sha256(text.encode('utf-8')).hexdigest()}


def expected_resource(text):
    spans = () if text == BLANK else ({'start': 0, 'end': 3}, {'start': 4, 'end': 7})
    return {'source': source_fields(text), 'segmentation_version': SEGMENTATION_VERSION,
            'segmentation_language': 'en', 'source_length': len(text), 'schema_version': 1,
            'sentences': [{'sentence_id': 'sentence:' + digest([
                'learning-sentence-v1', source_fields(text), SEGMENTATION_VERSION, 'en', index, span]),
                'span': span} for index, span in enumerate(spans)]}


def expected_key(text):
    return {'resource': {'source': source_fields(text),
                        'resource_id': digest(['learning-resource-v1', expected_resource(text)])},
            'source_language': 'en', 'explanation_language': 'zh',
            'policy_version': 'learning-translation-2', 'prompt_version': 'learning-translation-prompt-2'}


@pytest.fixture
def terminal_api():
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(*, durable='succeeded', missing=False, lost_slot=False, empty=False, read_failure=False):
            scope = WorkspaceScope('learning-terminal-api-test')
            text = BLANK if empty else TEXT
            source = LearningSourceBinding(**source_fields(text))
            resource = SentenceResource.from_spans(source=source, effective_text=text,
                segmentation_version=SEGMENTATION_VERSION, segmentation_language='en',
                spans=() if empty else (SourceSpan(0, 3), SourceSpan(4, 7)))
            assert resource.to_dict() == expected_resource(text)
            key = TranslationKey(resource.reference, 'en', 'zh',
                                 'learning-translation-2', 'learning-translation-prompt-2')
            assert asdict(key) == expected_key(text)
            binding = GenerationBinding(key, 4, 7)
            command = GenerationCommand(COMMAND, binding, 'get_or_generate')
            snapshot = None
            if not empty and not missing:
                operation = GenerationOperation(OP, binding, 3, 41,
                    BatchPlan(tuple((row['sentence_id'],) for row in expected_resource(TEXT)['sentences'])),
                    durable, NOW-5000, NOW-4000, NOW+LEASE,
                    checkpoints=('a'*64, 'b'*64) if durable == 'succeeded' else ('a'*64,),
                    failure_code={'failed': 'provider_rejected', 'unknown': 'provider_outcome_unknown'}.get(durable),
                    result_revision=42 if durable == 'succeeded' else None,
                    outcome_uncertain=durable in ('running', 'unknown'))
                snapshot = OperationSnapshot(operation, None if lost_slot else 9)
            decision = RequestDecision('no_content', 0, None,
                CommandReceipt(command, 'no_content', None, None), replay=False)
            state = {'block': LearningBlock(source, text), 'workspace': WorkspacePreferences(scope, 4, 'zh'),
                     'book': BookPreferences(scope, DOC, 7, BookSettings('language_learning', None,
                         (LanguageLearningSettings('en', 'cefr_reading', '1', 'B1'),))),
                     'profile': {'document_language_code': 'en'}, 'snapshot': snapshot,
                     'saved': SavedLearning(key, ReadView('missing', None, None, None), resource),
                     'decision': decision, 'receipt': None,
                     'other': {'document_id': OTHER, 'text': 'Protected.', 'note': 'Keep note',
                               'preferences': {'mode': 'normal'}, 'artifact': {'revision': 13}}}
            before = deepcopy(state)

            def forbidden(*args, **kwargs):
                pytest.fail('terminal branch attempted unauthorized work or storage')

            repository = Mock(spec_set=LearningRepository)
            repository.scope = scope
            preferences = Mock(spec_set=ReadingPreferencesRepository)
            preferences.scope = scope
            unused = []
            allowed = ('resolve_blocks', 'lookup_command', 'read_batch', 'claim') if empty else ('resolve_blocks', 'inspect_operation')
            for port, contract, names in ((repository, LearningRepository, allowed),
                    (preferences, ReadingPreferencesRepository, ('read_workspace', 'read_book'))):
                for name in dir(contract):
                    if not name.startswith('_') and callable(getattr(contract, name)) and name not in names:
                        method = getattr(port, name)
                        method.side_effect = forbidden
                        unused.append(method)
            repository.resolve_blocks.side_effect = lambda doc, ids: deepcopy((state['block'],))
            if empty:
                repository.lookup_command.side_effect = lambda doc, cmd: state['receipt']
                repository.read_batch.side_effect = lambda doc, keys: deepcopy((state['saved'],))
                repository.claim.side_effect = lambda *args, **kwargs: deepcopy(state['decision'])
            else:
                def inspect(doc, op):
                    if read_failure:
                        raise LearningStorageError(PRIVATE)
                    return deepcopy(state['snapshot'])
                repository.inspect_operation.side_effect = inspect
            preferences.read_workspace.side_effect = lambda: deepcopy(state['workspace'])
            preferences.read_book.side_effect = lambda doc: deepcopy(state['book'])
            profiles = Mock(side_effect=lambda scope, doc: SimpleNamespace(**deepcopy(state['profile'])))
            preference_service = ReadingPreferencesService(preferences, ExistingProfileLanguageReader(profiles))
            translation, hints = SimpleNamespace(key_for=translation_key_for), SimpleNamespace(key_for=hints_key_for)
            for port in (translation, hints):
                for name in ('prepare', 'generate', 'generate_batch', 'assemble', 'schedule', 'submit',
                             'dispatch', 'wait', 'reconcile'):
                    method = Mock(side_effect=forbidden)
                    setattr(port, name, method)
                    unused.append(method)
            # Unresolved memory future: terminal paths must never await notification.
            future = Future()
            listeners = set()
            completion = Mock(spec_set=('subscribe', 'unsubscribe', 'notify'))

            def subscribe(doc, op):
                assert not listeners
                listeners.add((doc, op))
                return future

            def unsubscribe(doc, op, observed):
                assert observed is future
                listeners.remove((doc, op))

            completion.subscribe.side_effect = subscribe
            completion.unsubscribe.side_effect = unsubscribe
            completion.notify.side_effect = forbidden
            unused.append(completion.notify)
            accesses = []
            lease_read = Mock(return_value=LEASE)
            completion_read = Mock(side_effect=lambda: completion)

            class ObservationOnlyWorker:
                def __getattribute__(self, name):
                    accesses.append(name)
                    if name == 'lease_ms' and empty:
                        return lease_read()
                    if name == 'completion' and not empty:
                        return completion_read()
                    pytest.fail('terminal branch accessed worker: ' + name)

            worker = ObservationOnlyWorker()
            factory = Mock(side_effect=lambda *args, **kwargs: worker)
            clock = Mock(return_value=NOW) if empty else Mock(side_effect=forbidden)
            service = LearningService(repository, preference_service, translation, hints,
                lease_ms=LEASE, max_workers=2, clock=clock, worker_factory=factory)
            factory.assert_called_once_with(service.context, clock=clock, lease_ms=LEASE, max_workers=2)
            events = Mock()
            for name, port in [('repository', repository), ('preferences', preferences), ('profiles', profiles),
                               ('clock', clock), ('lease', lease_read), ('completion_read', completion_read),
                               ('completion', completion)]:
                events.attach_mock(port, name)
            app = FastAPI()
            app.include_router(router)
            app.dependency_overrides[get_learning_runtime] = lambda: SimpleNamespace(service=service)

            def cleanup():
                app.dependency_overrides.clear()
                assert state == before, 'terminal flow mutated protected memory'
                assert not listeners, 'terminal wait left a subscription'
                assert not future.done(), 'terminal path consumed or changed notification'
                assert completion.subscribe.call_count == completion.unsubscribe.call_count
                assert accesses == (['lease_ms'] * lease_read.call_count +
                                    ['completion'] * completion_read.call_count)
                factory.assert_called_once_with(service.context, clock=clock, lease_ms=LEASE, max_workers=2)
                if not empty:
                    clock.assert_not_called()
                    lease_read.assert_not_called()
                for method in unused:
                    method.assert_not_called()
                forbidden_imports = (
                    'main', 'llm', 'llama_index', 'openai', 'config', 'db', 'psycopg', 'psycopg2',
                    'learning.worker', 'section_tasks.learning_translation_service',
                    'section_tasks.learning_hints_service', 'reading_preferences.file_repository',
                    'document_structure.learning_file_repository',
                    'document_structure.structured_document_artifact_repository',
                    'document_structure.structured_document_store')
                assert not [name for name in (sys.modules.keys() - modules_before) if any(
                    name == prefix or name.startswith(prefix + '.') for prefix in forbidden_imports)]

            stack.callback(cleanup)
            client = stack.enter_context(TestClient(app))
            return SimpleNamespace(client=client, service=service, repository=repository, events=events,
                state=state, scope=scope, key=key, command=command, resource=resource, future=future)
        yield create


def preference_calls(case):
    return [call.preferences.read_workspace(), call.preferences.read_book(DOC), call.profiles(case.scope, DOC),
            call.preferences.read_workspace(), call.preferences.read_book(DOC)]


def status_calls(case, *, missing=False):
    return [call.repository.inspect_operation(DOC, OP)] + ([] if missing else [
        call.repository.resolve_blocks(DOC, (BLOCK,)), *preference_calls(case)])


def response_is(response, body, status=200):
    assert response.status_code == status
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == body
    assert PRIVATE not in response.text and OTHER not in response.text


def operation_request(case, endpoint, *, operation_id=OP):
    return case.client.post(BASE + 'operations/' + endpoint,
                            json={'handle': {'doc_name': DOC, 'operation_id': operation_id}})


def test_whitespace_generate_has_no_sentences_or_execution(terminal_api):
    case = terminal_api(empty=True)
    assert BLANK and not BLANK.strip()
    assert case.state['receipt'] is None and case.state['saved'].view.saved is None
    assert case.state['saved'].view.operation_state is None
    response = case.client.post(BASE + 'generate', json={
        'doc_name': DOC, 'content_block_id': BLOCK, 'component': 'translation', 'command_id': COMMAND,
        'expected_source_token': digest(['learning-api-source-v1', source_fields(BLANK)]),
        'expected_workspace_revision': 4, 'expected_book_revision': 7, 'intent': 'get_or_generate'})
    response_is(response, {'doc_name': DOC, 'command_id': COMMAND, 'outcome': 'no_content',
        'operation': None, 'replay': False, 'reason': None, 'result_revision': None})
    assert case.events.mock_calls == [call.repository.resolve_blocks(DOC, (BLOCK,)), *preference_calls(case),
        call.repository.resolve_blocks(DOC, (BLOCK,)), call.repository.lookup_command(DOC, COMMAND),
        call.repository.read_batch(DOC, (case.key,)), call.clock(), call.lease(),
        call.repository.claim(DOC, case.command, sentences=case.resource, plan=None, now_ms=NOW,
            lease_until_ms=NOW+LEASE, validate_binding=case.service.context.validate_binding)]
    key, = case.repository.read_batch.call_args.args[1]
    assert asdict(key) == expected_key(BLANK)
    args, kwargs = case.repository.claim.call_args
    assert asdict(args[1]) == {'command_id': COMMAND, 'binding': {'key': expected_key(BLANK),
        'workspace_revision': 4, 'book_revision': 7, 'active_mode': 'language_learning'},
        'intent': 'get_or_generate', 'retry_operation_id': None, 'acknowledge_possible_duplicate_cost': False}
    assert kwargs['sentences'].to_dict() == expected_resource(BLANK)
    assert kwargs['sentences'].sentences == ()
    assert kwargs['validate_binding'].__self__ is case.service.context
    assert kwargs['validate_binding'].__func__ is LearningContext.validate_binding


@pytest.mark.parametrize('durable,missing,lost_slot,outcome,reads', [
    ('succeeded', True, False, 'missing', 1),
    ('running', False, True, 'superseded', 1),
    ('failed', False, False, 'failed', 1),
    ('unknown', False, False, 'unknown', 1),
    ('succeeded', False, False, 'succeeded', 2),
], ids=['missing', 'superseded', 'failed', 'unknown', 'succeeded-revision'])
def test_reconcile_terminal_without_execution(terminal_api, durable, missing, lost_slot, outcome, reads):
    case = terminal_api(durable=durable, missing=missing, lost_slot=lost_slot)
    response_is(operation_request(case, 'reconcile'), {
        'doc_name': DOC, 'command_id': OP, 'outcome': outcome,
        'operation': None if missing else {'doc_name': DOC, 'operation_id': OP},
        'replay': False, 'reason': None, 'result_revision': 42 if outcome == 'succeeded' else None})
    # The second succeeded inspection belongs to the formal submission projection.
    assert case.events.mock_calls == status_calls(case, missing=missing) * reads


@pytest.mark.parametrize('missing', [True, False], ids=['missing', 'succeeded'])
def test_wait_terminal_unsubscribes_after_first_status(terminal_api, missing):
    case = terminal_api(missing=missing)
    expected = {'handle': {'doc_name': DOC, 'operation_id': OP},
        'state': 'missing' if missing else 'succeeded', 'durable_state': None if missing else 'succeeded',
        'component': None if missing else 'translation', 'content_block_id': None if missing else BLOCK,
        'source_token': None if missing else digest(['learning-api-source-v1', source_fields()]),
        'source_current': not missing, 'settings_current': not missing, 'owns_current_slot': not missing,
        'completed_batches': 0 if missing else 2, 'total_batches': 0 if missing else 2,
        'result_revision': None if missing else 42, 'outcome_uncertain': False, 'failure_code': None}
    response_is(operation_request(case, 'wait'), expected)
    assert case.events.mock_calls == [call.completion_read(), call.completion.subscribe(DOC, OP),
        *status_calls(case, missing=missing), call.completion.unsubscribe(DOC, OP, case.future)]


def test_wait_initial_read_failure_still_unsubscribes(terminal_api):
    case = terminal_api(read_failure=True)
    response_is(operation_request(case, 'wait'),
        {'detail': {'kind': 'unavailable', 'code': 'learning_read_failed'}}, 503)
    assert case.events.mock_calls == [call.completion_read(), call.completion.subscribe(DOC, OP),
        call.repository.inspect_operation(DOC, OP), call.completion.unsubscribe(DOC, OP, case.future)]


@pytest.mark.parametrize('endpoint', ['reconcile', 'wait'])
def test_invalid_handle_never_touches_ports(terminal_api, endpoint):
    case = terminal_api()
    response_is(operation_request(case, endpoint, operation_id=True),
        {'detail': {'kind': 'invalid_request', 'code': 'learning_request_invalid'}}, 422)
    assert case.events.mock_calls == []
