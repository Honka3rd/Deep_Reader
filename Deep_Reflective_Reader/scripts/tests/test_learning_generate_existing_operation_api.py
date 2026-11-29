"""Existing-operation decisions through formal service; no claim policy or execution."""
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
    LearningBlock, LearningCommitUnknown, LearningRepository, LearningStorageError, SavedLearning,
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
from section_tasks.learning_cache import HintsKey, TranslationKey, hints_key_for, translation_key_for
from section_tasks.learning_generation_policy import (
    BatchPlan, CommandReceipt, GenerationBinding, GenerationCommand, GenerationOperation, ReadView, RequestDecision,
)
from section_tasks.learning_sentence_segmenter import SEGMENTATION_VERSION
from shared.learning_results import LearningProficiencyRef
from shared.learning_source import LearningContractError, LearningSourceBinding, SentenceResource, SourceSpan


DOC, OTHER, BLOCK = 'book.txt', 'other-book.txt', 'block-1'
COMMAND, OP = 'new-command', 'original-operation'
TEXT, PRIVATE = 'Hi. Go!', 'private existing operation claim diagnostic'
NOW, LEASE = 946684800000, 4321
ENDPOINT = '/documents/reading-interactions/learning/generate'
VERSIONS = {'translation': ('learning-translation-2', 'learning-translation-prompt-2'),
            'hints': ('learning-hints-6', 'learning-hints-prompt-4')}


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':')).encode('utf-8')).hexdigest()


def source_fields():
    return {'namespace': 'generate-existing-operation-api-test', 'scope_kind': 'workspace',
            'document_id': DOC, 'chapter_id': 'chapter-1', 'section_id': 'section-1',
            'task_unit_id': 'unit-1', 'content_block_id': BLOCK, 'structure_version': 2,
            'document_epoch': 'document-3', 'content_epoch': 'content-4',
            'effective_content_hash': sha256(TEXT.encode('utf-8')).hexdigest()}


def expected_resource():
    sentences = []
    for index, span in enumerate(({'start': 0, 'end': 3}, {'start': 4, 'end': 7})):
        sentences.append({'sentence_id': 'sentence:' + digest([
            'learning-sentence-v1', source_fields(), SEGMENTATION_VERSION, 'en', index, span]), 'span': span})
    return {'source': source_fields(), 'segmentation_version': SEGMENTATION_VERSION,
            'segmentation_language': 'en', 'source_length': 7, 'sentences': sentences, 'schema_version': 1}


def expected_key(component):
    policy, prompt = VERSIONS[component]
    value = {'resource': {'source': source_fields(),
                         'resource_id': digest(['learning-resource-v1', expected_resource()])},
             'source_language': 'en', 'explanation_language': 'zh',
             'policy_version': policy, 'prompt_version': prompt}
    if component == 'hints':
        value['proficiency'] = {'scheme_id': 'cefr_reading', 'scheme_version': '1', 'level_id': 'B1'}
    return value


def expected_command(component, intent='get_or_generate'):
    return {'command_id': COMMAND, 'binding': {'key': expected_key(component),
             'workspace_revision': 4, 'book_revision': 7, 'active_mode': 'language_learning'},
            'intent': intent, 'retry_operation_id': None,
            'acknowledge_possible_duplicate_cost': False}


@pytest.fixture
def existing_api():
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(*, operation_state, outcome, component='translation', intent='get_or_generate', failure=None):
            scope = WorkspaceScope('generate-existing-operation-api-test')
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
            assert key.component == component and asdict(key) == expected_key(component)
            binding = GenerationBinding(key, 4, 7)
            command = GenerationCommand(COMMAND, binding, intent)
            assert asdict(command) == expected_command(component, intent)
            # Shape-only prepared operation data. The outcome is supplied by each
            # case, never decided by this fixture or the claim port from its state.
            checkpoints = () if operation_state in ('claimed', 'running') else ('c'*64,)
            operation = GenerationOperation(
                OP, binding, 3, 41,
                BatchPlan(tuple((row['sentence_id'],) for row in expected_resource()['sentences'])),
                operation_state, NOW-5000, NOW-4000, NOW+LEASE, checkpoints=checkpoints,
                failure_code={'unknown': 'provider_outcome_unknown', 'failed': 'provider_rejected',
                              'stale': 'binding_changed'}.get(operation_state),
                outcome_uncertain=operation_state in ('running', 'unknown'))
            saved = SavedLearning(key, ReadView(operation_state, None, operation_state, OP), resource)
            receipt = CommandReceipt(command, outcome, OP, None)
            decision = RequestDecision(outcome, 9, None, receipt, replay=False)
            book = BookPreferences(scope, DOC, 7, BookSettings('language_learning', None,
                (LanguageLearningSettings('en', 'cefr_reading', '1', 'B1'),)))
            state = {'block': LearningBlock(source, TEXT), 'workspace': WorkspacePreferences(scope, 4, 'zh'),
                     'book': book, 'profile': {'document_language_code': 'en'}, 'operation': operation,
                     'saved_reply': saved, 'decision': decision, 'lookup_reply': None,
                     'other': {'document_id': OTHER, 'text': 'Protected other text.', 'revision': 13,
                               'profile': {'document_language_code': 'ja'}, 'artifact': 'unchanged'}}
            before = deepcopy(state)

            def forbidden(*args, **kwargs):
                pytest.fail('existing-operation request attempted unauthorized work or storage')

            accesses = []
            lease_read = Mock(return_value=LEASE)

            class LeaseOnlyWorker:
                def __getattribute__(self, name):
                    accesses.append(name)
                    if name == 'lease_ms':
                        return lease_read()
                    pytest.fail('existing-operation request accessed worker: ' + name)

            worker = LeaseOnlyWorker()
            factory = Mock(side_effect=lambda *args, **kwargs: worker)
            clock = Mock(return_value=NOW)
            repository = Mock(spec_set=LearningRepository)
            repository.scope = scope
            preferences = Mock(spec_set=ReadingPreferencesRepository)
            preferences.scope = scope
            unused = []
            for port, contract, allowed in (
                (repository, LearningRepository, ('resolve_blocks', 'lookup_command', 'read_batch', 'claim')),
                (preferences, ReadingPreferencesRepository, ('read_workspace', 'read_book')),
            ):
                for name in dir(contract):
                    if not name.startswith('_') and callable(getattr(contract, name)) and name not in allowed:
                        method = getattr(port, name)
                        method.side_effect = forbidden
                        unused.append(method)
            repository.resolve_blocks.side_effect = lambda doc, ids: deepcopy((state['block'],))
            repository.lookup_command.side_effect = lambda doc, cmd: state['lookup_reply']
            repository.read_batch.side_effect = lambda doc, keys: deepcopy((state['saved_reply'],))

            def claim(*args, **kwargs):
                if failure == 'binding':
                    raise LearningContractError('learning_binding_stale')
                if failure == 'storage':
                    raise LearningStorageError(PRIVATE)
                if failure == 'unknown':
                    raise LearningCommitUnknown(PRIVATE)
                # No lease/coalescing/retry policy, no callback, no mutation.
                return deepcopy(state['decision'])

            repository.claim.side_effect = claim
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
            service = LearningService(repository, preference_service, translation, hints,
                lease_ms=LEASE, max_workers=2, clock=clock, worker_factory=factory)
            assert service.worker is worker
            factory.assert_called_once_with(service.context, clock=clock, lease_ms=LEASE, max_workers=2)
            assert clock.call_count == lease_read.call_count == 0
            events = Mock()
            for name, port in [('repository', repository), ('preferences', preferences), ('profiles', profiles),
                               ('clock', clock), ('lease', lease_read)]:
                events.attach_mock(port, name)
            app = FastAPI()
            app.include_router(router)
            app.dependency_overrides[get_learning_runtime] = lambda: SimpleNamespace(service=service)

            def cleanup():
                app.dependency_overrides.clear()
                assert state == before, 'existing-operation request mutated protected memory'
                assert all(name == 'lease_ms' for name in accesses)
                assert len(accesses) == lease_read.call_count == clock.call_count == repository.claim.call_count
                factory.assert_called_once_with(service.context, clock=clock, lease_ms=LEASE, max_workers=2)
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
            return SimpleNamespace(client=client, service=service, repository=repository, events=events,
                                   scope=scope, state=state, component=component, intent=intent, key=key,
                                   command=command, resource=resource, clock=clock, lease_read=lease_read)
        yield create


def payload(case):
    return {'doc_name': DOC, 'content_block_id': BLOCK, 'component': case.component, 'command_id': COMMAND,
            'expected_source_token': digest(['learning-api-source-v1', source_fields()]),
            'expected_workspace_revision': 4, 'expected_book_revision': 7, 'intent': case.intent}


def post(case):
    assert COMMAND != OP == case.state['operation'].operation_id
    assert case.state['lookup_reply'] is None
    view = case.state['saved_reply'].view
    assert view.saved is None and view.operation_id == OP
    assert view.state == view.operation_state == case.state['operation'].state
    assert case.state['block'].effective_text == TEXT and TEXT.strip()
    assert case.resource.to_dict() == expected_resource() and len(case.resource.sentences) == 2
    assert case.state['decision'].next_entry is None
    body = payload(case)
    assert body['expected_source_token'] == digest(['learning-api-source-v1', asdict(case.state['block'].source)])
    return case.client.post(ENDPOINT, json=body)


def assert_calls(case):
    assert case.events.mock_calls == [
        call.repository.resolve_blocks(DOC, (BLOCK,)),
        call.preferences.read_workspace(), call.preferences.read_book(DOC), call.profiles(case.scope, DOC),
        call.preferences.read_workspace(), call.preferences.read_book(DOC),
        call.repository.resolve_blocks(DOC, (BLOCK,)), call.repository.lookup_command(DOC, COMMAND),
        call.repository.read_batch(DOC, (case.key,)), call.clock(), call.lease(),
        call.repository.claim(DOC, case.command, sentences=case.resource, plan=None, now_ms=NOW,
            lease_until_ms=NOW+LEASE, validate_binding=case.service.context.validate_binding)]
    actual_key, = case.repository.read_batch.call_args.args[1]
    assert actual_key.component == case.component and asdict(actual_key) == expected_key(case.component)
    args, kwargs = case.repository.claim.call_args
    assert asdict(args[1]) == expected_command(case.component, case.intent)
    assert kwargs['sentences'].to_dict() == expected_resource()
    assert kwargs['validate_binding'].__self__ is case.service.context
    assert kwargs['validate_binding'].__func__ is LearningContext.validate_binding
    assert case.clock.call_count == case.lease_read.call_count == case.repository.claim.call_count == 1


def assert_response(response, outcome, *, operation=OP):
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {'doc_name': DOC, 'command_id': COMMAND, 'outcome': outcome,
        'operation': {'doc_name': DOC, 'operation_id': operation} if operation is not None else None,
        'replay': False, 'reason': None, 'result_revision': None}
    assert PRIVATE not in response.text


def assert_error(response, status, kind, code):
    assert response.status_code == status
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {'detail': {'kind': kind, 'code': code}}
    assert PRIVATE not in response.text


def test_claimed_translation_returns_original_operation(existing_api):
    case = existing_api(operation_state='claimed', outcome='coalesced')
    assert_response(post(case), 'coalesced')
    assert_calls(case)


def test_running_translation_does_not_dispatch_again(existing_api):
    case = existing_api(operation_state='running', outcome='coalesced')
    assert_response(post(case), 'coalesced')
    assert_calls(case)


def test_partial_hints_preserve_operation_and_proficiency(existing_api):
    case = existing_api(operation_state='partial', outcome='coalesced', component='hints')
    assert_response(post(case), 'coalesced')
    assert_calls(case)


def test_unknown_operation_returns_reconcile_without_reconciling(existing_api):
    case = existing_api(operation_state='unknown', outcome='reconcile')
    assert_response(post(case), 'reconcile')
    assert_calls(case)


def test_failed_operation_requires_explicit_retry(existing_api):
    case = existing_api(operation_state='failed', outcome='retry_required')
    assert_response(post(case), 'retry_required')
    assert_calls(case)


def test_stale_hints_operation_with_current_binding_reaches_claim(existing_api):
    case = existing_api(operation_state='stale', outcome='retry_required', component='hints')
    view = case.state['saved_reply'].view
    assert view.state == view.operation_state == 'stale'
    assert asdict(case.state['block'].source) == source_fields()
    assert asdict(case.command) == expected_command('hints')
    assert case.state['workspace'].revision == 4 and case.state['book'].revision == 7
    assert_response(post(case), 'retry_required')
    assert_calls(case)


def test_regenerate_running_changes_only_intent(existing_api):
    case = existing_api(operation_state='running', outcome='coalesced', intent='regenerate')
    assert asdict(case.command) == {**expected_command('translation'), 'intent': 'regenerate'}
    # The operation remains the same prepared running operation used in case2;
    # intent belongs to the new command, not the original operation identity.
    assert case.state['operation'].operation_id == OP
    assert case.state['operation'].state == 'running'
    assert asdict(case.state['operation'].binding) == expected_command('translation')['binding']
    assert payload(case) == {
        'doc_name': DOC, 'content_block_id': BLOCK, 'component': 'translation', 'command_id': COMMAND,
        'expected_source_token': digest(['learning-api-source-v1', source_fields()]),
        'expected_workspace_revision': 4, 'expected_book_revision': 7, 'intent': 'regenerate'}
    assert_response(post(case), 'coalesced')
    assert_calls(case)


def test_claim_binding_stale_is_conflict_without_retry(existing_api):
    case = existing_api(operation_state='running', outcome='coalesced', failure='binding')
    assert_error(post(case), 409, 'conflict', 'learning_source_changed')
    assert_calls(case)


def test_claim_storage_failure_is_private_without_retry(existing_api):
    case = existing_api(operation_state='running', outcome='coalesced', failure='storage')
    assert_error(post(case), 503, 'unavailable', 'learning_storage_unavailable')
    assert_calls(case)


def test_claim_unknown_returns_no_handle_without_dispatch(existing_api):
    case = existing_api(operation_state='running', outcome='coalesced', failure='unknown')
    assert_response(post(case), 'unknown', operation=None)
    assert_calls(case)
