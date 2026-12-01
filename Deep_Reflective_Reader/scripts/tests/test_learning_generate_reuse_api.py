"""Saved-result reuse through formal request logic; claim decisions are prepared replies."""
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
    CommandReceipt, GenerationBinding, GenerationCommand, ReadView, RequestDecision,
)
from section_tasks.learning_sentence_segmenter import SEGMENTATION_VERSION
from shared.learning_results import (
    AlignedTranslation, GenerationProvenance, LearningHints, LearningProficiencyRef,
    LearningResultContext, TranslatedSentence, VocabularyHint,
)
from shared.learning_source import LearningSourceBinding, SentenceResource, SourceSpan


DOC, OTHER, BLOCK, COMMAND = 'book.txt', 'other-book.txt', 'block-1', 'new-command'
TEXT, PRIVATE = 'Hi. Go!', 'private saved reuse storage diagnostic'
NOW, LEASE = 946684800000, 4321
ENDPOINT = '/documents/reading-interactions/learning/generate'
VERSIONS = {'translation': ('learning-translation-2', 'learning-translation-prompt-2'),
            'hints': ('learning-hints-6', 'learning-hints-prompt-4')}
REVISIONS = {'translation': 42, 'hints': 43}


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':')).encode('utf-8')).hexdigest()


def source_fields():
    return {'namespace': 'generate-reuse-api-test', 'scope_kind': 'workspace',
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


def expected_command(component):
    return {'command_id': COMMAND, 'binding': {'key': expected_key(component),
             'workspace_revision': 4, 'book_revision': 7, 'active_mode': 'language_learning'},
            'intent': 'get_or_generate', 'retry_operation_id': None,
            'acknowledge_possible_duplicate_cost': False}


@pytest.fixture
def reuse_api():
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(*, component='translation', state_name='ready', failure=None):
            scope = WorkspaceScope('generate-reuse-api-test')
            source = LearningSourceBinding(**source_fields())
            resource = SentenceResource.from_spans(source=source, effective_text=TEXT,
                segmentation_version=SEGMENTATION_VERSION, segmentation_language='en',
                spans=(SourceSpan(0, 3), SourceSpan(4, 7)))
            assert resource.to_dict() == expected_resource()
            proficiency = LearningProficiencyRef('cefr_reading', '1', 'B1')
            if component == 'translation':
                key = TranslationKey(resource.reference, 'en', 'zh', *VERSIONS[component])
            else:
                key = HintsKey(resource.reference, 'en', 'zh', *VERSIONS[component], proficiency)
            assert key.component == component and asdict(key) == expected_key(component)
            result_context = LearningResultContext(key.resource, 'en', 'zh', VERSIONS[component][0],
                REVISIONS[component], GenerationProvenance('fixture-provider', 'fixed-model', VERSIONS[component][1]))
            sentence_ids = [row['sentence_id'] for row in expected_resource()['sentences']]
            if component == 'translation':
                result = AlignedTranslation(result_context, (
                    TranslatedSentence(sentence_ids[0], '你好。'), TranslatedSentence(sentence_ids[1], '走吧！')))
                result.validate_against(resource)
            else:
                result = LearningHints(result_context, proficiency, (
                    VocabularyHint(sentence_ids[0], SourceSpan(0, 2), 'Hi', 'en', 'word', '嗨', 'hi', 'interjection'),))
                result.validate_against(resource, TEXT)
            # Fixture shape validation is not repository cache-integrity acceptance.
            view = ReadView(state_name, result if state_name == 'ready' else None, None, None)
            saved = SavedLearning(key, view, resource)
            command = GenerationCommand(COMMAND, GenerationBinding(key, 4, 7))
            assert asdict(command) == expected_command(component)
            receipt = CommandReceipt(command, 'reuse', None, REVISIONS[component])
            decision = RequestDecision('reuse', REVISIONS[component], None, receipt, replay=False)
            book = BookPreferences(scope, DOC, 7, BookSettings('language_learning', None,
                (LanguageLearningSettings('en', 'cefr_reading', '1', 'B1'),)))
            state = {'block': LearningBlock(source, TEXT), 'workspace': WorkspacePreferences(scope, 4, 'zh'),
                     'book': book, 'profile': {'document_language_code': 'en'}, 'valid_result': result,
                     'saved_reply': saved, 'decision': decision, 'lookup_replies': (None, receipt),
                     'other': {'document_id': OTHER, 'text': 'Protected other text.', 'revision': 13,
                               'profile': {'document_language_code': 'ja'}, 'artifact': 'unchanged'}}
            before = deepcopy(state)

            def forbidden(*args, **kwargs):
                pytest.fail('saved reuse attempted generation or an unauthorized port')

            accesses = []
            lease_read = Mock(return_value=LEASE)

            class LeaseOnlyWorker:
                def __getattribute__(self, name):
                    accesses.append(name)
                    if name == 'lease_ms':
                        return lease_read()
                    pytest.fail('saved reuse accessed forbidden worker attribute: ' + name)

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
            # Always miss first: no old-receipt replay. The second reply is a
            # prepared receipt/error, not a fake transaction or dedup policy.
            repository.lookup_command.side_effect = [None, LearningStorageError(PRIVATE) if failure == 'receipt'
                                                   else deepcopy(state['lookup_replies'][1])]

            def read_batch(document_id, keys):
                if failure == 'read_batch':
                    raise LearningStorageError(PRIVATE)
                return deepcopy((state['saved_reply'],))

            def claim(*args, **kwargs):
                if failure == 'claim':
                    raise LearningStorageError(PRIVATE)
                if failure == 'claim_unknown':
                    raise LearningCommitUnknown(PRIVATE)
                # No CAS/reuse policy or callback execution in this memory port.
                return deepcopy(state['decision'])

            repository.read_batch.side_effect = read_batch
            repository.claim.side_effect = claim
            preferences.read_workspace.side_effect = lambda: deepcopy(state['workspace'])
            preferences.read_book.side_effect = lambda doc: deepcopy(state['book'])
            profiles = Mock(side_effect=lambda scope, doc: SimpleNamespace(**deepcopy(state['profile'])))
            preference_service = ReadingPreferencesService(preferences, ExistingProfileLanguageReader(profiles))
            translation, hints = SimpleNamespace(key_for=translation_key_for), SimpleNamespace(key_for=hints_key_for)
            for port in (translation, hints):
                for name in ('prepare', 'generate', 'generate_batch', 'assemble', 'schedule', 'submit', 'dispatch'):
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
                assert state == before, 'saved reuse changed protected memory data'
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
                                   scope=scope, state=state, component=component, key=key, command=command,
                                   resource=resource, clock=clock, lease_read=lease_read)
        yield create


def post(case):
    assert case.state['lookup_replies'][0] is None
    assert case.state['saved_reply'].view.operation_state is None
    assert case.state['saved_reply'].view.operation_id is None
    return case.client.post(ENDPOINT, json={
        'doc_name': DOC, 'content_block_id': BLOCK, 'component': case.component, 'command_id': COMMAND,
        'expected_source_token': digest(['learning-api-source-v1', source_fields()]),
        'expected_workspace_revision': 4, 'expected_book_revision': 7, 'intent': 'get_or_generate'})


def assert_calls(case, *, claimed=False, receipt=False):
    expected = [call.repository.resolve_blocks(DOC, (BLOCK,)),
                call.preferences.read_workspace(), call.preferences.read_book(DOC), call.profiles(case.scope, DOC),
                call.preferences.read_workspace(), call.preferences.read_book(DOC),
                call.repository.resolve_blocks(DOC, (BLOCK,)), call.repository.lookup_command(DOC, COMMAND),
                call.repository.read_batch(DOC, (case.key,))]
    if claimed:
        expected += [call.clock(), call.lease(), call.repository.claim(DOC, case.command,
            sentences=case.resource, plan=None, now_ms=NOW, lease_until_ms=NOW+LEASE,
            validate_binding=case.service.context.validate_binding)]
    if receipt:
        expected.append(call.repository.lookup_command(DOC, COMMAND))
    assert case.events.mock_calls == expected
    actual_key, = case.repository.read_batch.call_args.args[1]
    assert actual_key.component == case.component and asdict(actual_key) == expected_key(case.component)
    assert case.clock.call_count == case.lease_read.call_count == int(claimed)
    if claimed:
        args, kwargs = case.repository.claim.call_args
        assert asdict(args[1]) == expected_command(case.component)
        assert kwargs['sentences'].to_dict() == expected_resource()
        validator = kwargs['validate_binding']
        assert validator.__self__ is case.service.context
        assert validator.__func__ is LearningContext.validate_binding
        # This proves transmission only; the memory claim does not call validator.


def assert_response(response, *, outcome='reuse', revision=None):
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {'doc_name': DOC, 'command_id': COMMAND, 'outcome': outcome,
                               'operation': None, 'replay': False, 'reason': None, 'result_revision': revision}
    assert PRIVATE not in response.text


def assert_error(response, *, unknown=False):
    assert response.status_code == 503
    assert response.headers['cache-control'] == 'no-store'
    detail = {'kind': 'unknown', 'code': 'learning_commit_unknown', 'recovery': 'lookup_command'} if unknown else {
        'kind': 'unavailable', 'code': 'learning_storage_unavailable'}
    assert response.json() == {'detail': detail}
    assert PRIVATE not in response.text


def test_translation_saved_result_reuse(reuse_api):
    case = reuse_api()
    assert_response(post(case), revision=42)
    assert_calls(case, claimed=True, receipt=True)


def test_hints_saved_result_reuse_with_proficiency(reuse_api):
    case = reuse_api(component='hints')
    assert_response(post(case), revision=43)
    assert_calls(case, claimed=True, receipt=True)


def test_read_error_stops_before_clock_and_claim(reuse_api):
    case = reuse_api(state_name='read_error')
    assert_error(post(case), unknown=True)
    assert_calls(case)


def test_unsupported_stops_before_clock_and_claim(reuse_api):
    case = reuse_api(state_name='unsupported')
    assert_error(post(case), unknown=True)
    assert_calls(case)


def test_unavailable_stops_before_clock_and_claim(reuse_api):
    case = reuse_api(state_name='unavailable')
    assert_error(post(case), unknown=True)
    assert_calls(case)


def test_stale_source_without_stale_operation_stops_before_claim(reuse_api):
    case = reuse_api(state_name='stale')
    assert case.state['saved_reply'].view.operation_state is None
    assert_error(post(case), unknown=True)
    assert_calls(case)


def test_read_batch_storage_failure_is_not_retried(reuse_api):
    case = reuse_api(failure='read_batch')
    assert_error(post(case))
    assert_calls(case)


def test_claim_storage_failure_has_no_receipt_lookup(reuse_api):
    case = reuse_api(failure='claim')
    assert_error(post(case))
    assert_calls(case, claimed=True)


def test_claim_unknown_returns_submission_without_retry(reuse_api):
    case = reuse_api(failure='claim_unknown')
    assert_response(post(case), outcome='unknown')
    assert_calls(case, claimed=True)


def test_receipt_read_failure_after_reuse_claim_is_not_success(reuse_api):
    case = reuse_api(failure='receipt')
    assert_error(post(case))
    assert_calls(case, claimed=True, receipt=True)
