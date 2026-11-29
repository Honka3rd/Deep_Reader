"""Saved-read API contracts over prepared memory DTOs, without generation/storage validation."""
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
    LearningBlock, LearningRepository, LearningStorageError, SavedLearning,
)
from language.language_proficiency_registry import ProficiencySelectionError
from learning.context import LearningContext
from learning_routes import get_learning_runtime, router
from reading_preferences.models import (
    BookPreferences, BookSettings, LanguageLearningSettings, WorkspacePreferences, WorkspaceScope,
)
from reading_preferences.profile_source import ExistingProfileLanguageReader
from reading_preferences.repository import ReadingPreferencesRepository
from reading_preferences.service import ReadingPreferencesService
from section_tasks.learning_cache import HintsKey, TranslationKey, hints_key_for, translation_key_for
from section_tasks.learning_generation_policy import ReadView
from section_tasks.learning_sentence_segmenter import SEGMENTATION_VERSION
from shared.learning_results import (
    AlignedTranslation, GenerationProvenance, LearningHints, LearningProficiencyRef,
    LearningResultContext, TranslatedSentence, VocabularyHint,
)
from shared.learning_source import LearningContractError, LearningSourceBinding, SentenceResource, SourceSpan


DOC, OTHER = 'book.txt', 'other.txt'
ENDPOINT = '/documents/reading-interactions/learning/read'
PRIVATE = 'private saved-learning storage diagnostic'
EN_B1 = {'mode_id': 'language_learning', 'version': '1', 'language_code': 'en',
         'scheme_id': 'cefr_reading', 'scheme_version': '1', 'level_id': 'B1'}
PROFICIENCY = LearningProficiencyRef('cefr_reading', '1', 'B1')
# Independently reviewed literals; no projection/segmenter generates these expectations.
BLOCKS = {
    'block-a': {'text': 'Hi. Go!', 'spans': [(0, 3), (4, 7)],
                'parts': [(0, 3, 'Hi.'), (3, 4, ' '), (4, 7, 'Go!')],
                'translations': ['嗨。', '走！'], 'translation_revision': 31, 'hints_revision': 32,
                'hint': {'start': 0, 'end': 2, 'source_form': 'Hi', 'meaning': '嗨',
                         'lemma': 'hi', 'part_of_speech': 'interjection'}},
    'block-b': {'text': 'Run. Rest.', 'spans': [(0, 4), (5, 10)],
                'parts': [(0, 4, 'Run.'), (4, 5, ' '), (5, 10, 'Rest.')],
                'translations': ['跑。', '休息。'], 'translation_revision': 41, 'hints_revision': 42,
                'hint': {'start': 0, 'end': 3, 'source_form': 'Run', 'meaning': '跑',
                         'lemma': 'run', 'part_of_speech': 'verb'}},
}
VERSIONS = {'translation': ('learning-translation-2', 'learning-translation-prompt-2'),
            'hints': ('learning-hints-6', 'learning-hints-prompt-4')}


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':')).encode('utf-8')).hexdigest()


def source_fields(block_id):
    return {'namespace': 'saved-read-api-test', 'scope_kind': 'workspace',
            'document_id': DOC, 'chapter_id': 'chapter-1', 'section_id': 'section-1',
            'task_unit_id': 'unit-1', 'content_block_id': block_id, 'structure_version': 2,
            'document_epoch': 'document-3', 'content_epoch': 'content-4',
            'effective_content_hash': sha256(BLOCKS[block_id]['text'].encode('utf-8')).hexdigest()}


def fixture_resource(block_id):
    # Construct from fixed spans, not from the segmenter under test.
    fixture = BLOCKS[block_id]
    return SentenceResource.from_spans(
        source=LearningSourceBinding(**source_fields(block_id)), effective_text=fixture['text'],
        segmentation_version=SEGMENTATION_VERSION, segmentation_language='en',
        spans=tuple(SourceSpan(*span) for span in fixture['spans']))


def expected_sentence_id(block_id, index):
    start, end = BLOCKS[block_id]['spans'][index]
    return 'sentence:' + digest(['learning-sentence-v1', source_fields(block_id),
                                SEGMENTATION_VERSION, 'en', index, {'start': start, 'end': end}])


def fixture_keys(block_id):
    reference = fixture_resource(block_id).reference
    return (TranslationKey(reference, 'en', 'zh', *VERSIONS['translation']),
            HintsKey(reference, 'en', 'zh', *VERSIONS['hints'], PROFICIENCY))


@pytest.fixture
def saved_api():
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(variant='missing'):
            scope = WorkspaceScope('saved-read-api-test')
            book = BookPreferences(scope, DOC, 7, BookSettings('language_learning', None,
                                   (LanguageLearningSettings('en', 'cefr_reading', '1', 'B1'),)))
            changed = replace(book, revision=8, settings=BookSettings('language_learning', None,
                              (LanguageLearningSettings('en', 'cefr_reading', '1', 'B2'),)))
            records = {}
            resources = {bid: fixture_resource(bid) for bid in BLOCKS}
            for bid, spec in BLOCKS.items():
                tkey, hkey = fixture_keys(bid)
                translation = AlignedTranslation(LearningResultContext(
                    tkey.resource, 'en', 'zh', VERSIONS['translation'][0], spec['translation_revision'],
                    GenerationProvenance('fixture-provider', 'fixture-model', VERSIONS['translation'][1])),
                    tuple(TranslatedSentence(expected_sentence_id(bid, i), text)
                          for i, text in enumerate(spec['translations'])))
                h = spec['hint']
                hint = VocabularyHint(expected_sentence_id(bid, 0), SourceSpan(h['start'], h['end']),
                                      h['source_form'], 'en', 'word', h['meaning'], h['lemma'], h['part_of_speech'])
                hints = LearningHints(LearningResultContext(
                    hkey.resource, 'en', 'zh', VERSIONS['hints'][0], spec['hints_revision'],
                    GenerationProvenance('fixture-provider', 'fixture-model', VERSIONS['hints'][1])),
                    PROFICIENCY, () if variant == 'empty_hints' else (hint,))
                # Explicit port replies chosen before requests; no cache-validation policy here.
                tview = ReadView('missing', None, None, None)
                hview = ReadView('missing', None, None, None)
                if variant in ('both', 'translation_only', 'failed_refresh'):
                    tview = ReadView('ready', translation, None, None)
                if variant in ('both', 'empty_hints', 'failed_refresh'):
                    hview = ReadView('ready', hints, None, None)
                if variant == 'failed_refresh':
                    tview = replace(tview, operation_state='failed', operation_id=f'refresh-{bid}-translation')
                    hview = replace(hview, operation_state='failed', operation_id=f'refresh-{bid}-hints')
                if variant == 'operation_stale':
                    tview = ReadView('stale', None, 'stale', f'stale-{bid}')
                if variant == 'source_stale':
                    tview = ReadView('stale', None, None, None)
                records[tkey] = SavedLearning(tkey, tview, resources[bid])
                records[hkey] = SavedLearning(hkey, hview, resources[bid])
            state = {'workspace': WorkspacePreferences(scope, 4, 'zh'),
                     'books': {DOC: book, OTHER: BookPreferences(scope, OTHER, 15)},
                     'next_book_snapshot': changed,
                     'profiles': {DOC: {'document_language_code': 'en'}, OTHER: {'document_language_code': 'ja'}},
                     'documents': {DOC: deepcopy(BLOCKS), OTHER: {'text': '不可變更'}},
                     'resources': resources, 'records': records}
            before = deepcopy(state)
            repository = Mock(spec_set=LearningRepository)
            repository.scope = scope
            preferences = Mock(spec_set=ReadingPreferencesRepository)
            preferences.scope = scope

            def forbidden(*args, **kwargs):
                pytest.fail('saved learning read attempted generation or an unauthorized repository call')

            unused = [getattr(repository, name) for name in (
                'read_sources', 'inspect_operation', 'read_sentences', 'read_translations',
                'save_sentences', 'claim', 'write_operation', 'lookup_operation', 'lookup_command', 'read_checkpoints')]
            unused += [getattr(preferences, name) for name in ('save_workspace', 'save_book', 'delete_book', 'rename_book')]
            for method in unused:
                method.side_effect = forbidden
            translation_port, hints_port = SimpleNamespace(key_for=translation_key_for), SimpleNamespace(key_for=hints_key_for)
            for port in (translation_port, hints_port):
                for name in ('prepare', 'generate', 'generate_batch', 'assemble', 'schedule', 'submit'):
                    method = Mock(side_effect=forbidden)
                    setattr(port, name, method)
                    unused.append(method)

            def resolve_blocks(document_id, block_ids):
                return tuple(LearningBlock(deepcopy(state['resources'][bid].source),
                                           state['documents'][document_id][bid]['text']) for bid in block_ids)

            def read_batch(document_id, keys):
                assert document_id == DOC
                if variant == 'storage_failure':
                    raise LearningStorageError(PRIVATE)
                return tuple(deepcopy(state['records'][key]) for key in keys)

            def load_profile(actual_scope, document_id):
                assert actual_scope == scope
                return SimpleNamespace(**deepcopy(state['profiles'][document_id]))

            repository.resolve_blocks.side_effect = resolve_blocks
            repository.read_batch.side_effect = read_batch
            preferences.read_workspace.side_effect = lambda: deepcopy(state['workspace'])
            if variant == 'preferences_changed':
                # Two consistent snapshots; no write and no fake conflict exception.
                preferences.read_book.side_effect = [deepcopy(book), deepcopy(book),
                                                    deepcopy(changed), deepcopy(changed)]
            else:
                preferences.read_book.side_effect = lambda doc: deepcopy(state['books'][doc])
            profiles = Mock(side_effect=load_profile)
            service = ReadingPreferencesService(preferences, ExistingProfileLanguageReader(profiles))
            context = LearningContext(repository, service, translation_port, hints_port)
            app = FastAPI()
            app.include_router(router)
            app.dependency_overrides[get_learning_runtime] = lambda: SimpleNamespace(service=context)

            def cleanup():
                app.dependency_overrides.clear()
                assert state == before, 'saved read mutated fixture state'
                for method in unused:
                    method.assert_not_called()
                forbidden_imports = ('main', 'llm', 'llama_index', 'openai', 'db', 'config', 'psycopg', 'psycopg2',
                                     'learning.worker',
                                     'section_tasks.learning_translation_service', 'section_tasks.learning_hints_service',
                                     'reading_preferences.file_repository', 'document_structure.learning_file_repository',
                                     'document_structure.structured_document_artifact_repository',
                                     'document_structure.structured_document_store')
                assert not [name for name in (sys.modules.keys() - modules_before) if any(
                    name == prefix or name.startswith(prefix + '.') for prefix in forbidden_imports)]

            stack.callback(cleanup)
            client = stack.enter_context(TestClient(app))
            return SimpleNamespace(client=client, state=state, before=before, scope=scope,
                                   repository=repository, preferences=preferences, profiles=profiles)
        yield create


def request(case, ids=('block-a',)):
    return case.client.post(ENDPOINT, json={'doc_name': DOC, 'content_block_ids': list(ids)})


def assert_port_reads(case, ids=('block-a',), *, times=1, final_snapshot=True):
    keys = tuple(key for bid in ids for key in fixture_keys(bid))
    # Equality checks key types plus complete source/resource, language, versions and proficiency.
    assert case.repository.mock_calls == [call.resolve_blocks(DOC, tuple(ids)), call.read_batch(DOC, keys)] * times
    for args in case.repository.read_batch.call_args_list:
        for actual, expected in zip(args.args[1], keys, strict=True):
            assert type(actual) is type(expected)
            assert actual == expected
    snapshots = times * (2 if final_snapshot else 1)
    assert case.preferences.mock_calls == [call.read_workspace(), call.read_book(DOC),
                                          call.read_workspace(), call.read_book(DOC)] * snapshots
    assert case.profiles.call_args_list == [call(case.scope, DOC)] * snapshots


def assert_page(response, ids=('block-a',), *, translation=False, hints=False,
                empty_hints=False, failed=False, stale=False):
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    body = response.json()
    assert set(body) == {'doc_name', 'settings', 'blocks'} and body['doc_name'] == DOC
    expected_settings = {'doc_name': DOC, 'revision': 7,
                         'workspace': {'revision': 4, 'native_language': 'zh'},
                         'active_mode': 'language_learning', 'effective_mode': 'language_learning',
                         'source_language_override': None, 'source_language': 'en', 'source_origin': 'profile',
                         'active_reasons': [], 'saved_settings': [
                             {'mode_id': 'language_learning', 'version': '1', 'supported': True, 'selection': EN_B1}]}
    assert {k: body['settings'][k] for k in expected_settings} == expected_settings
    expected_blocks = []
    for bid in ids:
        spec = BLOCKS[bid]
        sentences = []
        for start, end, text in spec['parts']:
            index = spec['spans'].index((start, end)) if (start, end) in spec['spans'] else None
            sentences.append({'start': start, 'end': end, 'text': text,
                              'sentence_id': None if index is None else expected_sentence_id(bid, index)})
        components = []
        for component, ready in (('translation', translation), ('hints', hints)):
            saved = None
            if ready:
                saved = {'component': component, 'result_revision': spec[component+'_revision'],
                         'source_language': 'en', 'explanation_language': 'zh'}
                if component == 'translation':
                    saved['rows'] = [{'sentence_id': expected_sentence_id(bid, i), 'translated_text': text}
                                     for i, text in enumerate(spec['translations'])]
                else:
                    h = spec['hint']
                    saved.update(proficiency=EN_B1, assessment=None, items=[] if empty_hints else [{
                        'sentence_id': expected_sentence_id(bid, 0), 'span': {'start': h['start'], 'end': h['end']},
                        'source_form': h['source_form'], 'language_code': 'en', 'kind': 'word',
                        'meaning': h['meaning'], 'lemma': h['lemma'], 'part_of_speech': h['part_of_speech']}])
            operation = {'doc_name': DOC, 'operation_id': f'refresh-{bid}-{component}'} if failed else None
            operation_state = 'failed' if failed else None
            state = 'ready' if ready else 'missing'
            if stale and component == 'translation':
                state, operation_state = 'stale', 'stale'
                operation = {'doc_name': DOC, 'operation_id': f'stale-{bid}'}
            components.append({'component': component, 'state': state, 'saved': saved,
                               'operation': operation, 'operation_state': operation_state})
        expected_blocks.append({'content_block_id': bid, 'source_token': digest(['learning-api-source-v1', source_fields(bid)]),
                                'source_length': len(spec['text']), 'sentences': sentences, 'components': components})
    assert body['blocks'] == expected_blocks


def assert_error(response, status, kind, code):
    assert response.status_code == status
    assert response.headers['cache-control'] == 'no-store'
    assert response.json() == {'detail': {'kind': kind, 'code': code}}
    assert PRIVATE not in response.text


def test_both_components_missing_without_generation(saved_api):
    case = saved_api()
    assert_page(request(case))
    assert_port_reads(case)


def test_saved_results_two_blocks_repeat_without_cross_wiring(saved_api):
    case = saved_api('both')
    ids = ('block-b', 'block-a')
    first, second = request(case, ids), request(case, ids)
    assert_page(first, ids, translation=True, hints=True)
    assert_page(second, ids, translation=True, hints=True)
    assert first.json() == second.json()
    assert_port_reads(case, ids, times=2)


def test_translation_ready_with_missing_hints(saved_api):
    case = saved_api('translation_only')
    assert_page(request(case), translation=True)
    assert_port_reads(case)


def test_empty_saved_hints_remain_ready(saved_api):
    case = saved_api('empty_hints')
    assert_page(request(case), hints=True, empty_hints=True)
    assert_port_reads(case)


def test_failed_refresh_preserves_saved_results_and_handles(saved_api):
    case = saved_api('failed_refresh')
    assert_page(request(case), translation=True, hints=True, failed=True)
    assert_port_reads(case)


def test_stale_operation_with_current_source_is_readable(saved_api):
    case = saved_api('operation_stale')
    assert_page(request(case), stale=True)
    assert_port_reads(case)


def test_current_source_stale_is_conflict(saved_api):
    case = saved_api('source_stale')
    assert_error(request(case), 409, 'conflict', 'learning_source_changed')
    assert_port_reads(case, final_snapshot=False)


def test_changed_preferences_are_rejected_by_context(saved_api):
    case = saved_api('preferences_changed')
    assert_error(request(case), 409, 'conflict', 'learning_settings_changed')
    assert_port_reads(case)
    assert case.before['books'][DOC].revision == 7
    assert case.before['next_book_snapshot'].revision == 8


def test_batch_storage_failure_is_not_missing_or_retried(saved_api):
    case = saved_api('storage_failure')
    assert_error(request(case), 503, 'unavailable', 'learning_read_failed')
    assert_port_reads(case, final_snapshot=False)


def test_translation_key_rejects_segmentation_language_mismatch():
    with pytest.raises(LearningContractError, match='^learning_segmentation_language_mismatch$'):
        translation_key_for(sentences=fixture_resource('block-a'), source_language='ja', explanation_language='zh')


def test_hints_key_rejects_invalid_proficiency_level():
    with pytest.raises(ProficiencySelectionError, match='^proficiency_level_invalid$') as error:
        hints_key_for(sentences=fixture_resource('block-a'), source_language='en', explanation_language='zh',
                      proficiency=LearningProficiencyRef('cefr_reading', '1', 'B999'))
    assert error.value.code == 'proficiency_level_invalid'
