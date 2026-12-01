"""Quiz API uses real parsing/cache/publication with only memory external ports."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import app.section_task_coordinator as coordinator_module
from app.section_task_coordinator import SectionTaskCoordinator
from document_structure.generated_artifact_source import require_generation_source
from document_structure.structured_document import StructuredDocument
from language.language_code import LanguageCode
from profile.document_profile import DocumentProfile
from section_tasks.chapter_quiz_service import ChapterQuizService
from section_tasks.chapter_quiz_task_prompt_builder import ChapterQuizTaskPromptBuilder
from section_tasks.section_quiz_task_prompt_builder import SectionQuizTaskPromptBuilder
from section_tasks.section_task_context_builder import SectionTaskContextBuilder
from section_tasks.section_task_prompt_builder_factory import SectionTaskPromptBuilderFactory
from section_tasks.section_task_prompt_common import SectionTaskPromptCommon
from section_tasks.topic_guidance_registry import TopicGuidanceRegistry
from section_tasks.quiz_interaction_llm_generator import QuizInteractionLLMGenerator
from section_tasks.quiz_interaction_service import QuizInteractionService
from section_tasks.quiz_interaction_orchestrator import QuizInteractionOrchestrator
from section_tasks.reading_interaction_artifact_store import DocumentReadingInteractionArtifactStore
from shared.task_artifacts import TaskArtifacts
from quiz_routes import get_quiz_coordinator, router

DOC, OTHER, CHAPTER, SECTION = 'quiz.txt', 'other.txt', 'chapter-1', 'section-1'
BODY = ('Mira planted an oak beside the river. She watered it every morning and protected its roots '
        'with fallen leaves. During the summer, her neighbors carried water from the well to help '
        'the young tree survive. In autumn, birds rested on its branches while children watched '
        'from the path. Mira explained that patient daily care mattered more than one large effort. '
        'The following spring, new leaves appeared, and the neighbors celebrated the healthy tree '
        'by placing a wooden bench nearby.')
OTHER_BODY = 'The distant town repaired its bridge before the winter storms arrived.'
RAW = BODY+'\n\n'+OTHER_BODY
KEY, OTHER_KEY = 'quiz::quiz.txt::chapter::chapter-1', 'quiz::quiz.txt::chapter::chapter-2'
BASE = '/documents/reading-interactions/quiz/'
TARGET = {'doc_name': DOC, 'target_type': 'chapter', 'chapter_id': CHAPTER, 'source_structure_version': 1}
TARGET_REPLY = {'doc_name': DOC, 'document_id': DOC, 'document_title': 'River Stories',
    'target_type': 'chapter', 'target_id': CHAPTER, 'chapter_id': CHAPTER, 'section_id': None,
    'task_unit_id': None, 'content_block_id': None, 'title': 'The Oak'}
OLD = {'items': [{'type': 'short_answer', 'question': 'What did Mira plant?', 'answer': 'An oak.'}]}
NEW = {'items': [
    {'type': 'short_answer', 'question': 'Why did the neighbors carry water?',
     'answer': 'To help the young tree survive.', 'explanation': 'They helped during the summer.'},
    {'type': 'multiple_choice', 'question': 'Where did Mira plant the oak?',
     'choices': ['Beside the river', 'Inside a house'], 'answer': 'Beside the river',
     'explanation': 'The story names the river.'},
    {'type': 'true_false', 'question': 'Mira valued patient daily care.', 'answer': True,
     'explanation': 'She said it mattered more than one large effort.'}]}
OLD_PUBLIC = {'max_items': 10, 'items': [{'item_id': 'q1', 'item_type': 'short_answer',
    'prompt': 'What did Mira plant?', 'options': None, 'answer': 'An oak.', 'explanation': None}]}
NEW_PUBLIC = {'max_items': 10, 'items': [
    {'item_id': 'q1', 'item_type': 'short_answer', 'prompt': 'Why did the neighbors carry water?',
     'options': None, 'answer': 'To help the young tree survive.', 'explanation': 'They helped during the summer.'},
    {'item_id': 'q2', 'item_type': 'multiple_choice', 'prompt': 'Where did Mira plant the oak?',
     'options': ['Beside the river', 'Inside a house'], 'answer': 'Beside the river',
     'explanation': 'The story names the river.'},
    {'item_id': 'q3', 'item_type': 'true_false', 'prompt': 'Mira valued patient daily care.',
     'options': None, 'answer': True, 'explanation': 'She said it mattered more than one large effort.'}]}
LEGACY = [
    {'question_id': 'oak', 'question_text': 'What did Mira plant?', 'answer_text': 'An oak.'},
    {'question_id': 'place', 'question_text': 'Where was the tree?', 'answer_text': 'Beside the river.'},
    {'question_id': 'help', 'question_text': 'Who helped water it?', 'answer_text': 'Her neighbors.'},
    {'question_id': 'care', 'question_text': 'What mattered to Mira?', 'answer_text': 'Patient daily care.'}]
LEGACY_NEW = [{**item, 'question_text': 'Recall: '+item['question_text']} for item in LEGACY]


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def policy():
    return {'schema': 'interaction_policy_v1', 'interaction_type': 'quiz',
        'prompt': 'quiz_interaction_prompt_v3', 'language_policy': 'profile-first-language-v1',
        'language': 'en', 'guard': 'quantity-v1', 'source_policy': 'source-mapped-cjk-v1',
        'source_sha256': sha256(BODY.encode()).hexdigest(),
        'target': [DOC, 'chapter', CHAPTER, CHAPTER, None, None, None],
        'document_incarnation': 'document-1', 'artifact_generation_epoch': 'artifact-1',
        'source_structure_version': 1}


def stored_quiz():
    return {'artifact_id': KEY, 'artifact_type': 'quiz', 'status': 'completed',
        'target': {'target_level': 'chapter', 'target_id': CHAPTER, 'document_id': DOC,
            'chapter_id': CHAPTER, 'section_id': None, 'task_unit_id': None, 'content_block_id': None},
        'payload': deepcopy(OLD), 'reason': None, 'source_structure_version': 1, 'source_hash': None,
        'metadata': {'interaction_policy': policy(), 'output_schema_version': 'quiz_interaction_v1',
            'prompt_instruction_version': 'quiz_interaction_prompt_v3', 'max_items': 10,
            'valid_types': ['multiple_choice', 'short_answer', 'true_false'],
            'context': {'doc_name': DOC}, 'artifact_id': KEY}}


def document_data(existing):
    chapters = []
    for i, (title, body) in enumerate((('The Oak', BODY), ('The Bridge', OTHER_BODY)), 1):
        chapters.append({'chapter_id': f'chapter-{i}', 'title': title, 'level': 1, 'sections': [
            {'section_id': f'section-{i}', 'section_index': i-1, 'title': title, 'level': 2,
             'content': body, 'char_start': 0, 'char_end': len(body), 'parent_chapter_id': f'chapter-{i}',
             'task_artifacts': {'summary': {'content': 'Protected section summary'}, 'quiz': None},
             'task_units': [{'unit_id': f'unit-{i}', 'title': title, 'container_title': title, 'content': body,
                'source_section_ids': [f'section-{i}'], 'parent_section_id': f'section-{i}',
                'is_fallback_generated': False}]}]})
    quizzes = {OTHER_KEY: {'protected': 'other quiz', 'revision': 19}}
    if existing:
        quizzes[KEY] = stored_quiz()
    return {'document_id': DOC, 'title': 'River Stories', 'language': 'en', 'raw_text': RAW,
        'chapters': chapters, 'parse_provenance': {'storage_structure_version': 1,
            'interaction_epoch': 'document-1', 'artifact_generation_epoch': 'artifact-1'},
        'document_task_artifacts': {'chapter_artifacts': {'chapter_id::chapter-1': {
            'summary': {'content': 'Protected chapter summary'}, 'quiz': None}}, 'metadata': {
            'reading_interaction_artifacts': {'quiz': quizzes, 'analysis': {'keep-analysis': {'protected': True}}},
            'public_summary': {'protected-summary': {'body': 'Keep this summary'}},
            'note': {'protected-note': {'text': 'Keep this note', 'revision': 3}},
            'unrelated': {'nested': [1, 2]},
            'task_layout': {'source_hash': sha256(RAW.encode()).hexdigest(),
                'task_unit_split_mode': 'progressive', 'semantic_top_k_candidates': None,
                'resolver_version': 'task_unit_resolver_v3_section_scoped', 'reading_revision': 0}}}}


def protected(state, mode):
    result = deepcopy(state)
    doc = result['document']
    if mode == 'modern':
        doc.document_task_artifacts.metadata['reading_interaction_artifacts']['quiz'].pop(KEY, None)
    elif mode == 'section':
        section = doc.chapters[0].sections[0]
        result['document'] = replace(doc, chapters=[replace(doc.chapters[0], sections=[
            replace(section, task_artifacts=replace(section.task_artifacts, quiz=None))]), *doc.chapters[1:]])
    else:
        artifacts = doc.document_task_artifacts
        chapters = dict(artifacts.chapter_artifacts)
        chapters['chapter_id::chapter-1'] = replace(chapters['chapter_id::chapter-1'], quiz=None)
        result['document'] = replace(doc, document_task_artifacts=replace(artifacts, chapter_artifacts=chapters))
    return result


class MemoryRepository:
    def __init__(self, existing):
        self.state = {'document': StructuredDocument.from_dict(document_data(existing)),
            'other': {'doc_name': OTHER, 'body': 'Keep other book', 'artifacts': {'quiz': 'Keep'}},
            'preferences': {'workspace': 'zh', 'books': {DOC: 'normal', OTHER: 'learning'}}}
        self.calls = []
        self.attempts = self.commits = 0
        self.fail_commit = False

    def resolve_document_name(self, name):
        pytest.fail('memory profile must not discover filesystem identities')

    def load_document(self, name):
        assert name == DOC
        self.calls.append(('load', name))
        return deepcopy(self.state['document'])

    def mutate_document_artifacts(self, name, callback):
        assert name == DOC
        assert callback.__module__ == 'section_tasks.reading_interaction_artifact_store'
        assert callback.__qualname__ == 'DocumentReadingInteractionArtifactStore._save_common_artifact.<locals>.mutation'
        self.calls.append(('mutation', name))
        self.attempts += 1
        candidate = deepcopy(self.state['document'])
        artifacts, result = callback(candidate)
        if self.fail_commit:
            raise RuntimeError('memory precommit failure')
        self.state['document'] = replace(candidate, document_task_artifacts=deepcopy(artifacts))
        self.commits += 1
        return deepcopy(result)

    def update_section_quiz_artifact(self, *, doc_name, section_id, quiz):
        assert (doc_name, section_id) == (DOC, SECTION)
        self.calls.append(('section_save', doc_name, section_id))
        self.attempts += 1
        document = deepcopy(self.state['document'])
        require_generation_source(document, quiz, 'section', section_id)
        section = document.chapters[0].sections[0]
        section = replace(section, task_artifacts=replace(section.task_artifacts or TaskArtifacts(), quiz=quiz))
        self.state['document'] = replace(document, chapters=[replace(document.chapters[0], sections=[section]), *document.chapters[1:]])
        self.commits += 1

    def update_chapter_quiz_artifact(self, *, doc_name, chapter_key, quiz):
        assert (doc_name, chapter_key) == (DOC, 'chapter_id::chapter-1')
        self.calls.append(('chapter_save', doc_name, chapter_key))
        self.attempts += 1
        document = deepcopy(self.state['document'])
        require_generation_source(document, quiz, 'chapter', CHAPTER)
        artifacts = document.document_task_artifacts
        chapters = dict(artifacts.chapter_artifacts)
        chapters[chapter_key] = replace(chapters.get(chapter_key) or TaskArtifacts(), quiz=quiz)
        self.state['document'] = replace(document, document_task_artifacts=replace(artifacts, chapter_artifacts=chapters))
        self.commits += 1

    def __getattr__(self, name):
        pytest.fail('unauthorized quiz storage port: '+name)


@pytest.fixture
def quiz_api(monkeypatch):
    # Observe only imports added by this case, not other guards during collection.
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(*, existing=True, mode='modern', raw=None, failure=None):
            repository = MemoryRepository(existing)
            expected_state = deepcopy(repository.state)
            profile = DocumentProfile('literature', 'A book about patient care.', LanguageCode.EN)
            profile_before = deepcopy(profile)
            accesses = []

            class Unused:
                def __getattr__(self, name):
                    accesses.append(name)
                    pytest.fail('quiz attempted preparation/other generation: '+name)

            unused = Unused()
            config = SimpleNamespace(doc_name=DOC)
            config_factory = Mock(return_value=config)
            monkeypatch.setattr(coordinator_module, 'FaissStorageConfig', config_factory)
            profiles = SimpleNamespace(exists=Mock(return_value=True), load=Mock(side_effect=lambda config: deepcopy(profile)))
            prompts = []

            def complete(prompt):
                prompts.append(prompt)
                assert BODY in prompt and OTHER_BODY not in prompt
                if failure == 'provider':
                    raise RuntimeError('fixed provider failure')
                if failure == 'stale':
                    for state in (repository.state, expected_state):
                        doc = state['document']
                        state['document'] = replace(doc, parse_provenance={**doc.parse_provenance,
                                                                          'artifact_generation_epoch': 'artifact-2'})
                return raw if raw is not None else json.dumps(NEW if mode == 'modern' else LEGACY)

            provider = SimpleNamespace(complete_text=Mock(side_effect=complete))
            repository.fail_commit = failure == 'storage'
            modern = QuizInteractionOrchestrator(service=QuizInteractionService(QuizInteractionLLMGenerator(provider)),
                                                 artifact_store=DocumentReadingInteractionArtifactStore(repository))
            common = SectionTaskPromptCommon(TopicGuidanceRegistry(semantic_match_enabled=False))
            legacy = ChapterQuizService(provider, SectionTaskContextBuilder(), SectionTaskPromptBuilderFactory(
                None, SectionQuizTaskPromptBuilder(common), ChapterQuizTaskPromptBuilder(common)), unused)
            def new_coordinator():
                return SectionTaskCoordinator(unused, repository, profiles, unused, legacy, unused, unused,
                                               quiz_interaction_orchestrator=modern)
            coordinator = new_coordinator()
            app = FastAPI()
            app.include_router(router)
            app.dependency_overrides[get_quiz_coordinator] = lambda: coordinator

            def cleanup():
                app.dependency_overrides.clear()
                assert protected(repository.state, mode) == protected(expected_state, mode)
                assert profile == profile_before and not accesses
                assert config_factory.call_args_list == [call(namespace=DOC,
                    identity_resolver=repository.resolve_document_name)] * profiles.exists.call_count
                assert profiles.load.call_args_list == [call(config)] * profiles.exists.call_count
                forbidden = ('main', 'llm', 'llama_index', 'openai', 'faiss', 'embeddings', 'psycopg',
                    'psycopg2', 'config.container', 'learning.worker', 'document_preparation',
                    'document_structure.structured_document_store',
                    'document_structure.structured_document_artifact_repository',
                    'section_tasks.analysis_interaction_llm_generator', 'section_tasks.critical_thinking_llm_generator')
                assert not [n for n in (sys.modules.keys() - modules_before) if any(n == p or n.startswith(p+'.') for p in forbidden)]

            stack.callback(cleanup)
            client = stack.enter_context(TestClient(app))
            def rebuild():
                app.dependency_overrides[get_quiz_coordinator] = new_coordinator
            return SimpleNamespace(client=client, repository=repository, provider=provider, profiles=profiles,
                before=deepcopy(repository.state), expected_state=expected_state, mode=mode, prompts=prompts, rebuild=rebuild)
        yield create


def post(case, action):
    reply = case.client.post(BASE+action, json={'target': TARGET})
    assert 'cache-control' not in reply.headers
    assert reply.headers['content-type'] == 'application/json'
    return reply


def assert_response(reply, *, status='completed', payload=None, reason=None):
    assert reply.status_code == (502 if status == 'generation_failed' else 200)
    assert reply.json() == {'envelope': {'target': TARGET_REPLY, 'interaction_type': 'quiz', 'status': status,
        'artifact_id': KEY if status == 'completed' else None, 'session_id': None,
        'generated_at': None, 'updated_at': None, 'source_structure_version': None, 'source_hash': None,
        'schema_version': None if status == 'not_generated' else 'quiz_interaction_v1',
        'prompt_instruction_version': None if status == 'not_generated' else 'quiz_interaction_prompt_v3',
        'reason': reason, 'artifact_context_metadata': None}, 'payload': payload}


def assert_counts(c, calls, *, requests, models, attempts, commits):
    assert c.provider.complete_text.call_count == models == len(c.prompts)
    assert (c.repository.attempts, c.repository.commits) == (attempts, commits)
    assert c.repository.calls == calls
    assert c.profiles.exists.call_count == c.profiles.load.call_count == requests
    if c.mode == 'modern':
        assert all('Generate at most 10 items.' in p and 'English' in p for p in c.prompts)
        assert all('multiple_choice, short_answer, true_false' in p for p in c.prompts)


def assert_saved(c, payload):
    record = c.repository.state['document'].document_task_artifacts.metadata['reading_interaction_artifacts']['quiz'][KEY]
    assert record['payload'] == payload
    assert record['target'] == {'target_level': 'chapter', 'target_id': CHAPTER, 'document_id': DOC,
        'chapter_id': CHAPTER, 'section_id': None, 'task_unit_id': None, 'content_block_id': None}
    assert record['artifact_id'] == record['metadata']['artifact_id'] == KEY
    assert record['artifact_type'] == 'quiz' and record['status'] == 'completed' and record['reason'] is None
    assert record['source_structure_version'] == 1
    assert record['metadata']['interaction_policy'] == policy()
    assert record['metadata']['prompt_instruction_version'] == 'quiz_interaction_prompt_v3'
    assert record['metadata']['context']['doc_name'] == DOC
    assert record['metadata']['max_items'] == 10


L = ('load', DOC)
M = ('mutation', DOC)


def test_missing_read_is_pure(quiz_api):
    c = quiz_api(existing=False)
    assert_response(post(c, 'read'), status='not_generated')
    assert c.repository.state == c.before
    assert_counts(c, [L, L], requests=1, models=0, attempts=0, commits=0)


def test_valid_read_and_generate_reuse(quiz_api):
    c = quiz_api()
    for action in ('read', 'generate'):
        assert_response(post(c, action), payload=OLD_PUBLIC)
    assert_saved(c, OLD)
    assert c.repository.state == c.before
    assert_counts(c, [L, L, L, L], requests=2, models=0, attempts=0, commits=0)


def test_generate_save_and_new_coordinator_read(quiz_api):
    c = quiz_api(existing=False)
    assert_response(post(c, 'generate'), payload=NEW_PUBLIC)
    assert_saved(c, NEW)
    c.rebuild()
    assert_response(post(c, 'read'), payload=NEW_PUBLIC)
    assert_counts(c, [L, L, M, L, L], requests=2, models=1, attempts=1, commits=1)


def test_refresh_only_target_quiz(quiz_api):
    c = quiz_api()
    assert_response(post(c, 'refresh'), payload=NEW_PUBLIC)
    assert_saved(c, NEW)
    assert_response(post(c, 'read'), payload=NEW_PUBLIC)
    assert_counts(c, [L, M, L, L], requests=2, models=1, attempts=1, commits=1)


@pytest.mark.parametrize('raw,reason', [
    ('not JSON', 'invalid quiz JSON: Expecting value'),
    (json.dumps({'items': [{'type': 'short_answer', 'question': ' ', 'answer': 'An oak.'}]}),
     'quiz item 0 missing non-empty question'),
    (json.dumps({'items': [{'type': 17, 'question': 'Where?', 'answer': 'River'}]}),
     'quiz item 0 has invalid quiz type'),
    (json.dumps({'items': [{'type': 'true_false', 'question': 'Mira planted a tree.', 'answer': 'true'}]}),
     'quiz item 0 true_false answer must be boolean')], ids=['invalid_json', 'blank_question', 'wrong_type', 'bad_answer'])
def test_invalid_model_output_preserves_old_quiz(quiz_api, raw, reason):
    c = quiz_api(raw=raw)
    assert_response(post(c, 'refresh'), status='generation_failed', reason=reason)
    assert c.repository.state == c.before
    assert_counts(c, [L], requests=1, models=1, attempts=0, commits=0)


@pytest.mark.parametrize('failure,detail', [('provider', 'fixed provider failure'), ('storage', 'memory precommit failure')])
def test_external_failure_preserves_quiz(quiz_api, failure, detail):
    c = quiz_api(failure=failure)
    reply = post(c, 'refresh')
    assert reply.status_code == 500 and reply.json() == {'detail': detail}
    assert c.repository.state == c.before
    attempts = int(failure == 'storage')
    assert_counts(c, [L]+[M]*attempts, requests=1, models=1, attempts=attempts, commits=0)


def test_late_source_change_blocks_publication(quiz_api):
    c = quiz_api(failure='stale')
    reply = post(c, 'refresh')
    assert reply.status_code == 409 and reply.json() == {'detail': 'stale_interaction_write'}
    assert c.repository.state == c.expected_state
    assert c.repository.state['document'].document_task_artifacts == c.before['document'].document_task_artifacts
    assert_counts(c, [L, M], requests=1, models=1, attempts=1, commits=0)


def generation_source(level):
    hierarchy = [(f'chapter-{i}', title, [(f'section-{i}', title, body,
        [(f'unit-{i}', title, title, body, [(f'unit-{i}:content:0', body)])])])
        for i, (title, body) in enumerate((('The Oak', BODY), ('The Bridge', OTHER_BODY)), 1)]
    return {'version': 1, 'document_id': DOC, 'incarnation': 'document-1', 'rename_epoch': 'artifact-1',
        'structure_version': 1, 'reading_revision': 0, 'content_epochs': digest({}),
        'level': level, 'target_id': SECTION if level == 'section' else CHAPTER, 'effective_digest': digest(hierarchy)}


def legacy_post(c, level, refresh=False):
    body = {'doc_name': DOC, 'task_unit_split_mode': 'progressive', 'refresh_quiz': refresh}
    body.update({'section_id': SECTION} if level == 'section' else {'chapter_id': CHAPTER, 'chapter_title': 'Ignored title'})
    reply = c.client.post('/documents/'+level+'-quiz', json=body)
    assert 'cache-control' not in reply.headers
    return reply


@pytest.mark.parametrize('level', ['section', 'chapter'])
def test_legacy_generate_reuse_refresh(quiz_api, level):
    c = quiz_api(mode=level)
    identity = {'section_id': SECTION} if level == 'section' else {'chapter_title': 'Ignored title'}
    for index, (refresh, questions, cache) in enumerate(((False, LEGACY, False), (False, LEGACY, True), (True, LEGACY_NEW, False))):
        if refresh:
            c.provider.complete_text.side_effect = lambda prompt: c.prompts.append(prompt) or json.dumps(LEGACY_NEW)
        if index == 1:
            c.rebuild()
        reply = legacy_post(c, level, refresh)
        assert reply.status_code == 200
        assert reply.json() == {'doc_name': DOC, **identity, 'success': True, 'questions': questions,
                                'reason': None, 'cache_hit': cache}
        doc = c.repository.state['document']
        artifact = (doc.chapters[0].sections[0].task_artifacts.quiz if level == 'section'
                    else doc.document_task_artifacts.chapter_artifacts['chapter_id::chapter-1'].quiz)
        assert artifact.items == questions and artifact.language == 'en'
        assert artifact.source_hash == sha256(BODY.encode()).hexdigest()
        assert artifact.prompt_version == level+'_quiz_v1'
        assert artifact.task_unit_split_mode == 'progressive' and artifact.semantic_top_k_candidates is None
        assert artifact.metadata['generation_source'] == generation_source(level)
        assert artifact.metadata['source_section_id'] == SECTION and artifact.metadata['source_task_unit_id'] == 'unit-1'
        assert artifact.metadata['quiz_scope'] == level
        if level == 'chapter':
            assert artifact.metadata['chapter_id'] == CHAPTER and artifact.metadata['chapter_title'] == 'The Oak'
        assert datetime.fromisoformat(artifact.generated_at).tzinfo is not None
        expected = 1 if index < 2 else 2
        assert c.provider.complete_text.call_count == c.repository.attempts == c.repository.commits == expected
    save = ('section_save', DOC, SECTION) if level == 'section' else ('chapter_save', DOC, 'chapter_id::chapter-1')
    assert_counts(c, [L, save, L, L, save], requests=3, models=2, attempts=2, commits=2)
    assert all(BODY in p and OTHER_BODY not in p and 'English' in p for p in c.prompts)


@pytest.mark.parametrize('invalid,reason', [
    ([LEGACY[0], LEGACY[0], *LEGACY[2:]], 'quiz_validation_failed: duplicate question_id'),
    ([{k: v for k, v in LEGACY[0].items() if k != 'answer_text'}, *LEGACY[1:]],
     'quiz_validation_failed: answer_text must be a non-empty string')], ids=['duplicate_id', 'missing_answer'])
def test_legacy_invalid_questions_rejected(quiz_api, invalid, reason):
    c = quiz_api(mode='section', raw=json.dumps(invalid))
    reply = legacy_post(c, 'section', refresh=True)
    assert reply.status_code == 400
    assert reply.json() == {'doc_name': DOC, 'section_id': SECTION, 'success': False,
                            'questions': None, 'reason': reason, 'cache_hit': None}
    assert c.repository.state == c.before
    assert_counts(c, [L], requests=1, models=1, attempts=0, commits=0)
