"""Ordinary recovery with formal API/application/policy and memory storage only."""
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock
import sys
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from app.translation_action import TranslationAction
from translation_routes import router, get_translation_action
from document_structure.structured_document import StructuredDocument, StructuredChapter, StructuredSection
from document_structure.learning_repository_behavior import LearningRepositoryBehavior
from document_structure import learning_file_codec as codec
from document_structure.learning_source_resolver import learning_blocks
from reading_preferences.models import WorkspaceScope, WorkspacePreferences, BookPreferences
from learning.service import LearningService
from section_tasks.learning_cache import translation_key_for
from section_tasks.learning_sentence_segmenter import segment_learning_block
from section_tasks.learning_generation_policy import BatchPlan, CacheEntry, GenerationBinding, GenerationCommand, GenerationOperation, CommandReceipt
from shared.task_unit_model import TaskUnit

DOC, BLOCK, OP = 'book.txt', 'unit-1:content:0', 'translation:original'
BASE = '/documents/reading-interactions/translate/'
SELECT = dict(doc_name=DOC, content_block_id=BLOCK, source_language='en', target_language='zh')
CONTENT_HASH = sha256(b'Hello.').hexdigest()
TARGET = dict(doc_name=DOC, document_id=DOC, document_title='Book', target_type='content_block',
    target_id=BLOCK, chapter_id='chapter-1', section_id='section-1', task_unit_id='unit-1', content_block_id=BLOCK, title=None)

class Memory(LearningRepositoryBehavior):
    def __init__(self, document):
        self.document = document
        self.scope = WorkspaceScope('recovery-fixture')
        self._admission = None
        self.state = codec.empty_state(self.scope, DOC)
        self.calls = []
    @contextmanager
    def _read_context(self, document_id, **selection):
        assert document_id == DOC
        self.calls.append(('read', selection))
        yield deepcopy(self.document), deepcopy(self.state)
    @contextmanager
    def _write_context(self, document_id, **selection):
        assert document_id == DOC
        self.calls.append(('write', selection))
        state = deepcopy(self.state)
        blocks = {b.source.content_block_id:b for b in learning_blocks(self.document, self.scope, DOC, include_compatibility=True)}
        def persist(value):
            codec.validate_state(value, self.scope, DOC)
            self.state = deepcopy(value)
        yield WorkspacePreferences(self.scope), BookPreferences(self.scope, DOC), blocks, state, persist

@pytest.fixture
def api():
    modules = frozenset(sys.modules)
    text = 'Hello.'
    unit = TaskUnit(unit_id='unit-1', title='Unit', container_title=None, content=text,
        source_section_ids=['section-1'], is_fallback_generated=False, parent_section_id='section-1')
    section = StructuredSection('section-1', 0, 'Section', 2, text, 0, len(text), parent_chapter_id='chapter-1', task_units=[unit])
    doc = StructuredDocument(DOC, 'Book', None, 'en', text,
        chapters=[StructuredChapter('chapter-1', 'Chapter', 1, None, [section])],
        parse_provenance={'storage_structure_version':1, 'interaction_epoch':'epoch-1'})
    doc = StructuredDocument.from_dict(doc.to_dict())
    repo = Memory(doc)
    block, = repo.resolve_blocks(DOC, (BLOCK,))
    sentences = segment_learning_block(source=block.source, effective_text=text, source_language='en')
    key = translation_key_for(sentences=sentences, source_language='en', explanation_language='zh')
    plan = BatchPlan((tuple(s.sentence_id for s in sentences.sentences),))
    binding = GenerationBinding(key, 0, 0, 'translation')
    operation = GenerationOperation(OP, binding, 1, 0, plan, 'unknown', 10, 20, 1000,
        failure_code='provider_outcome_unknown', outcome_uncertain=True)
    repo.state['entries'][key.cache_id] = CacheEntry(key, 3, 1, operation=operation)
    repo.state['operations'][OP] = operation
    repo.state['sentences'][sentences.reference.resource_id] = sentences
    repo.state['receipts'][OP] = CommandReceipt(GenerationCommand(OP, binding), 'claimed', OP, None)
    codec.validate_state(repo.state, repo.scope, DOC)
    docs = Mock(spec_set=['load_document'])
    docs.load_document.side_effect = lambda name: deepcopy(repo.document) if name == DOC else (_ for _ in ()).throw(FileNotFoundError())
    profiles = Mock(spec_set=['load'])
    profiles.load.return_value = SimpleNamespace(document_language='en')
    preferences = Mock(spec_set=['scope']); preferences.scope = repo.scope
    translator = Mock(spec_set=['key_for', 'prepare'])
    translator.key_for.side_effect = translation_key_for
    translator.prepare.return_value = SimpleNamespace(plan=plan, key=key)
    # No executor/thread/provider: start only records handoff, completion is immediate.
    worker = Mock(spec_set=['reserve', 'release', 'start', 'completion', 'lease_ms'])
    worker.lease_ms = 1000
    completion = Mock(spec_set=['subscribe', 'unsubscribe']); worker.completion = completion
    completion.subscribe.return_value.result.return_value = None
    service = LearningService(repo, preferences, translator, object(), lease_ms=1000,
        clock=lambda:100, worker_factory=lambda *a, **kw:worker)
    action = TranslationAction(docs, profiles, shared_translation=service)
    app = FastAPI(); app.include_router(router); app.dependency_overrides[get_translation_action] = lambda:action
    protected = deepcopy(doc.to_dict())
    try:
        with TestClient(app) as client:
            yield SimpleNamespace(client=client, repo=repo, worker=worker, translator=translator, action=action,
                key=key, operation=operation, binding=binding, docs=docs, profiles=profiles, sentences=sentences)
    finally:
        app.dependency_overrides.clear()
        assert repo.document.to_dict() == protected
        assert not any(m in sys.modules.keys() - modules for m in ('main', 'learning.worker', 'llama_index', 'faiss', 'psycopg'))


def test_unknown_status_is_read_only_and_actionable(api):
    before = deepcopy(api.repo.state)
    response = api.client.post(BASE+'status', json=SELECT)
    assert response.status_code == 200, response.text
    assert response.headers['cache-control'] == 'no-store'
    body = response.json()
    assert body == dict(target=TARGET, source_language='en', target_language='zh',
        effective_content_hash=CONTENT_HASH, reading_revision=0, state='unknown',
        operation_id=OP, outcome_uncertain=True, retry_allowed=True, record=None)
    assert api.repo.state == before
    assert not any(call[0]=='write' for call in api.repo.calls)
    api.worker.reserve.assert_not_called(); api.worker.start.assert_not_called(); api.translator.prepare.assert_not_called()


def retry_json(api):
    return dict(SELECT, mutation_id='retry-1', retry_operation_id=OP,
        acknowledge_possible_duplicate_cost=True, expected_content_hash=CONTENT_HASH,
        expected_reading_revision=0)


def expect_error(response, status, code):
    assert response.status_code == status, response.text
    assert response.json() == {'detail':code}
    assert response.headers['cache-control'] == 'no-store'


def test_original_unknown_command_replay_never_dispatches(api):
    before = deepcopy(api.repo.state)
    for _ in range(2):
        expect_error(api.client.post(BASE+'generate', json=dict(SELECT,mutation_id='original')),
            503,'translation_outcome_unconfirmed')
    assert api.repo.state == before
    api.worker.start.assert_not_called(); api.worker.reserve.assert_not_called(); api.translator.prepare.assert_not_called()


@pytest.mark.parametrize('change', [
    {'acknowledge_possible_duplicate_cost':False}, {'acknowledge_possible_duplicate_cost':1},
    {'expected_reading_revision':True}, {'expected_content_hash':None}, {'mutation_id':'original'},
    {'retry_operation_id':None},
])
def test_invalid_consent_bundle_is_rejected_before_data_ports(api, change):
    api.repo.calls.clear(); before = deepcopy(api.repo.state)
    expect_error(api.client.post(BASE+'generate',json={**retry_json(api),**change}),422,'translation_request_invalid')
    assert api.repo.calls == []
    api.docs.load_document.assert_not_called(); api.profiles.load.assert_not_called()
    assert api.repo.state == before
    api.worker.start.assert_not_called()


@pytest.mark.parametrize('change,code', [
    ({'retry_operation_id':'translation:other'},'translation_retry_conflict'),
    ({'expected_content_hash':'old'},'translation_source_changed'),
    ({'expected_reading_revision':1},'translation_source_changed'),
    ({'source_language':'fr'},'translation_retry_conflict'),
])
def test_retry_identity_and_source_conflicts_stop_before_preparation(api, change, code):
    before = deepcopy(api.repo.state)
    expect_error(api.client.post(BASE+'generate', json={**retry_json(api),**change}),409,code)
    assert api.repo.state == before
    api.worker.reserve.assert_not_called(); api.worker.start.assert_not_called(); api.translator.prepare.assert_not_called()


def complete_handoff(api):
    """Fixed external execution result, committed with formal mutation/payload rules."""
    from document_structure.learning_repository import BatchPayload, OperationWrite
    from shared.learning_results import GenerationProvenance, LearningResultContext, AlignedTranslation, TranslatedSentence
    def start(doc, prepared, snapshot):
        op = snapshot.operation
        provenance = GenerationProvenance('fixture','fixed-model',api.key.prompt_version)
        rows = (TranslatedSentence(api.sentences.sentences[0].sentence_id,'你好。'),)
        result = AlignedTranslation(LearningResultContext(api.key.resource,'en','zh',api.key.policy_version,1,provenance), rows)
        result.validate_against(api.sentences)
        entry = api.repo.write_operation(doc,OperationWrite(op.operation_id,snapshot.entry_revision,op.fence,101,'dispatch'))
        entry = api.repo.write_operation(doc,OperationWrite(op.operation_id,entry.revision,op.fence,102,'checkpoint',
            batch_index=0,batch=BatchPayload('translation',provenance,rows=rows)))
        api.repo.write_operation(doc,OperationWrite(op.operation_id,entry.revision,op.fence,103,'commit',result=result))
    api.worker.start.side_effect = start


def test_explicit_retry_commits_and_replays_without_second_handoff(api):
    complete_handoff(api)
    command = retry_json(api)
    response = api.client.post(BASE+'generate',json=command)
    assert response.status_code == 200, response.text
    body = response.json()
    expected_record = dict(source_language='en', target_language='zh', status='completed',
        translated_text='你好。', generated_at='1970-01-01T00:00:00.100000+00:00',
        updated_at='1970-01-01T00:00:00.103000+00:00', revision=1, mutation_id='translation:retry-1',
        effective_content_hash=CONTENT_HASH)
    assert body == dict(envelope=dict(target=TARGET, persisted=True, status='completed',
        source_structure_version=1, reading_revision=0, effective_content_hash=CONTENT_HASH,
        interaction_type='translate', schema_version='translation_interaction_v1',
        prompt_instruction_version='learning-translation-prompt-2'),
        payload=dict(source_language='en', target_language='zh', translated_text='你好。'), record=expected_record)
    assert response.headers['cache-control'] == 'no-store'
    receipt = api.repo.lookup_command(DOC,'translation:retry-1')
    assert receipt.command == GenerationCommand('translation:retry-1',api.binding,'retry',OP,True)
    assert api.repo.state['operations'][OP] == api.operation  # Unknown history is retained.
    before = deepcopy(api.repo.state)
    replay = api.client.post(BASE+'generate',json=command)
    assert replay.status_code == 200 and replay.json() == body
    status = api.client.post(BASE+'status',json=SELECT)
    assert status.status_code == 200
    assert status.json() == dict(target=TARGET, source_language='en', target_language='zh',
        effective_content_hash=CONTENT_HASH, reading_revision=0, state='ready', operation_id=None,
        outcome_uncertain=False, retry_allowed=False, record=expected_record)
    assert status.headers['cache-control'] == 'no-store'
    assert api.repo.state == before
    api.worker.start.assert_called_once(); api.worker.reserve.assert_called_once(); api.translator.prepare.assert_called_once()
    assert api.worker.completion.subscribe.call_count == api.worker.completion.unsubscribe.call_count == 1


def test_retry_command_replay_cannot_drop_original_consent(api):
    complete_handoff(api)
    assert api.client.post(BASE+'generate',json=retry_json(api)).status_code == 200
    before = deepcopy(api.repo.state)
    expect_error(api.client.post(BASE+'generate',json=dict(SELECT,mutation_id='retry-1')),409,'translation_mutation_conflict')
    assert api.repo.state == before
    api.worker.start.assert_called_once()


def test_status_storage_failure_is_safe_and_does_not_generate(api, monkeypatch):
    from document_structure.learning_repository import LearningStorageError
    before = deepcopy(api.repo.state)
    def fail(*a,**kw): raise LearningStorageError('private-provider-diagnostic')
    monkeypatch.setattr(api.repo,'read_batch',fail)
    expect_error(api.client.post(BASE+'status',json=SELECT),503,'translation_service_unavailable')
    assert api.repo.state == before
    api.worker.start.assert_not_called()


def test_unknown_policy_still_requires_consent_for_new_ordinary_command(api):
    before = deepcopy(api.repo.state['operations'])
    expect_error(api.client.post(BASE+'generate',json=dict(SELECT,mutation_id='another-ordinary')),
        503,'translation_outcome_unconfirmed')
    assert api.repo.state['operations'] == before
    api.worker.start.assert_not_called(); api.worker.reserve.assert_not_called()
