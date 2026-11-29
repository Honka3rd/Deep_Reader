"""Unit25: real projection/reading with preset external reparse outcomes.

No parsing, filesystem-source validation, OCR or persistence acceptance.
"""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import asdict
import sys
import json
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock, call, create_autospec

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from api_schemas import ReparseDocumentStructureRequest, ReparseDocumentStructureResponse
from app.section_task_coordinator import SectionTaskCoordinator, ManualStructureCommitResult
from app.enhancement_preflight import EnhancementPreflightService, EnhancementConflict
from app.preparation_operations import PreparationOperations
from document_preparation.accepted_source_snapshot import SourceNotReady
from document_structure.document_artifact_repository import DocumentArtifactRepository
from document_structure.structured_document import StructuredDocument
from document_structure.reading_content import ReadingContentService, ReadingContentConflict
from section_tasks.reparse_document_structure_result import ReparseDocumentStructureResult
from structure_routes import router, get_structure_ports
from reading_content_routes import router as reading_router, get_reading_service

DOC = 'review.pdf'
HASH = 'a' * 64
REGION = {'id': 'region-1', 'page_index': 0, 'render_dpi': 200, 'bbox': [0, 0, 10, 20],
          'reason': 'uncertain_text', 'raw_candidate': 'Review text'}
PNG = b'\x89PNG\r\n\x1a\nfixed-memory-preview'


def plan():
    return {'source_hash': HASH, 'entries': [
        {'title': ' Chapter ', 'level': 1, 'external_id': 'c1',
         'anchor': {'anchor_type': 'char_range', 'char_start': 0, 'char_end': 20}},
        {'title': ' Section ', 'level': 2, 'external_id': 's1',
         'anchor': {'anchor_type': 'char_range', 'char_start': 0, 'char_end': 20}}]}


def expected_result(mode='common', **updates):
    result = dict(success=True, doc_name=DOC, parser_mode=mode,
        structured_document_path=None, error=None, section_count=1,
        structure_version=None, change_kind=None, committed=None,
        interactions_cleared=None, reading_layout_required=None, retryable=False,
        cleanup=None, phase=None, retry_stage=None, layout_error=None,
        review_required=None, pending_review_count=None)
    return dict(result, **updates)


def request(mode='common', **updates):
    return dict(doc_name=DOC, parser_mode=mode, **updates)


@pytest.fixture
def api():
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        document = StructuredDocument.from_dict({'document_id': DOC, 'title': 'Review',
            'language': 'en', 'raw_text': 'Review text', 'chapters': [
                {'chapter_id': 'c1', 'title': 'Chapter', 'level': 1, 'sections': [
                    {'section_id': 's1', 'section_index': 0, 'title': 'Section', 'level': 2,
                     'content': 'Review text', 'char_start': 0, 'char_end': 11, 'parent_chapter_id': 'c1',
                     'task_units': [{'unit_id': 'u1', 'title': 'Unit', 'container_title': 'Section',
                        'content': 'Review text', 'source_section_ids': ['s1'], 'parent_section_id': 's1',
                        'is_fallback_generated': False}]}]}],
            'parse_provenance': {'storage_structure_version': 1, 'interaction_epoch': 'epoch-1',
                'source_review': {'source_sha256': HASH, 'regions': [deepcopy(REGION)]}},
            'document_task_artifacts': {'metadata': {'note': {'keep': '中文'}, 'other': [1, 2]}}})
        state = {'document': document, 'profile': {'language': 'en'},
                 'other': {'document_id': 'other.pdf', 'content': 'Protected'}, 'preference': {'revision': 7}}
        before = deepcopy(state)
        def forbidden(*args, **kwargs):
            pytest.fail('forbidden external operation')
        coordinator = create_autospec(SectionTaskCoordinator, instance=True, spec_set=True)
        for name in dir(SectionTaskCoordinator):
            if not name.startswith('_') and callable(getattr(SectionTaskCoordinator, name)):
                getattr(coordinator, name).side_effect = forbidden
        result = ReparseDocumentStructureResult.ok(doc_name=DOC, parser_mode='common',
            structured_document_path=None, section_count=1)
        # Validate preset output through the formal transport contract, never model_construct.
        ReparseDocumentStructureResponse.model_validate(asdict(result))
        coordinator.reparse_document_structure.side_effect = None
        coordinator.reparse_document_structure.return_value = result
        coordinator.commit_manual_structure_reparse.side_effect = None
        coordinator.commit_manual_structure_reparse.return_value = ManualStructureCommitResult(
            True, DOC, 'manual_structure', None, None, 1, 200)
        reader = Mock(side_effect=forbidden)
        lease_calls = []
        @contextmanager
        def lease(name):
            lease_calls.append(('enter', name))
            try:
                yield
            finally:
                lease_calls.append(('exit', name))
        preflight = EnhancementPreflightService(reader, clock=lambda: 100, secret=b'fixed-test-secret', lease=lease)
        activity = PreparationOperations()
        with activity.track('other.pdf'):
            pass
        ports = SimpleNamespace(coordinator=coordinator, preflight=preflight, activity=activity)
        repo = create_autospec(DocumentArtifactRepository, instance=True, spec_set=True)
        for name in dir(DocumentArtifactRepository):
            if not name.startswith('_') and callable(getattr(DocumentArtifactRepository, name)):
                getattr(repo, name).side_effect = forbidden
        repo.load_document.side_effect = lambda name: deepcopy(state['document']) if name == DOC else forbidden()
        # Explicit existing dynamic loader interfaces; signatures checked statically against owner.
        renderer = Mock(spec_set=['render_source_region'])
        renderer.render_source_region.side_effect = lambda doc_name, source_sha256, region: PNG
        loaders = Mock(spec_set=['get'])
        loaders.get.side_effect = lambda doc_name: renderer
        reading = ReadingContentService(repo, loaders)
        app = FastAPI(); app.include_router(router); app.include_router(reading_router)
        app.dependency_overrides[get_structure_ports] = lambda: ports
        app.dependency_overrides[get_reading_service] = lambda: reading
        def cleanup():
            app.dependency_overrides.clear()
            assert state == before
            assert activity.snapshot().get('other.pdf') == 'failed'
            # Other cases' collection imports are not attributed to this case.
            banned = ('main', 'faiss', 'llm', 'llama_index', 'openai', 'learning.worker', 'db',
                'psycopg', 'psycopg2', 'document_preparation.document_preparation_pipeline',
                'document_structure.structured_document_store',
                'document_structure.structured_document_artifact_repository',
                'doc_loaders.pdf_document_loader', 'doc_loaders.document_loader_factory')
            assert not [n for n in sys.modules.keys() - modules_before
                        if any(n == prefix or n.startswith(prefix + '.') for prefix in banned)]
        stack.callback(cleanup)
        client = stack.enter_context(TestClient(app))
        yield SimpleNamespace(client=client, ports=ports, coordinator=coordinator,
            repo=repo, renderer=renderer, loaders=loaders, state=state, reader=reader,
            lease_calls=lease_calls, forbidden=forbidden)


def no_ports(c):
    assert c.coordinator.mock_calls == [] and c.repo.mock_calls == []
    c.reader.assert_not_called(); assert c.lease_calls == []
    assert c.loaders.mock_calls == [] and c.renderer.mock_calls == []


def test_manual_preview_uses_real_projection_without_io(api):
    c = api
    response = c.client.post('/documents/manual-structure/validate', json={'doc_name': DOC, 'manual_structure': plan()})
    assert response.status_code == 200
    anchor = {'anchor_type': 'char_range', 'char_start': 0, 'char_end': 20,
              'page_start_index': None, 'page_end_index': None}
    assert response.json() == {'doc_name': DOC, 'valid': True,
        'normalized_entries': [dict(title=title, level=level, anchor=anchor, external_id=id,
            projected_char_start=0, projected_char_end=20, projected_page_start_index=None,
            projected_page_end_index=None) for title, level, id in [('Chapter', 1, 'c1'), ('Section', 2, 's1')]],
        'errors': [], 'warnings': [], 'preview_chapters': [{'title': 'Chapter', 'external_id': 'c1',
            'entry_index': 0, 'sections': [{'title': 'Section', 'external_id': 's1', 'entry_index': 1}]}],
        'parse_provenance_preview': {'parser_mode': 'manual_structure', 'source_hash': HASH, 'anchor_types': ['char_range']}}
    assert 'cache-control' not in response.headers
    no_ports(c)


@pytest.mark.parametrize('invalid', ['depth', 'anchor', 'name'])
def test_invalid_manual_schema_rejected_without_io(api, invalid):
    body = {'doc_name': DOC, 'manual_structure': plan()}
    if invalid == 'depth': body['manual_structure']['entries'][0]['level'] = 3
    if invalid == 'anchor': body['manual_structure']['entries'][0]['anchor']['char_end'] = 0
    if invalid == 'name': body['doc_name'] = '../secret.pdf'
    response = api.client.post('/documents/manual-structure/validate', json=body)
    assert response.status_code == 422 and response.json()['detail'][0]['loc'][0] == 'body'
    no_ports(api)


def test_overlapping_siblings_are_rejected_by_projector(api):
    body = plan(); body['entries'] = [body['entries'][0], dict(body['entries'][0], title='Other', external_id='c2')]
    response = api.client.post('/documents/manual-structure/validate', json={'doc_name': DOC, 'manual_structure': body})
    assert response.status_code == 200
    assert response.json() == {'doc_name': DOC, 'valid': False, 'normalized_entries': [],
        'errors': [{'code': 'overlapping_range', 'severity': 'error',
            'message': 'manual structure sibling anchors must not overlap', 'entry_index': 1, 'external_id': None}],
        'warnings': [], 'preview_chapters': [], 'parse_provenance_preview': {
            'parser_mode': 'manual_structure', 'source_hash': HASH, 'anchor_types': []}}
    no_ports(api)


@pytest.mark.parametrize('mode', ['common', 'manual_structure', 'llm_enhanced'])
def test_reparse_dispatch_preserves_options_and_result(api, mode):
    c = api; body = request(mode)
    if mode == 'manual_structure': body['manual_structure'] = plan()
    if mode == 'llm_enhanced':
        body.update(discard_interactions=True, confirmation_token='fixed-confirmation')
        c.ports.preflight.operations.register(ReparseDocumentStructureRequest.model_validate(body).model_dump())
    c.coordinator.reparse_document_structure.return_value = ReparseDocumentStructureResult.ok(
        doc_name=DOC, parser_mode=mode, structured_document_path=None, section_count=1)
    response = c.client.post('/documents/reparse-structure', json=body)
    assert response.status_code == 200 and response.json() == expected_result(mode)
    assert 'cache-control' not in response.headers
    if mode == 'manual_structure':
        args = c.coordinator.commit_manual_structure_reparse.call_args.kwargs
        assert args['doc_name'] == DOC
        assert asdict(args['manual_structure']) == {'source_hash': HASH, 'entries': [
            {'title': title, 'level': level, 'external_id': id, 'anchor': {
                'anchor_type': 'char_range', 'char_start': 0, 'char_end': 20,
                'page_start_index': None, 'page_end_index': None}}
            for title, level, id in [('Chapter', 1, 'c1'), ('Section', 2, 's1')]]}
        assert len(c.coordinator.mock_calls) == 1
    else:
        kwargs = dict(doc_name=DOC, parser_mode=mode, toc_hint='auto', enhancement_intent='restore_source')
        if mode == 'llm_enhanced': kwargs.update(discard_interactions=True, confirmation_token='fixed-confirmation')
        assert c.coordinator.mock_calls == [call.reparse_document_structure(**kwargs)]
    assert c.ports.activity.snapshot() == {'other.pdf': 'failed'}
    assert c.repo.mock_calls == []; c.reader.assert_not_called()


@pytest.mark.parametrize('body', [request('unknown'), request('manual_structure'),
    request('common', allow_ocr_cleanup=True), request('common', manual_structure=plan())],
    ids=['mode', 'missing_plan', 'cleanup_mode', 'extra_plan'])
def test_invalid_reparse_never_dispatches(api, body):
    response = api.client.post('/documents/reparse-structure', json=body)
    assert response.status_code == 422
    assert response.json()['detail'][0]['loc'][0] == 'body'
    assert api.ports.activity.snapshot() == {'other.pdf': 'failed'}
    no_ports(api)


def test_enhanced_missing_confirmation_does_not_execute(api):
    response = api.client.post('/documents/reparse-structure', json=request('llm_enhanced'))
    assert response.status_code == 409 and response.json() == {'detail': 'confirmation_required'}
    assert api.ports.activity.snapshot() == {'other.pdf': 'failed', DOC: 'failed'}
    no_ports(api)


@pytest.mark.parametrize('reason,status', [('source_changed', 409), ('confirmation_stale', 409),
    ('enhancement_execution_unavailable', 503)])
def test_reparse_preserves_external_source_guard_rejection(api, reason, status):
    c = api; body = request('llm_enhanced', discard_interactions=True, confirmation_token='fixed')
    c.ports.preflight.operations.register(ReparseDocumentStructureRequest.model_validate(body).model_dump())
    c.coordinator.reparse_document_structure.side_effect = EnhancementConflict(reason, status)
    response = c.client.post('/documents/reparse-structure', json=body)
    assert response.status_code == status and response.json() == {'detail': reason}
    assert c.coordinator.mock_calls == [call.reparse_document_structure(doc_name=DOC, parser_mode='llm_enhanced',
        toc_hint='auto', enhancement_intent='restore_source', discard_interactions=True, confirmation_token='fixed')]
    assert c.repo.mock_calls == []; c.reader.assert_not_called()
    assert c.ports.activity.snapshot()[DOC] == 'failed'


@pytest.mark.parametrize('mode,error,status', [('common', 'status=404 source_missing', 404),
    ('manual_structure', 'source_changed', 409),
    ('llm_enhanced', 'prepare_structured_document_llm_enhanced_rejected:enhancement_provider_failed', 502)])
def test_failed_result_is_not_promoted_to_success(api, mode, error, status):
    c = api; body = request(mode)
    if mode == 'llm_enhanced':
        body.update(discard_interactions=True, confirmation_token='fixed')
        c.ports.preflight.operations.register(ReparseDocumentStructureRequest.model_validate(body).model_dump())
    if mode == 'manual_structure':
        body['manual_structure'] = plan()
        result = ManualStructureCommitResult(False, DOC, mode, None, error, None, status)
        ReparseDocumentStructureResponse.model_validate(asdict(result))
        c.coordinator.commit_manual_structure_reparse.return_value = result
    else:
        c.coordinator.reparse_document_structure.return_value = ReparseDocumentStructureResult.fail(doc_name=DOC, parser_mode=mode, error=error)
    response = c.client.post('/documents/reparse-structure', json=body)
    assert response.status_code == status and response.json() == expected_result(mode, success=False, error=error, section_count=None)
    if mode == 'manual_structure':
        c.coordinator.commit_manual_structure_reparse.assert_called_once()
        args = c.coordinator.commit_manual_structure_reparse.call_args.kwargs
        assert args['doc_name'] == DOC and args['manual_structure'].source_hash == HASH
        c.coordinator.reparse_document_structure.assert_not_called()
    else:
        assert c.coordinator.reparse_document_structure.call_count == 1
        c.coordinator.commit_manual_structure_reparse.assert_not_called()
    assert len(c.coordinator.mock_calls) == 1
    assert c.ports.activity.snapshot()[DOC] == 'failed'
    assert c.repo.mock_calls == []; c.reader.assert_not_called()


def test_preflight_not_ready_uses_formal_service(api):
    c = api; c.reader.side_effect = SourceNotReady('source_missing')
    response = c.client.post('/documents/reparse-structure/preflight', json={'doc_name': DOC})
    assert response.status_code == 200 and response.json() == dict(ready=False, execution_available=False,
        reason='source_missing', structure_version=None, interaction_count=None, includes_user_notes=None,
        cleanup_scope='all_document_interactions_and_local_drafts', cleanup_condition='structure_changed_only',
        confirmation_token=None, expires_at=None, capacity=None, ocr_cleanup=None)
    c.reader.assert_called_once_with(DOC)
    assert c.coordinator.mock_calls == [] and c.repo.mock_calls == []


@pytest.mark.parametrize('building', [False, True], ids=['idle', 'building'])
def test_status_read_is_pure(api, building):
    c = api
    with ExitStack() as stack:
        if building: stack.enter_context(c.ports.activity.track(DOC))
        before = c.ports.activity.snapshot()
        response = c.client.get('/documents/reparse-structure/status', params={'doc_name': DOC})
        assert response.status_code == 200 and response.json() == {'doc_name': DOC, 'status': 'running' if building else 'idle'}
        assert response.headers['cache-control'] == 'no-store'
        assert c.ports.activity.snapshot() == before
    assert c.lease_calls == ([] if building else [('enter', DOC), ('exit', DOC)])
    assert c.coordinator.mock_calls == [] and c.repo.mock_calls == []; c.reader.assert_not_called()


def test_result_lookup_unknown_is_pure(api):
    c = api; before = deepcopy(c.ports.preflight.operations._entries)
    response = c.client.post('/documents/reparse-structure/result', json={'doc_name': DOC, 'confirmation_token': 'fixed'})
    assert response.status_code == 200 and response.json() == {'status': 'unknown', 'result': None,
        'reason': 'enhancement_outcome_unknown', 'retryable': False, 'durability': 'process_local'}
    assert c.ports.preflight.operations._entries == before
    no_ports(c)


def test_result_read_failure_has_safe_mapping(api):
    c = api; c.coordinator.read_committed_enhancement.side_effect = OSError('private-storage-path')
    body = {'doc_name': DOC, 'confirmation_token': 'fixed', 'allow_ocr_cleanup': True}
    response = c.client.post('/documents/reparse-structure/result', json=body)
    assert response.status_code == 503 and response.json() == {'detail': 'enhancement_result_unavailable'}
    c.coordinator.read_committed_enhancement.assert_called_once_with(dict(body, parser_mode='llm_enhanced',
        toc_hint='auto', enhancement_intent='restore_source'))
    assert len(c.coordinator.mock_calls) == 1 and c.repo.mock_calls == []; c.reader.assert_not_called()


def test_preview_uses_trusted_hash_and_server_region(api):
    c = api
    for _ in range(2):
        response = c.client.get(f'/documents/{DOC}/source-review/region-1/image')
        assert response.status_code == 200 and response.content == PNG
        assert response.headers['content-type'] == 'image/png' and response.headers['cache-control'] == 'no-store'
    assert c.repo.mock_calls == [call.load_document(DOC)] * 2
    assert c.loaders.mock_calls == [call.get(DOC)] * 2
    assert c.renderer.mock_calls == [call.render_source_region(DOC, HASH, dict(REGION, status='unresolved'))] * 2
    assert c.coordinator.mock_calls == []; c.reader.assert_not_called()


@pytest.mark.parametrize('failure,status,detail', [('region', 404, 'document_or_region_missing'),
    ('document', 404, 'document_or_region_missing'), ('source', 409, 'review_source_changed'),
    ('storage', 503, 'reading_content_unavailable')])
def test_preview_boundary_failures_preserve_data(api, failure, status, detail):
    c = api; region = 'absent' if failure == 'region' else 'region-1'
    if failure == 'document': c.repo.load_document.side_effect = FileNotFoundError('private-file')
    if failure == 'source': c.renderer.render_source_region.side_effect = ValueError('review_source_changed')
    if failure == 'storage': c.repo.load_document.side_effect = OSError('private-storage-path')
    response = c.client.get(f'/documents/{DOC}/source-review/{region}/image')
    assert response.status_code == status and response.json() == {'detail': detail}
    # Existing error path is HTTPException; no success-only no-store is invented.
    assert 'cache-control' not in response.headers
    assert c.repo.mock_calls == [call.load_document(DOC)]
    assert c.loaders.mock_calls == ([call.get(DOC)] if failure == 'source' else [])
    assert c.renderer.mock_calls == ([call.render_source_region(DOC, HASH, dict(REGION, status='unresolved'))] if failure == 'source' else [])
    assert c.coordinator.mock_calls == []; c.reader.assert_not_called()


def test_source_review_current_state_has_no_implicit_repair(api):
    c = api
    response = c.client.get(f'/documents/{DOC}/reading-content')
    identity = [DOC, 1, 'epoch-1', 'Review text',
        [None, None, {'source_sha256': HASH, 'regions': [REGION]}, None],
        [('c1', 'Chapter', [('s1', 'Section', [('u1', 'Unit', 'Section', 'Review text',
            [('u1:content:0', 'Review text', None)])])])]]
    token = sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    assert response.status_code == 200
    assert response.json() == {'document_id': DOC, 'structure_version': '1', 'revision': 0,
        'source_token': token, 'max_chars': 10000, 'disposition': 'needs_review',
        'regions': [{'id': 'region-1', 'page_index': 0, 'reason': 'uncertain_text',
            'raw_candidate': 'Review text', 'status': 'unresolved', 'block_ids': [],
            'mapping_status': 'unavailable', 'mapping_reason': 'source_mapping_unavailable',
            'body_status': 'unknown', 'related_deleted_count': 0, 'repair': {
                'text': 'Review text', 'can_edit': False, 'can_apply': False, 'can_delete': False,
                'blocked_reason': 'source_mapping_unavailable'}}],
        'can_undo': False, 'ocr_review_available': False, 'blocks': []}
    assert 'cache-control' not in response.headers
    assert c.repo.mock_calls == [call.load_document(DOC)]
    assert c.loaders.mock_calls == [] and c.renderer.mock_calls == []
    assert c.coordinator.mock_calls == []; c.reader.assert_not_called()
