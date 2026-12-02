"""Preparation request/result orchestration; prepared memory, no pipeline execution."""
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call, create_autospec

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from api_schemas import PdfExtractionMetadataResponse
from app.preparation_operations import PreparationOperations
from app.section_task_coordinator import SectionTaskCoordinator
import app.section_task_coordinator as coordinator_module
from doc_loaders.pdf_extraction_contract import PdfExtractionError, PdfExtractionFailureReason
from document_preparation.prepared_document_assets import PreparedDocumentAssets
from document_structure.document_artifact_repository import DocumentArtifactRepository
from document_structure.enhanced_parse_trigger_evaluator import EnhancedParseTriggerEvaluator
from document_structure.structured_document import StructuredDocument
from preparation_routes import router, get_preparation_ports
from section_tasks.task_unit_split_mode import TaskUnitSplitMode

DOC, OTHER, TEXT = 'Prepared.pdf', 'Other.pdf', 'Fixed text'


def document_json():
    return {'document_id': DOC, 'title': 'Prepared', 'language': 'en', 'raw_text': TEXT,
        'chapters': [{'chapter_id': 'c1', 'title': 'Chapter', 'level': 1, 'sections': [
            {'section_id': 's1', 'section_index': 0, 'title': 'Section', 'level': 2,
             'content': TEXT, 'char_start': 0, 'char_end': 10, 'parent_chapter_id': 'c1',
             'task_units': [{'unit_id': 'u1', 'title': 'Unit', 'container_title': 'Section',
                'content': TEXT, 'source_section_ids': ['s1'], 'parent_section_id': 's1',
                'is_fallback_generated': False}]}]}],
        'document_task_artifacts': {'metadata': {'note': {'other': 'Keep note'},
            'task_layout': {'source_hash': sha256(TEXT.encode()).hexdigest(), 'reading_revision': 0,
                'task_unit_split_mode': 'progressive', 'semantic_top_k_candidates': None,
                'resolver_version': 'task_unit_resolver_v3_section_scoped'}}}}


def asset_json(**changes):
    return {'doc_name': DOC, 'raw_text': TEXT, 'language': 'en',
        'structured_document_ready': True, 'structured_document_path': '/memory/Prepared.json',
        'faiss_ready': False, 'profile_ready': False, 'bundle_ready': False, 'faiss_namespace': None,
        'errors': [], 'requested_pdf_extraction_mode': 'fast', 'effective_pdf_extraction_mode': 'fast',
        'pdf_extraction_provenance': 'reused', **changes}


def pdf_metadata(*, requested='fast', effective='fast', provenance='reused'):
    return {'requested_mode': requested, 'effective_mode': effective, 'provenance': provenance}


def expected_preparation(*, mode='base', structured=True, faiss=False, profile=False,
                         bundle=False, success=True, errors=None, pdf=None):
    return {'doc_name': DOC, 'mode': mode, 'structured_parser_mode': 'common',
        'success': success, 'structured_document_ready': structured,
        'structured_document_path': '/memory/Prepared.json', 'faiss_ready': faiss,
        'profile_ready': profile, 'bundle_ready': bundle, 'errors': errors or [],
        'pdf_extraction': pdf or pdf_metadata(), 'epub_extraction': {'requested_mode':None,'effective_mode':None,'provenance':'unknown'}}


def expected_layout(layout_only):
    anchor = {'anchor_type': 'char_range', 'status': 'available', 'reason': 'page_boundaries_unavailable',
        'char_start': 0, 'char_end': 10, 'page_start_index': None, 'page_end_index': None,
        'page_start_label': None, 'page_end_label': None}
    return {'document_id': DOC, 'title': 'Prepared', 'language': 'en', 'chapters': [
        {'chapter_id': 'c1', 'title': 'Chapter', 'level': 1, 'chapter_role': None,
         'sections': [{'title_origin': None, 'section_id': 's1', 'title': 'Section',
             'container_title': None, 'section_role': None, 'parent_chapter_id': 'c1',
             'section_kind': None, 'is_implicit_section': False, 'task_mode': 'direct',
             'task_units': [{'unit_id': 'u1', 'title': 'Unit', 'container_title': 'Section',
                 'source_section_ids': ['s1'], 'is_fallback_generated': False, 'artifacts': None}],
             'artifacts': None, 'anchor_evidence': anchor}], 'artifacts': None,
         'anchor_evidence': anchor, 'metadata': {}}],
        'enhanced_parse_recommendation': {'should_recommend': False, 'score': 3,
            'reasons': ['abnormal_section_structure'], 'metrics': {'total_sections': 1,
                'total_task_units': 1, 'title_coverage': 1.0, 'affected_section_ratio': 0.0,
                'fallback_task_unit_ratio': 0.0, 'raw_text_length': 10, 'avg_chars_per_section': 10.0,
                'sections_per_10k_chars': 1000.0, 'fallback_section_like_count': 0}},
        'profile_diagnostics': None, 'parse_provenance': None,
        'pdf_extraction': pdf_metadata(effective=None, provenance='unknown') if layout_only else pdf_metadata(), 'epub_extraction': {'requested_mode':None,'effective_mode':None,'provenance':'unknown'}}


@pytest.fixture
def preparation_api(monkeypatch):
    modules_before = frozenset(sys.modules)
    with ExitStack() as stack:
        def create(*, asset_changes=None, prepare_error=None, load_error=None):
            assets = PreparedDocumentAssets.from_dict(asset_json(**(asset_changes or {})))
            # The formal public DTO also validates the intent/effective-mode relationship.
            PdfExtractionMetadataResponse.model_validate({
                'requested_mode': assets.requested_pdf_extraction_mode,
                'effective_mode': assets.effective_pdf_extraction_mode,
                'provenance': assets.pdf_extraction_provenance})
            state = {'document': StructuredDocument.from_dict(document_json()), 'assets': assets,
                     'profile': {'other': 'unchanged'}, 'other': {'body': 'Keep other book'}}
            before = deepcopy(state)
            calls, unauthorized = [], []
            activity = PreparationOperations()
            with activity.track(OTHER):
                pass  # real, deterministic failed activity for an unrelated document

            def forbidden(name):
                unauthorized.append(name)
                raise AssertionError('forbidden preparation dependency: ' + name)

            class Unused:
                def __getattr__(self, name):
                    forbidden(name)

            class ReadOnlyResolver(Unused):
                split_mode = TaskUnitSplitMode.PROGRESSIVE

            repository = create_autospec(DocumentArtifactRepository, instance=True, spec_set=True)
            for name in dir(DocumentArtifactRepository):
                if not name.startswith('_') and isinstance(getattr(repository, name), Mock):
                    getattr(repository, name).side_effect = lambda *a, _name=name, **k: forbidden(_name)

            def load(name):
                assert name == DOC
                calls.append('load')
                if load_error:
                    raise load_error
                return deepcopy(state['document'])

            repository.load_document.side_effect = load
            profiles = Mock(spec_set=['exists', 'load', 'save'])
            profiles.exists.return_value = False
            profiles.load.side_effect = lambda *a, **k: forbidden('profile.load')
            profiles.save.side_effect = lambda *a, **k: forbidden('profile.save')
            config = SimpleNamespace(doc_name=DOC)
            config_factory = Mock(return_value=config)
            monkeypatch.setattr(coordinator_module, 'FaissStorageConfig', config_factory)
            pipeline = Mock(spec_set=['prepare'])  # the sole external pipeline method this route uses

            def prepare(**kwargs):
                calls.append('prepare')
                assert activity.snapshot() == {OTHER: 'failed', DOC: 'building'}
                if prepare_error:
                    raise prepare_error
                return deepcopy(assets)

            pipeline.prepare.side_effect = prepare
            unused = Unused()
            # The actual coordinator owns readiness/cache checks and layout projection.
            coordinator = SectionTaskCoordinator(unused, repository, profiles, unused, unused,
                ReadOnlyResolver(), EnhancedParseTriggerEvaluator())
            app = FastAPI()
            app.include_router(router)
            app.dependency_overrides[get_preparation_ports] = lambda: SimpleNamespace(
                pipeline=pipeline, coordinator=coordinator, activity=activity)

            def cleanup():
                app.dependency_overrides.clear()
                assert state == before and not unauthorized
                assert activity.snapshot().get(OTHER) == 'failed'
                assert activity.snapshot().get(DOC) != 'building'
                profiles.load.assert_not_called()
                profiles.save.assert_not_called()
                banned = ('main', 'llm', 'openai', 'llama_index', 'faiss', 'learning.worker',
                    'document_preparation.document_preparation_pipeline',
                    'document_preparation.prepared_document_result', 'retrieval.faiss_index_bundle',
                    'db', 'psycopg', 'psycopg2', 'document_structure.structured_document_store',
                    'document_structure.structured_document_artifact_repository')
                assert not [n for n in sys.modules.keys() - modules_before
                            if any(n == p or n.startswith(p+'.') for p in banned)]

            stack.callback(cleanup)
            client = stack.enter_context(TestClient(app))
            return SimpleNamespace(client=client, pipeline=pipeline, repository=repository, profiles=profiles,
                activity=activity, calls=calls, config=config, config_factory=config_factory)
        yield create


def post(c, endpoint='prepare', **fields):
    response = c.client.post('/documents/'+endpoint, json={'doc_name': DOC, **fields})
    assert 'cache-control' not in response.headers
    return response


def assert_prepare_call(c, **changes):
    c.pipeline.prepare.assert_called_once_with(doc_name=DOC, force_rebuild=False, mode='base',
        structured_parser_mode='common', pdf_extraction_mode=changes.get('pdf_extraction_mode', 'fast'),
        epub_extraction_mode=None, toc_hint=changes.get('toc_hint', 'auto'), enhancement_intent='restore_source')


@pytest.mark.parametrize('mode,flags,status,success', [
    ('base', (True, False, False, False), 200, True),
    ('free_qa', (True, True, True, True), 200, True),
    ('free_qa', (True, True, True, False), 400, False),
    ('free_qa', (True, False, True, True), 400, False),
    ('free_qa', (True, True, False, True), 400, False),
    ('base', (False, False, False, False), 400, False),
], ids=['base', 'free_qa', 'bundle_missing', 'faiss_missing', 'profile_missing', 'structure_missing'])
def test_readiness_uses_formal_mode_requirements(preparation_api, mode, flags, status, success):
    structured, faiss, profile, bundle = flags
    c = preparation_api(asset_changes=dict(zip(
        ('structured_document_ready', 'faiss_ready', 'profile_ready', 'bundle_ready'), flags)))
    response = post(c, mode=mode)
    assert response.status_code == status
    assert response.json() == expected_preparation(mode=mode, structured=structured,
        faiss=faiss, profile=profile, bundle=bundle, success=success)
    c.pipeline.prepare.assert_called_once_with(doc_name=DOC, force_rebuild=False, mode=mode,
        structured_parser_mode='common', pdf_extraction_mode='fast', epub_extraction_mode=None, toc_hint='auto', enhancement_intent='restore_source')
    assert c.calls == ['prepare'] and not c.repository.mock_calls and not c.profiles.mock_calls
    assert c.activity.snapshot() == ({OTHER: 'failed'} if success else {OTHER: 'failed', DOC: 'failed'})


def test_explicit_options_are_forwarded_once(preparation_api):
    c = preparation_api(asset_changes={'requested_pdf_extraction_mode': 'auto',
        'effective_pdf_extraction_mode': 'auto', 'pdf_extraction_provenance': 'applied'})
    response = post(c, force_rebuild=True, pdf_extraction_mode='auto', epub_extraction_mode=None, toc_hint='absent')
    assert response.status_code == 200
    assert response.json() == expected_preparation(pdf=pdf_metadata(requested='auto', effective='auto', provenance='applied'))
    c.pipeline.prepare.assert_called_once_with(doc_name=DOC, force_rebuild=True, mode='base',
        structured_parser_mode='common', pdf_extraction_mode='auto', epub_extraction_mode=None, toc_hint='absent', enhancement_intent='restore_source')
    assert c.calls == ['prepare'] and c.activity.snapshot() == {OTHER: 'failed'}


@pytest.mark.parametrize('fields,field,error_type', [
    ({'doc_name': '../bad.pdf'}, 'doc_name', 'value_error'),
    ({'pdf_extraction_mode': 'invalid'}, 'pdf_extraction_mode', 'enum'),
    ({'structured_parser_mode': []}, 'structured_parser_mode', 'string_type'),
], ids=['name', 'pdf_mode', 'parser_type'])
def test_invalid_request_rejected_before_ports(preparation_api, fields, field, error_type):
    c = preparation_api()
    response = post(c, **fields)
    assert response.status_code == 422
    assert [(e['loc'], e['type']) for e in response.json()['detail']] == [(['body', field], error_type)]
    assert not c.pipeline.mock_calls and not c.repository.mock_calls and not c.profiles.mock_calls
    assert c.activity.snapshot() == {OTHER: 'failed'}


@pytest.mark.parametrize('fields,detail', [
    ({'toc_hint': 'present'}, 'layout_only cannot apply toc_hint'),
    ({'force_rebuild': True}, 'layout_only cannot rebuild source structure'),
    ({'include_anchor_page_evidence': True}, 'layout_only cannot load raw page evidence; request evidence separately'),
], ids=['toc', 'force', 'page_evidence'])
def test_layout_only_rejects_source_work(preparation_api, fields, detail):
    c = preparation_api()
    response = post(c, 'prepare-task-layout', layout_only=True, **fields)
    assert response.status_code == 400 and response.json() == {'detail': detail}
    assert not c.calls and not c.pipeline.mock_calls and not c.repository.mock_calls
    assert c.activity.snapshot() == {OTHER: 'failed', DOC: 'failed'}


@pytest.mark.parametrize('layout_only', [False, True], ids=['prepare_then_layout', 'layout_only'])
def test_ready_layout_uses_real_coordinator_and_projection(preparation_api, layout_only):
    c = preparation_api()
    response = post(c, 'prepare-task-layout', layout_only=layout_only, task_unit_split_mode='progressive')
    assert response.status_code == 200
    assert response.json() == expected_layout(layout_only)
    assert c.calls == ([] if layout_only else ['prepare']) + ['load']*3
    assert c.repository.mock_calls == [call.load_document(DOC)]*3
    c.profiles.exists.assert_called_once_with(c.config)
    c.config_factory.assert_called_once_with(namespace=DOC, identity_resolver=c.repository.resolve_document_name)
    if layout_only:
        c.pipeline.prepare.assert_not_called()
    else:
        assert_prepare_call(c)
    assert c.activity.snapshot() == {OTHER: 'failed'}


def test_unready_preparation_does_not_project_layout(preparation_api):
    c = preparation_api(asset_changes={'structured_document_ready': False, 'errors': ['not ready']})
    response = post(c, 'prepare-task-layout')
    assert response.status_code == 400 and response.json() == {'detail': 'not ready'}
    assert_prepare_call(c)
    assert not c.repository.mock_calls and not c.profiles.mock_calls
    assert c.activity.snapshot() == {OTHER: 'failed', DOC: 'failed'}


def test_missing_layout_returns_explicit_preparation_guidance(preparation_api):
    c = preparation_api(load_error=FileNotFoundError('missing'))
    response = post(c, 'prepare-task-layout', layout_only=True)
    assert response.status_code == 409 and response.json() == {'detail':
        'Task layout is not ready (missing_structure). Prepare the document in Library '
        'or call POST /documents/prepare-task-layout with the same split options.'}
    assert c.repository.mock_calls == [call.load_document(DOC)]
    c.pipeline.prepare.assert_not_called()
    assert c.activity.snapshot() == {OTHER: 'failed', DOC: 'failed'}


@pytest.mark.parametrize('endpoint,reason,status', [
    ('prepare', PdfExtractionFailureReason.MODE_UNAVAILABLE, 501),
    ('prepare-task-layout', PdfExtractionFailureReason.ENGINE_UNAVAILABLE, 503),
])
def test_pdf_error_contract_is_preserved(preparation_api, endpoint, reason, status):
    c = preparation_api(prepare_error=PdfExtractionError(reason, 'fixed extraction failure'))
    response = post(c, endpoint)
    assert response.status_code == status and response.json() == {'doc_name': DOC,
        'reason': reason.value, 'detail': 'fixed extraction failure',
        'pdf_extraction': pdf_metadata(effective=None, provenance='unknown'),
        'epub_extraction': {'requested_mode':None,'effective_mode':None,'provenance':'unknown'}}
    assert_prepare_call(c)
    assert not c.repository.mock_calls
    assert c.activity.snapshot() == {OTHER: 'failed', DOC: 'failed'}


@pytest.mark.parametrize('endpoint,error,status', [
    ('prepare', ValueError('invalid boundary option'), 400),
    ('prepare-task-layout', OSError('fixed boundary failure'), 500),
])
def test_boundary_errors_keep_existing_mapping_without_retry(preparation_api, endpoint, error, status):
    c = preparation_api(prepare_error=error)
    response = post(c, endpoint)
    assert response.status_code == status and response.json() == {'detail': str(error)}
    assert_prepare_call(c)
    assert not c.repository.mock_calls
    assert c.activity.snapshot() == {OTHER: 'failed', DOC: 'failed'}


@pytest.mark.parametrize('endpoint', ['prepare', 'prepare-task-layout'])
def test_busy_same_document_has_no_external_calls(preparation_api, endpoint):
    c = preparation_api()
    with c.activity.track(DOC) as outcome:
        response = post(c, endpoint)
        assert response.status_code == 409 and response.json() == {'detail': 'document_preparation_in_progress'}
        assert c.activity.snapshot() == {OTHER: 'failed', DOC: 'building'}
        assert not c.pipeline.mock_calls and not c.repository.mock_calls and not c.profiles.mock_calls
        outcome['success'] = True
    assert c.activity.snapshot() == {OTHER: 'failed'}


def test_assets_fixture_uses_formal_enum_validation():
    with pytest.raises(ValueError, match='not a valid PdfExtractionMode'):
        PreparedDocumentAssets.from_dict(asset_json(effective_pdf_extraction_mode='invalid'))
