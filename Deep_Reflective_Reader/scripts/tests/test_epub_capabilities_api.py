"""Provider-neutral capabilities/strategy; real registry, ports, schema and loader."""
from dataclasses import replace
from copy import deepcopy
from hashlib import sha256
import json
import socket
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from api_schemas import PrepareDocumentRequest, EpubExtractionMetadataResponse
from config.llm_settings import LLMSettings
from config.llm_runtime import ConfiguredLLMProvider, ConfiguredImageTranscriber
from doc_loaders.epub_document_loader import EpubDocumentLoader
from doc_loaders.extraction_identity import ExtractionIdentity, read_extraction_record
from doc_loaders.pdf_extraction_contract import PdfExtractionError
from llm.provider_registry import LLMProviderResolver, ProviderRegistration, PROVIDER_REGISTRY, ProviderCapability as Capability
from llm.provider_types import LLMProviderType as Type, ProviderConfigurationError
from scripts.tests.test_llm_provider_registry import MemoryProvider
from scripts import test_epub_loader_and_gemini_vision as fixture
import preparation_routes as routes


class ImageProvider(MemoryProvider):
    def __init__(self, model):
        super().__init__(model)
        self.closes = 0

    def transcribe_image(self, data, mime):
        assert not self.closes
        self.calls.append((data, mime))
        return '圖中文字 🌊'

    def close(self):
        self.closes += 1


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setattr(socket.socket, 'connect', Mock(side_effect=AssertionError('network forbidden')))
    resolvers = []
    builders = {kind: Mock(side_effect=lambda **kw: ImageProvider(kw['model'])) for kind in Type}
    registry = {kind: ProviderRegistration(builder, 'shared-model', frozenset({'shared-model'}),
        frozenset({Capability.IMAGE_TRANSCRIPTION, Capability.TEXT})) for kind, builder in builders.items()}
    def make(kind=Type.GEMINI, registrations=None):
        resolver = LLMProviderResolver(LLMSettings(kind, 'synthetic-secret'), registry=registrations or registry)
        resolvers.append(resolver)
        return resolver, ConfiguredImageTranscriber(ConfiguredLLMProvider(resolver))
    try:
        yield make, builders, registry
    finally:
        for resolver in resolvers:
            resolver.close()
            resolver.close()


def response_for(port):
    app = FastAPI()
    app.include_router(routes.router)
    callback = Mock(side_effect=port.describe_availability)
    app.dependency_overrides[routes.get_image_capability] = lambda: callback
    try:
        with TestClient(app) as client:
            response = client.get('/documents/preparation-capabilities')
            assert response.status_code == 200
            assert response.headers['cache-control'] == 'no-store'
            callback.assert_called_once_with()
            return response.json()
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize('kind', list(Type))
def test_registered_capability_not_vendor_name_controls_feature(runtime, tmp_path, kind):
    make, builders, _ = runtime
    resolver, port = make(kind)
    assert response_for(port) == {'epub': {'native': {'available': True, 'reason': None},
        'image_transcription': {'available': True, 'reason': None}}}
    for builder in builders.values(): builder.assert_not_called()
    raw = fixture.build_epub_bytes(chapters=[('one.xhtml','<p>正文</p><img src="a.png"/>')],
        images={'a.png': (fixture.PNG_1X1_BYTES, 'image/png')})
    path = tmp_path/'A.epub'; path.write_bytes(raw)
    loader = EpubDocumentLoader(tmp_path, vision_transcriber=port)
    assert loader.load(path.name) == '正文'
    for builder in builders.values(): builder.assert_not_called()
    session = loader.open_source(path.name, mode='image_transcription')
    assert session.extract().result.canonical_text == '正文\n\n圖中文字 🌊'
    session.verify_source()
    builders[kind].assert_called_once_with(api_key='synthetic-secret', model='shared-model', target_max_output_tokens=500)
    builders[Type.OPENAI if kind is Type.GEMINI else Type.GEMINI].assert_not_called()
    adapter = resolver.get()
    assert adapter.calls == [(fixture.PNG_1X1_BYTES, 'image/png')]
    assert path.read_bytes() == raw
    resolver.close(); resolver.close()
    assert adapter.closes == 1
    assert response_for(port)['epub']['image_transcription'] == {'available': False, 'reason': 'temporarily_unavailable'}
    with pytest.raises(ProviderConfigurationError, match='provider_closed'): port.transcribe_image(b'x','image/png')
    resolver.begin_lifetime()
    assert response_for(port)['epub']['image_transcription']['available'] is True
    assert builders[kind].call_count == 1  # Readmission remains lazy.
    port.transcribe_image(fixture.PNG_1X1_BYTES, 'image/png')
    assert builders[kind].call_count == 2
    assert adapter.closes == 1


@pytest.mark.parametrize('failure,reason', [('capability','feature_unavailable'), ('dependency','dependency_unavailable'), ('model','configuration_unavailable')])
def test_local_refusal_never_constructs_or_dispatches(runtime, tmp_path, failure, reason):
    make, builders, registry = runtime
    selected = registry[Type.OPENAI]
    if failure == 'capability': selected = replace(selected, capabilities=frozenset({Capability.TEXT}))
    if failure == 'dependency': selected = replace(selected, required_modules=('certainly_missing_epub_test_dependency',))
    if failure == 'model': selected = replace(selected, default_model='not-registered')
    resolver, port = make(Type.OPENAI, {**registry, Type.OPENAI: selected})
    assert response_for(port) == {'epub': {'native': {'available': True, 'reason': None},
        'image_transcription': {'available': False, 'reason': reason}}}
    path=tmp_path/'A.epub'; raw=fixture.build_epub_bytes(chapters=[('one.xhtml','<p>正文</p>')]); path.write_bytes(raw)
    with pytest.raises(PdfExtractionError, match='^epub_image_transcription_unavailable$'):
        EpubDocumentLoader(tmp_path, vision_transcriber=port).open_source(path.name, mode='image_transcription')
    for builder in builders.values(): builder.assert_not_called()
    assert path.read_bytes() == raw


def test_shipped_registration_does_not_claim_unimplemented_image_capability():
    assert Capability.IMAGE_TRANSCRIPTION not in PROVIDER_REGISTRY[Type.OPENAI].capabilities
    assert Capability.IMAGE_TRANSCRIPTION in PROVIDER_REGISTRY[Type.GEMINI].capabilities


@pytest.mark.parametrize('mode', ['image_transcription', 'gemini_vision'])
def test_legacy_request_and_metadata_normalize_without_selecting_vendor(mode):
    request=PrepareDocumentRequest(doc_name='A.epub', epub_extraction_mode=mode)
    assert request.model_dump(mode='json')['epub_extraction_mode']=='image_transcription'
    response=EpubExtractionMetadataResponse(requested_mode=mode, effective_mode=mode, provenance='reused')
    assert response.model_dump(mode='json')=={'requested_mode':'image_transcription','effective_mode':'image_transcription','provenance':'reused'}


def test_provider_cache_isolation_legacy_record_preservation(runtime, tmp_path):
    make, builders, _ = runtime
    path=tmp_path/'A.epub'; raw=fixture.build_epub_bytes(chapters=[('one.xhtml','<p>正文</p>')]); path.write_bytes(raw)
    identities=[]
    for kind in Type:
        _, port=make(kind)
        loader=EpubDocumentLoader(tmp_path, vision_transcriber=port)
        identity=loader.open_source(path.name, mode='image_transcription').identity
        assert loader.open_source(path.name, mode='gemini_vision').identity==identity
        settings={'provider':kind.value, 'vision_model':'shared-model','vision_prompt_version':'epub-image-transcribe-v2',
            'parser':'opf-xhtml-spine','newlines':'universal','max_vision_images':20,'max_vision_image_bytes':15*1024*1024,
            'output_tokens':8192,'max_archive_entries':4096,'max_total_uncompressed_bytes':128*1024*1024,'max_entry_uncompressed_bytes':32*1024*1024}
        assert identity.to_dict()=={'schema_version':1,'source_sha256':sha256(raw).hexdigest(),'source_format':'epub',
            'extractor_id':'epub-loader','extraction_version':'epub-image-transcription-v4','mode':'image_transcription',
            'settings_sha256':sha256(json.dumps(settings,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
        identities.append(identity)
    assert identities[0] != identities[1]  # Same model label cannot hide different providers.
    old_identity=replace(identities[0], mode='gemini_vision', extraction_version='epub-gemini-vision-v3')
    record=old_identity.record('正文'); original=deepcopy(record)
    assert read_extraction_record({'extraction':record})[0]==old_identity
    assert not identities[0].matches(record,'正文')
    assert record==original
    for builder in builders.values(): builder.assert_not_called()
