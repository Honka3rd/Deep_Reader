"""Winter merge: formal loader/ports and SDK transport, only synthetic input."""
from copy import deepcopy
from dataclasses import replace
import base64
import io
from hashlib import sha256
import json
from pathlib import Path
import socket
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec
import zipfile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from scripts import test_epub_loader_and_gemini_vision as partner
from scripts.tests.test_gemini_provider import sdk
from doc_loaders.epub_document_loader import EpubDocumentLoader
from doc_loaders.pdf_extraction_contract import PdfExtractionError, PdfExtractionFailureReason
from config.llm_settings import LLMSettings
from config.llm_runtime import ConfiguredLLMProvider, ConfiguredImageTranscriber
from llm.provider_registry import LLMProviderResolver, PROVIDER_REGISTRY
from llm.provider_types import LLMProviderType
from document_structure.document_artifact_repository import DocumentArtifactRepository
from app.preparation_operations import PreparationOperations
from config.storage_namespace_helper import StorageNamespaceHelper
import document_library_routes as library
import document_lifecycle_routes as lifecycle


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    monkeypatch.setattr(socket.socket, 'connect', Mock(side_effect=AssertionError('network forbidden')))


def epub(tmp_path, body='<p>正文 🌊</p>', **kwargs):
    path = tmp_path / '中文 Book.epub'
    path.write_bytes(partner.build_epub_bytes(chapters=[('c.xhtml', body)], **kwargs))
    return path


@pytest.mark.parametrize('body', [
    '<div hidden><img src="x.png"></div><p>正文 🌊</p>',
    '<p hidden>secret<br>hidden</p><p>正文 🌊</p>',
    '<input hidden><p>正文 🌊</p>',
    '<head><meta charset="utf-8"><title>Hidden</title></head><p>正文 🌊</p>',
])
def test_hidden_void_elements_do_not_swallow_visible_text(tmp_path, body):
    path = epub(tmp_path, body)
    assert EpubDocumentLoader(tmp_path).load(path.name) == '正文 🌊'


XHTML_DOCTYPE = '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" "http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">'


def declared_spine(tmp_path, declaration, encoding='utf-8'):
    html = (f'<?xml version="1.0" encoding="{encoding}"?>{declaration}'
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Not body</title></head>'
            '<body><p>第一段 🌊 &amp; café</p><p>第二段 &#x4E2D;</p></body></html>')
    path = epub(tmp_path, html)
    if encoding != 'utf-8':
        with zipfile.ZipFile(path) as source:
            entries = [(entry, source.read(entry)) for entry in source.infolist()]
        with zipfile.ZipFile(path, 'w') as target:
            for entry, content in entries:
                target.writestr(entry, html.encode(encoding) if entry.filename == 'OEBPS/c.xhtml' else content)
    return path


@pytest.mark.parametrize('declaration,encoding,mode,version', [
    ('<!DOCTYPE html>', 'utf-8', 'native', 'epub-opf-xhtml-v3'),
    (XHTML_DOCTYPE, 'utf-8', 'native', 'epub-opf-xhtml-v3'),
    ("<!doctype\nhtml PUBLIC '-//W3C//DTD XHTML 1.1//EN' 'http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd' >", 'utf-8', 'native', 'epub-opf-xhtml-v3'),
    ('<!DOCTYPE html SYSTEM "about:legacy-compat">', 'utf-8', 'native', 'epub-opf-xhtml-v3'),
    (XHTML_DOCTYPE, 'utf-16', 'native', 'epub-opf-xhtml-v3'),
    (XHTML_DOCTYPE, 'utf-8', 'gemini_vision', 'epub-image-transcription-v4'),
], ids=['html5', 'xhtml11', 'quoted-whitespace', 'system', 'utf16', 'vision-text'])
def test_benign_spine_doctype_preserves_complete_body(tmp_path, declaration, encoding, mode, version):
    path = declared_spine(tmp_path, declaration, encoding)
    original = path.read_bytes()
    port = partner.image_port(lambda *_: pytest.fail('text must not dispatch vision'))
    try:
        session = EpubDocumentLoader(tmp_path, vision_transcriber=port).open_source(path.name, mode=mode)
        result = session.extract().result
        assert result.canonical_text == '第一段 🌊 & café\n\n第二段 中'
        assert result.identity.source_sha256 == sha256(original).hexdigest()
        assert result.identity.extraction_version == version
        assert result.identity.mode == ('image_transcription' if mode == 'gemini_vision' else mode)
        session.verify_source()
    finally:
        port.transcribe_image.assert_not_called()
        assert path.read_bytes() == original


@pytest.mark.parametrize('declaration,encoding', [
    ('<!DOCTYPE html []>', 'utf-8'),
    ('<!DOCTYPE html [<!ENTITY secret "private">]>', 'utf-8'),
    ('<!DOCTYPE html [<!ENTITY secret SYSTEM "file:///must-not-read">]>', 'utf-8'),
    ('<!DOCTYPE html [<!ENTITY secret SYSTEM "https://invalid.example/never-fetch">]>', 'utf-8'),
    ('<!DOCTYPE html [<!ENTITY % remote SYSTEM "https://invalid.example/dtd">%remote;]>', 'utf-8'),
    ('<!ENTITY secret "private">', 'utf-8'),
    ('<!DOCTYPE html [<!ENTITY secret "private">]>', 'utf-16'),
    ('<!DOCTYPE html', 'utf-8'),
    ('<!DOCTYPE html PUBLIC "missing-system-identifier">', 'utf-8'),
    ('<!DOCTYPE html SYSTEM "unterminated>', 'utf-8'),
    ('<!DOCTYPE other>', 'utf-8'),
], ids=['empty-subset', 'internal-entity', 'file-entity', 'https-entity', 'parameter-entity',
        'standalone-entity', 'utf16-entity', 'incomplete', 'missing-system', 'bad-quote', 'wrong-root'])
def test_unsafe_spine_declarations_remain_rejected(tmp_path, declaration, encoding):
    path = declared_spine(tmp_path, declaration, encoding)
    original = path.read_bytes()
    port = partner.image_port(lambda *_: pytest.fail('unsafe spine must not dispatch vision'))
    try:
        with pytest.raises(PdfExtractionError, match='^epub_xml_declaration_forbidden$') as caught:
            EpubDocumentLoader(tmp_path, vision_transcriber=port).extract(path.name, mode='gemini_vision')
        assert caught.value.reason == PdfExtractionFailureReason.EXTRACTION_FAILED
    finally:
        port.transcribe_image.assert_not_called()
        assert path.read_bytes() == original


@pytest.mark.parametrize('external', ['file', 'https'])
def test_spine_external_identifier_is_inert(tmp_path, monkeypatch, external):
    dtd = tmp_path / 'must-not-read.dtd'
    dtd.write_text('<!ENTITY secret "private-dtd-marker">', encoding='utf-8')
    identifier = dtd.as_uri() if external == 'file' else 'https://invalid.example/never-fetch.dtd'
    path = epub(tmp_path, f'<!DOCTYPE html SYSTEM "{identifier}"><p>Before &secret; After &amp; 🌊</p>')
    original = path.read_bytes()
    original_open = Path.open
    reads = []

    def guarded_open(target, *args, **kwargs):
        reads.append(target)
        assert target != dtd, 'external DTD must not be read'
        return original_open(target, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', guarded_open)
    try:
        # Only HTMLParser's built-in character references are decoded. A DTD
        # entity remains literal; the external identifier does not define it.
        assert EpubDocumentLoader(tmp_path).load(path.name) == 'Before &secret; After & 🌊'
    finally:
        assert dtd not in reads
        assert path.read_bytes() == original


@pytest.mark.parametrize('encoding', ['utf-8', 'utf-16', 'utf-16-be'])
@pytest.mark.parametrize('declaration', ['<!DOCTYPE container>', '<!DOCTYPE container [<!ENTITY x "private">]>'])
def test_xml_declarations_rejected_after_decoding(tmp_path, encoding, declaration):
    xml = f'<?xml version="1.0" encoding="{encoding}"?>{declaration}<container/>'
    path = epub(tmp_path, extra_entries={'META-INF/container.xml': xml.encode(encoding)})
    with pytest.raises(PdfExtractionError, match='^epub_xml_declaration_forbidden$'):
        EpubDocumentLoader(tmp_path).load(path.name)


@pytest.mark.parametrize('fault,reason', [('empty','no_text'), ('corrupt','extraction_failed'),
    ('entry_limit','budget_exceeded'), ('member_limit','budget_exceeded'),
    ('missing_spine','extraction_failed'), ('duplicate','extraction_failed')])
def test_archive_incompleteness_is_not_partial_success(tmp_path, fault, reason):
    path = epub(tmp_path, '' if fault == 'empty' else '<p>正文 🌊</p>')
    options = {}
    if fault == 'corrupt': path.write_bytes(b'not a zip')
    if fault == 'entry_limit': options['max_archive_entries'] = 1
    if fault == 'member_limit': options['max_entry_uncompressed_bytes'] = 10
    if fault in {'missing_spine','duplicate'}:
        with zipfile.ZipFile(path) as source:
            items = [(i.filename, source.read(i)) for i in source.infolist()]
        with zipfile.ZipFile(path,'w') as target:
            for name, data in items:
                if fault == 'missing_spine' and name.endswith('c.xhtml'): continue
                target.writestr(name,data)
            if fault == 'duplicate': target.writestr('OEBPS/./c.xhtml',b'<p>Other</p>')
    with pytest.raises(PdfExtractionError) as caught:
        EpubDocumentLoader(tmp_path, **options).load(path.name)
    assert caught.value.reason.value == reason


def test_capture_cache_identity_limits_and_source_revalidation(tmp_path):
    path = epub(tmp_path)
    port = partner.image_port(lambda *_: pytest.fail('no image calls on capture'))
    native = EpubDocumentLoader(tmp_path, vision_transcriber=port).open_source(path.name)
    vision = EpubDocumentLoader(tmp_path, vision_transcriber=port).open_source(path.name, mode='gemini_vision')
    bounded = EpubDocumentLoader(tmp_path, vision_transcriber=port, max_archive_entries=50).open_source(path.name, mode='gemini_vision')
    assert len({native.identity, vision.identity, bounded.identity}) == 3
    native.extract(); native.verify_source()
    path.write_bytes(path.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='source changed'):
        native.verify_source()
    port.transcribe_image.assert_not_called()


@pytest.mark.parametrize('failure', ['success','decorative','blank','refusal','partial','continuation','timeout','429','503'])
def test_real_vision_adapter_once_and_safe_failure(tmp_path, sdk, failure):
    resolver, reply, requests, builds = sdk
    port = ConfiguredImageTranscriber(ConfiguredLLMProvider(resolver))
    path = epub(tmp_path, '<p>Before</p><img src="i.png"><p>After</p>', images={'i.png':(partner.PNG_1X1_BYTES,'image/png')})
    text = {'success':'圖表 🌊','decorative':'[DECORATIVE]','blank':'   '}.get(failure,'private-output')
    reply['body']['steps'][0]['content'] = [{'type':'text','text':text}]
    if failure == 'refusal': reply['body']['steps'][0]['content'] = [{'type':'refusal','refusal':'private-output'}]
    if failure == 'partial': reply['body']['status'] = 'incomplete'
    if failure == 'continuation': reply['body']['continuation_token'] = 'private-continuation'
    if failure == 'timeout':
        import httpx
        reply['error'] = httpx.ReadTimeout
    if failure in {'429','503'}: reply['status'] = int(failure)
    loader = EpubDocumentLoader(tmp_path, vision_transcriber=port)
    session = loader.open_source(path.name, mode='gemini_vision')
    assert not requests and not builds
    if failure in {'success','decorative'}:
        result = session.extract()
        assert result.result.canonical_text == ('Before\n\n圖表 🌊\n\nAfter' if failure=='success' else 'Before\n\nAfter')
    else:
        with pytest.raises(PdfExtractionError) as caught: session.extract()
        assert caught.value.reason is PdfExtractionFailureReason.EXTRACTION_FAILED
        assert str(caught.value) == 'epub_vision_transcription_failed'
    assert len(requests) == 1
    body = json.loads(requests[0].content)
    assert body['model'] == 'gemini-3.5-flash-lite'
    assert body['store'] is False and body['generation_config'] == {'max_output_tokens':8192}
    assert body['input'][0]['type'] == 'user_input'
    assert len(body['input']) == 1 and len(body['input'][0]['content']) == 2
    assert body['input'][0]['content'][1] == {'type':'image','data':base64.b64encode(partner.PNG_1X1_BYTES).decode(),'mime_type':'image/png'}
    assert requests[0].headers['x-goog-api-key'] == 'synthetic-selected-gemini-private'
    provider = resolver.get()
    close = Mock(wraps=provider._client.close)
    provider._client.close = close
    resolver.close(); resolver.close()
    close.assert_called_once_with()
    assert len(builds) == 1


def test_openai_vision_admission_precedes_sdk_and_source_publication(tmp_path, monkeypatch):
    builds = Mock(side_effect=AssertionError('no SDK construction'))
    monkeypatch.setitem(PROVIDER_REGISTRY, LLMProviderType.OPENAI,
        replace(PROVIDER_REGISTRY[LLMProviderType.OPENAI], builder=builds))
    resolver = LLMProviderResolver(LLMSettings.from_environment({'DEEP_READER_LLM_TYPE':'OpenAI','DEEP_READER_LLM_API_KEY':'synthetic-openai'}))
    path = epub(tmp_path); before = path.read_bytes()
    loader = EpubDocumentLoader(tmp_path, vision_transcriber=ConfiguredImageTranscriber(ConfiguredLLMProvider(resolver)))
    assert loader.load(path.name) == '正文 🌊'
    with pytest.raises(PdfExtractionError, match='epub_image_transcription_unavailable'):
        loader.open_source(path.name,mode='gemini_vision')
    assert path.read_bytes()==before; builds.assert_not_called(); resolver.close()


@pytest.fixture
def library_client(tmp_path):
    raw = tmp_path / 'raw'; raw.mkdir()
    repository = create_autospec(DocumentArtifactRepository, instance=True, spec_set=True)
    repository.list_documents.return_value = []
    repository.contains_document.return_value = False
    repository.resolve_document_name.side_effect = lambda name: name
    repository.resolve_document_names.side_effect = lambda names: {n:n for n in names}
    ports = SimpleNamespace(repository=repository, raw_root=raw, derived_root=tmp_path/'derived',
        activity=PreparationOperations(), file_limit=4096,request_limit=8192,
        namespace=lambda name: StorageNamespaceHelper.file_identity(name,tmp_path/'structured',raw_root=raw))
    app = FastAPI(); app.include_router(library.router); app.include_router(lifecycle.router)
    app.dependency_overrides[library.get_library_ports] = lambda:ports
    app.dependency_overrides[lifecycle.get_lifecycle_ports] = lambda:ports
    try:
        with TestClient(app) as client: yield client,ports
    finally:
        app.dependency_overrides.clear()
        repository.delete_document.assert_not_called()


@pytest.mark.parametrize('suffix,mime', [('epub','application/epub+zip'),('txt','text/plain'),('pdf','application/pdf')])
def test_actual_upload_and_catalog_preserve_qualified_siblings(library_client,suffix,mime):
    client,ports=library_client
    name='中文 Same.'+suffix
    for other in {'epub','pdf','txt'}-{suffix}: (ports.raw_root/('中文 Same.'+other)).write_bytes(b'keep')
    response=client.post('/documents/upload',files={'file':(name,b'synthetic',mime)})
    assert response.status_code==201, response.text
    body=response.json(); timestamp=body.pop('uploaded_at')
    assert timestamp
    assert body=={'doc_name':name,'title':'中文 Same','source_filename':name,'source_type':suffix,
        'source_size_bytes':9,'source_hash':sha256(b'synthetic').hexdigest(),'source_status':'uploaded','preparation_status':'not_prepared',
        'conflict_policy':'reject','reason':None}
    assert (ports.raw_root/name).read_bytes()==b'synthetic'
    for other in {'epub','pdf','txt'}-{suffix}: assert (ports.raw_root/('中文 Same.'+other)).read_bytes()==b'keep'
    listing=client.get('/documents').json()
    assert listing=={'items':[{'doc_name':'中文 Same.'+s,'title':'中文 Same','source':'raw.'+s} for s in ['epub','pdf','txt']], 'query':None,'total':3}


def test_epub_delete_preflight_keeps_other_sources(library_client):
    client,ports=library_client
    for suffix in ['epub','pdf','txt']: (ports.raw_root/('Book.'+suffix)).write_bytes(suffix.encode())
    ports.repository.get_backup_delete_token.return_value='a'*64
    before={p.name:p.read_bytes() for p in ports.raw_root.iterdir()}
    response=client.post('/documents/lifecycle/delete',json={'doc_name':'Book.epub','action':'delete',
        'confirm':True,'expected_backup_token':'b'*64})
    assert response.status_code==409
    assert response.json()=={'doc_name':'Book.epub','action':'delete','status':'conflict','reason':'conflict',
        'source_affected':False,'structured_artifacts_affected':False,'derived_resources_affected':False,
        'archived':None,'deleted':False,'recovery_required':False,'operation_id':None,'new_doc_name':None}
    assert {p.name:p.read_bytes() for p in ports.raw_root.iterdir() if p.is_file() and not p.name.startswith('.')}==before
    ports.repository.get_backup_delete_token.assert_called_once_with('Book.epub',raw_root=ports.raw_root,derived_root=ports.derived_root)


@pytest.mark.parametrize('encoding', ['utf-16','utf-16-be'])
def test_valid_utf16_container_is_accepted(tmp_path, encoding):
    xml = f'<?xml version="1.0" encoding="{encoding}"?><container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>'
    path=epub(tmp_path, extra_entries={'META-INF/container.xml':xml.encode(encoding)})
    assert EpubDocumentLoader(tmp_path).load(path.name)=='正文 🌊'


from scripts.tests import test_preparation_api as prep_fixture
preparation_api = prep_fixture.preparation_api


@pytest.mark.parametrize('endpoint,mode', [('prepare','native'),('prepare-task-layout','image_transcription')])
def test_current_preparation_router_forwards_epub_and_proves_provenance(preparation_api,monkeypatch,endpoint,mode):
    monkeypatch.setattr(prep_fixture,'DOC','Prepared.epub')
    c=preparation_api(asset_changes={'requested_pdf_extraction_mode':'fast',
        'effective_pdf_extraction_mode':None,'pdf_extraction_provenance':'not_applicable',
        'requested_epub_extraction_mode':mode,'effective_epub_extraction_mode':mode,'epub_extraction_provenance':'applied'})
    response=c.client.post('/documents/'+endpoint,json={'doc_name':'Prepared.epub','epub_extraction_mode':mode})
    assert response.status_code==200, response.text
    expected=prep_fixture.expected_preparation() if endpoint=='prepare' else prep_fixture.expected_layout(False)
    expected['pdf_extraction']={'requested_mode':'fast','effective_mode':None,'provenance':'not_applicable'}
    expected['epub_extraction']={'requested_mode':mode,'effective_mode':mode,'provenance':'applied'}
    assert response.json()==expected
    c.pipeline.prepare.assert_called_once_with(doc_name='Prepared.epub',force_rebuild=False,mode='base',
        structured_parser_mode='common',pdf_extraction_mode='fast',epub_extraction_mode=mode,
        toc_hint='auto',enhancement_intent='restore_source')


def test_current_router_vision_unavailable_preserves_failed_activity(preparation_api,monkeypatch):
    monkeypatch.setattr(prep_fixture,'DOC','Prepared.epub')
    c=preparation_api(prepare_error=PdfExtractionError(PdfExtractionFailureReason.ENGINE_UNAVAILABLE,'epub_image_transcription_unavailable'))
    response=c.client.post('/documents/prepare-task-layout',json={'doc_name':'Prepared.epub','epub_extraction_mode':'gemini_vision'})
    assert response.status_code==503
    assert response.json()=={'doc_name':'Prepared.epub','reason':'engine_unavailable','detail':'epub_image_transcription_unavailable',
        'pdf_extraction':{'requested_mode':'fast','effective_mode':None,'provenance':'unknown'},
        'epub_extraction':{'requested_mode':'image_transcription','effective_mode':None,'provenance':'unknown'}}
    assert c.pipeline.prepare.call_count==1 and not c.repository.mock_calls
    assert c.activity.snapshot()['Prepared.epub']=='failed'


@pytest.mark.parametrize("reference", ["https://invalid.example/private.png", "data:image/png;base64,AA=="])
def test_external_images_are_not_silently_dropped_in_vision(tmp_path, reference):
    path = epub(tmp_path, f'<p>正文 🌊</p><img src="{reference}">')
    port = partner.image_port(lambda *_: pytest.fail("external image dispatch forbidden"))
    loader = EpubDocumentLoader(tmp_path, vision_transcriber=port)
    assert loader.load(path.name) == "正文 🌊"
    with pytest.raises(PdfExtractionError, match="^epub_image_missing_or_unsupported$"):
        loader.open_source(path.name, mode="gemini_vision").extract()
    port.transcribe_image.assert_not_called()


# Reuse only the external-memory fixture, not another test class/case.
from scripts.tests.test_llm_resource_lifecycle import runtime, MemoryAdapter


def test_formal_container_image_port_keeps_selected_lifetime(runtime, monkeypatch):
    create, adapters, keys, events = runtime
    calls = []
    def transcribe(self, data, mime):
        assert self.close_count == 0
        calls.append((self, data, mime))
        return "fixed image text"
    monkeypatch.setattr(MemoryAdapter, "transcribe_image", transcribe)
    container = create(LLMProviderType.GEMINI)
    loader = container.document_loader_factory().epub_loader
    port = loader._vision_transcriber
    for lifetime in range(2):
        if lifetime:
            container.llm_provider()
        assert port.model_name == "gemini-3.5-flash-lite"
        assert len(adapters) == lifetime  # Capability admission itself is lazy.
        assert port.transcribe_image(b"fixed", "image/png") == "fixed image text"
        assert calls[-1] == (adapters[-1], b"fixed", "image/png")
        assert container.document_language_detector().llm_provider.resolver is port.provider.resolver
        container.shutdown_resources()
        container.shutdown_resources()
        from llm.provider_types import ProviderConfigurationError
        with pytest.raises(ProviderConfigurationError, match="provider_closed"):
            port.transcribe_image(b"fixed", "image/png")
    assert keys == ["synthetic-original", "synthetic-original"]
    assert [a.close_count for a in adapters] == [1, 1]


def test_corrupt_member_crc_is_a_safe_failure(tmp_path):
    path = epub(tmp_path, "<p>PRIVATE_MEMBER_TEXT</p>")
    with zipfile.ZipFile(path) as source:
        entries = [(info.filename, source.read(info)) for info in source.infolist()]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as target:
        for name, value in entries:
            target.writestr(name, value)
    data = path.read_bytes()
    assert data.count(b"PRIVATE_MEMBER_TEXT") == 1
    path.write_bytes(data.replace(b"PRIVATE_MEMBER_TEXT", b"PRIVATE_MEMBER_FAIL"))
    with pytest.raises(PdfExtractionError, match="^epub_member_read_failed$"):
        EpubDocumentLoader(tmp_path).load(path.name)
