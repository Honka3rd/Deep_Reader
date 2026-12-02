"""Comprehensive regression suite for EpubDocumentLoader and Gemini multimodal extraction."""

from __future__ import annotations

import base64
from dataclasses import replace
import hashlib
import inspect
import io
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for candidate in (str(PROJECT_ROOT), str(SCRIPTS_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)


class _FallbackModule(ModuleType):
    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return MagicMock()


def _install_host_fallbacks_if_missing() -> None:
    """Allow running outside Docker when optional non-Gemini packages are absent."""
    optional_modules = {
        "faiss": {},
        "pypdf": {},
        "PIL": {},
        "PIL.Image": {},
        "fontTools": {},
        "fontTools.ttLib": {},
        "openai": {"APIConnectionError": ConnectionError},
        "llama_index": {},
        "llama_index.core": {},
        "llama_index.core.schema": {},
        "llama_index.core.node_parser": {},
        "llama_index.llms": {},
        "llama_index.llms.openai": {},
        "llama_index.llms.openai.responses": {},
        "llama_index.embeddings": {},
        "llama_index.embeddings.openai": {},
    }
    for mod_name, attrs in optional_modules.items():
        try:
            __import__(mod_name)
        except ModuleNotFoundError:
            stub = _FallbackModule(mod_name)
            for key, value in attrs.items():
                setattr(stub, key, value)
            sys.modules[mod_name] = stub


_install_host_fallbacks_if_missing()

from api_schemas import (  # noqa: E402
    DOCUMENT_SOURCE_TYPES,
    DocumentManagementItemResponse,
    DocumentUploadResponse,
    EpubExtractionMetadataResponse,
    PrepareDocumentRequest,
    PrepareDocumentResponse,
    PrepareTaskLayoutRequest,
)
from app.document_rename import DocumentRename, RenameRecoveryRequired  # noqa: E402
from config.faiss_storage_config import FaissStorageConfig  # noqa: E402
from config.storage_namespace_helper import StorageNamespaceHelper  # noqa: E402
from config.structured_document_storage_config import StructuredDocumentStorageConfig  # noqa: E402
from db.postgres_structured_document_store import PostgresStructuredDocumentStore  # noqa: E402
from doc_loaders.document_loader_factory import DocumentLoaderFactory  # noqa: E402
from doc_loaders.epub_document_loader import (  # noqa: E402
    EpubDocumentLoader,
    _GeminiInteractionsVisionTranscriber,
)
from doc_loaders.epub_extraction_contract import (  # noqa: E402
    EpubExtractionMode,
    resolve_epub_gemini_model,
)
from doc_loaders.pdf_document_loader import PdfDocumentLoader  # noqa: E402
from doc_loaders.pdf_extraction_contract import (  # noqa: E402
    PdfExtractionError,
    PdfExtractionFailureReason,
    PdfExtractionMode,
    PdfExtractionProvenance,
)
from doc_loaders.text_document_loader import TextDocumentLoader  # noqa: E402
from document_preparation.document_preparation_pipeline import DocumentPreparationPipeline  # noqa: E402
from document_structure.structured_document_artifact_repository import (  # noqa: E402
    StructuredDocumentArtifactRepository,
)
from document_structure.structured_document_builder import StructuredDocumentBuilder  # noqa: E402
from document_structure.structured_document_store import StructuredDocumentStore  # noqa: E402
from language.document_language_detector import DocumentLanguageDetector  # noqa: E402
from shared.document_name import document_name  # noqa: E402
from test_loader_boundary import LoaderBoundaryTests  # noqa: E402, F401

PNG_1X1_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def build_epub_bytes(
    *,
    chapters: list[tuple[str, str]],
    images: dict[str, tuple[bytes, str]] | None = None,
    opf_dir: str = "OEBPS",
    include_ncx: bool = True,
    extra_entries: dict[str, bytes] | None = None,
) -> bytes:
    """Build a valid in-memory EPUB archive for deterministic testing."""
    buf = io.BytesIO()
    images = images or {}
    extra_entries = extra_entries or {}
    opf_path = f"{opf_dir}/content.opf" if opf_dir else "content.opf"
    prefix = f"{opf_dir}/" if opf_dir else ""

    manifest_lines: list[str] = []
    spine_lines: list[str] = []
    for idx, (href, _) in enumerate(chapters):
        item_id = f"chap_{idx}"
        manifest_lines.append(
            f'<item id="{item_id}" href="{href}" media-type="application/xhtml+xml"/>'
        )
        spine_lines.append(f'<itemref idref="{item_id}"/>')

    for idx, (img_href, (_, mime)) in enumerate(images.items()):
        manifest_lines.append(
            f'<item id="img_{idx}" href="{img_href}" media-type="{mime}"/>'
        )

    if include_ncx:
        manifest_lines.append(
            '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
        )

    toc_attr = ' toc="ncx"' if include_ncx else ""
    opf_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="uid">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        "    <dc:title>Sample EPUB</dc:title>\n"
        "    <dc:language>en</dc:language>\n"
        "  </metadata>\n"
        f"  <manifest>{''.join(manifest_lines)}</manifest>\n"
        f"  <spine{toc_attr}>{''.join(spine_lines)}</spine>\n"
        "</package>"
    ).encode("utf-8")

    container_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        "  <rootfiles>\n"
        f'    <rootfile full-path="{opf_path}" media-type="application/oebps-package+xml"/>\n'
        "  </rootfiles>\n"
        "</container>"
    ).encode("utf-8")

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        if "META-INF/container.xml" not in extra_entries:
            zf.writestr("META-INF/container.xml", container_xml)
        if opf_path not in extra_entries:
            zf.writestr(opf_path, opf_xml)
        if include_ncx:
            nav_points = "".join(
                f'<navPoint id="np_{i}" playOrder="{i + 1}">'
                f"<navLabel><text>Chapter {i + 1}</text></navLabel>"
                f'<content src="{href}"/></navPoint>'
                for i, (href, _) in enumerate(chapters)
            )
            ncx_xml = (
                '<?xml version="1.0" encoding="utf-8"?>\n'
                '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
                f"  <navMap>{nav_points}</navMap>\n"
                "</ncx>"
            ).encode("utf-8")
            zf.writestr(f"{prefix}toc.ncx", ncx_xml)
        for href, html in chapters:
            decoded_href = href.replace("%20", " ")
            zf.writestr(f"{prefix}{decoded_href}", html.encode("utf-8"))
        for img_href, (img_bytes, _) in images.items():
            decoded_img = img_href.replace("%20", " ")
            zf.writestr(f"{prefix}{decoded_img}", img_bytes)
        for member_name, payload in extra_entries.items():
            zf.writestr(member_name, payload)
    return buf.getvalue()


class EpubLoaderAndGeminiVisionTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root_dir = Path(temp.name)
        self.raw_dir = self.root_dir / "raw"
        self.structured_dir = self.root_dir / "structured"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.structured_dir.mkdir(parents=True, exist_ok=True)

    def test_native_epub_extracts_spine_in_order_and_strips_ignored_markup(self) -> None:
        epub_bytes = build_epub_bytes(
            chapters=[
                (
                    "Text/Chapter%201.xhtml",
                    "<html><head><title>Ignored Title</title><style>body{color:red}</style></head>"
                    "<body><h1>Chapter 1: Arrival</h1>"
                    "<script>window.evil=1;</script>"
                    "<p hidden>Hidden note</p>"
                    "<p>First &amp; foremost paragraph.</p></body></html>",
                ),
                (
                    "Text/Chapter_2.xhtml",
                    "<html><body><h1>Chapter 2: Departure</h1>"
                    "<p aria-hidden='true'>Screen reader hidden</p>"
                    "<p>Second chapter body text.</p></body></html>",
                ),
            ]
        )
        epub_path = self.raw_dir / "Voyage.epub"
        epub_path.write_bytes(epub_bytes)

        loader = EpubDocumentLoader(base_dir=self.raw_dir)
        session = loader.open_source("Voyage.epub")
        self.assertEqual(session.identity.source_format, "epub")
        self.assertEqual(session.identity.mode, "native")

        artifact = session.extract()
        text = artifact.result.canonical_text
        self.assertIn("Chapter 1: Arrival\n\nFirst & foremost paragraph.", text)
        self.assertIn("Chapter 2: Departure\n\nSecond chapter body text.", text)
        self.assertLess(text.index("Chapter 1"), text.index("Chapter 2"))
        for forbidden in ("Ignored Title", "window.evil", "Hidden note", "Screen reader hidden"):
            self.assertNotIn(forbidden, text)
        self.assertEqual(
            artifact.storage_metadata["epub_metadata"],
            {
                "mode": "native",
                "spine_item_count": 2,
                "toc_entry_count": 2,
                "referenced_image_count": 0,
                "transcribed_image_count": 0,
            },
        )

    def test_scanned_image_only_epub_fails_in_native_and_succeeds_in_gemini_vision(self) -> None:
        epub_bytes = build_epub_bytes(
            chapters=[
                (
                    "Pages/page1.xhtml",
                    '<html><body><div><img src="../Images/scan1.png" alt="scan"/></div></body></html>',
                ),
                (
                    "Pages/page2.xhtml",
                    '<html><body><img src="../Images/divider.png"/><p>Closing note.</p>'
                    '<img src="../Images/scan1.png"/></body></html>',
                ),
            ],
            images={
                "Images/scan1.png": (PNG_1X1_BYTES, "image/png"),
                "Images/divider.png": (PNG_1X1_BYTES + b"\x00", "image/png"),
            },
        )
        image_only_bytes = build_epub_bytes(
            chapters=[
                ("Pages/p1.xhtml", '<html><body><img src="../Images/scan1.png"/></body></html>')
            ],
            images={"Images/scan1.png": (PNG_1X1_BYTES, "image/png")},
        )
        (self.raw_dir / "ImageOnly.epub").write_bytes(image_only_bytes)
        (self.raw_dir / "MixedScan.epub").write_bytes(epub_bytes)

        native_loader = EpubDocumentLoader(base_dir=self.raw_dir)
        with self.assertRaises(PdfExtractionError) as ctx:
            native_loader.extract("ImageOnly.epub", mode="native")
        self.assertEqual(ctx.exception.reason, PdfExtractionFailureReason.NO_TEXT)
        self.assertIn("gemini_vision", str(ctx.exception))

        calls: list[tuple[bytes, str]] = []

        def fake_transcriber(img_bytes: bytes, mime_type: str) -> str:
            calls.append((img_bytes, mime_type))
            if img_bytes == PNG_1X1_BYTES:
                return "Chapter 1: Scanned Plate\n\nRecovered text from Gemini Vision."
            return ""

        vision_loader = EpubDocumentLoader(
            base_dir=self.raw_dir,
            gemini_model="gemini-4-hydrogen",
            vision_transcriber=fake_transcriber,
        )
        session = vision_loader.open_source("MixedScan.epub", mode=EpubExtractionMode.GEMINI_VISION)
        self.assertEqual(len(calls), 0, "open_source must remain lazy before extract()")
        artifact = session.extract()
        # Repeated scan1.png must only be transcribed once per pass.
        self.assertEqual(len(calls), 2)
        self.assertIn("Recovered text from Gemini Vision.", artifact.result.canonical_text)
        self.assertIn("Closing note.", artifact.result.canonical_text)
        self.assertEqual(
            artifact.storage_metadata["epub_metadata"]["transcribed_image_count"],
            1,
        )
        self.assertEqual(
            artifact.storage_metadata["epub_metadata"]["vision_model"],
            "gemini-4-hydrogen",
        )

    def test_gemini_interactions_transcriber_contract_and_missing_key_guard(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "DEEP_READER_GEMINI_API_KEY": ""}, clear=False):
            transcriber = _GeminiInteractionsVisionTranscriber(model="gemini-3.5-flash-lite")
            with self.assertRaises(PdfExtractionError) as missing_err:
                transcriber.transcribe_image(PNG_1X1_BYTES, "image/png")
            self.assertEqual(missing_err.exception.reason, PdfExtractionFailureReason.ENGINE_UNAVAILABLE)

        mock_client = MagicMock()
        mock_client.interactions.create.return_value = SimpleNamespace(
            output_text="Diagram Title\n\n Node A -> Node B "
        )
        with patch("google.genai.Client", return_value=mock_client) as client_cls:
            transcriber = _GeminiInteractionsVisionTranscriber(
                model="gemini-3.5-flash-lite",
                api_key="test-key-not-logged",
            )
            extracted = transcriber.transcribe_image(PNG_1X1_BYTES, "image/png")
            self.assertEqual(extracted, "Diagram Title\n\n Node A -> Node B")
            client_cls.assert_called_once_with(api_key="test-key-not-logged")
            _, kwargs = mock_client.interactions.create.call_args
            self.assertEqual(kwargs["model"], "gemini-3.5-flash-lite")
            self.assertIs(kwargs["store"], False)
            self.assertEqual(kwargs["generation_config"], {"max_output_tokens": 2048})
            self.assertNotIn("temperature", kwargs["generation_config"])
            self.assertEqual(kwargs["input"][1]["type"], "image")
            self.assertEqual(kwargs["input"][1]["mime_type"], "image/png")
            self.assertEqual(
                kwargs["input"][1]["data"],
                base64.b64encode(PNG_1X1_BYTES).decode("utf-8"),
            )

        # Decorative sentinel outputs empty string rather than polluting book text.
        mock_client.interactions.create.return_value = SimpleNamespace(output_text="[DECORATIVE]")
        with patch("google.genai.Client", return_value=mock_client):
            transcriber = _GeminiInteractionsVisionTranscriber(
                model="gemini-3.5-flash-lite",
                api_key="test-key",
            )
            self.assertEqual(transcriber.transcribe_image(PNG_1X1_BYTES, "image/png"), "")

        # Provider runtime failure maps to typed EXTRACTION_FAILED
        mock_client.interactions.create.side_effect = RuntimeError("upstream timeout")
        with patch("google.genai.Client", return_value=mock_client):
            transcriber = _GeminiInteractionsVisionTranscriber(
                model="gemini-3.5-flash-lite",
                api_key="test-key",
            )
            with self.assertRaises(PdfExtractionError) as fail_err:
                transcriber.transcribe_image(PNG_1X1_BYTES, "image/png")
            self.assertEqual(fail_err.exception.reason, PdfExtractionFailureReason.EXTRACTION_FAILED)

    def test_deprecated_gemini_models_are_rejected(self) -> None:
        for legacy in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-pro"):
            with self.assertRaisesRegex(ValueError, "Deprecated Gemini model"):
                resolve_epub_gemini_model(legacy)
        self.assertEqual(resolve_epub_gemini_model("gemini-4-hydrogen"), "gemini-4-hydrogen")

    def test_archive_and_xml_security_bounds_fail_closed(self) -> None:
        # 1. Path traversal in ZIP entry
        traversal_buf = io.BytesIO()
        with zipfile.ZipFile(traversal_buf, "w") as zf:
            zf.writestr("../escape.txt", b"bad")
        (self.raw_dir / "Traversal.epub").write_bytes(traversal_buf.getvalue())
        loader = EpubDocumentLoader(base_dir=self.raw_dir)
        with self.assertRaises(PdfExtractionError) as err1:
            loader.extract("Traversal.epub")
        self.assertEqual(err1.exception.reason, PdfExtractionFailureReason.EXTRACTION_FAILED)

        # 2. XML entity expansion (billion laughs guard)
        entity_epub = build_epub_bytes(
            chapters=[("c1.xhtml", "<html><body><p>Hello</p></body></html>")],
            extra_entries={
                "META-INF/container.xml": (
                    b'<?xml version="1.0"?>'
                    b'<!DOCTYPE container [<!ENTITY lol "lol">]>'
                    b"<container/>"
                )
            },
        )
        (self.raw_dir / "Entity.epub").write_bytes(entity_epub)
        with self.assertRaises(PdfExtractionError) as err2:
            loader.extract("Entity.epub")
        self.assertIn("entity", str(err2.exception).lower())

        # 3. Uncompressed byte cap (ZIP bomb guard)
        small_cap_loader = EpubDocumentLoader(
            base_dir=self.raw_dir,
            max_total_uncompressed_bytes=200,
        )
        normal_epub = build_epub_bytes(
            chapters=[("c1.xhtml", "<html><body><p>" + ("A" * 500) + "</p></body></html>")]
        )
        (self.raw_dir / "Bomb.epub").write_bytes(normal_epub)
        with self.assertRaises(PdfExtractionError) as err3:
            small_cap_loader.extract("Bomb.epub")
        self.assertEqual(err3.exception.reason, PdfExtractionFailureReason.BUDGET_EXCEEDED)

        # 4. Vision image count budget enforced before any paid call
        two_img_epub = build_epub_bytes(
            chapters=[
                (
                    "c1.xhtml",
                    '<html><body><img src="i1.png"/><img src="i2.png"/><p>Text</p></body></html>',
                )
            ],
            images={
                "i1.png": (PNG_1X1_BYTES, "image/png"),
                "i2.png": (PNG_1X1_BYTES + b"\x01", "image/png"),
            },
        )
        (self.raw_dir / "TooManyImgs.epub").write_bytes(two_img_epub)
        transcriber_spy = Mock(side_effect=AssertionError("must not call Gemini over budget"))
        capped_vision = EpubDocumentLoader(
            base_dir=self.raw_dir,
            max_vision_images=1,
            vision_transcriber=transcriber_spy,
        )
        with self.assertRaises(PdfExtractionError) as err4:
            capped_vision.extract("TooManyImgs.epub", mode="gemini_vision")
        self.assertEqual(err4.exception.reason, PdfExtractionFailureReason.BUDGET_EXCEEDED)
        transcriber_spy.assert_not_called()

    def test_factory_and_cross_loader_mode_boundaries(self) -> None:
        epub_bytes = build_epub_bytes(
            chapters=[("c1.xhtml", "<html><body><h1>Title</h1><p>Body</p></body></html>")]
        )
        (self.raw_dir / "Novel.epub").write_bytes(epub_bytes)
        (self.raw_dir / "Report.pdf").write_bytes(b"%PDF-1.4 minimal")
        factory = DocumentLoaderFactory(base_dir=self.raw_dir)
        self.assertIsInstance(factory.get("Novel.epub"), EpubDocumentLoader)
        self.assertIsInstance(factory.get("Novel"), EpubDocumentLoader)

        # Coexisting Novel.txt + Novel.epub rejects bare stem as ambiguous
        (self.raw_dir / "Novel.txt").write_text("Plain text sibling", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "source_ambiguous"):
            factory.get("Novel")

        # Cross-format mode isolation
        for invalid_epub_mode in ("ocr", "auto"):
            with self.assertRaises(PdfExtractionError) as epub_err:
                factory.epub_loader.open_source("Novel.epub", mode=invalid_epub_mode)
            self.assertEqual(epub_err.exception.reason, PdfExtractionFailureReason.MODE_NOT_APPLICABLE)

        txt_loader = TextDocumentLoader(base_dir=self.raw_dir)
        pdf_loader = PdfDocumentLoader(base_dir=self.raw_dir)
        for epub_mode in (EpubExtractionMode.NATIVE, EpubExtractionMode.GEMINI_VISION):
            with self.assertRaises(PdfExtractionError) as txt_err:
                txt_loader.open_source("Novel.txt", mode=epub_mode)
            self.assertEqual(txt_err.exception.reason, PdfExtractionFailureReason.MODE_NOT_APPLICABLE)
            with self.assertRaises(PdfExtractionError) as pdf_err:
                pdf_loader.open_source("Report.pdf", mode=epub_mode)
            self.assertEqual(pdf_err.exception.reason, PdfExtractionFailureReason.MODE_NOT_APPLICABLE)

    def test_preparation_pipeline_cold_warm_and_mode_switch_cache_isolation(self) -> None:
        epub_bytes = build_epub_bytes(
            chapters=[
                (
                    "Text/ch1.xhtml",
                    "<html><body><h1>Chapter 1</h1><p>English narrative text for chapter one.</p>"
                    '<img src="../Images/plate.png"/></body></html>',
                ),
                (
                    "Text/ch2.xhtml",
                    "<html><body><h1>Chapter 2</h1><p>Continuation of the English narrative.</p></body></html>",
                ),
            ],
            images={"Images/plate.png": (PNG_1X1_BYTES, "image/png")},
        )
        (self.raw_dir / "Illustrated.epub").write_bytes(epub_bytes)

        vision_calls: list[int] = []

        def vision_stub(data: bytes, mime: str) -> str:
            _ = (data, mime)
            vision_calls.append(1)
            return "Figure 1: Transcribed caption from Gemini Vision."

        factory = DocumentLoaderFactory(base_dir=self.raw_dir)
        factory.epub_loader = EpubDocumentLoader(
            base_dir=self.raw_dir,
            vision_transcriber=vision_stub,
        )
        store = StructuredDocumentStore()
        detector = MagicMock(spec=DocumentLanguageDetector)
        detector.detect.return_value = "en"
        builder = StructuredDocumentBuilder(
            section_splitter_selector=StructuredDocumentBuilder._build_default_selector()
            if hasattr(StructuredDocumentBuilder, "_build_default_selector")
            else None
        ) if False else None
        from document_structure.section_splitter import CommonSectionSplitter
        from document_structure.section_splitter_selector import SectionSplitterSelector
        splitter_selector = SectionSplitterSelector(
            common_splitter=CommonSectionSplitter(),
            llm_splitter=MagicMock(),
        )
        pipeline = DocumentPreparationPipeline(
            loader_factory=factory,
            language_detector=detector,
            structured_document_builder=StructuredDocumentBuilder(
                section_splitter_selector=splitter_selector
            ),
            structured_document_store=store,
            node_provider=MagicMock(),
            faiss_index_builder=MagicMock(),
            faiss_index_store=MagicMock(),
            fingerprint_handler=MagicMock(),
            profile_builder=MagicMock(),
            profile_store=MagicMock(),
            bundle_provider=MagicMock(),
            profile_guard_factory=lambda **_: MagicMock(),
        )
        pipeline._structured_config = lambda namespace: StructuredDocumentStorageConfig(
            namespace,
            base_dir=str(self.structured_dir),
            identity_resolver=lambda n: n,
        )
        pipeline._prepare_profile = Mock(return_value=(True, None))

        # 1. Cold native preparation: 0 Gemini calls, structure persisted
        cold_native = pipeline.prepare("Illustrated.epub", mode="base")
        self.assertTrue(cold_native.structured_document_ready, cold_native.errors)
        self.assertEqual(cold_native.effective_epub_extraction_mode, EpubExtractionMode.NATIVE)
        self.assertEqual(cold_native.epub_extraction_provenance, PdfExtractionProvenance.APPLIED)
        self.assertEqual(cold_native.pdf_extraction_provenance, PdfExtractionProvenance.NOT_APPLICABLE)
        self.assertEqual(len(vision_calls), 0)

        # 2. Warm native preparation: cache hit, 0 profile calls, 0 extractions
        pipeline._prepare_profile.reset_mock()
        warm_native = pipeline.prepare("Illustrated.epub", mode="base")
        self.assertTrue(warm_native.structured_document_ready, warm_native.errors)
        self.assertEqual(warm_native.effective_epub_extraction_mode, EpubExtractionMode.NATIVE)
        self.assertEqual(warm_native.epub_extraction_provenance, PdfExtractionProvenance.REUSED)
        pipeline._prepare_profile.assert_not_called()

        # 3. Explicit gemini_vision mode: misses native cache, calls Gemini once
        cold_vision = pipeline.prepare(
            "Illustrated.epub",
            mode="base",
            epub_extraction_mode=EpubExtractionMode.GEMINI_VISION,
        )
        self.assertTrue(cold_vision.structured_document_ready, cold_vision.errors)
        self.assertEqual(cold_vision.effective_epub_extraction_mode, EpubExtractionMode.GEMINI_VISION)
        self.assertEqual(cold_vision.epub_extraction_provenance, PdfExtractionProvenance.APPLIED)
        self.assertEqual(len(vision_calls), 1)
        saved_doc = store.load(pipeline._structured_config("Illustrated.epub"))
        self.assertIn("Figure 1: Transcribed caption from Gemini Vision.", saved_doc.raw_text)

        # 4. Warm gemini_vision mode: cache hit, zero extra Gemini calls!
        warm_vision = pipeline.prepare(
            "Illustrated.epub",
            mode="base",
            epub_extraction_mode=EpubExtractionMode.GEMINI_VISION,
        )
        self.assertTrue(warm_vision.structured_document_ready, warm_vision.errors)
        self.assertEqual(warm_vision.effective_epub_extraction_mode, EpubExtractionMode.GEMINI_VISION)
        self.assertEqual(warm_vision.epub_extraction_provenance, PdfExtractionProvenance.REUSED)
        self.assertEqual(len(vision_calls), 1)

        # 5. Pipeline source-inspection boundary remains clean
        pipeline_src = inspect.getsource(DocumentPreparationPipeline)
        for forbidden in (
            "PdfDocumentLoader",
            "TextDocumentLoader",
            "EpubDocumentLoader",
            "source_format ==",
            "source_format !=",
        ):
            self.assertNotIn(forbidden, pipeline_src)

    def test_namespaces_rename_journal_schemas_and_sql_suffix_contracts(self) -> None:
        # shared.document_name
        self.assertEqual(document_name("My Book.epub"), "My Book.epub")
        for invalid in (".epub", "..epub", " .epub "):
            with self.assertRaisesRegex(ValueError, "invalid_document_name"):
                document_name(invalid)

        # StorageNamespaceHelper + storage configs + file repository
        self.assertIn(".epub", StorageNamespaceHelper.DEFAULT_EXTENSIONS)
        self.assertIn(".epub", FaissStorageConfig._NAMESPACE_EXTENSIONS)
        self.assertIn(".epub", StructuredDocumentStorageConfig._NAMESPACE_EXTENSIONS)
        self.assertIn(".epub", StructuredDocumentArtifactRepository._NAMESPACE_EXTENSIONS)
        self.assertEqual(StorageNamespaceHelper.stem("Classic.epub"), "Classic")

        # DocumentRename accepts .epub raw moves and still rejects .exe
        fake_repo = MagicMock()
        fake_repo.lifecycle_storage_identity = "test-file-store"
        coordinator = DocumentRename(
            repository=fake_repo,
            raw_root=self.raw_dir,
            derived_root=self.root_dir / "faiss",
        )
        valid_record = {
            "version": 3,
            "scope": coordinator.scope,
            "operation_id": "a" * 32,
            "command_id": "b" * 32,
            "old": "Old.epub",
            "new": "New.epub",
            "epoch": None,
            "source_token": "d" * 64,
            "result_token": None,
            "file_generations": ["c" * 32, None],
            "moves": [
                {
                    "kind": "raw",
                    "source": "Old.epub",
                    "target": "New.epub",
                    "fingerprint": hashlib.sha256(b"x").hexdigest(),
                    "identity": [1, 2, 3, 4, 5],
                    "stage": "planned",
                    "destination_stat": None,
                }
            ],
        }
        coordinator._validate_record(valid_record, "Old.epub", "New.epub")

        bad_record = {
            **valid_record,
            "old": "Old.exe",
            "new": "New.exe",
            "moves": [{**valid_record["moves"][0], "source": "Old.exe", "target": "New.exe"}],
        }
        with self.assertRaises(RenameRecoveryRequired):
            coordinator._validate_record(bad_record, "Old.exe", "New.exe")

        # API schemas: PdfExtractionMode unchanged; epub supported
        self.assertEqual([m.value for m in PdfExtractionMode], ["fast", "ocr", "auto"])
        self.assertIn("epub", DOCUMENT_SOURCE_TYPES)

        item = DocumentManagementItemResponse(
            doc_name="Classic.epub",
            source="raw.epub",
            source_type="epub",
            source_status="available",
            preparation_status="not_prepared",
        )
        self.assertEqual(item.source_type, "epub")

        upload_resp = DocumentUploadResponse(
            doc_name="Classic.epub",
            source_filename="Classic.epub",
            source_type="epub",
            source_size_bytes=1024,
            source_status="uploaded",
        )
        self.assertEqual(upload_resp.source_type, "epub")

        prep_req = PrepareDocumentRequest(
            doc_name="Classic.epub",
            epub_extraction_mode=EpubExtractionMode.GEMINI_VISION,
        )
        self.assertEqual(prep_req.epub_extraction_mode, EpubExtractionMode.GEMINI_VISION)

        with self.assertRaisesRegex(ValueError, "cannot combine explicit pdf_extraction_mode"):
            PrepareDocumentRequest(
                doc_name="Classic.epub",
                pdf_extraction_mode=PdfExtractionMode.OCR,
                epub_extraction_mode=EpubExtractionMode.GEMINI_VISION,
            )
        with self.assertRaisesRegex(ValueError, "cannot combine explicit pdf_extraction_mode"):
            PrepareTaskLayoutRequest(
                doc_name="Classic.epub",
                pdf_extraction_mode=PdfExtractionMode.AUTO,
                epub_extraction_mode=EpubExtractionMode.NATIVE,
            )

        meta = EpubExtractionMetadataResponse(
            requested_mode=EpubExtractionMode.GEMINI_VISION,
            effective_mode=EpubExtractionMode.GEMINI_VISION,
            provenance=PdfExtractionProvenance.APPLIED,
        )
        prep_resp = PrepareDocumentResponse(
            doc_name="Classic.epub",
            mode="base",
            structured_parser_mode="common",
            success=True,
            structured_document_ready=True,
            structured_document_path="data/structured/Classic.epub.structured.json",
            faiss_ready=False,
            profile_ready=False,
            bundle_ready=False,
            errors=[],
            epub_extraction=meta,
        )
        self.assertEqual(prep_resp.epub_extraction.effective_mode, EpubExtractionMode.GEMINI_VISION)

        # PostgresStructuredDocumentStore SQL query handles 5-char .epub suffix:
        # 1) Legacy bare DB row ("Story") adopts qualified raw "Story.epub"
        store = PostgresStructuredDocumentStore("postgresql://unused")
        store.raw_root = self.raw_dir
        (self.raw_dir / "Story.epub").write_bytes(b"zip")
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.execute.return_value.fetchall.return_value = [("Story",)]
        fake_psycopg = SimpleNamespace(connect=MagicMock(return_value=mock_conn))
        with patch.object(
            PostgresStructuredDocumentStore,
            "_load_psycopg",
            return_value=(fake_psycopg, None, None),
        ):
            resolved = store.resolve_document_names(["Story.epub"])
        self.assertEqual(resolved, {"Story.epub": "Story"})
        executed_sql = mock_conn.execute.call_args[0][0]
        self.assertIn("lower(right(document_name, 5)) = '.epub'", executed_sql)

        # 2) Coexisting qualified DB rows ("Story.pdf" + "Story.epub") fail closed on bare "Story"
        mock_conn.execute.return_value.fetchall.return_value = [("Story.pdf",), ("Story.epub",)]
        with patch.object(
            PostgresStructuredDocumentStore,
            "_load_psycopg",
            return_value=(fake_psycopg, None, None),
        ):
            with self.assertRaisesRegex(ValueError, "source_ambiguous"):
                store.resolve_document_names(["Story"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as _work_dir:
        _prev_cwd = os.getcwd()
        os.chdir(_work_dir)
        try:
            unittest.main()
        finally:
            os.chdir(_prev_cwd)
