"""Deterministic EPUB loader with opt-in Gemini Interactions API image extraction."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from html.parser import HTMLParser
import io
from pathlib import Path
import posixpath
import re
from urllib.parse import unquote
import xml.etree.ElementTree as ET
import zipfile
import zlib

from .abstract_document_loader import AbstractDocumentLoader
from .epub_extraction_contract import EpubExtractionMode
from llm.image_transcription import (ImageTranscriber, IMAGE_TRANSCRIPTION_PROMPT_VERSION,
    IMAGE_TRANSCRIPTION_OUTPUT_TOKENS, DECORATIVE_SENTINEL)
from llm.provider_types import ProviderConfigurationError
from xml.parsers import expat
from .extraction_identity import ExtractionIdentity, ExtractionResult
from .pdf_extraction_contract import (
    PdfExtractionError,
    PdfExtractionFailureReason,
    PdfExtractionMode,
)
from .raw_data_paths import resolve_raw_data_dir, resolve_raw_source_path

EPUB_NATIVE_EXTRACTION_VERSION = "epub-opf-xhtml-v3"
EPUB_IMAGE_EXTRACTION_VERSION = "epub-image-transcription-v4"
EPUB_IMAGE_PROMPT_VERSION = IMAGE_TRANSCRIPTION_PROMPT_VERSION

_SUPPORTED_XHTML_MEDIA_TYPES: frozenset[str] = frozenset(
    {
        "application/xhtml+xml",
        "text/html",
        "application/xml",
        "text/xml",
        "image/svg+xml",
    }
)

_SUPPORTED_IMAGE_MEDIA_TYPES: dict[str, str] = {
    "image/png": "image/png",
    "image/jpeg": "image/jpeg",
    "image/jpg": "image/jpeg",
    "image/webp": "image/webp",
    "image/gif": "image/gif",
}

_EXTENSION_TO_IMAGE_MIME: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}

_BLOCK_TAGS: frozenset[str] = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "ul",
    }
)

_IGNORED_TAGS: frozenset[str] = frozenset(
    {"head", "title", "script", "style", "noscript", "template"}
)


@dataclass(frozen=True)
class _ManifestItem:
    item_id: str
    archive_path: str
    media_type: str
    properties: frozenset[str]


def _normalize_archive_member_path(raw_path: str) -> str:
    cleaned = raw_path.replace("\\", "/").strip()
    if not cleaned or cleaned.startswith("/"):
        raise PdfExtractionError(
            PdfExtractionFailureReason.EXTRACTION_FAILED,
            "Unsafe absolute or empty member path in EPUB archive.",
        )
    if len(cleaned) >= 2 and cleaned[1] == ":":
        raise PdfExtractionError(
            PdfExtractionFailureReason.EXTRACTION_FAILED,
            "Unsafe drive-prefixed member path in EPUB archive.",
        )
    parts = [part for part in cleaned.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise PdfExtractionError(
            PdfExtractionFailureReason.EXTRACTION_FAILED,
            "Unsafe traversal member path in EPUB archive.",
        )
    return "/".join(parts)


def _resolve_relative_archive_href(base_archive_path: str, raw_href: str) -> str | None:
    href_without_fragment = raw_href.split("#", 1)[0].split("?", 1)[0].strip()
    if not href_without_fragment:
        return None
    lowered = href_without_fragment.lower()
    if lowered.startswith(("http://", "https://", "data:", "mailto:")):
        return None
    decoded = unquote(href_without_fragment).replace("\\", "/")
    if decoded.startswith("/"):
        joined = decoded.lstrip("/")
    else:
        parent = posixpath.dirname(base_archive_path)
        joined = posixpath.join(parent, decoded) if parent else decoded
    normalized = posixpath.normpath(joined)
    if normalized in ("", ".") or normalized.startswith("../") or normalized == "..":
        raise PdfExtractionError(
            PdfExtractionFailureReason.EXTRACTION_FAILED,
            "EPUB manifest or content reference escapes archive root.",
        )
    return normalized


def _parse_safe_xml(xml_bytes: bytes, *, context: str) -> ET.Element:
    # Expat recognizes declarations after decoding (including UTF-16); a byte
    # regex misses NUL-interleaved DTDs and lets ElementTree expand entities.
    def forbidden(*_args):
        raise PdfExtractionError(PdfExtractionFailureReason.EXTRACTION_FAILED,
                                 "epub_xml_declaration_forbidden")
    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = forbidden
    parser.EntityDeclHandler = forbidden
    parser.ExternalEntityRefHandler = forbidden
    try:
        # XML permits UTF-16 with BOM or the declaration's endian signature.
        # Feed decoded text to Expat so Python's unknown-encoding handler is not
        # asked to implement a multibyte encoding such as UTF-16-BE.
        decoded = xml_bytes
        if xml_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
            decoded = xml_bytes.decode("utf-16")
        elif xml_bytes.startswith(b"\x00<\x00?"):
            decoded = xml_bytes.decode("utf-16-be")
        elif xml_bytes.startswith(b"<\x00?\x00"):
            decoded = xml_bytes.decode("utf-16-le")
        parser.Parse(decoded, True)
        return ET.fromstring(decoded)
    except PdfExtractionError:
        raise
    except (expat.ExpatError, ET.ParseError, UnicodeError, ValueError):
        raise PdfExtractionError(PdfExtractionFailureReason.EXTRACTION_FAILED,
                                 "epub_xml_invalid") from None


# Spine content is handled by HTMLParser, not a DTD-capable XML parser. These
# identifiers are syntax only: neither PUBLIC nor SYSTEM is ever dereferenced.
# Restrict to a complete declaration without subsets before HTMLParser's lenient
# declaration handling can skip malformed/partial constructs.
_SPINE_DECLARATION_START = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_DECLARATION_SPACE = r"[ \t\r\n]"
_DECLARATION_LITERAL = r"(?:\"[^\"<>\[\]]*\"|'[^'<>\[\]]*')"
_BENIGN_SPINE_DOCTYPE = re.compile(
    rf"<!DOCTYPE{_DECLARATION_SPACE}+html"
    rf"(?:{_DECLARATION_SPACE}+(?:"
    rf"PUBLIC{_DECLARATION_SPACE}+{_DECLARATION_LITERAL}{_DECLARATION_SPACE}+{_DECLARATION_LITERAL}"
    rf"|SYSTEM{_DECLARATION_SPACE}+{_DECLARATION_LITERAL}))?{_DECLARATION_SPACE}*>",
    re.IGNORECASE,
)


def _validate_spine_declarations(decoded_html: str) -> None:
    for declaration in _SPINE_DECLARATION_START.finditer(decoded_html):
        if _BENIGN_SPINE_DOCTYPE.match(decoded_html, declaration.start()) is None:
            raise PdfExtractionError(PdfExtractionFailureReason.EXTRACTION_FAILED,
                                     "epub_xml_declaration_forbidden")


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


_VOID_TAGS = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"})


class _EpubSpineHtmlParser(HTMLParser):
    """Extract ordered text blocks and inline image references from XHTML/SVG."""

    def __init__(self, spine_archive_path: str):
        super().__init__(convert_charrefs=True)
        self.spine_archive_path = spine_archive_path
        self.tokens: list[tuple[str, str]] = []
        self._text_buf: list[str] = []
        self._ignored_stack: list[str] = []
        self._pre_depth = 0

    def _flush_text(self) -> None:
        if not self._text_buf:
            return
        raw = "".join(self._text_buf)
        self._text_buf.clear()
        if raw:
            self.tokens.append(("text", raw))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower().split(":", 1)[-1]
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if self._ignored_stack:
            if lower not in _VOID_TAGS:
                self._ignored_stack.append(lower)
            return
        if (
            lower in _IGNORED_TAGS
            or "hidden" in attr_map
            or attr_map.get("aria-hidden", "").strip().lower() == "true"
        ):
            if lower not in _VOID_TAGS:
                self._ignored_stack.append(lower)
            return
        if lower == "pre":
            self._pre_depth += 1
        if lower in _BLOCK_TAGS:
            self._text_buf.append("\n\n")
        elif lower in ("br", "tr"):
            self._text_buf.append("\n")
        elif lower in ("td", "th"):
            self._text_buf.append(" ")

        if lower in ("img", "image"):
            src = (
                attr_map.get("src")
                or attr_map.get("href")
                or attr_map.get("xlink:href")
                or ""
            ).strip()
            if src:
                resolved = _resolve_relative_archive_href(self.spine_archive_path, src)
                # Keep unsupported external references visible to vision admission;
                # native extraction never fetches them.
                self._flush_text()
                self.tokens.append(("image", resolved if resolved is not None else src))

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower().split(":", 1)[-1]
        if self._ignored_stack:
            if lower in self._ignored_stack:
                index = len(self._ignored_stack) - 1 - self._ignored_stack[::-1].index(lower)
                del self._ignored_stack[index:]
            return
        if lower == "pre" and self._pre_depth > 0:
            self._pre_depth -= 1
        if lower in _BLOCK_TAGS:
            self._text_buf.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._ignored_stack or not data:
            return
        if self._pre_depth > 0:
            self._text_buf.append(data)
        else:
            collapsed = re.sub(r"[ \t\r\n\f\v]+", " ", data)
            self._text_buf.append(collapsed)

    def finish(self) -> list[tuple[str, str]]:
        self.close()
        self._flush_text()
        return self.tokens


def _normalize_spine_text(raw_text: str) -> str:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+$", "", re.sub(r"^[ \t]+", "", line)) for line in text.split("\n")]
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


class EpubDocumentLoader(AbstractDocumentLoader):
    """Load EPUB documents deterministically, with opt-in image transcription."""

    base_dir: Path

    def __init__(
        self,
        base_dir: str | Path | None = None,
        *,
        max_vision_images: int = 20,
        max_vision_image_bytes: int = 15 * 1024 * 1024,
        max_archive_entries: int = 4096,
        max_total_uncompressed_bytes: int = 128 * 1024 * 1024,
        max_entry_uncompressed_bytes: int = 32 * 1024 * 1024,
        vision_transcriber: ImageTranscriber | None = None,
    ):
        self.base_dir = resolve_raw_data_dir(base_dir)
        for value in (max_vision_images, max_vision_image_bytes, max_archive_entries,
                      max_total_uncompressed_bytes, max_entry_uncompressed_bytes):
            if type(value) is not int or value <= 0:
                raise ValueError("epub_limit_invalid")
        self.max_vision_images = max_vision_images
        self.max_vision_image_bytes = max_vision_image_bytes
        self.max_archive_entries = max_archive_entries
        self.max_total_uncompressed_bytes = max_total_uncompressed_bytes
        self.max_entry_uncompressed_bytes = max_entry_uncompressed_bytes
        self._vision_transcriber = vision_transcriber

    def source_path(self, doc_name: str) -> Path:
        file_path = resolve_raw_source_path(self.base_dir, doc_name, ".epub")
        if not file_path.exists():
            raise FileNotFoundError(f"{file_path} not found")
        return file_path

    def load(self, doc_name: str) -> str:
        return self.extract(doc_name, mode=EpubExtractionMode.NATIVE).canonical_text

    @staticmethod
    def _resolve_mode(mode) -> tuple[EpubExtractionMode, PdfExtractionMode | None]:
        if isinstance(mode, EpubExtractionMode):
            return mode, None
        if mode is None:
            return EpubExtractionMode.NATIVE, None
        if mode == PdfExtractionMode.FAST or mode == "fast":
            return EpubExtractionMode.NATIVE, PdfExtractionMode.FAST
        if mode == "native":
            return EpubExtractionMode.NATIVE, None
        if mode in ("image_transcription", "gemini_vision"):
            return EpubExtractionMode.IMAGE_TRANSCRIPTION, None
        raise PdfExtractionError(
            PdfExtractionFailureReason.MODE_NOT_APPLICABLE,
            "PDF OCR and auto extraction modes apply only to PDF sources; "
            "use native or image_transcription for EPUB.",
        )

    def _identity(self, source_bytes: bytes, mode: EpubExtractionMode) -> ExtractionIdentity:
        source_sha256 = hashlib.sha256(source_bytes).hexdigest()
        if mode == EpubExtractionMode.NATIVE:
            return ExtractionIdentity.create(
                source_sha256=source_sha256,
                source_format="epub",
                extractor_id="epub-loader",
                extraction_version=EPUB_NATIVE_EXTRACTION_VERSION,
                mode=EpubExtractionMode.NATIVE.value,
                settings={
                    "parser": "opf-xhtml-spine",
                    "newlines": "universal",
                    "max_archive_entries": self.max_archive_entries,
                    "max_total_uncompressed_bytes": self.max_total_uncompressed_bytes,
                    "max_entry_uncompressed_bytes": self.max_entry_uncompressed_bytes,
                },
            )
        return ExtractionIdentity.create(
            source_sha256=source_sha256,
            source_format="epub",
            extractor_id="epub-loader",
            extraction_version=EPUB_IMAGE_EXTRACTION_VERSION,
            mode=EpubExtractionMode.IMAGE_TRANSCRIPTION.value,
            settings={
                "parser": "opf-xhtml-spine",
                "newlines": "universal",
                "provider": self._image_provider(),
                "vision_model": self._vision_model(),
                "vision_prompt_version": EPUB_IMAGE_PROMPT_VERSION,
                "max_vision_images": self.max_vision_images,
                "max_vision_image_bytes": self.max_vision_image_bytes,
                "output_tokens": IMAGE_TRANSCRIPTION_OUTPUT_TOKENS,
                "max_archive_entries": self.max_archive_entries,
                "max_total_uncompressed_bytes": self.max_total_uncompressed_bytes,
                "max_entry_uncompressed_bytes": self.max_entry_uncompressed_bytes,
            },
        )

    def open_source(self, doc_name: str, *, mode=None):
        from .source_session import SourceArtifact, SourceSession

        selected, requested_pdf = self._resolve_mode(mode)
        path = self.source_path(doc_name)
        source_bytes = path.read_bytes()
        identity = self._identity(source_bytes, selected)

        def extract():
            result, epub_meta = self._extract_with_metadata(
                doc_name,
                mode=selected,
                source_bytes=source_bytes,
                expected_identity=identity,
            )
            return SourceArtifact(
                result=result,
                storage_metadata={"epub_metadata": epub_meta},
            )

        return SourceSession(
            identity=identity,
            source_path=path,
            source_resolver=lambda: self.source_path(doc_name),
            extract=extract,
            status=lambda state: {
                "requested_pdf_extraction_mode": requested_pdf,
                "effective_pdf_extraction_mode": None,
                "pdf_extraction_provenance": "not_applicable",
                "requested_epub_extraction_mode": selected,
                "effective_epub_extraction_mode": selected if state != "pending" else None,
                "epub_extraction_provenance": state if state != "pending" else "unknown",
            },
        )

    def extract(
        self,
        doc_name: str,
        *,
        mode: EpubExtractionMode | str = EpubExtractionMode.NATIVE,
        source_bytes: bytes | None = None,
    ) -> ExtractionResult:
        selected, _ = self._resolve_mode(mode)
        raw = self.source_path(doc_name).read_bytes() if source_bytes is None else source_bytes
        identity = self._identity(raw, selected)
        result, _ = self._extract_with_metadata(
            doc_name,
            mode=selected,
            source_bytes=raw,
            expected_identity=identity,
        )
        return result

    def _read_bounded_archive(self, source_bytes: bytes) -> dict[str, bytes]:
        try:
            zf = zipfile.ZipFile(io.BytesIO(source_bytes), mode="r")
        except (zipfile.BadZipFile, OSError) as error:
            raise PdfExtractionError(
                PdfExtractionFailureReason.EXTRACTION_FAILED,
                "Invalid or corrupted EPUB ZIP container.",
            ) from error

        with zf:
            infos = zf.infolist()
            if len(infos) > self.max_archive_entries:
                raise PdfExtractionError(
                    PdfExtractionFailureReason.BUDGET_EXCEEDED,
                    f"EPUB archive entry count ({len(infos)}) exceeds limit ({self.max_archive_entries}).",
                )
            entries: dict[str, bytes] = {}
            total_bytes = 0
            for info in infos:
                member_path = _normalize_archive_member_path(info.filename)
                if info.is_dir():
                    continue
                if member_path in entries:
                    raise PdfExtractionError(PdfExtractionFailureReason.EXTRACTION_FAILED,
                                             "epub_duplicate_member")
                if info.flag_bits & 0x1:
                    raise PdfExtractionError(
                        PdfExtractionFailureReason.EXTRACTION_FAILED,
                        "Encrypted or DRM-protected EPUB archives are not supported.",
                    )
                if info.file_size > self.max_entry_uncompressed_bytes:
                    raise PdfExtractionError(
                        PdfExtractionFailureReason.BUDGET_EXCEEDED,
                        f"EPUB member '{member_path}' exceeds maximum uncompressed size.",
                    )
                try:
                    with zf.open(info, mode="r") as member_stream:
                        data = member_stream.read(self.max_entry_uncompressed_bytes + 1)
                except (zipfile.BadZipFile, RuntimeError, NotImplementedError, OSError, EOFError, zlib.error):
                    raise PdfExtractionError(PdfExtractionFailureReason.EXTRACTION_FAILED,
                                             "epub_member_read_failed") from None
                if len(data) > self.max_entry_uncompressed_bytes:
                    raise PdfExtractionError(
                        PdfExtractionFailureReason.BUDGET_EXCEEDED,
                        f"EPUB member '{member_path}' stream exceeds maximum uncompressed size.",
                    )
                total_bytes += len(data)
                if total_bytes > self.max_total_uncompressed_bytes:
                    raise PdfExtractionError(
                        PdfExtractionFailureReason.BUDGET_EXCEEDED,
                        "EPUB archive total uncompressed size exceeds budget.",
                    )
                entries[member_path] = data
            return entries

    @staticmethod
    def _resolve_opf_path(entries: dict[str, bytes]) -> str:
        container_bytes = entries.get("META-INF/container.xml")
        if container_bytes is None:
            raise PdfExtractionError(
                PdfExtractionFailureReason.EXTRACTION_FAILED,
                "EPUB archive is missing META-INF/container.xml.",
            )
        root = _parse_safe_xml(container_bytes, context="container.xml")
        for elem in root.iter():
            if _local_tag(elem.tag) == "rootfile":
                full_path = (elem.attrib.get("full-path") or "").strip()
                if full_path:
                    normalized = _normalize_archive_member_path(unquote(full_path))
                    if normalized in entries:
                        return normalized
        raise PdfExtractionError(
            PdfExtractionFailureReason.EXTRACTION_FAILED,
            "EPUB container.xml does not reference a valid OPF package file.",
        )

    @staticmethod
    def _parse_opf(
        opf_path: str,
        entries: dict[str, bytes],
    ) -> tuple[list[_ManifestItem], dict[str, _ManifestItem], int]:
        opf_root = _parse_safe_xml(entries[opf_path], context=opf_path)
        manifest_by_id: dict[str, _ManifestItem] = {}
        manifest_by_path: dict[str, _ManifestItem] = {}
        spine_refs: list[tuple[str, bool]] = []
        ncx_id: str | None = None

        for elem in opf_root.iter():
            tag = _local_tag(elem.tag)
            if tag == "item":
                item_id = (elem.attrib.get("id") or "").strip()
                href = (elem.attrib.get("href") or "").strip()
                media_type = (elem.attrib.get("media-type") or "").strip().lower()
                props = frozenset((elem.attrib.get("properties") or "").split())
                if not item_id or not href:
                    continue
                resolved = _resolve_relative_archive_href(opf_path, href)
                if resolved is None:
                    continue
                item = _ManifestItem(
                    item_id=item_id,
                    archive_path=resolved,
                    media_type=media_type,
                    properties=props,
                )
                manifest_by_id[item_id] = item
                manifest_by_path[resolved] = item
            elif tag == "spine":
                toc_attr = (elem.attrib.get("toc") or "").strip()
                if toc_attr:
                    ncx_id = toc_attr
            elif tag == "itemref":
                idref = (elem.attrib.get("idref") or "").strip()
                linear = (elem.attrib.get("linear") or "yes").strip().lower() != "no"
                if idref:
                    spine_refs.append((idref, linear))

        if any(idref not in manifest_by_id for idref, _ in spine_refs):
            raise PdfExtractionError(PdfExtractionFailureReason.EXTRACTION_FAILED,
                                     "epub_spine_reference_missing")
        linear_items = [
            manifest_by_id[idref]
            for idref, linear in spine_refs
            if linear and idref in manifest_by_id
        ]
        all_items = [
            manifest_by_id[idref]
            for idref, _ in spine_refs
            if idref in manifest_by_id
        ]
        spine_items = linear_items or all_items
        if not spine_items:
            raise PdfExtractionError(
                PdfExtractionFailureReason.EXTRACTION_FAILED,
                "EPUB OPF spine contains no readable manifest items.",
            )

        toc_entry_count = 0
        nav_item = next(
            (item for item in manifest_by_id.values() if "nav" in item.properties),
            None,
        )
        if nav_item is not None and nav_item.archive_path in entries:
            nav_text = entries[nav_item.archive_path].decode("utf-8", errors="replace")
            toc_entry_count = len(re.findall(r"<a\b", nav_text, flags=re.IGNORECASE))
        elif ncx_id and ncx_id in manifest_by_id:
            ncx_path = manifest_by_id[ncx_id].archive_path
            if ncx_path in entries:
                try:
                    ncx_root = _parse_safe_xml(entries[ncx_path], context=ncx_path)
                    toc_entry_count = sum(
                        1 for elem in ncx_root.iter() if _local_tag(elem.tag) == "navpoint"
                    )
                except PdfExtractionError:
                    toc_entry_count = 0

        return spine_items, manifest_by_path, toc_entry_count

    @staticmethod
    def _resolve_image_mime_type(
        image_path: str,
        manifest_by_path: dict[str, _ManifestItem],
    ) -> str | None:
        item = manifest_by_path.get(image_path)
        if item is not None and item.media_type in _SUPPORTED_IMAGE_MEDIA_TYPES:
            return _SUPPORTED_IMAGE_MEDIA_TYPES[item.media_type]
        ext = posixpath.splitext(image_path)[1].lower()
        return _EXTENSION_TO_IMAGE_MIME.get(ext)

    def _image_provider(self) -> str:
        # Metadata, never a vendor decision. The injected port admits the selected
        # capability before returning identity, without constructing an SDK client.
        self._vision_model()
        provider = self._vision_transcriber.provider_name
        if not isinstance(provider, str) or not provider.strip():
            raise PdfExtractionError(PdfExtractionFailureReason.ENGINE_UNAVAILABLE,
                                     "epub_image_transcription_unavailable")
        return provider

    def _vision_model(self) -> str:
        if self._vision_transcriber is None:
            raise PdfExtractionError(PdfExtractionFailureReason.ENGINE_UNAVAILABLE,
                                     "epub_image_transcription_unavailable")
        try:
            return self._vision_transcriber.model_name
        except ProviderConfigurationError:
            raise PdfExtractionError(PdfExtractionFailureReason.ENGINE_UNAVAILABLE,
                                     "epub_image_transcription_unavailable") from None

    def _transcribe_image(self, data: bytes, mime_type: str) -> str:
        self._vision_model()
        try:
            text = self._vision_transcriber.transcribe_image(data, mime_type)
            if not isinstance(text, str) or not text.strip():
                raise ValueError("empty_transcription")
            return "" if text.strip() == DECORATIVE_SENTINEL else text.strip()
        except Exception:
            raise PdfExtractionError(PdfExtractionFailureReason.EXTRACTION_FAILED,
                                     "epub_vision_transcription_failed") from None

    def _extract_with_metadata(
        self,
        doc_name: str,
        *,
        mode: EpubExtractionMode,
        source_bytes: bytes,
        expected_identity: ExtractionIdentity,
    ) -> tuple[ExtractionResult, dict[str, object]]:
        _ = doc_name
        entries = self._read_bounded_archive(source_bytes)
        opf_path = self._resolve_opf_path(entries)
        spine_items, manifest_by_path, toc_entry_count = self._parse_opf(opf_path, entries)

        parsed_spine_tokens: list[list[tuple[str, str]]] = []
        unique_vision_images: list[tuple[str, str]] = []
        seen_images: set[str] = set()

        for item in spine_items:
            raw_member = entries.get(item.archive_path)
            if raw_member is None:
                raise PdfExtractionError(PdfExtractionFailureReason.EXTRACTION_FAILED,
                                         "epub_spine_member_missing")
            if item.media_type in _SUPPORTED_IMAGE_MEDIA_TYPES:
                tokens = [("image", item.archive_path)]
            elif (
                not item.media_type
                or item.media_type in _SUPPORTED_XHTML_MEDIA_TYPES
                or item.archive_path.lower().endswith((".xhtml", ".html", ".htm", ".xml", ".svg"))
            ):
                try:
                    encoding = "utf-16" if raw_member.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
                    decoded_html = raw_member.decode(encoding)
                except UnicodeDecodeError:
                    raise PdfExtractionError(PdfExtractionFailureReason.EXTRACTION_FAILED,
                                             "epub_text_encoding_invalid") from None
                _validate_spine_declarations(decoded_html)
                parser = _EpubSpineHtmlParser(item.archive_path)
                parser.feed(decoded_html)
                tokens = parser.finish()
            else:
                raise PdfExtractionError(PdfExtractionFailureReason.EXTRACTION_FAILED,
                                         "epub_spine_type_unsupported")

            parsed_spine_tokens.append(tokens)
            for kind, value in tokens:
                if kind == "image" and value not in seen_images:
                    mime_type = self._resolve_image_mime_type(value, manifest_by_path)
                    if mode == EpubExtractionMode.IMAGE_TRANSCRIPTION and (value not in entries or mime_type is None):
                        raise PdfExtractionError(PdfExtractionFailureReason.EXTRACTION_FAILED,
                                                 "epub_image_missing_or_unsupported")
                    if mime_type is not None:
                        seen_images.add(value)
                        unique_vision_images.append((value, mime_type))

        transcribed_by_image: dict[str, str] = {}
        if mode == EpubExtractionMode.IMAGE_TRANSCRIPTION and unique_vision_images:
            if len(unique_vision_images) > self.max_vision_images:
                raise PdfExtractionError(
                    PdfExtractionFailureReason.BUDGET_EXCEEDED,
                    f"EPUB contains {len(unique_vision_images)} supported images, "
                    f"exceeding image transcription limit ({self.max_vision_images}).",
                )
            for image_path, _ in unique_vision_images:
                if len(entries[image_path]) > self.max_vision_image_bytes:
                    raise PdfExtractionError(
                        PdfExtractionFailureReason.BUDGET_EXCEEDED,
                        f"EPUB image '{image_path}' exceeds inline multimodal size limit.",
                    )
            for image_path, mime_type in unique_vision_images:
                transcribed = self._transcribe_image(entries[image_path], mime_type)
                if transcribed:
                    transcribed_by_image[image_path] = _normalize_spine_text(transcribed)

        spine_texts: list[str] = []
        for tokens in parsed_spine_tokens:
            chunks: list[str] = []
            for kind, value in tokens:
                if kind == "text":
                    chunks.append(value)
                elif kind == "image" and value in transcribed_by_image:
                    chunks.append(f"\n\n{transcribed_by_image[value]}\n\n")
            normalized = _normalize_spine_text("".join(chunks))
            if normalized:
                spine_texts.append(normalized)

        canonical_text = "\n\n".join(spine_texts)
        if not canonical_text.strip():
            hint = (
                " Retry with epub_extraction_mode='image_transcription' if this EPUB contains scanned pages."
                if mode == EpubExtractionMode.NATIVE and unique_vision_images
                else ""
            )
            raise PdfExtractionError(
                PdfExtractionFailureReason.NO_TEXT,
                f"EPUB extraction produced no readable text.{hint}",
            )

        metadata: dict[str, object] = {
            "mode": mode.value,
            "spine_item_count": len(spine_items),
            "toc_entry_count": toc_entry_count,
            "referenced_image_count": len(unique_vision_images),
            "transcribed_image_count": len(transcribed_by_image),
            **(
                {"provider": self._image_provider(), "vision_model": self._vision_model()}
                if mode == EpubExtractionMode.IMAGE_TRANSCRIPTION
                else {}
            ),
        }
        return ExtractionResult(expected_identity, canonical_text), metadata
