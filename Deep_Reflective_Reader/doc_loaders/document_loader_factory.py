from pathlib import Path

from .epub_document_loader import EpubDocumentLoader
from .text_document_loader import TextDocumentLoader
from .pdf_document_loader import PdfDocumentLoader
from .raw_data_paths import resolve_raw_data_dir


class DocumentLoaderFactory:
    """Pick a loader implementation based on document extension."""
    def __init__(self, base_dir: str | Path | None = None, *, vision_transcriber=None):
        """Initialize object state and injected dependencies.
"""
        self.base_dir = resolve_raw_data_dir(base_dir)
        self.txt_loader = TextDocumentLoader(base_dir=self.base_dir)
        self.pdf_loader = PdfDocumentLoader(base_dir=self.base_dir)
        self.epub_loader = EpubDocumentLoader(base_dir=self.base_dir, vision_transcriber=vision_transcriber)

    def preparation_scope(self):
        """Share PDF evidence only during the caller's preparation lifecycle."""
        return self.pdf_loader.preparation_scope()

    def get(self, doc_name: str):
        # 👉 最簡單判斷（可以之後優化）
        """Return configured value from provider.

Args:
    doc_name: Logical document name; supports both with and without extension.

Returns:
    Loader implementation matching ``doc_name`` extension."""
        lowered_name = doc_name.lower()
        if lowered_name.endswith(".pdf"):
            return self.pdf_loader
        if lowered_name.endswith(".txt"):
            return self.txt_loader
        if lowered_name.endswith(".epub"):
            return self.epub_loader

        candidates = [
            (self.base_dir / f"{doc_name}.pdf", self.pdf_loader),
            (self.base_dir / f"{doc_name}.txt", self.txt_loader),
            (self.base_dir / f"{doc_name}.epub", self.epub_loader),
        ]
        existing = [loader for path, loader in candidates if path.exists()]
        if len(existing) == 1:
            return existing[0]
        if len(existing) > 1:
            raise ValueError("source_ambiguous")
        # Preserve the legacy missing-source error from the TXT loader.
        return self.txt_loader
