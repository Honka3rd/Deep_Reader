from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

from document_structure.structured_document import StructuredDocument
from shared.task_artifacts import (
    DocumentTaskArtifacts,
    QuizArtifact,
    SummaryArtifact,
    TaskArtifacts,
)
from shared.task_unit_model import TaskUnit


def preserve_explicit_annotations(current, incoming):
    """Only atomic interaction mutations or explicit reparse may replace these fields."""
    # Called under the repository source lock / SQL transaction. Check the
    # incoming identity BEFORE copying any current provenance onto the snapshot.
    if incoming.parse_provenance.get("interaction_epoch") != current.parse_provenance.get("interaction_epoch"):
        from document_structure.reading_content import ReadingContentConflict
        raise ReadingContentConflict("reading_document_incarnation_changed_reload_required")
    if incoming.parse_provenance.get("artifact_generation_epoch") != current.parse_provenance.get("artifact_generation_epoch"):
        from document_structure.reading_content import ReadingContentConflict
        raise ReadingContentConflict("artifact_generation_epoch_changed")
    current_revision = current.parse_provenance.get("reading_content", {}).get("revision", 0)
    incoming_revision = incoming.parse_provenance.get("reading_content", {}).get("revision", 0)
    if current_revision != incoming_revision:
        current_units = [(s.section_id, [(u.unit_id, u.content) for u in s.task_units])
                         for c in current.chapters for s in c.sections]
        incoming_units = [(s.section_id, [(u.unit_id, u.content) for u in s.task_units])
                          for c in incoming.chapters for s in c.sections]
        if current_units != incoming_units:
            from document_structure.reading_content import ReadingContentConflict
            raise ReadingContentConflict("reading_revision_changed")
        # A pre-edit worker must not restore invalidated generated artifacts.
        chapters = {c.chapter_id: c for c in current.chapters}
        sections = {s.section_id: s for c in current.chapters for s in c.sections}
        units = {u.unit_id: u for c in current.chapters for s in c.sections for u in s.task_units}
        incoming = replace(incoming, document_task_artifacts=current.document_task_artifacts,
            chapters=[replace(c, task_artifacts=chapters[c.chapter_id].task_artifacts, sections=[
                replace(s, task_artifacts=sections[s.section_id].task_artifacts, task_units=[
                    replace(u, task_artifacts=units[u.unit_id].task_artifacts) for u in s.task_units])
                for s in c.sections]) for c in incoming.chapters])
    provenance = dict(incoming.parse_provenance)
    provenance.pop("reading_projected",None)
    # Source incarnation is server-owned, never supplied by a stale metadata worker.
    if "interaction_epoch" in current.parse_provenance:
        provenance["interaction_epoch"] = current.parse_provenance["interaction_epoch"]
    else:
        provenance.pop("interaction_epoch", None)
    if "reading_content" in current.parse_provenance:
        provenance["reading_content"] = current.parse_provenance["reading_content"]
    else:
        provenance.pop("reading_content",None)
    incoming = replace(incoming,parse_provenance=provenance)
    previous = current.document_task_artifacts
    updated = incoming.document_task_artifacts or DocumentTaskArtifacts()
    metadata = dict(updated.metadata)
    for key in ("note", "public_summary", "translations"):
        if previous is not None and key in previous.metadata:
            metadata[key] = previous.metadata[key]
        else:
            metadata.pop(key, None)
    if metadata == updated.metadata:
        return incoming
    return replace(incoming, document_task_artifacts=replace(updated, metadata=metadata))


@dataclass(frozen=True)
class DocumentListItem:
    """Lightweight document metadata for API discovery/search surfaces."""

    doc_name: str
    title: str | None = None
    source: str = "structured"
    review_required: bool = False


class DocumentArtifactRepository(ABC):
    """Repository contract for structured-document task-artifact persistence."""

    def resolve_document_name(self, doc_name: str) -> str:
        """Read-only canonical identity; adapters may accept proven legacy aliases."""
        from shared.document_name import document_name
        return document_name(doc_name)

    def resolve_document_names(self, names):
        """Resolve a bounded discovery batch without reading document content."""
        return {name: self.resolve_document_name(name) for name in names}

    def contains_document(self, doc_name: str) -> bool:
        """Exact identity existence; adapters should use metadata-only checks."""
        try:
            return self.load_document(doc_name).document_id == doc_name
        except FileNotFoundError:
            return False

    def mutate_document_artifacts(self, doc_name, mutation):
        """Atomically apply mutation(current_document) -> (artifacts, result)."""
        raise NotImplementedError("atomic artifact mutation not supported")

    def rename_document(self, doc_name, new_name, transform):
        raise NotImplementedError("document rename not supported")

    @property
    def lifecycle_storage_identity(self):
        """Opaque server-side identity for scoped lifecycle journals; never a client DTO."""
        raise NotImplementedError("document lifecycle identity not supported")

    def recover_document_rename(self, doc_name, new_name):
        """Explicitly recover only this pair, or report that no recovery is needed."""
        raise NotImplementedError("document rename recovery not supported")

    @abstractmethod
    def list_documents(
        self,
        query: str | None = None,
        limit: int = 50,
    ) -> list[DocumentListItem]:
        """List lightweight structured document candidates for discovery/search."""
        raise NotImplementedError

    @abstractmethod
    def load_document(self, doc_name: str) -> StructuredDocument:
        """Load one structured document by logical document name."""
        raise NotImplementedError

    @abstractmethod
    def save_document(self, document: StructuredDocument, doc_name: str | None = None) -> None:
        """Persist one structured document payload."""
        raise NotImplementedError

    def commit_manual_structure(self, document, *, doc_name, validate_current):
        """Conditionally replace hierarchy under the backend's source lock/transaction.

        validate_current is a server-owned accepted-source verifier, never client data.
        Implementations must verify again at publication; no unconditional fallback.
        """
        raise NotImplementedError("conditional manual replacement not supported")

    def save_reparsed_document(
        self,
        document: StructuredDocument,
        doc_name: str | None = None,
    ) -> None:
        """Persist a parser-level replacement of the current structured document."""
        self.save_document(document, doc_name=doc_name)

    def get_backup_delete_token(self, doc_name, *, raw_root, derived_root):
        """Read-only, opaque deletion admission identity for the selected storage.

        Bind the actual storage scope, namespace, source generation and protected
        data, not just a document name. Unsupported backends must fail closed;
        callers must re-read and compare before any deletion side effect.
        """
        raise NotImplementedError("backup_identity_unavailable")

    def delete_document(self, doc_name: str) -> bool:
        """Permanently delete owned structured data; return False if absent.

        Storage failures must propagate so lifecycle callers cannot report success.
        """
        raise NotImplementedError

    @abstractmethod
    def update_section_artifacts(
        self,
        doc_name: str,
        section_id: str,
        artifacts: TaskArtifacts,
    ) -> StructuredDocument:
        """Update one section-level task artifact payload and persist document."""
        raise NotImplementedError

    @abstractmethod
    def update_section_summary_artifact(
        self,
        doc_name: str,
        section_id: str,
        summary: SummaryArtifact,
    ) -> StructuredDocument:
        """Update one section summary artifact while preserving existing section quiz artifact."""
        raise NotImplementedError

    @abstractmethod
    def update_chapter_summary_artifact(
        self,
        doc_name: str,
        chapter_key: str,
        summary: SummaryArtifact,
    ) -> StructuredDocument:
        """Update one chapter summary artifact at document level while preserving quiz/metadata."""
        raise NotImplementedError

    @abstractmethod
    def update_section_quiz_artifact(
        self,
        doc_name: str,
        section_id: str,
        quiz: QuizArtifact,
    ) -> StructuredDocument:
        """Update one section quiz artifact while preserving existing section summary artifact."""
        raise NotImplementedError

    @abstractmethod
    def update_chapter_quiz_artifact(
        self,
        doc_name: str,
        chapter_key: str,
        quiz: QuizArtifact,
    ) -> StructuredDocument:
        """Update one chapter quiz artifact at document level while preserving summary/metadata."""
        raise NotImplementedError

    @abstractmethod
    def update_task_unit_artifacts(
        self,
        doc_name: str,
        task_unit_id: str,
        artifacts: TaskArtifacts,
    ) -> StructuredDocument:
        """Update one task-unit-level artifact payload (reserved skeleton)."""
        raise NotImplementedError

    @abstractmethod
    def update_section_task_units(
        self,
        doc_name: str,
        section_id: str,
        task_units: list[TaskUnit],
    ) -> StructuredDocument:
        """Replace one section's persisted task-unit list and persist document."""
        raise NotImplementedError

    @abstractmethod
    def update_task_layout(
        self,
        doc_name: str,
        task_units_by_section_id: dict[str, list[TaskUnit]],
        task_layout_metadata: dict[str, str | int | None],
        *,
        repair_unit_ids: bool = False,
    ) -> StructuredDocument:
        """Validate captured publication_source under lock, then merge units/metadata.

        The caller captures server-owned task_layout_source evidence before computing
        units. Missing/stale evidence must reject before any persistence.
        ID repair requires identical ordered unit source; artifacts come from current storage.
        """
        raise NotImplementedError

    @abstractmethod
    def update_document_artifacts(
        self,
        doc_name: str,
        artifacts: DocumentTaskArtifacts,
    ) -> StructuredDocument:
        """Update document-level artifact payload and persist document."""
        raise NotImplementedError
    def mutate_reading_content(self, doc_name, mutation):
        raise NotImplementedError("atomic reading content mutation not supported")
