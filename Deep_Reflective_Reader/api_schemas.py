from uuid import UUID
from api_document_name import DocumentName

from typing import Annotated, Any, ClassVar, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator
from api_learning_schemas import (
    ReadingBookReadRequest, ReadingWorkspaceSaveRequest, ReadingBookApplyRequest,
    NormalModeSelection, LearningModeSelection, ReadingOptionsResponse,
    ReadingWorkspaceResponse, ReadingBookResponse, ReadingPreferenceIssue,
    LearningOperationHandle, LearningReadRequest, LearningGenerateRequest,
    LearningOperationRequest, LearningCommandLookupRequest, LearningPartialReadRequest,
    LearningReadResponse, LearningSubmissionResponse, LearningOperationResponse,
    LearningCommandLookupResponse, LearningPartialReadResponse, LearningErrorResponse,
)
from document_structure.common_parse_policy import TocHint
from document_structure.ocr_cleanup_contract import CleanupOutcome, OutcomeReason
from document_structure.structure_plan_contract import EnhancementIntent, validate_enhancement_intent
from shared.artifact_target_model import ArtifactTargetLevel
from doc_loaders.epub_extraction_contract import EpubExtractionMode
from doc_loaders.pdf_extraction_contract import (
    PdfExtractionFailureReason,
    PdfExtractionMode,
    PdfExtractionProvenance,
)

MAX_TASK_UNIT_CONTENT_IDS = 20

ARTIFACT_TARGET_METADATA_GLOSSARY_KEYS: frozenset[str] = frozenset(
    {
        "source_hash",
        "content_block_id",
        "quote_span_start",
        "quote_span_end",
        "schema_version",
    }
)


SmartCleanupOperationId = Annotated[str, Field(strict=True, min_length=32, max_length=32, pattern=r"^[0-9a-f]{32}$")]
SmartCleanupToken = Annotated[str, Field(strict=True, min_length=43, max_length=43, pattern=r"^[A-Za-z0-9_-]{43}$")]
SmartCleanupServiceReason = Literal[
    "cleanup_service_unavailable", "cleanup_document_missing", "cleanup_source_not_ready",
    "cleanup_identity_changed", "cleanup_in_progress", "cleanup_operation_capacity",
    "cleanup_preflight_unavailable", "cleanup_reconciliation_unavailable",
    "cleanup_execution_unavailable", "cleanup_outcome_unknown", "cleanup_source_changed",
    "cleanup_operation_superseded", "cleanup_layout_failed", "cleanup_confirmation_required",
    "cleanup_confirmation_invalid", "cleanup_confirmation_expired",
]
SmartCleanupReason = OutcomeReason | SmartCleanupServiceReason
SMART_CLEANUP_REASONS = frozenset((*get_args(OutcomeReason), *get_args(SmartCleanupServiceReason)))


class SmartCleanupDTO(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class SmartCleanupPreflightRequest(SmartCleanupDTO):
    """Document identity is in the route; no client policy or parser settings."""


class SmartCleanupExecuteRequest(SmartCleanupDTO):
    operation_id: SmartCleanupOperationId
    confirmation_token: SmartCleanupToken


class SmartCleanupErrorResponse(SmartCleanupDTO):
    detail: SmartCleanupReason | Literal["cleanup_request_invalid"]


class SmartCleanupImpact(SmartCleanupDTO):
    generated_invalidation: Literal["only_if_reading_content_changed"] = "only_if_reading_content_changed"
    preserves_notes: Literal[True] = True
    preserves_manual_edits: Literal[True] = True
    preserves_original: Literal[True] = True
    preserves_structure: Literal[True] = True


class SmartCleanupPreflightResponse(SmartCleanupDTO):
    execution_available: bool
    reason: SmartCleanupReason | None = None
    impact: SmartCleanupImpact = Field(default_factory=SmartCleanupImpact)
    operation_id: SmartCleanupOperationId | None = None
    confirmation_token: SmartCleanupToken | None = None
    expires_in_seconds: int | None = Field(default=None, ge=1, le=300)

    @model_validator(mode="after")
    def coherent(self):
        handles = (self.operation_id, self.confirmation_token, self.expires_in_seconds)
        if self.execution_available:
            if self.reason is not None or any(value is None for value in handles):
                raise ValueError("cleanup_ready_requires_consent")
        elif self.reason is None or any(value is not None for value in handles):
            raise ValueError("cleanup_unavailable_cannot_issue_consent")
        return self


class SmartCleanupOperationResponse(SmartCleanupDTO):
    operation_id: SmartCleanupOperationId
    phase: Literal["planning", "staging", "committing", "layout", "finished", "unknown", "superseded"]
    commit: Literal["not_started", "not_committed", "committed", "unknown"]
    outcome: CleanupOutcome | None
    reason: SmartCleanupReason | None = None
    retry_action: Literal["none", "reconcile", "regenerate_cleanup", "resume_layout"]
    reading_ready: bool | None
    pending_review_count: int | None = Field(default=None, ge=0)
    durability: Literal["process_local", "persisted_commit"]

    @model_validator(mode="after")
    def coherent(self):
        ready = True if self.phase == "finished" and self.commit == "committed" else (
            False if self.phase == "layout" else None)
        if self.reading_ready is not ready:
            raise ValueError("cleanup_readiness_phase_mismatch")
        if self.phase == "unknown" and (self.commit != "unknown" or self.outcome is not None
                                        or self.retry_action != "reconcile"):
            raise ValueError("cleanup_unknown_requires_reconciliation")
        if self.outcome and self.outcome.reading_content_changed and self.commit != "committed":
            raise ValueError("cleanup_change_not_committed")
        return self


ARTIFACT_CONTEXT_MODES: frozenset[str] = frozenset(
    {
        "none",
        "referenced",
        "compacted",
        "pruned",
    }
)

READING_INTERACTION_TARGET_TYPES: frozenset[str] = frozenset(
    {"document", "book", "chapter", "section", "task_unit", "content_block"}
)

READING_INTERACTION_TYPES: frozenset[str] = frozenset(
    {"analysis", "quiz", "critical_thinking_session", "summary", "note"}
)

READING_INTERACTION_STATUSES: frozenset[str] = frozenset(
    {
        "not_generated",
        "completed",
        "insufficient_content",
        "stale_target",
        "generation_failed",
        "validation_failed",
        "question_generated",
        "answer_submitted",
        "evaluation_failed",
    }
)

CRITICAL_THINKING_ONLY_STATUSES: frozenset[str] = frozenset(
    {"question_generated", "answer_submitted", "evaluation_failed"}
)

READING_INTERACTION_REASON_REQUIRED_STATUSES: frozenset[str] = frozenset(
    {
        "insufficient_content",
        "stale_target",
        "generation_failed",
        "validation_failed",
        "evaluation_failed",
    }
)

QUIZ_INTERACTION_ITEM_TYPES: frozenset[str] = frozenset(
    {"short_answer", "multiple_choice", "true_false"}
)

QUIZ_INTERACTION_MAX_ITEMS = 25

DOCUMENT_SOURCE_TYPES: frozenset[str] = frozenset({"txt", "pdf", "epub", "unknown"})

DOCUMENT_SOURCE_STATUSES: frozenset[str] = frozenset(
    {"uploaded", "failed"}
)

DOCUMENT_PREPARATION_STATUSES: frozenset[str] = frozenset(
    {"not_prepared", "failed", "stale", "unknown"}
)

DOCUMENT_MANAGEMENT_SOURCE_STATUSES: frozenset[str] = frozenset(
    {"available", "missing", "unsupported", "failed", "unknown"}
)

DOCUMENT_MANAGEMENT_PREPARATION_STATUSES: frozenset[str] = frozenset(
    {"not_prepared", "building", "ready", "failed", "stale", "unknown"}
)

DOCUMENT_UPLOAD_CONFLICT_POLICIES: frozenset[str] = frozenset(
    {"reject", "replace", "create_distinct"}
)

DOCUMENT_UPLOAD_FAILURE_REASONS: frozenset[str] = frozenset(
    {
        "unsupported_file_type",
        "file_too_large",
        "duplicate_conflict",
        "unsafe_filename",
        "storage_failure",
        "missing_source",
        "validation_failure",
    }
)

DOCUMENT_LIFECYCLE_ACTIONS: frozenset[str] = frozenset(
    {"archive", "restore", "delete", "rename"}
)

DOCUMENT_LIFECYCLE_STATUSES: frozenset[str] = frozenset(
    {"accepted", "rejected", "conflict", "failed", "not_implemented"}
)

DOCUMENT_LIFECYCLE_FAILURE_REASONS: frozenset[str] = frozenset(
    {
        "missing_document",
        "unsupported_action",
        "conflict",
        "validation_failure",
        "storage_failure",
        "unsafe_name",
        "not_implemented",
    }
)

DOCUMENT_LIFECYCLE_REASON_REQUIRED_STATUSES: frozenset[str] = frozenset(
    {"rejected", "conflict", "failed", "not_implemented"}
)


class PdfExtractionMetadataResponse(BaseModel):
    """Request intent is separate from proven extraction provenance."""

    requested_mode: PdfExtractionMode | None = None
    effective_mode: PdfExtractionMode | None = None
    provenance: PdfExtractionProvenance = PdfExtractionProvenance.UNKNOWN

    @model_validator(mode="after")
    def _validate_provenance(self) -> "PdfExtractionMetadataResponse":
        proven = self.provenance in {
            PdfExtractionProvenance.APPLIED, PdfExtractionProvenance.REUSED,
        }
        if proven != (self.effective_mode is not None):
            raise ValueError("effective_mode requires applied or reused provenance")
        if proven and self.requested_mode is not None and self.requested_mode != self.effective_mode:
            raise ValueError("effective_mode must match the requested mode")
        return self


class PreparationFeatureAvailability(BaseModel):
    model_config = ConfigDict(extra="forbid")
    available: StrictBool
    reason: Literal["feature_unavailable", "dependency_unavailable", "configuration_unavailable", "temporarily_unavailable"] | None

    @model_validator(mode="after")
    def _coherent(self):
        if self.available != (self.reason is None):
            raise ValueError("inconsistent feature availability")
        return self


class EpubPreparationCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")
    native: PreparationFeatureAvailability
    image_transcription: PreparationFeatureAvailability


class PreparationCapabilitiesResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    epub: EpubPreparationCapabilities


class EpubExtractionMetadataResponse(BaseModel):
    """EPUB extraction request intent and proven provenance."""

    requested_mode: EpubExtractionMode | None = None
    effective_mode: EpubExtractionMode | None = None
    provenance: PdfExtractionProvenance = PdfExtractionProvenance.UNKNOWN

    @model_validator(mode="after")
    def _validate_provenance(self) -> "EpubExtractionMetadataResponse":
        proven = self.provenance in {
            PdfExtractionProvenance.APPLIED, PdfExtractionProvenance.REUSED,
        }
        if proven != (self.effective_mode is not None):
            raise ValueError("effective_mode requires applied or reused provenance")
        if proven and self.requested_mode is not None and self.requested_mode != self.effective_mode:
            raise ValueError("effective_mode must match the requested mode")
        return self


class PdfExtractionFailureResponse(BaseModel):
    doc_name: str
    reason: PdfExtractionFailureReason
    detail: str
    pdf_extraction: PdfExtractionMetadataResponse
    epub_extraction: EpubExtractionMetadataResponse = Field(default_factory=EpubExtractionMetadataResponse)


class PreparationValidationFailureResponse(BaseModel):
    """FastAPI request validation shape, separate from an execution failure."""

    detail: list[dict[str, Any]]


class PrepareDocumentRequest(BaseModel):
    """Request payload for document preparation operations."""

    doc_name: DocumentName = Field(..., description="Document name")
    toc_hint: TocHint = Field(TocHint.AUTO, description="Advisory printed TOC declaration: auto | present | absent; independent of PDF extraction.")
    enhancement_intent: EnhancementIntent = EnhancementIntent.RESTORE_SOURCE
    pdf_extraction_mode: PdfExtractionMode = Field(
        PdfExtractionMode.FAST,
        description="PDF text extraction: fast | ocr | auto. Unsupported execution fails explicitly.",
    )
    epub_extraction_mode: EpubExtractionMode | None = Field(
        None,
        description="EPUB extraction: native | image_transcription (legacy gemini_vision is accepted as an alias). Omit for non-EPUB documents.",
    )
    mode: str = Field("base", description="Preparation mode: base | free_qa")
    force_rebuild: bool = Field(
        False,
        description="When true, force artifact rebuild for selected mode.",
    )
    structured_parser_mode: str = Field(
        "common",
        description="Structured parser mode: common | llm_enhanced",
    )


    @model_validator(mode="after")
    def _validate_enhancement_intent(self):
        validate_enhancement_intent(self.structured_parser_mode, self.enhancement_intent)
        if self.epub_extraction_mode is not None and self.pdf_extraction_mode != PdfExtractionMode.FAST:
            raise ValueError("cannot combine explicit pdf_extraction_mode with epub_extraction_mode")
        return self


class PrepareDocumentResponse(BaseModel):
    """Response payload for document preparation operations."""

    doc_name: str
    mode: str
    structured_parser_mode: str
    success: bool
    structured_document_ready: bool
    structured_document_path: str | None
    faiss_ready: bool
    profile_ready: bool
    bundle_ready: bool
    errors: list[str]
    pdf_extraction: PdfExtractionMetadataResponse = Field(default_factory=PdfExtractionMetadataResponse)
    epub_extraction: EpubExtractionMetadataResponse = Field(default_factory=EpubExtractionMetadataResponse)


class PrepareTaskLayoutRequest(BaseModel):
    """Request payload for prepare-if-needed task-layout orchestration."""

    doc_name: DocumentName = Field(..., description="Document name")
    toc_hint: TocHint = TocHint.AUTO
    enhancement_intent: EnhancementIntent = EnhancementIntent.RESTORE_SOURCE

    @model_validator(mode="after")
    def _validate_enhancement_intent(self):
        validate_enhancement_intent(self.structured_parser_mode, self.enhancement_intent)
        if self.layout_only and self.enhancement_intent != EnhancementIntent.RESTORE_SOURCE:
            raise ValueError("layout_only cannot apply enhancement_intent")
        if self.epub_extraction_mode is not None and self.pdf_extraction_mode != PdfExtractionMode.FAST:
            raise ValueError("cannot combine explicit pdf_extraction_mode with epub_extraction_mode")
        return self
    layout_only: bool = Field(
        False,
        description="Prepare task units from persisted structure only; no raw extraction or structure rebuild. PDF mode is not executed.",
    )
    pdf_extraction_mode: PdfExtractionMode = Field(
        PdfExtractionMode.FAST,
        description="PDF text extraction: fast | ocr | auto; independent of structure/task splitting.",
    )
    epub_extraction_mode: EpubExtractionMode | None = Field(
        None,
        description="EPUB extraction: native | image_transcription (legacy gemini_vision is accepted as an alias); independent of structure/task splitting.",
    )
    force_rebuild: bool = Field(
        False,
        description="When true, rebuild preparation artifacts before loading layout.",
    )
    structured_parser_mode: str = Field(
        "common",
        description="Structured parser mode: common | llm_enhanced",
    )
    refresh_task_units: bool = Field(
        False,
        description="When true, recompute task units for the returned layout.",
    )
    task_unit_split_mode: str | None = Field(
        None,
        description=(
            "Task-unit split mode: semantic_safe | progressive | llm_enhanced. "
            "This controls task-unit resolution only."
        ),
    )
    semantic_top_k_candidates: int | None = Field(
        None,
        description="Optional semantic rerank top-k for semantic_safe task splitting.",
    )
    include_anchor_page_evidence: bool = Field(
        False,
        description=(
            "When true, explicitly load lightweight page-boundary evidence for "
            "TOC edit-existing anchor prefill. Ordinary reader calls should keep "
            "the default false value to avoid preparation/OCR source-evidence work."
        ),
    )


class AskDocumentRequest(BaseModel):
    """Request payload for document QA endpoint."""
    doc_name: DocumentName = Field(..., description="Document name")
    query: str = Field(..., description="User question")
    top_k: int = Field(3, ge=1, le=20)
    session_id: str | None = Field(None, description="Reading session id")

    @field_validator("query")
    @classmethod
    def _require_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question_empty")
        # Validate without normalizing the user's original question.
        return value


class AskDocumentResponse(BaseModel):
    """Response payload for document QA endpoint."""
    doc_name: str
    query: str
    answer: str
    session_id: str


class StatusResponse(BaseModel):
    """Response payload for API health/status endpoint."""
    status: str
    message: str


class DocumentListItemResponse(BaseModel):
    """Lightweight document candidate for document list/search API."""

    doc_name: str
    title: str | None = None
    source: str


class DocumentListResponse(BaseModel):
    """Response payload for lightweight document discovery/search."""

    items: list[DocumentListItemResponse]
    query: str | None = None
    total: int


class ReadingContentMutationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["edit", "delete", "undo", "discard_region", "discard_all_regions", "cleanup_edit", "cleanup_restore", "cleanup_delete",
                    "region_edit", "region_apply", "region_delete",
                    "review_block_edit", "review_block_delete", "review_block_keep"]
    expected_revision: int = Field(ge=0, strict=True)
    source_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    mutation_id: str = Field(min_length=1,max_length=100)
    block_id: str | None = Field(default=None,max_length=200)
    text: str | None = Field(default=None,max_length=10000)
    region_id: str | None = Field(default=None,max_length=100)
    discard_interactions: bool | None = Field(default=None, strict=True)
    cleanup_record_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _validate_region_command(self):
        if self.action == "discard_all_regions":
            if any(value is not None for value in (self.block_id, self.region_id, self.text,
                                                   self.discard_interactions, self.cleanup_record_id)):
                raise ValueError("invalid_discard_all_regions_command")
            return self
        if self.action.startswith("review_block_"):
            if not self.region_id or not self.block_id or self.cleanup_record_id is not None:
                raise ValueError("invalid_review_block_command")
            if self.action == "review_block_edit":
                if not isinstance(self.text, str) or not self.text.strip() or self.discard_interactions is None:
                    raise ValueError("invalid_review_block_command")
            elif self.text is not None or self.discard_interactions is not None:
                raise ValueError("invalid_review_block_command")
            return self
        if not self.action.startswith("region_"):
            return self
        if not self.region_id or self.block_id is not None or self.cleanup_record_id is not None:
            raise ValueError("invalid_region_command")
        if self.action == "region_edit" or self.text is not None:
            if not isinstance(self.text, str) or not self.text.strip():
                raise ValueError("reading_text_requires_1_to_10000_characters")
        if (self.action == "region_apply" and self.discard_interactions is None
                or self.action != "region_apply" and self.discard_interactions is not None
                or self.action == "region_delete" and self.text is not None):
            raise ValueError("invalid_region_command")
        return self


class ReviewManualChangeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["modified", "deleted", "restored"]
    at: str


class RegionRepairResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str
    edited_at: str | None
    applied_text: str | None
    applied_at: str | None
    can_edit: bool
    can_apply: bool
    can_delete: bool
    blocked_reason: str | None


class SourceReviewRegionResponse(BaseModel):
    # Original coordinates and internal mapping proofs are intentionally not exposed.
    model_config = ConfigDict(extra="ignore", strict=True)
    id: str
    page_index: int = Field(ge=0)
    reason: str | None = None
    raw_candidate: str = ""
    status: Literal["unresolved"]
    block_ids: list[str]
    mapping_status: Literal["complete", "partial", "unavailable"]
    mapping_reason: Literal["never_in_body", "source_mapping_unavailable", "verified_source_overlap",
                            "partial_source_coverage", "blocks_not_materialized", "block_mapping_unavailable"]
    body_status: Literal["linked", "excluded", "unknown", "pending"]
    related_deleted_count: int = Field(ge=0)
    manual_change: ReviewManualChangeResponse | None
    repair: RegionRepairResponse | None = None


class ReviewBlockRepairResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    can_edit: bool
    can_delete: bool
    can_keep: bool
    blocked_reason: str | None


class ReadingBlockResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    block_id: str
    task_unit_id: str
    section_id: str
    chapter_id: str
    content: str
    deleted: bool
    modified: bool
    manually_edited: bool
    review_repair: ReviewBlockRepairResponse | None = None


class ReadingBlockPageResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    total: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: Literal[20]


class ReadingContentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    document_id: str
    structure_version: str | None
    revision: int = Field(ge=0)
    source_token: str
    max_chars: Literal[10000]
    disposition: Literal["needs_review", "completed"]
    regions: list[SourceReviewRegionResponse]
    can_undo: bool
    ocr_review_available: bool = False
    undo_action: str | None
    blocks: list[ReadingBlockResponse]
    block_page: ReadingBlockPageResponse | None = None
    cleanup_audit: dict[str, Any] | None = None
    refresh: "ReadingContentRefreshResponse | None" = None


class DocumentManagementItemResponse(BaseModel):
    """Lightweight document management row without heavy document payloads."""

    _ALLOWED_SOURCE_TYPES: ClassVar[frozenset[str]] = DOCUMENT_SOURCE_TYPES
    _ALLOWED_SOURCE_STATUSES: ClassVar[frozenset[str]] = (
        DOCUMENT_MANAGEMENT_SOURCE_STATUSES
    )
    _ALLOWED_PREPARATION_STATUSES: ClassVar[frozenset[str]] = (
        DOCUMENT_MANAGEMENT_PREPARATION_STATUSES
    )
    model_config = ConfigDict(extra="forbid")

    doc_name: str
    title: str | None = None
    source: str
    source_filename: str | None = None
    source_type: str = "unknown"
    source_size_bytes: int | None = Field(None, ge=0)
    source_status: str = "unknown"
    preparation_status: str = "unknown"
    review_required: bool = False
    uploaded_at: str | None = None
    updated_at: str | None = None
    last_error: str | None = None

    @staticmethod
    def _normalize_optional_text(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def _normalize_management_item(self) -> "DocumentManagementItemResponse":
        normalized_doc_name = self.doc_name.strip()
        if not normalized_doc_name:
            raise ValueError("doc_name cannot be empty")
        self.doc_name = normalized_doc_name

        normalized_source = self.source.strip()
        if not normalized_source:
            raise ValueError("source cannot be empty")
        self.source = normalized_source

        self.title = self._normalize_optional_text(self.title)
        self.source_filename = self._normalize_optional_text(self.source_filename)
        self.uploaded_at = self._normalize_optional_text(self.uploaded_at)
        self.updated_at = self._normalize_optional_text(self.updated_at)
        self.last_error = self._normalize_optional_text(self.last_error)

        normalized_source_type = self.source_type.strip().lower()
        if normalized_source_type not in self._ALLOWED_SOURCE_TYPES:
            raise ValueError(
                "source_type must be one of: "
                + ", ".join(sorted(self._ALLOWED_SOURCE_TYPES))
            )
        self.source_type = normalized_source_type

        normalized_source_status = self.source_status.strip().lower()
        if normalized_source_status not in self._ALLOWED_SOURCE_STATUSES:
            raise ValueError(
                "source_status must be one of: "
                + ", ".join(sorted(self._ALLOWED_SOURCE_STATUSES))
            )
        self.source_status = normalized_source_status

        normalized_preparation_status = self.preparation_status.strip().lower()
        if normalized_preparation_status not in self._ALLOWED_PREPARATION_STATUSES:
            raise ValueError(
                "preparation_status must be one of: "
                + ", ".join(sorted(self._ALLOWED_PREPARATION_STATUSES))
            )
        self.preparation_status = normalized_preparation_status
        return self


class DocumentManagementListResponse(BaseModel):
    """Response payload for document-management list/status API."""

    items: list[DocumentManagementItemResponse]
    query: str | None = None
    total: int


class DocumentUploadMetadataRequest(BaseModel):
    """Optional metadata fields paired with a future multipart document upload."""

    _ALLOWED_CONFLICT_POLICIES: ClassVar[frozenset[str]] = (
        DOCUMENT_UPLOAD_CONFLICT_POLICIES
    )
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(
        None,
        description="Optional display title for the uploaded document candidate.",
    )
    conflict_policy: str = Field(
        "reject",
        description="Conflict policy: reject | replace | create_distinct.",
    )

    @model_validator(mode="after")
    def _normalize_metadata(self) -> "DocumentUploadMetadataRequest":
        if self.title is not None:
            normalized_title = self.title.strip()
            self.title = normalized_title or None

        normalized_policy = self.conflict_policy.strip().lower().replace("-", "_")
        if normalized_policy not in self._ALLOWED_CONFLICT_POLICIES:
            raise ValueError(
                "conflict_policy must be one of: "
                + ", ".join(sorted(self._ALLOWED_CONFLICT_POLICIES))
            )
        self.conflict_policy = normalized_policy
        return self


class DocumentUploadResponse(BaseModel):
    """Lightweight response for a future explicit document upload route."""

    _ALLOWED_SOURCE_TYPES: ClassVar[frozenset[str]] = DOCUMENT_SOURCE_TYPES
    _ALLOWED_SOURCE_STATUSES: ClassVar[frozenset[str]] = DOCUMENT_SOURCE_STATUSES
    _ALLOWED_PREPARATION_STATUSES: ClassVar[frozenset[str]] = (
        DOCUMENT_PREPARATION_STATUSES
    )
    _ALLOWED_CONFLICT_POLICIES: ClassVar[frozenset[str]] = (
        DOCUMENT_UPLOAD_CONFLICT_POLICIES
    )
    _ALLOWED_FAILURE_REASONS: ClassVar[frozenset[str]] = (
        DOCUMENT_UPLOAD_FAILURE_REASONS
    )
    model_config = ConfigDict(extra="forbid")

    doc_name: str
    title: str | None = None
    source_filename: str
    source_type: str
    source_size_bytes: int = Field(..., ge=0)
    source_hash: str | None = None
    uploaded_at: str | None = None
    source_status: str
    preparation_status: str = "not_prepared"
    conflict_policy: str | None = None
    reason: str | None = None

    @staticmethod
    def _normalize_optional_text(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def _validate_upload_response(self) -> "DocumentUploadResponse":
        normalized_doc_name = self.doc_name.strip()
        if not normalized_doc_name:
            raise ValueError("doc_name cannot be empty")
        self.doc_name = normalized_doc_name

        normalized_filename = self.source_filename.strip()
        if not normalized_filename:
            raise ValueError("source_filename cannot be empty")
        self.source_filename = normalized_filename

        self.title = self._normalize_optional_text(self.title)
        self.source_hash = self._normalize_optional_text(self.source_hash)
        self.uploaded_at = self._normalize_optional_text(self.uploaded_at)
        self.reason = self._normalize_optional_text(self.reason)

        normalized_source_type = self.source_type.strip().lower()
        if normalized_source_type not in self._ALLOWED_SOURCE_TYPES:
            raise ValueError(
                "source_type must be one of: "
                + ", ".join(sorted(self._ALLOWED_SOURCE_TYPES))
            )
        self.source_type = normalized_source_type

        normalized_source_status = self.source_status.strip().lower()
        if normalized_source_status not in self._ALLOWED_SOURCE_STATUSES:
            raise ValueError(
                "source_status must be one of: "
                + ", ".join(sorted(self._ALLOWED_SOURCE_STATUSES))
            )
        self.source_status = normalized_source_status

        normalized_preparation_status = self.preparation_status.strip().lower()
        if normalized_preparation_status not in self._ALLOWED_PREPARATION_STATUSES:
            raise ValueError(
                "preparation_status must be one of: "
                + ", ".join(sorted(self._ALLOWED_PREPARATION_STATUSES))
            )
        self.preparation_status = normalized_preparation_status

        if self.conflict_policy is not None:
            normalized_conflict_policy = (
                self.conflict_policy.strip().lower().replace("-", "_")
            )
            if normalized_conflict_policy not in self._ALLOWED_CONFLICT_POLICIES:
                raise ValueError(
                    "conflict_policy must be one of: "
                    + ", ".join(sorted(self._ALLOWED_CONFLICT_POLICIES))
                )
            self.conflict_policy = normalized_conflict_policy

        if self.source_status == "failed":
            if self.reason is None:
                raise ValueError("failed upload response requires reason")
            if self.reason not in self._ALLOWED_FAILURE_REASONS:
                raise ValueError(
                    "reason must be one of: "
                    + ", ".join(sorted(self._ALLOWED_FAILURE_REASONS))
                )
            return self

        if self.reason is not None:
            raise ValueError("successful upload response must not include reason")

        return self


class DocumentRenameContextResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_name: str
    source_token: str = Field(pattern=r"^[0-9a-f]{64}$")


class DocumentDeleteContextResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_name: DocumentName
    backup_token: str = Field(pattern=r"^[0-9a-f]{64}$")


class DocumentLifecycleActionRequest(BaseModel):
    """Explicit request DTO for future document lifecycle mutation routes."""

    _ALLOWED_ACTIONS: ClassVar[frozenset[str]] = DOCUMENT_LIFECYCLE_ACTIONS
    model_config = ConfigDict(extra="forbid")

    doc_name: DocumentName
    action: str
    new_doc_name: DocumentName | None = None
    command_id: UUID | None = None
    expected_source_token: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    expected_backup_token: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    expected_source_hash: str | None = None
    expected_structure_version: str | None = None
    confirm: bool = False

    @staticmethod
    def _normalize_optional_text(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def _validate_lifecycle_request(self) -> "DocumentLifecycleActionRequest":
        normalized_doc_name = self.doc_name.strip()
        if not normalized_doc_name:
            raise ValueError("doc_name cannot be empty")
        self.doc_name = normalized_doc_name

        normalized_action = self.action.strip().lower().replace("-", "_")
        if normalized_action not in self._ALLOWED_ACTIONS:
            raise ValueError(
                "action must be one of: "
                + ", ".join(sorted(self._ALLOWED_ACTIONS))
            )
        self.action = normalized_action

        self.new_doc_name = self._normalize_optional_text(self.new_doc_name)
        self.expected_source_hash = self._normalize_optional_text(
            self.expected_source_hash
        )
        self.expected_structure_version = self._normalize_optional_text(
            self.expected_structure_version
        )

        if self.expected_backup_token is not None and self.action != "delete":
            raise ValueError("backup identity is only valid for delete action")

        if self.action == "rename":
            if self.new_doc_name is None:
                raise ValueError("rename action requires new_doc_name")
            if self.new_doc_name == self.doc_name:
                raise ValueError("rename action requires a different new_doc_name")
            if self.command_id is None or self.expected_source_token is None:
                raise ValueError("rename requires command_id and expected_source_token")
            return self

        if self.command_id is not None or self.expected_source_token is not None:
            raise ValueError("command identity is only valid for rename action")
        if self.new_doc_name is not None:
            raise ValueError("new_doc_name is only valid for rename action")
        return self


class DocumentLifecycleActionResponse(BaseModel):
    """Lightweight response DTO for explicit document lifecycle mutations."""

    _ALLOWED_ACTIONS: ClassVar[frozenset[str]] = DOCUMENT_LIFECYCLE_ACTIONS
    _ALLOWED_STATUSES: ClassVar[frozenset[str]] = DOCUMENT_LIFECYCLE_STATUSES
    _ALLOWED_REASONS: ClassVar[frozenset[str]] = (
        DOCUMENT_LIFECYCLE_FAILURE_REASONS
    )
    _REASON_REQUIRED_STATUSES: ClassVar[frozenset[str]] = (
        DOCUMENT_LIFECYCLE_REASON_REQUIRED_STATUSES
    )
    model_config = ConfigDict(extra="forbid")

    doc_name: str
    action: str
    status: str
    new_doc_name: str | None = None
    reason: str | None = None
    source_affected: bool = False
    structured_artifacts_affected: bool = False
    derived_resources_affected: bool = False
    archived: bool | None = None
    deleted: bool | None = None
    recovery_required: bool = False
    operation_id: str | None = None

    @staticmethod
    def _normalize_optional_text(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def _validate_lifecycle_response(self) -> "DocumentLifecycleActionResponse":
        normalized_doc_name = self.doc_name.strip()
        if not normalized_doc_name:
            raise ValueError("doc_name cannot be empty")
        self.doc_name = normalized_doc_name

        normalized_action = self.action.strip().lower().replace("-", "_")
        if normalized_action not in self._ALLOWED_ACTIONS:
            raise ValueError(
                "action must be one of: "
                + ", ".join(sorted(self._ALLOWED_ACTIONS))
            )
        self.action = normalized_action

        normalized_status = self.status.strip().lower().replace("-", "_")
        if normalized_status not in self._ALLOWED_STATUSES:
            raise ValueError(
                "status must be one of: "
                + ", ".join(sorted(self._ALLOWED_STATUSES))
            )
        self.status = normalized_status

        self.new_doc_name = self._normalize_optional_text(self.new_doc_name)
        self.reason = self._normalize_optional_text(self.reason)

        if self.action == "rename":
            if self.status == "accepted" and self.new_doc_name is None:
                raise ValueError("accepted rename response requires new_doc_name")
        elif self.new_doc_name is not None:
            raise ValueError("new_doc_name is only valid for rename action")

        if self.status in self._REASON_REQUIRED_STATUSES:
            if self.reason is None:
                raise ValueError(f"{self.status} lifecycle response requires reason")
            if self.reason not in self._ALLOWED_REASONS:
                raise ValueError(
                    "reason must be one of: "
                    + ", ".join(sorted(self._ALLOWED_REASONS))
                )
            return self

        if self.reason is not None:
            raise ValueError("accepted lifecycle response must not include reason")

        return self


class SectionTaskRequest(BaseModel):
    """Request payload for section-summary / section-quiz endpoints."""

    doc_name: DocumentName = Field(..., description="Document name")
    section_id: str = Field(..., description="Target structured section id")
    task_unit_split_mode: str | None = Field(
        None,
        description=(
            "Task-unit split mode: semantic_safe | progressive | llm_enhanced. "
            "This controls task-unit resolution only, not structured parser mode."
        ),
    )
    semantic_top_k_candidates: int | None = Field(
        None,
        description=(
            "Optional semantic rerank top-k for semantic_safe split mode. "
            "Larger values may improve semantic cut precision but can be slower."
        ),
    )
    refresh_summary: bool = Field(
        False,
        description=(
            "When true, force regenerate section/chapter summary and overwrite cache. "
            "When false, reuse cached summary artifact when valid."
        ),
    )
    refresh_quiz: bool = Field(
        False,
        description=(
            "When true, force regenerate section/chapter quiz and overwrite cache. "
            "When false, reuse cached quiz artifact when valid."
        ),
    )


class SectionTaskResponse(BaseModel):
    """Response payload for section task endpoints."""

    doc_name: str
    section_id: str
    success: bool
    result: str | None
    reason: str | None
    cache_hit: bool | None = None


class QuizQuestionResponse(BaseModel):
    """Structured quiz question response DTO."""

    question_id: str
    question_text: str
    answer_text: str


class SectionQuizResponse(BaseModel):
    """Response payload for section-quiz endpoint."""

    doc_name: str
    section_id: str
    success: bool
    questions: list[QuizQuestionResponse] | None
    reason: str | None
    cache_hit: bool | None = None


class SummarizeChapterRequest(BaseModel):
    """Request payload for chapter-summary endpoint."""

    doc_name: DocumentName = Field(..., description="Document name")
    chapter_title: str | None = Field(
        None,
        description=(
            "Exact chapter title. Optional when chapter_id is provided. "
            "When both chapter_id and chapter_title are provided, chapter_id wins."
        ),
    )
    chapter_id: str | None = Field(
        None,
        description=(
            "Stable chapter identifier from task-layout response. "
            "Preferred target for duplicate chapter titles."
        ),
    )
    task_unit_split_mode: str | None = Field(
        None,
        description=(
            "Task-unit split mode: semantic_safe | progressive | llm_enhanced. "
            "This controls task-unit resolution only, not structured parser mode."
        ),
    )
    semantic_top_k_candidates: int | None = Field(
        None,
        description=(
            "Optional semantic rerank top-k for semantic_safe split mode. "
            "Larger values may improve semantic cut precision but can be slower."
        ),
    )
    refresh_summary: bool = Field(
        False,
        description=(
            "When true, force regenerate chapter summary and overwrite cache. "
            "When false, reuse cached chapter summary artifact when valid."
        ),
    )

    @model_validator(mode="after")
    def _validate_target(self) -> "SummarizeChapterRequest":
        chapter_id = (self.chapter_id or "").strip()
        chapter_title = (self.chapter_title or "").strip()
        if not chapter_id and not chapter_title:
            raise ValueError("chapter_id or chapter_title must be provided")
        if not chapter_id:
            self.chapter_id = None
        else:
            self.chapter_id = chapter_id
        if not chapter_title:
            self.chapter_title = None
        else:
            self.chapter_title = chapter_title
        return self


class SummarizeChapterResponse(BaseModel):
    """Response payload for chapter-summary endpoint."""

    doc_name: str
    chapter_title: str
    success: bool
    result: str | None
    reason: str | None
    cache_hit: bool | None = None


class ChapterQuizRequest(BaseModel):
    """Request payload for chapter-quiz endpoint."""

    doc_name: DocumentName = Field(..., description="Document name")
    chapter_title: str | None = Field(
        None,
        description=(
            "Exact chapter title. Optional when chapter_id is provided. "
            "When both chapter_id and chapter_title are provided, chapter_id wins."
        ),
    )
    chapter_id: str | None = Field(
        None,
        description=(
            "Stable chapter identifier from task-layout response. "
            "Preferred target for duplicate chapter titles."
        ),
    )
    task_unit_split_mode: str | None = Field(
        None,
        description=(
            "Task-unit split mode: semantic_safe | progressive | llm_enhanced. "
            "This controls task-unit resolution only, not structured parser mode."
        ),
    )
    semantic_top_k_candidates: int | None = Field(
        None,
        description=(
            "Optional semantic rerank top-k for semantic_safe split mode. "
            "Larger values may improve semantic cut precision but can be slower."
        ),
    )
    refresh_quiz: bool = Field(
        False,
        description=(
            "When true, force regenerate chapter quiz and overwrite cache. "
            "When false, reuse cached chapter quiz artifact when valid."
        ),
    )

    @model_validator(mode="after")
    def _validate_target(self) -> "ChapterQuizRequest":
        chapter_id = (self.chapter_id or "").strip()
        chapter_title = (self.chapter_title or "").strip()
        if not chapter_id and not chapter_title:
            raise ValueError("chapter_id or chapter_title must be provided")
        if not chapter_id:
            self.chapter_id = None
        else:
            self.chapter_id = chapter_id
        if not chapter_title:
            self.chapter_title = None
        else:
            self.chapter_title = chapter_title
        return self


class ChapterQuizResponse(BaseModel):
    """Response payload for chapter-quiz endpoint."""

    doc_name: str
    chapter_title: str
    success: bool
    questions: list[QuizQuestionResponse] | None
    reason: str | None
    cache_hit: bool | None = None


class ArtifactAvailabilityResponse(BaseModel):
    """Lightweight artifact availability metadata without heavy task payload."""

    has_summary: bool = False
    has_quiz: bool = False
    summary_cache_valid: bool | None = None
    quiz_cache_valid: bool | None = None
    summary_invalid_reason: str | None = None
    quiz_invalid_reason: str | None = None
    summary_generated_at: str | None = None
    quiz_generated_at: str | None = None


class ReadingInteractionAvailabilitySlotResponse(BaseModel):
    """Lightweight interaction state for a block menu without artifact payload."""

    model_config = ConfigDict(extra="forbid")

    interaction_type: str
    status: str = "not_generated"
    artifact_id: str | None = None
    session_id: str | None = None
    reason: str | None = None
    generated_at: str | None = None
    updated_at: str | None = None

    @model_validator(mode="after")
    def _validate_slot(self) -> "ReadingInteractionAvailabilitySlotResponse":
        interaction_type = self.interaction_type.strip()
        status = self.status.strip()
        if interaction_type not in READING_INTERACTION_TYPES:
            raise ValueError(
                "interaction_type must be one of: "
                + ", ".join(sorted(READING_INTERACTION_TYPES))
            )
        if status not in READING_INTERACTION_STATUSES:
            raise ValueError(
                "status must be one of: "
                + ", ".join(sorted(READING_INTERACTION_STATUSES))
            )
        if (
            status in CRITICAL_THINKING_ONLY_STATUSES
            and interaction_type != "critical_thinking_session"
        ):
            raise ValueError(
                f"status '{status}' is only valid for critical_thinking_session"
            )
        if status in READING_INTERACTION_REASON_REQUIRED_STATUSES and not (
            self.reason or ""
        ).strip():
            raise ValueError(f"status '{status}' requires reason")
        if status == "not_generated" and (self.artifact_id or self.session_id):
            raise ValueError(
                "not_generated availability must not include artifact_id or session_id"
            )

        self.interaction_type = interaction_type
        self.status = status
        self.artifact_id = self._normalize_optional_string(self.artifact_id)
        self.session_id = self._normalize_optional_string(self.session_id)
        self.reason = self._normalize_optional_string(self.reason)
        self.generated_at = self._normalize_optional_string(self.generated_at)
        self.updated_at = self._normalize_optional_string(self.updated_at)
        return self

    @staticmethod
    def _normalize_optional_string(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None


class ContentBlockInteractionAvailabilityResponse(BaseModel):
    """Menu-ready block interaction availability without block text or payloads."""

    model_config = ConfigDict(extra="forbid")

    insight: ReadingInteractionAvailabilitySlotResponse | None = None
    quiz: ReadingInteractionAvailabilitySlotResponse | None = None
    critical_thinking: ReadingInteractionAvailabilitySlotResponse | None = None

    @model_validator(mode="after")
    def _validate_slot_types(self) -> "ContentBlockInteractionAvailabilityResponse":
        expected_types = {
            "insight": "analysis",
            "quiz": "quiz",
            "critical_thinking": "critical_thinking_session",
        }
        for field_name, expected_type in expected_types.items():
            slot = getattr(self, field_name)
            if slot is None:
                continue
            if slot.interaction_type != expected_type:
                raise ValueError(
                    f"{field_name} availability requires interaction_type='{expected_type}'"
                )
        return self


class GetDocumentTaskLayoutRequest(BaseModel):
    """Request payload for document task-layout endpoint."""

    doc_name: DocumentName = Field(..., description="Document name")
    refresh_task_units: bool = Field(
        False,
        description=(
            "Read-only endpoint: true returns 409 with explicit preparation guidance. "
            "Use /documents/prepare-task-layout for recompute/repair. False reads valid persisted units."
        ),
    )
    task_unit_split_mode: str | None = Field(
        None,
        description=(
            "Task-unit split mode: semantic_safe | progressive | llm_enhanced. "
            "Validates persisted layout compatibility; never resolves units on this read endpoint."
        ),
    )
    semantic_top_k_candidates: int | None = Field(
        None,
        description=(
            "Optional semantic rerank top-k for semantic_safe split mode. "
            "Larger values may improve semantic cut precision but can be slower."
        ),
    )
    include_anchor_page_evidence: bool = Field(
        False,
        description=(
            "When true, explicitly load lightweight page-boundary evidence for "
            "TOC edit-existing anchor prefill. Ordinary reader calls should keep "
            "the default false value to avoid preparation/OCR source-evidence work."
        ),
    )


class GetTaskUnitContentRequest(BaseModel):
    """Path-parameter request contract for on-demand task-unit content lookup."""

    doc_name: DocumentName = Field(..., description="Document name")
    task_unit_id: str = Field(
        ...,
        description="Stable task unit id from task-layout response",
    )
    segmented: bool = Field(
        False,
        description=(
            "When true, return explicit opt-in deterministic segmented content blocks. "
            "When false, preserve compatibility-safe default content-block behavior."
        ),
    )
    include_raw_content: bool = Field(
        False,
        description=(
            "When true, include legacy raw task-unit `content` string for compatibility/debug. "
            "When false, prefer content-block-first payload without raw content duplication."
        ),
    )


class BatchTaskUnitContentRequest(BaseModel):
    """Request payload for batched on-demand task-unit content lookup."""

    task_unit_ids: list[str] = Field(
        ..., min_length=1, max_length=MAX_TASK_UNIT_CONTENT_IDS,
        description="1–20 ordered unique stable task-unit ids from task-layout response.",
    )
    segmented: bool = Field(
        False,
        description=(
            "When true, return explicit opt-in deterministic segmented content blocks "
            "for every requested task unit."
        ),
    )
    include_raw_content: bool = Field(
        False,
        description=(
            "When true, include legacy raw task-unit `content` strings for compatibility/debug. "
            "When false, prefer content-block-first payload without raw content duplication."
        ),
    )

    @model_validator(mode="after")
    def _validate_task_unit_ids(self) -> "BatchTaskUnitContentRequest":
        normalized_ids: list[str] = []
        seen: set[str] = set()
        duplicates: list[str] = []
        for task_unit_id in self.task_unit_ids:
            normalized_task_unit_id = task_unit_id.strip()
            if not normalized_task_unit_id:
                raise ValueError("task_unit_ids cannot contain empty values")
            if normalized_task_unit_id in seen:
                duplicates.append(normalized_task_unit_id)
            seen.add(normalized_task_unit_id)
            normalized_ids.append(normalized_task_unit_id)

        if not normalized_ids:
            raise ValueError("task_unit_ids cannot be empty")
        if duplicates:
            raise ValueError(
                "duplicate task_unit_ids in request: "
                + ", ".join(sorted(set(duplicates)))
            )

        self.task_unit_ids = normalized_ids
        return self


class TaskUnitMetadataResponse(BaseModel):
    """Task-unit metadata payload for frontend layout rendering."""

    unit_id: str
    title: str | None
    container_title: str | None
    source_section_ids: list[str]
    is_fallback_generated: bool
    artifacts: ArtifactAvailabilityResponse | None = None


class ArtifactTargetRefResponse(BaseModel):
    """Public API metadata-only artifact target reference."""

    _ALLOWED_METADATA_KEYS: ClassVar[frozenset[str]] = ARTIFACT_TARGET_METADATA_GLOSSARY_KEYS

    target_level: ArtifactTargetLevel
    document_id: str | None = None
    chapter_id: str | None = None
    section_id: str | None = None
    task_unit_id: str | None = None
    content_block_id: str | None = None
    metadata: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_content_endpoint_target_constraints(self) -> "ArtifactTargetRefResponse":
        if self.target_level == ArtifactTargetLevel.CONTENT_BLOCK:
            if not (self.task_unit_id or "").strip():
                raise ValueError(
                    "content_block target_level requires task_unit_id in task-unit content response"
                )
            if not (self.content_block_id or "").strip():
                raise ValueError(
                    "content_block target_level requires content_block_id in task-unit content response"
                )

        if self.target_level == ArtifactTargetLevel.TASK_UNIT:
            if not (self.task_unit_id or "").strip():
                raise ValueError(
                    "task_unit target_level requires task_unit_id in task-unit content response"
                )

        if self.metadata is not None:
            unknown_keys = set(self.metadata.keys()) - self._ALLOWED_METADATA_KEYS
            if unknown_keys:
                raise ValueError(
                    "artifact target metadata contains unsupported keys: "
                    + ", ".join(sorted(unknown_keys))
                )
        return self


class ArtifactAwareInteractionMetadataResponse(BaseModel):
    """Metadata-only context provenance for artifact-aware interaction responses.

    This schema distinguishes primary source evidence from secondary lower-level
    artifact references. It intentionally does not embed child artifact payloads.
    """

    _ALLOWED_CONTEXT_MODES: ClassVar[frozenset[str]] = ARTIFACT_CONTEXT_MODES
    model_config = ConfigDict(extra="forbid")

    artifact_context_mode: str = Field(
        "none",
        description=(
            "Secondary artifact context mode: none | referenced | compacted | pruned."
        ),
    )
    primary_source_evidence_ids: list[str] = Field(default_factory=list)
    referenced_artifact_ids: list[str] = Field(default_factory=list)
    referenced_artifact_types: list[str] = Field(default_factory=list)
    referenced_artifact_target_levels: list[ArtifactTargetLevel] = Field(default_factory=list)
    coverage_counts: dict[str, int] = Field(default_factory=dict)
    deduplication_hint_applied: bool = False
    abstraction_hint_applied: bool = False
    artifact_context_pruned_reason: str | None = None

    @staticmethod
    def _normalize_string_list(values: list[str], *, field_name: str) -> list[str]:
        normalized: list[str] = []
        for value in values:
            normalized_value = value.strip()
            if not normalized_value:
                raise ValueError(f"{field_name} cannot contain empty values")
            normalized.append(normalized_value)
        return normalized

    @model_validator(mode="after")
    def _validate_artifact_context_metadata(self) -> "ArtifactAwareInteractionMetadataResponse":
        normalized_mode = self.artifact_context_mode.strip().lower().replace("-", "_")
        if normalized_mode not in self._ALLOWED_CONTEXT_MODES:
            raise ValueError(
                "artifact_context_mode must be one of: "
                + ", ".join(sorted(self._ALLOWED_CONTEXT_MODES))
            )
        self.artifact_context_mode = normalized_mode

        self.primary_source_evidence_ids = self._normalize_string_list(
            self.primary_source_evidence_ids,
            field_name="primary_source_evidence_ids",
        )
        self.referenced_artifact_ids = self._normalize_string_list(
            self.referenced_artifact_ids,
            field_name="referenced_artifact_ids",
        )
        self.referenced_artifact_types = self._normalize_string_list(
            self.referenced_artifact_types,
            field_name="referenced_artifact_types",
        )

        normalized_counts: dict[str, int] = {}
        for raw_key, count in self.coverage_counts.items():
            key = raw_key.strip()
            if not key:
                raise ValueError("coverage_counts cannot contain empty keys")
            if count < 0:
                raise ValueError("coverage_counts cannot contain negative values")
            normalized_counts[key] = count
        self.coverage_counts = normalized_counts

        if self.artifact_context_pruned_reason is not None:
            pruned_reason = self.artifact_context_pruned_reason.strip()
            self.artifact_context_pruned_reason = pruned_reason or None

        if self.artifact_context_mode == "none" and self.referenced_artifact_ids:
            raise ValueError(
                "artifact_context_mode=none cannot include referenced_artifact_ids"
            )

        return self


class ReadingInteractionTargetRequest(BaseModel):
    """Public id-based target contract for reading interaction routes."""

    _ALLOWED_TARGET_TYPES: ClassVar[frozenset[str]] = READING_INTERACTION_TARGET_TYPES
    model_config = ConfigDict(extra="forbid")

    doc_name: DocumentName = Field(..., description="Document name.")
    target_type: str = Field(
        ...,
        description=(
            "Reading target type: document | book | chapter | section | "
            "task_unit | content_block."
        ),
    )
    chapter_id: str | None = Field(
        None,
        description="Required for chapter targets; optional parent check for descendants.",
    )
    section_id: str | None = Field(
        None,
        description="Required for section targets; optional parent check for task units.",
    )
    task_unit_id: str | None = Field(
        None,
        description="Required for task_unit and content_block targets.",
    )
    content_block_id: str | None = Field(
        None,
        description="Required for content_block targets.",
    )
    source_structure_version: int | None = Field(
        None,
        ge=0,
        description="Optional client-observed structure version for stale-target checks.",
    )
    source_hash: str | None = Field(
        None,
        description="Optional client-observed source hash for stale-target checks.",
    )

    @staticmethod
    def _normalize_optional_id(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def _validate_target_shape(self) -> "ReadingInteractionTargetRequest":
        normalized_doc_name = self.doc_name.strip()
        if not normalized_doc_name:
            raise ValueError("doc_name cannot be empty")
        self.doc_name = normalized_doc_name

        normalized_target_type = self.target_type.strip().lower().replace("-", "_")
        if normalized_target_type == "book":
            normalized_target_type = "document"
        if normalized_target_type not in self._ALLOWED_TARGET_TYPES:
            raise ValueError(
                "target_type must be one of: "
                + ", ".join(sorted(self._ALLOWED_TARGET_TYPES - {"book"}))
            )
        self.target_type = normalized_target_type

        self.chapter_id = self._normalize_optional_id(self.chapter_id)
        self.section_id = self._normalize_optional_id(self.section_id)
        self.task_unit_id = self._normalize_optional_id(self.task_unit_id)
        self.content_block_id = self._normalize_optional_id(self.content_block_id)
        self.source_hash = self._normalize_optional_id(self.source_hash)

        if normalized_target_type == "document":
            if (
                self.chapter_id
                or self.section_id
                or self.task_unit_id
                or self.content_block_id
            ):
                raise ValueError("document target must not include child target ids")
            return self

        if normalized_target_type == "chapter":
            if self.chapter_id is None:
                raise ValueError("chapter target requires chapter_id")
            if self.section_id or self.task_unit_id or self.content_block_id:
                raise ValueError(
                    "chapter target must not include section_id, "
                    "task_unit_id, or content_block_id"
                )
            return self

        if normalized_target_type == "section":
            if self.section_id is None:
                raise ValueError("section target requires section_id")
            if self.task_unit_id or self.content_block_id:
                raise ValueError(
                    "section target must not include task_unit_id or content_block_id"
                )
            return self

        if normalized_target_type == "task_unit":
            if self.task_unit_id is None:
                raise ValueError("task_unit target requires task_unit_id")
            if self.content_block_id:
                raise ValueError("task_unit target must not include content_block_id")
            return self

        if self.task_unit_id is None:
            raise ValueError("content_block target requires task_unit_id")
        if self.content_block_id is None:
            raise ValueError("content_block target requires content_block_id")
        return self


class ReadingInteractionTargetResponse(BaseModel):
    """Resolved target metadata echoed by reading interaction responses."""

    _ALLOWED_TARGET_TYPES: ClassVar[frozenset[str]] = READING_INTERACTION_TARGET_TYPES
    model_config = ConfigDict(extra="forbid")

    doc_name: str
    target_type: str
    target_id: str
    document_id: str | None = None
    document_title: str | None = None
    chapter_id: str | None = None
    section_id: str | None = None
    task_unit_id: str | None = None
    content_block_id: str | None = None
    title: str | None = None

    @staticmethod
    def _normalize_optional_string(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def _normalize_target_metadata(self) -> "ReadingInteractionTargetResponse":
        doc_name = self.doc_name.strip()
        target_id = self.target_id.strip()
        if not doc_name:
            raise ValueError("doc_name cannot be empty")
        if not target_id:
            raise ValueError("target_id cannot be empty")
        self.doc_name = doc_name
        self.target_id = target_id

        normalized_target_type = self.target_type.strip().lower().replace("-", "_")
        if normalized_target_type == "book":
            normalized_target_type = "document"
        if normalized_target_type not in self._ALLOWED_TARGET_TYPES:
            raise ValueError(
                "target_type must be one of: "
                + ", ".join(sorted(self._ALLOWED_TARGET_TYPES - {"book"}))
            )
        self.target_type = normalized_target_type

        self.document_id = self._normalize_optional_string(self.document_id)
        self.document_title = self._normalize_optional_string(self.document_title)
        self.chapter_id = self._normalize_optional_string(self.chapter_id)
        self.section_id = self._normalize_optional_string(self.section_id)
        self.task_unit_id = self._normalize_optional_string(self.task_unit_id)
        self.content_block_id = self._normalize_optional_string(self.content_block_id)
        self.title = self._normalize_optional_string(self.title)
        return self


class ReadingInteractionResponseEnvelope(BaseModel):
    """Shared metadata envelope for future reading interaction responses."""

    _ALLOWED_INTERACTION_TYPES: ClassVar[frozenset[str]] = READING_INTERACTION_TYPES
    _ALLOWED_STATUSES: ClassVar[frozenset[str]] = READING_INTERACTION_STATUSES
    _CRITICAL_THINKING_ONLY_STATUSES: ClassVar[frozenset[str]] = (
        CRITICAL_THINKING_ONLY_STATUSES
    )
    _REASON_REQUIRED_STATUSES: ClassVar[frozenset[str]] = (
        READING_INTERACTION_REASON_REQUIRED_STATUSES
    )
    model_config = ConfigDict(extra="forbid")

    target: ReadingInteractionTargetResponse
    interaction_type: str
    status: str
    artifact_id: str | None = None
    session_id: str | None = None
    generated_at: str | None = None
    updated_at: str | None = None
    schema_version: str | None = None
    prompt_instruction_version: str | None = None
    source_structure_version: int | None = Field(None, ge=0)
    source_hash: str | None = None
    reason: str | None = None
    artifact_context_metadata: ArtifactAwareInteractionMetadataResponse | None = None

    @staticmethod
    def _normalize_optional_string(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def _validate_envelope(self) -> "ReadingInteractionResponseEnvelope":
        interaction_type = self.interaction_type.strip().lower().replace("-", "_")
        if interaction_type not in self._ALLOWED_INTERACTION_TYPES:
            raise ValueError(
                "interaction_type must be one of: "
                + ", ".join(sorted(self._ALLOWED_INTERACTION_TYPES))
            )
        self.interaction_type = interaction_type

        status = self.status.strip().lower().replace("-", "_")
        if status not in self._ALLOWED_STATUSES:
            raise ValueError(
                "status must be one of: "
                + ", ".join(sorted(self._ALLOWED_STATUSES))
            )
        self.status = status

        if (
            status in self._CRITICAL_THINKING_ONLY_STATUSES
            and interaction_type != "critical_thinking_session"
        ):
            raise ValueError(
                f"status '{status}' is only valid for critical_thinking_session"
            )

        self.artifact_id = self._normalize_optional_string(self.artifact_id)
        self.session_id = self._normalize_optional_string(self.session_id)
        self.generated_at = self._normalize_optional_string(self.generated_at)
        self.updated_at = self._normalize_optional_string(self.updated_at)
        self.schema_version = self._normalize_optional_string(self.schema_version)
        self.prompt_instruction_version = self._normalize_optional_string(
            self.prompt_instruction_version
        )
        self.source_hash = self._normalize_optional_string(self.source_hash)
        self.reason = self._normalize_optional_string(self.reason)

        if status in self._REASON_REQUIRED_STATUSES and self.reason is None:
            raise ValueError(f"status '{status}' requires reason")

        if status == "not_generated" and (self.artifact_id or self.session_id):
            raise ValueError("not_generated response must not include artifact_id or session_id")

        return self


class AnalysisArtifactPayloadResponse(BaseModel):
    """Compact analysis artifact payload for inline reading interaction UI."""

    model_config = ConfigDict(extra="forbid")

    summary: str
    reasoning: str
    interpretation: str
    explanation: str | None = None
    key_points: list[str] = Field(default_factory=list)

    @staticmethod
    def _normalize_required_text(value: str, *, field_name: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError(f"{field_name} cannot be empty")
        return normalized

    @staticmethod
    def _normalize_optional_text(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def _validate_payload(self) -> "AnalysisArtifactPayloadResponse":
        self.summary = self._normalize_required_text(
            self.summary,
            field_name="summary",
        )
        self.reasoning = self._normalize_required_text(
            self.reasoning,
            field_name="reasoning",
        )
        self.interpretation = self._normalize_required_text(
            self.interpretation,
            field_name="interpretation",
        )
        self.explanation = self._normalize_optional_text(self.explanation)

        normalized_key_points: list[str] = []
        for key_point in self.key_points:
            normalized = key_point.strip()
            if not normalized:
                raise ValueError("key_points cannot contain empty values")
            normalized_key_points.append(normalized)
        self.key_points = normalized_key_points
        return self


class TranslationReadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_name: DocumentName = Field(..., strict=True, min_length=1, max_length=255)
    content_block_id: str = Field(..., strict=True, min_length=1, max_length=255)

    @model_validator(mode="after")
    def _validate_translation(self):
        self.content_block_id = self.content_block_id.strip()
        if not self.doc_name or not self.content_block_id:
            raise ValueError("translation_missing_target")
        return self


class TranslationStatusRequest(TranslationReadRequest):
    target_language: str = Field(..., strict=True, max_length=32,
                                 description="Required registered language code, e.g. en or zh.")
    source_language: str | None = Field(None, strict=True, max_length=32,
        description="Translate from. Omitted/null uses the existing document profile language.")

    @model_validator(mode="after")
    def _validate_languages(self):
        from section_tasks.translation_records import interactive_language
        self.target_language = interactive_language(self.target_language, field="target_language")
        if self.source_language is not None:
            self.source_language = interactive_language(self.source_language, field="source_language")
        return self


class TranslationInteractionRequest(TranslationStatusRequest):
    mutation_id: str | None = Field(None, strict=True, min_length=1, max_length=100, pattern=r".*\S.*")
    retry_operation_id: str | None = Field(None, strict=True, min_length=1, max_length=255)
    acknowledge_possible_duplicate_cost: bool = Field(False, strict=True)
    expected_content_hash: str | None = Field(None, strict=True, min_length=1)
    expected_reading_revision: int | None = Field(None, strict=True, ge=0)

    @model_validator(mode="after")
    def _retry_bundle(self):
        if self.retry_operation_id is not None:
            if (not self.retry_operation_id.strip() or not self.mutation_id
                    or not self.source_language or not self.acknowledge_possible_duplicate_cost
                    or not self.expected_content_hash or self.expected_reading_revision is None
                    or 'translation:' + self.mutation_id == self.retry_operation_id):
                raise ValueError('translation_retry_invalid')
        elif (self.acknowledge_possible_duplicate_cost or self.expected_content_hash is not None
              or self.expected_reading_revision is not None):
            raise ValueError('translation_retry_invalid')
        return self


class TranslationInteractionEnvelope(BaseModel):
    """Durable result binding; untranslatable is explicitly not persisted."""

    model_config = ConfigDict(extra="forbid")
    target: ReadingInteractionTargetResponse
    interaction_type: Literal["translate"] = "translate"
    status: Literal["completed", "partial", "untranslatable"]
    source_structure_version: int | None = Field(None, ge=0)
    reading_revision: int = Field(..., ge=0)
    effective_content_hash: str
    schema_version: Literal["translation_interaction_v1"] = "translation_interaction_v1"
    prompt_instruction_version: str
    persisted: bool = False


class TranslationSavedRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_language: str
    target_language: str
    status: Literal["completed", "partial"]
    translated_text: str = Field(min_length=1)
    generated_at: str
    updated_at: str
    revision: int = Field(ge=1)
    mutation_id: str
    effective_content_hash: str


class TranslationReadResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: ReadingInteractionTargetResponse
    language_codes: list[str]
    default_source_language: str | None
    effective_content_hash: str
    reading_revision: int = Field(ge=0)
    translations: list[TranslationSavedRecord]


class TranslationStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: ReadingInteractionTargetResponse
    source_language: str
    target_language: str
    effective_content_hash: str
    reading_revision: int = Field(ge=0)
    state: Literal['missing', 'ready', 'claimed', 'running', 'partial', 'unknown', 'failed', 'stale']
    operation_id: str | None
    outcome_uncertain: bool
    retry_allowed: bool
    record: TranslationSavedRecord | None

    @model_validator(mode="after")
    def _coherent(self):
        if self.retry_allowed != (self.state in ('unknown', 'failed') and self.operation_id is not None):
            raise ValueError('translation_status_invalid')
        if (self.state == 'ready') != (self.record is not None):
            raise ValueError('translation_status_invalid')
        if self.state not in ('ready', 'missing') and not self.operation_id:
            raise ValueError('translation_status_invalid')
        if self.record and (self.record.source_language != self.source_language
                or self.record.target_language != self.target_language
                or self.record.effective_content_hash != self.effective_content_hash):
            raise ValueError('translation_status_invalid')
        return self


class TranslationInteractionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_language: str
    target_language: str
    translated_text: str | None


class TranslationInteractionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    envelope: TranslationInteractionEnvelope
    payload: TranslationInteractionPayload
    record: TranslationSavedRecord | None = None

    @model_validator(mode="after")
    def _validate_translation_result(self):
        text = self.payload.translated_text
        if self.envelope.status == "untranslatable":
            if text is not None:
                raise ValueError("untranslatable requires null text")
        elif not text or not text.strip():
            raise ValueError("translation requires nonempty text")
        if self.envelope.persisted != (self.record is not None):
            raise ValueError("translation persistence requires a saved record")
        if self.record is not None and (
                self.record.status != self.envelope.status
                or self.record.effective_content_hash != self.envelope.effective_content_hash
                or self.record.source_language != self.payload.source_language
                or self.record.target_language != self.payload.target_language
                or self.record.translated_text != self.payload.translated_text):
            raise ValueError("translation response must match its committed record")
        return self


class TranslationInteractionErrorResponse(BaseModel):
    detail: str


class SummaryInteractionReadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: ReadingInteractionTargetRequest


class SummaryInteractionGenerateRequest(SummaryInteractionReadRequest):
    """Generate reuses current output; the refresh route replaces only this target."""


class SummaryInteractionRefreshRequest(SummaryInteractionGenerateRequest):
    pass


class SummaryPayloadResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    headline: str = Field(min_length=1, max_length=300)
    body: str = Field(min_length=1, max_length=12000)
    key_points: list[str] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def _validate_summary(self) -> "SummaryPayloadResponse":
        from section_tasks.summary_note_contracts import SummaryPayload
        SummaryPayload.from_dict(self.model_dump())
        return self


class SummaryInteractionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    envelope: ReadingInteractionResponseEnvelope
    payload: SummaryPayloadResponse | None = None

    @model_validator(mode="after")
    def _validate_summary_response(self) -> "SummaryInteractionResponse":
        if self.envelope.interaction_type != "summary":
            raise ValueError("summary envelope required")
        if (self.envelope.status == "completed") != (self.payload is not None):
            raise ValueError("summary payload required only for completed status")
        return self


class NoteReadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: ReadingInteractionTargetRequest


class NoteSaveRequest(NoteReadRequest):
    text: str = Field(min_length=1, max_length=10000)
    expected_revision: int = Field(ge=0, strict=True)
    mutation_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    target_token: str = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def _validate_note(self) -> "NoteSaveRequest":
        from section_tasks.summary_note_contracts import validate_note_text
        validate_note_text(self.text)
        return self


class NoteDeleteRequest(NoteReadRequest):
    expected_revision: int = Field(ge=1, strict=True)
    target_token: str = Field(min_length=1, max_length=256)


class NotePayloadResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    note_id: str
    text: str = Field(min_length=1, max_length=10000)
    revision: int = Field(ge=1)
    created_at: str
    updated_at: str


class NoteResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: ReadingInteractionTargetResponse
    target_token: str
    note: NotePayloadResponse | None = None
    max_chars: int = 10000
    source_stale: bool = False


class AnalysisInteractionReadRequest(BaseModel):
    """Request payload for reading an existing analysis artifact state."""

    model_config = ConfigDict(extra="forbid")

    target: ReadingInteractionTargetRequest


class AnalysisInteractionGenerateRequest(BaseModel):
    """Request payload for generating an analysis artifact for a reading target."""

    model_config = ConfigDict(extra="forbid")

    target: ReadingInteractionTargetRequest
    prompt_instruction_version: str | None = None

    @staticmethod
    def _normalize_optional_string(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def _normalize_generation_options(self) -> "AnalysisInteractionGenerateRequest":
        self.prompt_instruction_version = self._normalize_optional_string(
            self.prompt_instruction_version
        )
        return self


class AnalysisInteractionRefreshRequest(AnalysisInteractionGenerateRequest):
    """Request payload for explicitly regenerating an analysis artifact."""


class AnalysisInteractionResponse(BaseModel):
    """Read/generate response for analysis artifacts using the shared envelope."""

    model_config = ConfigDict(extra="forbid")

    envelope: ReadingInteractionResponseEnvelope
    payload: AnalysisArtifactPayloadResponse | None = None

    @model_validator(mode="after")
    def _validate_analysis_response(self) -> "AnalysisInteractionResponse":
        if self.envelope.interaction_type != "analysis":
            raise ValueError("analysis response envelope requires interaction_type='analysis'")

        if self.envelope.status == "completed":
            if self.payload is None:
                raise ValueError("completed analysis response requires payload")
            return self

        if self.payload is not None:
            raise ValueError(
                "analysis payload is only valid when envelope status is completed"
            )
        return self


class QuizArtifactItemResponse(BaseModel):
    """Drawer-oriented quiz item payload for target-agnostic quiz artifacts."""

    _ALLOWED_ITEM_TYPES: ClassVar[frozenset[str]] = QUIZ_INTERACTION_ITEM_TYPES
    model_config = ConfigDict(extra="forbid")

    item_id: str
    item_type: str
    prompt: str
    options: list[str] | None = None
    answer: str | bool
    explanation: str | None = None

    @staticmethod
    def _normalize_required_text(value: str, *, field_name: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError(f"{field_name} cannot be empty")
        return normalized

    @staticmethod
    def _normalize_optional_text(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def _validate_quiz_item(self) -> "QuizArtifactItemResponse":
        self.item_id = self._normalize_required_text(
            self.item_id,
            field_name="item_id",
        )
        item_type = self.item_type.strip().lower().replace("-", "_")
        if item_type not in self._ALLOWED_ITEM_TYPES:
            raise ValueError(
                "item_type must be one of: "
                + ", ".join(sorted(self._ALLOWED_ITEM_TYPES))
            )
        self.item_type = item_type
        self.prompt = self._normalize_required_text(
            self.prompt,
            field_name="prompt",
        )
        self.explanation = self._normalize_optional_text(self.explanation)

        if item_type == "multiple_choice":
            if self.options is None or len(self.options) < 2:
                raise ValueError("multiple_choice quiz item requires at least two options")
            normalized_options: list[str] = []
            seen_options: set[str] = set()
            for option in self.options:
                normalized_option = self._normalize_required_text(
                    option,
                    field_name="options",
                )
                if normalized_option in seen_options:
                    raise ValueError("multiple_choice quiz item options must be unique")
                seen_options.add(normalized_option)
                normalized_options.append(normalized_option)
            self.options = normalized_options

            if not isinstance(self.answer, str) or isinstance(self.answer, bool):
                raise ValueError("multiple_choice quiz item answer must be a string")
            normalized_answer = self._normalize_required_text(
                self.answer,
                field_name="answer",
            )
            if normalized_answer not in self.options:
                raise ValueError("multiple_choice quiz item answer must match one option")
            self.answer = normalized_answer
            return self

        if self.options is not None:
            raise ValueError(f"{item_type} quiz item must not include options")

        if item_type == "true_false":
            if not isinstance(self.answer, bool):
                raise ValueError("true_false quiz item answer must be boolean")
            return self

        if not isinstance(self.answer, str) or isinstance(self.answer, bool):
            raise ValueError("short_answer quiz item answer must be a string")
        self.answer = self._normalize_required_text(
            self.answer,
            field_name="answer",
        )
        return self


class QuizArtifactPayloadResponse(BaseModel):
    """Bounded target-agnostic quiz artifact payload for drawer rendering."""

    model_config = ConfigDict(extra="forbid")

    items: list[QuizArtifactItemResponse] = Field(
        ...,
        min_length=1,
        max_length=QUIZ_INTERACTION_MAX_ITEMS,
    )
    max_items: int | None = Field(None, ge=1, le=QUIZ_INTERACTION_MAX_ITEMS)

    @model_validator(mode="after")
    def _validate_quiz_payload(self) -> "QuizArtifactPayloadResponse":
        if self.max_items is not None and len(self.items) > self.max_items:
            raise ValueError(
                f"quiz payload contains {len(self.items)} items; max_items is {self.max_items}"
            )
        return self


class QuizInteractionReadRequest(BaseModel):
    """Request payload for reading an existing quiz artifact state."""

    model_config = ConfigDict(extra="forbid")

    target: ReadingInteractionTargetRequest


class QuizInteractionGenerateRequest(BaseModel):
    """Request payload for generating a target-agnostic quiz artifact."""

    model_config = ConfigDict(extra="forbid")

    target: ReadingInteractionTargetRequest
    max_items: int | None = Field(None, ge=1, le=QUIZ_INTERACTION_MAX_ITEMS)
    prompt_instruction_version: str | None = None

    @staticmethod
    def _normalize_optional_string(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def _normalize_generation_options(self) -> "QuizInteractionGenerateRequest":
        self.prompt_instruction_version = self._normalize_optional_string(
            self.prompt_instruction_version
        )
        return self


class QuizInteractionRefreshRequest(QuizInteractionGenerateRequest):
    """Request payload for explicitly regenerating a quiz artifact."""


class QuizInteractionResponse(BaseModel):
    """Read/generate response for quiz artifacts using the shared envelope."""

    model_config = ConfigDict(extra="forbid")

    envelope: ReadingInteractionResponseEnvelope
    payload: QuizArtifactPayloadResponse | None = None

    @model_validator(mode="after")
    def _validate_quiz_response(self) -> "QuizInteractionResponse":
        if self.envelope.interaction_type != "quiz":
            raise ValueError("quiz response envelope requires interaction_type='quiz'")

        if self.envelope.status == "completed":
            if self.payload is None:
                raise ValueError("completed quiz response requires payload")
            return self

        if self.payload is not None:
            raise ValueError("quiz payload is only valid when envelope status is completed")
        return self


class CriticalThinkingEvaluationResponse(BaseModel):
    """Evaluation payload for a completed critical-thinking session."""

    model_config = ConfigDict(extra="forbid")

    feedback: str
    score: float | None = Field(None, ge=0, le=5)
    suggested_refinement: str | None = None
    strengths: str | None = None
    improvements: str | None = None

    @staticmethod
    def _normalize_required_text(value: str, *, field_name: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError(f"{field_name} cannot be empty")
        return normalized

    @staticmethod
    def _normalize_optional_text(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def _validate_evaluation(self) -> "CriticalThinkingEvaluationResponse":
        self.feedback = self._normalize_required_text(
            self.feedback,
            field_name="feedback",
        )
        self.suggested_refinement = self._normalize_optional_text(
            self.suggested_refinement
        )
        self.strengths = self._normalize_optional_text(self.strengths)
        self.improvements = self._normalize_optional_text(self.improvements)
        return self


class CriticalThinkingSessionPayloadResponse(BaseModel):
    """Question/answer/evaluation payload for a critical-thinking session state."""

    model_config = ConfigDict(extra="forbid")

    question: str | None = None
    submitted_answer: str | None = None
    evaluation: CriticalThinkingEvaluationResponse | None = None
    retry_eligible: bool = False
    session_revision: str | None = Field(None, strict=True, min_length=1)
    retry_requires_confirmation: bool = False

    @staticmethod
    def _normalize_optional_text(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def _normalize_payload(self) -> "CriticalThinkingSessionPayloadResponse":
        self.question = self._normalize_optional_text(self.question)
        self.submitted_answer = self._normalize_optional_text(self.submitted_answer)
        return self


class CriticalThinkingSessionReadRequest(BaseModel):
    """Request payload for reading critical-thinking session state."""

    model_config = ConfigDict(extra="forbid")

    target: ReadingInteractionTargetRequest
    session_id: str | None = None

    @staticmethod
    def _normalize_optional_string(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def _normalize_session_id(self) -> "CriticalThinkingSessionReadRequest":
        self.session_id = self._normalize_optional_string(self.session_id)
        return self


class CriticalThinkingQuestionGenerateRequest(BaseModel):
    """Request payload for generating one critical-thinking question."""

    model_config = ConfigDict(extra="forbid")

    target: ReadingInteractionTargetRequest
    prompt_instruction_version: str | None = None

    @staticmethod
    def _normalize_optional_string(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def _normalize_generation_options(
        self,
    ) -> "CriticalThinkingQuestionGenerateRequest":
        self.prompt_instruction_version = self._normalize_optional_string(
            self.prompt_instruction_version
        )
        return self


class CriticalThinkingAnswerSubmitRequest(BaseModel):
    """Request payload for submitting an answer to a generated question."""

    model_config = ConfigDict(extra="forbid")

    target: ReadingInteractionTargetRequest
    session_id: str
    answer: str

    @staticmethod
    def _normalize_required_text(value: str, *, field_name: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError(f"{field_name} cannot be empty")
        return normalized

    @model_validator(mode="after")
    def _validate_answer_submission(self) -> "CriticalThinkingAnswerSubmitRequest":
        self.session_id = self._normalize_required_text(
            self.session_id,
            field_name="session_id",
        )
        self.answer = self._normalize_required_text(
            self.answer,
            field_name="answer",
        )
        return self


class CriticalThinkingEvaluationRetryRequest(BaseModel):
    """Request payload for retrying evaluation of a submitted answer."""

    model_config = ConfigDict(extra="forbid")

    target: ReadingInteractionTargetRequest
    session_id: str
    expected_session_revision: str | None = Field(None, strict=True, min_length=1)
    acknowledge_possible_duplicate_cost: bool = Field(False, strict=True)

    @model_validator(mode="after")
    def _validate_session_id(self) -> "CriticalThinkingEvaluationRetryRequest":
        normalized = self.session_id.strip()
        if not normalized:
            raise ValueError("session_id cannot be empty")
        self.session_id = normalized
        if self.expected_session_revision is not None and not self.expected_session_revision.strip():
            raise ValueError("expected_session_revision cannot be blank")
        return self


class CriticalThinkingSessionResponse(BaseModel):
    """Read/generate/submit/retry response for critical-thinking sessions."""

    model_config = ConfigDict(extra="forbid")

    envelope: ReadingInteractionResponseEnvelope
    payload: CriticalThinkingSessionPayloadResponse | None = None

    @staticmethod
    def _has_question(payload: CriticalThinkingSessionPayloadResponse | None) -> bool:
        return payload is not None and payload.question is not None

    @staticmethod
    def _has_answer(payload: CriticalThinkingSessionPayloadResponse | None) -> bool:
        return payload is not None and payload.submitted_answer is not None

    @model_validator(mode="after")
    def _validate_critical_thinking_response(
        self,
    ) -> "CriticalThinkingSessionResponse":
        if self.envelope.interaction_type != "critical_thinking_session":
            raise ValueError(
                "critical-thinking response envelope requires "
                "interaction_type='critical_thinking_session'"
            )

        status = self.envelope.status
        payload = self.payload

        if status == "not_generated":
            if self.envelope.session_id is not None or payload is not None:
                raise ValueError(
                    "not_generated critical-thinking response must not include "
                    "session_id or payload"
                )
            return self

        if status in {
            "insufficient_content",
            "stale_target",
            "generation_failed",
            "validation_failed",
        }:
            if payload is not None:
                raise ValueError(
                    f"{status} critical-thinking response must not include payload"
                )
            return self

        if self.envelope.session_id is None:
            raise ValueError(f"{status} critical-thinking response requires session_id")

        if status == "question_generated":
            if not self._has_question(payload):
                raise ValueError("question_generated response requires question")
            if payload.submitted_answer is not None or payload.evaluation is not None:
                raise ValueError(
                    "question_generated response must not include answer or evaluation"
                )
            return self

        if status == "answer_submitted":
            if not self._has_question(payload) or not self._has_answer(payload):
                raise ValueError(
                    "answer_submitted response requires question and submitted_answer"
                )
            if payload.evaluation is not None:
                raise ValueError("answer_submitted response must not include evaluation")
            payload.retry_eligible = payload.session_revision is not None
            payload.retry_requires_confirmation = True
            return self

        if status == "evaluation_failed":
            if not self._has_question(payload) or not self._has_answer(payload):
                raise ValueError(
                    "evaluation_failed response requires preserved question and "
                    "submitted_answer"
                )
            if payload.evaluation is not None:
                raise ValueError("evaluation_failed response must not include evaluation")
            payload.retry_eligible = True
            return self

        if status == "completed":
            if not self._has_question(payload) or not self._has_answer(payload):
                raise ValueError(
                    "completed response requires question and submitted_answer"
                )
            if payload.evaluation is None:
                raise ValueError("completed response requires evaluation")
            payload.retry_eligible = False
            return self

        raise ValueError(f"unsupported critical-thinking status: {status}")


class TaskUnitContentBlockResponse(BaseModel):
    """Official API content-block contract for task-unit on-demand response."""

    block_id: str
    content: str
    block_type: str | None = None
    artifact_ids: list[str] | None = None
    artifact_target_refs: list[ArtifactTargetRefResponse] | None = None
    interaction_availability: ContentBlockInteractionAvailabilityResponse | None = None
    metadata: dict[str, Any] | None = None


class ReadingRefreshBlockResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    block_id: str
    chapter_id: str
    section_id: str
    task_unit_id: str
    block_order: int = Field(ge=0)
    insert_before_block_id: str | None
    unit_source_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    deleted: bool
    manually_edited: bool
    content_block: TaskUnitContentBlockResponse | None

    @model_validator(mode="after")
    def _validate_visibility(self):
        if self.deleted != (self.content_block is None):
            raise ValueError("refresh_block_visibility_mismatch")
        if self.content_block is not None and self.content_block.block_id != self.block_id:
            raise ValueError("refresh_block_identity_mismatch")
        return self


class CleanupRecordChangeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    batch_revision: int = Field(ge=0)
    record_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    deleted: bool
    record: dict[str, Any] | None = None
    applied_count: int = Field(ge=0)
    remaining_count: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_record(self):
        if self.deleted != (self.record is None):
            raise ValueError("cleanup_change_record_mismatch")
        if self.record is not None and self.record.get("record_id") != self.record_id:
            raise ValueError("cleanup_change_identity_mismatch")
        if self.remaining_count > self.applied_count:
            raise ValueError("cleanup_change_count_mismatch")
        return self


class ReadingContentRefreshResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    document_id: str
    structure_version: str | None
    revision: int = Field(ge=0)
    source_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    mutation_id: str
    mutation_revision: int = Field(ge=0)
    cleanup_record_id: str | None
    scope_current: bool
    generated_invalidated: bool
    body_changed: bool = False
    summaries_invalidated: bool = False
    translation_block_ids: list[str] = Field(default_factory=list)
    cleared_block_id: str | None
    cleared_block_ids: list[str] = Field(default_factory=list)
    blocks: list[ReadingRefreshBlockResponse] = Field(max_length=20)
    block_page: ReadingBlockPageResponse
    cleanup_change: CleanupRecordChangeResponse | None = None

    @model_validator(mode="after")
    def _validate_refresh_scope(self):
        if self.scope_current and self.revision != self.mutation_revision:
            raise ValueError("refresh_revision_mismatch")
        if not self.scope_current and (self.blocks or self.cleanup_change is not None):
            raise ValueError("stale_refresh_contains_blocks")
        if self.cleanup_change is not None and self.cleanup_change.record_id != self.cleanup_record_id:
            raise ValueError("cleanup_change_target_mismatch")
        ids = [block.block_id for block in self.blocks]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate_refresh_block")
        if self.scope_current and len(self.blocks) != min(20, max(0, self.block_page.total - self.block_page.offset)):
            raise ValueError("refresh_page_incomplete")
        return self


class TaskUnitContentResponse(BaseModel):
    """On-demand task-unit content response with backward-compatible rich-content shape.

    Compatibility contract:
    - `content_blocks` is the primary render/interaction payload.
    - `content` is compatibility/debug-only and may be null by default.
    """

    document_id: str
    document_title: str
    task_unit_id: str
    title: str | None
    container_title: str | None
    content: str | None
    content_blocks: list[TaskUnitContentBlockResponse]
    source_section_ids: list[str]
    parent_section_id: str | None
    section_id: str | None
    section_title: str | None
    chapter_id: str | None
    chapter_title: str | None
    is_fallback_generated: bool


class BatchTaskUnitContentResponse(BaseModel):
    """Batched on-demand task-unit content response preserving request order."""

    document_id: str
    document_title: str
    contents: list[TaskUnitContentResponse]


class AnchorEvidenceResponse(BaseModel):
    """Lightweight existing-structure anchor evidence for task-layout prefill."""

    anchor_type: str | None
    status: str
    reason: str | None = None
    char_start: int | None = None
    char_end: int | None = None
    page_start_index: int | None = None
    page_end_index: int | None = None
    page_start_label: str | None = None
    page_end_label: str | None = None


class SectionTaskLayoutResponse(BaseModel):
    """Section layout response node with embedded task-unit metadata."""

    title_origin: Literal["source", "implicit", "generated"] | None = None
    section_id: str
    title: str | None
    container_title: str | None
    section_role: str | None
    parent_chapter_id: str | None
    section_kind: str | None
    is_implicit_section: bool = False
    task_mode: str
    task_units: list[TaskUnitMetadataResponse]
    artifacts: ArtifactAvailabilityResponse | None = None
    anchor_evidence: AnchorEvidenceResponse | None = None


class DocumentTaskLayoutChapterResponse(BaseModel):
    """Hierarchy-first chapter response node."""

    chapter_id: str
    title: str | None
    level: int
    chapter_role: str | None
    sections: list[SectionTaskLayoutResponse]
    artifacts: ArtifactAvailabilityResponse | None = None
    anchor_evidence: AnchorEvidenceResponse | None = None
    metadata: dict[str, object] = Field(default_factory=dict)


class EnhancedParseRecommendationResponse(BaseModel):
    """Enhanced parser recommendation payload for layout consumers."""

    should_recommend: bool
    score: int
    reasons: list[str]
    metrics: dict[str, float | int]


class ProfileStructureDiagnosticsResponse(BaseModel):
    """Lightweight diagnostics for target-safety and observability.

    Mixed-source semantics:
    - shape/risk hints are profile-derived snapshot signals;
    - task-unit availability/coverage reflects current task-layout state.
    """

    parser_metadata_shape: str | None = None
    post_actual_structure_shape: str | None = None
    title_uniqueness_risk: str | None = None
    title_target_requires_id: bool = False
    task_unit_stats_available: bool = False
    task_unit_section_coverage: float | None = None
    parser_post_shape_mismatch: bool = False
    enhanced_parse_hint: str | None = None
    warnings: list[str] = Field(default_factory=list)


class ParseProvenanceResponse(BaseModel):
    """Lightweight parser provenance for task-layout observability."""

    toc_hint: Literal["auto", "present", "absent"] | None = None
    toc_observation: Literal[
        "validated_native_outline", "skipped_by_declaration", "validated_printed_toc",
        "candidate_rejected", "not_detected", "not_checked", "not_found", "candidate_unusable",
    ] | None = None
    enhancement_intent: Literal["restore_source", "generate_reading_outline"] | None = None
    implicit_single_body: bool | None = None
    declaration_unconfirmed: bool | None = None

    requested_parser_mode: str | None = Field(
        None,
        description="Parser mode requested for the accepted structured hierarchy.",
    )
    effective_parser_mode: str | None = Field(
        None,
        description="Parser mode that actually produced the accepted hierarchy.",
    )
    fallback_used: bool = Field(
        False,
        description="True when requested parsing fell back before acceptance.",
    )
    fallback_reason: str | None = Field(
        None,
        description="Stable reason code when parser fallback was used.",
    )
    source: str | None = Field(
        None,
        description="Internal provenance source for debugging only.",
    )


class DocumentTaskLayoutResponse(BaseModel):
    """Response payload for reading current effective task-layout snapshot."""

    document_id: str
    title: str
    language: str | None
    chapters: list[DocumentTaskLayoutChapterResponse]
    enhanced_parse_recommendation: EnhancedParseRecommendationResponse | None
    profile_diagnostics: ProfileStructureDiagnosticsResponse | None = None
    parse_provenance: ParseProvenanceResponse | None = None


class PrepareTaskLayoutResponse(DocumentTaskLayoutResponse):
    """Preparation metadata is not added to ordinary layout reads."""

    pdf_extraction: PdfExtractionMetadataResponse = Field(default_factory=PdfExtractionMetadataResponse)
    epub_extraction: EpubExtractionMetadataResponse = Field(default_factory=EpubExtractionMetadataResponse)


class ManualStructureAnchorRequest(BaseModel):
    """Typed source-agnostic anchor for user-supplied structure entries."""

    anchor_type: str = Field(
        ...,
        description="Manual structure anchor type: char_range | page_range",
    )
    char_start: int | None = Field(
        None,
        ge=0,
        description="Inclusive raw-text character start offset for char_range anchors.",
    )
    char_end: int | None = Field(
        None,
        ge=0,
        description="Exclusive raw-text character end offset for char_range anchors.",
    )
    page_start_index: int | None = Field(
        None,
        ge=0,
        description="Zero-based source page start index for page_range anchors.",
    )
    page_end_index: int | None = Field(
        None,
        ge=0,
        description="Optional zero-based source page end index for page_range anchors.",
    )

    @model_validator(mode="after")
    def _validate_anchor_shape(self) -> "ManualStructureAnchorRequest":
        normalized_anchor_type = self.anchor_type.strip().lower().replace("-", "_")
        if normalized_anchor_type not in {"char_range", "page_range"}:
            raise ValueError("anchor_type must be char_range or page_range")
        self.anchor_type = normalized_anchor_type

        has_char_fields = self.char_start is not None or self.char_end is not None
        has_page_fields = (
            self.page_start_index is not None or self.page_end_index is not None
        )
        if has_char_fields and has_page_fields:
            raise ValueError("manual structure anchor must not mix char and page fields")

        if normalized_anchor_type == "char_range":
            if self.char_start is None:
                raise ValueError("char_range anchor requires char_start")
            if self.page_start_index is not None or self.page_end_index is not None:
                raise ValueError("char_range anchor cannot include page fields")
            if self.char_end is not None and self.char_end <= self.char_start:
                raise ValueError("char_end must be greater than char_start")
            return self

        if self.page_start_index is None:
            raise ValueError("page_range anchor requires page_start_index")
        if self.char_start is not None or self.char_end is not None:
            raise ValueError("page_range anchor cannot include char fields")
        if self.page_end_index is not None and self.page_end_index < self.page_start_index:
            raise ValueError("page_end_index must be greater than or equal to page_start_index")
        return self


class ManualStructureEntryRequest(BaseModel):
    """User-supplied chapter/section boundary entry for manual structure validation."""

    title: str = Field(..., description="User-supplied chapter or section title.")
    level: int = Field(
        ...,
        ge=1,
        le=2,
        description="Manual structure level: 1=chapter, 2=section.",
    )
    anchor: ManualStructureAnchorRequest
    external_id: str | None = Field(
        None,
        description="Optional user/client id for correlating validation errors.",
    )
    notes: str | None = Field(
        None,
        description="Optional user-facing notes; not parser authority.",
    )

    @model_validator(mode="after")
    def _normalize_entry(self) -> "ManualStructureEntryRequest":
        normalized_title = self.title.strip()
        if not normalized_title:
            raise ValueError("manual structure entry title cannot be empty")
        self.title = normalized_title

        if self.external_id is not None:
            normalized_external_id = self.external_id.strip()
            self.external_id = normalized_external_id or None
        if self.notes is not None:
            normalized_notes = self.notes.strip()
            self.notes = normalized_notes or None
        return self


class ManualStructurePlanRequest(BaseModel):
    """Source-agnostic user-supplied structure plan for validation/preview."""

    entries: list[ManualStructureEntryRequest] = Field(
        ...,
        min_length=1,
        description="Ordered user-supplied chapter/section entries.",
    )
    source_hash: str | None = Field(
        None,
        description="Optional client-observed source hash for stale-source checks.",
    )

    @model_validator(mode="after")
    def _validate_entry_order(self) -> "ManualStructurePlanRequest":
        has_chapter = False
        for entry in self.entries:
            if entry.level == 1:
                has_chapter = True
                continue
            if not has_chapter:
                raise ValueError("manual structure section entry requires preceding chapter")

        if self.source_hash is not None:
            normalized_source_hash = self.source_hash.strip()
            self.source_hash = normalized_source_hash or None
        return self


class ManualStructureValidationRequest(BaseModel):
    """Request payload for manual structure validation/preview."""

    doc_name: DocumentName = Field(..., description="Document name")
    manual_structure: ManualStructurePlanRequest

    @model_validator(mode="after")
    def _normalize_doc_name(self) -> "ManualStructureValidationRequest":
        normalized_doc_name = self.doc_name.strip()
        if not normalized_doc_name:
            raise ValueError("doc_name cannot be empty")
        self.doc_name = normalized_doc_name
        return self


class ManualStructureValidationIssueResponse(BaseModel):
    """Validation/preview issue for a user-supplied manual structure plan."""

    _ALLOWED_CODES: ClassVar[frozenset[str]] = frozenset(
        {
            "malformed_payload",
            "unsupported_anchor_type",
            "out_of_range_anchor",
            "overlapping_range",
            "empty_projected_range",
            "invalid_level_sequence",
            "unsupported_depth",
            "stale_source_evidence",
        }
    )
    _ALLOWED_SEVERITIES: ClassVar[frozenset[str]] = frozenset(
        {"error", "warning", "info"}
    )

    code: str = Field(
        ...,
        description="Stable manual structure validation issue code.",
    )
    message: str = Field(
        ...,
        description="Human-readable validation or preview issue message.",
    )
    severity: str = Field(
        "error",
        description="Issue severity: error | warning | info.",
    )
    entry_index: int | None = Field(
        None,
        ge=0,
        description="Zero-based index into manual_structure.entries when applicable.",
    )
    external_id: str | None = Field(
        None,
        description="Optional user/client id copied from the related manual entry.",
    )

    @model_validator(mode="after")
    def _normalize_issue(self) -> "ManualStructureValidationIssueResponse":
        normalized_code = self.code.strip().lower().replace("-", "_")
        if normalized_code not in self._ALLOWED_CODES:
            raise ValueError("unsupported manual structure validation issue code")
        self.code = normalized_code

        normalized_severity = self.severity.strip().lower()
        if normalized_severity not in self._ALLOWED_SEVERITIES:
            raise ValueError("manual structure validation issue severity must be error, warning, or info")
        self.severity = normalized_severity

        normalized_message = self.message.strip()
        if not normalized_message:
            raise ValueError("manual structure validation issue message cannot be empty")
        self.message = normalized_message

        if self.external_id is not None:
            normalized_external_id = self.external_id.strip()
            self.external_id = normalized_external_id or None
        return self


class ManualStructureNormalizedEntryResponse(BaseModel):
    """Normalized manual structure entry returned by validation/preview."""

    title: str
    level: int = Field(
        ...,
        ge=1,
        le=2,
        description="Manual structure level: 1=chapter, 2=section.",
    )
    anchor: ManualStructureAnchorRequest
    external_id: str | None = None
    projected_char_start: int | None = Field(None, ge=0)
    projected_char_end: int | None = Field(None, ge=0)
    projected_page_start_index: int | None = Field(None, ge=0)
    projected_page_end_index: int | None = Field(None, ge=0)

    @model_validator(mode="after")
    def _normalize_response_entry(self) -> "ManualStructureNormalizedEntryResponse":
        normalized_title = self.title.strip()
        if not normalized_title:
            raise ValueError("manual structure normalized entry title cannot be empty")
        self.title = normalized_title

        if self.external_id is not None:
            normalized_external_id = self.external_id.strip()
            self.external_id = normalized_external_id or None

        if (
            self.projected_char_start is not None
            and self.projected_char_end is not None
            and self.projected_char_end <= self.projected_char_start
        ):
            raise ValueError("projected_char_end must be greater than projected_char_start")
        if (
            self.projected_page_start_index is not None
            and self.projected_page_end_index is not None
            and self.projected_page_end_index < self.projected_page_start_index
        ):
            raise ValueError(
                "projected_page_end_index must be greater than or equal to projected_page_start_index"
            )
        return self


class ManualStructurePreviewSectionResponse(BaseModel):
    """Lightweight projected section node for manual structure preview."""

    title: str
    external_id: str | None = None
    entry_index: int | None = Field(None, ge=0)

    @model_validator(mode="after")
    def _normalize_preview_section(self) -> "ManualStructurePreviewSectionResponse":
        normalized_title = self.title.strip()
        if not normalized_title:
            raise ValueError("manual structure preview section title cannot be empty")
        self.title = normalized_title
        if self.external_id is not None:
            normalized_external_id = self.external_id.strip()
            self.external_id = normalized_external_id or None
        return self


class ManualStructurePreviewChapterResponse(BaseModel):
    """Lightweight projected chapter node for manual structure preview."""

    title: str
    external_id: str | None = None
    entry_index: int | None = Field(None, ge=0)
    sections: list[ManualStructurePreviewSectionResponse] = Field(default_factory=list)

    @model_validator(mode="after")
    def _normalize_preview_chapter(self) -> "ManualStructurePreviewChapterResponse":
        normalized_title = self.title.strip()
        if not normalized_title:
            raise ValueError("manual structure preview chapter title cannot be empty")
        self.title = normalized_title
        if self.external_id is not None:
            normalized_external_id = self.external_id.strip()
            self.external_id = normalized_external_id or None
        return self


class ManualStructurePreviewProvenanceResponse(BaseModel):
    """Lightweight parse provenance preview for manual structure validation."""

    parser_mode: str = Field(
        "manual_structure",
        description="Source-agnostic parser mode represented by the preview.",
    )
    source_hash: str | None = Field(
        None,
        description="Source hash used for stale-source preview checks when available.",
    )
    anchor_types: list[str] = Field(
        default_factory=list,
        description="Normalized anchor types observed in the previewed plan.",
    )

    @model_validator(mode="after")
    def _normalize_preview_provenance(self) -> "ManualStructurePreviewProvenanceResponse":
        normalized_parser_mode = self.parser_mode.strip().lower().replace("-", "_")
        if normalized_parser_mode != "manual_structure":
            raise ValueError("manual structure preview parser_mode must be manual_structure")
        self.parser_mode = normalized_parser_mode

        if self.source_hash is not None:
            normalized_source_hash = self.source_hash.strip()
            self.source_hash = normalized_source_hash or None

        normalized_anchor_types: list[str] = []
        for anchor_type in self.anchor_types:
            normalized_anchor_type = anchor_type.strip().lower().replace("-", "_")
            if normalized_anchor_type not in {"char_range", "page_range"}:
                raise ValueError("manual structure preview anchor_types must be char_range or page_range")
            normalized_anchor_types.append(normalized_anchor_type)
        self.anchor_types = normalized_anchor_types
        return self


class ManualStructureValidationResponse(BaseModel):
    """Response payload for manual structure validation/preview.

    This schema is response-only and intentionally lightweight: it previews the
    projected chapter/section shape without exposing raw text or task content.
    """

    doc_name: str
    valid: bool
    normalized_entries: list[ManualStructureNormalizedEntryResponse] = Field(
        default_factory=list
    )
    errors: list[ManualStructureValidationIssueResponse] = Field(default_factory=list)
    warnings: list[ManualStructureValidationIssueResponse] = Field(default_factory=list)
    preview_chapters: list[ManualStructurePreviewChapterResponse] = Field(default_factory=list)
    parse_provenance_preview: ManualStructurePreviewProvenanceResponse | None = None

    @model_validator(mode="after")
    def _normalize_validation_response(self) -> "ManualStructureValidationResponse":
        normalized_doc_name = self.doc_name.strip()
        if not normalized_doc_name:
            raise ValueError("doc_name cannot be empty")
        self.doc_name = normalized_doc_name
        if self.valid and self.errors:
            raise ValueError("manual structure validation response cannot be valid with errors")
        return self


class ReparseDocumentStructureRequest(BaseModel):
    """Request payload for explicit structure reparse action."""

    _ALLOWED_PARSER_MODES: ClassVar[frozenset[str]] = frozenset(
        {"common", "llm_enhanced", "manual_structure"}
    )

    doc_name: DocumentName = Field(..., description="Document name")
    model_config = ConfigDict(extra="forbid")
    allow_ocr_cleanup: bool = Field(False, strict=True)
    discard_interactions: bool = Field(False, strict=True)
    confirmation_token: str | None = Field(None, max_length=1024)
    toc_hint: TocHint = TocHint.AUTO
    enhancement_intent: EnhancementIntent = EnhancementIntent.RESTORE_SOURCE
    parser_mode: str = Field(
        ...,
        description="Parser mode: common | llm_enhanced | manual_structure",
    )
    manual_structure: ManualStructurePlanRequest | None = Field(
        None,
        description=(
            "Required when parser_mode=manual_structure. "
            "Ignored by no other parser mode."
        ),
    )

    @model_validator(mode="after")
    def _normalize_reparse_request(self) -> "ReparseDocumentStructureRequest":
        normalized_doc_name = self.doc_name.strip()
        if not normalized_doc_name:
            raise ValueError("doc_name cannot be empty")
        self.doc_name = normalized_doc_name

        normalized_parser_mode = self.parser_mode.strip().lower().replace("-", "_")
        if normalized_parser_mode not in self._ALLOWED_PARSER_MODES:
            raise ValueError(
                "parser_mode must be common, llm_enhanced, or manual_structure"
            )
        self.parser_mode = normalized_parser_mode
        if self.allow_ocr_cleanup and normalized_parser_mode != "llm_enhanced":
            raise ValueError("allow_ocr_cleanup requires llm_enhanced")
        validate_enhancement_intent(normalized_parser_mode, self.enhancement_intent)

        if normalized_parser_mode == "manual_structure":
            if self.toc_hint != TocHint.AUTO:
                raise ValueError("toc_hint does not apply to manual_structure")
            if self.manual_structure is None:
                raise ValueError("manual_structure is required when parser_mode is manual_structure")
            return self

        if self.manual_structure is not None:
            raise ValueError("manual_structure is only allowed when parser_mode is manual_structure")
        return self


class EnhancementPreflightRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    allow_ocr_cleanup: bool = Field(False, strict=True)
    doc_name: DocumentName = Field(..., min_length=1)
    parser_mode: Literal["llm_enhanced"] = "llm_enhanced"
    toc_hint: TocHint = TocHint.AUTO
    enhancement_intent: EnhancementIntent = EnhancementIntent.RESTORE_SOURCE

    @model_validator(mode="after")
    def normalize_name(self):
        self.doc_name = self.doc_name.strip()
        if not self.doc_name:
            raise ValueError("doc_name cannot be empty")
        return self


class EnhancementCapacityResponse(BaseModel):
    status: Literal["fits", "exceeded", "unavailable", "resource_limited"]
    reason_code: Literal["model_capacity_exceeded", "capacity_unavailable", "local_resource_limit"] | None = None
    model: str | None = None
    context_window_tokens: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    output_reserve_tokens: int | None = None
    safety_margin_tokens: int | None = None
    transport_overhead_tokens: int | None = None
    required_input_tokens: int | None = None
    available_input_tokens: int | None = None
    count_method: Literal["tokenizer", "conservative_estimate", "unavailable"] = "unavailable"
    tokenizer_identity: str | None = None
    full_source: bool | None = None
    source_chars: int | None = None
    visible_source_chars: int | None = None
    budget_policy_version: str | None = None
    prompt_version: str | None = None


class EnhancementCleanupPreflight(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool
    eligibility: Literal["eligible", "not_applicable", "skipped"]
    reason: Literal["native_source", "ocr_evidence_missing", "ocr_evidence_mismatch",
                    "extraction_mode_unsupported"] | None
    scope: Literal["ocr_cleanup_reading_overlay_v1"]
    policy_version: Literal["ocr_cleanup_policy_v1"]
    reading_revision: int = Field(ge=0)
    invalidation: Literal["generated_interactions_only_if_reading_content_changed"]
    preserves_notes_when_structure_unchanged: Literal[True]


class EnhancementPreflightResponse(BaseModel):
    ready: bool
    execution_available: bool = False
    reason: str | None
    structure_version: int | None
    interaction_count: int | None
    includes_user_notes: bool | None
    cleanup_scope: str
    cleanup_condition: Literal["structure_changed_only"] = "structure_changed_only"
    confirmation_token: str | None
    expires_at: int | None
    capacity: EnhancementCapacityResponse | None = None
    ocr_cleanup: EnhancementCleanupPreflight | None = None


class ReparseDocumentStructureResponse(BaseModel):
    """Response payload for structure reparse action."""

    success: bool
    doc_name: str
    parser_mode: str
    structured_document_path: str | None
    error: str | None
    section_count: int | None
    structure_version: int | None = None
    change_kind: Literal["unchanged", "titles_only", "structure_changed"] | None = None
    committed: bool | None = None
    interactions_cleared: bool | None = None
    reading_layout_required: bool | None = None
    retryable: bool = False
    cleanup: CleanupOutcome | None = None
    phase: Literal["layout", "complete", "superseded"] | None = None
    retry_stage: Literal["generation", "layout"] | None = None
    layout_error: Literal["enhancement_layout_failed", "enhancement_result_superseded"] | None = None
    review_required: bool | None = None
    pending_review_count: int | None = Field(None, ge=0)


class EnhancementActivityResponse(BaseModel):
    doc_name: str
    status: Literal["idle", "running"]


class EnhancementOperationRequest(EnhancementPreflightRequest):
    confirmation_token: str = Field(min_length=1, max_length=1024)


class EnhancementOperationResponse(BaseModel):
    status: Literal["not_started", "running", "completed", "failed", "unknown"]
    result: ReparseDocumentStructureResponse | None = None
    reason: str | None = None
    retryable: bool = False
    durability: Literal["process_local", "persisted_commit"] = "process_local"
