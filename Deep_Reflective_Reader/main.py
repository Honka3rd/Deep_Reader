from qa_routes import router as qa_router
from thinking_routes import router as thinking_router
from insight_routes import router as insight_router
from summary_routes import router as summary_router
from quiz_routes import router as quiz_router
from summary_route_support import (
    _resolve_section_task_failure_status, _reading_interaction_http_status,
    _map_artifact_context_metadata, _map_reading_interaction_envelope,
)
from note_routes import router as note_router
from reading_interaction_route_support import (
    _reading_target_kwargs, _reading_interaction_exception_status, _raise_reading_interaction_http_exception,
)
from uuid import uuid4
from functools import wraps
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import logging
import shutil
import time
import os
import tempfile

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from smart_cleanup_routes import router as smart_cleanup_router
from translation_routes import router as translation_router
from learning_routes import router as learning_router, learning_lifespan
from pydantic import ValidationError
from api_document_name import DocumentName
from shared.document_name import document_name
from doc_loaders.pdf_extraction_contract import PdfExtractionError, PdfExtractionFailureReason

from app.qa_coordinator import QACoordinator
from app.enhancement_preflight import EnhancementConflict, enhancement_preflight_service
from api_schemas import EnhancementPreflightRequest, EnhancementPreflightResponse
from api_schemas import EnhancementOperationRequest, EnhancementOperationResponse, EnhancementActivityResponse
from app.task_layout_readiness import TaskLayoutNotReadyError
from app.preparation_operations import PreparationBusyError, PreparationOperations
from app.section_task_coordinator import (
    ManualStructureAnchorDTO,
    ManualStructureEntryDTO,
    ManualStructurePlanDTO,
)
from logging_config import configure_logging, log_stage, request_id_context
from document_structure.document_artifact_repository import DocumentListItem
from document_structure.manual_structure_projection import (
    ManualStructureAnchor,
    ManualStructureEntry,
    ManualStructureProjectionResult,
    project_manual_structure_plan,
)
from api_schemas import (
    ARTIFACT_TARGET_METADATA_GLOSSARY_KEYS,
    AnalysisArtifactPayloadResponse,
    AnalysisInteractionGenerateRequest,
    AnalysisInteractionReadRequest,
    AnalysisInteractionRefreshRequest,
    AnalysisInteractionResponse,
    AnchorEvidenceResponse,
    ArtifactAwareInteractionMetadataResponse,
    ArtifactTargetRefResponse,
    ArtifactAvailabilityResponse,
    BatchTaskUnitContentRequest,
    BatchTaskUnitContentResponse,
    CriticalThinkingAnswerSubmitRequest,
    CriticalThinkingEvaluationRetryRequest,
    CriticalThinkingQuestionGenerateRequest,
    CriticalThinkingSessionPayloadResponse,
    CriticalThinkingSessionReadRequest,
    CriticalThinkingSessionResponse,
    DocumentTaskLayoutChapterResponse,
    ChapterQuizRequest,
    ChapterQuizResponse,
    PrepareDocumentRequest,
    PrepareDocumentResponse,
    PrepareTaskLayoutRequest,
    PrepareTaskLayoutResponse,
    PdfExtractionFailureResponse,
    PdfExtractionMetadataResponse,
    PreparationValidationFailureResponse,
    AskDocumentRequest,
    AskDocumentResponse,
    DocumentListItemResponse,
    DocumentListResponse,
    DocumentLifecycleActionRequest,
    DocumentRenameContextResponse,
    DocumentLifecycleActionResponse,
    DocumentManagementItemResponse,
    DocumentManagementListResponse,
    DocumentUploadResponse,
    DocumentTaskLayoutResponse,
    EnhancedParseRecommendationResponse,
    GetDocumentTaskLayoutRequest,
    GetTaskUnitContentRequest,
    ManualStructureValidationIssueResponse,
    ManualStructureNormalizedEntryResponse,
    ManualStructurePreviewChapterResponse,
    ManualStructurePreviewProvenanceResponse,
    ManualStructurePreviewSectionResponse,
    ManualStructureValidationRequest,
    ManualStructureValidationResponse,
    ParseProvenanceResponse,
    ProfileStructureDiagnosticsResponse,
    QuizArtifactItemResponse,
    QuizArtifactPayloadResponse,
    QuizInteractionGenerateRequest,
    QuizInteractionReadRequest,
    QuizInteractionRefreshRequest,
    QuizInteractionResponse,
    QuizQuestionResponse,
    ReparseDocumentStructureRequest,
    ReparseDocumentStructureResponse,
    ReadingInteractionResponseEnvelope,
    ReadingInteractionTargetRequest,
    ReadingInteractionTargetResponse,
    SectionTaskLayoutResponse,
    SectionQuizResponse,
    SectionTaskRequest,
    SectionTaskResponse,
    SummarizeChapterRequest,
    SummarizeChapterResponse,
    TaskUnitContentBlockResponse,
    TaskUnitContentResponse,
    TaskUnitMetadataResponse,
    StatusResponse,
)

configure_logging()
logger = logging.getLogger(__name__)

# 建立 FastAPI app
app = FastAPI(
    title="Deep Reader API",
    version="0.1.0",
    lifespan=learning_lifespan,
)
app.include_router(smart_cleanup_router)
app.include_router(translation_router)
app.include_router(learning_router)
app.include_router(note_router)
app.include_router(summary_router)
app.include_router(quiz_router)
app.include_router(insight_router)
app.include_router(thinking_router)
app.include_router(qa_router)

# ⭐ QA coordinator 是自由問答主線 singleton
qa_coordinator = QACoordinator()
app.state.learning_container = qa_coordinator.container
section_task_coordinator = qa_coordinator.container.section_task_coordinator()
app.state.note_coordinator = section_task_coordinator
app.state.summary_coordinator = section_task_coordinator
app.state.quiz_coordinator = section_task_coordinator
app.state.insight_coordinator = section_task_coordinator
app.state.thinking_coordinator = section_task_coordinator
app.state.qa_coordinator = qa_coordinator
from reading_content_routes import router as reading_content_router, get_document_task_layout, _reading_content_error, _map_artifact_target_ref_response, _filter_artifact_target_metadata
app.include_router(reading_content_router)
app.state.reading_coordinator = section_task_coordinator
app.state.smart_cleanup_service = qa_coordinator.container.smart_cleanup_service()
app.state.translation_action = qa_coordinator.container.translation_action()
document_artifact_repository = qa_coordinator.container.structured_document_artifact_repository()
enhancement_preflight_service.reader = section_task_coordinator.read_enhancement_state
enhancement_preflight_service.lease = section_task_coordinator.enhancement_lease
enhancement_preflight_service.availability = section_task_coordinator.enhancement_unavailable_reason
enhancement_preflight_service.capacity_reader = section_task_coordinator.inspect_enhancement_capacity


def _reading_content_service():
    from document_structure.reading_content import ReadingContentService
    return ReadingContentService(document_artifact_repository,
        section_task_coordinator.document_preparation_pipeline.loader_factory)

app.state.reading_content_factory = _reading_content_service




from api_schemas import ReadingContentMutationRequest, ReadingContentResponse, ReadingContentRefreshResponse






@app.get("/documents/{doc_name}/source-review/{region_id}/image")
def preview_reading_source(doc_name: DocumentName, region_id: str):
    from fastapi.responses import Response
    try:
        return Response(_reading_content_service().preview(doc_name,region_id),media_type="image/png",
                        headers={"Cache-Control":"no-store"})
    except Exception as error:
        raise _reading_content_error(error) from error


def _should_suppress_success_request_log(path: str) -> bool:
    """Return whether successful request lifecycle logging should be suppressed."""
    return path == "/health"


@app.middleware("http")
async def request_logging_middleware(request, call_next):
    """Log request lifecycle without recording request bodies or credentials."""
    started_at = time.perf_counter()
    request_id = uuid4().hex
    token = request_id_context.set(request_id)
    if not _should_suppress_success_request_log(request.url.path):
        logger.info("request_started method=%s path=%s", request.method, request.url.path)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        if not _should_suppress_success_request_log(request.url.path):
            logger.info(
                "request_completed method=%s path=%s status=%s duration_ms=%.1f",
                request.method, request.url.path, response.status_code,
                (time.perf_counter() - started_at) * 1000,
            )
        return response
    except Exception:
        logger.exception("request_failed method=%s path=%s duration_ms=%.1f",
                         request.method, request.url.path,
                         (time.perf_counter() - started_at) * 1000)
        raise
    finally:
        request_id_context.reset(token)

_RAW_DOCUMENT_EXTENSIONS: tuple[str, ...] = (".pdf", ".txt")
_RAW_DOCUMENT_BASE_DIR = Path("data/raw")
_DERIVED_DOCUMENT_BASE_DIR = Path("data/faiss")
_DOCUMENT_UPLOAD_MAX_BYTES = 50 * 1024 * 1024
_DOCUMENT_UPLOAD_REQUEST_MAX_BYTES = 51 * 1024 * 1024












preparation_operations = PreparationOperations()


def _track_preparation(handler):
    @wraps(handler)
    def tracked(request, *args, **kwargs):
        try:
            with preparation_operations.track(request.doc_name) as outcome:
                result = handler(request, *args, **kwargs)
                outcome["success"] = (
                    getattr(result, "status_code", 200) < 400
                    and getattr(result, "success", True) is True
                )
                return result
        except PreparationBusyError:
            raise HTTPException(status_code=409, detail="document_preparation_in_progress") from None
    return tracked






























def _map_manual_structure_entry(entry) -> ManualStructureEntry:
    """Map API manual-structure entry into document_structure projector DTO."""
    return ManualStructureEntry(
        title=entry.title,
        level=entry.level,
        external_id=entry.external_id,
        notes=entry.notes,
        anchor=ManualStructureAnchor(
            anchor_type=entry.anchor.anchor_type,
            char_start=entry.anchor.char_start,
            char_end=entry.anchor.char_end,
            page_start_index=entry.anchor.page_start_index,
            page_end_index=entry.anchor.page_end_index,
        ),
    )


def _map_manual_structure_anchor_response(anchor: ManualStructureAnchor):
    """Map projector anchor into existing API anchor schema."""
    return {
        "anchor_type": anchor.anchor_type,
        "char_start": anchor.char_start,
        "char_end": anchor.char_end,
        "page_start_index": anchor.page_start_index,
        "page_end_index": anchor.page_end_index,
    }


def _manual_structure_issue_response(issue) -> ManualStructureValidationIssueResponse:
    """Map projector issue into public validation issue response."""
    return ManualStructureValidationIssueResponse(
        code=issue.code,
        severity=issue.severity,
        message=issue.message,
        entry_index=issue.entry_index,
    )


def _map_manual_structure_projection_response(
    request: ManualStructureValidationRequest,
    projection: ManualStructureProjectionResult,
) -> ManualStructureValidationResponse:
    """Map document_structure projector result into public validation response."""
    entries_by_index = {
        entry.entry_index: entry for entry in projection.normalized_entries
    }
    anchor_types: list[str] = []
    for entry in projection.normalized_entries:
        if entry.anchor.anchor_type not in anchor_types:
            anchor_types.append(entry.anchor.anchor_type)

    errors = [
        _manual_structure_issue_response(issue)
        for issue in projection.issues
        if issue.severity == "error"
    ]
    warnings = [
        _manual_structure_issue_response(issue)
        for issue in projection.issues
        if issue.severity != "error"
    ]
    return ManualStructureValidationResponse(
        doc_name=request.doc_name,
        valid=projection.valid,
        normalized_entries=[
            ManualStructureNormalizedEntryResponse(
                title=entry.title,
                level=entry.level,
                anchor=_map_manual_structure_anchor_response(entry.anchor),
                external_id=entry.external_id,
                projected_char_start=entry.anchor.char_start,
                projected_char_end=entry.anchor.char_end,
                projected_page_start_index=entry.anchor.page_start_index,
                projected_page_end_index=entry.anchor.page_end_index,
            )
            for entry in projection.normalized_entries
        ],
        errors=errors,
        warnings=warnings,
        preview_chapters=[
            ManualStructurePreviewChapterResponse(
                title=chapter.title,
                external_id=(
                    entries_by_index.get(chapter.source_entry_index).external_id
                    if entries_by_index.get(chapter.source_entry_index) is not None
                    else None
                ),
                entry_index=chapter.source_entry_index,
                sections=[
                    ManualStructurePreviewSectionResponse(
                        title=section.title,
                        external_id=(
                            entries_by_index.get(section.source_entry_index).external_id
                            if entries_by_index.get(section.source_entry_index) is not None
                            else None
                        ),
                        entry_index=section.source_entry_index,
                    )
                    for section in chapter.sections
                ],
            )
            for chapter in projection.preview_chapters
        ],
        parse_provenance_preview=ManualStructurePreviewProvenanceResponse(
            parser_mode="manual_structure",
            source_hash=projection.source_hash,
            anchor_types=anchor_types,
        ),
    )


def _build_manual_structure_validation_response(
    request: ManualStructureValidationRequest,
) -> ManualStructureValidationResponse:
    """Build a non-mutating preview through the document_structure projector."""
    projection = project_manual_structure_plan(
        [
            _map_manual_structure_entry(entry)
            for entry in request.manual_structure.entries
        ],
        source_hash=request.manual_structure.source_hash,
    )
    return _map_manual_structure_projection_response(request, projection)


def _map_manual_structure_plan_dto(
    request: ManualStructureValidationRequest | ReparseDocumentStructureRequest,
) -> ManualStructurePlanDTO:
    """Map public manual structure schema into app-layer coordinator DTO."""
    manual_structure = request.manual_structure
    if manual_structure is None:
        raise ValueError("manual_structure is required")
    return ManualStructurePlanDTO(
        source_hash=manual_structure.source_hash,
        entries=[
            ManualStructureEntryDTO(
                title=entry.title,
                level=entry.level,
                external_id=entry.external_id,
                anchor=ManualStructureAnchorDTO(
                    anchor_type=entry.anchor.anchor_type,
                    char_start=entry.anchor.char_start,
                    char_end=entry.anchor.char_end,
                    page_start_index=entry.anchor.page_start_index,
                    page_end_index=entry.anchor.page_end_index,
                ),
            )
            for entry in manual_structure.entries
        ],
    )




def _resolve_reparse_failure_status(error: str) -> int:
    """Convert reparse failure reason into HTTP status code."""
    normalized_error = error.strip() or "reparse failed"
    lowered = normalized_error.lower()

    prefix = "prepare_structured_document_llm_enhanced_rejected:"
    if lowered.startswith(prefix):
        reason = lowered[len(prefix):]
        if reason in {"enhancement_prompt_budget_exceeded", "local_resource_limit"}:
            return 413
        if reason in {"enhancement_budget_unavailable", "enhancement_output_budget_invalid",
                      "enhancement_provider_unavailable"}:
            return 503
        if reason in {"enhancement_provider_failed", "enhancement_provider_transient"}:
            return 502
        if reason == "enhancement_configuration_changed":
            return 409
        if reason == "enhancement_candidate_rejected:unexpected_validation_error":
            return 500
        if reason == "enhancement_candidate_rejected" or reason.startswith("enhancement_candidate_rejected:"):
            return 422
        return 500

    status_match = re.search(r"status=(\d{3})", normalized_error)
    if status_match is not None:
        status_code = int(status_match.group(1))
        if 400 <= status_code <= 599:
            return status_code

    if (
        "bad_request" in lowered
        or "cannot be empty" in lowered
        or "unsupported" in lowered
        or "unknown parser_mode" in lowered
    ):
        return 400
    return 500






from api_schemas import (SummaryInteractionReadRequest, SummaryInteractionGenerateRequest,
                         SummaryInteractionRefreshRequest, SummaryInteractionResponse)























# ---------------------------
# Health Check
# ---------------------------
@app.get("/health", response_model=StatusResponse)
def health():
    """Return API health status.

Returns:
    Service health payload used by readiness checks."""
    return StatusResponse(
        status="ok",
        message="Deep Reader API is running",
    )














_PDF_EXTRACTION_FAILURE_HTTP_STATUS = {
    PdfExtractionFailureReason.MODE_UNAVAILABLE: 501,
    PdfExtractionFailureReason.MODE_NOT_APPLICABLE: 422,
    PdfExtractionFailureReason.NO_TEXT: 422,
    PdfExtractionFailureReason.ENGINE_UNAVAILABLE: 503,
    PdfExtractionFailureReason.QUALITY_FAILED: 422,
    PdfExtractionFailureReason.BUDGET_EXCEEDED: 422,
    PdfExtractionFailureReason.EXTRACTION_FAILED: 502,
}
_PREPARATION_ERROR_RESPONSES = {
    422: {"model": PdfExtractionFailureResponse | PreparationValidationFailureResponse},
    501: {"model": PdfExtractionFailureResponse},
    502: {"model": PdfExtractionFailureResponse},
    503: {"model": PdfExtractionFailureResponse},
}


def _pdf_extraction_failure_response(request, error: PdfExtractionError) -> JSONResponse:
    payload = PdfExtractionFailureResponse(
        doc_name=request.doc_name,
        reason=error.reason,
        detail=str(error),
        pdf_extraction=PdfExtractionMetadataResponse(requested_mode=request.pdf_extraction_mode),
    )
    return JSONResponse(
        status_code=_PDF_EXTRACTION_FAILURE_HTTP_STATUS[error.reason],
        content=payload.model_dump(mode="json"),
    )


def _pdf_extraction_metadata(request, assets) -> PdfExtractionMetadataResponse:
    return PdfExtractionMetadataResponse(
        requested_mode=request.pdf_extraction_mode,
        effective_mode=assets.effective_pdf_extraction_mode,
        provenance=assets.pdf_extraction_provenance,
    )


@app.post("/documents/prepare", response_model=PrepareDocumentResponse, responses=_PREPARATION_ERROR_RESPONSES)
@_track_preparation
def prepare_document(request: PrepareDocumentRequest, response: Response):
    """Prepare document artifacts through REST for deterministic parser-mode testing."""
    try:
        assets = qa_coordinator.document_preparation_pipeline.prepare(
            doc_name=request.doc_name,
            force_rebuild=request.force_rebuild,
            mode=request.mode,
            structured_parser_mode=request.structured_parser_mode,
            pdf_extraction_mode=request.pdf_extraction_mode,
            toc_hint=request.toc_hint,
            enhancement_intent=request.enhancement_intent,
        )

        success = (
            assets.structured_document_ready
            and (
                request.mode.strip().lower() == "base"
                or (assets.faiss_ready and assets.profile_ready and assets.bundle_ready)
            )
        )
        if not success:
            response.status_code = 400

        return PrepareDocumentResponse(
            doc_name=request.doc_name,
            mode=request.mode,
            structured_parser_mode=request.structured_parser_mode,
            success=success,
            structured_document_ready=assets.structured_document_ready,
            structured_document_path=assets.structured_document_path,
            faiss_ready=assets.faiss_ready,
            profile_ready=assets.profile_ready,
            bundle_ready=assets.bundle_ready,
            errors=list(assets.errors),
            pdf_extraction=_pdf_extraction_metadata(request, assets),
        )
    except PdfExtractionError as error:
        return _pdf_extraction_failure_response(request, error)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post("/documents/prepare-task-layout", response_model=PrepareTaskLayoutResponse,
          responses={**_PREPARATION_ERROR_RESPONSES, 409: {"description": "Persisted task layout is not ready; explicit preparation guidance in detail."}})
@_track_preparation
def prepare_task_layout(request: PrepareTaskLayoutRequest):
    """Prepare a document when needed, then return its task-layout projection."""
    try:
        assets = None
        if request.layout_only:
            if request.toc_hint != "auto":
                raise HTTPException(status_code=400, detail="layout_only cannot apply toc_hint")
            if request.force_rebuild:
                raise HTTPException(status_code=400, detail="layout_only cannot rebuild source structure")
            if request.include_anchor_page_evidence:
                raise HTTPException(status_code=400, detail="layout_only cannot load raw page evidence; request evidence separately")
        else:
            assets = qa_coordinator.document_preparation_pipeline.prepare(
                doc_name=request.doc_name,
                force_rebuild=request.force_rebuild,
                mode="base",
                structured_parser_mode=request.structured_parser_mode,
                pdf_extraction_mode=request.pdf_extraction_mode,
                toc_hint=request.toc_hint,
                enhancement_intent=request.enhancement_intent,
            )
            if not assets.structured_document_ready:
                detail = " | ".join(assets.errors) or "structured document preparation failed"
                raise HTTPException(status_code=400, detail=detail)

        section_task_coordinator.ensure_document_task_layout(
            doc_name=request.doc_name,
            refresh_task_units=request.refresh_task_units,
            task_unit_split_mode=request.task_unit_split_mode,
            semantic_top_k_candidates=request.semantic_top_k_candidates,
        )
        layout = get_document_task_layout(
            GetDocumentTaskLayoutRequest(
                doc_name=request.doc_name,
                refresh_task_units=False,
                task_unit_split_mode=request.task_unit_split_mode,
                semantic_top_k_candidates=request.semantic_top_k_candidates,
                include_anchor_page_evidence=request.include_anchor_page_evidence,
            ),
            coordinator=section_task_coordinator
        )
        return PrepareTaskLayoutResponse(
            **layout.model_dump(),
            pdf_extraction=(
                _pdf_extraction_metadata(request, assets) if assets is not None
                else PdfExtractionMetadataResponse(requested_mode=request.pdf_extraction_mode)
            ),
        )
    except TaskLayoutNotReadyError as error:
        raise HTTPException(status_code=409, detail=str(error))
    except FileNotFoundError:
        raise HTTPException(status_code=409, detail=str(TaskLayoutNotReadyError("missing_structure")))
    except PdfExtractionError as error:
        return _pdf_extraction_failure_response(request, error)
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


# ---------------------------
# Ask Question
# ---------------------------




































@app.post(
    "/documents/manual-structure/validate",
    response_model=ManualStructureValidationResponse,
)
def validate_manual_structure(
    request: ManualStructureValidationRequest,
):
    """Validate and preview a manual structure plan without mutating document state."""
    try:
        return _build_manual_structure_validation_response(request)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))


@app.post("/documents/reparse-structure/preflight", response_model=EnhancementPreflightResponse)
def preflight_document_structure(request: EnhancementPreflightRequest):
    return enhancement_preflight_service.preflight(
        doc_name=request.doc_name, toc_hint=request.toc_hint,
        enhancement_intent=request.enhancement_intent,
        allow_ocr_cleanup=request.allow_ocr_cleanup,
    )


@app.get("/documents/reparse-structure/status", response_model=EnhancementActivityResponse)
def enhancement_activity(response: Response, doc_name: DocumentName):
    """Current activity only; no consent, generation, preparation or persistent writes."""
    response.headers["Cache-Control"] = "no-store"
    if not doc_name.strip():
        raise HTTPException(status_code=422, detail="invalid_document_name")
    try:
        status = ("running" if preparation_operations.snapshot().get(doc_name) == "building"
                  else enhancement_preflight_service.activity(doc_name))
        return EnhancementActivityResponse(doc_name=doc_name, status=status)
    except Exception:
        raise HTTPException(status_code=503, detail="enhancement_status_unavailable") from None


@app.post("/documents/reparse-structure/result", response_model=EnhancementOperationResponse)
def enhancement_operation_result(request: EnhancementOperationRequest):
    """Read operation evidence without starting generation, commit or layout."""
    try:
        return enhancement_preflight_service.operations.lookup(request.model_dump(),
            durable_reader=section_task_coordinator.read_committed_enhancement if request.allow_ocr_cleanup else None)
    except Exception:
        raise HTTPException(status_code=503, detail="enhancement_result_unavailable") from None


@app.post("/documents/reparse-structure", response_model=ReparseDocumentStructureResponse)
@_track_preparation
def reparse_document_structure(
    request: ReparseDocumentStructureRequest,
    response: Response,
):
    """Run explicit structure reparse action and replace single active source on success."""
    normalized_parser_mode = request.parser_mode.strip().lower().replace("-", "_")
    if normalized_parser_mode == "manual_structure":
        result = section_task_coordinator.commit_manual_structure_reparse(
            doc_name=request.doc_name,
            manual_structure=_map_manual_structure_plan_dto(request),
        )
        response.status_code = result.status_code
        return ReparseDocumentStructureResponse(
            success=result.success,
            doc_name=result.doc_name,
            parser_mode=result.parser_mode,
            structured_document_path=result.structured_document_path,
            error=result.error,
            section_count=result.section_count,
        )

    if normalized_parser_mode not in {"common", "llm_enhanced"}:
        raise HTTPException(
            status_code=400,
            detail=(
                "unknown parser_mode. supported values: common, llm_enhanced"
            ),
        )

    try:
        def execute():
            return section_task_coordinator.reparse_document_structure(
                doc_name=request.doc_name,
                parser_mode=normalized_parser_mode,
                toc_hint=request.toc_hint,
                enhancement_intent=request.enhancement_intent,
                **({"discard_interactions": request.discard_interactions,
                    "confirmation_token": request.confirmation_token}
                   if normalized_parser_mode == "llm_enhanced" else {}),
                **({"allow_ocr_cleanup": True} if request.allow_ocr_cleanup else {}),
            )
        result = (enhancement_preflight_service.operations.execute(request.model_dump(), execute,
                    durable_reader=section_task_coordinator.read_committed_enhancement if request.allow_ocr_cleanup else None)
                  if normalized_parser_mode == "llm_enhanced" else execute())
        if result.success and request.allow_ocr_cleanup:
            result = section_task_coordinator.finish_enhancement_layout(request.model_dump())
        if result.success:
            return ReparseDocumentStructureResponse(
                success=True,
                doc_name=result.doc_name,
                parser_mode=result.parser_mode,
                structured_document_path=result.structured_document_path,
                error=None,
                section_count=result.section_count,
                structure_version=getattr(result, "structure_version", None),
                change_kind=getattr(result, "change_kind", None),
                committed=getattr(result, "committed", None),
                interactions_cleared=getattr(result, "interactions_cleared", None),
                reading_layout_required=getattr(result, "reading_layout_required", None),
                retryable=getattr(result, "retryable", False),
                cleanup=getattr(result, "cleanup", None), phase=getattr(result, "phase", None),
                retry_stage=getattr(result, "retry_stage", None), layout_error=getattr(result, "layout_error", None),
                review_required=getattr(result, "review_required", None),
                pending_review_count=getattr(result, "pending_review_count", None),
            )

        response.status_code = _resolve_reparse_failure_status(result.error or "")
        return ReparseDocumentStructureResponse(
            success=False,
            doc_name=result.doc_name,
            parser_mode=result.parser_mode,
            structured_document_path=result.structured_document_path,
            error=result.error,
            section_count=result.section_count,
            retryable=getattr(result, "retryable", False),
            retry_stage=getattr(result, "retry_stage", None),
        )
    except EnhancementConflict as error:
        if error.capacity is not None:
            from api_schemas import EnhancementCapacityResponse
            return JSONResponse(status_code=error.status_code, content={
                "detail": error.reason,
                "capacity": EnhancementCapacityResponse.model_validate(error.capacity).model_dump()})
        raise HTTPException(status_code=error.status_code, detail=error.reason)
    except HTTPException:
        raise
    except ValueError as error:
        if normalized_parser_mode == "llm_enhanced":
            raise HTTPException(status_code=500, detail="enhancement_execution_failed") from None
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        if normalized_parser_mode == "llm_enhanced":
            raise HTTPException(status_code=500, detail="enhancement_execution_failed") from None
        raise HTTPException(status_code=500, detail=str(error))


from types import SimpleNamespace as _RoutePorts
from document_library_routes import router as document_library_router
def _document_library_ports():
    return _RoutePorts(repository=document_artifact_repository, raw_root=_RAW_DOCUMENT_BASE_DIR,
        activity=preparation_operations, namespace=_document_lifecycle_namespace,
        file_limit=_DOCUMENT_UPLOAD_MAX_BYTES, request_limit=_DOCUMENT_UPLOAD_REQUEST_MAX_BYTES)
app.state.document_library_ports = _document_library_ports
app.include_router(document_library_router)

from document_lifecycle_routes import router as document_lifecycle_router, _document_lifecycle_namespace as _lifecycle_namespace
def _document_lifecycle_ports():
    return _RoutePorts(repository=document_artifact_repository, raw_root=_RAW_DOCUMENT_BASE_DIR,
        derived_root=_DERIVED_DOCUMENT_BASE_DIR, activity=preparation_operations)
def _document_lifecycle_namespace(name):
    return _lifecycle_namespace(name, ports=_document_lifecycle_ports())
app.state.document_lifecycle_ports = _document_lifecycle_ports
app.include_router(document_lifecycle_router)
