from preparation_routes import (
    router as preparation_router, track_preparation, _PREPARATION_ERROR_RESPONSES,
    _pdf_extraction_failure_response, _pdf_extraction_metadata,
)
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

_RAW_DOCUMENT_EXTENSIONS: tuple[str, ...] = (".pdf", ".txt", ".epub")
_RAW_DOCUMENT_BASE_DIR = Path("data/raw")
_DERIVED_DOCUMENT_BASE_DIR = Path("data/faiss")
_DOCUMENT_UPLOAD_MAX_BYTES = 50 * 1024 * 1024
_DOCUMENT_UPLOAD_REQUEST_MAX_BYTES = 51 * 1024 * 1024












preparation_operations = PreparationOperations()


def _preparation_ports():
    from types import SimpleNamespace
    return SimpleNamespace(pipeline=qa_coordinator.document_preparation_pipeline,
        coordinator=section_task_coordinator, activity=preparation_operations)


app.state.epub_image_capability = lambda: qa_coordinator.container.image_transcriber().describe_availability()
app.state.preparation_ports = _preparation_ports
app.include_router(preparation_router)


def _track_preparation(handler):
    return track_preparation(handler, lambda _kwargs: preparation_operations)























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














# ---------------------------
# Ask Question
# ---------------------------














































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


from structure_routes import router as structure_router

def _structure_ports():
    return _RoutePorts(coordinator=section_task_coordinator,
        preflight=enhancement_preflight_service, activity=preparation_operations)

app.state.structure_ports = _structure_ports
app.include_router(structure_router)
