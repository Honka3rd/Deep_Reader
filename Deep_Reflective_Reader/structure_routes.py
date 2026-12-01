"""Explicit structure routes; external preparation remains behind existing ports."""
import re
from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from api_document_name import DocumentName
from app.enhancement_preflight import EnhancementConflict
from app.section_task_coordinator import ManualStructureAnchorDTO, ManualStructureEntryDTO, ManualStructurePlanDTO
from document_structure.manual_structure_projection import (ManualStructureAnchor, ManualStructureEntry, ManualStructureProjectionResult, project_manual_structure_plan)
from api_schemas import (ManualStructureValidationRequest, ManualStructureValidationResponse, ManualStructureValidationIssueResponse, ManualStructureNormalizedEntryResponse, ManualStructurePreviewChapterResponse, ManualStructurePreviewSectionResponse, ManualStructurePreviewProvenanceResponse, ReparseDocumentStructureRequest, ReparseDocumentStructureResponse, EnhancementPreflightRequest, EnhancementPreflightResponse, EnhancementActivityResponse, EnhancementOperationRequest, EnhancementOperationResponse)
from preparation_routes import track_preparation

router = APIRouter()

def get_structure_ports(request: Request):
    return request.app.state.structure_ports()

StructurePorts = Annotated[object, Depends(get_structure_ports)]

def _track_structure(handler):
    return track_preparation(handler, lambda kwargs: kwargs["ports"].activity)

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


@router.post(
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


@router.post("/documents/reparse-structure/preflight", response_model=EnhancementPreflightResponse)
def preflight_document_structure(request: EnhancementPreflightRequest, *, ports: StructurePorts):
    return ports.preflight.preflight(
        doc_name=request.doc_name, toc_hint=request.toc_hint,
        enhancement_intent=request.enhancement_intent,
        allow_ocr_cleanup=request.allow_ocr_cleanup,
    )


@router.get("/documents/reparse-structure/status", response_model=EnhancementActivityResponse)
def enhancement_activity(response: Response, doc_name: DocumentName, *, ports: StructurePorts):
    """Current activity only; no consent, generation, preparation or persistent writes."""
    response.headers["Cache-Control"] = "no-store"
    if not doc_name.strip():
        raise HTTPException(status_code=422, detail="invalid_document_name")
    try:
        status = ("running" if ports.activity.snapshot().get(doc_name) == "building"
                  else ports.preflight.activity(doc_name))
        return EnhancementActivityResponse(doc_name=doc_name, status=status)
    except Exception:
        raise HTTPException(status_code=503, detail="enhancement_status_unavailable") from None


@router.post("/documents/reparse-structure/result", response_model=EnhancementOperationResponse)
def enhancement_operation_result(request: EnhancementOperationRequest, *, ports: StructurePorts):
    """Read operation evidence without starting generation, commit or layout."""
    try:
        return ports.preflight.operations.lookup(request.model_dump(),
            durable_reader=ports.coordinator.read_committed_enhancement if request.allow_ocr_cleanup else None)
    except Exception:
        raise HTTPException(status_code=503, detail="enhancement_result_unavailable") from None


@router.post("/documents/reparse-structure", response_model=ReparseDocumentStructureResponse)
@_track_structure
def reparse_document_structure(
    request: ReparseDocumentStructureRequest,
    response: Response,
    *, ports: StructurePorts,
):
    """Run explicit structure reparse action and replace single active source on success."""
    normalized_parser_mode = request.parser_mode.strip().lower().replace("-", "_")
    if normalized_parser_mode == "manual_structure":
        result = ports.coordinator.commit_manual_structure_reparse(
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
            return ports.coordinator.reparse_document_structure(
                doc_name=request.doc_name,
                parser_mode=normalized_parser_mode,
                toc_hint=request.toc_hint,
                enhancement_intent=request.enhancement_intent,
                **({"discard_interactions": request.discard_interactions,
                    "confirmation_token": request.confirmation_token}
                   if normalized_parser_mode == "llm_enhanced" else {}),
                **({"allow_ocr_cleanup": True} if request.allow_ocr_cleanup else {}),
            )
        result = (ports.preflight.operations.execute(request.model_dump(), execute,
                    durable_reader=ports.coordinator.read_committed_enhancement if request.allow_ocr_cleanup else None)
                  if normalized_parser_mode == "llm_enhanced" else execute())
        if result.success and request.allow_ocr_cleanup:
            result = ports.coordinator.finish_enhancement_layout(request.model_dump())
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
