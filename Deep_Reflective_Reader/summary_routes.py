"""Production modern/legacy summary endpoints with explicit coordinator dependency."""
from typing import Annotated
from pydantic import ValidationError
from section_tasks.summary_interaction_service import SummaryStorageError
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from api_schemas import (
    SummaryInteractionReadRequest, SummaryInteractionGenerateRequest,
    SummaryInteractionRefreshRequest, SummaryInteractionResponse,
    SectionTaskRequest, SectionTaskResponse, SummarizeChapterRequest, SummarizeChapterResponse,
)
from reading_interaction_route_support import _reading_target_kwargs, _raise_reading_interaction_http_exception
from summary_route_support import (
    _map_reading_interaction_envelope, _reading_interaction_http_status, _resolve_section_task_failure_status,
)

router = APIRouter()


def get_summary_coordinator(request: Request):
    coordinator = getattr(request.app.state, "summary_coordinator", None)
    if coordinator is None:
        raise HTTPException(status_code=503, detail="summary_service_unavailable")
    return coordinator


Coordinator = Annotated[object, Depends(get_summary_coordinator)]


def _summary_route(operation, request, response, coordinator):
    try:
        result = getattr(coordinator, operation)(**_reading_target_kwargs(request.target))
        mapped = SummaryInteractionResponse(envelope=_map_reading_interaction_envelope(result),
                                             payload=result.payload if result.status == "completed" else None)
        response.status_code = _reading_interaction_http_status(result.status)
        return mapped
    except (SummaryStorageError, ValidationError):
        # Stored domain/response failures are not client request errors. Never
        # serialize ValidationError input values or another document's payload.
        raise HTTPException(status_code=503, detail="summary_storage_invalid") from None
    except Exception as error:
        _raise_reading_interaction_http_exception(error)


@router.post("/documents/reading-interactions/summary/read", response_model=SummaryInteractionResponse)
def read_summary_interaction(request: SummaryInteractionReadRequest, response: Response, coordinator: Coordinator):
    return _summary_route("read_summary_artifact", request, response, coordinator)


@router.post("/documents/reading-interactions/summary/generate", response_model=SummaryInteractionResponse)
def generate_summary_interaction(request: SummaryInteractionGenerateRequest, response: Response, coordinator: Coordinator):
    return _summary_route("generate_summary_artifact", request, response, coordinator)


@router.post("/documents/reading-interactions/summary/refresh", response_model=SummaryInteractionResponse)
def refresh_summary_interaction(request: SummaryInteractionRefreshRequest, response: Response, coordinator: Coordinator):
    return _summary_route("refresh_summary_artifact", request, response, coordinator)


@router.post("/documents/section-summary", response_model=SectionTaskResponse)
def summarize_document_section(request: SectionTaskRequest, response: Response, coordinator: Coordinator):
    """Run summary task for one structured section."""
    try:
        result = coordinator.summarize_section(
            doc_name=request.doc_name,
            section_id=request.section_id,
            task_unit_split_mode=request.task_unit_split_mode,
            semantic_top_k_candidates=request.semantic_top_k_candidates,
            refresh_summary=request.refresh_summary,
        )
        if result.success:
            return SectionTaskResponse(
                doc_name=request.doc_name,
                section_id=request.section_id,
                success=True,
                result=result.payload,
                reason=None,
                cache_hit=result.cache_hit,
            )
        response.status_code = _resolve_section_task_failure_status(result.reason)
        return SectionTaskResponse(
            doc_name=request.doc_name,
            section_id=request.section_id,
            success=False,
            result=None,
            reason=result.reason,
            cache_hit=result.cache_hit,
        )
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@router.post("/documents/summarize-chapter", response_model=SummarizeChapterResponse)
def summarize_document_chapter(
    request: SummarizeChapterRequest,
    response: Response,
    coordinator: Coordinator,
):
    """Run summary task for one chapter resolved by chapter_id first, then title."""
    try:
        response_chapter_title = request.chapter_title or request.chapter_id or ""
        result = coordinator.summarize_chapter(
            doc_name=request.doc_name,
            chapter_title=request.chapter_title,
            chapter_id=request.chapter_id,
            task_unit_split_mode=request.task_unit_split_mode,
            semantic_top_k_candidates=request.semantic_top_k_candidates,
            refresh_summary=request.refresh_summary,
        )
        if result.success:
            return SummarizeChapterResponse(
                doc_name=request.doc_name,
                chapter_title=response_chapter_title,
                success=True,
                result=result.payload,
                reason=None,
                cache_hit=result.cache_hit,
            )

        response.status_code = _resolve_section_task_failure_status(result.reason)
        return SummarizeChapterResponse(
            doc_name=request.doc_name,
            chapter_title=response_chapter_title,
            success=False,
            result=None,
            reason=result.reason,
            cache_hit=result.cache_hit,
        )
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
