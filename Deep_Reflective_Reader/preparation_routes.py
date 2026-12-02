"""Explicit preparation routes; pipeline execution is an injectable external boundary."""
from functools import wraps
from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from app.preparation_operations import PreparationBusyError
from app.task_layout_readiness import TaskLayoutNotReadyError
from doc_loaders.pdf_extraction_contract import PdfExtractionError, PdfExtractionFailureReason
from llm.provider_types import ProviderConfigurationError
from api_schemas import (PreparationCapabilitiesResponse, PrepareDocumentRequest, PrepareDocumentResponse,
    PrepareTaskLayoutRequest, PrepareTaskLayoutResponse, PdfExtractionFailureResponse,
    PdfExtractionMetadataResponse, EpubExtractionMetadataResponse, PreparationValidationFailureResponse, GetDocumentTaskLayoutRequest)
from reading_content_routes import get_document_task_layout

router = APIRouter()


def get_preparation_ports(request: Request):
    return request.app.state.preparation_ports()


PreparationPorts = Annotated[object, Depends(get_preparation_ports)]


def get_image_capability(request: Request):
    # Separate from preparation ports: no coordinator/pipeline/book access.
    return request.app.state.epub_image_capability


@router.get("/documents/preparation-capabilities", response_model=PreparationCapabilitiesResponse)
def preparation_capabilities(response: Response, capability=Depends(get_image_capability)):
    response.headers["Cache-Control"] = "no-store"
    try:
        image = capability()
    except ProviderConfigurationError:
        image = {"available": False, "reason": "configuration_unavailable"}
    return PreparationCapabilitiesResponse(epub={
        "native": {"available": True, "reason": None}, "image_transcription": image,
    })


def track_preparation(handler, activity_for):
    @wraps(handler)
    def tracked(request, *args, **kwargs):
        try:
            with activity_for(kwargs).track(request.doc_name) as outcome:
                result = handler(request, *args, **kwargs)
                outcome["success"] = (
                    getattr(result, "status_code", 200) < 400
                    and getattr(result, "success", True) is True
                )
                return result
        except PreparationBusyError:
            raise HTTPException(status_code=409, detail="document_preparation_in_progress") from None
    return tracked


def _track_current_preparation(handler):
    return track_preparation(handler, lambda kwargs: kwargs['ports'].activity)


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
        epub_extraction=EpubExtractionMetadataResponse(requested_mode=request.epub_extraction_mode),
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


def _epub_extraction_metadata(request, assets) -> EpubExtractionMetadataResponse:
    return EpubExtractionMetadataResponse(
        requested_mode=request.epub_extraction_mode,
        effective_mode=assets.effective_epub_extraction_mode,
        provenance=assets.epub_extraction_provenance,
    )


@router.post("/documents/prepare", response_model=PrepareDocumentResponse, responses=_PREPARATION_ERROR_RESPONSES)
@_track_current_preparation
def prepare_document(request: PrepareDocumentRequest, response: Response, *, ports: PreparationPorts):
    """Prepare document artifacts through REST for deterministic parser-mode testing."""
    try:
        assets = ports.pipeline.prepare(
            doc_name=request.doc_name,
            force_rebuild=request.force_rebuild,
            mode=request.mode,
            structured_parser_mode=request.structured_parser_mode,
            pdf_extraction_mode=request.pdf_extraction_mode,
            epub_extraction_mode=request.epub_extraction_mode,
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
            epub_extraction=_epub_extraction_metadata(request, assets),
        )
    except PdfExtractionError as error:
        return _pdf_extraction_failure_response(request, error)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@router.post("/documents/prepare-task-layout", response_model=PrepareTaskLayoutResponse,
          responses={**_PREPARATION_ERROR_RESPONSES, 409: {"description": "Persisted task layout is not ready; explicit preparation guidance in detail."}})
@_track_current_preparation
def prepare_task_layout(request: PrepareTaskLayoutRequest, *, ports: PreparationPorts):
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
            assets = ports.pipeline.prepare(
                doc_name=request.doc_name,
                force_rebuild=request.force_rebuild,
                mode="base",
                structured_parser_mode=request.structured_parser_mode,
                pdf_extraction_mode=request.pdf_extraction_mode,
                epub_extraction_mode=request.epub_extraction_mode,
                toc_hint=request.toc_hint,
                enhancement_intent=request.enhancement_intent,
            )
            if not assets.structured_document_ready:
                detail = " | ".join(assets.errors) or "structured document preparation failed"
                raise HTTPException(status_code=400, detail=detail)

        ports.coordinator.ensure_document_task_layout(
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
            coordinator=ports.coordinator
        )
        return PrepareTaskLayoutResponse(
            **layout.model_dump(),
            pdf_extraction=(
                _pdf_extraction_metadata(request, assets) if assets is not None
                else PdfExtractionMetadataResponse(requested_mode=request.pdf_extraction_mode)
            ),
            epub_extraction=(
                _epub_extraction_metadata(request, assets) if assets is not None
                else EpubExtractionMetadataResponse(requested_mode=request.epub_extraction_mode)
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
