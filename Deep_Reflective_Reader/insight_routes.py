"""Production insight routes with the existing coordinator dependency."""
from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import ValidationError
from api_schemas import (AnalysisInteractionReadRequest,AnalysisInteractionGenerateRequest,
    AnalysisInteractionRefreshRequest,AnalysisInteractionResponse,AnalysisArtifactPayloadResponse)
from reading_interaction_route_support import _reading_target_kwargs,_raise_reading_interaction_http_exception
from summary_route_support import _map_reading_interaction_envelope,_reading_interaction_http_status
router=APIRouter()

def get_insight_coordinator(request: Request):
    coordinator=getattr(request.app.state,"insight_coordinator",None)
    if coordinator is None:
        raise HTTPException(status_code=503,detail="insight_service_unavailable")
    return coordinator

Coordinator=Annotated[object,Depends(get_insight_coordinator)]

def _map_analysis_interaction_response(result) -> AnalysisInteractionResponse:
    """Map app analysis result into the public analysis response schema."""
    payload = None
    if result.status == "completed":
        raw_payload = dict(result.payload)
        interpretation = raw_payload.get("interpretation")
        if not isinstance(interpretation, str) or not interpretation.strip():
            interpretation = raw_payload.get("reasoning")
        payload = AnalysisArtifactPayloadResponse(
            summary=str(raw_payload.get("summary", "")),
            reasoning=str(raw_payload.get("reasoning", "")),
            interpretation=str(interpretation or ""),
            explanation=(
                None
                if raw_payload.get("explanation") is None
                else str(raw_payload.get("explanation"))
            ),
            key_points=[
                str(key_point)
                for key_point in raw_payload.get("key_points", [])
            ],
        )
    return AnalysisInteractionResponse(
        envelope=_map_reading_interaction_envelope(result),
        payload=payload,
    )


@router.post(
    "/documents/reading-interactions/insight/read",
    response_model=AnalysisInteractionResponse,
)
def read_analysis_interaction(
    request: AnalysisInteractionReadRequest,
    response: Response,
    coordinator: Coordinator,
):
    """Read a persisted inline insight/analysis artifact without generation."""
    try:
        result = coordinator.read_analysis_artifact(
            **_reading_target_kwargs(request.target)
        )
        mapped_response = _map_analysis_interaction_response(result)
        response.status_code = _reading_interaction_http_status(
            mapped_response.envelope.status
        )
        return mapped_response
    except (FileNotFoundError, ValueError, ValidationError) as error:
        _raise_reading_interaction_http_exception(error)
    except Exception as error:
        _raise_reading_interaction_http_exception(error)


@router.post(
    "/documents/reading-interactions/insight/generate",
    response_model=AnalysisInteractionResponse,
)
def generate_analysis_interaction(
    request: AnalysisInteractionGenerateRequest,
    response: Response,
    coordinator: Coordinator,
):
    """Generate or reuse a persisted inline insight/analysis artifact."""
    try:
        result = coordinator.generate_analysis_artifact(
            **_reading_target_kwargs(request.target),
            prompt_instruction_version=request.prompt_instruction_version,
        )
        mapped_response = _map_analysis_interaction_response(result)
        response.status_code = _reading_interaction_http_status(
            mapped_response.envelope.status
        )
        return mapped_response
    except (FileNotFoundError, ValueError, ValidationError) as error:
        _raise_reading_interaction_http_exception(error)
    except Exception as error:
        _raise_reading_interaction_http_exception(error)


@router.post(
    "/documents/reading-interactions/insight/refresh",
    response_model=AnalysisInteractionResponse,
)
def refresh_analysis_interaction(
    request: AnalysisInteractionRefreshRequest,
    response: Response,
    coordinator: Coordinator,
):
    """Explicitly regenerate the current inline insight/analysis artifact."""
    try:
        result = coordinator.refresh_analysis_artifact(
            **_reading_target_kwargs(request.target),
            prompt_instruction_version=request.prompt_instruction_version,
        )
        mapped_response = _map_analysis_interaction_response(result)
        response.status_code = _reading_interaction_http_status(
            mapped_response.envelope.status
        )
        return mapped_response
    except (FileNotFoundError, ValueError, ValidationError) as error:
        _raise_reading_interaction_http_exception(error)
    except Exception as error:
        _raise_reading_interaction_http_exception(error)
