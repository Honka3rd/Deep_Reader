"""Production critical-thinking routes with explicit coordinator dependency."""
from typing import Annotated
from fastapi import APIRouter,Depends,HTTPException,Request,Response
from pydantic import ValidationError
from api_schemas import (CriticalThinkingSessionReadRequest,CriticalThinkingQuestionGenerateRequest,
 CriticalThinkingAnswerSubmitRequest,CriticalThinkingEvaluationRetryRequest,CriticalThinkingSessionResponse,
 CriticalThinkingSessionPayloadResponse)
from reading_interaction_route_support import _reading_target_kwargs,_raise_reading_interaction_http_exception
from summary_route_support import _map_reading_interaction_envelope,_reading_interaction_http_status
router=APIRouter()
def get_thinking_coordinator(request: Request):
    coordinator=getattr(request.app.state,"thinking_coordinator",None)
    if coordinator is None:raise HTTPException(status_code=503,detail="thinking_service_unavailable")
    return coordinator
Coordinator=Annotated[object,Depends(get_thinking_coordinator)]

def _map_critical_thinking_session_response(result) -> CriticalThinkingSessionResponse:
    """Map app critical-thinking session result into the public response schema."""
    payload = None
    if result.status in {
        "question_generated",
        "answer_submitted",
        "evaluation_failed",
        "completed",
    }:
        raw_payload = dict(result.payload)
        submitted_answer = raw_payload.get(
            "submitted_answer",
            raw_payload.get("answer"),
        )
        payload = CriticalThinkingSessionPayloadResponse(
            question=(
                None
                if raw_payload.get("question") is None
                else str(raw_payload.get("question"))
            ),
            submitted_answer=(
                None
                if submitted_answer is None
                else str(submitted_answer)
            ),
            evaluation=raw_payload.get("evaluation"),
            session_revision=result.metadata.get("session_revision"),
        )
    return CriticalThinkingSessionResponse(
        envelope=_map_reading_interaction_envelope(result),
        payload=payload,
    )


@router.post(
    "/documents/reading-interactions/critical-thinking/read",
    response_model=CriticalThinkingSessionResponse,
)
def read_critical_thinking_interaction(
    request: CriticalThinkingSessionReadRequest,
    response: Response,
    coordinator: Coordinator,
):
    """Read a persisted critical-thinking session without generation."""
    try:
        result = coordinator.read_critical_thinking_session(
            **_reading_target_kwargs(request.target),
            session_id=request.session_id,
        )
        mapped_response = _map_critical_thinking_session_response(result)
        response.status_code = _reading_interaction_http_status(
            mapped_response.envelope.status
        )
        return mapped_response
    except (FileNotFoundError, ValueError, ValidationError) as error:
        _raise_reading_interaction_http_exception(error)
    except Exception as error:
        _raise_reading_interaction_http_exception(error)


@router.post(
    "/documents/reading-interactions/critical-thinking/generate-question",
    response_model=CriticalThinkingSessionResponse,
)
def generate_critical_thinking_question_interaction(
    request: CriticalThinkingQuestionGenerateRequest,
    response: Response,
    coordinator: Coordinator,
):
    """Generate and persist one critical-thinking question session."""
    try:
        result = coordinator.generate_critical_thinking_question(
            **_reading_target_kwargs(request.target),
            prompt_instruction_version=request.prompt_instruction_version,
        )
        mapped_response = _map_critical_thinking_session_response(result)
        response.status_code = _reading_interaction_http_status(
            mapped_response.envelope.status
        )
        return mapped_response
    except (FileNotFoundError, ValueError, ValidationError) as error:
        _raise_reading_interaction_http_exception(error)
    except Exception as error:
        _raise_reading_interaction_http_exception(error)


@router.post(
    "/documents/reading-interactions/critical-thinking/submit-answer",
    response_model=CriticalThinkingSessionResponse,
)
def submit_critical_thinking_answer_interaction(
    request: CriticalThinkingAnswerSubmitRequest,
    response: Response,
    coordinator: Coordinator,
):
    """Submit an answer and evaluate the critical-thinking session."""
    try:
        result = coordinator.submit_critical_thinking_answer(
            **_reading_target_kwargs(request.target),
            session_id=request.session_id,
            answer=request.answer,
        )
        mapped_response = _map_critical_thinking_session_response(result)
        response.status_code = _reading_interaction_http_status(
            mapped_response.envelope.status
        )
        return mapped_response
    except (FileNotFoundError, ValueError, ValidationError) as error:
        _raise_reading_interaction_http_exception(error)
    except Exception as error:
        _raise_reading_interaction_http_exception(error)


@router.post(
    "/documents/reading-interactions/critical-thinking/retry-evaluation",
    response_model=CriticalThinkingSessionResponse,
)
def retry_critical_thinking_evaluation_interaction(
    request: CriticalThinkingEvaluationRetryRequest,
    response: Response,
    coordinator: Coordinator,
):
    """Retry evaluation while preserving the generated question and answer."""
    try:
        result = coordinator.retry_critical_thinking_evaluation(
            **_reading_target_kwargs(request.target),
            session_id=request.session_id,
            expected_session_revision=request.expected_session_revision,
            acknowledge_possible_duplicate_cost=request.acknowledge_possible_duplicate_cost,
        )
        mapped_response = _map_critical_thinking_session_response(result)
        response.status_code = _reading_interaction_http_status(
            mapped_response.envelope.status
        )
        return mapped_response
    except (FileNotFoundError, ValueError, ValidationError) as error:
        _raise_reading_interaction_http_exception(error)
    except Exception as error:
        _raise_reading_interaction_http_exception(error)
