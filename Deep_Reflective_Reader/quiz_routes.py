"""Production quiz endpoints; use the application's existing coordinator."""
from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import ValidationError
from api_schemas import (
    QuizInteractionReadRequest, QuizInteractionGenerateRequest, QuizInteractionRefreshRequest,
    QuizInteractionResponse, QuizArtifactPayloadResponse, QuizArtifactItemResponse,
    SectionTaskRequest, SectionQuizResponse, ChapterQuizRequest, ChapterQuizResponse, QuizQuestionResponse,
)
from reading_interaction_route_support import _reading_target_kwargs, _raise_reading_interaction_http_exception
from summary_route_support import _map_reading_interaction_envelope, _reading_interaction_http_status, _resolve_section_task_failure_status

router = APIRouter()


def get_quiz_coordinator(request: Request):
    coordinator = getattr(request.app.state, "quiz_coordinator", None)
    if coordinator is None:
        raise HTTPException(status_code=503, detail="quiz_service_unavailable")
    return coordinator


Coordinator = Annotated[object, Depends(get_quiz_coordinator)]


def _map_quiz_interaction_response(result) -> QuizInteractionResponse:
    """Map app quiz result into the public quiz response schema."""
    payload = None
    if result.status == "completed":
        raw_payload = dict(result.payload)
        raw_items = raw_payload.get("items", [])
        payload = QuizArtifactPayloadResponse(
            max_items=(
                None
                if result.metadata.get("max_items") is None
                else int(result.metadata.get("max_items"))
            ),
            items=[
                _map_quiz_interaction_item(raw_item, index)
                for index, raw_item in enumerate(raw_items)
            ],
        )
    return QuizInteractionResponse(
        envelope=_map_reading_interaction_envelope(result),
        payload=payload,
    )



def _map_quiz_interaction_item(
    raw_item: object,
    index: int,
) -> QuizArtifactItemResponse:
    """Map internal quiz item keys to the drawer-oriented public schema."""
    if not isinstance(raw_item, dict):
        raise ValueError(f"quiz item {index} must be an object")
    item_id = raw_item.get("item_id")
    item_type = raw_item.get("item_type", raw_item.get("type"))
    prompt = raw_item.get("prompt", raw_item.get("question"))
    options = raw_item.get("options", raw_item.get("choices"))
    return QuizArtifactItemResponse(
        item_id=str(item_id or f"q{index + 1}"),
        item_type=str(item_type or ""),
        prompt=str(prompt or ""),
        options=None if options is None else [str(option) for option in options],
        answer=raw_item.get("answer"),
        explanation=(
            None
            if raw_item.get("explanation") is None
            else str(raw_item.get("explanation"))
        ),
    )



@router.post(
    "/documents/reading-interactions/quiz/read",
    response_model=QuizInteractionResponse,
)
def read_quiz_interaction(
    request: QuizInteractionReadRequest,
    response: Response,
    coordinator: Coordinator,
):
    """Read a persisted target-agnostic quiz artifact without generation."""
    try:
        result = coordinator.read_quiz_artifact(
            **_reading_target_kwargs(request.target)
        )
        mapped_response = _map_quiz_interaction_response(result)
        response.status_code = _reading_interaction_http_status(
            mapped_response.envelope.status
        )
        return mapped_response
    except (FileNotFoundError, ValueError, ValidationError) as error:
        _raise_reading_interaction_http_exception(error)
    except Exception as error:
        _raise_reading_interaction_http_exception(error)



@router.post(
    "/documents/reading-interactions/quiz/generate",
    response_model=QuizInteractionResponse,
)
def generate_quiz_interaction(
    request: QuizInteractionGenerateRequest,
    response: Response,
    coordinator: Coordinator,
):
    """Generate or reuse a persisted target-agnostic quiz artifact."""
    try:
        result = coordinator.generate_quiz_artifact(
            **_reading_target_kwargs(request.target),
            prompt_instruction_version=request.prompt_instruction_version,
        )
        mapped_response = _map_quiz_interaction_response(result)
        response.status_code = _reading_interaction_http_status(
            mapped_response.envelope.status
        )
        return mapped_response
    except (FileNotFoundError, ValueError, ValidationError) as error:
        _raise_reading_interaction_http_exception(error)
    except Exception as error:
        _raise_reading_interaction_http_exception(error)



@router.post(
    "/documents/reading-interactions/quiz/refresh",
    response_model=QuizInteractionResponse,
)
def refresh_quiz_interaction(
    request: QuizInteractionRefreshRequest,
    response: Response,
    coordinator: Coordinator,
):
    """Explicitly regenerate the current target-agnostic quiz artifact."""
    try:
        result = coordinator.refresh_quiz_artifact(
            **_reading_target_kwargs(request.target),
            prompt_instruction_version=request.prompt_instruction_version,
        )
        mapped_response = _map_quiz_interaction_response(result)
        response.status_code = _reading_interaction_http_status(
            mapped_response.envelope.status
        )
        return mapped_response
    except (FileNotFoundError, ValueError, ValidationError) as error:
        _raise_reading_interaction_http_exception(error)
    except Exception as error:
        _raise_reading_interaction_http_exception(error)



@router.post("/documents/section-quiz", response_model=SectionQuizResponse)
def generate_document_section_quiz(request: SectionTaskRequest, response: Response, coordinator: Coordinator):
    """Run quiz task for one structured section."""
    try:
        result = coordinator.generate_section_quiz(
            doc_name=request.doc_name,
            section_id=request.section_id,
            task_unit_split_mode=request.task_unit_split_mode,
            semantic_top_k_candidates=request.semantic_top_k_candidates,
            refresh_quiz=request.refresh_quiz,
        )
        if result.success:
            questions = [
                QuizQuestionResponse(
                    question_id=question.question_id,
                    question_text=question.question_text,
                    answer_text=question.answer_text,
                )
                for question in (result.payload or [])
            ]
            return SectionQuizResponse(
                doc_name=request.doc_name,
                section_id=request.section_id,
                success=True,
                questions=questions,
                reason=None,
                cache_hit=result.cache_hit,
            )
        response.status_code = _resolve_section_task_failure_status(result.reason)
        return SectionQuizResponse(
            doc_name=request.doc_name,
            section_id=request.section_id,
            success=False,
            questions=None,
            reason=result.reason,
            cache_hit=result.cache_hit,
        )
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))



@router.post("/documents/chapter-quiz", response_model=ChapterQuizResponse)
def generate_document_chapter_quiz(
    request: ChapterQuizRequest,
    response: Response,
    coordinator: Coordinator,
):
    """Run quiz task for one chapter resolved by chapter_id first, then title."""
    try:
        response_chapter_title = request.chapter_title or request.chapter_id or ""
        result = coordinator.generate_chapter_quiz(
            doc_name=request.doc_name,
            chapter_title=request.chapter_title,
            chapter_id=request.chapter_id,
            task_unit_split_mode=request.task_unit_split_mode,
            semantic_top_k_candidates=request.semantic_top_k_candidates,
            refresh_quiz=request.refresh_quiz,
        )
        if result.success:
            questions = [
                QuizQuestionResponse(
                    question_id=question.question_id,
                    question_text=question.question_text,
                    answer_text=question.answer_text,
                )
                for question in (result.payload or [])
            ]
            return ChapterQuizResponse(
                doc_name=request.doc_name,
                chapter_title=response_chapter_title,
                success=True,
                questions=questions,
                reason=None,
                cache_hit=result.cache_hit,
            )

        response.status_code = _resolve_section_task_failure_status(result.reason)
        return ChapterQuizResponse(
            doc_name=request.doc_name,
            chapter_title=response_chapter_title,
            success=False,
            questions=None,
            reason=result.reason,
            cache_hit=result.cache_hit,
        )
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
