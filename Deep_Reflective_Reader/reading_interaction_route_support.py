"""Shared interaction transport helpers; no app startup or business policy."""
from fastapi import HTTPException
from pydantic import ValidationError
from api_schemas import ReadingInteractionTargetRequest


def _reading_interaction_exception_status(error: Exception) -> int:
    """Map route-layer interaction exceptions to stable HTTP statuses."""
    if isinstance(error, FileNotFoundError):
        return 404
    if isinstance(error, ValidationError):
        return 422
    if isinstance(error, ValueError):
        message = str(error).lower()
        if "not found" in message:
            return 404
        if "stale" in message or "conflict" in message:
            return 409
        return 400
    return 500


def _raise_reading_interaction_http_exception(error: Exception) -> None:
    """Raise a public HTTP error for reading interaction routes."""
    raise HTTPException(
        status_code=_reading_interaction_exception_status(error),
        detail=str(error),
    )


def _reading_target_kwargs(
    target: ReadingInteractionTargetRequest,
) -> dict[str, str | None]:
    """Map public reading target schema into app-layer keyword args."""
    return {
        "doc_name": target.doc_name,
        "target_level": target.target_type,
        "chapter_id": target.chapter_id,
        "section_id": target.section_id,
        "task_unit_id": target.task_unit_id,
        "content_block_id": target.content_block_id,
        "source_hash": target.source_hash,
        "source_structure_version": target.source_structure_version,
    }
