"""Summary/shared interaction response mapping; no application initialization."""
import re
from api_schemas import (
    ArtifactAwareInteractionMetadataResponse, ReadingInteractionResponseEnvelope,
    ReadingInteractionTargetResponse,
)

_READING_INTERACTION_STATUS_HTTP_STATUS: dict[str, int] = {
    "not_generated": 200,
    "completed": 200,
    "insufficient_content": 200,
    "question_generated": 200,
    "answer_submitted": 200,
    "evaluation_failed": 200,
    "stale_target": 409,
    "validation_failed": 422,
    "generation_failed": 502,
}


def _resolve_section_task_failure_status(reason: str) -> int:
    """Convert section-task failure reason into HTTP status code."""
    normalized_reason = reason.strip() or "section task failed"
    lowered = normalized_reason.lower()

    status_match = re.search(r"status=(\d{3})", normalized_reason)
    if status_match is not None:
        status_code = int(status_match.group(1))
        if 400 <= status_code <= 599:
            return status_code

    if "not found" in lowered:
        return 404
    return 400


def _reading_interaction_http_status(status: str) -> int:
    """Map interaction envelope status to an HTTP status for public routes."""
    return _READING_INTERACTION_STATUS_HTTP_STATUS.get(status.strip().lower(), 500)


def _map_artifact_context_metadata(
    metadata: dict[str, object],
) -> ArtifactAwareInteractionMetadataResponse | None:
    """Map persisted artifact-reference metadata into public response metadata."""
    raw_reference = metadata.get("artifact_reference")
    if not isinstance(raw_reference, dict):
        return None
    return ArtifactAwareInteractionMetadataResponse(
        artifact_context_mode=str(raw_reference.get("artifact_context_mode", "none")),
        primary_source_evidence_ids=[
            str(value)
            for value in raw_reference.get("primary_source_evidence_ids", [])
        ],
        referenced_artifact_ids=[
            str(value)
            for value in raw_reference.get("referenced_artifact_ids", [])
        ],
        referenced_artifact_types=[
            str(value)
            for value in raw_reference.get("referenced_artifact_types", [])
        ],
        referenced_artifact_target_levels=[
            str(value)
            for value in raw_reference.get("referenced_artifact_target_levels", [])
        ],
        coverage_counts=dict(raw_reference.get("coverage_counts", {})),
        deduplication_hint_applied=bool(
            raw_reference.get("deduplication_hint_applied", False)
        ),
        abstraction_hint_applied=bool(
            raw_reference.get("abstraction_hint_applied", False)
        ),
        artifact_context_pruned_reason=(
            None
            if raw_reference.get("artifact_context_pruned_reason") is None
            else str(raw_reference.get("artifact_context_pruned_reason"))
        ),
    )


def _map_reading_interaction_envelope(result) -> ReadingInteractionResponseEnvelope:
    """Map app reading-interaction DTO into the shared public envelope."""
    target = result.target
    metadata = dict(result.metadata)
    return ReadingInteractionResponseEnvelope(
        target=ReadingInteractionTargetResponse(
            doc_name=target.doc_name,
            target_type=target.target_level,
            target_id=target.target_id,
            document_id=target.document_id,
            document_title=target.document_title,
            chapter_id=target.chapter_id,
            section_id=target.section_id,
            task_unit_id=target.task_unit_id,
            content_block_id=target.content_block_id,
            title=target.title,
        ),
        interaction_type=result.interaction_type,
        status=result.status,
        artifact_id=result.artifact_id,
        session_id=result.session_id,
        generated_at=metadata.get("generated_at"),
        updated_at=metadata.get("updated_at"),
        source_structure_version=metadata.get("source_structure_version"),
        source_hash=metadata.get("source_hash"),
        schema_version=(
            None
            if metadata.get("output_schema_version") is None
            else str(metadata.get("output_schema_version"))
        ),
        prompt_instruction_version=(
            None
            if metadata.get("prompt_instruction_version") is None
            else str(metadata.get("prompt_instruction_version"))
        ),
        reason=result.reason,
        artifact_context_metadata=_map_artifact_context_metadata(metadata),
    )
