"""Production reading projections and explicit mutations, with injectable dependencies."""
import logging
from typing import Annotated
from fastapi import APIRouter,Depends,HTTPException,Query,Request
from pydantic import ValidationError
from api_document_name import DocumentName
from app.task_layout_readiness import TaskLayoutNotReadyError
from logging_config import log_stage
from api_schemas import (ARTIFACT_TARGET_METADATA_GLOSSARY_KEYS,AnchorEvidenceResponse,ArtifactAvailabilityResponse,ArtifactTargetRefResponse,BatchTaskUnitContentRequest,BatchTaskUnitContentResponse,DocumentTaskLayoutChapterResponse,DocumentTaskLayoutResponse,EnhancedParseRecommendationResponse,GetDocumentTaskLayoutRequest,GetTaskUnitContentRequest,ParseProvenanceResponse,ProfileStructureDiagnosticsResponse,ReadingContentMutationRequest,ReadingContentRefreshResponse,ReadingContentResponse,SectionTaskLayoutResponse,TaskUnitContentBlockResponse,TaskUnitContentResponse,TaskUnitMetadataResponse)

logger=logging.getLogger(__name__)
router=APIRouter()
def get_reading_coordinator(request:Request):
    return request.app.state.reading_coordinator
def get_reading_service(request:Request):
    return request.app.state.reading_content_factory()
Coordinator=Annotated[object,Depends(get_reading_coordinator)]
ContentService=Annotated[object,Depends(get_reading_service)]

def _reading_content_error(error):
    from document_structure.reading_content import ReadingContentConflict
    if isinstance(error,FileNotFoundError):
        return HTTPException(status_code=404,detail="document_or_region_missing")
    if isinstance(error,(ReadingContentConflict,ValueError)):
        return HTTPException(status_code=409,detail=str(error))
    logger.exception("reading_content_operation_failed")
    return HTTPException(status_code=503,detail="reading_content_unavailable")


@router.get("/documents/{doc_name}/reading-content", response_model=ReadingContentResponse | ReadingContentRefreshResponse, response_model_exclude_none=True)
def read_reading_content(doc_name: DocumentName, include_blocks: bool = False, block_id: str | None = None,
                         include_cleanup_audit: bool = False, cleanup_offset: int = Query(0, ge=0, le=1000),
                         region_id: str | None = Query(None, max_length=100), block_offset: int = Query(0, ge=0),
                         refresh_mutation_id: str | None = Query(None, min_length=1, max_length=100),
                         expected_revision: int | None = Query(None, ge=0),
                         source_token: str | None = Query(None, pattern=r"^[0-9a-f]{64}$"), *, service: ContentService):
    try:
        if refresh_mutation_id is not None:
            if (expected_revision is None or source_token is None or include_blocks or block_id is not None
                    or include_cleanup_audit or cleanup_offset or region_id is not None):
                raise ValueError("invalid_reading_refresh_query")
            return service.read_refresh(doc_name, mutation_id=refresh_mutation_id,
                expected_revision=expected_revision, source_token=source_token, block_offset=block_offset)
        if expected_revision is not None or source_token is not None:
            raise ValueError("invalid_reading_refresh_query")
        result = service.read(doc_name, include_cleanup_audit=include_cleanup_audit,
                                                 cleanup_offset=cleanup_offset, region_id=region_id, block_offset=block_offset)
        if block_id is not None:
            result["blocks"] = [b for b in result["blocks"] if b["block_id"]==block_id]
        elif not include_blocks and region_id is None:
            result["blocks"] = []
        elif region_id is None:
            result["block_page"] = {"total": len(result["blocks"]), "offset": block_offset, "limit": 20}
            result["blocks"] = result["blocks"][block_offset:block_offset + 20]
        return result
    except Exception as error:
        raise _reading_content_error(error) from error


@router.post("/documents/{doc_name}/reading-content", response_model=ReadingContentResponse, response_model_exclude_none=True)
def mutate_reading_content(doc_name: DocumentName, request: ReadingContentMutationRequest, service: ContentService):
    try:
        result = service.mutate(doc_name,**request.model_dump())
        result["blocks"] = [b for b in result["blocks"] if b["block_id"]==request.block_id]
        return result
    except Exception as error:
        raise _reading_content_error(error) from error


def _filter_artifact_target_metadata(metadata: object) -> dict[str, object] | None:
    """Filter artifact-target metadata to approved glossary keys only."""
    if metadata is None:
        return None
    if not isinstance(metadata, dict):
        raise ValueError("artifact target metadata must be a dictionary when provided")
    return {
        str(key): value
        for key, value in metadata.items()
        if str(key) in ARTIFACT_TARGET_METADATA_GLOSSARY_KEYS
    }


def _map_artifact_target_ref_response(target_ref: object) -> ArtifactTargetRefResponse:
    """Map shared artifact target reference into stable API response schema."""
    target_level_raw = getattr(target_ref, "target_level", None)
    target_level = (
        target_level_raw.value
        if hasattr(target_level_raw, "value")
        else str(target_level_raw)
    )
    return ArtifactTargetRefResponse(
        target_level=target_level,
        document_id=getattr(target_ref, "document_id", None),
        chapter_id=getattr(target_ref, "chapter_id", None),
        section_id=getattr(target_ref, "section_id", None),
        task_unit_id=getattr(target_ref, "task_unit_id", None),
        content_block_id=getattr(target_ref, "content_block_id", None),
        metadata=_filter_artifact_target_metadata(getattr(target_ref, "metadata", None)),
    )


def _map_task_unit_content_response(
    payload: object,
    *,
    include_raw_content: bool,
) -> TaskUnitContentResponse:
    """Map coordinator task-unit content DTO into public API response schema."""
    return TaskUnitContentResponse(
        document_id=payload.document_id,
        document_title=payload.document_title,
        task_unit_id=payload.task_unit_id,
        title=payload.title,
        container_title=payload.container_title,
        content=payload.content if include_raw_content else None,
        content_blocks=[
            TaskUnitContentBlockResponse(
                block_id=content_block.block_id,
                content=content_block.content,
                block_type=content_block.block_type,
                artifact_ids=(
                    None
                    if content_block.artifact_ids is None
                    else list(content_block.artifact_ids)
                ),
                artifact_target_refs=(
                    None
                    if content_block.artifact_target_refs is None
                    else [
                        _map_artifact_target_ref_response(target_ref)
                        for target_ref in content_block.artifact_target_refs
                    ]
                ),
                interaction_availability=(
                    None
                    if getattr(content_block, "interaction_availability", None) is None
                    else dict(content_block.interaction_availability)
                ),
                metadata=(
                    None
                    if content_block.metadata is None
                    else dict(content_block.metadata)
                ),
            )
            for content_block in payload.content_blocks
        ],
        source_section_ids=list(payload.source_section_ids),
        parent_section_id=payload.parent_section_id,
        section_id=payload.section_id,
        section_title=payload.section_title,
        chapter_id=payload.chapter_id,
        chapter_title=payload.chapter_title,
        is_fallback_generated=payload.is_fallback_generated,
    )


def _resolve_task_unit_content_failure_status(reason: str) -> int:
    """Convert task-unit content lookup failures into HTTP status code."""
    normalized_reason = reason.strip() or "task unit content lookup failed"
    lowered = normalized_reason.lower()
    if "not found" in lowered:
        return 404
    return 400


@router.post("/documents/task-layout", response_model=DocumentTaskLayoutResponse,
          responses={409: {"description": "Task layout requires explicit preparation; detail contains recovery guidance."}})
def get_document_task_layout(request: GetDocumentTaskLayoutRequest, coordinator: Coordinator):
    """Read current effective document-task layout snapshot."""
    try:
        with log_stage(logger, "task_layout_projection", doc_name=request.doc_name,
                       refresh_task_units=request.refresh_task_units,
                       split_mode=request.task_unit_split_mode):
            layout = coordinator.get_document_task_layout(
                doc_name=request.doc_name,
                refresh_task_units=request.refresh_task_units,
                task_unit_split_mode=request.task_unit_split_mode,
                semantic_top_k_candidates=request.semantic_top_k_candidates,
                include_anchor_page_evidence=request.include_anchor_page_evidence,
            )
        def _artifact_response(
            artifact,
        ) -> ArtifactAvailabilityResponse | None:
            if artifact is None:
                return None
            return ArtifactAvailabilityResponse(
                has_summary=artifact.has_summary,
                has_quiz=artifact.has_quiz,
                summary_cache_valid=artifact.summary_cache_valid,
                quiz_cache_valid=artifact.quiz_cache_valid,
                summary_invalid_reason=artifact.summary_invalid_reason,
                quiz_invalid_reason=artifact.quiz_invalid_reason,
                summary_generated_at=artifact.summary_generated_at,
                quiz_generated_at=artifact.quiz_generated_at,
            )

        def _task_unit_response(task_unit) -> TaskUnitMetadataResponse:
            return TaskUnitMetadataResponse(
                unit_id=task_unit.unit_id,
                title=task_unit.title,
                container_title=task_unit.container_title,
                source_section_ids=list(task_unit.source_section_ids),
                is_fallback_generated=task_unit.is_fallback_generated,
                artifacts=_artifact_response(task_unit.artifacts),
            )

        def _anchor_evidence_response(anchor_evidence) -> AnchorEvidenceResponse | None:
            if anchor_evidence is None:
                return None
            return AnchorEvidenceResponse(
                anchor_type=anchor_evidence.anchor_type,
                status=anchor_evidence.status,
                reason=anchor_evidence.reason,
                char_start=anchor_evidence.char_start,
                char_end=anchor_evidence.char_end,
                page_start_index=anchor_evidence.page_start_index,
                page_end_index=anchor_evidence.page_end_index,
                page_start_label=anchor_evidence.page_start_label,
                page_end_label=anchor_evidence.page_end_label,
            )

        def _section_response(section) -> SectionTaskLayoutResponse:
            return SectionTaskLayoutResponse(
                section_id=section.section_id,
                title=section.title,
                container_title=section.container_title,
                section_role=section.section_role,
                parent_chapter_id=section.parent_chapter_id,
                section_kind=section.section_kind,
                is_implicit_section=section.is_implicit_section,
                title_origin=section.title_origin,
                task_mode=section.task_mode.value,
                task_units=[
                    _task_unit_response(task_unit)
                    for task_unit in section.task_units
                ],
                artifacts=_artifact_response(section.artifacts),
                anchor_evidence=_anchor_evidence_response(section.anchor_evidence),
            )

        chapters = [
            DocumentTaskLayoutChapterResponse(
                chapter_id=chapter.chapter_id,
                title=chapter.title,
                level=chapter.level,
                chapter_role=chapter.chapter_role,
                sections=[_section_response(section) for section in chapter.sections],
                artifacts=_artifact_response(chapter.artifacts),
                anchor_evidence=_anchor_evidence_response(chapter.anchor_evidence),
                metadata=dict(chapter.metadata),
            )
            for chapter in layout.chapters
        ]
        recommendation = None
        if layout.enhanced_parse_recommendation is not None:
            recommendation = EnhancedParseRecommendationResponse(
                should_recommend=layout.enhanced_parse_recommendation.should_recommend,
                score=layout.enhanced_parse_recommendation.score,
                reasons=list(layout.enhanced_parse_recommendation.reasons),
                metrics=dict(layout.enhanced_parse_recommendation.metrics),
            )

        return DocumentTaskLayoutResponse(
            document_id=layout.document_id,
            title=layout.title,
            language=layout.language,
            chapters=chapters,
            enhanced_parse_recommendation=recommendation,
            profile_diagnostics=(
                None
                if layout.profile_diagnostics is None
                else ProfileStructureDiagnosticsResponse(
                    parser_metadata_shape=layout.profile_diagnostics.parser_metadata_shape,
                    post_actual_structure_shape=layout.profile_diagnostics.post_actual_structure_shape,
                    title_uniqueness_risk=layout.profile_diagnostics.title_uniqueness_risk,
                    title_target_requires_id=layout.profile_diagnostics.title_target_requires_id,
                    task_unit_stats_available=layout.profile_diagnostics.task_unit_stats_available,
                    task_unit_section_coverage=layout.profile_diagnostics.task_unit_section_coverage,
                    parser_post_shape_mismatch=layout.profile_diagnostics.parser_post_shape_mismatch,
                    enhanced_parse_hint=layout.profile_diagnostics.enhanced_parse_hint,
                    warnings=list(layout.profile_diagnostics.warnings),
                )
            ),
            parse_provenance=(
                None
                if layout.parse_provenance is None
                else ParseProvenanceResponse(
                    requested_parser_mode=layout.parse_provenance.requested_parser_mode,
                    effective_parser_mode=layout.parse_provenance.effective_parser_mode,
                    fallback_used=layout.parse_provenance.fallback_used,
                    fallback_reason=layout.parse_provenance.fallback_reason,
                    source=layout.parse_provenance.source,
                    toc_hint=layout.parse_provenance.toc_hint,
                    toc_observation=layout.parse_provenance.toc_observation,
                    enhancement_intent=layout.parse_provenance.enhancement_intent,
                    implicit_single_body=layout.parse_provenance.implicit_single_body,
                    declaration_unconfirmed=layout.parse_provenance.declaration_unconfirmed,
                )
            ),
        )
    except TaskLayoutNotReadyError as error:
        raise HTTPException(status_code=409, detail=str(error))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@router.get(
    "/documents/{doc_name}/task-units/{task_unit_id}/content",
    response_model=TaskUnitContentResponse,
)
def get_task_unit_content(
    doc_name: DocumentName,
    task_unit_id: str,
    segmented: bool = Query(
        False,
        description=(
            "When true, return explicit opt-in deterministic segmented content blocks. "
            "When false, preserve compatibility-safe default content-block behavior."
        ),
    ),
    include_raw_content: bool = Query(
        False,
        description=(
            "When true, include legacy raw task-unit content string for compatibility/debug. "
            "When false, return content-block-first payload without raw content duplication."
        ),
    ),
    *, coordinator: Coordinator,
):
    """Read one task-unit render content payload on demand by task_unit_id."""
    try:
        request = GetTaskUnitContentRequest(
            doc_name=doc_name,
            task_unit_id=task_unit_id,
            segmented=segmented,
            include_raw_content=include_raw_content,
        )
        payload = coordinator.get_task_unit_content(
            doc_name=request.doc_name,
            task_unit_id=request.task_unit_id,
            segmented=request.segmented,
        )
        return _map_task_unit_content_response(
            payload,
            include_raw_content=request.include_raw_content,
        )
    except (ValueError, ValidationError) as error:
        raise HTTPException(
            status_code=_resolve_task_unit_content_failure_status(str(error)),
            detail=str(error),
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@router.post(
    "/documents/{doc_name}/task-units/content",
    response_model=BatchTaskUnitContentResponse,
)
def get_batch_task_unit_content(
    doc_name: DocumentName,
    request: BatchTaskUnitContentRequest,
    *, coordinator: Coordinator,
):
    """Read ordered task-unit render content payloads with one request."""
    try:
        payloads = coordinator.get_task_unit_contents(
            doc_name=doc_name,
            task_unit_ids=request.task_unit_ids,
            segmented=request.segmented,
        )
        document_id = payloads[0].document_id if payloads else ""
        document_title = payloads[0].document_title if payloads else ""
        return BatchTaskUnitContentResponse(
            document_id=document_id,
            document_title=document_title,
            contents=[
                _map_task_unit_content_response(
                    payload,
                    include_raw_content=request.include_raw_content,
                )
                for payload in payloads
            ],
        )
    except (ValueError, ValidationError) as error:
        raise HTTPException(
            status_code=_resolve_task_unit_content_failure_status(str(error)),
            detail=str(error),
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@router.get("/documents/{doc_name}/source-review/{region_id}/image")
def preview_reading_source(doc_name: DocumentName, region_id: str, *, service: ContentService):
    from fastapi.responses import Response
    try:
        return Response(service.preview(doc_name,region_id),media_type="image/png",
                        headers={"Cache-Control":"no-store"})
    except Exception as error:
        raise _reading_content_error(error) from error
