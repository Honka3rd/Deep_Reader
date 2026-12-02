"""Production catalog projections and bounded upload transport."""
import json
import logging
import os
import shutil
import tempfile
from datetime import datetime,timezone
from pathlib import Path
from typing import Annotated
from fastapi import APIRouter,Depends,HTTPException,Query,Request,Response
from document_structure.document_artifact_repository import DocumentListItem
from shared.document_name import document_name
from logging_config import log_stage
from api_schemas import (DocumentListItemResponse,DocumentListResponse,DocumentManagementItemResponse,DocumentManagementListResponse,DocumentUploadResponse)

_RAW_DOCUMENT_EXTENSIONS=(".pdf",".txt",".epub")
logger=logging.getLogger(__name__)
router=APIRouter()
def get_library_ports(request:Request):
    return request.app.state.document_library_ports()
LibraryPorts=Annotated[object,Depends(get_library_ports)]

@router.get("/documents", response_model=DocumentListResponse)
def list_documents(
    q: str | None = Query(
        None,
        description="Optional case-insensitive substring query against document name/title.",
    ),
    limit: int = Query(
        50,
        ge=1,
        le=200,
        description="Maximum number of document candidates to return.",
    ),
    *, ports: LibraryPorts,
):
    """List lightweight document candidates for UI document search."""
    normalized_query = None if q is None or not q.strip() else q.strip()
    try:
        items = ports.repository.list_documents(
            query=normalized_query,
            limit=200,
        )
        raw_items = _list_raw_documents(
            ports=ports,
            query=normalized_query,
            limit=200,
        )
        merged_items = _merge_document_candidates(
            structured_items=items,
            raw_items=raw_items,
            limit=limit,
        )
        response_items = [
            DocumentListItemResponse(
                doc_name=item.doc_name,
                title=item.title,
                source=item.source,
            )
            for item in merged_items
        ]
        return DocumentListResponse(
            items=response_items,
            query=normalized_query,
            total=len(response_items),
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@router.get("/documents/management", response_model=DocumentManagementListResponse)
def list_document_management_items(
    q: str | None = Query(
        None,
        description="Optional case-insensitive substring query against document name/title.",
    ),
    limit: int = Query(
        50,
        ge=1,
        le=200,
        description="Maximum number of document management rows to return.",
    ),
    *, ports: LibraryPorts,
):
    """List lightweight document source/preparation status for file management UI."""
    normalized_query = None if q is None or not q.strip() else q.strip()
    try:
        structured_items = ports.repository.list_documents(
            query=normalized_query,
            limit=200,
        )
        raw_items = _list_raw_document_management_items(
            ports=ports,
            query=normalized_query,
            limit=200,
        )
        merged_items = _merge_document_management_items(
            structured_items=structured_items,
            raw_items=raw_items,
            limit=limit,
        )
        activity = ports.activity.snapshot()
        for item in merged_items:
            if item.doc_name in activity:
                item.preparation_status = activity[item.doc_name]
        return DocumentManagementListResponse(
            items=merged_items,
            query=normalized_query,
            total=len(merged_items),
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(request: Request, response: Response, ports: LibraryPorts):
    """Store a raw document source candidate without preparing or parsing it."""
    from main_upload import receive_upload
    upload = None
    try:
        with log_stage(logger, "upload_receive") as timing:
            with log_stage(logger, "upload_multipart_parse"):
                upload = await receive_upload(request, file_limit=ports.file_limit,
                                              request_limit=ports.request_limit)
            timing["file_bytes"] = upload.size
        filename, title, conflict_policy = upload.filename, upload.title, upload.conflict_policy
        normalized_filename = _normalize_upload_filename(filename)
        logger.info("upload_metadata filename=%s file_bytes=%s conflict_policy=%s",
                    json.dumps(normalized_filename, ensure_ascii=False), upload.size, conflict_policy)

        if not upload.size:
            logger.info("upload_rejected reason=missing_source")
            response.status_code = 400
            return DocumentUploadResponse(
                doc_name=Path(normalized_filename).stem,
                title=title or Path(normalized_filename).stem,
                source_filename=normalized_filename,
                source_type=_document_upload_failure_source_type(normalized_filename),
                source_size_bytes=0,
                source_status="failed",
                preparation_status="unknown",
                conflict_policy=conflict_policy,
                reason="missing_source",
            )
        ports.raw_root.mkdir(parents=True, exist_ok=True)
        destination = _resolve_upload_destination(
            normalized_filename,
            conflict_policy,
            ports.raw_root, ports=ports,
        )
        with log_stage(logger, "upload_write", filename=destination.name, file_bytes=upload.size):
            staged_path = None
            try:
                with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as staged:
                    staged_path = Path(staged.name)
                    shutil.copyfileobj(upload.stream, staged, length=64*1024)
                    staged.flush()
                    os.fsync(staged.fileno())
                from app.document_file_identity import DocumentFileIdentity, sync_directory
                identity = DocumentFileIdentity(ports.raw_root)
                with identity.locked():
                    # Recheck conflict policy inside the same lock used by rename/delete.
                    destination = _resolve_upload_destination(normalized_filename, conflict_policy,
                                                              ports.raw_root, ports=ports)
                    if conflict_policy == "replace":
                        identity.advance(destination.stem)
                        identity.advance(destination.name)
                        os.replace(staged_path, destination)
                    else:
                        # Link also refuses an out-of-band writer's destination.
                        while True:
                            try:
                                identity.advance(destination.stem)
                                identity.advance(destination.name)
                                os.link(staged_path, destination)
                                break
                            except FileExistsError:
                                if conflict_policy != "create_distinct":
                                    raise
                                destination = _resolve_upload_destination(normalized_filename, conflict_policy,
                                                                          ports.raw_root, ports=ports)
                    sync_directory(destination.parent)
            finally:
                if staged_path is not None:
                    staged_path.unlink(missing_ok=True)
        with log_stage(logger, "upload_hash", file_bytes=upload.size):
            source_hash = upload.source_hash
        response.status_code = 201
        logger.info("upload_stored doc_name=%s filename=%s file_bytes=%s preparation_started=false",
                    json.dumps(destination.stem, ensure_ascii=False),
                    json.dumps(destination.name, ensure_ascii=False), upload.size)
        return _build_document_upload_response(
            ports=ports,
            destination=destination,
            source_size_bytes=upload.size,
            source_hash=source_hash,
            source_status="uploaded",
            title=title,
            conflict_policy=conflict_policy,
        )
    except FileExistsError:
        logger.info("upload_rejected reason=duplicate_conflict")
        response.status_code = 409
        filename = filename if "filename" in locals() else "upload"
        normalized_filename = Path(filename).name
        return DocumentUploadResponse(
            doc_name=Path(normalized_filename).stem or "upload",
            title=title if "title" in locals() else None,
            source_filename=normalized_filename,
            source_type=_document_upload_failure_source_type(normalized_filename),
            source_size_bytes=upload.size if upload is not None else 0,
            source_status="failed",
            preparation_status="unknown",
            conflict_policy=conflict_policy if "conflict_policy" in locals() else "reject",
            reason="duplicate_conflict",
        )
    except ValueError as error:
        reason = str(error)
        status_code = 413 if reason == "file_too_large" else (415 if reason == "unsupported_file_type" else 400)
        response.status_code = status_code
        filename = filename if "filename" in locals() else "upload"
        normalized_filename = Path(filename).name or "upload"
        source_type = _document_upload_failure_source_type(normalized_filename)
        if reason not in {
            "unsupported_file_type",
            "file_too_large",
            "unsafe_filename",
            "missing_source",
            "validation_failure",
        }:
            reason = "validation_failure"
        logger.info("upload_rejected reason=%s", reason)
        return DocumentUploadResponse(
            doc_name=Path(normalized_filename).stem or "upload",
            title=title if "title" in locals() else None,
            source_filename=normalized_filename,
            source_type=source_type,
            source_size_bytes=upload.size if upload is not None else 0,
            source_status="failed",
            preparation_status="unknown",
            conflict_policy=conflict_policy if "conflict_policy" in locals() else "reject",
            reason=reason,
        )
    except Exception:
        logger.exception("document_upload_failed")
        response.status_code = 500
        filename = filename if "filename" in locals() else "upload"
        normalized_filename = Path(filename).name or "upload"
        return DocumentUploadResponse(
            doc_name=Path(normalized_filename).stem or "upload",
            title=title if "title" in locals() else None,
            source_filename=normalized_filename,
            source_type=_document_upload_failure_source_type(normalized_filename),
            source_size_bytes=upload.size if upload is not None else 0,
            source_status="failed",
            preparation_status="unknown",
            conflict_policy=conflict_policy if "conflict_policy" in locals() else "reject",
            reason="storage_failure",
        )
    finally:
        if upload is not None:
            upload.stream.close()


def _normalize_upload_filename(filename: str | None) -> str:
    """Validate and normalize a user-uploaded raw source filename."""
    try:
        normalized = document_name(filename)
    except ValueError as error:
        raise ValueError("unsafe_filename") from error
    suffix = Path(normalized).suffix.casefold()
    if suffix not in _RAW_DOCUMENT_EXTENSIONS:
        raise ValueError("unsupported_file_type")
    return normalized


def _resolve_upload_destination(
    filename: str,
    conflict_policy: str,
    base_dir: Path,
    *, ports,
) -> Path:
    """Resolve destination path according to the explicit upload conflict policy."""
    from config.storage_namespace_helper import StorageNamespaceHelper

    def conflict(path):
        # Metadata-only checks; uploads never load body or prepare a document.
        return StorageNamespaceHelper.destination_conflicts(
            path.name, raw_root=base_dir,
            contains_document=ports.repository.contains_document)

    destination = base_dir / filename
    if not conflict(destination):
        return destination
    if conflict_policy == "replace" and destination.is_file():
        # Replacing an existing exact source is explicit; never replace its sibling.
        return destination
    if conflict_policy != "create_distinct":
        raise FileExistsError("duplicate_conflict")
    for index in range(1, 1000):
        candidate = base_dir / f"{destination.stem} ({index}){destination.suffix}"
        if not conflict(candidate):
            return candidate
    raise FileExistsError("duplicate_conflict")


def _build_document_upload_response(
    *,
    ports,
    destination: Path,
    source_size_bytes: int,
    source_hash: str | None,
    source_status: str,
    title: str | None = None,
    conflict_policy: str | None = None,
    reason: str | None = None,
) -> DocumentUploadResponse:
    """Build a lightweight upload response without preparing the document."""
    return DocumentUploadResponse(
        doc_name=ports.namespace(destination.name),
        title=title or destination.stem,
        source_filename=destination.name,
        source_type=destination.suffix.casefold().lstrip(".") or "unknown",
        source_size_bytes=source_size_bytes,
        source_hash=source_hash,
        uploaded_at=datetime.now(timezone.utc).isoformat(),
        source_status=source_status,
        preparation_status="not_prepared" if source_status == "uploaded" else "unknown",
        conflict_policy=conflict_policy,
        reason=reason,
    )


def _document_upload_failure_source_type(filename: str) -> str:
    """Return a schema-safe source type for failed upload responses."""
    source_type = Path(filename).suffix.casefold().lstrip(".")
    if source_type in {"txt", "pdf", "epub"}:
        return source_type
    return "unknown"


def _list_raw_documents(
    query: str | None = None,
    limit: int = 200,
    base_dir: Path | None = None,
    *, ports,
) -> list[DocumentListItem]:
    """List raw document files as lightweight discovery candidates."""
    bounded_limit = max(1, min(limit, 200))
    normalized_query = (query or "").strip().casefold()
    base_dir = base_dir or ports.raw_root
    if not base_dir.exists():
        return []

    raw_paths = [
        path
        for path in sorted(base_dir.iterdir(), key=lambda candidate: candidate.name.casefold())
        if path.is_file() and path.suffix.casefold() in _RAW_DOCUMENT_EXTENSIONS
    ]
    raw_paths = [path for path in raw_paths
                 if not normalized_query or normalized_query in f"{path.name} {path.stem}".casefold()][:bounded_limit]
    names = ports.repository.resolve_document_names([path.name for path in raw_paths])

    candidates: list[DocumentListItem] = []
    for path in raw_paths:
        doc_name = names[path.name]
        title = path.stem
        searchable = f"{doc_name} {title}".casefold()
        if normalized_query and normalized_query not in searchable:
            continue
        candidates.append(
            DocumentListItem(
                doc_name=doc_name,
                title=title,
                source=f"raw{path.suffix.casefold()}",
            )
        )
        if len(candidates) >= bounded_limit:
            break
    return candidates


def _raw_document_source_type(path: Path) -> str:
    """Return schema-safe source type for supported raw document paths."""
    source_type = path.suffix.casefold().lstrip(".")
    if source_type in {"txt", "pdf", "epub"}:
        return source_type
    return "unknown"


def _list_raw_document_management_items(
    query: str | None = None,
    limit: int = 200,
    base_dir: Path | None = None,
    *, ports,
) -> list[DocumentManagementItemResponse]:
    """List raw document files for document-management status without heavy payloads."""
    bounded_limit = max(1, min(limit, 200))
    normalized_query = (query or "").strip().casefold()
    base_dir = base_dir or ports.raw_root
    if not base_dir.exists():
        return []

    raw_paths = [
        path
        for path in sorted(base_dir.iterdir(), key=lambda candidate: candidate.name.casefold())
        if path.is_file() and path.suffix.casefold() in _RAW_DOCUMENT_EXTENSIONS
    ]
    raw_paths = [path for path in raw_paths
                 if not normalized_query or normalized_query in f"{path.name} {path.stem}".casefold()][:bounded_limit]
    names = ports.repository.resolve_document_names([path.name for path in raw_paths])

    candidates: list[DocumentManagementItemResponse] = []
    for path in raw_paths:
        doc_name = names[path.name]
        title = path.stem
        searchable = f"{doc_name} {title}".casefold()
        if normalized_query and normalized_query not in searchable:
            continue
        stat = path.stat()
        modified_at = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
        candidates.append(
            DocumentManagementItemResponse(
                doc_name=doc_name,
                title=title,
                source=f"raw{path.suffix.casefold()}",
                source_filename=path.name,
                source_type=_raw_document_source_type(path),
                source_size_bytes=stat.st_size,
                source_status="available",
                preparation_status="not_prepared",
                updated_at=modified_at,
            )
        )
        if len(candidates) >= bounded_limit:
            break
    return candidates


def _structured_document_management_item(
    item: DocumentListItem,
) -> DocumentManagementItemResponse:
    """Map a structured document candidate into a lightweight management row."""
    return DocumentManagementItemResponse(
        doc_name=item.doc_name,
        title=item.title,
        source=item.source,
        source_type="unknown",
        source_status="unknown",
        preparation_status="ready",
        review_required=item.review_required,
    )


def _merge_document_management_items(
    structured_items: list[DocumentListItem],
    raw_items: list[DocumentManagementItemResponse],
    limit: int,
) -> list[DocumentManagementItemResponse]:
    """Merge structured readiness with raw source metadata by document name."""
    bounded_limit = max(1, min(limit, 200))
    merged_by_name: dict[str, DocumentManagementItemResponse] = {}

    for item in structured_items:
        merged_by_name[item.doc_name] = _structured_document_management_item(item)

    for raw_item in raw_items:
        existing = merged_by_name.get(raw_item.doc_name)
        if existing is None:
            merged_by_name[raw_item.doc_name] = raw_item
            continue

        existing_sources = {
            source.strip()
            for source in existing.source.split("+")
            if source.strip()
        }
        existing_sources.add(raw_item.source)
        merged_by_name[raw_item.doc_name] = DocumentManagementItemResponse(
            doc_name=existing.doc_name,
            title=existing.title or raw_item.title,
            source="+".join(sorted(existing_sources)),
            source_filename=raw_item.source_filename,
            source_type=raw_item.source_type,
            source_size_bytes=raw_item.source_size_bytes,
            source_status=raw_item.source_status,
            preparation_status=existing.preparation_status,
            review_required=existing.review_required,
            uploaded_at=raw_item.uploaded_at,
            updated_at=raw_item.updated_at,
            last_error=existing.last_error or raw_item.last_error,
        )

    return sorted(
        merged_by_name.values(),
        key=lambda item: item.doc_name.casefold(),
    )[:bounded_limit]


def _merge_document_candidates(
    structured_items: list[DocumentListItem],
    raw_items: list[DocumentListItem],
    limit: int,
) -> list[DocumentListItem]:
    """Merge structured and raw candidates without duplicating the same doc_name."""
    bounded_limit = max(1, min(limit, 200))
    merged_by_name: dict[str, DocumentListItem] = {}

    for item in structured_items:
        merged_by_name[item.doc_name] = item

    for item in raw_items:
        existing = merged_by_name.get(item.doc_name)
        if existing is None:
            merged_by_name[item.doc_name] = item
            continue
        existing_sources = {
            source.strip()
            for source in existing.source.split("+")
            if source.strip()
        }
        existing_sources.add(item.source)
        merged_by_name[item.doc_name] = DocumentListItem(
            doc_name=existing.doc_name,
            title=existing.title or item.title,
            source="+".join(sorted(existing_sources)),
        )

    return sorted(
        merged_by_name.values(),
        key=lambda item: item.doc_name.casefold(),
    )[:bounded_limit]
