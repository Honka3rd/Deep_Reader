"""Production lifecycle entry/preflight; physical mutations remain explicit."""
import logging
import shutil
from pathlib import Path
from typing import Annotated
from fastapi import APIRouter,Depends,HTTPException,Request,Response
from api_document_name import DocumentName
from shared.document_name import document_name
from api_schemas import DocumentDeleteContextResponse,DocumentRenameContextResponse,DocumentLifecycleActionRequest,DocumentLifecycleActionResponse
logger=logging.getLogger(__name__)
_RAW_DOCUMENT_EXTENSIONS=(".pdf",".txt",".epub")
router=APIRouter()
def get_lifecycle_ports(request:Request):
    return request.app.state.document_lifecycle_ports()
LifecyclePorts=Annotated[object,Depends(get_lifecycle_ports)]

@router.get('/documents/lifecycle/delete-context', response_model=DocumentDeleteContextResponse)
def read_document_delete_context(doc_name: DocumentName, *, ports: LifecyclePorts):
    try:
        name = _document_lifecycle_namespace(_validate_document_lifecycle_doc_name(doc_name), ports=ports)
        return DocumentDeleteContextResponse(doc_name=name, backup_token=_backup_delete_token(name, ports=ports))
    except Exception:
        raise HTTPException(status_code=503, detail='backup_identity_unavailable') from None

@router.post('/documents/lifecycle/delete', response_model=DocumentLifecycleActionResponse)
def delete_document_lifecycle(request: DocumentLifecycleActionRequest, response: Response, *, ports: LifecyclePorts):
    """Explicitly delete source, derived files, and active structured storage data."""
    try:
        doc_name = _validate_document_lifecycle_doc_name(request.doc_name)
        if request.action != 'delete':
            response.status_code = 400
            return DocumentLifecycleActionResponse(doc_name=doc_name, action=request.action, status='rejected', reason='unsupported_action', deleted=False)
        if not request.confirm:
            response.status_code = 400
            return DocumentLifecycleActionResponse(doc_name=doc_name, action='delete', status='rejected', reason='validation_failure', deleted=False)
        if ports.activity.snapshot().get(doc_name) == 'building':
            raise ValueError('conflict')
        from app.document_file_identity import DocumentFileIdentity
        identity = DocumentFileIdentity(ports.raw_root)
        with identity.locked():
            doc_name = _document_lifecycle_namespace(doc_name, ports=ports)
            if request.expected_backup_token is not None:
                try:
                    current_token = _backup_delete_token(doc_name, ports=ports)
                except Exception:
                    raise ValueError('conflict') from None
                from hmac import compare_digest
                if not compare_digest(current_token, request.expected_backup_token):
                    raise ValueError('conflict')
            effects = _delete_document_file_backed_artifacts(doc_name, file_identity=identity, ports=ports)
            effects['structured_artifacts_affected'] = ports.repository.delete_document(doc_name)
        deleted = any(effects.values())
        if not deleted:
            response.status_code = 404
            return DocumentLifecycleActionResponse(doc_name=doc_name, action='delete', status='rejected', reason='missing_document', deleted=False)
        ports.activity.forget(doc_name)
        return DocumentLifecycleActionResponse(doc_name=doc_name, action='delete', status='accepted', source_affected=effects['source_affected'], structured_artifacts_affected=effects['structured_artifacts_affected'], derived_resources_affected=effects['derived_resources_affected'], archived=False, deleted=True)
    except ValueError as error:
        reason = str(error)
        if reason not in {'unsafe_name', 'conflict', 'validation_failure', 'storage_failure'}:
            reason = 'validation_failure'
        response.status_code = 409 if reason == 'conflict' else 400
        return DocumentLifecycleActionResponse(doc_name=(request.doc_name or 'document').strip() or 'document', action='delete', status='conflict' if reason == 'conflict' else 'rejected', reason=reason if reason != 'unsafe_name' else 'unsafe_name', deleted=False)
    except Exception:
        logger.exception('document_lifecycle_delete_failed')
        response.status_code = 500
        return DocumentLifecycleActionResponse(doc_name=request.doc_name, action='delete', status='failed', reason='storage_failure', deleted=False)

@router.get('/documents/lifecycle/rename-context', response_model=DocumentRenameContextResponse)
def read_document_rename_context(doc_name: DocumentName, *, ports: LifecyclePorts):
    from app.document_rename import DocumentRename
    try:
        name = _validate_document_lifecycle_doc_name(doc_name)
        token = DocumentRename(ports.repository, ports.raw_root, ports.derived_root).source_token(_document_lifecycle_namespace(name, ports=ports), _resolve_raw_document_delete_path(name, ports=ports))
        return DocumentRenameContextResponse(doc_name=name, source_token=token)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail='missing_document') from None
    except ValueError:
        raise HTTPException(status_code=400, detail='validation_failure') from None
    except Exception:
        logger.exception('document_rename_context_failed')
        raise HTTPException(status_code=503, detail='storage_failure') from None

@router.post('/documents/lifecycle/rename', response_model=DocumentLifecycleActionResponse)
def rename_document_lifecycle(request: DocumentLifecycleActionRequest, response: Response, *, ports: LifecyclePorts):
    """Explicitly rename a document candidate and file-backed derived artifacts."""
    from app.document_rename import RenameRecoveryRequired
    try:
        doc_name = _validate_document_lifecycle_doc_name(request.doc_name)
        if request.action != 'rename':
            response.status_code = 400
            return DocumentLifecycleActionResponse(doc_name=doc_name, action=request.action, status='rejected', reason='unsupported_action')
        if request.new_doc_name is None:
            response.status_code = 400
            return DocumentLifecycleActionResponse(doc_name=doc_name, action='rename', status='rejected', reason='validation_failure')
        activity = ports.activity.snapshot()
        if any((activity.get(name) == 'building' for name in (doc_name, request.new_doc_name))):
            raise ValueError('conflict')
        from app.document_rename import DocumentRename
        raw_source = _resolve_raw_document_delete_path(doc_name, ports=ports)
        raw_target = _resolve_raw_document_rename_target(current_raw_path=raw_source, new_doc_name=request.new_doc_name)
        effects = DocumentRename(ports.repository, ports.raw_root, ports.derived_root).rename(_document_lifecycle_namespace(doc_name, ports=ports), _document_lifecycle_namespace(request.new_doc_name, ports=ports), command_id=request.command_id, source_token=request.expected_source_token, raw_source=raw_source, raw_target=raw_target)
        ports.activity.forget(doc_name, request.new_doc_name)
        return DocumentLifecycleActionResponse(doc_name=doc_name, action='rename', status='accepted', new_doc_name=str(effects['new_doc_name']), operation_id=effects['operation_id'], source_affected=bool(effects['source_affected']), structured_artifacts_affected=bool(effects['structured_artifacts_affected']), derived_resources_affected=bool(effects['derived_resources_affected']))
    except RenameRecoveryRequired as error:
        logger.warning('document_rename_recovery_required operation_id=%s', error.operation_id)
        response.status_code = 503
        return DocumentLifecycleActionResponse(doc_name=request.doc_name, action='rename', status='failed', new_doc_name=request.new_doc_name, reason='storage_failure', recovery_required=True, operation_id=error.operation_id)
    except FileNotFoundError:
        response.status_code = 404
        return DocumentLifecycleActionResponse(doc_name=request.doc_name, action='rename', status='rejected', reason='missing_document')
    except ValueError as error:
        reason = str(error)
        if reason not in {'unsafe_name', 'unsupported_action', 'conflict', 'validation_failure', 'storage_failure'}:
            reason = 'validation_failure'
        response.status_code = 409 if reason == 'conflict' else 400
        return DocumentLifecycleActionResponse(doc_name=(request.doc_name or 'document').strip() or 'document', action='rename', status='conflict' if reason == 'conflict' else 'rejected', reason=reason)
    except Exception:
        logger.exception('document_lifecycle_rename_failed')
        response.status_code = 500
        return DocumentLifecycleActionResponse(doc_name=request.doc_name, action='rename', status='failed', reason='storage_failure')

def _validate_document_lifecycle_doc_name(doc_name: str) -> str:
    """Validate a document lifecycle target name for file-backed cleanup."""
    return document_name(doc_name)

def _resolve_raw_document_delete_path(doc_name: str, base_dir: Path | None=None, *, ports) -> Path | None:
    """Resolve a raw source path by public doc_name without falling back to content."""
    base_dir = base_dir or ports.raw_root
    if not base_dir.exists():
        return None
    normalized_doc_name = _validate_document_lifecycle_doc_name(doc_name)
    direct_candidate = base_dir / normalized_doc_name
    if direct_candidate.is_file() and direct_candidate.suffix.casefold() in _RAW_DOCUMENT_EXTENSIONS:
        return direct_candidate
    raw_paths = [path for path in sorted(base_dir.iterdir(), key=lambda candidate: candidate.name.casefold()) if path.is_file() and path.suffix.casefold() in _RAW_DOCUMENT_EXTENSIONS]
    matches = [path for path in raw_paths if path.stem == normalized_doc_name]
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError('source_ambiguous')
    return matches[0]

def _resolve_faiss_document_artifact_dir(doc_name: str, *, ports) -> Path:
    from config.faiss_storage_config import FaissStorageConfig
    return FaissStorageConfig(doc_name, base_root=ports.derived_root, identity_resolver=lambda value: _document_lifecycle_namespace(value, ports=ports)).base_dir

def _delete_document_file_backed_artifacts(doc_name: str, *, file_identity, ports) -> dict[str, bool]:
    """Delete file-backed document artifacts for an explicit lifecycle request."""
    normalized_doc_name = _validate_document_lifecycle_doc_name(doc_name)
    raw_path = _resolve_raw_document_delete_path(normalized_doc_name, ports=ports)
    derived_dir = _resolve_faiss_document_artifact_dir(normalized_doc_name, ports=ports)
    source_affected = False
    derived_affected = False
    if derived_dir.exists() and (not derived_dir.is_dir()):
        raise ValueError('storage_failure')
    if raw_path is not None or derived_dir.exists():
        file_identity.advance(_document_lifecycle_namespace(normalized_doc_name, ports=ports))
    if raw_path is not None and raw_path.exists():
        raw_path.unlink()
        source_affected = True
    if derived_dir.exists():
        shutil.rmtree(derived_dir)
        derived_affected = True
    return {'source_affected': source_affected, 'derived_resources_affected': derived_affected}

def _document_lifecycle_namespace(doc_name: str, *, ports) -> str:
    name = _validate_document_lifecycle_doc_name(doc_name)
    resolver = getattr(ports.repository, 'resolve_document_name', None)
    return resolver(name) if callable(resolver) else name

def _resolve_raw_document_rename_target(*, current_raw_path: Path | None, new_doc_name: str) -> Path | None:
    """Resolve raw-source rename target while preserving current extension by default."""
    if current_raw_path is None:
        return None
    normalized_new_name = _validate_document_lifecycle_doc_name(new_doc_name)
    new_path = Path(normalized_new_name)
    if new_path.suffix:
        if new_path.suffix.casefold() not in _RAW_DOCUMENT_EXTENSIONS:
            raise ValueError('unsupported_action')
        target_filename = new_path.name
    else:
        target_filename = f'{normalized_new_name}{current_raw_path.suffix}'
    return current_raw_path.parent / target_filename

def _backup_delete_token(doc_name, *, ports):
    reader = getattr(ports.repository, 'get_backup_delete_token', None)
    if not callable(reader):
        raise ValueError('backup_identity_unavailable')
    return reader(doc_name, raw_root=ports.raw_root, derived_root=ports.derived_root)
