"""Preparation exports; reading DTOs does not initialize preparation dependencies."""
from importlib import import_module

_EXPORTS = {
    "PreparedDocumentAssets": "prepared_document_assets",
    "PreparationMode": "preparation_mode",
    "PreparedDocumentResult": "prepared_document_result",
    "DocumentPreparationPipeline": "document_preparation_pipeline",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    globals()[name] = value
    return value
