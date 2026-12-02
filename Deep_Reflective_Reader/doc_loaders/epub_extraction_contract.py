"""Shared EPUB extraction mode vocabulary and Gemini model validation."""

from enum import Enum


class EpubExtractionMode(str, Enum):
    NATIVE = "native"
    GEMINI_VISION = "gemini_vision"


DEFAULT_EPUB_GEMINI_MODEL = "gemini-3.5-flash-lite"

SUPPORTED_EPUB_GEMINI_MODELS: frozenset[str] = frozenset(
    {
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-4-hydrogen",
        "gemini-4-argon",
        "gemini-4-neon",
        "gemini-4-carbon",
    }
)

_DEPRECATED_GEMINI_PREFIXES: tuple[str, ...] = (
    "gemini-2.5-",
    "gemini-2.0-",
    "gemini-1.5-",
)


def resolve_epub_gemini_model(model: str | None) -> str:
    """Validate configured Gemini multimodal model and reject deprecated IDs."""
    normalized = (model or DEFAULT_EPUB_GEMINI_MODEL).strip().lower()
    if not normalized:
        return DEFAULT_EPUB_GEMINI_MODEL
    if normalized.startswith(_DEPRECATED_GEMINI_PREFIXES):
        raise ValueError(
            f"Deprecated Gemini model '{model}' is not supported; "
            f"use '{DEFAULT_EPUB_GEMINI_MODEL}' or 'gemini-4-hydrogen'."
        )
    if normalized not in SUPPORTED_EPUB_GEMINI_MODELS:
        supported = ", ".join(sorted(SUPPORTED_EPUB_GEMINI_MODELS))
        raise ValueError(
            f"Unsupported EPUB Gemini model '{model}'. Supported models: {supported}"
        )
    return normalized
