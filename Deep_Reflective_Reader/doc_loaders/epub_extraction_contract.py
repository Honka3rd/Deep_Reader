"""Shared EPUB extraction mode vocabulary and Gemini model validation."""

from enum import Enum


class EpubExtractionMode(str, Enum):
    NATIVE = "native"
    GEMINI_VISION = "gemini_vision"
