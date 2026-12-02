"""Provider-neutral EPUB strategies; legacy input never selects a provider."""
from enum import Enum


class EpubExtractionMode(str, Enum):
    NATIVE = "native"
    IMAGE_TRANSCRIPTION = "image_transcription"
    # Python caller compatibility; serialized output is always canonical.
    GEMINI_VISION = "image_transcription"

    @classmethod
    def _missing_(cls, value):
        if value == "gemini_vision":
            return cls.IMAGE_TRANSCRIPTION
        return None
