"""Optional image capability, separate from the text-only LLMProvider contract."""
from typing import Protocol

IMAGE_TRANSCRIPTION_PROMPT_VERSION = "epub-image-transcribe-v2"
IMAGE_TRANSCRIPTION_OUTPUT_TOKENS = 8192
DECORATIVE_SENTINEL = "[DECORATIVE]"
IMAGE_TRANSCRIPTION_PROMPT = (
    "Transcribe readable text and informational figure/table text from this EPUB image "
    "in reading order. Preserve the original language and paragraph breaks. Do not add "
    "commentary or invent missing text. Only if purely decorative with no readable or "
    "informational content, output exactly [DECORATIVE]."
)


class ImageTranscriber(Protocol):
    @property
    def provider_name(self) -> str: ...
    @property
    def model_name(self) -> str: ...
    def transcribe_image(self, image_bytes: bytes, mime_type: str) -> str: ...
