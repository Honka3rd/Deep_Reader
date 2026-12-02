"""Text adapter adapted from c6203b65's explicit-key Interactions invocation.

Image transcription is an explicitly admitted separate capability; no vendor
environment fallback, retry or continuation.
Capacity: https://aistudio.google.com/docs/models/gemini-3.5-flash-lite
"""
import base64

from google import genai
from google.genai import types
from google.genai._interactions_errors import APIConnectionError
import httpx

from llm.llm_provider import LLMProvider
from llm.llm_model_capabilities import LLMModelCapabilities, ENDPOINT_KIND_GEMINI_INTERACTIONS


class GeminiLLMProvider(LLMProvider):
    def __init__(self, *, api_key, model="gemini-3.5-flash-lite", target_max_output_tokens=500):
        if model != "gemini-3.5-flash-lite":
            raise ValueError("provider_model_invalid")
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("provider_api_key_required")
        if type(target_max_output_tokens) is not int or not 0 < target_max_output_tokens <= 65_536:
            raise ValueError("invalid_output_budget")
        self.model_name = model
        self.effective_output_budget = target_max_output_tokens
        self._closed = False
        self._client = genai.Client(api_key=api_key.strip(), vertexai=False,
            http_options=types.HttpOptions(api_version="v1beta",
                base_url="https://generativelanguage.googleapis.com", timeout=60_000,
                retry_options=types.HttpRetryOptions(attempts=1)))

    def get_model_capabilities(self):
        return LLMModelCapabilities(self.model_name, ENDPOINT_KIND_GEMINI_INTERACTIONS,
                                    None, 65_536, max_input_tokens=1_048_576)

    def get_default_output_budget(self):
        return self.effective_output_budget

    @property
    def tokenizer_identity(self):
        return None  # No remote countTokens and no borrowed OpenAI encoding.

    def complete_text(self, prompt):
        return self.complete_text_with_output_budget(prompt, self.effective_output_budget)

    def complete_text_once(self, prompt):
        return self.complete_text(prompt)

    def complete_text_once_with_output_budget(self, prompt, output_tokens):
        return self.complete_text_with_output_budget(prompt, output_tokens)

    @staticmethod
    def _check_schema(schema):
        # Explicitly reject constraints the SDK documents as ignored. Domain
        # parsers still validate generated content; this is not semantic validation.
        ignored = {"minLength", "maxLength", "minProperties", "maxProperties",
                   "uniqueItems", "contains", "minContains", "maxContains"}
        if not isinstance(schema, dict) or not schema:
            raise ValueError("provider_schema_unsupported")
        def visit(node):
            if isinstance(node, dict):
                if ignored.intersection(node):
                    raise ValueError("provider_schema_unsupported")
                for key, value in node.items():
                    if key in {"properties", "$defs", "definitions"} and isinstance(value, dict):
                        for child in value.values():
                            visit(child)
                    elif key not in {"enum", "const", "default", "examples"}:
                        visit(value)
            elif isinstance(node, list):
                for child in node:
                    visit(child)
        visit(schema)

    def complete_text_with_output_budget(self, prompt, output_tokens, *, response_schema=None):
        if self._closed:
            raise ValueError("provider_closed")
        if type(output_tokens) is not int or not 0 < output_tokens <= 65_536:
            raise ValueError("invalid_output_budget")
        options = {}
        if response_schema is not None:
            self._check_schema(response_schema)
            options["response_format"] = {"type": "text", "mime_type": "application/json", "schema": response_schema}
        return self._complete_once(prompt, output_tokens, **options)

    def transcribe_image(self, image_bytes, mime_type):
        from llm.image_transcription import IMAGE_TRANSCRIPTION_PROMPT, IMAGE_TRANSCRIPTION_OUTPUT_TOKENS
        if not isinstance(image_bytes, bytes) or not image_bytes or len(image_bytes) > 15 * 1024 * 1024:
            raise ValueError("image_transcription_input_invalid")
        if mime_type not in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
            raise ValueError("image_transcription_mime_unsupported")
        return self._complete_once([
            {"type": "text", "text": IMAGE_TRANSCRIPTION_PROMPT},
            {"type": "image", "data": base64.b64encode(image_bytes).decode("ascii"), "mime_type": mime_type},
        ], IMAGE_TRANSCRIPTION_OUTPUT_TOKENS)

    def _complete_once(self, prompt, output_tokens, **options):
        if self._closed:
            raise ValueError("provider_closed")
        try:
            response = self._client.interactions.create(model=self.model_name, input=prompt,
                generation_config={"max_output_tokens": output_tokens}, store=False,
                automatic_continuation=False, stream=False, timeout=60.0, **options)
        except Exception as error:
            status = getattr(error, "status_code", None)
            # Pinned SDK 3.6.1 wraps both httpx backends in this Interactions
            # error type; its public errors.APIError is a different hierarchy.
            if isinstance(error, (APIConnectionError, httpx.TransportError, TimeoutError, ConnectionError)) or status in {408, 429, 500, 502, 503, 504}:
                raise ConnectionError("llm_transport_unavailable") from None
            raise ValueError("llm_request_failed") from None
        if response.status != "completed" or response.errors or response.continuation_token:
            raise ValueError("llm_completion_not_completed")
        parts = []
        for step in response.steps or []:
            if step.type == "thought":
                continue
            if step.type != "model_output" or step.error:
                raise ValueError("llm_completion_invalid_output")
            for content in step.content or []:
                if content.type != "text" or not isinstance(content.text, str):
                    raise ValueError("llm_completion_invalid_output")
                parts.append(content.text)
        text = "".join(parts).strip()
        if not text:
            raise ValueError("llm_completion_empty")
        return text

    def close(self):
        if not self._closed:
            self._closed = True
            self._client.close()
