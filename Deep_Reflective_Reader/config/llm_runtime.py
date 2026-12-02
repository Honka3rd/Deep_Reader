"""Application resource owns one lazily selected provider and its lifetime."""
from llm.llm_provider import LLMProvider
from llm.provider_types import ProviderConfigurationError
from llm.provider_registry import LLMProviderResolver, ProviderCapability as Capability


class ConfiguredLLMProvider(LLMProvider):
    def __init__(self, resolver):
        self.resolver = resolver

    @property
    def provider_name(self):
        return self.resolver.provider_type.value

    def _get(self, *capabilities):
        return self.resolver.get(required_capabilities=frozenset(capabilities))

    def single_attempt_provider(self):
        """Admit once capability before learning capacity/claim, not after it."""
        return self._get(Capability.SINGLE_ATTEMPT, Capability.OUTPUT_BUDGET)

    def get_model_capabilities(self):
        return self._get().get_model_capabilities()

    def get_default_output_budget(self):
        return self._get().get_default_output_budget()

    @property
    def effective_output_budget(self):
        # Existing summary/profile/structure admission consumes this public
        # property; a facade must not silently replace it with the model ceiling.
        return self.get_default_output_budget()

    def count_input_tokens(self, text):
        return self._get().count_input_tokens(text)

    @property
    def tokenizer_identity(self):
        return getattr(self._get(), "tokenizer_identity", None)

    def complete_text(self, prompt):
        return self._get(Capability.TEXT).complete_text(prompt)

    def complete_text_with_output_budget(self, prompt, output_tokens, *, response_schema=None):
        capabilities = [Capability.OUTPUT_BUDGET]
        if response_schema is not None:
            capabilities.append(Capability.STRUCTURED_OUTPUT)
        return self._get(*capabilities).complete_text_with_output_budget(prompt, output_tokens, response_schema=response_schema)

    def complete_text_once(self, prompt):
        return self._get(Capability.SINGLE_ATTEMPT).complete_text_once(prompt)

    def complete_text_once_with_output_budget(self, prompt, output_tokens):
        return self._get(Capability.SINGLE_ATTEMPT).complete_text_once_with_output_budget(prompt, output_tokens)


def open_llm_provider(resolver):
    resolver.begin_lifetime()
    try:
        yield ConfiguredLLMProvider(resolver)
    finally:
        resolver.close()


class ConfiguredImageTranscriber:
    """The loader borrows this capability; the LLM Resource owns/ends its client."""
    def __init__(self, provider):
        self.provider = provider

    @property
    def model_name(self):
        return self.provider.resolver.admit_capability(Capability.IMAGE_TRANSCRIPTION)

    @property
    def provider_name(self):
        self.model_name  # Local admission also fences closed lifetimes.
        return self.provider.provider_name

    def describe_availability(self):
        try:
            self.model_name
        except ProviderConfigurationError as error:
            reasons = {
                "provider_capability_unavailable": "feature_unavailable",
                "provider_dependency_unavailable": "dependency_unavailable",
                "provider_closed": "temporarily_unavailable",
            }
            return {"available": False, "reason": reasons.get(error.code, "configuration_unavailable")}
        return {"available": True, "reason": None}

    def transcribe_image(self, image_bytes, mime_type):
        return self.provider.resolver.get(required_capabilities=frozenset({Capability.IMAGE_TRANSCRIPTION})).transcribe_image(image_bytes, mime_type)
