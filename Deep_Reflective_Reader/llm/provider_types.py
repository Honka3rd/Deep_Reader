"""Provider identities and safe configuration errors; no SDK imports."""
from enum import StrEnum


class LLMProviderType(StrEnum):
    OPENAI = "openai"
    GEMINI = "gemini"


class ProviderConfigurationError(ValueError):
    def __init__(self, code: str, *, stage: str, provider: LLMProviderType | None = None):
        self.code = code
        self.stage = stage
        self.provider = provider
        hint = " set=DEEP_READER_LLM_TYPE" if code == "provider_type_required" else ""
        super().__init__(f"{code}: stage={stage} provider={provider.value if provider else 'unresolved'}{hint}")


def normalize_provider_type(value: object) -> LLMProviderType:
    if not isinstance(value, str):
        raise ProviderConfigurationError("provider_type_invalid", stage="configuration")
    normalized = value.strip().lower()
    if not normalized:
        raise ProviderConfigurationError("provider_type_required", stage="configuration")
    try:
        return LLMProviderType(normalized)
    except ValueError:
        raise ProviderConfigurationError("provider_type_unsupported", stage="configuration") from None
