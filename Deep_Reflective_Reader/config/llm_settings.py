"""Consume already-loaded environment values, never dotenv files or SDK defaults."""
from collections.abc import Mapping
from dataclasses import dataclass, field
import os

from llm.provider_types import LLMProviderType, ProviderConfigurationError, normalize_provider_type


@dataclass(frozen=True)
class LLMSettings:
    provider_type: LLMProviderType
    api_key: str = field(repr=False)

    def __post_init__(self):
        selected = normalize_provider_type(self.provider_type)
        object.__setattr__(self, "provider_type", selected)
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise ProviderConfigurationError("provider_api_key_required", stage="configuration", provider=selected)
        object.__setattr__(self, "api_key", self.api_key.strip())

    @classmethod
    def from_environment(cls, environment: Mapping[str, str] | None = None) -> "LLMSettings":
        values = os.environ if environment is None else environment
        # Resolve type first. A missing type never means OpenAI, regardless of keys.
        selected = normalize_provider_type(values.get("DEEP_READER_LLM_TYPE", ""))
        return cls(selected, values.get("DEEP_READER_LLM_API_KEY", ""))
