"""Explicit, local-only provider admission and lazy construction.

The application owns the resolver lifetime. It does not dispatch, probe, retry,
read environment files, create embeddings, or change any SDK global settings.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from importlib.util import find_spec
from threading import Lock
from types import MappingProxyType
from typing import Callable, Protocol

from auth.configured_api_key import ConfiguredAPIKey
from config.llm_settings import LLMSettings
from llm.llm_provider import LLMProvider
from llm.openai_models import OpenAIModelName, RETIRED_OPENAI_MODELS
from llm.provider_types import LLMProviderType, ProviderConfigurationError, normalize_provider_type


class ProviderCapability(StrEnum):
    IMAGE_TRANSCRIPTION = "image_transcription"
    TEXT = "text"
    OUTPUT_BUDGET = "output_budget"
    STRUCTURED_OUTPUT = "structured_output"
    SINGLE_ATTEMPT = "single_attempt"


class ProviderBuilder(Protocol):
    def __call__(self, *, api_key: str, model: str, target_max_output_tokens: int) -> LLMProvider: ...


@dataclass(frozen=True)
class ProviderRegistration:
    builder: ProviderBuilder
    default_model: str
    supported_models: frozenset[str]
    capabilities: frozenset[ProviderCapability]
    required_modules: tuple[str, ...] = ()
    normalize_model: Callable[[str], str] | None = None
    verify_local_assets: Callable[[], int] | None = None


def _build_openai(*, api_key: str, model: str, target_max_output_tokens: int) -> LLMProvider:
    from llm.openai_llm_provider import OpenAILLMProvider
    return OpenAILLMProvider(ConfiguredAPIKey(api_key), model=model,
                             target_max_output_tokens=target_max_output_tokens)


def _build_gemini(*, api_key: str, model: str, target_max_output_tokens: int) -> LLMProvider:
    from llm.gemini_llm_provider import GeminiLLMProvider
    return GeminiLLMProvider(api_key=api_key, model=model, target_max_output_tokens=target_max_output_tokens)


def _verify_openai_assets():
    from scripts.prepare_tokenizer_assets import main
    return main(["--verify-only"])


# Deliberately registered adapters only; no scanning or ordered fallback.
PROVIDER_REGISTRY = {
    LLMProviderType.OPENAI: ProviderRegistration(
        builder=_build_openai,
        default_model=OpenAIModelName.GPT_4_1_MINI.value,
        supported_models=frozenset(model.value for model in OpenAIModelName if model not in RETIRED_OPENAI_MODELS),
        capabilities=frozenset({ProviderCapability.TEXT, ProviderCapability.OUTPUT_BUDGET,
                                ProviderCapability.STRUCTURED_OUTPUT, ProviderCapability.SINGLE_ATTEMPT}),
        required_modules=("openai", "llama_index.llms.openai"),
        normalize_model=lambda value: value.strip().lower().replace("_", "-"),
        verify_local_assets=_verify_openai_assets,
    ),
    LLMProviderType.GEMINI: ProviderRegistration(
        builder=_build_gemini, default_model="gemini-3.5-flash-lite",
        supported_models=frozenset({"gemini-3.5-flash-lite"}),
        capabilities=frozenset({ProviderCapability.IMAGE_TRANSCRIPTION, ProviderCapability.TEXT, ProviderCapability.OUTPUT_BUDGET,
                                ProviderCapability.STRUCTURED_OUTPUT, ProviderCapability.SINGLE_ATTEMPT}),
        required_modules=("google.genai",),
    ),
}

_USE_CONFIGURED = object()


class LLMProviderResolver:
    def __init__(self, settings: LLMSettings, *,
                 registry: Mapping[LLMProviderType, ProviderRegistration] | None = None,
                 model: str | None = None, target_max_output_tokens: int = 500):
        self._settings = settings
        self._registry = MappingProxyType(dict(PROVIDER_REGISTRY if registry is None else registry))
        if any(type(key) is not LLMProviderType for key in self._registry):
            raise ProviderConfigurationError("provider_registry_invalid", stage="registration")
        self._model = model
        self._output_budget = target_max_output_tokens
        self._instance: LLMProvider | None = None
        self._lock = Lock()
        self._closed = False

    @property
    def provider_type(self) -> LLMProviderType:
        """Canonical identity for future application provenance wiring."""
        return self._settings.provider_type

    def _admit(self, provider_type: object = _USE_CONFIGURED, *,
               required_capabilities: frozenset[ProviderCapability] = frozenset()):
        selected = self.provider_type if provider_type is _USE_CONFIGURED else normalize_provider_type(provider_type)
        if selected != self.provider_type:
            raise ProviderConfigurationError("provider_not_configured", stage="selection", provider=selected)
        registration = self._registry.get(selected)
        if registration is None:
            raise ProviderConfigurationError("provider_not_implemented", stage="registration", provider=selected)
        if (any(type(capability) is not ProviderCapability for capability in required_capabilities)
                or not required_capabilities <= registration.capabilities):
            raise ProviderConfigurationError("provider_capability_unavailable", stage="admission", provider=selected)
        model = registration.default_model if self._model is None else self._model
        if isinstance(model, str) and registration.normalize_model:
            model = registration.normalize_model(model)
        if not isinstance(model, str) or model not in registration.supported_models:
            raise ProviderConfigurationError("provider_model_invalid", stage="admission", provider=selected)
        if type(self._output_budget) is not int or self._output_budget <= 0:
            raise ProviderConfigurationError("provider_output_budget_invalid", stage="admission", provider=selected)
        return registration, model

    def validate_configuration(self):
        """Local admission/dependencies only; no SDK client or model requests."""
        registration, model = self._admit()
        self._check_dependencies(registration)
        return registration, model

    def _check_dependencies(self, registration):
        try:
            present = all(find_spec(module) is not None for module in registration.required_modules)
        except Exception:
            present = False
        if not present:
            raise ProviderConfigurationError("provider_dependency_unavailable", stage="dependencies", provider=self.provider_type)

    def admit_capability(self, capability: ProviderCapability) -> str:
        """Return selected model without building a client; closed lifetimes reject."""
        registration, model = self._admit(required_capabilities=frozenset({capability}))
        with self._lock:
            if self._closed:
                raise ProviderConfigurationError("provider_closed", stage="lifecycle", provider=self.provider_type)
            self._check_dependencies(registration)
        return model

    def get(self, provider_type: object = _USE_CONFIGURED, *,
            required_capabilities: frozenset[ProviderCapability] = frozenset()) -> LLMProvider:
        registration, model = self._admit(provider_type, required_capabilities=required_capabilities)
        selected = self.provider_type
        with self._lock:
            if self._closed:
                raise ProviderConfigurationError("provider_closed", stage="lifecycle", provider=selected)
            if self._instance is not None:
                return self._instance
            self._check_dependencies(registration)
            # Suppress SDK exception text, including key/prompt/provider diagnostics.
            try:
                instance = registration.builder(api_key=self._settings.api_key, model=model,
                                                target_max_output_tokens=self._output_budget)
                valid = isinstance(instance, LLMProvider) and instance.get_model_capabilities().model_name == model
                methods = {
                    ProviderCapability.IMAGE_TRANSCRIPTION: "transcribe_image",
                    ProviderCapability.TEXT: "complete_text",
                    ProviderCapability.OUTPUT_BUDGET: "complete_text_with_output_budget",
                    ProviderCapability.STRUCTURED_OUTPUT: "complete_text_with_output_budget",
                    ProviderCapability.SINGLE_ATTEMPT: "complete_text_once_with_output_budget",
                }
                valid = valid and all(callable(getattr(instance, methods[capability], None))
                                      for capability in registration.capabilities)
            except ImportError:
                raise ProviderConfigurationError("provider_dependency_unavailable", stage="construction", provider=selected) from None
            except Exception:
                raise ProviderConfigurationError("provider_initialization_failed", stage="construction", provider=selected) from None
            if not valid:
                raise ProviderConfigurationError("provider_contract_invalid", stage="construction", provider=selected)
            self._instance = instance
            return instance

    def begin_lifetime(self):
        """Explicit resource start; retain configuration, never revive a client.

        Facades held by singleton consumers keep this resolver identity. Only
        the resource owner starts another lifetime after dependent work drains;
        get() itself continues to reject while closed.
        """
        with self._lock:
            if self._closed:
                self._instance = None
                self._closed = False

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            close = getattr(self._instance, "close", None)
            if callable(close):
                close()
