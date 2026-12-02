"""Unit 1: local configuration/admission, fake registrations, mocked SDK only.

Fake Gemini proves selection, not a Gemini adapter or application/embedding wiring.
"""
import builtins
from dataclasses import FrozenInstanceError, replace
import json
import sys
import traceback
from unittest.mock import Mock

import pytest

_IMPORT_BASELINE = set(sys.modules)

from config.llm_settings import LLMSettings
from llm.llm_model_capabilities import LLMModelCapabilities
from llm.llm_provider import LLMProvider
from llm.provider_registry import (
    LLMProviderResolver, PROVIDER_REGISTRY, ProviderCapability as Capability,
    ProviderRegistration,
)
from llm.provider_types import LLMProviderType as Type, ProviderConfigurationError


_LIGHTWEIGHT_IMPORTS = set(sys.modules) - _IMPORT_BASELINE

SECRET = "synthetic-secret-never-real"


class MemoryProvider(LLMProvider):
    def __init__(self, model):
        self.model = model
        self.calls = []

    def get_model_capabilities(self):
        return LLMModelCapabilities(self.model, "responses", 4096, 512)

    def complete_text(self, prompt):
        self.calls.append(prompt)
        raise TimeoutError("fixed transport failure")


@pytest.fixture
def registrations():
    builders = {kind: Mock(side_effect=lambda **kw: MemoryProvider(kw["model"])) for kind in Type}
    registry = {kind: ProviderRegistration(builders[kind], model, frozenset({model}),
                                         frozenset({Capability.TEXT}))
                for kind, model in [(Type.OPENAI, "fixed-openai"), (Type.GEMINI, "fixed-gemini")]}
    return registry, builders


def assert_error(code, action):
    with pytest.raises(ProviderConfigurationError) as caught:
        action()
    assert caught.value.code == code
    assert SECRET not in "".join(traceback.format_exception(caught.value))
    return caught.value


def test_configuration_and_package_imports_do_not_load_sdk(monkeypatch):
    # Run in this focused file before the actual SDK test; no module unloading or
    # fake sys.modules. Future combined selections only claim case-local evidence.
    assert not any(name.startswith(("openai", "llama_index", "google", "embeddings"))
                   for name in _LIGHTWEIGHT_IMPORTS)
    before = set(sys.modules)
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"openai", "llama_index", "google", "embeddings"}:
            pytest.fail(f"unexpected import: {name}")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    import llm
    from config.app_DI_config import AppDIConfig
    from llm.openai_models import OpenAIModelName
    assert AppDIConfig().llm_model is None  # Registration now owns the default model.
    assert OpenAIModelName.GPT_4_1_MINI.value == "gpt-4.1-mini"
    assert llm.OpenAIModelName is OpenAIModelName
    assert not any(name.startswith(("openai", "llama_index", "google", "embeddings"))
                   for name in set(sys.modules) - before)


@pytest.mark.parametrize("kind,spelling", [(Type.OPENAI, " OpenAI "), (Type.GEMINI, " GEMINI ")])
def test_two_fields_aliases_snapshot_and_only_selected_builder(registrations, monkeypatch, kind, spelling):
    registry, builders = registrations
    env = {"DEEP_READER_LLM_TYPE": spelling, "DEEP_READER_LLM_API_KEY": f" \t{SECRET}\n"}
    settings = LLMSettings.from_environment(env)
    resolver = LLMProviderResolver(settings, registry=registry)
    assert settings.provider_type is kind and settings.api_key == SECRET
    assert SECRET not in repr(settings)
    env.update(DEEP_READER_LLM_TYPE="other", DEEP_READER_LLM_API_KEY="different")
    with pytest.raises(FrozenInstanceError):
        settings.api_key = "different"
    # Selected fake has no external dependencies; neither SDK nor embeddings may load.
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.startswith(("openai", "llama_index", "google", "embeddings")):
            pytest.fail(f"unexpected dependency {name}")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    first = resolver.get()
    for request in (kind, kind.value, spelling, kind.value.upper()):
        assert resolver.get(request) is first
    expected_model = "fixed-openai" if kind is Type.OPENAI else "fixed-gemini"
    builders[kind].assert_called_once_with(api_key=SECRET, model=expected_model, target_max_output_tokens=500)
    other = Type.GEMINI if kind is Type.OPENAI else Type.OPENAI
    builders[other].assert_not_called()
    assert resolver.provider_type is kind
    assert first.calls == []
    assert env["DEEP_READER_LLM_API_KEY"] == "different"  # resolver never exports keys


@pytest.mark.parametrize("type_value,key,code", [
    (None, SECRET, "provider_type_required"), (" \t", SECRET, "provider_type_required"),
    ("grok", SECRET, "provider_type_unsupported"), (True, SECRET, "provider_type_invalid"),
    ("gemini", None, "provider_api_key_required"), ("openai", "", "provider_api_key_required"),
    ("gemini", " \t\n", "provider_api_key_required"), ("gemini", 123, "provider_api_key_required"),
])
def test_invalid_settings_do_not_default_or_use_sdk_environment(type_value, key, code, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-legacy-key")
    env = {"DEEP_READER_LLM_API_KEY": key}
    if type_value is not None:
        env["DEEP_READER_LLM_TYPE"] = type_value
    assert_error(code, lambda: LLMSettings.from_environment(env))


def test_environment_entry_uses_only_two_fields_and_freezes_snapshot(monkeypatch):
    monkeypatch.setenv("DEEP_READER_LLM_TYPE", " Gemini ")
    monkeypatch.setenv("DEEP_READER_LLM_API_KEY", f" {SECRET} ")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-unrelated-openai")
    settings = LLMSettings.from_environment()
    monkeypatch.setenv("DEEP_READER_LLM_TYPE", "OpenAI")
    monkeypatch.setenv("DEEP_READER_LLM_API_KEY", "replacement-synthetic")
    assert settings.provider_type is Type.GEMINI and settings.api_key == SECRET
    assert LLMSettings.from_environment().provider_type is Type.OPENAI
    monkeypatch.delenv("DEEP_READER_LLM_API_KEY")
    assert_error("provider_api_key_required", LLMSettings.from_environment)


@pytest.mark.parametrize("selection,code", [
    ("openai", "provider_not_configured"), (Type.OPENAI, "provider_not_configured"),
    (" ", "provider_type_required"), ("qwen", "provider_type_unsupported"),
    (True, "provider_type_invalid"), ([], "provider_type_invalid"), (None, "provider_type_invalid"),
])
def test_explicit_invalid_or_unconfigured_selection_precedes_dependencies(registrations, monkeypatch, selection, code):
    registry, builders = registrations
    resolver = LLMProviderResolver(LLMSettings(Type.GEMINI, SECRET), registry=registry)
    dependency = Mock(side_effect=AssertionError("dependency lookup before selection"))
    monkeypatch.setattr("llm.provider_registry.find_spec", dependency)
    assert_error(code, lambda: resolver.get(selection))
    dependency.assert_not_called()
    for builder in builders.values():
        builder.assert_not_called()


def test_absent_registration_is_explicitly_unimplemented(monkeypatch):
    dependency = Mock(side_effect=AssertionError("not reached"))
    monkeypatch.setattr("llm.provider_registry.find_spec", dependency)
    assert set(PROVIDER_REGISTRY) == {Type.OPENAI, Type.GEMINI}
    assert_error("provider_not_implemented", lambda: LLMProviderResolver(LLMSettings(Type.GEMINI, SECRET),
        registry={Type.OPENAI: PROVIDER_REGISTRY[Type.OPENAI]}).get())
    dependency.assert_not_called()


def test_dependency_import_error_is_redacted_before_builder(registrations, monkeypatch):
    registry, builders = registrations
    registry[Type.GEMINI] = replace(registry[Type.GEMINI], required_modules=("fixed_sdk",))
    dependency = Mock(side_effect=RuntimeError(SECRET))
    monkeypatch.setattr("llm.provider_registry.find_spec", dependency)
    assert_error("provider_dependency_unavailable", lambda: LLMProviderResolver(
        LLMSettings(Type.GEMINI, SECRET), registry=registry).get())
    dependency.assert_called_once_with("fixed_sdk")
    for builder in builders.values():
        builder.assert_not_called()


@pytest.mark.parametrize("fault,code", [
    ("dependency", "provider_dependency_unavailable"),
    ("capability", "provider_capability_unavailable"),
    ("model", "provider_model_invalid"),
    ("budget", "provider_output_budget_invalid"),
])
def test_local_admission_prevents_builder(registrations, monkeypatch, fault, code):
    registry, builders = registrations
    registry[Type.GEMINI] = replace(registry[Type.GEMINI], required_modules=("fixed_sdk",))
    dependency = Mock(return_value=None)
    monkeypatch.setattr("llm.provider_registry.find_spec", dependency)
    resolver = LLMProviderResolver(LLMSettings(Type.GEMINI, SECRET), registry=registry,
        model="gpt-4.1-mini" if fault == "model" else None,
        target_max_output_tokens=True if fault == "budget" else 500)
    required = frozenset({Capability.STRUCTURED_OUTPUT}) if fault == "capability" else frozenset()
    assert_error(code, lambda: resolver.get(required_capabilities=required))
    assert dependency.call_count == (1 if fault == "dependency" else 0)
    for builder in builders.values():
        builder.assert_not_called()


@pytest.mark.parametrize("fault,code", [
    ("import", "provider_dependency_unavailable"), ("sdk", "provider_initialization_failed"),
    ("wrong_model", "provider_contract_invalid"), ("missing_method", "provider_contract_invalid"),
])
def test_builder_failure_is_safe_and_does_not_fall_back(registrations, fault, code, capsys):
    registry, builders = registrations
    if fault in {"import", "sdk"}:
        builders[Type.GEMINI].side_effect = (ImportError if fault == "import" else RuntimeError)(SECRET)
    elif fault == "wrong_model":
        builders[Type.GEMINI].side_effect = lambda **kw: MemoryProvider("wrong-model")
    else:
        registry[Type.GEMINI] = replace(registry[Type.GEMINI], capabilities=frozenset({Capability.SINGLE_ATTEMPT}))
    assert_error(code, lambda: LLMProviderResolver(LLMSettings(Type.GEMINI, SECRET), registry=registry).get())
    assert builders[Type.GEMINI].call_count == 1
    builders[Type.OPENAI].assert_not_called()
    assert SECRET not in str(capsys.readouterr())


def test_cached_requirements_and_dispatch_failure_do_not_select_another_provider(registrations):
    registry, builders = registrations
    resolver = LLMProviderResolver(LLMSettings(Type.GEMINI, SECRET), registry=registry)
    instance = resolver.get()
    registry.clear()  # resolver's registration snapshot remains stable
    assert_error("provider_capability_unavailable", lambda: resolver.get(required_capabilities=frozenset({Capability.SINGLE_ATTEMPT})))
    with pytest.raises(TimeoutError, match="fixed transport failure"):
        instance.complete_text("fixed prompt")
    assert instance.calls == ["fixed prompt"]
    assert resolver.get() is instance
    assert builders[Type.GEMINI].call_count == 1
    builders[Type.OPENAI].assert_not_called()


@pytest.mark.parametrize("model", ["gpt-4.1-mini", "gpt-4o-mini"])
def test_real_openai_key_budget_and_single_attempt_failure(monkeypatch, capsys, model):
    import httpx
    from openai import OpenAI, APITimeoutError
    import llm.openai_llm_provider as adapter
    from llm.openai_models import OpenAIModelName
    from llm import OpenAILLMProvider
    assert adapter.OpenAIModelName is OpenAIModelName
    assert OpenAILLMProvider is adapter.OpenAILLMProvider
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-wrong-legacy-key")
    resolver = LLMProviderResolver(LLMSettings(Type.OPENAI, SECRET), model=model)
    # Preserve the original complete text contract; image transcription is a
    # separately admitted Gemini capability, never an OpenAI fallback.
    assert_error("provider_capability_unavailable", lambda: resolver.get(
        required_capabilities=frozenset({Capability.IMAGE_TRANSCRIPTION})))
    provider = resolver.get(required_capabilities=frozenset({Capability.TEXT,
        Capability.OUTPUT_BUDGET, Capability.STRUCTURED_OUTPUT, Capability.SINGLE_ATTEMPT}))
    assert provider.llm.api_key == SECRET
    assert provider.get_model_capabilities().model_name == model
    ordinary_retries = provider.llm.max_retries
    requests, clients = [], []
    def transport(request):
        assert request.headers["authorization"] == f"Bearer {SECRET}"
        requests.append(json.loads(request.content))
        raise httpx.ReadTimeout("private-diagnostic", request=request)
    def client(**kwargs):
        assert kwargs["api_key"] == SECRET and kwargs["max_retries"] == 0
        result = OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(transport)))
        clients.append(result)
        return result
    monkeypatch.setattr(adapter, "OpenAIClient", client)
    with pytest.raises(APITimeoutError):
        provider.complete_text_once("fixed source")
    assert len(requests) == 1 and requests[0]["model"] == model
    budget_key = "max_output_tokens" if model == "gpt-4.1-mini" else "max_completion_tokens"
    assert requests[0][budget_key] == provider.get_default_output_budget()
    assert len(clients) == 1 and clients[0].is_closed()
    assert resolver.get() is provider and provider.llm.max_retries == ordinary_retries
    assert SECRET not in str(capsys.readouterr())


def test_model_retirement_and_default_are_same_adapter_policy():
    from llm.openai_models import OpenAIModelName
    from llm.openai_llm_provider import OpenAILLMProvider
    registration = PROVIDER_REGISTRY[Type.OPENAI]
    assert registration.default_model == "gpt-4.1-mini"
    assert registration.supported_models == frozenset(model.value for model in OpenAIModelName
                                                      if model not in OpenAILLMProvider.RETIRED_MODELS)
    assert_error("provider_model_invalid", lambda: LLMProviderResolver(
        LLMSettings(Type.OPENAI, SECRET), model="gpt-4.1-nano").get())
