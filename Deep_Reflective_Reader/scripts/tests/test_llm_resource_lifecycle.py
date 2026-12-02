"""R1: real container/lifetime logic, memory provider only; no worker or SDK."""
from dataclasses import replace
import socket
from unittest.mock import Mock

import pytest
from dependency_injector import providers
from config.app_DI_config import AppDIConfig
from config.container import ApplicationLookupContainer
from llm.llm_provider import LLMProvider
from llm.llm_model_capabilities import LLMModelCapabilities
from llm.provider_registry import PROVIDER_REGISTRY
from llm.provider_types import LLMProviderType, ProviderConfigurationError


class MemoryAdapter(LLMProvider):
    def __init__(self, model, events):
        self.model = model
        self.events = events
        self.calls = []
        self.close_count = 0

    def get_model_capabilities(self):
        return LLMModelCapabilities(self.model, 'responses', 4096, 512)

    def complete_text(self, prompt):
        assert self.close_count == 0, 'closed client cannot be revived'
        self.calls.append(prompt)
        self.events.append('dispatch')
        return 'en'

    def complete_text_with_output_budget(self, prompt, output_tokens, **kwargs):
        return self.complete_text(prompt)

    def complete_text_once_with_output_budget(self, prompt, output_tokens):
        return self.complete_text(prompt)

    def transcribe_image(self, image_bytes, mime_type):
        raise AssertionError("lifecycle text controls must not request images")

    def close(self):
        self.close_count += 1
        self.events.append('close')


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setattr(socket.socket, 'connect', Mock(side_effect=AssertionError('network forbidden')))
    adapters, keys, events, containers = [], [], [], []
    def build(**kwargs):
        keys.append(kwargs['api_key'])
        adapter = MemoryAdapter(kwargs['model'], events)
        adapters.append(adapter)
        return adapter
    for kind in LLMProviderType:
        monkeypatch.setitem(PROVIDER_REGISTRY, kind,
            replace(PROVIDER_REGISTRY[kind], builder=build, required_modules=()))
    def create(kind=LLMProviderType.GEMINI):
        monkeypatch.setenv('DEEP_READER_LLM_TYPE', kind.value)
        monkeypatch.setenv('DEEP_READER_LLM_API_KEY', 'synthetic-original')
        container = ApplicationLookupContainer.build(AppDIConfig())
        containers.append(container)
        return container
    try:
        yield create, adapters, keys, events
    finally:
        for container in containers:
            container.shutdown_resources()
        assert all(adapter.close_count == 1 for adapter in adapters)


@pytest.mark.parametrize('kind', list(LLMProviderType))
def test_same_container_repeated_lifetimes_and_retained_consumer(runtime, monkeypatch, kind):
    create, adapters, keys, events = runtime
    container = create(kind)
    detector = container.document_language_detector()
    retained = detector.llm_provider
    resolver = container.llm_resolver()
    assert adapters == []
    for lifetime in range(3):
        if lifetime:
            active = container.llm_provider()  # Explicit resource reinitialization.
            assert len(adapters) == lifetime  # Still lazy.
            assert active.resolver is retained.resolver is resolver
        assert detector is container.document_language_detector()
        assert detector.detect('A tiny fixed document.') == 'en'
        assert retained.complete_text('fixed explicit request') == 'en'
        assert len(adapters) == lifetime + 1
        assert adapters[-1].model == ('gpt-4.1-mini' if kind is LLMProviderType.OPENAI else 'gemini-3.5-flash-lite')
        assert len(adapters[-1].calls) == 2
        assert container.llm_provider().provider_name == kind.value
        container.shutdown_resources()
        container.shutdown_resources()
        assert [a.close_count for a in adapters] == [1] * (lifetime + 1)
        with pytest.raises(ProviderConfigurationError, match='provider_closed'):
            retained.complete_text('closed must reject')
        with pytest.raises(ProviderConfigurationError, match='provider_closed'):
            detector.detect('closed consumer must reject')
        assert len(adapters) == lifetime + 1
        monkeypatch.setenv('DEEP_READER_LLM_TYPE', 'OpenAI' if kind is LLMProviderType.GEMINI else 'Gemini')
        monkeypatch.setenv('DEEP_READER_LLM_API_KEY', 'synthetic-changed')
    assert keys == ['synthetic-original'] * 3
    assert events == ['dispatch', 'dispatch', 'close'] * 3


@pytest.mark.parametrize('kind', list(LLMProviderType))
def test_independent_containers_close_once_and_do_not_reopen_other(runtime, kind):
    create, adapters, keys, events = runtime
    first = create(kind)
    old = first.llm_provider()
    assert old.complete_text('first') == 'en'
    first.shutdown_resources()
    first.shutdown_resources()
    second = create(kind)
    assert adapters[0].close_count == 1 and len(adapters) == 1
    assert second.llm_provider().complete_text('second') == 'en'
    with pytest.raises(ProviderConfigurationError, match='provider_closed'):
        old.complete_text('still closed')
    second.shutdown_resources()
    assert [a.close_count for a in adapters] == [1, 1]


def test_unused_lifetimes_never_build(runtime):
    create, adapters, _, _ = runtime
    container = create()
    for _ in range(3):
        facade = container.llm_provider()
        assert facade.provider_name == 'gemini'
        container.shutdown_resources()
        with pytest.raises(ProviderConfigurationError, match='provider_closed'):
            facade.complete_text('closed')
    assert adapters == []


def test_dependency_shutdown_drains_before_provider_close(runtime):
    create, adapters, _, events = runtime
    container = create()
    def dependent(provider):
        try:
            yield provider
        finally:
            events.append('drain')
            assert provider.complete_text('accepted final work') == 'en'
    # A memory resource exercises the actual DI ordering without a real worker.
    container.review_dependent = providers.Resource(dependent, provider=container.llm_provider)
    container.review_dependent()
    assert adapters == []
    container.shutdown_resources()
    assert events == ['drain', 'dispatch', 'close']
    assert adapters[0].calls == ['accepted final work']
