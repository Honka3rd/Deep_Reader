"""Real google-genai 3.6.1 adapter; only its HTTP transport is substituted."""
from copy import deepcopy
import json
import socket

import httpx
import pytest
from google import genai
from google.genai import types
from config.llm_settings import LLMSettings
from config.llm_runtime import ConfiguredLLMProvider
from llm.provider_registry import LLMProviderResolver, ProviderCapability
from llm.provider_types import ProviderConfigurationError
from language.document_language_detector import DocumentLanguageDetector

KEY = "synthetic-selected-gemini-private"
MODEL = "gemini-3.5-flash-lite"
REPLY = {"id": "synthetic", "model": MODEL, "status": "completed", "steps": [
    {"type": "model_output", "content": [{"type": "text", "text": " en "}]}]}


@pytest.fixture
def sdk(monkeypatch, request):
    import importlib
    transport_module = importlib.import_module(getattr(request, "param", "httpx"))
    requests, clients, builds = [], [], []
    response = {"body": deepcopy(REPLY), "status": 200, "error": None}
    def forbidden(*args, **kwargs):
        pytest.fail("Real network is forbidden")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(name, "unselected-private-value")
    real_client = genai.Client
    def transport(request):
        requests.append(request)
        if response["error"]:
            raise response["error"](KEY, request=request)
        return transport_module.Response(response["status"], json=response["body"])
    def build(**kwargs):
        builds.append(kwargs)
        options = kwargs["http_options"]
        assert kwargs["api_key"] == KEY and kwargs["vertexai"] is False
        assert options.retry_options.attempts == 1
        kwargs["http_options"] = options.model_copy(update={"client_args": {"transport": transport_module.MockTransport(transport)}})
        client = real_client(**kwargs)
        clients.append(client._api_client._httpx_client)
        return client
    monkeypatch.setattr(genai, "Client", build)
    resolver = LLMProviderResolver(LLMSettings.from_environment({
        "DEEP_READER_LLM_TYPE": " Gemini ", "DEEP_READER_LLM_API_KEY": " " + KEY + " "}))
    try:
        yield resolver, response, requests, builds
    finally:
        resolver.close()
        resolver.close()
        assert all(client.is_closed for client in clients)


def test_real_sdk_and_formal_language_service_share_selected_instance(sdk):
    resolver, _, requests, builds = sdk
    provider = ConfiguredLLMProvider(resolver)
    assert provider.provider_name == "gemini"
    assert builds == []
    detector = DocumentLanguageDetector(provider)
    assert detector.detect("A small fixed document.") == "en"
    assert len(builds) == len(requests) == 1
    adapter = resolver.get("GEMINI")
    assert adapter is resolver.get()
    assert adapter.get_model_capabilities().max_input_tokens == 1_048_576
    assert adapter.get_default_output_budget() == 500
    assert adapter.count_input_tokens("fixed") is None
    assert adapter.tokenizer_identity is None
    body = json.loads(requests[0].content)
    assert body["model"] == MODEL and body["store"] is False
    assert body["generation_config"] == {"max_output_tokens": 500}
    assert "A small fixed document." in body["input"]
    assert requests[0].headers["x-goog-api-key"] == KEY
    assert str(requests[0].url).startswith("https://generativelanguage.googleapis.com/")
    with pytest.raises(ProviderConfigurationError, match="provider_not_configured"):
        resolver.get("openai")
    assert len(requests) == 1


def test_structured_budget_request_uses_gemini_format(sdk):
    resolver, reply, requests, _ = sdk
    reply["body"]["steps"][0]["content"][0]["text"] = '{"language":"en"}'
    schema = {"type": "object", "properties": {"language": {"type": "string", "enum": ["en"]}}, "required": ["language"], "additionalProperties": False}
    assert ConfiguredLLMProvider(resolver).complete_text_with_output_budget("fixed", 100, response_schema=schema) == '{"language":"en"}'
    body = json.loads(requests[0].content)
    assert body["response_format"] == {"type": "text", "mime_type": "application/json", "schema": schema}
    assert body["generation_config"] == {"max_output_tokens": 100}
    assert len(requests) == 1


@pytest.mark.parametrize("change,code", [
    ({"status": "in_progress"}, "llm_completion_not_completed"),
    ({"status": "requires_action"}, "llm_completion_not_completed"),
    ({"status": "incomplete", "continuation_token": "private-continuation"}, "llm_completion_not_completed"),
    ({"status": "failed", "errors": [{"code": "PRIVATE", "message": KEY}]}, "llm_completion_not_completed"),
    ({"status": None}, "llm_completion_not_completed"),
    ({"steps": [{"type": "model_output", "content": [{"type": "text", "text": "  "}]}]}, "llm_completion_empty"),
    ({"steps": [{"type": "model_output", "content": [{"type": "refusal", "refusal": KEY}]}]}, "llm_completion_invalid_output"),
    ({"steps": []}, "llm_completion_empty"),
])
def test_completion_admission_never_continues_or_accepts_partial(sdk, change, code):
    resolver, reply, requests, _ = sdk
    reply["body"].update(change)
    with pytest.raises(ValueError, match=f"^{code}$") as caught:
        resolver.get().complete_text_once_with_output_budget("private-input", 50)
    assert KEY not in str(caught.value)
    assert len(requests) == 1


@pytest.mark.parametrize("status", [429, 500, 503])
def test_http_failure_has_one_attempt_and_safe_error(sdk, status):
    resolver, reply, requests, _ = sdk
    reply.update(status=status, body={"error": {"code": status, "message": KEY, "status": "UNAVAILABLE"}})
    with pytest.raises(ConnectionError, match="^llm_transport_unavailable$"):
        resolver.get().complete_text_once("fixed")
    assert len(requests) == 1


def test_timeout_one_attempt_and_safe_error(sdk):
    resolver, reply, requests, _ = sdk
    reply["error"] = httpx.ReadTimeout
    with pytest.raises(ConnectionError, match="^llm_transport_unavailable$"):
        resolver.get().complete_text_once("fixed")
    assert len(requests) == 1


@pytest.mark.parametrize("budget,schema,code", [
    (True, None, "invalid_output_budget"), (65537, None, "invalid_output_budget"),
    (100, {"type": "string", "minLength": 2}, "provider_schema_unsupported"),
])
def test_unsupported_budget_schema_zero_dispatch(sdk, budget, schema, code):
    resolver, _, requests, _ = sdk
    with pytest.raises(ValueError, match=f"^{code}$"):
        resolver.get().complete_text_with_output_budget("fixed", budget, response_schema=schema)
    assert requests == []


def test_learning_fails_closed_without_local_counter_and_preserves_provenance(sdk):
    from hashlib import sha256
    from config.learning_runtime import LearningProvider
    from section_tasks.learning_translation_service import LearningTranslationService, PreparedTranslation
    from section_tasks.learning_sentence_segmenter import segment_learning_block
    from section_tasks.learning_generation_policy import BatchPlan
    from section_tasks.learning_errors import LearningTranslationError
    from shared.learning_source import LearningSourceBinding
    resolver, _, requests, _ = sdk
    configured = ConfiguredLLMProvider(resolver)
    provider = LearningProvider(configured.single_attempt_provider)
    service = LearningTranslationService(provider, provider_name=configured.provider_name)
    source = LearningSourceBinding('memory', 'book.txt', 'ch1', 's1', 'u1', 'b1', 1, 'epoch1', 'content1', sha256(b'Hi.').hexdigest())
    sentences = segment_learning_block(source=source, effective_text='Hi.', source_language='en')
    with pytest.raises(LearningTranslationError, match='^learning_translation_capacity_unavailable$'):
        service.prepare(sentences=sentences, effective_text='Hi.', source_language='en', explanation_language='zh')
    assert requests == []  # No remote tokenize, claim or generation substituted.
    # A persisted prepared DTO is identity evidence, not successful Gemini admission.
    prepared = PreparedTranslation(service.key_for(sentences=sentences, source_language='en', explanation_language='zh'),
        sentences, 'Hi.', BatchPlan((tuple(s.sentence_id for s in sentences.sentences),)), provider.get_model_capabilities(), None)
    provenance = service.generation_provenance(prepared)
    assert provenance.provider == 'gemini'
    assert provenance.model == MODEL
    assert provenance.prompt_version == 'learning-translation-prompt-2'
    assert requests == []


@pytest.mark.parametrize('sdk', ['httpx2'], indirect=True)
@pytest.mark.parametrize('failure', [False, True])
def test_default_http_backend_once_and_close(sdk, failure):
    import httpx2
    resolver, reply, requests, _ = sdk
    if failure:
        reply['error'] = httpx2.ReadTimeout
        with pytest.raises(ConnectionError, match='^llm_transport_unavailable$'):
            resolver.get().complete_text_once('fixed')
    else:
        assert resolver.get().complete_text_once('fixed') == 'en'
    assert len(requests) == 1
