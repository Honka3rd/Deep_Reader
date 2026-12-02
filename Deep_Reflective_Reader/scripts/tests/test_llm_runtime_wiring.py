"""Local-only DI, embedding and launch contracts; no database/model operation."""
from dataclasses import replace
import io
import logging
from pathlib import Path
import socket
import subprocess
from unittest.mock import Mock

import pytest
from config.llm_settings import LLMSettings
from config.llm_runtime import ConfiguredLLMProvider
from embeddings.configured_embedder import ConfiguredEmbedder
from llm.provider_registry import LLMProviderResolver, PROVIDER_REGISTRY, ProviderCapability
from llm.provider_types import LLMProviderType, ProviderConfigurationError

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parent


def settings(kind="Gemini"):
    return LLMSettings.from_environment({"DEEP_READER_LLM_TYPE": kind, "DEEP_READER_LLM_API_KEY": "synthetic-generic-private"})


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Network/real database forbidden")
    monkeypatch.setattr(socket.socket, "connect", forbidden)


def test_gemini_embedding_all_ports_fail_before_openai_import(monkeypatch):
    import builtins
    real_import = builtins.__import__
    def guarded(name, *args, **kwargs):
        assert name not in {"embeddings.openai_embedder", "openai"}
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-unselected")
    embedder = ConfiguredEmbedder(settings())
    for method, args in ((embedder.get_text_embedding, ("x",)), (embedder.get_text_embedding_batch, (["x"],)), (embedder.probe_vector_dimension, ())):
        with pytest.raises(ProviderConfigurationError, match="embedding_provider_unavailable") as caught:
            method(*args)
        assert "private" not in str(caught.value)
    assert embedder._instance is None


def test_openai_embedding_explicit_key_model_and_single_instance(monkeypatch):
    import embeddings.openai_embedder as module
    sdk = Mock(spec_set=["get_text_embedding", "get_text_embedding_batch"])
    sdk.get_text_embedding.return_value = [0.5, 0.25]
    sdk.get_text_embedding_batch.return_value = [[0.5, 0.25]]
    build = Mock(return_value=sdk)
    monkeypatch.setattr(module, "OpenAIEmbedding", build)
    embedder = ConfiguredEmbedder(settings("OpenAI"))
    assert build.call_count == 0
    assert embedder.get_text_embedding("fixed") == [0.5, 0.25]
    assert embedder.get_text_embedding_batch(["fixed"]) == [[0.5, 0.25]]
    assert embedder.probe_vector_dimension() == 2
    build.assert_called_once_with(model="text-embedding-3-small", api_key="synthetic-generic-private")
    assert sdk.get_text_embedding.call_args_list[0].args == ("fixed",)
    assert sdk.get_text_embedding.call_args_list[1].args == ("dimension probe",)


def test_container_and_qa_assembly_are_lazy_snapshot_and_shared(monkeypatch):
    from config.app_DI_config import AppDIConfig
    from config.container import ApplicationLookupContainer
    from app.qa_coordinator import QACoordinator
    from google import genai
    build = Mock(side_effect=AssertionError("SDK construction during assembly"))
    monkeypatch.setattr(genai, "Client", build)
    monkeypatch.setenv("DEEP_READER_LLM_TYPE", "Gemini")
    monkeypatch.setenv("DEEP_READER_LLM_API_KEY", "synthetic-snapshot")
    config = AppDIConfig()
    container = ApplicationLookupContainer.build(config)
    try:
        # Actual coordinator/container/pipeline constructors, no prepare/get_bundle.
        coordinator = QACoordinator(runtime_factory=lambda overrides: (config, container))
        provider = container.llm_provider()
        assert coordinator.llm_provider is provider
        assert container.document_language_detector().llm_provider is provider
        assert container.faiss_index_builder().llm_provider is provider
        assert container.faiss_index_store().llm_provider is provider
        assert container.embedder()._instance is None
        assert provider.provider_name == "gemini"
        monkeypatch.setenv("DEEP_READER_LLM_TYPE", "OpenAI")
        monkeypatch.setenv("DEEP_READER_LLM_API_KEY", "synthetic-new")
        assert container.llm_settings().api_key == "synthetic-snapshot"
        assert provider.provider_name == "gemini"
        build.assert_not_called()
    finally:
        container.shutdown_resources()
    assert container.llm_resolver()._closed


def test_missing_once_capability_stops_learning_preflight_before_builder():
    from config.learning_runtime import LearningProvider
    build = Mock(side_effect=AssertionError("must not build"))
    registration = replace(PROVIDER_REGISTRY[LLMProviderType.GEMINI], builder=build,
        capabilities=frozenset({ProviderCapability.TEXT, ProviderCapability.OUTPUT_BUDGET}))
    configured = ConfiguredLLMProvider(LLMProviderResolver(settings(), registry={LLMProviderType.GEMINI: registration}))
    learning = LearningProvider(configured.single_attempt_provider)
    with pytest.raises(ProviderConfigurationError, match="provider_capability_unavailable"):
        learning.get_model_capabilities()
    build.assert_not_called()


def test_local_admission_missing_sdk_and_wrong_model_never_build(monkeypatch):
    import llm.provider_registry as module
    monkeypatch.setattr(module, "find_spec", lambda name: None)
    with pytest.raises(ProviderConfigurationError, match="provider_dependency_unavailable"):
        LLMProviderResolver(settings()).validate_configuration()
    with pytest.raises(ProviderConfigurationError, match="provider_model_invalid"):
        LLMProviderResolver(settings(), model="gpt-4.1-mini").get()


def test_startup_uses_same_settings_and_only_selected_assets(monkeypatch, capsys):
    from scripts.provider_startup import verify_provider_configuration
    assets = Mock(return_value=0)
    monkeypatch.setitem(PROVIDER_REGISTRY, LLMProviderType.OPENAI,
        replace(PROVIDER_REGISTRY[LLMProviderType.OPENAI], verify_local_assets=assets))
    monkeypatch.setenv("DEEP_READER_LLM_API_KEY", "synthetic-private")
    monkeypatch.setenv("DEEP_READER_LLM_TYPE", " Gemini ")
    assert verify_provider_configuration() == 0
    assets.assert_not_called()
    monkeypatch.setenv("DEEP_READER_LLM_TYPE", "openai")
    assert verify_provider_configuration() == 0
    assets.assert_called_once_with()
    monkeypatch.delenv("DEEP_READER_LLM_TYPE")
    assert verify_provider_configuration() == 1
    error = capsys.readouterr().err
    assert "provider_type_required" in error and "synthetic-private" not in error


def test_sdk_debug_diagnostics_do_not_reach_app_sink():
    from logging_config import ProviderPayloadFilter
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(ProviderPayloadFilter())
    for name in ("google_genai._api_client", "google.genai", "httpx", "httpx2", "httpcore2", "openai"):
        handler.handle(logging.LogRecord(name, logging.DEBUG, "", 0, "synthetic-private", (), None))
    handler.handle(logging.LogRecord("application", logging.INFO, "", 0, "safe-stage", (), None))
    assert stream.getvalue() == "safe-stage\n"


def test_native_launcher_two_fields_without_vendor_bridge(tmp_path):
    # Execute only actual shell loader/launcher in an owned synthetic root; its
    # Python command is a recording stub, never uvicorn/Docker/model execution.
    import shutil
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (tmp_path / "Deep_Reflective_Reader").mkdir()
    for name in ("load_local_env.sh", "start_native_api.sh"):
        shutil.copyfile(PROJECT / "scripts" / name, scripts / name)
    (tmp_path / ".env.local").write_text("DEEP_READER_LLM_TYPE=' Gemini '\nDEEP_READER_LLM_API_KEY=' synthetic-private '\nDEEP_READER_PDF_OCR_ENABLED=0\n")
    stub = scripts / "python_local.sh"
    stub.write_text('#!/bin/bash\n[[ "$DEEP_READER_LLM_TYPE" == " Gemini " && "$DEEP_READER_LLM_API_KEY" == " synthetic-private " ]] || exit 91\n[[ ! ${OPENAI_API_KEY+x} && ! ${GEMINI_API_KEY+x} ]] || exit 92\nprintf "%s\\n" "$*" >> "' + str(tmp_path / "calls") + '"\n')
    stub.chmod(0o700)
    result = subprocess.run(["bash", str(scripts / "start_native_api.sh")], env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=3)
    assert result.returncode == 0, result.stderr
    assert result.stdout == result.stderr == ""
    assert (tmp_path / "calls").read_text().splitlines() == ["-m scripts.provider_startup", "-m uvicorn main:app --host 127.0.0.1 --port 8000"]


def test_compose_declares_only_two_llm_fields_and_container_same_entry():
    import yaml
    for name in ("docker-compose.yml", "docker-compose.runtime.yml"):
        config = yaml.safe_load((PROJECT / name).read_text())
        environments = [service.get("environment", {}) for service in config["services"].values()]
        matching = [env for env in environments if "DEEP_READER_LLM_TYPE" in env]
        assert matching
        for env in matching:
            assert env["DEEP_READER_LLM_TYPE"] == "${DEEP_READER_LLM_TYPE:-}"
            assert env["DEEP_READER_LLM_API_KEY"] == "${DEEP_READER_LLM_API_KEY:-}"
            assert not {"OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"}.intersection(env)
    import ast
    tree = ast.parse((ROOT / "scripts/tokenizer_startup.py").read_text())
    assert any(isinstance(node, ast.ImportFrom) and node.module == "scripts.provider_startup" for node in ast.walk(tree))


def test_required_index_stops_before_creation_optional_scoring_has_no_vectors(monkeypatch):
    from retrieval.faiss_index_builder import FaissIndexBuilder
    from retrieval.parsed_document import ParsedDocument
    from section_tasks.embedding_semantic_boundary_scorer import EmbeddingSemanticBoundaryScorer
    from llama_index.core.schema import TextNode
    import faiss
    index = Mock(side_effect=AssertionError('must not create index'))
    monkeypatch.setattr(faiss, 'IndexFlatL2', index)
    embedder = ConfiguredEmbedder(settings())
    provider = ConfiguredLLMProvider(LLMProviderResolver(settings()))
    builder = FaissIndexBuilder(embedder, provider, target_max_input_tokens=1000,
        target_max_output_tokens=100, target_max_context_tokens=500,
        input_budget_utilization_ratio=0.8, context_budget_utilization_ratio=0.8, batch_size=8)
    parsed = ParsedDocument(nodes=[TextNode(text='small fixed text')], document_language='en')
    with pytest.raises(ProviderConfigurationError, match='embedding_provider_unavailable'):
        builder.build_from_parsed_document(parsed)
    index.assert_not_called()
    assert provider.resolver._instance is None
    scorer = EmbeddingSemanticBoundaryScorer(embedder=embedder)
    with pytest.raises(ProviderConfigurationError, match='embedding_provider_unavailable'):
        scorer.score_boundaries(text='A fixed sentence has enough characters. Another fixed sentence follows.', boundary_indices=[40])
    from section_tasks.heuristic_task_unit_split_resolver import HeuristicTaskUnitSplitResolver
    split = HeuristicTaskUnitSplitResolver(split_mode='progressive', semantic_boundary_scorer=scorer)
    text = 'a' * 99 + '. ' + 'b' * 15 + '. ' + 'c' * 100
    actual = split._find_best_cut_index(text=text, lower_bound=90, upper_bound=125, ideal_cut=110,
        section_id='s1', language_code='en', semantic_context=split._build_semantic_context(section_id='s1'),
        semantic_top_k_candidates=3)
    assert actual == 118
    assert not scorer._embedding_cache  # Existing optional fallback, not zero vectors.
    assert embedder._instance is None


@pytest.mark.parametrize('model', ['gpt-4.1-mini', 'gpt-4o-mini'])
def test_facade_and_lazy_retrieval_preserve_openai_budget(model):
    from retrieval.faiss_index_builder import FaissIndexBuilder
    from retrieval.faiss_index_store import FaissIndexStore
    from config.token_budget_resolver import resolve_effective_token_budgets
    resolver = LLMProviderResolver(settings('OpenAI'), model=model)
    provider = ConfiguredLLMProvider(resolver)
    options = dict(target_max_input_tokens=8000, target_max_output_tokens=500,
        target_max_context_tokens=3000, input_budget_utilization_ratio=0.8,
        context_budget_utilization_ratio=0.7)
    builder = FaissIndexBuilder(ConfiguredEmbedder(settings()), provider, batch_size=8, **options)
    store = FaissIndexStore(builder.embedder, provider, **options)
    assert resolver._instance is None
    adapter = resolver.get()
    assert provider.effective_output_budget == adapter.effective_output_budget
    expected = resolve_effective_token_budgets(capabilities=adapter.get_model_capabilities(),
        declared_output_tokens=adapter.get_default_output_budget(), **options)
    assert builder.token_budgets == store.token_budgets == expected
    assert builder.model_capabilities is store.model_capabilities
    assert provider.single_attempt_provider() is adapter
    resolver.close()


def test_transient_classifier_preserves_openai_subclasses_without_gemini_import(monkeypatch):
    import builtins
    import httpx
    from openai import APIConnectionError
    from llm.llm_provider import is_transient_provider_error
    class ApplicationConnectionError(APIConnectionError):
        pass
    assert is_transient_provider_error(ApplicationConnectionError(request=httpx.Request('POST', 'https://example.invalid')))
    real_import = builtins.__import__
    def guarded(name, *args, **kwargs):
        assert name not in {'openai', 'google.genai'}
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    assert is_transient_provider_error(ConnectionError('llm_transport_unavailable'))
    assert not is_transient_provider_error(ValueError('llm_completion_empty'))
