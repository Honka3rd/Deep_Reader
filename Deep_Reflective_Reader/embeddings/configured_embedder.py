"""Lazy compatible embedding port; never reinterprets another vendor's key."""
from threading import Lock
from auth.configured_api_key import ConfiguredAPIKey
from embeddings.embedder import Embedder
from llm.provider_types import LLMProviderType, ProviderConfigurationError


class ConfiguredEmbedder(Embedder):
    def __init__(self, settings, model="text-embedding-3-small"):
        self._settings = settings
        self._model = model
        self._instance = None
        self._lock = Lock()

    def _get(self):
        if self._settings.provider_type is not LLMProviderType.OPENAI:
            raise ProviderConfigurationError("embedding_provider_unavailable", stage="embedding", provider=self._settings.provider_type)
        with self._lock:
            if self._instance is None:
                try:
                    from embeddings.openai_embedder import OpenAIEmbedder
                    self._instance = OpenAIEmbedder(ConfiguredAPIKey(self._settings.api_key), model=self._model)
                except Exception:
                    raise ProviderConfigurationError("embedding_initialization_failed", stage="embedding", provider=self._settings.provider_type) from None
            return self._instance

    def get_text_embedding(self, text):
        return self._get().get_text_embedding(text)

    def get_text_embedding_batch(self, texts):
        return self._get().get_text_embedding_batch(texts)

    def probe_vector_dimension(self):
        return self._get().probe_vector_dimension()
