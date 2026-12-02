"""Compatibility exports without loading concrete SDKs on package import."""
from llm.openai_models import OpenAIModelName

__all__ = ["OpenAILLMProvider", "OpenAIModelName"]


def __getattr__(name):
    if name == "OpenAILLMProvider":
        from llm.openai_llm_provider import OpenAILLMProvider
        return OpenAILLMProvider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
