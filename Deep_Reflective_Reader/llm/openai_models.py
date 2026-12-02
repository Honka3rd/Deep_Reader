"""OpenAI model identities; safe for configuration without importing an SDK."""
from enum import StrEnum


class OpenAIModelName(StrEnum):
    """Canonical OpenAI model names used by this provider."""
    GPT_4_1 = "gpt-4.1"
    GPT_4_1_MINI = "gpt-4.1-mini"
    GPT_4_1_NANO = "gpt-4.1-nano"
    GPT_4O = "gpt-4o"
    GPT_4O_MINI = "gpt-4o-mini"


RETIRED_OPENAI_MODELS = frozenset({OpenAIModelName.GPT_4_1_NANO})
