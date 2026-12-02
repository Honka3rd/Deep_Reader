"""Explicit immutable credential injection; no vendor environment fallback."""
from dataclasses import dataclass, field
from auth.api_key_provider import APIKeyProvider


@dataclass(frozen=True)
class ConfiguredAPIKey(APIKeyProvider):
    value: str = field(repr=False)

    def get(self) -> str:
        return self.value
