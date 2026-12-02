"""Same local-only two-field admission for native and container launchers."""
import sys
from config.llm_settings import LLMSettings
from llm.provider_registry import LLMProviderResolver
from llm.provider_types import ProviderConfigurationError


def verify_provider_configuration():
    try:
        resolver = LLMProviderResolver(LLMSettings.from_environment())
        registration, _ = resolver.validate_configuration()
        if registration.verify_local_assets:
            return registration.verify_local_assets()
        return 0
    except ProviderConfigurationError as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(verify_provider_configuration())
