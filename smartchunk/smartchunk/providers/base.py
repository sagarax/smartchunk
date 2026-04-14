"""
SmartChunk LLM Provider Abstraction
=====================================

Defines the LLMProvider protocol that every backend must satisfy, plus a
registry so the AgenticChunker can resolve providers by name without
importing every optional dependency at module load time.

Supported providers
-------------------
  "anthropic"    — Claude via Anthropic API (default)
  "openai"       — GPT-4o / GPT-4 via OpenAI API
  "azure_openai" — GPT-4o / GPT-4 via Azure OpenAI Service
  "ollama"       — Any model served by Ollama (local Llama, Mistral, …)
  "openai_compat"— Any OpenAI-compatible server (vLLM, LM Studio, Together …)

Adding a new provider
---------------------
1. Create a subclass of ``BaseLLMProvider`` in a new file under ``providers/``.
2. Implement ``complete(system, user) -> str``.
3. Register it in ``_PROVIDER_REGISTRY`` below.
"""

from __future__ import annotations
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Type

logger = logging.getLogger(__name__)


# ── Base class ─────────────────────────────────────────────────────────────────

class BaseLLMProvider(ABC):
    """
    Minimal contract every LLM backend must satisfy.

    ``complete`` must:
    - Accept a system prompt string and a user message string.
    - Return the model's reply as a plain string.
    - Raise an exception on unrecoverable errors (AgenticChunker will catch).
    """

    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        """Send (system, user) to the LLM and return the text response."""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


# ── Registry ───────────────────────────────────────────────────────────────────

# Maps provider name → (module path, class name) for lazy import.
# The tuple format avoids importing heavy deps at module load time.
_PROVIDER_REGISTRY: Dict[str, tuple[str, str]] = {
    "anthropic":     ("smartchunk.providers.anthropic_provider",  "AnthropicProvider"),
    "openai":        ("smartchunk.providers.openai_provider",     "OpenAIProvider"),
    "azure_openai":  ("smartchunk.providers.azure_openai_provider","AzureOpenAIProvider"),
    "ollama":        ("smartchunk.providers.ollama_provider",     "OllamaProvider"),
    "openai_compat": ("smartchunk.providers.openai_provider",     "OpenAICompatProvider"),
}


def get_provider(
    name: str,
    provider_kwargs: Optional[Dict[str, Any]] = None,
) -> BaseLLMProvider:
    """
    Resolve a provider by name and instantiate it.

    Args:
        name:             One of the keys in _PROVIDER_REGISTRY, or a fully
                          qualified class path like "mymodule.MyProvider".
        provider_kwargs:  Passed as **kwargs to the provider constructor.

    Returns:
        An instantiated BaseLLMProvider.

    Raises:
        ValueError: Unknown provider name.
        ImportError: Required dependency not installed.
    """
    kwargs = provider_kwargs or {}

    # Support fully-qualified class paths for custom providers
    if "." in name and name not in _PROVIDER_REGISTRY:
        return _load_custom_provider(name, kwargs)

    if name not in _PROVIDER_REGISTRY:
        available = ", ".join(sorted(_PROVIDER_REGISTRY))
        raise ValueError(
            f"Unknown LLM provider {name!r}. "
            f"Available: {available}. "
            f"Pass a fully-qualified class path for custom providers."
        )

    module_path, class_name = _PROVIDER_REGISTRY[name]
    try:
        import importlib
        module = importlib.import_module(module_path)
        cls: Type[BaseLLMProvider] = getattr(module, class_name)
        return cls(**kwargs)
    except ImportError as e:
        raise ImportError(
            f"Provider {name!r} requires additional dependencies. "
            f"Original error: {e}"
        ) from e


def _load_custom_provider(class_path: str, kwargs: dict) -> BaseLLMProvider:
    """Load a fully-qualified provider class, e.g. 'mypackage.MyProvider'."""
    import importlib
    parts = class_path.rsplit(".", 1)
    if len(parts) != 2:
        raise ValueError(f"Invalid class path: {class_path!r}")
    module_path, class_name = parts
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls(**kwargs)


def list_providers() -> list[str]:
    """Return the names of all built-in providers."""
    return sorted(_PROVIDER_REGISTRY.keys())
