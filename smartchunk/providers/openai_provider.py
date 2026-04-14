"""
OpenAI provider — GPT-4o / GPT-4 via the OpenAI Python SDK.
Also implements OpenAICompatProvider for any server that speaks the
OpenAI Chat Completions API (vLLM, LM Studio, Together AI, Anyscale …).

Install:  pip install openai
Env vars: OPENAI_API_KEY  (standard OpenAI)
          OPENAI_COMPAT_API_KEY + OPENAI_COMPAT_BASE_URL  (generic compat)
"""

from __future__ import annotations
import logging
import os
from typing import Optional

from .base import BaseLLMProvider

logger = logging.getLogger(__name__)


def _get_openai_client(
    api_key: Optional[str],
    base_url: Optional[str],
    organization: Optional[str],
    timeout: float,
):
    try:
        from openai import OpenAI
    except ImportError as e:
        raise ImportError(
            "The 'openai' package is required. Install it with:  pip install openai"
        ) from e

    kwargs: dict = {
        "api_key": api_key,
        "timeout": timeout,
    }
    if base_url:
        kwargs["base_url"] = base_url
    if organization:
        kwargs["organization"] = organization
    return OpenAI(**kwargs)


class OpenAIProvider(BaseLLMProvider):
    """
    Calls OpenAI Chat Completions (GPT-4o, GPT-4-turbo, GPT-3.5-turbo, …).

    Args:
        model:        Model name, e.g. "gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo".
        api_key:      Defaults to OPENAI_API_KEY env var.
        organization: OpenAI organisation ID (optional).
        max_tokens:   Maximum tokens in the completion.
        temperature:  Sampling temperature.
        timeout:      Request timeout in seconds.
        extra_kwargs: Any additional kwargs forwarded to ``chat.completions.create``.
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
        organization: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout: float = 60.0,
        **extra_kwargs,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_kwargs = extra_kwargs
        self._client = _get_openai_client(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=None,
            organization=organization or os.environ.get("OPENAI_ORG_ID"),
            timeout=timeout,
        )

    def complete(self, system: str, user: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            **self.extra_kwargs,
        )
        return response.choices[0].message.content

    def __repr__(self) -> str:
        return f"OpenAIProvider(model={self.model!r})"


class OpenAICompatProvider(BaseLLMProvider):
    """
    Generic OpenAI-compatible provider — works with any server that implements
    the Chat Completions API: vLLM, LM Studio, Together AI, Anyscale, Fireworks,
    Groq, Mistral, DeepInfra, and many others.

    Args:
        model:    Model name as the target server expects it.
        base_url: Server base URL, e.g. "http://localhost:8000/v1".
                  Defaults to OPENAI_COMPAT_BASE_URL env var.
        api_key:  API key (use "ollama", "lm-studio" or any non-empty string for
                  local servers that don't require real auth).
                  Defaults to OPENAI_COMPAT_API_KEY env var.
        max_tokens:  Maximum tokens in the completion.
        temperature: Sampling temperature.
        timeout:     Request timeout in seconds (raise for slow local models).
        extra_kwargs: Forwarded verbatim to ``chat.completions.create``.

    Example — vLLM:
        provider = OpenAICompatProvider(
            model="meta-llama/Llama-3.1-8B-Instruct",
            base_url="http://localhost:8000/v1",
            api_key="vllm",
        )

    Example — LM Studio:
        provider = OpenAICompatProvider(
            model="lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF",
            base_url="http://localhost:1234/v1",
            api_key="lm-studio",
        )

    Example — Together AI:
        provider = OpenAICompatProvider(
            model="meta-llama/Llama-3-8b-chat-hf",
            base_url="https://api.together.xyz/v1",
            api_key=os.environ["TOGETHER_API_KEY"],
        )
    """

    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout: float = 120.0,
        **extra_kwargs,
    ):
        resolved_base_url = base_url or os.environ.get("OPENAI_COMPAT_BASE_URL")
        if not resolved_base_url:
            raise ValueError(
                "OpenAICompatProvider requires a base_url. "
                "Pass it directly or set OPENAI_COMPAT_BASE_URL."
            )
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_kwargs = extra_kwargs
        self._client = _get_openai_client(
            api_key=api_key or os.environ.get("OPENAI_COMPAT_API_KEY", "no-key"),
            base_url=resolved_base_url,
            organization=None,
            timeout=timeout,
        )

    def complete(self, system: str, user: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            **self.extra_kwargs,
        )
        return response.choices[0].message.content

    def __repr__(self) -> str:
        return f"OpenAICompatProvider(model={self.model!r})"
