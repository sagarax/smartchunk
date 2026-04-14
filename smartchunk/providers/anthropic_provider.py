"""
Anthropic provider — Claude via the Anthropic Python SDK.

Install:  pip install anthropic
Env var:  ANTHROPIC_API_KEY
"""

from __future__ import annotations
import logging
import os
from typing import Optional

from .base import BaseLLMProvider

logger = logging.getLogger(__name__)


class AnthropicProvider(BaseLLMProvider):
    """
    Calls Claude models through the official Anthropic SDK.

    Args:
        model:       Model identifier, e.g. "claude-sonnet-4-20250514".
        api_key:     API key. Defaults to ANTHROPIC_API_KEY env var.
        max_tokens:  Maximum tokens in the completion.
        temperature: Sampling temperature (0.0 = deterministic).
        base_url:    Override API base URL (for proxies).
        timeout:     Request timeout in seconds.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
    ):
        try:
            import anthropic as _anthropic
        except ImportError as e:
            raise ImportError(
                "The 'anthropic' package is required for AnthropicProvider. "
                "Install it with:  pip install anthropic"
            ) from e

        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

        client_kwargs: dict = {
            "api_key": api_key or os.environ.get("ANTHROPIC_API_KEY"),
            "timeout": timeout,
        }
        if base_url:
            client_kwargs["base_url"] = base_url

        self._client = _anthropic.Anthropic(**client_kwargs)

    def complete(self, system: str, user: str) -> str:
        message = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return message.content[0].text

    def __repr__(self) -> str:
        return f"AnthropicProvider(model={self.model!r})"
