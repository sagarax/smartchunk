"""
Azure OpenAI provider — GPT-4o / GPT-4 via Azure OpenAI Service.

Install:  pip install openai>=1.0
Env vars:
  AZURE_OPENAI_API_KEY      — your Azure OpenAI key
  AZURE_OPENAI_ENDPOINT     — e.g. https://my-resource.openai.azure.com
  AZURE_OPENAI_API_VERSION  — e.g. 2024-02-01
  AZURE_OPENAI_DEPLOYMENT   — your deployment name (e.g. "gpt-4o")

Authentication options
----------------------
1. API key  (default) — set AZURE_OPENAI_API_KEY
2. Azure AD / Managed Identity — pass ``use_azure_ad=True``
   Requires: pip install azure-identity
"""

from __future__ import annotations
import logging
import os
from typing import Optional

from .base import BaseLLMProvider

logger = logging.getLogger(__name__)


class AzureOpenAIProvider(BaseLLMProvider):
    """
    Calls Azure OpenAI Chat Completions using the openai SDK's AzureOpenAI client.

    Args:
        deployment:    Your Azure deployment name (NOT the model name).
                       Defaults to AZURE_OPENAI_DEPLOYMENT env var.
        endpoint:      Azure resource endpoint, e.g. https://my-resource.openai.azure.com.
                       Defaults to AZURE_OPENAI_ENDPOINT env var.
        api_key:       Azure OpenAI key. Defaults to AZURE_OPENAI_API_KEY env var.
                       Ignored when use_azure_ad=True.
        api_version:   API version string. Defaults to AZURE_OPENAI_API_VERSION
                       env var, then "2024-02-01".
        use_azure_ad:  Use Azure Active Directory token credential instead of key.
                       Requires ``pip install azure-identity``.
        max_tokens:    Maximum tokens in the completion.
        temperature:   Sampling temperature.
        timeout:       Request timeout in seconds.
        extra_kwargs:  Forwarded verbatim to ``chat.completions.create``.

    Example — API key:
        provider = AzureOpenAIProvider(
            deployment="gpt-4o-prod",
            endpoint="https://mycompany.openai.azure.com",
            api_key="...",
            api_version="2024-02-01",
        )

    Example — Managed Identity:
        provider = AzureOpenAIProvider(
            deployment="gpt-4o-prod",
            endpoint="https://mycompany.openai.azure.com",
            use_azure_ad=True,
        )
    """

    def __init__(
        self,
        deployment: Optional[str] = None,
        endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        api_version: Optional[str] = None,
        use_azure_ad: bool = False,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout: float = 60.0,
        **extra_kwargs,
    ):
        try:
            from openai import AzureOpenAI
        except ImportError as e:
            raise ImportError(
                "The 'openai' package is required for AzureOpenAIProvider. "
                "Install it with:  pip install openai"
            ) from e

        self.deployment = deployment or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
        if not self.deployment:
            raise ValueError(
                "AzureOpenAIProvider requires a deployment name. "
                "Pass deployment= or set AZURE_OPENAI_DEPLOYMENT."
            )

        resolved_endpoint = endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT")
        if not resolved_endpoint:
            raise ValueError(
                "AzureOpenAIProvider requires an endpoint. "
                "Pass endpoint= or set AZURE_OPENAI_ENDPOINT."
            )

        resolved_version = (
            api_version
            or os.environ.get("AZURE_OPENAI_API_VERSION")
            or "2024-02-01"
        )

        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_kwargs = extra_kwargs

        if use_azure_ad:
            self._client = self._build_azure_ad_client(
                AzureOpenAI, resolved_endpoint, resolved_version, timeout
            )
        else:
            resolved_key = api_key or os.environ.get("AZURE_OPENAI_API_KEY")
            if not resolved_key:
                raise ValueError(
                    "AzureOpenAIProvider requires an API key when use_azure_ad=False. "
                    "Pass api_key= or set AZURE_OPENAI_API_KEY."
                )
            self._client = AzureOpenAI(
                api_key=resolved_key,
                azure_endpoint=resolved_endpoint,
                api_version=resolved_version,
                timeout=timeout,
            )

    def _build_azure_ad_client(self, AzureOpenAI, endpoint, version, timeout):
        """Build an AzureOpenAI client using Azure AD token credential."""
        try:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider
        except ImportError as e:
            raise ImportError(
                "Azure AD authentication requires 'azure-identity'. "
                "Install it with:  pip install azure-identity"
            ) from e

        credential = DefaultAzureCredential()
        token_provider = get_bearer_token_provider(
            credential, "https://cognitiveservices.azure.com/.default"
        )
        return AzureOpenAI(
            azure_ad_token_provider=token_provider,
            azure_endpoint=endpoint,
            api_version=version,
            timeout=timeout,
        )

    def complete(self, system: str, user: str) -> str:
        response = self._client.chat.completions.create(
            model=self.deployment,   # Azure uses deployment name here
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
        return f"AzureOpenAIProvider(deployment={self.deployment!r})"
