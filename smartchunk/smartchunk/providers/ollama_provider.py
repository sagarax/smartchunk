"""
Ollama provider — any model served by Ollama (Llama 3, Mistral, Gemma,
Phi-3, Qwen, DeepSeek, and more) running locally or on a remote host.

Install Ollama:  https://ollama.com/download
Pull a model:    ollama pull llama3.1
Start server:    ollama serve   (starts automatically on most platforms)

This provider uses two strategies in priority order:
1. ``ollama`` Python package — if installed (pip install ollama).
2. Direct HTTP to Ollama's REST API — zero extra dependencies.

Both strategies use Ollama's /api/chat endpoint which supports the standard
{system, user} message format.
"""

from __future__ import annotations
import json
import logging
import os
import urllib.request
import urllib.error
from typing import Optional

from .base import BaseLLMProvider

logger = logging.getLogger(__name__)

# Check for the official ollama SDK (optional but preferred)
try:
    import ollama as _ollama_sdk
    _OLLAMA_SDK_AVAILABLE = True
except ImportError:
    _OLLAMA_SDK_AVAILABLE = False


class OllamaProvider(BaseLLMProvider):
    """
    Calls models served by Ollama.

    Works out-of-the-box with no extra Python packages — it falls back to
    direct HTTP if the ``ollama`` SDK is not installed.

    Args:
        model:       Ollama model name, e.g. "llama3.1", "llama3.1:70b",
                     "mistral", "gemma2", "phi3", "qwen2", "deepseek-coder".
        host:        Ollama server URL. Defaults to OLLAMA_HOST env var,
                     then "http://localhost:11434".
        max_tokens:  Maximum tokens to generate (maps to ``num_predict``).
        temperature: Sampling temperature.
        timeout:     HTTP timeout in seconds (raise for large models / long texts).
        keep_alive:  How long Ollama keeps the model in VRAM after the request.
                     Accepts Ollama duration strings like "5m", "1h", "0" (unload
                     immediately), or "-1" (keep forever). Default "5m".
        options:     Additional Ollama model options passed verbatim, e.g.
                     {"num_ctx": 8192, "top_p": 0.9}.

    Example — Llama 3.1 8B (default local):
        provider = OllamaProvider(model="llama3.1")

    Example — Llama 3.1 70B on a remote GPU box:
        provider = OllamaProvider(
            model="llama3.1:70b",
            host="http://192.168.1.50:11434",
            timeout=300,
        )

    Example — Code-specialised model with custom context length:
        provider = OllamaProvider(
            model="deepseek-coder-v2",
            options={"num_ctx": 16384},
        )
    """

    def __init__(
        self,
        model: str = "llama3.1",
        host: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout: float = 120.0,
        keep_alive: str = "5m",
        options: Optional[dict] = None,
    ):
        self.model = model
        self.host = (
            host
            or os.environ.get("OLLAMA_HOST")
            or "http://localhost:11434"
        ).rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.options: dict = options or {}
        # Inject token/temperature into options
        self.options.setdefault("num_predict", max_tokens)
        self.options.setdefault("temperature", temperature)

    def complete(self, system: str, user: str) -> str:
        """Route to SDK or HTTP fallback."""
        if _OLLAMA_SDK_AVAILABLE:
            return self._complete_via_sdk(system, user)
        return self._complete_via_http(system, user)

    # ── SDK path ───────────────────────────────────────────────────────────────

    def _complete_via_sdk(self, system: str, user: str) -> str:
        client = _ollama_sdk.Client(host=self.host)
        response = client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            options=self.options,
            keep_alive=self.keep_alive,
        )
        return response["message"]["content"]

    # ── HTTP fallback path ─────────────────────────────────────────────────────

    def _complete_via_http(self, system: str, user: str) -> str:
        url = f"{self.host}/api/chat"
        payload = json.dumps({
            "model": self.model,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": self.options,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
        }).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body["message"]["content"]
        except urllib.error.URLError as e:
            raise ConnectionError(
                f"Could not reach Ollama at {self.host}. "
                f"Is 'ollama serve' running? Error: {e}"
            ) from e

    # ── Health check utility ───────────────────────────────────────────────────

    def is_available(self) -> bool:
        """
        Return True if the Ollama server is reachable and the configured
        model is pulled locally. Useful for health-checking before a run.
        """
        try:
            url = f"{self.host}/api/tags"
            with urllib.request.urlopen(url, timeout=5) as resp:
                data = json.loads(resp.read())
                model_names = [m["name"] for m in data.get("models", [])]
                # Ollama stores "llama3.1:latest" for plain "llama3.1"
                target = self.model if ":" in self.model else f"{self.model}:latest"
                return target in model_names
        except Exception:
            return False

    def pull_model(self) -> None:
        """
        Pull the model from the Ollama registry if not already present.
        Blocks until the pull is complete. Use for first-time setup.
        """
        url = f"{self.host}/api/pull"
        payload = json.dumps({"name": self.model, "stream": False}).encode()
        req = urllib.request.Request(
            url, data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        logger.info("Pulling Ollama model %r — this may take a while...", self.model)
        with urllib.request.urlopen(req, timeout=3600) as resp:
            result = json.loads(resp.read())
        logger.info("Pull complete: %s", result.get("status", "done"))

    def __repr__(self) -> str:
        return f"OllamaProvider(model={self.model!r}, host={self.host!r})"
