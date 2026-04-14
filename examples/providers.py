"""
SmartChunk — LLM Provider Examples
====================================

Shows how to configure every supported provider for agentic chunking.
Run with: python examples/providers.py
"""

import os
from smartchunk import ChunkingPipeline, ChunkingConfig, ChunkingStrategy
from smartchunk.providers import (
    list_providers,
    AnthropicProvider,
    OpenAIProvider,
    OpenAICompatProvider,
    AzureOpenAIProvider,
    OllamaProvider,
)

SAMPLE_TEXT = """
# Transformer Architecture

The transformer architecture revolutionised natural language processing when introduced
in the seminal paper "Attention Is All You Need" (Vaswani et al., 2017). Unlike recurrent
networks, transformers process entire sequences in parallel using self-attention mechanisms.

## Self-Attention

Self-attention allows each token to attend to every other token in the sequence.
For each token, the model computes query, key, and value vectors. The attention weight
between two tokens is the scaled dot-product of their query and key vectors, passed through
a softmax function. This enables the model to capture long-range dependencies efficiently.

## Multi-Head Attention

Instead of computing a single attention function, transformers use multiple attention heads
in parallel. Each head learns to attend to different aspects of the input — one head might
focus on syntactic relationships while another captures semantic similarity. The outputs
of all heads are concatenated and projected back to the model dimension.

## Feed-Forward Layers

Each transformer block contains a position-wise feed-forward network applied identically
to each token. This consists of two linear transformations with a ReLU activation in between.
The feed-forward layer expands the dimension by a factor of 4 before projecting back.
""".strip()


def example_list_providers():
    """Show all available providers."""
    print("Available providers:", list_providers())


# ── 1. Anthropic (Claude) ─────────────────────────────────────────────────────

def example_anthropic_via_config():
    """Default approach — backward-compatible with original config fields."""
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.AGENTIC,
        agentic_provider="anthropic",       # default, can be omitted
        agentic_model="claude-sonnet-4-20250514",
        target_chunk_tokens=256,
    )
    pipeline = ChunkingPipeline(cfg)
    chunks = pipeline.chunk_text(SAMPLE_TEXT)
    print(f"Anthropic (config): {len(chunks)} chunks")


def example_anthropic_pre_built():
    """Pass a pre-built provider instance for full constructor control."""
    provider = AnthropicProvider(
        model="claude-sonnet-4-20250514",
        api_key=os.environ.get("ANTHROPIC_API_KEY"),   # or reads env var automatically
        max_tokens=1024,
        temperature=0.0,
        timeout=60.0,
    )
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.AGENTIC,
        agentic_provider_instance=provider,
        target_chunk_tokens=256,
    )
    chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_TEXT)
    print(f"Anthropic (pre-built): {len(chunks)} chunks")


# ── 2. OpenAI ─────────────────────────────────────────────────────────────────

def example_openai_via_config():
    """GPT-4o via config dict."""
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.AGENTIC,
        agentic_provider="openai",
        agentic_provider_kwargs={
            "model": "gpt-4o",
            # api_key defaults to OPENAI_API_KEY env var
        },
        target_chunk_tokens=256,
    )
    chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_TEXT)
    print(f"OpenAI gpt-4o (config): {len(chunks)} chunks")


def example_openai_pre_built():
    """GPT-4-turbo with explicit constructor args."""
    provider = OpenAIProvider(
        model="gpt-4-turbo",
        api_key=os.environ.get("OPENAI_API_KEY"),
        organization=os.environ.get("OPENAI_ORG_ID"),
        max_tokens=1024,
        temperature=0.0,
    )
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.AGENTIC,
        agentic_provider_instance=provider,
        target_chunk_tokens=256,
    )
    chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_TEXT)
    print(f"OpenAI gpt-4-turbo (pre-built): {len(chunks)} chunks")


# ── 3. Azure OpenAI ───────────────────────────────────────────────────────────

def example_azure_api_key():
    """Azure OpenAI with API key authentication."""
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.AGENTIC,
        agentic_provider="azure_openai",
        agentic_provider_kwargs={
            "deployment": os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-35-turbo-SemKer"),
            "endpoint":   os.environ.get("AZURE_OPENAI_ENDPOINT",   "https://aoisemkernel.openai.azure.com/"),
            "api_key":    os.environ.get("AZURE_OPENAI_API_KEY"),
            "api_version": "2024-02-01",
        },
        target_chunk_tokens=256,
    )
    chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_TEXT)
    print(f"Azure OpenAI (API key): {len(chunks)} chunks")


def example_azure_managed_identity():
    """Azure OpenAI with Managed Identity / Azure AD (no API key needed).
    Requires: pip install azure-identity
    """
    provider = AzureOpenAIProvider(
        deployment=os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-35-turbo-SemKer"),
        endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT",   "https://aoisemkernel.openai.azure.com/"),
        use_azure_ad=True,    # uses DefaultAzureCredential (works in AKS, App Service, etc.)
        api_version="2024-02-01",
    )
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.AGENTIC,
        agentic_provider_instance=provider,
        target_chunk_tokens=256,
    )
    chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_TEXT)
    print(f"Azure OpenAI (Managed Identity): {len(chunks)} chunks")


# ── 4. Ollama (local Llama / Mistral / Gemma) ─────────────────────────────────

def example_ollama_default():
    """Local Llama 3.1 8B via Ollama with default localhost."""
    # Before running: ollama pull llama3.1
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.AGENTIC,
        agentic_provider="ollama",
        agentic_provider_kwargs={
            "model": "llama3.1",
            # host defaults to http://localhost:11434
        },
        target_chunk_tokens=256,
        agentic_fallback_to_semantic=True,   # fallback if Ollama not running
    )
    chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_TEXT)
    print(f"Ollama llama3.1 (config): {len(chunks)} chunks")


def example_ollama_remote_gpu():
    """Llama 3.1 70B on a remote GPU server."""
    provider = OllamaProvider(
        model="llama3.1:70b",
        host="http://192.168.1.50:11434",
        timeout=300,          # large model needs longer timeout
        keep_alive="30m",     # keep in VRAM for 30 minutes
        options={
            "num_ctx": 8192,  # context window
            "top_p": 0.9,
        },
    )
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.AGENTIC,
        agentic_provider_instance=provider,
        target_chunk_tokens=256,
    )
    chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_TEXT)
    print(f"Ollama llama3.1:70b (remote): {len(chunks)} chunks")


def example_ollama_setup_check():
    """Check whether Ollama is running and the model is available."""
    provider = OllamaProvider(model="llama3.1")
    if not provider.is_available():
        print("Ollama not running or model not pulled. Run:")
        print("  ollama serve")
        print("  ollama pull llama3.1")
        return

    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.AGENTIC,
        agentic_provider_instance=provider,
        target_chunk_tokens=256,
    )
    chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_TEXT)
    print(f"Ollama (after health check): {len(chunks)} chunks")


# ── 5. OpenAI-compatible servers ──────────────────────────────────────────────

def example_vllm():
    """vLLM serving Llama 3.1 8B Instruct."""
    # Start vLLM: vllm serve meta-llama/Llama-3.1-8B-Instruct
    provider = OpenAICompatProvider(
        model="meta-llama/Llama-3.1-8B-Instruct",
        base_url="http://localhost:8000/v1",
        api_key="vllm",          # any non-empty string
        max_tokens=1024,
        temperature=0.0,
        timeout=120.0,
    )
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.AGENTIC,
        agentic_provider_instance=provider,
        target_chunk_tokens=256,
    )
    chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_TEXT)
    print(f"vLLM Llama 3.1 8B: {len(chunks)} chunks")


def example_lm_studio():
    """LM Studio local server (loads GGUF models via GUI)."""
    provider = OpenAICompatProvider(
        model="lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF",
        base_url="http://localhost:1234/v1",
        api_key="lm-studio",
    )
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.AGENTIC,
        agentic_provider_instance=provider,
        target_chunk_tokens=256,
    )
    chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_TEXT)
    print(f"LM Studio: {len(chunks)} chunks")


def example_together_ai():
    """Together AI hosted inference (paid, OpenAI-compatible)."""
    provider = OpenAICompatProvider(
        model="meta-llama/Llama-3-70b-chat-hf",
        base_url="https://api.together.xyz/v1",
        api_key=os.environ.get("TOGETHER_API_KEY", ""),
    )
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.AGENTIC,
        agentic_provider_instance=provider,
        target_chunk_tokens=256,
    )
    chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_TEXT)
    print(f"Together AI Llama 70B: {len(chunks)} chunks")


# ── 6. Custom provider ────────────────────────────────────────────────────────

def example_custom_provider():
    """
    Implement BaseLLMProvider for any backend not covered above.
    This example wraps a hypothetical internal LLM gateway.
    """
    from smartchunk.providers import BaseLLMProvider
    import json
    import urllib.request

    class InternalGatewayProvider(BaseLLMProvider):
        """Your company's internal LLM API gateway."""

        def __init__(self, endpoint: str, token: str, model: str):
            self.endpoint = endpoint
            self.token = token
            self.model = model

        def complete(self, system: str, user: str) -> str:
            payload = json.dumps({
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
            }).encode()
            req = urllib.request.Request(
                self.endpoint,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.token}",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"]

        def __repr__(self):
            return f"InternalGatewayProvider(model={self.model!r})"

    provider = InternalGatewayProvider(
        endpoint="https://llm-gateway.internal/v1/chat/completions",
        token=os.environ.get("INTERNAL_LLM_TOKEN", ""),
        model="company-llm-v2",
    )
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.AGENTIC,
        agentic_provider_instance=provider,
        target_chunk_tokens=256,
    )
    # ChunkingPipeline(cfg).chunk_text(SAMPLE_TEXT)
    print("Custom provider configured:", provider)


# ── 7. Hybrid with provider choice ───────────────────────────────────────────

def example_hybrid_with_ollama():
    """
    Hybrid strategy: structural → semantic → agentic (Ollama).
    LLM only invoked for ambiguous chunks — minimises local inference calls.
    """
    provider = OllamaProvider(model="mistral", timeout=180)

    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.HYBRID,
        # Stage 1 — structural
        respect_headings=True,
        preserve_tables=True,
        # Stage 2 — semantic
        semantic_similarity_threshold=0.75,
        # Stage 3 — agentic (Ollama)
        agentic_enabled=True,
        agentic_provider_instance=provider,
        hybrid_agentic_for_ambiguous=True,
        agentic_fallback_to_semantic=True,   # graceful fallback if Ollama down
        # Output
        target_chunk_tokens=256,
        max_chunk_tokens=512,
        add_heading_context=True,
    )
    chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_TEXT)
    print(f"Hybrid + Ollama mistral: {len(chunks)} chunks")
    for c in chunks:
        provider_used = c.metadata.extra.get("llm_provider", "structural/semantic")
        print(f"  [{c.metadata.token_estimate:4d} tok] {provider_used}: {c.text[:70].strip()!r}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("SmartChunk — Provider Examples")
    print("=" * 60)

    example_list_providers()

    # Uncomment the examples matching your available credentials / setup:

    # example_anthropic_via_config()
    # example_anthropic_pre_built()

    # example_openai_via_config()
    # example_openai_pre_built()

    # example_azure_api_key()
    # example_azure_managed_identity()

    example_ollama_setup_check()   # safe to run — checks availability first
    # example_ollama_remote_gpu()

    # example_vllm()
    # example_lm_studio()
    # example_together_ai()

    example_custom_provider()       # just prints the config, no API call

    # example_hybrid_with_ollama()
