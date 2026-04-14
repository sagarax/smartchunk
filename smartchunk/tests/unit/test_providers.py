"""
Unit tests for the LLM provider abstraction layer.

These tests use a MockProvider so no real API keys are needed.
They verify:
  - Provider registry resolution
  - Pre-built instance passthrough
  - JSON cleaning (_clean_json)
  - AgenticChunker provider fallback on errors
  - Provider __repr__ strings
  - Custom provider class-path loading
"""

import json
import pytest
from unittest.mock import MagicMock, patch

from smartchunk.providers.base import BaseLLMProvider, get_provider, list_providers
from smartchunk.models import (
    ChunkingConfig, ChunkingStrategy, Document, DocumentType,
    TextBlock, ContentType,
)
from smartchunk.chunkers.agentic import AgenticChunker, _clean_json


# ── Helpers ────────────────────────────────────────────────────────────────────

class MockProvider(BaseLLMProvider):
    """A provider that returns a fixed JSON response for testing."""

    def __init__(self, response: str = "", fail: bool = False, name: str = "mock"):
        self._response = response
        self._fail = fail
        self._name = name
        self.calls: list = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append({"system": system, "user": user})
        if self._fail:
            raise RuntimeError("Simulated provider failure")
        return self._response

    def __repr__(self) -> str:
        return f"MockProvider(name={self._name!r})"


def make_valid_json_response(text: str, splits: list[str]) -> str:
    """Build a well-formed chunker JSON response from a list of chunk texts."""
    chunks = [{"text": s, "rationale": f"Split at topic boundary {i}"} for i, s in enumerate(splits)]
    return json.dumps({"chunks": chunks})


def make_doc(text: str) -> Document:
    return Document(
        source_path="test.txt",
        doc_type=DocumentType.TXT,
        blocks=[TextBlock(text=text, content_type=ContentType.PROSE)],
    )


# ── BaseLLMProvider ────────────────────────────────────────────────────────────

class TestBaseLLMProvider:
    def test_abstract_cannot_instantiate(self):
        with pytest.raises(TypeError):
            BaseLLMProvider()

    def test_concrete_subclass_works(self):
        p = MockProvider(response="hello")
        assert p.complete("sys", "usr") == "hello"

    def test_repr(self):
        p = MockProvider(name="mytest")
        assert "MockProvider" in repr(p)


# ── Provider registry ──────────────────────────────────────────────────────────

class TestProviderRegistry:
    def test_list_providers(self):
        providers = list_providers()
        assert "anthropic" in providers
        assert "openai" in providers
        assert "azure_openai" in providers
        assert "ollama" in providers
        assert "openai_compat" in providers

    def test_unknown_provider_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            get_provider("nonexistent_provider_xyz")

    def test_custom_class_path_loading(self):
        """get_provider should load a fully-qualified class path."""
        p = get_provider(
            "tests.unit.test_providers.MockProvider",
            {"response": "loaded", "name": "custom"},
        )
        assert isinstance(p, MockProvider)
        assert p.complete("s", "u") == "loaded"

    def test_anthropic_import_error_propagates(self):
        """If anthropic is not installed, ImportError should propagate."""
        with patch.dict("sys.modules", {"anthropic": None}):
            with pytest.raises((ImportError, Exception)):
                get_provider("anthropic", {"model": "claude-test"})

    def test_openai_import_error_propagates(self):
        with patch.dict("sys.modules", {"openai": None}):
            with pytest.raises((ImportError, Exception)):
                get_provider("openai", {"model": "gpt-4o"})


# ── _clean_json ────────────────────────────────────────────────────────────────

class TestCleanJson:
    def test_no_fences(self):
        raw = '{"chunks": []}'
        assert _clean_json(raw) == '{"chunks": []}'

    def test_strips_json_fence(self):
        raw = '```json\n{"chunks": []}\n```'
        result = _clean_json(raw)
        assert result == '{"chunks": []}'

    def test_strips_plain_fence(self):
        raw = '```\n{"chunks": []}\n```'
        result = _clean_json(raw)
        assert result == '{"chunks": []}'

    def test_strips_leading_trailing_whitespace(self):
        raw = '  \n  {"chunks": []}  \n  '
        result = _clean_json(raw)
        assert result == '{"chunks": []}'

    def test_no_fence_multiline(self):
        raw = '{\n  "chunks": [\n    {"text": "hi", "rationale": "r"}\n  ]\n}'
        result = _clean_json(raw)
        parsed = json.loads(result)
        assert parsed["chunks"][0]["text"] == "hi"


# ── AgenticChunker with MockProvider ─────────────────────────────────────────

class TestAgenticChunkerWithMockProvider:
    def _make_cfg(self, provider_instance, **kwargs):
        return ChunkingConfig(
            strategy=ChunkingStrategy.AGENTIC,
            agentic_enabled=True,
            agentic_provider_instance=provider_instance,
            target_chunk_tokens=100,
            max_chunk_tokens=200,
            min_chunk_tokens=10,
            add_heading_context=False,
            **kwargs,
        )

    def test_valid_response_produces_chunks(self):
        text = "First topic here. Second topic starts here and continues on."
        parts = ["First topic here.", "Second topic starts here and continues on."]
        response = make_valid_json_response(text, parts)
        provider = MockProvider(response=response)
        cfg = self._make_cfg(provider)
        chunker = AgenticChunker(cfg)
        chunks = chunker.chunk(make_doc(text))
        assert len(chunks) == 2
        assert chunks[0].text == parts[0]
        assert chunks[1].text == parts[1]

    def test_rationale_stored_in_metadata(self):
        text = "Sentence one. Sentence two."
        parts = ["Sentence one.", "Sentence two."]
        response = json.dumps({"chunks": [
            {"text": parts[0], "rationale": "Topic shift after sentence one."},
            {"text": parts[1], "rationale": "New topic begins."},
        ]})
        provider = MockProvider(response=response)
        cfg = self._make_cfg(provider)
        chunks = AgenticChunker(cfg).chunk(make_doc(text))
        assert chunks[0].metadata.agentic_rationale == "Topic shift after sentence one."

    def test_provider_label_in_extra(self):
        text = "Some text here."
        response = json.dumps({"chunks": [{"text": text, "rationale": "single"}]})
        provider = MockProvider(response=response, name="testprovider")
        cfg = self._make_cfg(provider)
        chunks = AgenticChunker(cfg).chunk(make_doc(text))
        assert "llm_provider" in chunks[0].metadata.extra
        assert "MockProvider" in chunks[0].metadata.extra["llm_provider"]

    def test_provider_called_once_per_passage(self):
        text = "Short text."
        response = json.dumps({"chunks": [{"text": text, "rationale": "r"}]})
        provider = MockProvider(response=response)
        cfg = self._make_cfg(provider)
        AgenticChunker(cfg).chunk(make_doc(text))
        assert len(provider.calls) == 1

    def test_system_prompt_contains_token_targets(self):
        text = "Short text."
        response = json.dumps({"chunks": [{"text": text, "rationale": "r"}]})
        provider = MockProvider(response=response)
        cfg = self._make_cfg(provider, target_chunk_tokens=256, max_chunk_tokens=512)
        AgenticChunker(cfg).chunk(make_doc(text))
        system = provider.calls[0]["system"]
        assert "256" in system
        assert "512" in system

    def test_fallback_on_json_error(self):
        provider = MockProvider(response="this is not json {{{")
        cfg = self._make_cfg(provider, agentic_fallback_to_semantic=True)
        text = "Word " * 50
        chunks = AgenticChunker(cfg).chunk(make_doc(text))
        # Should get fallback chunks, not crash
        assert len(chunks) >= 1
        assert all("Fallback" in c.metadata.agentic_rationale for c in chunks)

    def test_fallback_on_provider_exception(self):
        provider = MockProvider(fail=True)
        cfg = self._make_cfg(provider, agentic_fallback_to_semantic=True)
        text = "Word " * 50
        chunks = AgenticChunker(cfg).chunk(make_doc(text))
        assert len(chunks) >= 1
        assert all("Fallback" in c.metadata.agentic_rationale for c in chunks)

    def test_fallback_on_reconstruction_mismatch(self):
        """If LLM returns chunks that don't reconstruct original, use fallback."""
        text = "Original text here."
        bad_response = json.dumps({"chunks": [
            {"text": "Completely different text.", "rationale": "r"}
        ]})
        provider = MockProvider(response=bad_response)
        cfg = self._make_cfg(provider, agentic_fallback_to_semantic=True)
        chunks = AgenticChunker(cfg).chunk(make_doc(text))
        assert len(chunks) >= 1
        assert all("Fallback" in c.metadata.agentic_rationale for c in chunks)

    def test_fallback_on_empty_chunks_list(self):
        provider = MockProvider(response='{"chunks": []}')
        cfg = self._make_cfg(provider, agentic_fallback_to_semantic=True)
        chunks = AgenticChunker(cfg).chunk(make_doc("Some text."))
        assert len(chunks) >= 1

    def test_markdown_fence_stripped_from_response(self):
        """Provider wrapping JSON in ```json fences should still work."""
        text = "Topic A content. Topic B content."
        parts = ["Topic A content.", "Topic B content."]
        inner = json.dumps({"chunks": [{"text": p, "rationale": "r"} for p in parts]})
        fenced = f"```json\n{inner}\n```"
        provider = MockProvider(response=fenced)
        cfg = self._make_cfg(provider)
        chunks = AgenticChunker(cfg).chunk(make_doc(text))
        assert len(chunks) == 2

    def test_agentic_disabled_returns_fallback(self):
        provider = MockProvider(response="irrelevant")
        cfg = self._make_cfg(provider, agentic_enabled=False, agentic_fallback_to_semantic=True)
        chunks = AgenticChunker(cfg).chunk(make_doc("Word " * 30))
        assert len(chunks) >= 1

    def test_chunk_ids_unique(self):
        text = "Sentence one. Sentence two. Sentence three."
        parts = ["Sentence one.", "Sentence two.", "Sentence three."]
        response = make_valid_json_response(text, parts)
        provider = MockProvider(response=response)
        cfg = self._make_cfg(provider)
        chunks = AgenticChunker(cfg).chunk(make_doc(text))
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_total_chunks_backfilled(self):
        text = "Part one here. Part two here."
        parts = ["Part one here.", "Part two here."]
        response = make_valid_json_response(text, parts)
        provider = MockProvider(response=response)
        cfg = self._make_cfg(provider)
        chunks = AgenticChunker(cfg).chunk(make_doc(text))
        for c in chunks:
            assert c.metadata.total_chunks == 2

    def test_provider_cached_after_first_call(self):
        """Provider should only be initialised once even across multiple passages."""
        text = "Word " * 400  # Large enough to create multiple passages
        single_text = " ".join(["Word"] * 400)
        response = json.dumps({"chunks": [{"text": single_text, "rationale": "r"}]})
        provider = MockProvider(response=response)
        cfg = ChunkingConfig(
            agentic_enabled=True,
            agentic_provider_instance=provider,
            target_chunk_tokens=50,
            max_chunk_tokens=100,
            add_heading_context=False,
        )
        chunker = AgenticChunker(cfg)
        chunker.chunk(make_doc(text))
        # Provider instance should be the same object
        assert chunker._provider is provider


# ── Provider kwargs passthrough ────────────────────────────────────────────────

class TestProviderKwargs:
    def test_pre_built_instance_bypasses_registry(self):
        """agentic_provider_instance should be used directly without registry lookup."""
        provider = MockProvider(response='{"chunks": [{"text": "hi", "rationale": "r"}]}')
        cfg = ChunkingConfig(
            agentic_enabled=True,
            agentic_provider_instance=provider,
            agentic_provider="openai",   # should be IGNORED
            add_heading_context=False,
        )
        chunker = AgenticChunker(cfg)
        chunks = chunker.chunk(make_doc("hi"))
        assert chunker._provider is provider

    def test_provider_kwargs_accepted(self):
        """agentic_provider_kwargs should be forwarded to provider constructor."""
        # We test this by loading our MockProvider via class path with kwargs
        cfg = ChunkingConfig(
            agentic_enabled=True,
            agentic_provider="tests.unit.test_providers.MockProvider",
            agentic_provider_kwargs={"response": '{"chunks": [{"text": "test", "rationale": "r"}]}', "name": "kwarg_test"},
            add_heading_context=False,
        )
        chunker = AgenticChunker(cfg)
        chunks = chunker.chunk(make_doc("test"))
        assert len(chunks) >= 1


# ── OllamaProvider HTTP fallback (no server needed) ───────────────────────────

class TestOllamaProviderInit:
    def test_default_host(self):
        from smartchunk.providers.ollama_provider import OllamaProvider
        p = OllamaProvider(model="llama3.1")
        assert "11434" in p.host

    def test_custom_host(self):
        from smartchunk.providers.ollama_provider import OllamaProvider
        p = OllamaProvider(model="llama3.1", host="http://192.168.1.50:11434")
        assert "192.168.1.50" in p.host

    def test_repr(self):
        from smartchunk.providers.ollama_provider import OllamaProvider
        p = OllamaProvider(model="mistral")
        assert "OllamaProvider" in repr(p)
        assert "mistral" in repr(p)

    def test_is_available_false_when_server_down(self):
        from smartchunk.providers.ollama_provider import OllamaProvider
        p = OllamaProvider(model="llama3.1", host="http://localhost:19999")
        assert p.is_available() is False

    def test_connection_error_on_complete_when_server_down(self):
        from smartchunk.providers.ollama_provider import OllamaProvider
        p = OllamaProvider(model="llama3.1", host="http://localhost:19999", timeout=2)
        with pytest.raises((ConnectionError, OSError, Exception)):
            p.complete("sys", "usr")


# ── AzureOpenAIProvider init validation ───────────────────────────────────────

class TestAzureOpenAIProviderValidation:
    def test_missing_deployment_raises(self):
        from smartchunk.providers.azure_openai_provider import AzureOpenAIProvider
        import os
        env_backup = os.environ.pop("AZURE_OPENAI_DEPLOYMENT", None)
        try:
            with pytest.raises(ValueError, match="deployment"):
                AzureOpenAIProvider(
                    endpoint="https://example.openai.azure.com",
                    api_key="key",
                )
        finally:
            if env_backup:
                os.environ["AZURE_OPENAI_DEPLOYMENT"] = env_backup

    def test_missing_endpoint_raises(self):
        from smartchunk.providers.azure_openai_provider import AzureOpenAIProvider
        import os
        env_backup = os.environ.pop("AZURE_OPENAI_ENDPOINT", None)
        try:
            with pytest.raises((ValueError, ImportError)):
                AzureOpenAIProvider(
                    deployment="gpt-4o",
                    api_key="key",
                )
        finally:
            if env_backup:
                os.environ["AZURE_OPENAI_ENDPOINT"] = env_backup

    def test_missing_api_key_raises(self):
        from smartchunk.providers.azure_openai_provider import AzureOpenAIProvider
        import os
        env_backup = os.environ.pop("AZURE_OPENAI_API_KEY", None)
        try:
            with pytest.raises((ValueError, ImportError)):
                AzureOpenAIProvider(
                    deployment="gpt-4o",
                    endpoint="https://example.openai.azure.com",
                )
        finally:
            if env_backup:
                os.environ["AZURE_OPENAI_API_KEY"] = env_backup


# ── OpenAICompatProvider init validation ──────────────────────────────────────

class TestOpenAICompatProviderValidation:
    def test_missing_base_url_raises(self):
        from smartchunk.providers.openai_provider import OpenAICompatProvider
        import os
        env_backup = os.environ.pop("OPENAI_COMPAT_BASE_URL", None)
        try:
            with pytest.raises((ValueError, ImportError)):
                OpenAICompatProvider(model="llama3.1")
        finally:
            if env_backup:
                os.environ["OPENAI_COMPAT_BASE_URL"] = env_backup

    def test_accepts_base_url(self):
        from smartchunk.providers.openai_provider import OpenAICompatProvider
        # This will fail import if openai not installed — that's expected
        try:
            p = OpenAICompatProvider(
                model="llama3.1",
                base_url="http://localhost:8000/v1",
                api_key="test",
            )
            assert "OpenAICompatProvider" in repr(p)
        except ImportError:
            pytest.skip("openai package not installed")
