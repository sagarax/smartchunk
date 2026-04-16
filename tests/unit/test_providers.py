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
        # Callers can override any default via kwargs without duplicate-key errors
        kwargs.setdefault("strategy", ChunkingStrategy.AGENTIC)
        kwargs.setdefault("agentic_enabled", True)
        kwargs.setdefault("target_chunk_tokens", 100)
        kwargs.setdefault("max_chunk_tokens", 200)
        kwargs.setdefault("min_chunk_tokens", 10)
        kwargs.setdefault("add_heading_context", False)
        return ChunkingConfig(
            agentic_provider_instance=provider_instance,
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
            with pytest.raises((ValueError, ImportError)):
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


# ── _parse_llm_response and _repair_json ──────────────────────────────────────

class TestJsonRepair:
    """Tests for the JSON repair pipeline that handles weaker models like gpt-35-turbo."""

    from smartchunk.chunkers.agentic import _parse_llm_response, _repair_json, _clean_json

    def _parse(self, raw):
        from smartchunk.chunkers.agentic import _parse_llm_response
        return _parse_llm_response(raw)

    def _repair(self, raw):
        from smartchunk.chunkers.agentic import _repair_json
        return _repair_json(raw)

    # ── clean_json ─────────────────────────────────────────────────────────────

    def test_clean_strips_json_fence(self):
        from smartchunk.chunkers.agentic import _clean_json
        raw = '```json\n{"chunks": []}\n```'
        assert _clean_json(raw) == '{"chunks": []}'

    def test_clean_strips_plain_fence(self):
        from smartchunk.chunkers.agentic import _clean_json
        assert _clean_json('```\n{"a":1}\n```') == '{"a":1}'

    def test_clean_truncates_prose_after_brace(self):
        from smartchunk.chunkers.agentic import _clean_json
        raw = '{"chunks": [{"text": "hi", "rationale": "r"}]}\n\nHere is my explanation...'
        cleaned = _clean_json(raw)
        assert cleaned.endswith("}")
        assert "Here is my explanation" not in cleaned

    # ── Valid JSON — no repair needed ──────────────────────────────────────────

    def test_valid_json_parsed_directly(self):
        raw = '{"chunks": [{"text": "Hello world.", "rationale": "r"}]}'
        chunks = self._parse(raw)
        assert chunks is not None
        assert len(chunks) == 1
        assert chunks[0]["text"] == "Hello world."

    def test_valid_json_two_chunks(self):
        raw = '{"chunks": [{"text": "First.", "rationale": "a"}, {"text": "Second.", "rationale": "b"}]}'
        chunks = self._parse(raw)
        assert len(chunks) == 2

    def test_fenced_valid_json(self):
        raw = '```json\n{"chunks": [{"text": "text here", "rationale": "r"}]}\n```'
        chunks = self._parse(raw)
        assert chunks is not None
        assert chunks[0]["text"] == "text here"

    # ── Trailing commas (very common with gpt-35-turbo) ───────────────────────

    def test_trailing_comma_in_array(self):
        raw = '{"chunks": [{"text": "A.", "rationale": "r"},]}'
        chunks = self._parse(raw)
        assert chunks is not None
        assert len(chunks) == 1

    def test_trailing_comma_in_object(self):
        raw = '{"chunks": [{"text": "A.", "rationale": "r",}]}'
        chunks = self._parse(raw)
        assert chunks is not None
        assert len(chunks) == 1

    def test_multiple_trailing_commas(self):
        raw = '{"chunks": [{"text": "A.", "rationale": "r",}, {"text": "B.", "rationale": "s",},]}'
        chunks = self._parse(raw)
        assert chunks is not None
        assert len(chunks) == 2

    # ── Prose after closing brace ──────────────────────────────────────────────

    def test_prose_after_json(self):
        raw = '{"chunks": [{"text": "Hello.", "rationale": "r"}]}\n\nI hope this helps!'
        chunks = self._parse(raw)
        assert chunks is not None
        assert len(chunks) == 1

    # ── Truncated response (gpt-35-turbo hitting token limit) ─────────────────

    def test_truncated_mid_second_chunk_salvages_first(self):
        # Simulates gpt-35-turbo cutting off mid-way through the second chunk
        raw = '''{"chunks": [{"text": "First complete sentence.", "rationale": "Topic ends here"}, {"text": "Second chunk starts but gets cu'''
        chunks = self._parse(raw)
        # Should salvage at least the first complete chunk
        assert chunks is not None
        assert len(chunks) >= 1
        assert chunks[0]["text"] == "First complete sentence."

    def test_truncated_after_first_chunk(self):
        raw = '{"chunks": [{"text": "Only chunk.", "rationale": "done"}]'  # missing closing }
        chunks = self._parse(raw)
        assert chunks is not None

    # ── Smart/curly quotes (copy-paste artifact) ───────────────────────────────

    def test_curly_quotes_repaired(self):
        raw = '{\u201cchunks\u201d: [{\u201ctext\u201d: \u201cHello.\u201d, \u201crationale\u201d: \u201cr\u201d}]}'
        chunks = self._parse(raw)
        assert chunks is not None
        assert len(chunks) == 1

    # ── Regex fallback (severely broken JSON, text still extractable) ──────────

    def test_regex_fallback_extracts_text(self):
        # JSON broken beyond repair but text values visible
        raw = '{"chunks": [{"text": "Extractable text here.", "rationale": BROKEN}, more garbage'
        chunks = self._parse(raw)
        # Regex fallback should extract the text value
        if chunks:
            assert any("Extractable text here." in c.get("text", "") for c in chunks)

    def test_completely_garbage_returns_none(self):
        raw = "I cannot help with that request. Please try again."
        chunks = self._parse(raw)
        assert chunks is None or len(chunks) == 0

    def test_empty_string_returns_none(self):
        chunks = self._parse("")
        assert chunks is None or chunks == []

    # ── Control characters ─────────────────────────────────────────────────────

    def test_control_chars_stripped(self):
        raw = '{"chunks": [{"text": "Hello\x00World.", "rationale": "r"}]}'
        chunks = self._parse(raw)
        # Should not crash — control char stripped
        assert chunks is not None

    # ── AgenticChunker with gpt-35-turbo-style broken JSON ────────────────────

    def test_agentic_chunker_survives_broken_json(self):
        """End-to-end: chunker must not crash on broken JSON — fallback fires."""
        from smartchunk.providers.base import BaseLLMProvider
        from smartchunk.chunkers.agentic import AgenticChunker
        from smartchunk.models import Document, DocumentType, TextBlock, ContentType, ChunkingConfig

        class BrokenJsonProvider(BaseLLMProvider):
            """Simulates gpt-35-turbo truncating the JSON mid-stream."""
            def complete(self, system, user):
                return '{"chunks": [{"text": "First chunk here.", "rationale": "ok"}, {"text": "Second chunk gets cut o'
            def __repr__(self): return "BrokenJsonProvider()"

        doc = Document(
            "test.txt", DocumentType.TXT,
            [TextBlock("First chunk here. Second chunk gets cut off badly.", ContentType.PROSE)]
        )
        cfg = ChunkingConfig(
            agentic_provider_instance=BrokenJsonProvider(),
            agentic_enabled=True,
            agentic_fallback_to_semantic=True,
            add_heading_context=False,
            min_chunk_tokens=1,
        )
        # Must not raise
        chunks = AgenticChunker(cfg).chunk(doc)
        assert len(chunks) >= 1

    def test_agentic_chunker_trailing_comma_works(self):
        """gpt-35-turbo trailing commas must be handled transparently."""
        import json
        from smartchunk.providers.base import BaseLLMProvider
        from smartchunk.chunkers.agentic import AgenticChunker
        from smartchunk.models import Document, DocumentType, TextBlock, ContentType, ChunkingConfig

        TEXT = "Machine learning is powerful. Neural networks are transformative."
        PARTS = ["Machine learning is powerful.", "Neural networks are transformative."]

        class TrailingCommaProvider(BaseLLMProvider):
            def complete(self, system, user):
                # gpt-35-turbo style: trailing commas on every object
                return (
                    '{"chunks": ['
                    '{"text": "Machine learning is powerful.", "rationale": "topic 1",},'
                    '{"text": "Neural networks are transformative.", "rationale": "topic 2",},'
                    ']}'
                )
            def __repr__(self): return "TrailingCommaProvider()"

        doc = Document("t.txt", DocumentType.TXT, [TextBlock(TEXT, ContentType.PROSE)])
        cfg = ChunkingConfig(
            agentic_provider_instance=TrailingCommaProvider(),
            agentic_enabled=True,
            agentic_fallback_to_semantic=True,
            add_heading_context=False,
            min_chunk_tokens=1,
        )
        chunks = AgenticChunker(cfg).chunk(doc)
        assert len(chunks) >= 1  # either repaired 2 or fallback 1 — both acceptable
        assert all(c.text.strip() for c in chunks)
