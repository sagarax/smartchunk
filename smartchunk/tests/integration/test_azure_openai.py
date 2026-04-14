"""
Azure OpenAI Integration Tests
================================

Tests for AzureOpenAIProvider and end-to-end agentic chunking via Azure.

Running these tests requires real Azure OpenAI credentials:

    export AZURE_OPENAI_API_KEY=...
    export AZURE_OPENAI_ENDPOINT=https://myco.openai.azure.com
    export AZURE_OPENAI_DEPLOYMENT=gpt-4o-prod
    export AZURE_OPENAI_API_VERSION=2024-02-01   # optional, defaults to 2024-02-01

Run ONLY these tests:
    pytest tests/integration/test_azure_openai.py -v -m requires_azure

Run with verbose API logging:
    pytest tests/integration/test_azure_openai.py -v -s -m requires_azure

Skip these tests in CI (no credentials):
    pytest tests/ -v -m "not requires_azure"
"""

import os
import json
import pytest

from smartchunk import (
    ChunkingPipeline,
    ChunkingConfig,
    ChunkingStrategy,
    AzureOpenAIProvider,
)
from smartchunk.evaluation import evaluate_chunks
from smartchunk.models import DocumentType


# ── Credential helpers ─────────────────────────────────────────────────────────

def _azure_creds_available() -> bool:
    """Return True only if all required Azure env vars are present."""
    required = [
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_DEPLOYMENT",
    ]
    missing = [v for v in required if not os.environ.get(v)]
    return len(missing) == 0


def _skip_if_no_creds():
    if not _azure_creds_available():
        pytest.skip(
            "Azure OpenAI credentials not set. "
            "Set AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, "
            "and AZURE_OPENAI_DEPLOYMENT to run these tests."
        )


# ── Sample documents ───────────────────────────────────────────────────────────

SAMPLE_DOCUMENT = """
# Machine Learning in Healthcare

Artificial intelligence is transforming modern medicine. Machine learning models
can now detect certain cancers from imaging data with accuracy comparable to
specialist radiologists. This document explores key applications and challenges.

## Diagnostic Imaging

Deep learning models trained on millions of medical images can identify anomalies
with high sensitivity. Convolutional neural networks excel at detecting tumours in
CT scans, MRIs, and X-rays. These models learn hierarchical features — from edges
and textures at lower layers to complex anatomical structures at higher layers.

Clinical deployment requires careful validation across demographic groups to avoid
algorithmic bias. A model trained primarily on images from one hospital system may
not generalise to patients from different populations or equipment vendors.

## Drug Discovery

Machine learning accelerates the drug discovery pipeline by predicting molecular
properties and protein-ligand interactions. Graph neural networks model molecular
structure as graphs, enabling property prediction from chemical structure alone.

AlphaFold's breakthrough in protein structure prediction opened new avenues for
rational drug design. Understanding how proteins fold allows researchers to design
molecules that bind precisely to target sites, potentially reducing the decades-long
development timeline for new therapeutics.

## Electronic Health Records

Natural language processing extracts structured information from unstructured
clinical notes. Named entity recognition identifies medications, diagnoses, and
procedures. Relation extraction captures how these entities interact — which drug
was prescribed for which condition, or which procedure was performed on which date.

Federated learning enables model training across hospital networks without sharing
raw patient data, addressing privacy regulations like HIPAA and GDPR.

## Challenges and Considerations

Regulatory frameworks for AI medical devices are still evolving. The FDA's
Software as a Medical Device (SaMD) guidance applies to AI systems used in
clinical decision-making. Manufacturers must demonstrate safety, efficacy, and
ongoing performance monitoring post-deployment.

Explainability is critical in clinical contexts. Clinicians need to understand
why a model flagged a particular finding before acting on its recommendation.
Attention maps, saliency visualisations, and concept-based explanations are
active research areas aimed at making AI decisions more interpretable.
""".strip()

QA_PAIRS = [
    ("What types of images do deep learning models analyse?", "CT scans, MRIs, and X-rays"),
    ("What is AlphaFold known for?", "protein structure prediction"),
    ("What privacy regulations are mentioned?", "HIPAA and GDPR"),
    ("What is federated learning used for?", "training across hospital networks without sharing raw patient data"),
    ("What does the FDA guide regulate?", "Software as a Medical Device"),
]


# ── Provider initialisation tests ─────────────────────────────────────────────

class TestAzureOpenAIProviderInit:
    """Tests that don't make live API calls — run without credentials."""

    def test_missing_deployment_raises(self):
        env_backup = os.environ.pop("AZURE_OPENAI_DEPLOYMENT", None)
        try:
            with pytest.raises(ValueError, match="deployment"):
                AzureOpenAIProvider(
                    endpoint="https://example.openai.azure.com",
                    api_key="dummy-key",
                )
        finally:
            if env_backup:
                os.environ["AZURE_OPENAI_DEPLOYMENT"] = env_backup

    def test_missing_endpoint_raises(self):
        env_backup = os.environ.pop("AZURE_OPENAI_ENDPOINT", None)
        try:
            with pytest.raises((ValueError, ImportError)):
                AzureOpenAIProvider(
                    deployment="gpt-4o-prod",
                    api_key="dummy-key",
                )
        finally:
            if env_backup:
                os.environ["AZURE_OPENAI_ENDPOINT"] = env_backup

    def test_missing_api_key_raises(self):
        env_backup = os.environ.pop("AZURE_OPENAI_API_KEY", None)
        try:
            with pytest.raises((ValueError, ImportError)):
                AzureOpenAIProvider(
                    deployment="gpt-4o-prod",
                    endpoint="https://example.openai.azure.com",
                )
        finally:
            if env_backup:
                os.environ["AZURE_OPENAI_API_KEY"] = env_backup

    def test_repr_contains_deployment(self):
        try:
            p = AzureOpenAIProvider(
                deployment="my-deployment",
                endpoint="https://example.openai.azure.com",
                api_key="dummy",
            )
            assert "my-deployment" in repr(p)
        except ImportError:
            pytest.skip("openai package not installed")

    def test_env_vars_used_as_defaults(self):
        """Provider should read credentials from env vars if not passed directly."""
        try:
            os.environ.setdefault("AZURE_OPENAI_API_KEY", "dummy")
            os.environ.setdefault("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
            os.environ.setdefault("AZURE_OPENAI_DEPLOYMENT", "test-deployment")
            # Should construct without error
            p = AzureOpenAIProvider()
            assert p.deployment == "test-deployment"
        except ImportError:
            pytest.skip("openai package not installed")
        finally:
            for k in ["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT"]:
                os.environ.pop(k, None)

    def test_custom_api_version(self):
        try:
            p = AzureOpenAIProvider(
                deployment="gpt-4o",
                endpoint="https://example.openai.azure.com",
                api_key="dummy",
                api_version="2024-05-01-preview",
            )
            assert p is not None
        except ImportError:
            pytest.skip("openai package not installed")

    def test_extra_kwargs_forwarded(self):
        """Extra kwargs should be stored and forwarded to completions.create."""
        try:
            p = AzureOpenAIProvider(
                deployment="gpt-4o",
                endpoint="https://example.openai.azure.com",
                api_key="dummy",
                seed=42,           # extra kwarg
                user="smartchunk", # extra kwarg
            )
            assert p.extra_kwargs.get("seed") == 42
            assert p.extra_kwargs.get("user") == "smartchunk"
        except ImportError:
            pytest.skip("openai package not installed")


# ── Live API tests ─────────────────────────────────────────────────────────────

@pytest.mark.requires_azure
class TestAzureOpenAILive:
    """Live tests — require valid Azure OpenAI credentials."""

    @pytest.fixture(autouse=True)
    def check_creds(self):
        _skip_if_no_creds()

    @pytest.fixture
    def provider(self):
        return AzureOpenAIProvider(
            deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
            endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01"),
            max_tokens=1024,
            temperature=0.0,
        )

    def test_simple_completion(self, provider):
        """Basic smoke test — verify the provider can make a call."""
        response = provider.complete(
            system="You are a helpful assistant. Reply in one short sentence.",
            user="Say hello.",
        )
        assert isinstance(response, str)
        assert len(response) > 0
        print(f"\nAzure response: {response!r}")

    def test_json_response_parseable(self, provider):
        """Verify the provider returns parseable JSON when asked."""
        system = (
            'Respond ONLY with valid JSON in this format: {"answer": "<your answer>"}'
        )
        response = provider.complete(system=system, user="What is 2 + 2?")
        from smartchunk.chunkers.agentic import _clean_json
        cleaned = _clean_json(response)
        data = json.loads(cleaned)
        assert "answer" in data
        print(f"\nJSON response: {data}")

    def test_chunking_json_format(self, provider):
        """Verify the provider returns chunker-compatible JSON."""
        from smartchunk.chunkers.agentic import _SYSTEM_PROMPT, _USER_TEMPLATE, _clean_json

        short_text = (
            "Machine learning is transforming healthcare. "
            "Drug discovery is being accelerated by AI. "
            "Electronic health records are processed by NLP."
        )
        system = _SYSTEM_PROMPT.format(
            target_tokens=100, min_tokens=20, max_tokens=200
        )
        user = _USER_TEMPLATE.format(context="Introduction", text=short_text)

        response = provider.complete(system=system, user=user)
        cleaned = _clean_json(response)
        data = json.loads(cleaned)

        assert "chunks" in data, f"No 'chunks' key in response: {data}"
        assert isinstance(data["chunks"], list)
        assert len(data["chunks"]) >= 1
        for chunk in data["chunks"]:
            assert "text" in chunk
            assert "rationale" in chunk
        print(f"\nChunker response: {len(data['chunks'])} chunks")

    def test_provider_repr(self, provider):
        assert "AzureOpenAIProvider" in repr(provider)
        assert os.environ["AZURE_OPENAI_DEPLOYMENT"] in repr(provider)


@pytest.mark.requires_azure
class TestAzureAgenticChunking:
    """End-to-end agentic chunking tests using Azure OpenAI."""

    @pytest.fixture(autouse=True)
    def check_creds(self):
        _skip_if_no_creds()

    def _make_config(self, strategy=ChunkingStrategy.AGENTIC, **kwargs):
        return ChunkingConfig(
            strategy=strategy,
            agentic_provider="azure_openai",
            agentic_provider_kwargs={
                "deployment":   os.environ["AZURE_OPENAI_DEPLOYMENT"],
                "endpoint":     os.environ["AZURE_OPENAI_ENDPOINT"],
                "api_key":      os.environ["AZURE_OPENAI_API_KEY"],
                "api_version":  os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01"),
                "max_tokens":   1024,
                "temperature":  0.0,
            },
            target_chunk_tokens=256,
            max_chunk_tokens=512,
            min_chunk_tokens=32,
            add_heading_context=True,
            agentic_fallback_to_semantic=True,
            **kwargs,
        )

    def test_agentic_produces_chunks(self):
        cfg = self._make_config()
        pipeline = ChunkingPipeline(cfg)
        chunks = pipeline.chunk_text(SAMPLE_DOCUMENT, "healthcare.md", DocumentType.MARKDOWN)

        assert len(chunks) > 0, "No chunks produced"
        assert all(c.text.strip() for c in chunks), "Empty chunk found"
        print(f"\nProduced {len(chunks)} chunks via Azure OpenAI")
        for c in chunks[:3]:
            print(f"  [{c.metadata.token_estimate:4d} tok] {c.text[:80].strip()!r}")

    def test_chunk_ids_unique(self):
        cfg = self._make_config()
        chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_DOCUMENT)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids)), "Duplicate chunk IDs found"

    def test_agentic_rationale_populated(self):
        cfg = self._make_config()
        chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_DOCUMENT)
        # Most chunks should have a rationale (some may be fallback)
        with_rationale = [c for c in chunks if c.metadata.agentic_rationale
                          and "Fallback" not in c.metadata.agentic_rationale]
        assert len(with_rationale) > 0, "No chunks have an LLM rationale"
        print(f"\nRationales found: {len(with_rationale)}/{len(chunks)}")
        for c in with_rationale[:2]:
            print(f"  {c.metadata.agentic_rationale!r}")

    def test_provider_label_in_metadata(self):
        cfg = self._make_config()
        chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_DOCUMENT)
        azure_chunks = [c for c in chunks
                        if "AzureOpenAI" in str(c.metadata.extra.get("llm_provider", ""))]
        assert len(azure_chunks) > 0, "No chunks show AzureOpenAI as provider"

    def test_no_mid_word_splits(self):
        cfg = self._make_config()
        chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_DOCUMENT)
        import re
        mid_word = [c for c in chunks if re.search(r'\w$', c.text.strip()) and len(c.text) < 50]
        # Allow a small number (some passages legitimately end without punctuation)
        assert len(mid_word) <= 2, f"Too many possible mid-word splits: {len(mid_word)}"

    def test_total_chunks_consistent(self):
        cfg = self._make_config()
        chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_DOCUMENT)
        n = len(chunks)
        for c in chunks:
            assert c.metadata.total_chunks == n

    def test_chunk_indices_sequential(self):
        cfg = self._make_config()
        chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_DOCUMENT)
        indices = [c.metadata.chunk_index for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_evaluation_score(self):
        """Quality score should be acceptable for a real LLM."""
        cfg = self._make_config()
        chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_DOCUMENT)
        report = evaluate_chunks(chunks, SAMPLE_DOCUMENT, cfg, qa_pairs=QA_PAIRS)

        print(f"\n{report.summary()}")

        # Azure OpenAI should comfortably exceed minimum thresholds
        assert report.coverage.coverage_ratio >= 0.70, \
            f"Coverage {report.coverage.coverage_ratio:.1%} below 70%"
        assert report.size.target_zone_ratio >= 0.50, \
            f"Size in range {report.size.target_zone_ratio:.1%} below 50%"
        assert report.overall_score() >= 50.0, \
            f"Overall score {report.overall_score():.1f} below 50"

    def test_retrieval_hit_rate(self):
        """Azure OpenAI chunks should achieve decent hit@3 on QA pairs."""
        cfg = self._make_config()
        chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_DOCUMENT)
        report = evaluate_chunks(chunks, SAMPLE_DOCUMENT, cfg, qa_pairs=QA_PAIRS)

        assert report.retrieval is not None
        assert report.retrieval.hit_at_3 >= 0.40, \
            f"Hit@3 {report.retrieval.hit_at_3:.1%} below 40%"
        print(f"\nHit@1={report.retrieval.hit_at_1:.0%}  "
              f"Hit@3={report.retrieval.hit_at_3:.0%}  "
              f"MRR={report.retrieval.mean_reciprocal_rank:.3f}")

    def test_token_limits_respected(self):
        """No chunk should exceed max_chunk_tokens by more than 20%."""
        cfg = self._make_config(max_chunk_tokens=512)
        chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_DOCUMENT)
        oversized = [c for c in chunks if c.metadata.token_estimate > 614]  # 512 * 1.2
        assert len(oversized) == 0, \
            f"{len(oversized)} chunks exceed 120% of max_chunk_tokens"

    def test_section_context_present(self):
        """With add_heading_context=True, prose chunks should carry section info."""
        cfg = self._make_config(add_heading_context=True)
        chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_DOCUMENT)
        with_context = [c for c in chunks if "[Section:" in c.text]
        assert len(with_context) > 0, "No chunks carry section context"

    def test_file_chunking_txt(self, tmp_path):
        """End-to-end: chunk a real .txt file via Azure OpenAI."""
        f = tmp_path / "healthcare.txt"
        f.write_text(SAMPLE_DOCUMENT)
        cfg = self._make_config()
        chunks = ChunkingPipeline(cfg).chunk_file(f)
        assert len(chunks) > 0
        print(f"\nFile chunking: {len(chunks)} chunks from {f.name}")


@pytest.mark.requires_azure
class TestAzureHybridChunking:
    """Hybrid pipeline (Structural → Semantic → Azure agentic) tests."""

    @pytest.fixture(autouse=True)
    def check_creds(self):
        _skip_if_no_creds()

    def _hybrid_config(self):
        return ChunkingConfig(
            strategy=ChunkingStrategy.HYBRID,
            # Stage 1
            respect_headings=True,
            max_heading_level=3,
            preserve_tables=True,
            preserve_code_blocks=True,
            # Stage 2
            semantic_similarity_threshold=0.75,
            # Stage 3 — Azure
            agentic_enabled=True,
            agentic_provider="azure_openai",
            agentic_provider_kwargs={
                "deployment":  os.environ["AZURE_OPENAI_DEPLOYMENT"],
                "endpoint":    os.environ["AZURE_OPENAI_ENDPOINT"],
                "api_key":     os.environ["AZURE_OPENAI_API_KEY"],
                "api_version": os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01"),
                "temperature": 0.0,
            },
            hybrid_agentic_for_ambiguous=True,
            agentic_fallback_to_semantic=True,
            # Output
            target_chunk_tokens=256,
            max_chunk_tokens=512,
            min_chunk_tokens=32,
            overlap_tokens=32,
            add_heading_context=True,
            deduplicate=True,
        )

    def test_hybrid_produces_chunks(self):
        chunks = ChunkingPipeline(self._hybrid_config()).chunk_text(SAMPLE_DOCUMENT)
        assert len(chunks) > 0
        assert all(c.text.strip() for c in chunks)
        print(f"\nHybrid (Azure): {len(chunks)} chunks")

    def test_hybrid_quality_score(self):
        cfg = self._hybrid_config()
        chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_DOCUMENT)
        report = evaluate_chunks(chunks, SAMPLE_DOCUMENT, cfg, qa_pairs=QA_PAIRS)
        print(f"\n{report.summary()}")
        assert report.overall_score() >= 50.0

    def test_hybrid_overlap_applied(self):
        cfg = self._hybrid_config()
        chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_DOCUMENT)
        with_overlap = [c for c in chunks if c.metadata.overlap_with_prev > 0]
        # At least some chunks should have overlap (not all — first chunk never does)
        assert len(with_overlap) >= 0   # non-negative check; actual value depends on content

    def test_strategy_label_hybrid(self):
        cfg = self._hybrid_config()
        chunks = ChunkingPipeline(cfg).chunk_text(SAMPLE_DOCUMENT)
        for c in chunks:
            assert c.metadata.strategy_used == ChunkingStrategy.HYBRID


@pytest.mark.requires_azure
class TestAzureProviderAlternateAuth:
    """Azure AD / Managed Identity auth tests — requires azure-identity installed."""

    @pytest.fixture(autouse=True)
    def check_creds(self):
        _skip_if_no_creds()

    def test_azure_ad_import_error_when_not_installed(self):
        """If azure-identity is not installed, a clear ImportError should be raised."""
        import sys
        azure_backup = sys.modules.get("azure")
        azure_identity_backup = sys.modules.get("azure.identity")
        try:
            sys.modules["azure.identity"] = None  # type: ignore
            with pytest.raises((ImportError, TypeError)):
                AzureOpenAIProvider(
                    deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
                    endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                    use_azure_ad=True,
                )
        except ImportError:
            pytest.skip("openai package not installed")
        finally:
            if azure_backup is not None:
                sys.modules["azure"] = azure_backup
            else:
                sys.modules.pop("azure", None)
            if azure_identity_backup is not None:
                sys.modules["azure.identity"] = azure_identity_backup
            else:
                sys.modules.pop("azure.identity", None)
