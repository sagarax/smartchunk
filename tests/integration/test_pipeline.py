"""
Integration tests for ChunkingPipeline — using in-memory text documents
so no file I/O or external models are required for CI.
"""

import pytest
from smartchunk import ChunkingPipeline, ChunkingConfig, ChunkingStrategy
from smartchunk.models import DocumentType


SAMPLE_MARKDOWN = """
# Introduction

This document covers the basics of machine learning. Machine learning is a subset of artificial
intelligence that focuses on building systems that learn from data. In the following sections we
will explore the core concepts.

## Supervised Learning

Supervised learning is the most common type of machine learning. In supervised learning, the
algorithm is trained on labeled data, meaning the correct output is known for each training example.
Common algorithms include linear regression, decision trees, and neural networks.

### Linear Regression

Linear regression is used to predict a continuous output variable based on one or more input
features. The model assumes a linear relationship between the inputs and the output. It minimizes
the sum of squared residuals to find the best-fitting line.

### Decision Trees

Decision trees split the data recursively based on feature values to create a tree-like model.
Each internal node represents a test on a feature, each branch represents an outcome of the test,
and each leaf node represents a class label or value.

## Unsupervised Learning

Unsupervised learning deals with unlabeled data. The goal is to find hidden patterns or intrinsic
structures in input data. Examples include k-means clustering, hierarchical clustering, and
principal component analysis (PCA).

### Clustering

Clustering algorithms group data points together based on their similarity. K-means partitions
data into k clusters. Each cluster is characterized by its centroid. The algorithm iterates to
minimize within-cluster variance.

## Model Evaluation

Evaluating a machine learning model is crucial. Common metrics include accuracy, precision,
recall, F1 score, and area under the ROC curve (AUC-ROC). For regression tasks, mean squared
error (MSE) and mean absolute error (MAE) are widely used.

# Conclusion

Machine learning has transformed many industries including healthcare, finance, and transportation.
As data availability increases and compute becomes cheaper, the field continues to evolve rapidly.
""".strip()


SAMPLE_WITH_TABLE = """
# Product Comparison

Below is a comparison of our three product tiers.

| Feature        | Basic | Pro    | Enterprise |
|----------------|-------|--------|------------|
| Users          | 1     | 10     | Unlimited  |
| Storage        | 5 GB  | 50 GB  | 1 TB       |
| Support        | Email | Chat   | Dedicated  |
| Price/month    | $9    | $49    | Custom     |

For most small teams, the Pro tier offers the best value. Large organizations with custom
compliance requirements should contact sales for Enterprise pricing.

# Technical Specifications

The platform is built on a microservices architecture. Each service is independently deployable
and scales horizontally. The API supports REST and GraphQL interfaces.
""".strip()


class TestPipelineWithText:
    """Integration tests using chunk_text() — no file I/O needed."""

    def _pipeline(self, strategy=ChunkingStrategy.STRUCTURAL, **kwargs):
        cfg = ChunkingConfig(
            strategy=strategy,
            agentic_enabled=False,
            add_heading_context=True,
            **kwargs
        )
        return ChunkingPipeline(cfg)

    def test_structural_basic(self):
        pipeline = self._pipeline(ChunkingStrategy.STRUCTURAL)
        chunks = pipeline.chunk_text(SAMPLE_MARKDOWN, "ml_intro.md", DocumentType.MARKDOWN)
        assert len(chunks) > 0
        assert all(c.text.strip() for c in chunks)

    def test_structural_heading_sections(self):
        pipeline = self._pipeline(ChunkingStrategy.STRUCTURAL, target_chunk_tokens=300)
        chunks = pipeline.chunk_text(SAMPLE_MARKDOWN)
        # Should have multiple chunks corresponding to sections
        assert len(chunks) >= 3

    def test_structural_with_table(self):
        """Table should be in a single chunk, not split."""
        pipeline = self._pipeline(
            ChunkingStrategy.STRUCTURAL,
            preserve_tables=True,
            target_chunk_tokens=50,
        )
        chunks = pipeline.chunk_text(SAMPLE_WITH_TABLE)
        table_chunks = [c for c in chunks if "| Feature" in c.text]
        assert len(table_chunks) == 1

    def test_no_empty_chunks(self):
        pipeline = self._pipeline(ChunkingStrategy.STRUCTURAL)
        chunks = pipeline.chunk_text(SAMPLE_MARKDOWN)
        for c in chunks:
            assert c.text.strip() != ""
            assert c.metadata.char_count > 0

    def test_all_chunks_have_ids(self):
        pipeline = self._pipeline()
        chunks = pipeline.chunk_text(SAMPLE_MARKDOWN)
        for c in chunks:
            assert c.chunk_id
            assert len(c.chunk_id) > 0

    def test_chunk_indices_are_sequential(self):
        pipeline = self._pipeline(target_chunk_tokens=100)
        chunks = pipeline.chunk_text(SAMPLE_MARKDOWN)
        for i, c in enumerate(chunks):
            assert c.metadata.chunk_index == i

    def test_total_chunks_consistent(self):
        pipeline = self._pipeline(target_chunk_tokens=100)
        chunks = pipeline.chunk_text(SAMPLE_MARKDOWN)
        n = len(chunks)
        for c in chunks:
            assert c.metadata.total_chunks == n

    def test_source_path_in_metadata(self):
        pipeline = self._pipeline()
        chunks = pipeline.chunk_text(SAMPLE_MARKDOWN, source_name="my_doc.md")
        for c in chunks:
            assert c.metadata.source_path == "my_doc.md"

    def test_section_context_prepended(self):
        pipeline = self._pipeline(add_heading_context=True)
        chunks = pipeline.chunk_text(SAMPLE_MARKDOWN)
        # At least some chunks should have section context
        context_chunks = [c for c in chunks if "[Section:" in c.text]
        assert len(context_chunks) > 0

    def test_semantic_strategy(self):
        pipeline = self._pipeline(
            ChunkingStrategy.SEMANTIC,
            target_chunk_tokens=100,
        )
        chunks = pipeline.chunk_text(SAMPLE_MARKDOWN)
        assert len(chunks) > 0
        assert all(c.text.strip() for c in chunks)

    def test_hybrid_strategy_structural_first(self):
        pipeline = self._pipeline(
            ChunkingStrategy.HYBRID,
            target_chunk_tokens=200,
            hybrid_agentic_for_ambiguous=False,  # no LLM in tests
        )
        chunks = pipeline.chunk_text(SAMPLE_MARKDOWN)
        assert len(chunks) > 0

    def test_empty_text(self):
        pipeline = self._pipeline()
        chunks = pipeline.chunk_text("")
        assert chunks == [] or all(not c.text.strip() for c in chunks)

    def test_single_sentence(self):
        pipeline = self._pipeline()
        chunks = pipeline.chunk_text("Just one sentence.")
        assert len(chunks) >= 1

    def test_large_document(self):
        """Should not crash or hang on a larger doc."""
        large = (SAMPLE_MARKDOWN + "\n\n") * 5
        pipeline = self._pipeline(target_chunk_tokens=200)
        chunks = pipeline.chunk_text(large)
        assert len(chunks) > 5

    def test_max_chunk_tokens_not_exceeded(self):
        pipeline = self._pipeline(
            target_chunk_tokens=100,
            max_chunk_tokens=200,
        )
        chunks = pipeline.chunk_text(SAMPLE_MARKDOWN)
        for c in chunks:
            # Allow 20% overage for atomic blocks (tables, code)
            assert c.metadata.token_estimate <= 240, (
                f"Chunk exceeds max: {c.metadata.token_estimate} tokens — {c.text[:100]!r}"
            )

    def test_chunk_text_default_source_name(self):
        pipeline = self._pipeline()
        chunks = pipeline.chunk_text("Hello world.")
        assert chunks[0].metadata.source_path == "<inline>"

    def test_doc_type_text(self):
        pipeline = self._pipeline()
        chunks = pipeline.chunk_text("Hello.", doc_type=DocumentType.TXT)
        for c in chunks:
            assert c.metadata.doc_type == DocumentType.TXT


class TestPipelineFileHandling:
    """Tests that require file existence — skipped if files not present."""

    def test_unsupported_extension_raises(self, tmp_path):
        f = tmp_path / "doc.xyz"
        f.write_text("content")
        pipeline = ChunkingPipeline()
        with pytest.raises(ValueError, match="Unsupported file type"):
            pipeline.chunk_file(f)

    def test_missing_file_raises(self):
        pipeline = ChunkingPipeline()
        with pytest.raises(FileNotFoundError):
            pipeline.chunk_file("/nonexistent/path/doc.pdf")

    def test_txt_file(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text(SAMPLE_MARKDOWN)
        pipeline = ChunkingPipeline(ChunkingConfig(agentic_enabled=False))
        chunks = pipeline.chunk_file(f)
        assert len(chunks) > 0

    def test_md_file(self, tmp_path):
        f = tmp_path / "test.md"
        f.write_text(SAMPLE_MARKDOWN)
        pipeline = ChunkingPipeline(ChunkingConfig(agentic_enabled=False))
        chunks = pipeline.chunk_file(f)
        assert len(chunks) > 0
