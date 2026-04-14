"""
Unit tests for core models and token counting utilities.
"""

import pytest
from smartchunk.models import (
    Chunk, ChunkingConfig, ChunkingStrategy, ChunkMetadata,
    ContentType, Document, DocumentType, TextBlock, BoundingBox,
)
from smartchunk.utils.token_counter import (
    count_tokens, truncate_to_tokens, split_at_token_boundary,
)


# ── Token Counter ──────────────────────────────────────────────────────────────

class TestTokenCounter:
    def test_count_tokens_basic(self):
        text = "Hello, world!"
        tokens = count_tokens(text)
        assert tokens > 0
        assert isinstance(tokens, int)

    def test_count_tokens_empty(self):
        assert count_tokens("") >= 0

    def test_count_tokens_long_text(self):
        text = "The quick brown fox jumps over the lazy dog. " * 100
        tokens = count_tokens(text)
        assert tokens > 100

    def test_count_tokens_consistent(self):
        text = "consistent measurement"
        assert count_tokens(text) == count_tokens(text)

    def test_truncate_to_tokens_short(self):
        text = "short text"
        result = truncate_to_tokens(text, max_tokens=512)
        assert result == text

    def test_truncate_to_tokens_long(self):
        text = "word " * 1000
        result = truncate_to_tokens(text, max_tokens=100)
        assert count_tokens(result) <= 110  # small tolerance for tokenizer boundaries

    def test_split_at_token_boundary_no_split_needed(self):
        text = "This is a short text."
        parts = split_at_token_boundary(text, max_tokens=512)
        assert len(parts) == 1
        assert parts[0] == text

    def test_split_at_token_boundary_splits(self):
        text = "sentence. " * 200
        parts = split_at_token_boundary(text, max_tokens=50)
        assert len(parts) > 1
        for part in parts:
            assert count_tokens(part) <= 60  # small tolerance

    def test_split_at_token_boundary_overlap(self):
        text = "word " * 200
        parts_no_overlap = split_at_token_boundary(text, max_tokens=50, overlap_tokens=0)
        parts_with_overlap = split_at_token_boundary(text, max_tokens=50, overlap_tokens=10)
        # With overlap, more chunks expected (each is slightly shorter net)
        assert len(parts_with_overlap) >= len(parts_no_overlap)

    def test_split_reconstructs_content(self):
        text = "The quick brown fox. " * 100
        parts = split_at_token_boundary(text, max_tokens=30, overlap_tokens=0)
        reconstructed = "".join(parts)
        assert len(reconstructed) == len(text)


# ── Data Models ────────────────────────────────────────────────────────────────

class TestChunkingConfig:
    def test_defaults(self):
        cfg = ChunkingConfig()
        assert cfg.strategy == ChunkingStrategy.HYBRID
        assert cfg.target_chunk_tokens == 512
        assert cfg.max_chunk_tokens >= cfg.target_chunk_tokens
        assert cfg.min_chunk_tokens > 0
        assert cfg.overlap_tokens >= 0

    def test_tokens_to_chars(self):
        cfg = ChunkingConfig()
        assert cfg.tokens_to_chars(100) == 400

    def test_custom_config(self):
        cfg = ChunkingConfig(
            strategy=ChunkingStrategy.SEMANTIC,
            target_chunk_tokens=256,
            semantic_similarity_threshold=0.8,
        )
        assert cfg.strategy == ChunkingStrategy.SEMANTIC
        assert cfg.target_chunk_tokens == 256
        assert cfg.semantic_similarity_threshold == 0.8


class TestTextBlock:
    def test_basic_creation(self):
        block = TextBlock(text="Hello world", content_type=ContentType.PROSE)
        assert block.text == "Hello world"
        assert block.content_type == ContentType.PROSE
        assert block.heading_level is None
        assert block.section_path == []

    def test_heading_block(self):
        block = TextBlock(
            text="Introduction",
            content_type=ContentType.HEADING,
            heading_level=1,
            section_path=["Introduction"],
        )
        assert block.heading_level == 1

    def test_table_block(self):
        rows = [["Name", "Age"], ["Alice", "30"]]
        block = TextBlock(
            text="| Name | Age |\n| Alice | 30 |",
            content_type=ContentType.TABLE,
            table_data=rows,
        )
        assert block.table_data == rows


class TestDocument:
    def test_full_text_concatenation(self):
        blocks = [
            TextBlock(text="First paragraph.", content_type=ContentType.PROSE),
            TextBlock(text="Second paragraph.", content_type=ContentType.PROSE),
        ]
        doc = Document(source_path="test.pdf", doc_type=DocumentType.PDF, blocks=blocks)
        assert "First paragraph." in doc.full_text
        assert "Second paragraph." in doc.full_text

    def test_empty_blocks_skipped(self):
        blocks = [
            TextBlock(text="Real content", content_type=ContentType.PROSE),
            TextBlock(text="   ", content_type=ContentType.PROSE),
        ]
        doc = Document(source_path="test.txt", doc_type=DocumentType.TXT, blocks=blocks)
        assert doc.full_text.strip() == "Real content"


class TestChunk:
    def _make_chunk(self, text="sample chunk text", idx=0):
        meta = ChunkMetadata(
            source_path="test.pdf",
            doc_type=DocumentType.PDF,
            chunk_index=idx,
            total_chunks=5,
            strategy_used=ChunkingStrategy.HYBRID,
            content_types=[ContentType.PROSE],
            section_path=["Introduction"],
            page_numbers=[1],
            bounding_boxes=[],
            heading_context="Introduction",
            char_count=len(text),
            token_estimate=count_tokens(text),
        )
        return Chunk(chunk_id=f"test_{idx}", text=text, metadata=meta)

    def test_repr(self):
        chunk = self._make_chunk()
        r = repr(chunk)
        assert "test_0" in r
        assert "HYBRID" in r

    def test_metadata_integrity(self):
        chunk = self._make_chunk("hello world", 3)
        assert chunk.metadata.chunk_index == 3
        assert chunk.metadata.char_count == len("hello world")
        assert chunk.metadata.section_path == ["Introduction"]

    def test_no_embedding_by_default(self):
        chunk = self._make_chunk()
        assert chunk.embedding is None
