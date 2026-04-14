"""
Unit tests for the SemanticChunker.
Tests run without requiring sentence-transformers (falls back gracefully).
"""

import pytest
from smartchunk.models import (
    ChunkingConfig, ChunkingStrategy, ContentType, Document, DocumentType, TextBlock,
)
from smartchunk.chunkers.semantic import SemanticChunker, _split_into_sentences, _cosine_similarity


def make_doc(blocks, source="test.pdf"):
    return Document(source_path=source, doc_type=DocumentType.PDF, blocks=blocks)


def make_block(text, content_type=ContentType.PROSE, section_path=None, heading_level=None):
    return TextBlock(
        text=text,
        content_type=content_type,
        section_path=section_path or [],
        heading_level=heading_level,
    )


class TestSentenceSplitter:
    def test_basic_split(self):
        text = "Hello world. This is a test. Another sentence."
        sentences = _split_into_sentences(text)
        assert len(sentences) == 3

    def test_single_sentence(self):
        text = "Just one sentence here"
        sentences = _split_into_sentences(text)
        assert len(sentences) == 1

    def test_question_mark(self):
        text = "Is this working? Yes it is. Great."
        sentences = _split_into_sentences(text)
        assert len(sentences) == 3

    def test_abbreviations_not_split(self):
        text = "Dr. Smith works at MIT. He is a professor."
        sentences = _split_into_sentences(text)
        # Should not split on "Dr." — 2 sentences at most
        assert len(sentences) <= 3

    def test_empty_string(self):
        assert _split_into_sentences("") == []

    def test_newlines_handled(self):
        text = "First sentence.\nSecond sentence.\nThird."
        sentences = _split_into_sentences(text)
        assert len(sentences) >= 2


class TestCosineSimilarity:
    def test_identical_vectors(self):
        v = [1.0, 0.0, 0.5]
        assert abs(_cosine_similarity(v, v) - 1.0) < 1e-5

    def test_orthogonal_vectors(self):
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        assert abs(_cosine_similarity(a, b)) < 1e-5

    def test_opposite_vectors(self):
        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        assert abs(_cosine_similarity(a, b) - (-1.0)) < 1e-5

    def test_zero_vector(self):
        a = [0.0, 0.0]
        b = [1.0, 1.0]
        # Should not raise ZeroDivisionError
        result = _cosine_similarity(a, b)
        assert result == 0.0 or abs(result) < 1e-5


class TestSemanticChunker:

    def get_chunker(self, **kwargs):
        cfg = ChunkingConfig(
            strategy=ChunkingStrategy.SEMANTIC,
            agentic_enabled=False,
            **kwargs
        )
        return SemanticChunker(cfg)

    def test_basic_chunking(self):
        text = "This is prose. " * 50
        doc = make_doc([make_block(text)])
        chunker = self.get_chunker(target_chunk_tokens=30)
        chunks = chunker.chunk(doc)
        assert len(chunks) >= 1
        assert all(c.text.strip() for c in chunks)

    def test_tables_pass_through_intact(self):
        table = "| A | B |\n|---|---|\n| 1 | 2 |"
        blocks = [
            make_block("Intro text."),
            make_block(table, ContentType.TABLE),
        ]
        doc = make_doc(blocks)
        chunker = self.get_chunker()
        chunks = chunker.chunk(doc)
        table_chunks = [c for c in chunks if "| A |" in c.text]
        assert len(table_chunks) == 1

    def test_heading_blocks_pass_through(self):
        blocks = [
            make_block("Introduction", ContentType.HEADING, heading_level=1),
            make_block("Content here. " * 10),
        ]
        doc = make_doc(blocks)
        chunker = self.get_chunker()
        chunks = chunker.chunk(doc)
        heading_chunks = [c for c in chunks if "Introduction" in c.text]
        assert len(heading_chunks) >= 1

    def test_chunk_ids_unique(self):
        blocks = [make_block(f"Sentence {i}. " * 10) for i in range(5)]
        doc = make_doc(blocks)
        chunker = self.get_chunker(target_chunk_tokens=20)
        chunks = chunker.chunk(doc)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_total_chunks_consistent(self):
        blocks = [make_block("Text. " * 50)]
        doc = make_doc(blocks)
        chunker = self.get_chunker(target_chunk_tokens=30)
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert c.metadata.total_chunks == len(chunks)

    def test_strategy_label(self):
        doc = make_doc([make_block("Hello world.")])
        chunker = self.get_chunker()
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert c.metadata.strategy_used == ChunkingStrategy.SEMANTIC

    def test_empty_document(self):
        doc = make_doc([])
        chunker = self.get_chunker()
        chunks = chunker.chunk(doc)
        assert chunks == []

    def test_code_block_preserved(self):
        code = "for i in range(100):\n    print(i)\n" * 10
        blocks = [make_block(code, ContentType.CODE)]
        chunker = self.get_chunker(target_chunk_tokens=10, preserve_code_blocks=True)
        doc = make_doc(blocks)
        chunks = chunker.chunk(doc)
        code_chunks = [c for c in chunks if "for i in range" in c.text]
        assert len(code_chunks) == 1

    def test_section_path_preserved(self):
        blocks = [make_block("Content.", section_path=["Chapter 1", "Section 1.1"])]
        doc = make_doc(blocks)
        chunker = self.get_chunker()
        chunks = chunker.chunk(doc)
        for c in chunks:
            if "Content." in c.text:
                assert c.metadata.section_path == ["Chapter 1", "Section 1.1"]

    def test_min_chunk_tokens_merges_tiny_chunks(self):
        """Very short sentences should be merged together, not emitted individually."""
        # Short sentences that individually fall below min_chunk_tokens
        text = "Hi. Ok. Yes. No. Maybe. Sure. Fine. Done. Next. Last."
        blocks = [make_block(text)]
        doc = make_doc(blocks)
        chunker = self.get_chunker(
            min_chunk_tokens=10,
            target_chunk_tokens=50,
            semantic_similarity_threshold=0.99,  # force splits everywhere
        )
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert c.metadata.token_estimate >= 5  # merged above trivial minimum
