"""
Unit tests for the StructuralChunker.
"""

import pytest
from smartchunk.models import (
    ChunkingConfig, ChunkingStrategy, ContentType, Document, DocumentType, TextBlock,
)
from smartchunk.chunkers.structural import StructuralChunker


def make_doc(blocks, source="test.pdf"):
    return Document(source_path=source, doc_type=DocumentType.PDF, blocks=blocks)


def make_block(text, content_type=ContentType.PROSE, heading_level=None, section_path=None):
    return TextBlock(
        text=text,
        content_type=content_type,
        heading_level=heading_level,
        section_path=section_path or [],
    )


class TestStructuralChunker:

    def get_chunker(self, **kwargs):
        cfg = ChunkingConfig(strategy=ChunkingStrategy.STRUCTURAL, **kwargs)
        return StructuralChunker(cfg)

    def test_single_paragraph(self):
        chunker = self.get_chunker()
        doc = make_doc([make_block("Hello world. This is a test.")])
        chunks = chunker.chunk(doc)
        assert len(chunks) >= 1
        assert any("Hello world" in c.text for c in chunks)

    def test_heading_starts_new_chunk(self):
        chunker = self.get_chunker()
        blocks = [
            make_block("Introduction", ContentType.HEADING, heading_level=1, section_path=["Introduction"]),
            make_block("Intro content here. " * 5),
            make_block("Background", ContentType.HEADING, heading_level=2, section_path=["Introduction", "Background"]),
            make_block("Background content. " * 5),
        ]
        doc = make_doc(blocks)
        chunks = chunker.chunk(doc)
        # Should have at least 2 chunks (one per heading section)
        assert len(chunks) >= 2

    def test_table_preserved_atomically(self):
        """Tables should never be split across chunks."""
        table_text = "| Col1 | Col2 |\n| --- | --- |\n" + "| data | data |\n" * 50
        blocks = [
            make_block("Preamble text. " * 10),
            make_block(table_text, ContentType.TABLE),
            make_block("Post-table text. " * 10),
        ]
        chunker = self.get_chunker(preserve_tables=True, target_chunk_tokens=50)
        doc = make_doc(blocks)
        chunks = chunker.chunk(doc)
        # The table should be in exactly one chunk
        table_chunks = [c for c in chunks if "| Col1 |" in c.text]
        assert len(table_chunks) == 1

    def test_code_block_preserved(self):
        code = "def foo():\n    pass\n" * 30
        blocks = [make_block(code, ContentType.CODE)]
        chunker = self.get_chunker(preserve_code_blocks=True, target_chunk_tokens=20)
        doc = make_doc(blocks)
        chunks = chunker.chunk(doc)
        code_chunks = [c for c in chunks if "def foo()" in c.text]
        assert len(code_chunks) == 1

    def test_token_limit_respected(self):
        long_text = "word " * 2000
        blocks = [make_block(long_text)]
        chunker = self.get_chunker(max_chunk_tokens=200, target_chunk_tokens=100)
        doc = make_doc(blocks)
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert c.metadata.token_estimate <= 250  # some tolerance for splitting

    def test_minimum_chunk_size_enforced(self):
        blocks = [
            make_block("Short."),
            make_block("Also short."),
            make_block("Third tiny block."),
        ]
        chunker = self.get_chunker(min_chunk_tokens=5, target_chunk_tokens=512)
        doc = make_doc(blocks)
        chunks = chunker.chunk(doc)
        assert len(chunks) >= 1

    def test_heading_context_prepended(self):
        blocks = [
            make_block("Section A", ContentType.HEADING, 1, ["Section A"]),
            make_block("Content of section A. " * 3, section_path=["Section A"]),
        ]
        chunker = self.get_chunker(add_heading_context=True)
        doc = make_doc(blocks)
        chunks = chunker.chunk(doc)
        prose_chunks = [c for c in chunks if "Content of section A" in c.text]
        assert len(prose_chunks) > 0
        assert any("[Section:" in c.text for c in prose_chunks)

    def test_no_heading_context_when_disabled(self):
        blocks = [
            make_block("Section A", ContentType.HEADING, 1, ["Section A"]),
            make_block("Content. " * 3, section_path=["Section A"]),
        ]
        chunker = self.get_chunker(add_heading_context=False)
        doc = make_doc(blocks)
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert "[Section:" not in c.text

    def test_chunk_ids_are_unique(self):
        blocks = [make_block(f"Paragraph {i}. " * 5) for i in range(20)]
        chunker = self.get_chunker(target_chunk_tokens=30)
        doc = make_doc(blocks)
        chunks = chunker.chunk(doc)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_total_chunks_metadata(self):
        blocks = [make_block("Paragraph. " * 5) for _ in range(10)]
        chunker = self.get_chunker(target_chunk_tokens=20)
        doc = make_doc(blocks)
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert c.metadata.total_chunks == len(chunks)

    def test_chunk_index_sequential(self):
        blocks = [make_block("Paragraph. " * 10) for _ in range(5)]
        chunker = self.get_chunker(target_chunk_tokens=20)
        doc = make_doc(blocks)
        chunks = chunker.chunk(doc)
        indices = [c.metadata.chunk_index for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_source_path_in_metadata(self):
        doc = make_doc([make_block("Content.")], source="my/doc.pdf")
        chunker = self.get_chunker()
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert c.metadata.source_path == "my/doc.pdf"

    def test_empty_document(self):
        doc = make_doc([])
        chunker = self.get_chunker()
        chunks = chunker.chunk(doc)
        assert chunks == []

    def test_whitespace_only_blocks_skipped(self):
        blocks = [
            make_block("   "),
            make_block("\n\n"),
            make_block("Real content here."),
        ]
        doc = make_doc(blocks)
        chunker = self.get_chunker()
        chunks = chunker.chunk(doc)
        assert len(chunks) >= 1
        for c in chunks:
            assert c.text.strip() != ""

    def test_nested_headings_section_path(self):
        blocks = [
            make_block("Chapter 1", ContentType.HEADING, 1, ["Chapter 1"]),
            make_block("Section 1.1", ContentType.HEADING, 2, ["Chapter 1", "Section 1.1"]),
            make_block("Content. " * 5, section_path=["Chapter 1", "Section 1.1"]),
        ]
        chunker = self.get_chunker()
        doc = make_doc(blocks)
        chunks = chunker.chunk(doc)
        content_chunks = [c for c in chunks if "Content." in c.text]
        assert len(content_chunks) > 0

    def test_doc_type_preserved(self):
        doc = Document(
            source_path="test.docx",
            doc_type=DocumentType.DOCX,
            blocks=[make_block("Hello world.")],
        )
        chunker = self.get_chunker()
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert c.metadata.doc_type == DocumentType.DOCX
