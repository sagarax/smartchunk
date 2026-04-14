"""
Structural Chunker — respects document hierarchy (headings, sections).

Strategy:
1. Walk TextBlocks in order.
2. On each heading block: start a new section.
3. Accumulate blocks within a section until token limit is reached.
4. Tables and code blocks are never split.
5. Over-long sections are further split by paragraph at token boundaries.
"""

from __future__ import annotations
import hashlib
import logging
from typing import List

from ..models import (
    Chunk, ChunkingConfig, ChunkingStrategy, ChunkMetadata,
    ContentType, Document, TextBlock,
)
from ..utils.token_counter import count_tokens, split_at_token_boundary

logger = logging.getLogger(__name__)


def _make_chunk_id(source: str, index: int, text: str) -> str:
    h = hashlib.sha1(f"{source}:{index}:{text[:80]}".encode()).hexdigest()[:12]
    return f"sc_{h}"


def _heading_context(section_path: List[str]) -> str:
    return " > ".join(section_path) if section_path else ""


class StructuralChunker:
    """
    Document-structure-aware chunker that respects heading hierarchy.
    Produces well-formed chunks whose boundaries align with the logical
    structure of the source document.
    """

    def __init__(self, config: ChunkingConfig):
        self.config = config

    def chunk(self, document: Document) -> List[Chunk]:
        cfg = self.config
        chunks: List[Chunk] = []
        chunk_index = 0

        # Group blocks into sections separated by headings
        sections = self._split_into_sections(document.blocks)

        for section_heading, section_blocks in sections:
            section_chunks = self._chunk_section(
                section_heading, section_blocks, document, chunk_index
            )
            for c in section_chunks:
                # Fix total_chunks later
                chunks.append(c)
                chunk_index += 1

        # Back-fill total_chunks
        for c in chunks:
            c.metadata.total_chunks = len(chunks)

        return chunks

    def _split_into_sections(
        self, blocks: List[TextBlock]
    ) -> List[tuple[TextBlock | None, List[TextBlock]]]:
        """
        Split block list into (heading_block, content_blocks) pairs.
        A None heading means content before the first heading.
        """
        sections: List[tuple] = []
        current_heading = None
        current_blocks: List[TextBlock] = []

        for block in blocks:
            is_heading = (
                block.content_type == ContentType.HEADING
                and self.config.respect_headings
                and (block.heading_level or 99) <= self.config.max_heading_level
            )
            if is_heading:
                if current_blocks:
                    sections.append((current_heading, current_blocks))
                current_heading = block
                current_blocks = []
            else:
                current_blocks.append(block)

        if current_blocks or current_heading:
            sections.append((current_heading, current_blocks))

        return sections

    def _chunk_section(
        self,
        heading: TextBlock | None,
        blocks: List[TextBlock],
        doc: Document,
        start_index: int,
    ) -> List[Chunk]:
        cfg = self.config
        chunks: List[Chunk] = []
        pending_blocks: List[TextBlock] = []
        pending_tokens = 0

        if heading:
            # Include heading text as the opening of the first chunk
            pending_blocks.append(heading)
            pending_tokens += count_tokens(heading.text, cfg.tokenizer)

        def flush(pending: List[TextBlock]) -> Chunk | None:
            if not pending:
                return None
            text = self._blocks_to_text(pending)
            if not text.strip():
                return None
            tokens = count_tokens(text, cfg.tokenizer)
            if tokens < cfg.min_chunk_tokens:
                return None  # too small — caller will merge
            pages = sorted({b.page_number for b in pending if b.page_number})
            bboxes = [b.bounding_box for b in pending if b.bounding_box]
            content_types = list({b.content_type for b in pending})
            section_path = pending[-1].section_path or (heading.section_path if heading else [])
            h_ctx = _heading_context(section_path)
            if cfg.add_heading_context and h_ctx:
                text = f"[Section: {h_ctx}]\n\n{text}"
            idx = start_index + len(chunks)
            return Chunk(
                chunk_id=_make_chunk_id(doc.source_path, idx, text),
                text=text,
                metadata=ChunkMetadata(
                    source_path=doc.source_path,
                    doc_type=doc.doc_type,
                    chunk_index=idx,
                    total_chunks=0,  # filled later
                    strategy_used=ChunkingStrategy.STRUCTURAL,
                    content_types=content_types,
                    section_path=section_path,
                    page_numbers=pages,
                    bounding_boxes=bboxes,
                    heading_context=h_ctx or None,
                    char_count=len(text),
                    token_estimate=tokens,
                ),
            )

        for block in blocks:
            block_tokens = count_tokens(block.text, cfg.tokenizer)
            block_is_atomic = (
                (block.content_type == ContentType.TABLE and cfg.preserve_tables)
                or (block.content_type == ContentType.CODE and cfg.preserve_code_blocks)
            )

            if block_is_atomic:
                # Flush whatever we have before this atomic block
                if pending_blocks:
                    c = flush(pending_blocks)
                    if c:
                        chunks.append(c)
                    pending_blocks = []
                    pending_tokens = 0

                if block_tokens > cfg.max_chunk_tokens:
                    # Table/code block is too large — emit as-is with a warning
                    logger.warning(
                        "Atomic block (%s) exceeds max_chunk_tokens (%d > %d). "
                        "Emitting oversized chunk.",
                        block.content_type, block_tokens, cfg.max_chunk_tokens
                    )
                c = flush([block])
                if c:
                    chunks.append(c)
                continue

            if pending_tokens + block_tokens > cfg.max_chunk_tokens and pending_blocks:
                c = flush(pending_blocks)
                if c:
                    chunks.append(c)
                pending_blocks = []
                pending_tokens = 0

            # If a single paragraph is over-long, split it at token boundaries
            if block_tokens > cfg.max_chunk_tokens:
                sub_texts = split_at_token_boundary(
                    block.text,
                    cfg.target_chunk_tokens,
                    cfg.overlap_tokens,
                    cfg.tokenizer,
                )
                for i, sub in enumerate(sub_texts):
                    sub_block = TextBlock(
                        text=sub,
                        content_type=block.content_type,
                        section_path=block.section_path,
                        page_number=block.page_number,
                    )
                    c = flush([sub_block])
                    if c:
                        c.metadata.is_continuation = i > 0
                        c.metadata.overlap_with_prev = cfg.overlap_tokens * 4 if i > 0 else 0
                        chunks.append(c)
                continue

            pending_blocks.append(block)
            pending_tokens += block_tokens

            if pending_tokens >= cfg.target_chunk_tokens:
                c = flush(pending_blocks)
                if c:
                    chunks.append(c)
                pending_blocks = []
                pending_tokens = 0

        # Flush remainder
        if pending_blocks:
            c = flush(pending_blocks)
            if c:
                chunks.append(c)
            elif chunks:
                # Absorb tiny tail into previous chunk
                last = chunks[-1]
                tail_text = self._blocks_to_text(pending_blocks)
                last.text = last.text + "\n\n" + tail_text
                last.metadata.char_count = len(last.text)
                last.metadata.token_estimate = count_tokens(last.text, cfg.tokenizer)

        return chunks

    def _blocks_to_text(self, blocks: List[TextBlock]) -> str:
        parts = []
        for b in blocks:
            if b.content_type == ContentType.HEADING and b.heading_level:
                prefix = "#" * b.heading_level + " "
                parts.append(prefix + b.text)
            else:
                parts.append(b.text)
        return "\n\n".join(p for p in parts if p.strip())
