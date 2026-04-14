"""
Hybrid Chunker — the recommended production strategy.

Cascade:
  1. STRUCTURAL: Respect document headings/sections → produces section-level chunks.
  2. SEMANTIC: Re-split large or heterogeneous chunks using embedding similarity.
  3. AGENTIC: Invoke LLM only for chunks that are still "ambiguous" after semantic
              splitting (too large, low-confidence boundaries, or mixed content types).

This design minimises LLM API calls (cost/latency) while still getting the
highest-quality boundaries on the passages that matter most.
"""

from __future__ import annotations
import logging
from typing import List

from ..models import (
    Chunk, ChunkingConfig, ChunkingStrategy, ChunkMetadata,
    ContentType, Document,
)
from ..utils.token_counter import count_tokens
from .structural import StructuralChunker
from .semantic import SemanticChunker, _split_into_sentences, _cosine_similarity, _chunk_id
from .agentic import AgenticChunker

logger = logging.getLogger(__name__)


def _is_ambiguous(chunk: Chunk, cfg: ChunkingConfig) -> bool:
    """
    A chunk is 'ambiguous' if it would benefit from LLM review:
    - Still over-long after semantic splitting
    - Contains mixed content types (prose + table + code together)
    - Very low semantic similarity to neighbours (may straddle topics)
    - Has no section context (orphan block)
    """
    if chunk.metadata.token_estimate > cfg.max_chunk_tokens:
        return True
    if len(set(chunk.metadata.content_types)) > 1:
        return True
    if (
        chunk.metadata.semantic_similarity_to_next is not None
        and chunk.metadata.semantic_similarity_to_next < 0.4
        and chunk.metadata.semantic_similarity_to_prev is not None
        and chunk.metadata.semantic_similarity_to_prev < 0.4
    ):
        return True
    return False


class HybridChunker:
    """
    Three-stage hybrid chunker: Structural → Semantic → Agentic.

    The agentic stage is optional and controlled by config.hybrid_agentic_for_ambiguous.
    Each stage refines the output of the previous one.
    """

    def __init__(self, config: ChunkingConfig):
        self.config = config
        self._structural = StructuralChunker(config)
        self._semantic = SemanticChunker(config)
        self._agentic = AgenticChunker(config)

    def chunk(self, document: Document) -> List[Chunk]:
        cfg = self.config
        chunks: List[Chunk] = []

        # ── Stage 1: Structural ────────────────────────────────────────────────
        if cfg.hybrid_structural_first:
            structural_chunks = self._structural.chunk(document)
            logger.debug("Structural stage: %d chunks", len(structural_chunks))
        else:
            # Treat entire document as one flat section
            from .structural import StructuralChunker, _make_chunk_id
            structural_chunks = self._structural.chunk(document)

        # ── Stage 2: Semantic re-splitting ────────────────────────────────────
        if cfg.hybrid_semantic_second:
            refined: List[Chunk] = []
            for chunk in structural_chunks:
                token_count = chunk.metadata.token_estimate
                if token_count > cfg.target_chunk_tokens * 1.5:
                    # Too big — try semantic sub-splitting
                    sub = self._semantic_resplit(chunk, document)
                    refined.extend(sub)
                    logger.debug(
                        "Semantic resplit chunk %s → %d sub-chunks", chunk.chunk_id, len(sub)
                    )
                else:
                    chunk.metadata.strategy_used = ChunkingStrategy.HYBRID
                    refined.append(chunk)
            chunks = refined
        else:
            chunks = structural_chunks

        # ── Stage 3: Agentic refinement for ambiguous chunks ──────────────────
        if cfg.hybrid_agentic_for_ambiguous and cfg.agentic_enabled:
            final: List[Chunk] = []
            for chunk in chunks:
                if _is_ambiguous(chunk, cfg):
                    logger.debug("Sending chunk %s to agentic chunker", chunk.chunk_id)
                    agentic_chunks = self._agentic_resplit(chunk, document)
                    final.extend(agentic_chunks)
                else:
                    final.append(chunk)
            chunks = final

        # ── Post-processing ───────────────────────────────────────────────────
        if cfg.deduplicate:
            chunks = self._deduplicate(chunks)

        if cfg.include_overlap:
            chunks = self._add_overlap(chunks)

        # Re-index
        for i, c in enumerate(chunks):
            c.metadata.chunk_index = i
            c.metadata.total_chunks = len(chunks)
            c.metadata.strategy_used = ChunkingStrategy.HYBRID

        return chunks

    def _semantic_resplit(self, chunk: Chunk, doc: Document) -> List[Chunk]:
        """
        Re-split a single oversized Chunk using the semantic chunker.
        Wraps the chunk text in a minimal Document for re-use of SemanticChunker.
        """
        from ..models import TextBlock, DocumentType
        proxy_block = TextBlock(
            text=chunk.text,
            content_type=ContentType.PROSE,
            section_path=chunk.metadata.section_path,
            page_number=chunk.metadata.page_numbers[0] if chunk.metadata.page_numbers else None,
        )
        proxy_doc = Document(
            source_path=doc.source_path,
            doc_type=doc.doc_type,
            blocks=[proxy_block],
        )
        sub_chunks = self._semantic.chunk(proxy_doc)
        for c in sub_chunks:
            c.metadata.strategy_used = ChunkingStrategy.HYBRID
        return sub_chunks if sub_chunks else [chunk]

    def _agentic_resplit(self, chunk: Chunk, doc: Document) -> List[Chunk]:
        """Re-split a single ambiguous Chunk using the agentic chunker."""
        from ..models import TextBlock
        proxy_block = TextBlock(
            text=chunk.text,
            content_type=ContentType.PROSE,
            section_path=chunk.metadata.section_path,
        )
        from ..models import Document as Doc
        proxy_doc = Doc(
            source_path=doc.source_path,
            doc_type=doc.doc_type,
            blocks=[proxy_block],
        )
        ag_chunks = self._agentic.chunk(proxy_doc)
        for c in ag_chunks:
            c.metadata.strategy_used = ChunkingStrategy.HYBRID
        return ag_chunks if ag_chunks else [chunk]

    @staticmethod
    def _deduplicate(chunks: List[Chunk]) -> List[Chunk]:
        """Remove exact-text duplicates (can arise from overlap injection)."""
        seen: set[str] = set()
        unique: List[Chunk] = []
        for c in chunks:
            key = c.text.strip()
            if key not in seen:
                seen.add(key)
                unique.append(c)
        return unique

    def _add_overlap(self, chunks: List[Chunk]) -> List[Chunk]:
        """
        Prepend the last `overlap_tokens` tokens of the previous chunk to the
        current chunk's text as a soft context window.
        """
        cfg = self.config
        if cfg.overlap_tokens <= 0:
            return chunks

        from ..utils.token_counter import truncate_to_tokens
        for i in range(1, len(chunks)):
            prev_text = chunks[i - 1].text
            overlap_text = truncate_to_tokens(
                prev_text[-cfg.overlap_tokens * 5:],  # rough char slice then token trim
                cfg.overlap_tokens,
                cfg.tokenizer,
            )
            if overlap_text.strip():
                chunks[i].text = overlap_text + "\n\n" + chunks[i].text
                chunks[i].metadata.overlap_with_prev = count_tokens(overlap_text, cfg.tokenizer)
        return chunks
