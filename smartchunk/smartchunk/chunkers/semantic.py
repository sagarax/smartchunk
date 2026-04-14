"""
Semantic Chunker — uses sentence embeddings to detect topic-shift boundaries.

Algorithm (inspired by Greg Kamradt's "semantic chunking"):
1. Split text into sentences.
2. Embed each sentence (or a rolling window of N sentences).
3. Compute cosine similarity between adjacent windows.
4. Split where similarity drops below the threshold (local minima).
5. Merge very small resulting chunks with their neighbour.
"""

from __future__ import annotations
import logging
import re
from typing import List, Optional

from ..models import (
    Chunk, ChunkingConfig, ChunkingStrategy, ChunkMetadata,
    ContentType, Document, TextBlock,
)
from ..utils.token_counter import count_tokens, split_at_token_boundary

logger = logging.getLogger(__name__)

try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False

import hashlib


def _chunk_id(source: str, idx: int, text: str) -> str:
    h = hashlib.sha1(f"{source}:{idx}:{text[:80]}".encode()).hexdigest()[:12]
    return f"sem_{h}"


def _cosine_similarity(a, b) -> float:
    if not _NUMPY_AVAILABLE:
        # Pure Python dot product fallback
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(x * x for x in b) ** 0.5
        return dot / (na * nb + 1e-9)
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _split_into_sentences(text: str) -> List[str]:
    """Simple but robust sentence splitter (no NLTK dependency)."""
    # Handle common abbreviations
    text = re.sub(r'\b(Mr|Mrs|Dr|Prof|Sr|Jr|vs|etc|al|e\.g|i\.e)\.\s', r'\1.<ABBR> ', text)
    # Split on sentence-ending punctuation
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z"\'(])', text)
    # Restore abbreviations
    sentences = [s.replace('<ABBR>', '') for s in sentences]
    # Filter empty
    return [s.strip() for s in sentences if s.strip()]


class SemanticChunker:
    """
    Embedding-based semantic chunker.

    Uses a sentence-transformers model to detect topic-shift boundaries
    by measuring cosine similarity between adjacent sentence windows.
    Falls back to simple sentence splitting if sentence-transformers is
    not installed.
    """

    def __init__(self, config: ChunkingConfig):
        self.config = config
        self._model: Optional[object] = None  # lazy-loaded

    def _get_model(self):
        if self._model is not None:
            return self._model
        if not _ST_AVAILABLE:
            logger.warning(
                "sentence-transformers not available. "
                "Falling back to character-based semantic splitting."
            )
            return None
        try:
            self._model = SentenceTransformer(self.config.semantic_model)
            return self._model
        except Exception as e:
            logger.warning("Could not load semantic model %s: %s", self.config.semantic_model, e)
            return None

    def chunk(self, document: Document) -> List[Chunk]:
        cfg = self.config
        # Collect non-atomic, non-heading text blocks to semantically split
        chunks: List[Chunk] = []
        chunk_index = 0

        # Process atomic blocks (tables, code) as single chunks
        # Process prose/list blocks through semantic splitting
        prose_buffer: List[TextBlock] = []

        def flush_prose():
            nonlocal chunk_index
            if not prose_buffer:
                return
            text = "\n\n".join(b.text for b in prose_buffer if b.text.strip())
            if not text.strip():
                prose_buffer.clear()
                return
            new_chunks = self._semantic_split(text, prose_buffer, document, chunk_index)
            chunks.extend(new_chunks)
            chunk_index += len(new_chunks)
            prose_buffer.clear()

        for block in document.blocks:
            if block.content_type in (ContentType.TABLE, ContentType.CODE) or \
               block.content_type == ContentType.HEADING:
                flush_prose()
                # Emit atomic/heading blocks directly
                block_text = block.text
                if cfg.add_heading_context and block.section_path:
                    ctx = " > ".join(block.section_path)
                    block_text = f"[Section: {ctx}]\n\n{block_text}"
                tokens = count_tokens(block_text, cfg.tokenizer)
                chunks.append(Chunk(
                    chunk_id=_chunk_id(document.source_path, chunk_index, block_text),
                    text=block_text,
                    metadata=ChunkMetadata(
                        source_path=document.source_path,
                        doc_type=document.doc_type,
                        chunk_index=chunk_index,
                        total_chunks=0,
                        strategy_used=ChunkingStrategy.SEMANTIC,
                        content_types=[block.content_type],
                        section_path=block.section_path,
                        page_numbers=[block.page_number] if block.page_number else [],
                        bounding_boxes=[block.bounding_box] if block.bounding_box else [],
                        heading_context=" > ".join(block.section_path) if block.section_path else None,
                        char_count=len(block_text),
                        token_estimate=tokens,
                    ),
                ))
                chunk_index += 1
            else:
                prose_buffer.append(block)

        flush_prose()

        for c in chunks:
            c.metadata.total_chunks = len(chunks)

        return chunks

    def _semantic_split(
        self,
        text: str,
        source_blocks: List[TextBlock],
        doc: Document,
        start_index: int,
    ) -> List[Chunk]:
        cfg = self.config
        model = self._get_model()

        sentences = _split_into_sentences(text)
        if len(sentences) <= 1:
            return self._make_single_chunk(text, source_blocks, doc, start_index)

        if model is None:
            # Fallback: split purely by token budget
            return self._token_budget_split(sentences, source_blocks, doc, start_index)

        # Build rolling windows of N sentences
        window = cfg.semantic_window_size
        windows = []
        for i in range(len(sentences)):
            start = max(0, i - window // 2)
            end = min(len(sentences), i + window // 2 + 1)
            windows.append(" ".join(sentences[start:end]))

        # Embed all windows in one batch
        try:
            embeddings = model.encode(windows, show_progress_bar=False, batch_size=64)
        except Exception as e:
            logger.warning("Embedding failed: %s. Falling back to token split.", e)
            return self._token_budget_split(sentences, source_blocks, doc, start_index)

        # Compute similarity between adjacent windows
        similarities = [
            _cosine_similarity(embeddings[i], embeddings[i + 1])
            for i in range(len(embeddings) - 1)
        ]

        # Find split points where similarity drops below threshold
        threshold = cfg.semantic_similarity_threshold
        split_indices: List[int] = []
        for i, sim in enumerate(similarities):
            if sim < threshold:
                split_indices.append(i + 1)  # split *after* sentence i

        # Build sentence groups from split indices
        groups: List[List[str]] = []
        prev = 0
        for idx in split_indices:
            groups.append(sentences[prev:idx])
            prev = idx
        groups.append(sentences[prev:])
        groups = [g for g in groups if g]

        # Merge groups that are too small
        groups = self._merge_small_groups(groups, cfg)

        # Build Chunk objects
        chunks: List[Chunk] = []
        section_path = source_blocks[-1].section_path if source_blocks else []
        pages = sorted({b.page_number for b in source_blocks if b.page_number})
        bboxes = [b.bounding_box for b in source_blocks if b.bounding_box]
        h_ctx = " > ".join(section_path) if section_path else None

        for i, group in enumerate(groups):
            chunk_text = " ".join(group)
            if cfg.add_heading_context and h_ctx:
                chunk_text = f"[Section: {h_ctx}]\n\n{chunk_text}"
            tokens = count_tokens(chunk_text, cfg.tokenizer)
            sim_prev = similarities[split_indices[i - 1] - 1] if i > 0 and (i - 1) < len(split_indices) else None
            sim_next = similarities[split_indices[i] - 1] if i < len(split_indices) else None
            idx = start_index + i
            chunks.append(Chunk(
                chunk_id=_chunk_id(doc.source_path, idx, chunk_text),
                text=chunk_text,
                metadata=ChunkMetadata(
                    source_path=doc.source_path,
                    doc_type=doc.doc_type,
                    chunk_index=idx,
                    total_chunks=0,
                    strategy_used=ChunkingStrategy.SEMANTIC,
                    content_types=[ContentType.PROSE],
                    section_path=section_path,
                    page_numbers=pages,
                    bounding_boxes=bboxes,
                    heading_context=h_ctx,
                    char_count=len(chunk_text),
                    token_estimate=tokens,
                    semantic_similarity_to_prev=sim_prev,
                    semantic_similarity_to_next=sim_next,
                ),
            ))
        return chunks

    def _merge_small_groups(
        self, groups: List[List[str]], cfg: ChunkingConfig
    ) -> List[List[str]]:
        """Merge adjacent groups that are below min_chunk_tokens."""
        if not groups:
            return groups
        merged = [groups[0]]
        for group in groups[1:]:
            combined = merged[-1] + group
            combined_tokens = count_tokens(" ".join(combined), cfg.tokenizer)
            last_tokens = count_tokens(" ".join(merged[-1]), cfg.tokenizer)
            if last_tokens < cfg.min_chunk_tokens:
                merged[-1] = combined
            elif combined_tokens <= cfg.max_chunk_tokens:
                # Check if current group is too small
                curr_tokens = count_tokens(" ".join(group), cfg.tokenizer)
                if curr_tokens < cfg.min_chunk_tokens:
                    merged[-1] = combined
                else:
                    merged.append(group)
            else:
                merged.append(group)
        return merged

    def _token_budget_split(
        self,
        sentences: List[str],
        source_blocks: List[TextBlock],
        doc: Document,
        start_index: int,
    ) -> List[Chunk]:
        """Simple greedy token-budget sentence grouping — no embedding needed."""
        cfg = self.config
        groups: List[List[str]] = []
        current: List[str] = []
        current_tokens = 0
        for sent in sentences:
            t = count_tokens(sent, cfg.tokenizer)
            if current_tokens + t > cfg.target_chunk_tokens and current:
                groups.append(current)
                current = []
                current_tokens = 0
            current.append(sent)
            current_tokens += t
        if current:
            groups.append(current)

        section_path = source_blocks[-1].section_path if source_blocks else []
        h_ctx = " > ".join(section_path) if section_path else None
        pages = sorted({b.page_number for b in source_blocks if b.page_number})

        chunks = []
        for i, group in enumerate(groups):
            chunk_text = " ".join(group)
            if cfg.add_heading_context and h_ctx:
                chunk_text = f"[Section: {h_ctx}]\n\n{chunk_text}"
            idx = start_index + i
            tokens = count_tokens(chunk_text, cfg.tokenizer)
            chunks.append(Chunk(
                chunk_id=_chunk_id(doc.source_path, idx, chunk_text),
                text=chunk_text,
                metadata=ChunkMetadata(
                    source_path=doc.source_path,
                    doc_type=doc.doc_type,
                    chunk_index=idx,
                    total_chunks=0,
                    strategy_used=ChunkingStrategy.SEMANTIC,
                    content_types=[ContentType.PROSE],
                    section_path=section_path,
                    page_numbers=pages,
                    bounding_boxes=[],
                    heading_context=h_ctx,
                    char_count=len(chunk_text),
                    token_estimate=tokens,
                ),
            ))
        return chunks

    def _make_single_chunk(
        self,
        text: str,
        source_blocks: List[TextBlock],
        doc: Document,
        start_index: int,
    ) -> List[Chunk]:
        cfg = self.config
        section_path = source_blocks[-1].section_path if source_blocks else []
        h_ctx = " > ".join(section_path) if section_path else None
        if cfg.add_heading_context and h_ctx:
            text = f"[Section: {h_ctx}]\n\n{text}"
        tokens = count_tokens(text, cfg.tokenizer)
        return [Chunk(
            chunk_id=_chunk_id(doc.source_path, start_index, text),
            text=text,
            metadata=ChunkMetadata(
                source_path=doc.source_path,
                doc_type=doc.doc_type,
                chunk_index=start_index,
                total_chunks=0,
                strategy_used=ChunkingStrategy.SEMANTIC,
                content_types=[ContentType.PROSE],
                section_path=section_path,
                page_numbers=[b.page_number for b in source_blocks if b.page_number],
                bounding_boxes=[],
                heading_context=h_ctx,
                char_count=len(text),
                token_estimate=tokens,
            ),
        )]
