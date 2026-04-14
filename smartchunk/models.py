"""
Core data models for SmartChunk.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class DocumentType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    MARKDOWN = "markdown"
    HTML = "html"
    UNKNOWN = "unknown"


class ContentType(str, Enum):
    """Fine-grained content classification used to guide chunking strategy."""
    PROSE = "prose"
    TABLE = "table"
    CODE = "code"
    LIST = "list"
    HEADING = "heading"
    FIGURE_CAPTION = "figure_caption"
    FOOTNOTE = "footnote"
    HEADER_FOOTER = "header_footer"
    EQUATION = "equation"
    MIXED = "mixed"


class ChunkingStrategy(str, Enum):
    STRUCTURAL = "structural"    # Respect document headings/sections
    SEMANTIC = "semantic"        # Embedding-based similarity boundaries
    AGENTIC = "agentic"          # LLM decides boundaries
    HYBRID = "hybrid"            # Structural → Semantic → Agentic in cascade


@dataclass
class BoundingBox:
    """Page-level bounding box for traceability back to source."""
    page: int
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass
class TextBlock:
    """
    Atomic unit produced by a parser — one logical block of text with
    rich structural metadata before any chunking decisions are made.
    """
    text: str
    content_type: ContentType
    heading_level: Optional[int] = None          # 1-6 for headings, None otherwise
    section_path: List[str] = field(default_factory=list)   # e.g. ["Introduction", "1.1 Background"]
    page_number: Optional[int] = None
    bounding_box: Optional[BoundingBox] = None
    font_size: Optional[float] = None
    is_bold: bool = False
    table_data: Optional[List[List[str]]] = None  # Structured table cells
    language: Optional[str] = None
    raw_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Document:
    """
    Parsed document containing ordered TextBlocks and document-level metadata.
    """
    source_path: str
    doc_type: DocumentType
    blocks: List[TextBlock]
    title: Optional[str] = None
    author: Optional[str] = None
    created_at: Optional[str] = None
    language: Optional[str] = None
    total_pages: Optional[int] = None
    raw_metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks if b.text.strip())


@dataclass
class ChunkMetadata:
    """
    Rich provenance metadata attached to every Chunk — critical for
    downstream retrieval filtering, re-ranking, and citation.
    """
    source_path: str
    doc_type: DocumentType
    chunk_index: int
    total_chunks: int
    strategy_used: ChunkingStrategy
    content_types: List[ContentType]
    section_path: List[str]
    page_numbers: List[int]
    bounding_boxes: List[BoundingBox]
    heading_context: Optional[str]           # Nearest ancestor heading text
    char_count: int
    token_estimate: int
    semantic_similarity_to_prev: Optional[float] = None
    semantic_similarity_to_next: Optional[float] = None
    is_continuation: bool = False            # True if split from a larger logical unit
    agentic_rationale: Optional[str] = None  # Why the LLM chose this boundary
    overlap_with_prev: int = 0               # Overlapping chars with previous chunk
    language: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """
    The primary output unit of SmartChunk — ready to embed and store.
    """
    chunk_id: str
    text: str
    metadata: ChunkMetadata
    embedding: Optional[List[float]] = None

    def __repr__(self) -> str:
        return (
            f"Chunk(id={self.chunk_id!r}, "
            f"chars={len(self.text)}, "
            f"strategy={self.metadata.strategy_used}, "
            f"section={self.metadata.section_path})"
        )


@dataclass
class ChunkingConfig:
    """
    Unified configuration object passed through the whole pipeline.
    Every knob is here — no hidden globals.
    """
    # Strategy
    strategy: ChunkingStrategy = ChunkingStrategy.HYBRID

    # Token / size limits
    target_chunk_tokens: int = 512
    max_chunk_tokens: int = 1024
    min_chunk_tokens: int = 64
    overlap_tokens: int = 64

    # Structural chunker
    respect_headings: bool = True
    max_heading_level: int = 3         # Split on H1-H3, merge below
    preserve_tables: bool = True       # Never split a table across chunks
    preserve_code_blocks: bool = True

    # Semantic chunker
    semantic_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    semantic_similarity_threshold: float = 0.75   # Below → new chunk
    semantic_window_size: int = 3                  # Sentences per comparison window

    # Agentic chunker — provider selection
    # "anthropic" (default) | "openai" | "azure_openai" | "ollama" | "openai_compat" | custom class path
    agentic_provider: str = "anthropic"
    # kwargs forwarded to the provider constructor
    # e.g. {"model": "llama3.1", "host": "http://localhost:11434"}
    agentic_provider_kwargs: Optional[Dict[str, Any]] = None
    # Pass a pre-built BaseLLMProvider instance to bypass registry lookup
    agentic_provider_instance: Optional[Any] = None
    # Legacy convenience fields (used as defaults for the anthropic provider)
    agentic_model: str = "claude-sonnet-4-20250514"
    agentic_max_tokens: int = 1024
    agentic_temperature: float = 0.0
    agentic_enabled: bool = True
    agentic_fallback_to_semantic: bool = True      # If provider unavailable

    # Hybrid cascade
    hybrid_structural_first: bool = True
    hybrid_semantic_second: bool = True
    hybrid_agentic_for_ambiguous: bool = True      # Only invoke LLM for unclear boundaries

    # Output
    add_heading_context: bool = True   # Prepend "Section: X > Y" to chunk text
    include_overlap: bool = True
    deduplicate: bool = True
    language_detection: bool = True

    # PDF-specific
    pdf_extract_images: bool = False
    pdf_ocr_fallback: bool = True

    # Tokenizer (for accurate token counting)
    tokenizer: str = "cl100k_base"   # tiktoken encoding

    def tokens_to_chars(self, tokens: int) -> int:
        """Rough estimate: 1 token ≈ 4 chars for English."""
        return tokens * 4
