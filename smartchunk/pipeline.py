"""
ChunkingPipeline — the top-level entry point for SmartChunk.

Usage:
    from smartchunk import ChunkingPipeline, ChunkingConfig, ChunkingStrategy

    config = ChunkingConfig(strategy=ChunkingStrategy.HYBRID, target_chunk_tokens=512)
    pipeline = ChunkingPipeline(config)
    chunks = pipeline.chunk_file("my_document.pdf")
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import List, Optional, Union

from .models import Chunk, ChunkingConfig, ChunkingStrategy, Document, DocumentType
from .parsers.pdf_parser import PDFParser
from .parsers.docx_parser import DocxParser
from .chunkers.structural import StructuralChunker
from .chunkers.semantic import SemanticChunker
from .chunkers.agentic import AgenticChunker
from .chunkers.hybrid import HybridChunker

logger = logging.getLogger(__name__)

_SUFFIX_TO_DOCTYPE = {
    ".pdf": DocumentType.PDF,
    ".docx": DocumentType.DOCX,
    ".doc": DocumentType.DOCX,
    ".txt": DocumentType.TXT,
    ".md": DocumentType.MARKDOWN,
}


class ChunkingPipeline:
    """
    End-to-end document → chunks pipeline.

    Automatically selects the correct parser based on file extension,
    then runs the configured chunking strategy.

    Args:
        config: ChunkingConfig instance. Defaults to a sensible hybrid config.
    """

    def __init__(self, config: Optional[ChunkingConfig] = None):
        self.config = config or ChunkingConfig()
        self._pdf_parser: Optional[PDFParser] = None
        self._docx_parser: Optional[DocxParser] = None
        self._chunker = self._build_chunker()

    def _build_chunker(self):
        strategy = self.config.strategy
        if strategy == ChunkingStrategy.STRUCTURAL:
            return StructuralChunker(self.config)
        elif strategy == ChunkingStrategy.SEMANTIC:
            return SemanticChunker(self.config)
        elif strategy == ChunkingStrategy.AGENTIC:
            return AgenticChunker(self.config)
        elif strategy == ChunkingStrategy.HYBRID:
            return HybridChunker(self.config)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")

    def chunk_file(self, path: Union[str, Path]) -> List[Chunk]:
        """
        Parse *path* and return a list of Chunk objects.

        Supports: .pdf, .docx, .doc, .txt, .md
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        suffix = path.suffix.lower()
        doc_type = _SUFFIX_TO_DOCTYPE.get(suffix, DocumentType.UNKNOWN)

        if doc_type == DocumentType.PDF:
            document = self._get_pdf_parser().parse(path)
        elif doc_type == DocumentType.DOCX:
            document = self._get_docx_parser().parse(path)
        elif doc_type in (DocumentType.TXT, DocumentType.MARKDOWN):
            document = self._parse_plain_text(path, doc_type)
        else:
            raise ValueError(
                f"Unsupported file type: {suffix}. "
                "Supported: .pdf, .docx, .doc, .txt, .md"
            )

        logger.info(
            "Parsed %s → %d blocks (%s strategy)",
            path.name, len(document.blocks), self.config.strategy
        )
        chunks = self._chunker.chunk(document)
        logger.info("Produced %d chunks from %s", len(chunks), path.name)
        return chunks

    def chunk_document(self, document: Document) -> List[Chunk]:
        """Chunk a pre-parsed Document object directly."""
        return self._chunker.chunk(document)

    def chunk_text(
        self,
        text: str,
        source_name: str = "<inline>",
        doc_type: DocumentType = DocumentType.TXT,
    ) -> List[Chunk]:
        """
        Chunk a raw string directly (no file I/O).
        Useful for testing or when documents arrive as strings.
        """
        document = self._parse_plain_text_string(text, source_name, doc_type)
        return self._chunker.chunk(document)

    # ── Parsers (lazy init) ────────────────────────────────────────────────────

    def _get_pdf_parser(self) -> PDFParser:
        if self._pdf_parser is None:
            self._pdf_parser = PDFParser(
                ocr_fallback=self.config.pdf_ocr_fallback,
                extract_images=self.config.pdf_extract_images,
            )
        return self._pdf_parser

    def _get_docx_parser(self) -> DocxParser:
        if self._docx_parser is None:
            self._docx_parser = DocxParser()
        return self._docx_parser

    # ── Plain text parsing ─────────────────────────────────────────────────────

    def _parse_plain_text(self, path: Path, doc_type: DocumentType) -> Document:
        text = path.read_text(encoding="utf-8", errors="replace")
        return self._parse_plain_text_string(text, str(path), doc_type)

    @staticmethod
    def _parse_plain_text_string(
        text: str, source: str, doc_type: DocumentType
    ) -> Document:
        import re
        from .models import ContentType, TextBlock

        lines = text.split("\n")
        blocks: List[TextBlock] = []
        section_path: List[str] = []
        heading_stack: List[tuple[int, str]] = []
        para_lines: List[str] = []

        def flush_para():
            if not para_lines:
                return
            para_text = " ".join(para_lines).strip()
            if para_text:
                blocks.append(TextBlock(
                    text=para_text,
                    content_type=ContentType.PROSE,
                    section_path=list(section_path),
                ))
            para_lines.clear()

        for line in lines:
            stripped = line.strip()
            # Markdown heading detection
            md_heading = re.match(r'^(#{1,6})\s+(.+)', stripped)
            if md_heading:
                flush_para()
                level = len(md_heading.group(1))
                heading_text = md_heading.group(2).strip()
                # Update section path
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_text))
                section_path.clear()
                section_path.extend(t for _, t in heading_stack)
                blocks.append(TextBlock(
                    text=heading_text,
                    content_type=ContentType.HEADING,
                    heading_level=level,
                    section_path=list(section_path),
                ))
            elif stripped == "":
                flush_para()
            else:
                para_lines.append(stripped)

        flush_para()

        return Document(
            source_path=source,
            doc_type=doc_type,
            blocks=blocks,
            title=source,
        )
