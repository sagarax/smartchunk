"""
DOCX Parser — extracts structured TextBlocks from Word documents using python-docx.
Preserves heading hierarchy, tables, lists, and paragraph styling.
"""

from __future__ import annotations
import logging
import re
from pathlib import Path
from typing import List, Optional

from ..models import ContentType, Document, DocumentType, TextBlock

logger = logging.getLogger(__name__)

try:
    from docx import Document as DocxDocument
    from docx.oxml.ns import qn
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    _DOCX_AVAILABLE = True
except ImportError:
    _DOCX_AVAILABLE = False


_HEADING_STYLE_PATTERN = re.compile(r"^[Hh]eading\s*(\d)$")
_LIST_STYLE_PATTERN = re.compile(r"List", re.IGNORECASE)


def _get_heading_level(paragraph) -> Optional[int]:
    """Return heading level 1-9 from paragraph style, or None."""
    style_name = paragraph.style.name if paragraph.style else ""
    m = _HEADING_STYLE_PATTERN.match(style_name)
    if m:
        return int(m.group(1))
    # Also check outline level in XML
    try:
        pPr = paragraph._p.pPr
        if pPr is not None:
            outlineLvl = pPr.find(qn("w:outlineLvl"))
            if outlineLvl is not None:
                val = outlineLvl.get(qn("w:val"))
                if val is not None:
                    return int(val) + 1  # 0-indexed → 1-indexed
    except Exception:
        pass
    return None


def _is_list_paragraph(paragraph) -> bool:
    style_name = paragraph.style.name if paragraph.style else ""
    if _LIST_STYLE_PATTERN.search(style_name):
        return True
    try:
        numPr = paragraph._p.pPr.numPr if paragraph._p.pPr is not None else None
        return numPr is not None
    except Exception:
        return False


def _para_is_bold(paragraph) -> bool:
    """True if the majority of runs in this paragraph are bold."""
    bold_chars = sum(len(r.text) for r in paragraph.runs if r.bold)
    total_chars = sum(len(r.text) for r in paragraph.runs)
    return total_chars > 0 and bold_chars / total_chars > 0.6


def _table_to_markdown(table) -> tuple[str, list]:
    """Convert a docx Table to markdown string + raw 2D list."""
    rows = []
    for row in table.rows:
        rows.append([cell.text.strip() for cell in row.cells])

    if not rows:
        return "", []

    # Deduplicate merged cells (docx repeats cell content for merged cells)
    seen_rows = []
    for row in rows:
        deduped = []
        prev = None
        for cell in row:
            deduped.append(cell if cell != prev else "")
            prev = cell
        seen_rows.append(deduped)

    col_count = max(len(r) for r in seen_rows)
    # Pad rows
    for r in seen_rows:
        while len(r) < col_count:
            r.append("")

    col_widths = [max(len(r[i]) for r in seen_rows) for i in range(col_count)]
    lines = []
    header = seen_rows[0]
    lines.append("| " + " | ".join(header[i].ljust(col_widths[i]) for i in range(col_count)) + " |")
    lines.append("| " + " | ".join("-" * col_widths[i] for i in range(col_count)) + " |")
    for row in seen_rows[1:]:
        lines.append("| " + " | ".join(row[i].ljust(col_widths[i]) for i in range(col_count)) + " |")

    return "\n".join(lines), rows


class DocxParser:
    """
    Parses a .docx file into a structured Document with typed TextBlocks.

    Extracts:
    - Headings with hierarchy-level metadata
    - Paragraphs (prose, lists, code-style)
    - Tables converted to markdown with raw cell data preserved
    - Core document properties (title, author, created)
    """

    def __init__(self):
        if not _DOCX_AVAILABLE:
            raise ImportError(
                "python-docx is required for DOCX parsing. "
                "Install it with: pip install python-docx"
            )

    def parse(self, path: str | Path) -> Document:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"DOCX not found: {path}")

        doc = DocxDocument(str(path))
        blocks: List[TextBlock] = []
        section_path: List[str] = []
        heading_stack: List[tuple[int, str]] = []

        # Core properties
        cp = doc.core_properties
        title = cp.title or path.stem
        author = cp.author
        created_at = str(cp.created) if cp.created else None

        # Walk body elements in document order (paragraphs AND tables)
        # python-docx's doc.paragraphs skips tables — we use the XML body directly
        body = doc.element.body
        for child in body:
            tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag

            if tag == "tbl":
                # It's a table
                from docx.table import Table as DocxTable
                table = DocxTable(child, doc)
                md, raw = _table_to_markdown(table)
                if md:
                    blocks.append(TextBlock(
                        text=md,
                        content_type=ContentType.TABLE,
                        section_path=list(section_path),
                        table_data=raw,
                    ))

            elif tag == "p":
                from docx.text.paragraph import Paragraph as DocxParagraph
                para = DocxParagraph(child, doc)
                text = para.text.strip()
                if not text:
                    continue

                heading_level = _get_heading_level(para)
                is_list = _is_list_paragraph(para)
                is_bold = _para_is_bold(para)

                if heading_level is not None:
                    self._update_section_path(heading_stack, section_path, heading_level, text)
                    blocks.append(TextBlock(
                        text=text,
                        content_type=ContentType.HEADING,
                        heading_level=heading_level,
                        section_path=list(section_path),
                        is_bold=True,
                    ))
                elif is_list:
                    blocks.append(TextBlock(
                        text=text,
                        content_type=ContentType.LIST,
                        section_path=list(section_path),
                        is_bold=is_bold,
                    ))
                else:
                    # Detect inline code style (e.g., "Code" or "Preformatted Text" styles)
                    style_name = para.style.name if para.style else ""
                    if "code" in style_name.lower() or "preformat" in style_name.lower():
                        ct = ContentType.CODE
                    else:
                        ct = ContentType.PROSE
                    blocks.append(TextBlock(
                        text=text,
                        content_type=ct,
                        section_path=list(section_path),
                        is_bold=is_bold,
                    ))

        return Document(
            source_path=str(path),
            doc_type=DocumentType.DOCX,
            blocks=blocks,
            title=title,
            author=author,
            created_at=created_at,
            raw_metadata={
                "core_properties": {
                    "subject": cp.subject,
                    "keywords": cp.keywords,
                    "description": cp.description,
                }
            },
        )

    @staticmethod
    def _update_section_path(
        stack: List[tuple[int, str]],
        path: List[str],
        level: int,
        text: str,
    ):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, text))
        path.clear()
        path.extend(t for _, t in stack)
