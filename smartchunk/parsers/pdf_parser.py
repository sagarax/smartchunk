"""
PDF Parser — extracts structured TextBlocks from PDFs using pdfplumber,
with fallback heuristics for scanned/image PDFs via pytesseract.
"""

from __future__ import annotations
import logging
import re
from pathlib import Path
from typing import List, Optional

from ..models import BoundingBox, ContentType, Document, DocumentType, TextBlock

logger = logging.getLogger(__name__)

# Optional heavy deps — imported lazily so the library works without them
# if only DOCX chunking is needed.
try:
    import pdfplumber
    _PDFPLUMBER_AVAILABLE = True
except ImportError:
    _PDFPLUMBER_AVAILABLE = False

try:
    from PIL import Image
    import pytesseract
    _OCR_AVAILABLE = True
except ImportError:
    _OCR_AVAILABLE = False


# Heuristic font-size → heading level mapping
_HEADING_SIZE_THRESHOLDS = [
    (24.0, 1),
    (18.0, 2),
    (14.0, 3),
    (12.5, 4),
]


def _font_size_to_heading_level(size: float, body_size: float) -> Optional[int]:
    """Return heading level 1-4 if size is significantly larger than body text."""
    if size < body_size * 1.15:
        return None
    for threshold, level in _HEADING_SIZE_THRESHOLDS:
        if size >= threshold:
            return level
    return 4


def _detect_body_font_size(page_words: list) -> float:
    """Find the modal (most common) font size on a page — assumed to be body text."""
    from collections import Counter
    sizes = [round(w.get("size", 10), 1) for w in page_words if w.get("size")]
    if not sizes:
        return 10.0
    return Counter(sizes).most_common(1)[0][0]


def _words_to_lines(words: list, y_tolerance: float = 3.0) -> List[str]:
    """Group words into lines by their y-coordinate."""
    if not words:
        return []
    lines: dict[float, list] = {}
    for w in words:
        y = round(w["top"] / y_tolerance) * y_tolerance
        lines.setdefault(y, []).append(w)
    result = []
    for y in sorted(lines):
        line_words = sorted(lines[y], key=lambda w: w["x0"])
        result.append(" ".join(w["text"] for w in line_words))
    return result


def _classify_block(text: str, is_bold: bool, heading_level: Optional[int],
                    is_table: bool) -> ContentType:
    if is_table:
        return ContentType.TABLE
    if heading_level is not None:
        return ContentType.HEADING
    code_patterns = [r"^\s{4,}", r"```", r"def |class |import |#include"]
    if any(re.search(p, text) for p in code_patterns):
        return ContentType.CODE
    list_patterns = [r"^\s*[\-\*•◦▪]\s", r"^\s*\d+[\.\)]\s"]
    lines = text.split("\n")
    list_line_count = sum(1 for l in lines if re.match("|".join(list_patterns), l))
    if list_line_count / max(len(lines), 1) > 0.5:
        return ContentType.LIST
    footnote_patterns = [r"^\d+\s", r"^\[\d+\]", r"^[ivxIVX]+\.\s"]
    if any(re.match(p, text.strip()) for p in footnote_patterns) and len(text) < 300:
        return ContentType.FOOTNOTE
    return ContentType.PROSE


class PDFParser:
    """
    Parses a PDF into a structured Document with typed TextBlocks.

    Strategy:
    1. Use pdfplumber to extract text with font/size metadata.
    2. Detect headings via font-size heuristics + bold flags.
    3. Extract tables as structured TableBlocks.
    4. Build a running section_path from heading hierarchy.
    5. OCR fallback for pages with no extractable text.
    """

    def __init__(self, ocr_fallback: bool = True, extract_images: bool = False):
        if not _PDFPLUMBER_AVAILABLE:
            raise ImportError(
                "pdfplumber is required for PDF parsing. "
                "Install it with: pip install pdfplumber"
            )
        self.ocr_fallback = ocr_fallback and _OCR_AVAILABLE
        self.extract_images = extract_images

    def parse(self, path: str | Path) -> Document:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        blocks: List[TextBlock] = []
        section_path: List[str] = []    # mutable, updated as we traverse headings
        heading_stack: List[tuple[int, str]] = []  # (level, text)
        raw_meta: dict = {}

        with pdfplumber.open(str(path)) as pdf:
            raw_meta["total_pages"] = len(pdf.pages)
            raw_meta["metadata"] = pdf.metadata or {}
            title = (pdf.metadata or {}).get("Title") or path.stem
            author = (pdf.metadata or {}).get("Author")

            for page_num, page in enumerate(pdf.pages, start=1):
                page_blocks = self._parse_page(
                    page, page_num, section_path, heading_stack
                )
                blocks.extend(page_blocks)

        return Document(
            source_path=str(path),
            doc_type=DocumentType.PDF,
            blocks=blocks,
            title=title,
            author=author,
            total_pages=raw_meta["total_pages"],
            raw_metadata=raw_meta,
        )

    def _parse_page(
        self,
        page,
        page_num: int,
        section_path: List[str],
        heading_stack: List[tuple[int, str]],
    ) -> List[TextBlock]:
        blocks: List[TextBlock] = []

        # --- Tables first (preserve structure, remove from text flow) ---
        table_bboxes = []
        for table in page.find_tables():
            bbox = table.bbox  # (x0, top, x1, bottom)
            table_bboxes.append(bbox)
            rows = table.extract()
            if not rows:
                continue
            table_text = self._table_to_markdown(rows)
            blocks.append(TextBlock(
                text=table_text,
                content_type=ContentType.TABLE,
                section_path=list(section_path),
                page_number=page_num,
                bounding_box=BoundingBox(page_num, *bbox),
                table_data=rows,
            ))

        # --- Text extraction ---
        words = page.extract_words(extra_attrs=["fontname", "size"])
        if not words:
            if self.ocr_fallback:
                ocr_blocks = self._ocr_page(page, page_num, section_path)
                blocks.extend(ocr_blocks)
            return blocks

        body_size = _detect_body_font_size(words)

        # Group words into line-level spans, keeping font metadata
        line_spans = self._group_words_into_spans(words, y_tolerance=3.0)

        current_para_lines: List[str] = []
        current_para_bbox: Optional[list] = None
        current_is_bold = False
        current_heading_level: Optional[int] = None

        def flush_paragraph():
            nonlocal current_para_lines, current_para_bbox, current_is_bold, current_heading_level
            if not current_para_lines:
                return
            text = " ".join(current_para_lines).strip()
            if not text:
                current_para_lines = []
                return
            hl = current_heading_level
            ct = _classify_block(text, current_is_bold, hl, is_table=False)

            if hl is not None:
                # Update section hierarchy
                self._update_section_path(heading_stack, section_path, hl, text)

            bb = None
            if current_para_bbox:
                bb = BoundingBox(page_num, *current_para_bbox)

            blocks.append(TextBlock(
                text=text,
                content_type=ct,
                heading_level=hl,
                section_path=list(section_path),
                page_number=page_num,
                bounding_box=bb,
                is_bold=current_is_bold,
            ))
            current_para_lines = []
            current_para_bbox = None
            current_is_bold = False
            current_heading_level = None

        for span in line_spans:
            # Skip text that overlaps a table bbox
            if self._overlaps_table(span["bbox"], table_bboxes):
                continue

            text = span["text"].strip()
            if not text:
                if current_para_lines:
                    flush_paragraph()
                continue

            size = span.get("size", body_size)
            is_bold = "Bold" in span.get("fontname", "") or "bold" in span.get("fontname", "")
            heading_level = _font_size_to_heading_level(size, body_size)

            # A heading always starts a new block
            if heading_level is not None and current_para_lines:
                flush_paragraph()

            if heading_level is not None:
                # Headings are flushed immediately as single blocks
                self._update_section_path(heading_stack, section_path, heading_level, text)
                ct = _classify_block(text, is_bold, heading_level, is_table=False)
                blocks.append(TextBlock(
                    text=text,
                    content_type=ct,
                    heading_level=heading_level,
                    section_path=list(section_path),
                    page_number=page_num,
                    bounding_box=BoundingBox(page_num, *span["bbox"]) if span.get("bbox") else None,
                    is_bold=is_bold,
                ))
            else:
                current_para_lines.append(text)
                current_is_bold = current_is_bold or is_bold
                if span.get("bbox"):
                    if current_para_bbox is None:
                        current_para_bbox = list(span["bbox"])
                    else:
                        current_para_bbox[2] = max(current_para_bbox[2], span["bbox"][2])
                        current_para_bbox[3] = max(current_para_bbox[3], span["bbox"][3])

        flush_paragraph()
        return blocks

    def _group_words_into_spans(self, words: list, y_tolerance: float) -> list:
        """Merge words into line-level spans with averaged font metadata."""
        if not words:
            return []
        lines: dict = {}
        for w in words:
            y = round(w["top"] / y_tolerance) * y_tolerance
            lines.setdefault(y, []).append(w)

        spans = []
        for y in sorted(lines):
            line_words = sorted(lines[y], key=lambda w: w["x0"])
            text = " ".join(w["text"] for w in line_words)
            sizes = [w.get("size", 10) for w in line_words if w.get("size")]
            fontnames = [w.get("fontname", "") for w in line_words if w.get("fontname")]
            avg_size = sum(sizes) / len(sizes) if sizes else 10.0
            fontname = fontnames[0] if fontnames else ""
            x0 = line_words[0]["x0"]
            x1 = line_words[-1]["x1"]
            top = line_words[0]["top"]
            bottom = line_words[-1]["bottom"]
            spans.append({
                "text": text,
                "size": avg_size,
                "fontname": fontname,
                "bbox": (x0, top, x1, bottom),
            })
        return spans

    def _overlaps_table(self, bbox: tuple, table_bboxes: list) -> bool:
        if not bbox:
            return False
        x0, y0, x1, y1 = bbox
        for tb in table_bboxes:
            tx0, ty0, tx1, ty1 = tb
            if x0 < tx1 and x1 > tx0 and y0 < ty1 and y1 > ty0:
                return True
        return False

    @staticmethod
    def _update_section_path(
        stack: List[tuple[int, str]],
        path: List[str],
        level: int,
        text: str,
    ):
        # Pop items from stack that are same level or deeper
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, text))
        path.clear()
        path.extend(t for _, t in stack)

    @staticmethod
    def _table_to_markdown(rows: List[List[Optional[str]]]) -> str:
        """Convert table rows to a GFM markdown table string."""
        if not rows:
            return ""
        clean = [[str(cell or "").strip() for cell in row] for row in rows]
        col_widths = [max(len(r[i]) for r in clean if i < len(r)) for i in range(len(clean[0]))]
        lines = []
        header = clean[0]
        lines.append("| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(header)) + " |")
        lines.append("| " + " | ".join("-" * col_widths[i] for i in range(len(header))) + " |")
        for row in clean[1:]:
            lines.append("| " + " | ".join((row[i] if i < len(row) else "").ljust(col_widths[i]) for i in range(len(header))) + " |")
        return "\n".join(lines)

    def _ocr_page(self, page, page_num: int, section_path: List[str]) -> List[TextBlock]:
        """Rasterize page and run Tesseract OCR as fallback."""
        if not _OCR_AVAILABLE:
            logger.warning("pytesseract not available for OCR fallback on page %d", page_num)
            return []
        try:
            img = page.to_image(resolution=200).original
            text = pytesseract.image_to_string(img)
            if text.strip():
                return [TextBlock(
                    text=text.strip(),
                    content_type=ContentType.PROSE,
                    section_path=list(section_path),
                    page_number=page_num,
                    raw_metadata={"ocr": True},
                )]
        except Exception as e:
            logger.warning("OCR failed on page %d: %s", page_num, e)
        return []
