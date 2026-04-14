# SmartChunk 🧩

**Document-aware, semantically-intelligent chunking for RAG pipelines.**

SmartChunk produces high-quality text chunks from PDF and DOCX documents — or plain text — by combining three complementary strategies: structural analysis, semantic embedding similarity, and LLM-powered boundary reasoning. It ships with a built-in evaluation framework so you can measure and compare chunk quality.

---

## Why SmartChunk?

Most chunking libraries split by character count or fixed token windows. This produces chunks that:
- Break mid-sentence or mid-paragraph
- Ignore heading hierarchy and document structure  
- Mix unrelated topics in the same chunk
- Lose context about where in the document a passage comes from

SmartChunk treats chunking as a **document-understanding problem**, not a string-slicing problem.

---

## Features

| Feature | Description |
|---------|-------------|
| **Document-aware parsing** | Extracts heading hierarchy, tables, code blocks, lists, and font metadata from PDFs and DOCX files |
| **Structural chunking** | Respects H1–H6 heading sections; never splits tables or code blocks |
| **Semantic chunking** | Uses sentence embeddings (sentence-transformers) to detect topic-shift boundaries |
| **Agentic chunking** | Delegates boundary decisions to Claude for maximum quality on ambiguous passages |
| **Hybrid cascade** | Structural → Semantic → Agentic in a cost-efficient pipeline |
| **Rich metadata** | Every chunk carries section path, page numbers, bounding boxes, similarity scores, and rationale |
| **Overlap support** | Configurable token overlap between adjacent chunks for better retrieval recall |
| **Evaluation framework** | Measures coverage, boundary quality, size distribution, context richness, and simulated retrieval |
| **Graceful degradation** | Works without ML models (structural-only), without API keys (no agentic), without GPU |

---

## Architecture

```
                ┌─────────────────────────────────────────┐
                │            ChunkingPipeline              │
                └──────────────────┬──────────────────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              │                    │                    │
        ┌─────▼──────┐     ┌──────▼──────┐    ┌───────▼──────┐
        │  PDFParser  │     │ DocxParser  │    │  PlainText   │
        │ (pdfplumber)│     │(python-docx)│    │   Parser     │
        └─────┬──────┘     └──────┬──────┘    └───────┬──────┘
              └────────────────────┼────────────────────┘
                                   │
                          ┌────────▼────────┐
                          │    Document      │
                          │  (TextBlocks)    │
                          └────────┬────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              │                    │                    │
       ┌──────▼──────┐    ┌───────▼──────┐   ┌────────▼──────┐
       │ Structural  │    │   Semantic   │   │   Agentic     │
       │  Chunker    │    │   Chunker    │   │   Chunker     │
       │ (headings)  │    │ (embeddings) │   │   (Claude)    │
       └──────┬──────┘    └───────┬──────┘   └────────┬──────┘
              └────────────────────┼────────────────────┘
                                   │
                          ┌────────▼────────┐
                          │  HybridChunker  │
                          │ Stage1→2→3      │
                          └────────┬────────┘
                                   │
                          ┌────────▼────────┐
                          │  List[Chunk]    │
                          │  (with metadata)│
                          └─────────────────┘
```

### Hybrid Cascade (Recommended)

1. **Stage 1 — Structural**: Split document at heading boundaries. Atomic blocks (tables, code) are never split. Produces section-aligned chunks with full context.

2. **Stage 2 — Semantic**: Chunks that exceed the token target are re-split using embedding cosine similarity. A rolling window of sentences is embedded; splits are made where similarity drops below the configured threshold.

3. **Stage 3 — Agentic**: Chunks flagged as "ambiguous" (still too large, mixed content types, or low similarity to neighbours) are sent to Claude, which returns semantically optimal boundaries with a rationale for each split.

---

## Installation

```bash
# Minimal (structural chunking of text/markdown only)
pip install smartchunk

# PDF support
pip install "smartchunk[pdf]"

# DOCX support
pip install "smartchunk[docx]"

# Semantic chunking
pip install "smartchunk[semantic]"

# Agentic chunking
pip install "smartchunk[agentic]"

# Everything
pip install "smartchunk[all]"
```

For agentic chunking, set your API key:
```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

---

## Quick Start

```python
from smartchunk import ChunkingPipeline, ChunkingConfig, ChunkingStrategy

# ── Zero-config (uses sensible defaults) ──────────────────────────────────────
pipeline = ChunkingPipeline()
chunks = pipeline.chunk_file("my_document.pdf")

for chunk in chunks:
    print(f"[{chunk.metadata.token_estimate} tok] {chunk.metadata.section_path}")
    print(chunk.text[:200])
    print()
```

---

## Usage

### Chunking strategies

```python
from smartchunk import ChunkingPipeline, ChunkingConfig, ChunkingStrategy

# ── 1. Structural — fast, no ML models needed ─────────────────────────────────
cfg = ChunkingConfig(
    strategy=ChunkingStrategy.STRUCTURAL,
    target_chunk_tokens=512,
    max_chunk_tokens=1024,
    respect_headings=True,
    preserve_tables=True,
    preserve_code_blocks=True,
    add_heading_context=True,   # prepends "[Section: Ch1 > 1.1]" to each chunk
)
pipeline = ChunkingPipeline(cfg)
chunks = pipeline.chunk_file("report.pdf")


# ── 2. Semantic — topic-aware boundaries via embeddings ───────────────────────
cfg = ChunkingConfig(
    strategy=ChunkingStrategy.SEMANTIC,
    semantic_model="sentence-transformers/all-MiniLM-L6-v2",
    semantic_similarity_threshold=0.75,   # lower = more splits
    semantic_window_size=3,               # sentences per comparison window
    target_chunk_tokens=300,
)
pipeline = ChunkingPipeline(cfg)
chunks = pipeline.chunk_file("research_paper.pdf")


# ── 3. Agentic — LLM decides boundaries ──────────────────────────────────────
cfg = ChunkingConfig(
    strategy=ChunkingStrategy.AGENTIC,
    agentic_model="claude-sonnet-4-20250514",
    target_chunk_tokens=256,
    agentic_fallback_to_semantic=True,    # graceful degradation if API unavailable
)
pipeline = ChunkingPipeline(cfg)
chunks = pipeline.chunk_file("contract.docx")

# Inspect the LLM's reasoning
for chunk in chunks:
    if chunk.metadata.agentic_rationale:
        print(f"Split rationale: {chunk.metadata.agentic_rationale}")


# ── 4. Hybrid — production recommended ───────────────────────────────────────
cfg = ChunkingConfig(
    strategy=ChunkingStrategy.HYBRID,
    # Stage 1 — structural
    respect_headings=True,
    max_heading_level=3,
    preserve_tables=True,
    preserve_code_blocks=True,
    # Stage 2 — semantic re-splitting of oversized chunks
    semantic_similarity_threshold=0.75,
    # Stage 3 — agentic for ambiguous cases only (minimises API calls)
    agentic_enabled=True,
    hybrid_agentic_for_ambiguous=True,
    # Output
    target_chunk_tokens=512,
    max_chunk_tokens=1024,
    min_chunk_tokens=64,
    overlap_tokens=64,          # token overlap between adjacent chunks
    add_heading_context=True,
    deduplicate=True,
)
pipeline = ChunkingPipeline(cfg)
chunks = pipeline.chunk_file("technical_manual.pdf")
```

### Chunking plain text

```python
# Chunk a string directly (no file I/O)
chunks = pipeline.chunk_text(
    my_text,
    source_name="api_response",
    doc_type=DocumentType.MARKDOWN,
)
```

### Chunk metadata

Every `Chunk` carries rich provenance:

```python
chunk = chunks[0]

chunk.chunk_id                          # stable hash-based ID
chunk.text                              # chunk text (with optional heading context)
chunk.metadata.source_path             # original file path
chunk.metadata.doc_type                # PDF, DOCX, TXT, MARKDOWN ...
chunk.metadata.chunk_index             # 0-based position
chunk.metadata.total_chunks            # total chunks from this document
chunk.metadata.strategy_used           # STRUCTURAL / SEMANTIC / AGENTIC / HYBRID
chunk.metadata.content_types           # [PROSE, TABLE, CODE, ...]
chunk.metadata.section_path            # ["Chapter 1", "1.2 Background"]
chunk.metadata.page_numbers            # [3, 4]
chunk.metadata.heading_context         # "Chapter 1 > 1.2 Background"
chunk.metadata.token_estimate          # token count
chunk.metadata.char_count              # character count
chunk.metadata.semantic_similarity_to_prev   # float 0–1 or None
chunk.metadata.semantic_similarity_to_next   # float 0–1 or None
chunk.metadata.overlap_with_prev       # overlapping tokens with previous chunk
chunk.metadata.is_continuation         # True if split from a larger logical unit
chunk.metadata.agentic_rationale       # LLM's explanation for this boundary
```

### Integration with vector databases

```python
# Qdrant
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
import uuid

client = QdrantClient("localhost", port=6333)

points = [
    PointStruct(
        id=str(uuid.uuid4()),
        vector=embed(chunk.text),           # your embedding function
        payload={
            "text": chunk.text,
            "source": chunk.metadata.source_path,
            "section": chunk.metadata.section_path,
            "page": chunk.metadata.page_numbers,
            "tokens": chunk.metadata.token_estimate,
        }
    )
    for chunk in chunks
]
client.upsert(collection_name="documents", points=points)


# LlamaIndex
from llama_index.core.schema import TextNode

nodes = [
    TextNode(
        text=chunk.text,
        id_=chunk.chunk_id,
        metadata={
            "source": chunk.metadata.source_path,
            "section_path": " > ".join(chunk.metadata.section_path),
            "page_numbers": chunk.metadata.page_numbers,
        }
    )
    for chunk in chunks
]


# LangChain
from langchain_core.documents import Document as LCDocument

lc_docs = [
    LCDocument(
        page_content=chunk.text,
        metadata={
            "source": chunk.metadata.source_path,
            "chunk_id": chunk.chunk_id,
            "section": chunk.metadata.heading_context,
        }
    )
    for chunk in chunks
]
```

---

## Evaluation

SmartChunk ships a built-in evaluation framework that measures five dimensions of chunk quality:

```python
from smartchunk.evaluation import evaluate_chunks

# Optional: provide question-answer pairs for retrieval simulation
qa_pairs = [
    ("What is the refund policy?", "refunds within 30 days"),
    ("What payment methods are accepted?", "Visa, Mastercard, PayPal"),
]

report = evaluate_chunks(
    chunks=chunks,
    source_text=original_text,
    config=cfg,
    qa_pairs=qa_pairs,       # optional
)

print(report.summary())
```

Output:
```
============================================================
SmartChunk Quality Report  (12 chunks)
============================================================

Overall Score:      87.4 / 100

Coverage
  Source coverage:  94%
  Uncovered chars:  142
  Duplicate ratio:  8%

Boundary Quality
  Sentence-aligned: 83%
  Mid-sentence:     2
  Mid-word:         0

Size Distribution
  Mean tokens:      248
  Median tokens:    231
  Std tokens:       89
  Min/Max tokens:   64 / 412
  In target range:  92%
  Under minimum:    0%
  Over maximum:     8%

Context Richness
  Has section path: 100%
  Has heading ctx:  100%
  Mean section depth: 2.1

Retrieval  (2 questions)
  Hit@1:  100%
  Hit@3:  100%
  Hit@5:  100%
  MRR:    1.000
============================================================
```

### Comparing strategies

```python
from smartchunk import ChunkingPipeline, ChunkingConfig, ChunkingStrategy
from smartchunk.evaluation import evaluate_chunks

strategies = [ChunkingStrategy.STRUCTURAL, ChunkingStrategy.SEMANTIC, ChunkingStrategy.HYBRID]
results = {}

for strategy in strategies:
    cfg = ChunkingConfig(strategy=strategy, agentic_enabled=False, target_chunk_tokens=256)
    pipeline = ChunkingPipeline(cfg)
    chunks = pipeline.chunk_text(source_text)
    report = evaluate_chunks(chunks, source_text, cfg, qa_pairs=qa_pairs)
    results[strategy] = report

# Pick the best
best = max(results, key=lambda s: results[s].overall_score())
print(f"Best strategy: {best.value} (score={results[best].overall_score():.1f})")
```

---

## Configuration Reference

```python
ChunkingConfig(
    # ── Strategy ──────────────────────────────────────────────────────────
    strategy=ChunkingStrategy.HYBRID,        # STRUCTURAL | SEMANTIC | AGENTIC | HYBRID

    # ── Token limits ──────────────────────────────────────────────────────
    target_chunk_tokens=512,                 # Aim for this size
    max_chunk_tokens=1024,                   # Hard ceiling (atomic blocks may exceed)
    min_chunk_tokens=64,                     # Merge chunks smaller than this
    overlap_tokens=64,                       # Overlap between adjacent chunks

    # ── Structural stage ──────────────────────────────────────────────────
    respect_headings=True,                   # Split at heading boundaries
    max_heading_level=3,                     # Split on H1–H3 only
    preserve_tables=True,                    # Never split tables
    preserve_code_blocks=True,               # Never split code blocks

    # ── Semantic stage ────────────────────────────────────────────────────
    semantic_model="sentence-transformers/all-MiniLM-L6-v2",
    semantic_similarity_threshold=0.75,      # Split below this cosine sim
    semantic_window_size=3,                  # Sentences per sliding window

    # ── Agentic stage ─────────────────────────────────────────────────────
    agentic_model="claude-sonnet-4-20250514",
    agentic_enabled=True,                    # False = skip LLM entirely
    agentic_fallback_to_semantic=True,       # Graceful degradation
    agentic_temperature=0.0,                 # Deterministic boundaries

    # ── Hybrid cascade ────────────────────────────────────────────────────
    hybrid_structural_first=True,
    hybrid_semantic_second=True,
    hybrid_agentic_for_ambiguous=True,       # LLM only for ambiguous chunks

    # ── Output ────────────────────────────────────────────────────────────
    add_heading_context=True,                # Prepend "[Section: X > Y]"
    include_overlap=True,                    # Apply overlap_tokens
    deduplicate=True,                        # Remove exact duplicates

    # ── PDF options ───────────────────────────────────────────────────────
    pdf_ocr_fallback=True,                   # OCR for image-only pages
    pdf_extract_images=False,

    # ── Tokenizer ─────────────────────────────────────────────────────────
    tokenizer="cl100k_base",                 # tiktoken encoding name
)
```

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# Unit tests only (no file I/O, no ML models)
pytest tests/unit/ -v

# Integration tests
pytest tests/integration/ -v

# With coverage report
pytest tests/ --cov=smartchunk --cov-report=term-missing

# Skip slow tests (those requiring sentence-transformers or GPU)
pytest tests/ -v -m "not slow and not requires_gpu and not requires_api"
```

### Test markers

| Marker | Meaning |
|--------|---------|
| `slow` | Takes >10s (e.g., large document tests) |
| `requires_gpu` | Needs CUDA GPU |
| `requires_api` | Needs `ANTHROPIC_API_KEY` |
| `requires_pdf` | Needs `pdfplumber` |
| `requires_docx` | Needs `python-docx` |
| `requires_st` | Needs `sentence-transformers` |

### Quality thresholds (CI gates)

The integration tests assert minimum production-ready quality:

| Metric | Threshold |
|--------|-----------|
| Source coverage | ≥ 70% |
| Sentence-aligned starts | ≥ 50% |
| Chunks in target size range | ≥ 60% |
| Hit@3 (simulated retrieval) | ≥ 40% |
| Overall score | ≥ 40 / 100 |

---

## Design Decisions

**Why three stages?** Each strategy has different cost/quality tradeoffs. Structural chunking is essentially free but misses topic shifts within sections. Semantic chunking is inexpensive but doesn't understand document semantics. Agentic chunking is the highest quality but costs API tokens. The hybrid cascade applies the cheapest strategy first and only escalates when needed.

**Why not just use LLM for everything?** Cost and latency. A 50-page technical document has ~50K tokens. Sending it all to an LLM for chunking decisions would be expensive and slow. The hybrid approach typically sends only 10–20% of content to the LLM (the ambiguous passages).

**Why carry bounding boxes?** For citation and hallucination detection in RAG. When a retrieved chunk is used to answer a question, you can highlight the exact paragraph on the original PDF page.

**Why tiktoken over character counts?** Different models have different tokenizers. Token counts are what actually matters for context window limits. The library uses tiktoken by default but falls back to a character estimate if not installed.

---

## Project Structure

```
smartchunk/
├── smartchunk/
│   ├── __init__.py             # Public API surface
│   ├── models.py               # Core dataclasses (Chunk, Document, ChunkingConfig, ...)
│   ├── pipeline.py             # ChunkingPipeline orchestrator
│   ├── parsers/
│   │   ├── pdf_parser.py       # pdfplumber-based PDF → TextBlocks
│   │   └── docx_parser.py      # python-docx-based DOCX → TextBlocks
│   ├── chunkers/
│   │   ├── structural.py       # Heading-aware chunker
│   │   ├── semantic.py         # Embedding-based chunker
│   │   ├── agentic.py          # LLM-powered chunker (Claude)
│   │   └── hybrid.py           # Three-stage cascade
│   ├── utils/
│   │   └── token_counter.py    # tiktoken wrapper with char fallback
│   └── evaluation.py           # Quality measurement framework
├── tests/
│   ├── conftest.py             # Shared fixtures and sample documents
│   ├── unit/
│   │   ├── test_models.py
│   │   ├── test_structural_chunker.py
│   │   ├── test_semantic_chunker.py
│   │   └── test_evaluation.py
│   └── integration/
│       ├── test_pipeline.py
│       └── test_evaluation_e2e.py
├── examples/
│   └── usage.py               # Runnable examples for all strategies
├── pyproject.toml
└── README.md
```

---

## License

MIT
