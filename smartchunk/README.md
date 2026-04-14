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
| **Agentic chunking** | Delegates boundary decisions to an LLM for maximum quality on ambiguous passages |
| **Multi-provider support** | Anthropic Claude, OpenAI, Azure OpenAI, Ollama (local Llama/Mistral), or any OpenAI-compatible server |
| **Hybrid cascade** | Structural → Semantic → Agentic in a cost-efficient pipeline |
| **Rich metadata** | Every chunk carries section path, page numbers, bounding boxes, similarity scores, and LLM rationale |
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
       │ (headings)  │    │ (embeddings) │   │  (any LLM)   │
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
2. **Stage 2 — Semantic**: Chunks that exceed the token target are re-split using embedding cosine similarity. A rolling window of sentences is embedded; splits happen where similarity drops below the threshold.
3. **Stage 3 — Agentic**: Chunks flagged as "ambiguous" are sent to an LLM, which returns semantically optimal boundaries with a rationale for each split.

---

## Installation

```bash
# Minimal — structural chunking of text/markdown, no ML models needed
pip install smartchunk

# With document parser support
pip install "smartchunk[pdf]"          # PDF parsing (pdfplumber)
pip install "smartchunk[docx]"         # DOCX parsing (python-docx)
pip install "smartchunk[ocr]"          # OCR fallback for scanned PDFs

# With semantic chunking
pip install "smartchunk[semantic]"     # sentence-transformers + numpy

# With LLM provider support (pick one or more)
pip install "smartchunk[anthropic]"    # Claude via Anthropic API
pip install "smartchunk[openai]"       # GPT-4o via OpenAI API
pip install "smartchunk[azure]"        # GPT-4o via Azure OpenAI (+ azure-identity)
pip install "smartchunk[ollama]"       # Local models via Ollama

# Everything
pip install "smartchunk[all]"
```

---

## Quick Start

```python
from smartchunk import ChunkingPipeline, ChunkingConfig, ChunkingStrategy

# Zero-config — sensible defaults (Hybrid strategy, Anthropic provider)
pipeline = ChunkingPipeline()
chunks = pipeline.chunk_file("my_document.pdf")

for chunk in chunks:
    print(f"[{chunk.metadata.token_estimate} tok] {chunk.metadata.section_path}")
    print(chunk.text[:200])
    print()
```

---

## LLM Providers

SmartChunk supports multiple LLM backends for the agentic chunking stage. Select one via `agentic_provider` in `ChunkingConfig`, or pass a pre-built provider instance for full control.

### Anthropic (Claude) — Default

```python
cfg = ChunkingConfig(
    strategy=ChunkingStrategy.AGENTIC,
    agentic_provider="anthropic",               # default, can be omitted
    agentic_model="claude-sonnet-4-20250514",
    target_chunk_tokens=256,
)
```

Set your key: `export ANTHROPIC_API_KEY=sk-ant-...`

### OpenAI

```python
cfg = ChunkingConfig(
    strategy=ChunkingStrategy.AGENTIC,
    agentic_provider="openai",
    agentic_provider_kwargs={"model": "gpt-4o"},
    target_chunk_tokens=256,
)
```

Set your key: `export OPENAI_API_KEY=sk-...`

### Azure OpenAI

```python
cfg = ChunkingConfig(
    strategy=ChunkingStrategy.AGENTIC,
    agentic_provider="azure_openai",
    agentic_provider_kwargs={
        "deployment":   "gpt-4o-prod",                        # your deployment name
        "endpoint":     "https://mycompany.openai.azure.com", # your resource endpoint
        "api_version":  "2024-02-01",
        # api_key reads from AZURE_OPENAI_API_KEY env var if omitted
    },
    target_chunk_tokens=256,
)
```

Or with Azure AD / Managed Identity (no API key needed):

```python
from smartchunk import AzureOpenAIProvider, ChunkingConfig

provider = AzureOpenAIProvider(
    deployment="gpt-4o-prod",
    endpoint="https://mycompany.openai.azure.com",
    use_azure_ad=True,      # requires: pip install azure-identity
    api_version="2024-02-01",
)
cfg = ChunkingConfig(
    agentic_provider_instance=provider,
    target_chunk_tokens=256,
)
```

Required env vars for Azure:

| Variable | Description |
|----------|-------------|
| `AZURE_OPENAI_API_KEY` | Your Azure OpenAI resource key |
| `AZURE_OPENAI_ENDPOINT` | Resource URL, e.g. `https://myco.openai.azure.com` |
| `AZURE_OPENAI_DEPLOYMENT` | Deployment name (e.g. `gpt-4o-prod`) |
| `AZURE_OPENAI_API_VERSION` | API version (default: `2024-02-01`) |

### Ollama (Local Llama / Mistral / Gemma)

```python
cfg = ChunkingConfig(
    strategy=ChunkingStrategy.AGENTIC,
    agentic_provider="ollama",
    agentic_provider_kwargs={
        "model": "llama3.1",
        # host defaults to http://localhost:11434
    },
    agentic_fallback_to_semantic=True,  # if Ollama isn't running
    target_chunk_tokens=256,
)
```

Before use: `ollama pull llama3.1 && ollama serve`

### OpenAI-Compatible Servers (vLLM, LM Studio, Together AI, …)

```python
from smartchunk import OpenAICompatProvider, ChunkingConfig

provider = OpenAICompatProvider(
    model="meta-llama/Llama-3.1-8B-Instruct",
    base_url="http://localhost:8000/v1",   # your server
    api_key="vllm",                         # any string for local servers
)
cfg = ChunkingConfig(agentic_provider_instance=provider)
```

### Custom Provider

Implement `BaseLLMProvider` to connect any backend:

```python
from smartchunk.providers import BaseLLMProvider

class MyGatewayProvider(BaseLLMProvider):
    def complete(self, system: str, user: str) -> str:
        # call your internal LLM gateway here
        return my_gateway.call(system=system, user=user)

cfg = ChunkingConfig(agentic_provider_instance=MyGatewayProvider())
```

---

## Chunking Strategies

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
chunks = ChunkingPipeline(cfg).chunk_file("report.pdf")


# ── 2. Semantic — topic-aware boundaries via embeddings ───────────────────────
cfg = ChunkingConfig(
    strategy=ChunkingStrategy.SEMANTIC,
    semantic_model="sentence-transformers/all-MiniLM-L6-v2",
    semantic_similarity_threshold=0.75,
    semantic_window_size=3,
    target_chunk_tokens=300,
)
chunks = ChunkingPipeline(cfg).chunk_file("research_paper.pdf")


# ── 3. Agentic — LLM decides boundaries ──────────────────────────────────────
cfg = ChunkingConfig(
    strategy=ChunkingStrategy.AGENTIC,
    agentic_provider="azure_openai",
    agentic_provider_kwargs={
        "deployment": "gpt-4o-prod",
        "endpoint": "https://myco.openai.azure.com",
    },
    target_chunk_tokens=256,
    agentic_fallback_to_semantic=True,
)
chunks = ChunkingPipeline(cfg).chunk_file("contract.docx")

for chunk in chunks:
    if chunk.metadata.agentic_rationale:
        print(f"LLM rationale: {chunk.metadata.agentic_rationale}")
    print(f"Provider: {chunk.metadata.extra.get('llm_provider')}")


# ── 4. Hybrid — production recommended ───────────────────────────────────────
cfg = ChunkingConfig(
    strategy=ChunkingStrategy.HYBRID,
    respect_headings=True,
    max_heading_level=3,
    preserve_tables=True,
    preserve_code_blocks=True,
    semantic_similarity_threshold=0.75,
    agentic_enabled=True,
    agentic_provider="azure_openai",         # or "anthropic", "openai", "ollama"
    agentic_provider_kwargs={
        "deployment": "gpt-4o-prod",
        "endpoint": "https://myco.openai.azure.com",
    },
    hybrid_agentic_for_ambiguous=True,       # LLM only on ambiguous chunks
    target_chunk_tokens=512,
    max_chunk_tokens=1024,
    min_chunk_tokens=64,
    overlap_tokens=64,
    add_heading_context=True,
    deduplicate=True,
)
chunks = ChunkingPipeline(cfg).chunk_file("technical_manual.pdf")
```

---

## Chunk Metadata

Every `Chunk` carries full provenance:

```python
chunk = chunks[0]

chunk.chunk_id                               # stable hash-based ID
chunk.text                                   # chunk text (with optional section prefix)
chunk.metadata.source_path                  # original file path
chunk.metadata.doc_type                     # PDF, DOCX, TXT, MARKDOWN …
chunk.metadata.chunk_index                  # 0-based position in the document
chunk.metadata.total_chunks                 # total chunks produced
chunk.metadata.strategy_used               # STRUCTURAL / SEMANTIC / AGENTIC / HYBRID
chunk.metadata.content_types               # [PROSE, TABLE, CODE, …]
chunk.metadata.section_path                # ["Chapter 1", "1.2 Background"]
chunk.metadata.page_numbers                # [3, 4]
chunk.metadata.heading_context             # "Chapter 1 > 1.2 Background"
chunk.metadata.token_estimate              # token count
chunk.metadata.char_count                  # character count
chunk.metadata.semantic_similarity_to_prev # float 0–1 or None
chunk.metadata.semantic_similarity_to_next # float 0–1 or None
chunk.metadata.overlap_with_prev           # overlapping tokens with previous chunk
chunk.metadata.is_continuation             # True if split from a larger logical unit
chunk.metadata.agentic_rationale           # LLM's explanation for this boundary
chunk.metadata.extra["llm_provider"]       # which provider produced this chunk
```

---

## Integration with Vector Databases

```python
# Qdrant
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
import uuid

client = QdrantClient("localhost", port=6333)
points = [
    PointStruct(
        id=str(uuid.uuid4()),
        vector=embed(chunk.text),
        payload={
            "text":    chunk.text,
            "source":  chunk.metadata.source_path,
            "section": chunk.metadata.section_path,
            "page":    chunk.metadata.page_numbers,
            "tokens":  chunk.metadata.token_estimate,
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
            "source":       chunk.metadata.source_path,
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
            "source":   chunk.metadata.source_path,
            "chunk_id": chunk.chunk_id,
            "section":  chunk.metadata.heading_context,
        }
    )
    for chunk in chunks
]
```

---

## Evaluation

```python
from smartchunk.evaluation import evaluate_chunks

qa_pairs = [
    ("What is the refund policy?",          "refunds within 30 days"),
    ("What payment methods are accepted?",  "Visa, Mastercard, PayPal"),
]

report = evaluate_chunks(
    chunks=chunks,
    source_text=original_text,
    config=cfg,
    qa_pairs=qa_pairs,       # optional
)

print(report.summary())
# Overall Score:      87.4 / 100
# Coverage:           94%
# Sentence-aligned:   83%
# In target range:    92%
# Hit@3:              100%
```

### Comparing strategies

```python
strategies = [ChunkingStrategy.STRUCTURAL, ChunkingStrategy.SEMANTIC, ChunkingStrategy.HYBRID]
results = {}

for strategy in strategies:
    cfg = ChunkingConfig(strategy=strategy, agentic_enabled=False, target_chunk_tokens=256)
    chunks = ChunkingPipeline(cfg).chunk_text(source_text)
    results[strategy] = evaluate_chunks(chunks, source_text, cfg, qa_pairs=qa_pairs)

best = max(results, key=lambda s: results[s].overall_score())
print(f"Best: {best.value} — score={results[best].overall_score():.1f}")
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
    overlap_tokens=64,                       # Context overlap between adjacent chunks

    # ── Structural stage ──────────────────────────────────────────────────
    respect_headings=True,                   # Split at heading boundaries
    max_heading_level=3,                     # Split on H1–H3 only
    preserve_tables=True,                    # Never split tables
    preserve_code_blocks=True,               # Never split code blocks

    # ── Semantic stage ────────────────────────────────────────────────────
    semantic_model="sentence-transformers/all-MiniLM-L6-v2",
    semantic_similarity_threshold=0.75,      # Split below this cosine sim
    semantic_window_size=3,                  # Sentences per sliding window

    # ── Agentic stage — provider ──────────────────────────────────────────
    # Option A: choose by name
    agentic_provider="anthropic",            # "anthropic" | "openai" | "azure_openai"
                                             # | "ollama" | "openai_compat" | class path
    agentic_provider_kwargs={},              # constructor kwargs for the chosen provider

    # Option B: pass a pre-built instance (takes priority over Option A)
    agentic_provider_instance=None,          # any BaseLLMProvider subclass

    # Legacy convenience fields (used as defaults for agentic_provider="anthropic")
    agentic_model="claude-sonnet-4-20250514",
    agentic_max_tokens=1024,
    agentic_temperature=0.0,
    agentic_enabled=True,                    # False = skip LLM entirely
    agentic_fallback_to_semantic=True,       # Graceful degradation if provider fails

    # ── Hybrid cascade ────────────────────────────────────────────────────
    hybrid_structural_first=True,
    hybrid_semantic_second=True,
    hybrid_agentic_for_ambiguous=True,       # LLM only for ambiguous chunks

    # ── Output ────────────────────────────────────────────────────────────
    add_heading_context=True,                # Prepend "[Section: X > Y]"
    include_overlap=True,
    deduplicate=True,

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
# All tests
pytest tests/ -v

# Unit tests only (no file I/O, no ML models, no API keys)
pytest tests/unit/ -v

# Integration tests
pytest tests/integration/ -v

# Provider tests only
pytest tests/unit/test_providers.py -v

# With coverage
pytest tests/ --cov=smartchunk --cov-report=term-missing

# Skip tests requiring live API keys or GPU
pytest tests/ -v -m "not requires_api and not requires_gpu and not requires_ollama"

# Run only Azure OpenAI tests (requires credentials)
pytest tests/ -v -m "requires_azure"
```

### Test markers

| Marker | Meaning |
|--------|---------|
| `slow` | Takes >10s (large document tests) |
| `requires_gpu` | Needs CUDA GPU |
| `requires_api` | Needs any live API key |
| `requires_anthropic` | Needs `ANTHROPIC_API_KEY` |
| `requires_openai` | Needs `OPENAI_API_KEY` |
| `requires_azure` | Needs Azure OpenAI credentials |
| `requires_ollama` | Needs a running Ollama server |
| `requires_pdf` | Needs `pdfplumber` |
| `requires_docx` | Needs `python-docx` |
| `requires_st` | Needs `sentence-transformers` |

### CI quality gates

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

**Why multiple providers?** Enterprise teams often can't send data to third-party APIs. Azure OpenAI runs in your own tenant. Ollama runs entirely on-premises. The provider abstraction lets you swap backends with one config change — and add your own in minutes.

**Why not just use LLM for everything?** Cost and latency. A 50-page technical document has ~50K tokens. Sending it all to an LLM for chunking decisions would be expensive and slow. The hybrid approach typically invokes the LLM on only 10–20% of content (the ambiguous passages).

**Why carry bounding boxes?** For citation and hallucination detection in RAG. When a retrieved chunk is used to answer a question, you can highlight the exact paragraph on the original PDF page.

**Why tiktoken over character counts?** Different models have different tokenizers. Token counts are what actually matters for context window limits. The library uses tiktoken by default but falls back to a character estimate if not installed.

---

## Project Structure

```
smartchunk/
├── smartchunk/
│   ├── __init__.py             # Public API surface
│   ├── models.py               # Core dataclasses (Chunk, Document, ChunkingConfig, …)
│   ├── pipeline.py             # ChunkingPipeline orchestrator
│   ├── evaluation.py           # Quality measurement framework
│   ├── parsers/
│   │   ├── pdf_parser.py       # pdfplumber-based PDF → TextBlocks
│   │   └── docx_parser.py      # python-docx-based DOCX → TextBlocks
│   ├── chunkers/
│   │   ├── structural.py       # Heading-aware chunker
│   │   ├── semantic.py         # Embedding-based chunker
│   │   ├── agentic.py          # Provider-agnostic LLM-powered chunker
│   │   └── hybrid.py           # Three-stage cascade
│   ├── providers/
│   │   ├── base.py             # BaseLLMProvider protocol + registry
│   │   ├── anthropic_provider.py
│   │   ├── openai_provider.py  # OpenAIProvider + OpenAICompatProvider
│   │   ├── azure_openai_provider.py
│   │   └── ollama_provider.py
│   └── utils/
│       └── token_counter.py    # tiktoken wrapper with char fallback
├── tests/
│   ├── conftest.py             # Shared fixtures and sample documents
│   ├── unit/
│   │   ├── test_models.py
│   │   ├── test_structural_chunker.py
│   │   ├── test_semantic_chunker.py
│   │   ├── test_evaluation.py
│   │   └── test_providers.py   # Provider abstraction layer tests
│   └── integration/
│       ├── test_pipeline.py
│       └── test_evaluation_e2e.py
├── examples/
│   ├── usage.py                # All chunking strategies
│   └── providers.py            # All LLM provider configurations
├── pyproject.toml
└── README.md
```

---

## License

MIT
