"""
SmartChunk — Usage Examples
============================

Demonstrates the full API surface from simple to advanced usage.
Run with: python examples/usage.py
"""

from smartchunk import (
    ChunkingPipeline,
    ChunkingConfig,
    ChunkingStrategy,
)
from smartchunk.evaluation import evaluate_chunks
from smartchunk.models import DocumentType


# ── Example 1: Zero-config — sensible defaults ────────────────────────────────

def example_zero_config():
    print("\n" + "="*60)
    print("Example 1: Zero-config (Hybrid strategy, default settings)")
    print("="*60)

    pipeline = ChunkingPipeline()  # Defaults: HYBRID, 512 target tokens
    chunks = pipeline.chunk_text(SAMPLE_TEXT, "demo.md", DocumentType.MARKDOWN)

    print(f"Produced {len(chunks)} chunks")
    for i, c in enumerate(chunks[:3]):
        print(f"\n  Chunk {i+1}: [{c.metadata.token_estimate} tokens] "
              f"Section: {c.metadata.section_path}")
        print(f"  {c.text[:120]}...")


# ── Example 2: Structural chunking (fast, no ML models needed) ────────────────

def example_structural():
    print("\n" + "="*60)
    print("Example 2: Structural chunking")
    print("="*60)

    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.STRUCTURAL,
        target_chunk_tokens=256,
        max_chunk_tokens=512,
        respect_headings=True,
        add_heading_context=True,
        preserve_tables=True,
        preserve_code_blocks=True,
    )
    pipeline = ChunkingPipeline(cfg)
    chunks = pipeline.chunk_text(SAMPLE_TEXT)

    print(f"Produced {len(chunks)} structural chunks")
    for c in chunks:
        section = " > ".join(c.metadata.section_path) or "(no section)"
        print(f"  [{c.metadata.token_estimate:4d} tok] {section}: {c.text[:80].strip()!r}")


# ── Example 3: Semantic chunking (requires sentence-transformers) ─────────────

def example_semantic():
    print("\n" + "="*60)
    print("Example 3: Semantic chunking")
    print("="*60)

    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.SEMANTIC,
        semantic_model="sentence-transformers/all-MiniLM-L6-v2",
        semantic_similarity_threshold=0.75,
        semantic_window_size=3,
        target_chunk_tokens=200,
        agentic_enabled=False,
    )
    pipeline = ChunkingPipeline(cfg)
    chunks = pipeline.chunk_text(SAMPLE_TEXT)

    print(f"Produced {len(chunks)} semantic chunks")
    for c in chunks[:4]:
        sim_next = f"{c.metadata.semantic_similarity_to_next:.3f}" \
                   if c.metadata.semantic_similarity_to_next is not None else "N/A"
        print(f"  [{c.metadata.token_estimate:4d} tok] sim_next={sim_next}: "
              f"{c.text[:80].strip()!r}")


# ── Example 4: Agentic chunking (requires ANTHROPIC_API_KEY) ─────────────────

def example_agentic():
    print("\n" + "="*60)
    print("Example 4: Agentic chunking (LLM-powered)")
    print("="*60)

    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.AGENTIC,
        agentic_model="claude-sonnet-4-20250514",
        agentic_enabled=True,
        agentic_fallback_to_semantic=True,
        target_chunk_tokens=256,
    )
    pipeline = ChunkingPipeline(cfg)
    chunks = pipeline.chunk_text(SAMPLE_TEXT)

    print(f"Produced {len(chunks)} agentic chunks")
    for c in chunks[:4]:
        rationale = c.metadata.agentic_rationale or "N/A"
        print(f"  [{c.metadata.token_estimate:4d} tok] Rationale: {rationale[:80]}")
        print(f"    {c.text[:80].strip()!r}")


# ── Example 5: Hybrid chunking (production recommended) ──────────────────────

def example_hybrid():
    print("\n" + "="*60)
    print("Example 5: Hybrid chunking (RECOMMENDED for production)")
    print("="*60)

    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.HYBRID,
        # Stage 1: Structural
        respect_headings=True,
        max_heading_level=3,
        preserve_tables=True,
        preserve_code_blocks=True,
        # Stage 2: Semantic re-splitting
        semantic_similarity_threshold=0.75,
        # Stage 3: Agentic for ambiguous boundaries
        agentic_enabled=True,          # Set False to skip LLM calls
        hybrid_agentic_for_ambiguous=True,
        # Output
        target_chunk_tokens=256,
        max_chunk_tokens=512,
        min_chunk_tokens=64,
        overlap_tokens=32,
        add_heading_context=True,
        deduplicate=True,
    )
    pipeline = ChunkingPipeline(cfg)
    chunks = pipeline.chunk_text(SAMPLE_TEXT)

    print(f"Produced {len(chunks)} hybrid chunks")
    for c in chunks[:5]:
        print(f"  [{c.metadata.token_estimate:4d} tok] "
              f"overlap={c.metadata.overlap_with_prev} "
              f"section={c.metadata.section_path}")


# ── Example 6: Quality evaluation ─────────────────────────────────────────────

def example_evaluation():
    print("\n" + "="*60)
    print("Example 6: Quality Evaluation")
    print("="*60)

    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.STRUCTURAL,
        agentic_enabled=False,
        target_chunk_tokens=200,
    )
    pipeline = ChunkingPipeline(cfg)
    chunks = pipeline.chunk_text(SAMPLE_TEXT, "demo.md", DocumentType.MARKDOWN)

    qa_pairs = [
        ("What is machine learning?", "subset of artificial intelligence"),
        ("What is supervised learning?", "labeled training data"),
        ("What are neural networks?", "layers of interconnected nodes"),
        ("What is the difference between training and inference?", "predictions on new data"),
    ]

    report = evaluate_chunks(chunks, SAMPLE_TEXT, cfg, qa_pairs=qa_pairs)
    print(report.summary())


# ── Example 7: File chunking ──────────────────────────────────────────────────

def example_file_chunking():
    """Demonstrates chunking a real file (PDF or DOCX)."""
    print("\n" + "="*60)
    print("Example 7: File chunking (PDF/DOCX)")
    print("="*60)

    pipeline = ChunkingPipeline(ChunkingConfig(
        strategy=ChunkingStrategy.HYBRID,
        agentic_enabled=False,
        target_chunk_tokens=512,
    ))

    # Uncomment and set path to a real file:
    # chunks = pipeline.chunk_file("my_document.pdf")
    # chunks = pipeline.chunk_file("my_document.docx")
    # for c in chunks:
    #     print(f"  [{c.metadata.token_estimate} tok] p.{c.metadata.page_numbers}: {c.text[:80]}")

    print("  (Set a real file path to run this example)")


# ── Example 8: Strategy comparison ────────────────────────────────────────────

def example_compare_strategies():
    print("\n" + "="*60)
    print("Example 8: Comparing strategies on same document")
    print("="*60)

    strategies = [
        ChunkingStrategy.STRUCTURAL,
        ChunkingStrategy.SEMANTIC,
    ]

    for strategy in strategies:
        cfg = ChunkingConfig(
            strategy=strategy,
            agentic_enabled=False,
            target_chunk_tokens=200,
            hybrid_agentic_for_ambiguous=False,
        )
        pipeline = ChunkingPipeline(cfg)
        chunks = pipeline.chunk_text(SAMPLE_TEXT)
        report = evaluate_chunks(chunks, SAMPLE_TEXT, cfg)
        print(f"\n  {strategy.value.upper()}: "
              f"{len(chunks)} chunks, "
              f"score={report.overall_score():.1f}, "
              f"coverage={report.coverage.coverage_ratio:.1%}, "
              f"in_range={report.size.target_zone_ratio:.1%}")


# ── Sample text ────────────────────────────────────────────────────────────────

SAMPLE_TEXT = """
# Machine Learning Fundamentals

Machine learning is a subset of artificial intelligence that enables systems to learn
automatically from experience. Rather than being explicitly programmed, these systems
improve their performance on tasks through exposure to data.

## Core Concepts

### Training and Inference

During training, a model learns patterns from labeled or unlabeled data. The model's
parameters are adjusted to minimize a loss function. After training, the model performs
inference — making predictions on new, unseen data.

### Supervised Learning

Supervised learning uses labeled training data where the correct output is known for
each input. Common applications include image classification, spam detection, and
sentiment analysis. The model learns a mapping from inputs to outputs.

### Neural Networks

Neural networks are computing systems inspired by biological neural networks in the brain.
They consist of layers of interconnected nodes (neurons) that process information. Deep
learning refers to neural networks with many hidden layers.

## Applications

Machine learning has been applied across many domains:
- Healthcare: disease diagnosis, drug discovery
- Finance: fraud detection, algorithmic trading
- Transportation: autonomous vehicles, route optimization
- Natural language: translation, text generation, summarization

## Evaluation Metrics

Model performance is measured using metrics appropriate to the task. For classification,
common metrics include accuracy, precision, recall, and F1 score. For regression tasks,
mean squared error (MSE) and R-squared are widely used.
""".strip()


if __name__ == "__main__":
    example_zero_config()
    example_structural()
    # example_semantic()   # uncomment if sentence-transformers installed
    # example_agentic()    # uncomment if ANTHROPIC_API_KEY set
    example_hybrid()
    example_evaluation()
    example_file_chunking()
    example_compare_strategies()
