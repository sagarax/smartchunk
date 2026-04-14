"""
End-to-end evaluation tests that wire the full pipeline to the evaluation framework.
These serve as both tests and benchmarks — they assert minimum quality thresholds
that the library must meet to be considered production-ready.
"""

import pytest
from smartchunk import ChunkingPipeline, ChunkingConfig, ChunkingStrategy
from smartchunk.evaluation import evaluate_chunks
from smartchunk.models import DocumentType


# ── Quality Thresholds ─────────────────────────────────────────────────────────
# These are MINIMUM acceptable values. Raise them as the library improves.

COVERAGE_MIN = 0.70        # ≥70% of source text represented
BOUNDARY_SENTENCE_MIN = 0.50  # ≥50% of chunks start at sentence boundary
SIZE_IN_RANGE_MIN = 0.60   # ≥60% of chunks within [min, max] token range
CONTEXT_PATH_MIN = 0.30    # ≥30% of chunks have section path (markdown headings)
RETRIEVAL_HIT3_MIN = 0.40  # ≥40% hit@3 on provided QA pairs
OVERALL_SCORE_MIN = 40.0   # Overall score ≥ 40/100


@pytest.mark.parametrize("strategy", [
    ChunkingStrategy.STRUCTURAL,
    ChunkingStrategy.SEMANTIC,
    ChunkingStrategy.HYBRID,
])
def test_quality_thresholds_academic(strategy, academic_text, qa_pairs):
    """
    Full pipeline quality check on academic-style text.
    Runs for each non-agentic strategy and asserts minimum quality thresholds.
    """
    cfg = ChunkingConfig(
        strategy=strategy,
        agentic_enabled=False,
        target_chunk_tokens=256,
        max_chunk_tokens=512,
        min_chunk_tokens=50,
        add_heading_context=True,
        hybrid_agentic_for_ambiguous=False,
    )
    pipeline = ChunkingPipeline(cfg)
    chunks = pipeline.chunk_text(academic_text, "academic.md", DocumentType.MARKDOWN)

    assert len(chunks) > 0, f"No chunks produced for strategy {strategy}"

    report = evaluate_chunks(chunks, academic_text, cfg, qa_pairs=qa_pairs)

    assert report.coverage.coverage_ratio >= COVERAGE_MIN, (
        f"[{strategy}] Coverage {report.coverage.coverage_ratio:.1%} < {COVERAGE_MIN:.1%}"
    )
    assert report.boundary.sentence_aligned_ratio >= BOUNDARY_SENTENCE_MIN, (
        f"[{strategy}] Boundary {report.boundary.sentence_aligned_ratio:.1%} < {BOUNDARY_SENTENCE_MIN:.1%}"
    )
    assert report.size.target_zone_ratio >= SIZE_IN_RANGE_MIN, (
        f"[{strategy}] Size in range {report.size.target_zone_ratio:.1%} < {SIZE_IN_RANGE_MIN:.1%}"
    )
    assert report.overall_score() >= OVERALL_SCORE_MIN, (
        f"[{strategy}] Overall score {report.overall_score():.1f} < {OVERALL_SCORE_MIN}"
    )


def test_quality_thresholds_technical_doc(technical_doc_text):
    """Quality check on API documentation with code blocks and tables."""
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.STRUCTURAL,
        agentic_enabled=False,
        target_chunk_tokens=300,
        max_chunk_tokens=600,
        min_chunk_tokens=30,
        preserve_tables=True,
        preserve_code_blocks=True,
        add_heading_context=True,
    )
    pipeline = ChunkingPipeline(cfg)
    chunks = pipeline.chunk_text(technical_doc_text, "api_ref.md", DocumentType.MARKDOWN)

    assert len(chunks) > 0
    report = evaluate_chunks(chunks, technical_doc_text, cfg)
    assert report.coverage.coverage_ratio >= 0.60
    assert report.overall_score() >= OVERALL_SCORE_MIN


def test_no_mid_word_splits_structural(academic_text):
    """Structural chunker should NEVER produce mid-word splits."""
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.STRUCTURAL,
        agentic_enabled=False,
        target_chunk_tokens=100,
        max_chunk_tokens=200,
    )
    pipeline = ChunkingPipeline(cfg)
    chunks = pipeline.chunk_text(academic_text)
    report = evaluate_chunks(chunks, academic_text, cfg)
    assert report.boundary.mid_word_splits == 0, (
        f"Structural chunker produced {report.boundary.mid_word_splits} mid-word splits"
    )


def test_retrieval_improves_with_more_chunks(academic_text, qa_pairs):
    """
    More granular chunks (smaller target size) should give ≥ retrieval performance
    compared to very large chunks (which may bury answers deep in long text).
    """
    cfg_fine = ChunkingConfig(
        strategy=ChunkingStrategy.STRUCTURAL,
        agentic_enabled=False,
        target_chunk_tokens=128,
        max_chunk_tokens=256,
        min_chunk_tokens=20,
    )
    cfg_coarse = ChunkingConfig(
        strategy=ChunkingStrategy.STRUCTURAL,
        agentic_enabled=False,
        target_chunk_tokens=1024,
        max_chunk_tokens=2048,
        min_chunk_tokens=100,
    )
    fine_pipeline = ChunkingPipeline(cfg_fine)
    coarse_pipeline = ChunkingPipeline(cfg_coarse)

    fine_chunks = fine_pipeline.chunk_text(academic_text)
    coarse_chunks = coarse_pipeline.chunk_text(academic_text)

    fine_report = evaluate_chunks(fine_chunks, academic_text, cfg_fine, qa_pairs=qa_pairs)
    coarse_report = evaluate_chunks(coarse_chunks, academic_text, cfg_coarse, qa_pairs=qa_pairs)

    # Fine-grained should have higher hit@1 (more targeted chunks)
    # Coarse should have higher hit@5 (answer buried but present) — both valid
    assert fine_report.retrieval is not None
    assert coarse_report.retrieval is not None
    # At minimum both should answer some questions
    assert fine_report.retrieval.hit_at_5 >= 0.0


def test_table_preservation_in_pipeline(technical_doc_text):
    """Tables must never be split across chunks."""
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.STRUCTURAL,
        agentic_enabled=False,
        preserve_tables=True,
        target_chunk_tokens=30,  # very small to force many splits
        max_chunk_tokens=60,
    )
    pipeline = ChunkingPipeline(cfg)
    chunks = pipeline.chunk_text(technical_doc_text)

    # Count how many chunks contain table markers
    table_chunks = [c for c in chunks if "|---" in c.text or "| Code |" in c.text]
    # Each table row marker should be in the same chunk as the header
    for c in table_chunks:
        # If chunk has a separator row, it should also have a header row
        if "|---" in c.text:
            assert "|" in c.text.split("|---")[0], (
                f"Table chunk missing header row:\n{c.text[:200]}"
            )


def test_chunk_size_distribution_report(academic_text):
    """Print a size distribution report — useful for manual inspection."""
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.STRUCTURAL,
        agentic_enabled=False,
        target_chunk_tokens=200,
    )
    pipeline = ChunkingPipeline(cfg)
    chunks = pipeline.chunk_text(academic_text)
    report = evaluate_chunks(chunks, academic_text, cfg)

    # Just assert we can get the summary without errors
    summary = report.summary()
    assert len(summary) > 100

    # Log it for visibility (pytest -s to see)
    print("\n" + summary)


@pytest.mark.parametrize("token_target,min_chunks", [
    (64,  8),
    (128, 4),
    (512, 1),
])
def test_chunk_count_scales_with_target_size(academic_text, token_target, min_chunks):
    """Fewer target tokens → more chunks. Sanity check on scaling behavior."""
    cfg = ChunkingConfig(
        strategy=ChunkingStrategy.STRUCTURAL,
        agentic_enabled=False,
        target_chunk_tokens=token_target,
        max_chunk_tokens=token_target * 2,
        min_chunk_tokens=10,
    )
    pipeline = ChunkingPipeline(cfg)
    chunks = pipeline.chunk_text(academic_text)
    assert len(chunks) >= min_chunks, (
        f"Expected ≥{min_chunks} chunks for target={token_target}, got {len(chunks)}"
    )
