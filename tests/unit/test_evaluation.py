"""
Tests for the evaluation framework.
"""

import pytest
from smartchunk.models import (
    Chunk, ChunkingConfig, ChunkingStrategy, ChunkMetadata,
    ContentType, DocumentType,
)
from smartchunk.evaluation import (
    evaluate_chunks, evaluate_coverage, evaluate_boundaries,
    evaluate_sizes, evaluate_context, evaluate_retrieval,
    ChunkQualityReport,
)
from smartchunk.utils.token_counter import count_tokens


SOURCE_TEXT = """
Machine learning is a branch of artificial intelligence. It focuses on building systems that
learn from data. Supervised learning uses labeled training examples. Unsupervised learning
finds hidden patterns without labels. Reinforcement learning trains agents via rewards.
Neural networks are inspired by the human brain. Deep learning uses many-layered networks.
Natural language processing enables machines to understand text. Computer vision processes
images and video. Transfer learning reuses pretrained models for new tasks.
""".strip()


def make_chunk(text, section_path=None, heading_context=None, idx=0, total=1):
    tokens = count_tokens(text)
    meta = ChunkMetadata(
        source_path="test.pdf",
        doc_type=DocumentType.PDF,
        chunk_index=idx,
        total_chunks=total,
        strategy_used=ChunkingStrategy.STRUCTURAL,
        content_types=[ContentType.PROSE],
        section_path=section_path or [],
        page_numbers=[1],
        bounding_boxes=[],
        heading_context=heading_context,
        char_count=len(text),
        token_estimate=tokens,
    )
    return Chunk(chunk_id=f"chunk_{idx}", text=text, metadata=meta)


class TestCoverageMetrics:
    def test_full_coverage(self):
        # One chunk containing the entire source
        chunks = [make_chunk(SOURCE_TEXT)]
        metrics = evaluate_coverage(chunks, SOURCE_TEXT)
        assert metrics.coverage_ratio > 0.8

    def test_no_coverage(self):
        chunks = [make_chunk("Completely unrelated content about cooking.")]
        metrics = evaluate_coverage(chunks, SOURCE_TEXT)
        assert metrics.coverage_ratio < 0.5

    def test_partial_coverage(self):
        half = SOURCE_TEXT[:len(SOURCE_TEXT) // 2]
        chunks = [make_chunk(half)]
        metrics = evaluate_coverage(chunks, SOURCE_TEXT)
        assert 0.0 < metrics.coverage_ratio < 1.0

    def test_duplicate_detection(self):
        # Same chunk repeated → high duplicate ratio
        chunks = [make_chunk(SOURCE_TEXT), make_chunk(SOURCE_TEXT)]
        metrics = evaluate_coverage(chunks, SOURCE_TEXT)
        assert metrics.duplicate_ratio > 0.0

    def test_empty_chunks(self):
        metrics = evaluate_coverage([], SOURCE_TEXT)
        assert metrics.coverage_ratio == 0.0 or metrics.uncovered_chars > 0


class TestBoundaryMetrics:
    def test_well_formed_boundaries(self):
        chunks = [
            make_chunk("Machine learning is a branch of artificial intelligence."),
            make_chunk("It focuses on building systems that learn from data."),
        ]
        metrics = evaluate_boundaries(chunks)
        assert metrics.sentence_aligned_ratio > 0.5

    def test_mid_word_detection(self):
        chunks = [make_chunk("This chunk ends mid-wor")]
        metrics = evaluate_boundaries(chunks)
        assert metrics.mid_word_splits >= 1

    def test_empty_chunks(self):
        metrics = evaluate_boundaries([])
        assert metrics.sentence_aligned_ratio == 0.0
        assert metrics.mid_sentence_splits == 0

    def test_all_clean_chunks(self):
        chunks = [
            make_chunk("First sentence here."),
            make_chunk("Second sentence here."),
            make_chunk("Third sentence here."),
        ]
        metrics = evaluate_boundaries(chunks)
        assert metrics.mid_word_splits == 0


class TestSizeMetrics:
    def get_config(self, min_t=64, max_t=512, target_t=256):
        return ChunkingConfig(
            min_chunk_tokens=min_t,
            max_chunk_tokens=max_t,
            target_chunk_tokens=target_t,
        )

    def test_in_range(self):
        # Create chunks that are clearly within range
        text = "word " * 100  # ~25 tokens
        cfg = self.get_config(min_t=5, max_t=500)
        chunks = [make_chunk(text) for _ in range(5)]
        metrics = evaluate_sizes(chunks, cfg)
        assert metrics.target_zone_ratio == 1.0
        assert metrics.under_min_ratio == 0.0
        assert metrics.over_max_ratio == 0.0

    def test_over_max(self):
        text = "word " * 3000  # ~750 tokens
        cfg = self.get_config(max_t=200)
        chunks = [make_chunk(text)]
        metrics = evaluate_sizes(chunks, cfg)
        assert metrics.over_max_ratio == 1.0

    def test_under_min(self):
        text = "Hi."
        cfg = self.get_config(min_t=100)
        chunks = [make_chunk(text)]
        metrics = evaluate_sizes(chunks, cfg)
        assert metrics.under_min_ratio == 1.0

    def test_statistics_accuracy(self):
        tokens_list = [50, 100, 150]
        cfg = self.get_config(min_t=10, max_t=500)
        chunks = [make_chunk("word " * t) for t in tokens_list]
        # Re-assign token estimates directly for precision
        for i, c in enumerate(chunks):
            c.metadata.token_estimate = tokens_list[i]
        metrics = evaluate_sizes(chunks, cfg)
        assert abs(metrics.mean_tokens - 100) < 5
        assert metrics.min_tokens <= 50
        assert metrics.max_tokens >= 150

    def test_empty_chunks(self):
        cfg = self.get_config()
        metrics = evaluate_sizes([], cfg)
        assert metrics.mean_tokens == 0


class TestContextMetrics:
    def test_all_have_context(self):
        chunks = [
            make_chunk("text", section_path=["Ch1"], heading_context="Ch1"),
            make_chunk("text", section_path=["Ch1", "1.1"], heading_context="Ch1 > 1.1"),
        ]
        metrics = evaluate_context(chunks)
        assert metrics.has_section_path_ratio == 1.0
        assert metrics.has_heading_context_ratio == 1.0
        assert metrics.mean_section_depth >= 1.0

    def test_none_have_context(self):
        chunks = [make_chunk("text"), make_chunk("other")]
        metrics = evaluate_context(chunks)
        assert metrics.has_section_path_ratio == 0.0
        assert metrics.has_heading_context_ratio == 0.0

    def test_partial_context(self):
        chunks = [
            make_chunk("text", section_path=["Ch1"]),
            make_chunk("text"),
        ]
        metrics = evaluate_context(chunks)
        assert metrics.has_section_path_ratio == 0.5


class TestRetrievalMetrics:
    def make_chunks_from_source(self):
        sentences = SOURCE_TEXT.split(". ")
        return [make_chunk(s + ".", idx=i, total=len(sentences)) for i, s in enumerate(sentences)]

    def test_perfect_retrieval(self):
        chunks = self.make_chunks_from_source()
        qa = [("What is machine learning?", "branch of artificial intelligence")]
        metrics = evaluate_retrieval(chunks, qa)
        assert metrics.evaluated_questions == 1
        assert metrics.hit_at_5 > 0.0

    def test_no_answers_found(self):
        chunks = [make_chunk("Completely irrelevant content.")]
        qa = [("quantum physics question", "eigenvalue of the Hamiltonian")]
        metrics = evaluate_retrieval(chunks, qa)
        assert metrics.hit_at_1 == 0.0
        assert metrics.hit_at_5 == 0.0

    def test_mrr_calculation(self):
        # Build chunk where answer is at rank 1
        chunks = [
            make_chunk("Machine learning is artificial intelligence."),
            make_chunk("Unrelated text about cooking recipes."),
        ]
        qa = [("machine learning", "Machine learning is artificial")]
        metrics = evaluate_retrieval(chunks, qa, top_k=2)
        assert metrics.mean_reciprocal_rank > 0.0

    def test_empty_qa_pairs(self):
        chunks = [make_chunk("text")]
        metrics = evaluate_retrieval(chunks, [])
        assert metrics.evaluated_questions == 0

    def test_multiple_questions(self):
        chunks = self.make_chunks_from_source()
        qa = [
            ("supervised learning", "labeled training examples"),
            ("neural networks", "human brain"),
            ("natural language processing", "understand text"),
        ]
        metrics = evaluate_retrieval(chunks, qa)
        assert metrics.evaluated_questions == 3
        assert 0.0 <= metrics.hit_at_1 <= 1.0
        assert metrics.hit_at_3 >= metrics.hit_at_1


class TestFullEvaluation:
    def test_evaluate_chunks_no_qa(self):
        chunks = [make_chunk(SOURCE_TEXT)]
        cfg = ChunkingConfig()
        report = evaluate_chunks(chunks, SOURCE_TEXT, cfg)
        assert isinstance(report, ChunkQualityReport)
        assert report.retrieval is None
        score = report.overall_score()
        assert 0 <= score <= 100

    def test_evaluate_chunks_with_qa(self):
        chunks = [
            make_chunk("Machine learning is a branch of artificial intelligence."),
            make_chunk("Supervised learning uses labeled training examples."),
        ]
        cfg = ChunkingConfig()
        qa = [("machine learning definition", "branch of artificial intelligence")]
        report = evaluate_chunks(chunks, SOURCE_TEXT, cfg, qa_pairs=qa)
        assert report.retrieval is not None
        assert report.retrieval.evaluated_questions == 1

    def test_summary_output(self):
        chunks = [make_chunk(SOURCE_TEXT)]
        cfg = ChunkingConfig()
        report = evaluate_chunks(chunks, SOURCE_TEXT, cfg)
        summary = report.summary()
        assert "SmartChunk Quality Report" in summary
        assert "Overall Score" in summary
        assert "Coverage" in summary
        assert "Boundary" in summary
        assert "Size" in summary

    def test_overall_score_range(self):
        chunks = [make_chunk(SOURCE_TEXT, section_path=["Intro"], heading_context="Intro")]
        cfg = ChunkingConfig(min_chunk_tokens=1, max_chunk_tokens=10000)
        report = evaluate_chunks(chunks, SOURCE_TEXT, cfg)
        assert 0 <= report.overall_score() <= 100

    def test_perfect_scenario_high_score(self):
        """
        A set of clean, well-formed chunks with full coverage and context
        should score higher than a single oversized chunk with no context.
        """
        sentences = [s.strip() + "." for s in SOURCE_TEXT.split(".") if s.strip()]
        good_chunks = [
            make_chunk(s, section_path=["Section"], heading_context="Section", idx=i)
            for i, s in enumerate(sentences)
        ]
        bad_chunks = [make_chunk("unrelated text")]

        cfg = ChunkingConfig(min_chunk_tokens=1, max_chunk_tokens=10000)
        good_report = evaluate_chunks(good_chunks, SOURCE_TEXT, cfg)
        bad_report = evaluate_chunks(bad_chunks, SOURCE_TEXT, cfg)

        assert good_report.overall_score() > bad_report.overall_score()
