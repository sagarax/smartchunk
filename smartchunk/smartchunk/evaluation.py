"""
SmartChunk Evaluation Framework
================================

Measures chunk quality along multiple dimensions:

1. COVERAGE     — Is all source text represented in at least one chunk?
2. BOUNDARY     — Do chunks start/end at clean sentence boundaries?
3. SIZE         — Are chunk sizes within the configured target range?
4. COHERENCE    — How semantically uniform is each chunk? (requires embeddings)
5. CONTEXT      — How much useful context (section path, heading) do chunks carry?
6. RETRIEVAL    — Simulated Q&A hit-rate using gold-standard question-answer pairs.

Usage:
    from smartchunk.evaluation import evaluate_chunks, ChunkQualityReport

    report = evaluate_chunks(chunks, source_text, config, qa_pairs=qa_pairs)
    print(report.summary())
"""

from __future__ import annotations
import re
import statistics
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any

from smartchunk.models import Chunk, ChunkingConfig
from smartchunk.utils.token_counter import count_tokens


# ── Metric Dataclasses ─────────────────────────────────────────────────────────

@dataclass
class CoverageMetrics:
    coverage_ratio: float          # 0–1: fraction of source chars in some chunk
    uncovered_chars: int
    duplicate_ratio: float         # fraction of chunk chars that are duplicated


@dataclass
class BoundaryMetrics:
    sentence_aligned_ratio: float  # 0–1: chunks starting at sentence boundary
    mid_sentence_splits: int
    mid_word_splits: int


@dataclass
class SizeMetrics:
    mean_tokens: float
    median_tokens: float
    std_tokens: float
    min_tokens: int
    max_tokens: int
    under_min_ratio: float         # fraction of chunks below min_chunk_tokens
    over_max_ratio: float          # fraction of chunks above max_chunk_tokens
    target_zone_ratio: float       # fraction within [min, max]


@dataclass
class ContextMetrics:
    has_section_path_ratio: float  # fraction of chunks with non-empty section_path
    has_heading_context_ratio: float
    mean_section_depth: float


@dataclass
class RetrievalMetrics:
    hit_at_1: float                # Fraction of questions where top-1 chunk contains answer
    hit_at_3: float                # Fraction where any of top-3 contains answer
    hit_at_5: float
    mean_reciprocal_rank: float
    evaluated_questions: int


@dataclass
class ChunkQualityReport:
    coverage: CoverageMetrics
    boundary: BoundaryMetrics
    size: SizeMetrics
    context: ContextMetrics
    retrieval: Optional[RetrievalMetrics]
    total_chunks: int
    config: ChunkingConfig

    def overall_score(self) -> float:
        """
        Weighted composite score 0–100.

        Weights:
          Coverage     25%
          Boundary     20%
          Size         20%
          Context      15%
          Retrieval    20%  (skipped if no QA pairs → redistributed)
        """
        weights = {
            "coverage": 0.25,
            "boundary": 0.20,
            "size": 0.20,
            "context": 0.15,
            "retrieval": 0.20,
        }
        scores = {
            "coverage": (
                self.coverage.coverage_ratio * 0.7
                + max(0.0, 1.0 - self.coverage.duplicate_ratio) * 0.3
            ),
            "boundary": (
                self.boundary.sentence_aligned_ratio * 0.7
                + max(0.0, 1.0 - self.boundary.mid_word_splits / max(self.total_chunks, 1)) * 0.3
            ),
            "size": self.size.target_zone_ratio,
            "context": (
                self.context.has_section_path_ratio * 0.5
                + self.context.has_heading_context_ratio * 0.5
            ),
        }

        if self.retrieval:
            scores["retrieval"] = (
                self.retrieval.hit_at_1 * 0.5
                + self.retrieval.hit_at_3 * 0.3
                + self.retrieval.mean_reciprocal_rank * 0.2
            )
        else:
            # Redistribute retrieval weight
            total_other = sum(v for k, v in weights.items() if k != "retrieval")
            weights = {k: v / total_other for k, v in weights.items() if k != "retrieval"}

        return sum(scores[k] * weights[k] for k in scores) * 100

    def summary(self) -> str:
        lines = [
            "=" * 60,
            f"SmartChunk Quality Report  ({self.total_chunks} chunks)",
            "=" * 60,
            "",
            f"Overall Score:      {self.overall_score():.1f} / 100",
            "",
            "Coverage",
            f"  Source coverage:  {self.coverage.coverage_ratio:.1%}",
            f"  Uncovered chars:  {self.coverage.uncovered_chars}",
            f"  Duplicate ratio:  {self.coverage.duplicate_ratio:.1%}",
            "",
            "Boundary Quality",
            f"  Sentence-aligned: {self.boundary.sentence_aligned_ratio:.1%}",
            f"  Mid-sentence:     {self.boundary.mid_sentence_splits}",
            f"  Mid-word:         {self.boundary.mid_word_splits}",
            "",
            "Size Distribution",
            f"  Mean tokens:      {self.size.mean_tokens:.0f}",
            f"  Median tokens:    {self.size.median_tokens:.0f}",
            f"  Std tokens:       {self.size.std_tokens:.0f}",
            f"  Min/Max tokens:   {self.size.min_tokens} / {self.size.max_tokens}",
            f"  In target range:  {self.size.target_zone_ratio:.1%}",
            f"  Under minimum:    {self.size.under_min_ratio:.1%}",
            f"  Over maximum:     {self.size.over_max_ratio:.1%}",
            "",
            "Context Richness",
            f"  Has section path: {self.context.has_section_path_ratio:.1%}",
            f"  Has heading ctx:  {self.context.has_heading_context_ratio:.1%}",
            f"  Mean section depth: {self.context.mean_section_depth:.1f}",
        ]

        if self.retrieval:
            lines += [
                "",
                f"Retrieval  ({self.retrieval.evaluated_questions} questions)",
                f"  Hit@1:  {self.retrieval.hit_at_1:.1%}",
                f"  Hit@3:  {self.retrieval.hit_at_3:.1%}",
                f"  Hit@5:  {self.retrieval.hit_at_5:.1%}",
                f"  MRR:    {self.retrieval.mean_reciprocal_rank:.3f}",
            ]
        else:
            lines.append("\nRetrieval: N/A (no QA pairs provided)")

        lines.append("=" * 60)
        return "\n".join(lines)


# ── Evaluation Functions ───────────────────────────────────────────────────────

def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def evaluate_coverage(chunks: List[Chunk], source_text: str) -> CoverageMetrics:
    """Check how much of the source text is represented in chunks."""
    norm_source = _normalize(source_text)
    norm_chunks = [_normalize(c.text) for c in chunks]

    # Simple character coverage: check each 50-char window of source
    window = 50
    covered = 0
    total_windows = max(1, len(norm_source) - window)
    for i in range(0, len(norm_source) - window, window):
        fragment = norm_source[i:i + window]
        if any(fragment in nc for nc in norm_chunks):
            covered += 1

    coverage_ratio = covered / max(1, total_windows // window + 1)

    # Duplicate detection
    all_chunk_text = " ".join(norm_chunks)
    total_chars = sum(len(c) for c in norm_chunks)
    unique_chars = len(set(all_chunk_text))  # rough proxy
    dup_ratio = max(0.0, (total_chars - len(norm_source)) / max(total_chars, 1))

    uncovered = max(0, len(norm_source) - sum(len(nc) for nc in norm_chunks))

    return CoverageMetrics(
        coverage_ratio=min(1.0, coverage_ratio),
        uncovered_chars=uncovered,
        duplicate_ratio=min(1.0, dup_ratio),
    )


def evaluate_boundaries(chunks: List[Chunk]) -> BoundaryMetrics:
    """Assess whether chunk boundaries fall at sentence/word boundaries."""
    sentence_end_pattern = re.compile(r'[.!?]\s*$')
    sentence_start_pattern = re.compile(r'^[A-Z\[\"\']')
    mid_word_pattern = re.compile(r'\w$')  # ends in middle of word

    sentence_aligned = 0
    mid_sentence = 0
    mid_word = 0

    for chunk in chunks:
        text = chunk.text.strip()
        if not text:
            continue

        # Check if starts at sentence boundary
        start_ok = bool(sentence_start_pattern.match(text))
        if start_ok:
            sentence_aligned += 1

        # Check if ends mid-sentence (no terminal punctuation)
        if not sentence_end_pattern.search(text):
            mid_sentence += 1

        # Check if ends mid-word
        if mid_word_pattern.search(text):
            mid_word += 1

    n = max(len(chunks), 1)
    return BoundaryMetrics(
        sentence_aligned_ratio=sentence_aligned / n,
        mid_sentence_splits=mid_sentence,
        mid_word_splits=mid_word,
    )


def evaluate_sizes(chunks: List[Chunk], config: ChunkingConfig) -> SizeMetrics:
    """Evaluate the size distribution of chunks against configured targets."""
    if not chunks:
        return SizeMetrics(0, 0, 0, 0, 0, 0, 0, 0)

    token_counts = [c.metadata.token_estimate for c in chunks]
    n = len(token_counts)

    return SizeMetrics(
        mean_tokens=statistics.mean(token_counts),
        median_tokens=statistics.median(token_counts),
        std_tokens=statistics.stdev(token_counts) if n > 1 else 0.0,
        min_tokens=min(token_counts),
        max_tokens=max(token_counts),
        under_min_ratio=sum(1 for t in token_counts if t < config.min_chunk_tokens) / n,
        over_max_ratio=sum(1 for t in token_counts if t > config.max_chunk_tokens) / n,
        target_zone_ratio=sum(
            1 for t in token_counts
            if config.min_chunk_tokens <= t <= config.max_chunk_tokens
        ) / n,
    )


def evaluate_context(chunks: List[Chunk]) -> ContextMetrics:
    n = max(len(chunks), 1)
    has_path = sum(1 for c in chunks if c.metadata.section_path) / n
    has_heading = sum(1 for c in chunks if c.metadata.heading_context) / n
    mean_depth = statistics.mean(
        len(c.metadata.section_path) for c in chunks
    ) if chunks else 0.0
    return ContextMetrics(
        has_section_path_ratio=has_path,
        has_heading_context_ratio=has_heading,
        mean_section_depth=mean_depth,
    )


def evaluate_retrieval(
    chunks: List[Chunk],
    qa_pairs: List[Tuple[str, str]],
    top_k: int = 5,
) -> RetrievalMetrics:
    """
    Simulated retrieval evaluation using exact-string matching as a proxy
    for embedding similarity. For production use, replace the _retrieve
    function with your actual vector search.

    Args:
        chunks: List of Chunk objects to search.
        qa_pairs: List of (question, answer_fragment) pairs.
                  answer_fragment is a substring expected to appear in the
                  correct chunk(s).
        top_k: Maximum number of chunks to retrieve per question.
    """
    if not qa_pairs:
        return RetrievalMetrics(0, 0, 0, 0, 0)

    def _retrieve(query: str, k: int) -> List[Chunk]:
        """
        Keyword overlap retrieval proxy.
        In production: replace with cosine similarity over embeddings.
        """
        query_words = set(re.findall(r'\w+', query.lower()))
        scored = []
        for chunk in chunks:
            chunk_words = set(re.findall(r'\w+', chunk.text.lower()))
            score = len(query_words & chunk_words) / max(len(query_words), 1)
            scored.append((score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:k]]

    hit1 = hit3 = hit5 = 0
    mrr_sum = 0.0

    for question, answer_fragment in qa_pairs:
        retrieved = _retrieve(question, top_k)
        answer_norm = _normalize(answer_fragment)

        hit_rank = None
        for rank, chunk in enumerate(retrieved, start=1):
            if answer_norm in _normalize(chunk.text):
                hit_rank = rank
                break

        if hit_rank is not None:
            if hit_rank == 1:
                hit1 += 1
            if hit_rank <= 3:
                hit3 += 1
            if hit_rank <= 5:
                hit5 += 1
            mrr_sum += 1.0 / hit_rank

    n = len(qa_pairs)
    return RetrievalMetrics(
        hit_at_1=hit1 / n,
        hit_at_3=hit3 / n,
        hit_at_5=hit5 / n,
        mean_reciprocal_rank=mrr_sum / n,
        evaluated_questions=n,
    )


def evaluate_chunks(
    chunks: List[Chunk],
    source_text: str,
    config: ChunkingConfig,
    qa_pairs: Optional[List[Tuple[str, str]]] = None,
) -> ChunkQualityReport:
    """
    Run all quality metrics and return a ChunkQualityReport.

    Args:
        chunks:      Output from any SmartChunk chunker.
        source_text: The original full text (for coverage checking).
        config:      The ChunkingConfig used to produce the chunks.
        qa_pairs:    Optional list of (question, answer_substring) for retrieval eval.
    """
    return ChunkQualityReport(
        coverage=evaluate_coverage(chunks, source_text),
        boundary=evaluate_boundaries(chunks),
        size=evaluate_sizes(chunks, config),
        context=evaluate_context(chunks),
        retrieval=evaluate_retrieval(chunks, qa_pairs) if qa_pairs else None,
        total_chunks=len(chunks),
        config=config,
    )
