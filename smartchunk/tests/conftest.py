"""
Shared pytest fixtures for SmartChunk test suite.
"""

import pytest
from smartchunk.models import (
    Chunk, ChunkingConfig, ChunkingStrategy, ChunkMetadata,
    ContentType, DocumentType, Document, TextBlock,
)
from smartchunk.utils.token_counter import count_tokens


# ── Document fixtures ──────────────────────────────────────────────────────────

ACADEMIC_TEXT = """
# Abstract

This paper presents a novel approach to information retrieval using dense vector embeddings.
Our method achieves state-of-the-art performance on multiple benchmark datasets while requiring
significantly less compute than previous approaches.

# Introduction

Information retrieval (IR) is a fundamental problem in natural language processing. Traditional
approaches rely on sparse representations such as TF-IDF or BM25. While effective for keyword
matching, these methods fail to capture semantic similarity between queries and documents.

Recent advances in transformer-based language models have enabled dense retrieval systems that
encode queries and documents into a shared embedding space. Bi-encoder architectures such as
DPR and ANCE demonstrate strong performance on open-domain question answering tasks.

## Motivation

Despite strong performance, existing dense retrieval systems suffer from several limitations.
First, they require large amounts of annotated training data. Second, inference latency can be
prohibitive for real-time applications. Third, domain adaptation remains challenging.

## Contributions

In this work we make the following contributions:
1. A new training objective that improves sample efficiency
2. An efficient inference scheme reducing latency by 40%
3. A domain adaptation technique requiring only 100 labeled examples

# Methodology

## Model Architecture

Our model follows the standard bi-encoder architecture. The query encoder and document encoder
share weights, reducing model size by 50%. Both encoders are initialized from a pretrained
RoBERTa-large checkpoint.

Given a query q and document d, we compute embeddings:
  e_q = Encoder(q)
  e_d = Encoder(d)

The relevance score is computed as the dot product: score(q, d) = e_q · e_d

## Training

We train using in-batch negatives combined with hard negatives mined from a BM25 index.
The loss function is InfoNCE with temperature τ = 0.05.

Training details:
- Optimizer: AdamW, lr=1e-5
- Batch size: 64
- Epochs: 3
- Hardware: 4× A100 80GB

# Experiments

## Datasets

We evaluate on three standard benchmarks:
- Natural Questions (NQ): Open-domain QA from Google search queries
- TriviaQA: Trivia questions from quiz websites
- MS MARCO: Large-scale passage retrieval dataset

| Dataset | Train | Dev   | Test  |
|---------|-------|-------|-------|
| NQ      | 79K   | 8.7K  | 3.6K  |
| TriviaQA| 87K   | 11K   | 11K   |
| MS MARCO| 502K  | 6.9K  | 6.8K  |

## Results

Our method achieves the following retrieval accuracy (R@100):

| Method       | NQ    | TriviaQA | MS MARCO |
|--------------|-------|----------|----------|
| BM25         | 62.9  | 76.4     | 71.1     |
| DPR          | 79.4  | 79.3     | -        |
| ANCE         | 81.9  | 80.3     | 87.5     |
| Ours         | 84.2  | 82.7     | 88.9     |

## Ablation Study

We ablate key components of our approach to understand their contribution.
Removing hard negatives causes a 3.2 point drop on NQ. Removing weight sharing
causes a 1.1 point drop but doubles model size.

# Conclusion

We presented a new dense retrieval approach that is more sample-efficient and faster
than previous methods. Our results demonstrate consistent improvements across multiple
benchmarks. Future work will explore cross-lingual retrieval and multi-modal settings.
""".strip()


TECHNICAL_DOC_WITH_CODE = """
# API Reference

## Authentication

All API requests must include an Authorization header with a valid API key.

```
Authorization: Bearer YOUR_API_KEY
```

Obtain your API key from the dashboard at https://example.com/dashboard.

## Endpoints

### POST /v1/embeddings

Generate embeddings for one or more input texts.

**Request body:**
```json
{
  "model": "embed-v3",
  "input": ["text to embed", "another text"],
  "encoding_format": "float"
}
```

**Response:**
```json
{
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "index": 0,
      "embedding": [0.012, -0.034, ...]
    }
  ],
  "model": "embed-v3",
  "usage": {
    "prompt_tokens": 8,
    "total_tokens": 8
  }
}
```

### GET /v1/models

List all available models.

## Rate Limits

| Tier     | Requests/min | Tokens/min |
|----------|-------------|------------|
| Free     | 60          | 100K       |
| Pro      | 3,000       | 1M         |
| Business | 10,000      | 10M        |

Rate limit headers are included in every response:
- `X-RateLimit-Limit`: Your tier's limit
- `X-RateLimit-Remaining`: Remaining requests in current window
- `X-RateLimit-Reset`: UTC timestamp when window resets

## Error Codes

| Code | Meaning                        |
|------|--------------------------------|
| 400  | Bad request - invalid input    |
| 401  | Unauthorized - invalid API key |
| 429  | Too many requests              |
| 500  | Internal server error          |
""".strip()


QA_PAIRS_ACADEMIC = [
    ("What architecture does the model use?", "bi-encoder architecture"),
    ("What optimizer is used for training?", "AdamW"),
    ("Which datasets are used for evaluation?", "Natural Questions"),
    ("What is the relevance score formula?", "dot product"),
    ("How many labeled examples are needed for domain adaptation?", "100 labeled examples"),
    ("What is the training temperature?", "τ = 0.05"),
    ("What hardware was used for training?", "A100 80GB"),
]


# ── Pytest fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def academic_text():
    return ACADEMIC_TEXT


@pytest.fixture
def technical_doc_text():
    return TECHNICAL_DOC_WITH_CODE


@pytest.fixture
def qa_pairs():
    return QA_PAIRS_ACADEMIC


@pytest.fixture
def default_config():
    return ChunkingConfig(
        strategy=ChunkingStrategy.STRUCTURAL,
        agentic_enabled=False,
        target_chunk_tokens=300,
        max_chunk_tokens=600,
        min_chunk_tokens=50,
    )


@pytest.fixture
def simple_document():
    blocks = [
        TextBlock(
            text="Introduction",
            content_type=ContentType.HEADING,
            heading_level=1,
            section_path=["Introduction"],
        ),
        TextBlock(
            text="This section introduces the key concepts. " * 5,
            content_type=ContentType.PROSE,
            section_path=["Introduction"],
        ),
        TextBlock(
            text="Methods",
            content_type=ContentType.HEADING,
            heading_level=1,
            section_path=["Methods"],
        ),
        TextBlock(
            text="We used the following methodology. " * 5,
            content_type=ContentType.PROSE,
            section_path=["Methods"],
        ),
        TextBlock(
            text="Results",
            content_type=ContentType.HEADING,
            heading_level=1,
            section_path=["Results"],
        ),
        TextBlock(
            text="The experiments show strong performance. " * 5,
            content_type=ContentType.PROSE,
            section_path=["Results"],
        ),
    ]
    return Document(
        source_path="test_doc.pdf",
        doc_type=DocumentType.PDF,
        blocks=blocks,
        title="Test Document",
    )


@pytest.fixture
def make_chunk_fn():
    """Factory fixture for creating Chunk objects in tests."""
    def _make(text, section_path=None, idx=0, total=1, strategy=ChunkingStrategy.STRUCTURAL):
        tokens = count_tokens(text)
        meta = ChunkMetadata(
            source_path="test.pdf",
            doc_type=DocumentType.PDF,
            chunk_index=idx,
            total_chunks=total,
            strategy_used=strategy,
            content_types=[ContentType.PROSE],
            section_path=section_path or [],
            page_numbers=[1],
            bounding_boxes=[],
            heading_context=" > ".join(section_path) if section_path else None,
            char_count=len(text),
            token_estimate=tokens,
        )
        return Chunk(chunk_id=f"fixture_{idx}", text=text, metadata=meta)
    return _make


# ── Azure credential fixtures ──────────────────────────────────────────────────

import os

@pytest.fixture(scope="session")
def azure_credentials():
    """
    Session-scoped fixture that provides Azure OpenAI credentials.
    Skips the test automatically if any required env var is missing.
    """
    required = {
        "endpoint":   "AZURE_OPENAI_ENDPOINT",
        "deployment": "AZURE_OPENAI_DEPLOYMENT",
        "api_key":    "AZURE_OPENAI_API_KEY",
    }
    missing = [env for env in required.values() if not os.environ.get(env)]
    if missing:
        pytest.skip(
            f"Azure OpenAI credentials not set: {missing}. "
            "Set the env vars or run azure_test.py first."
        )
    return {
        "endpoint":    os.environ["AZURE_OPENAI_ENDPOINT"],
        "deployment":  os.environ["AZURE_OPENAI_DEPLOYMENT"],
        "api_key":     os.environ["AZURE_OPENAI_API_KEY"],
        "api_version": os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01"),
    }


@pytest.fixture(scope="session")
def azure_provider(azure_credentials):
    """Pre-built AzureOpenAIProvider for reuse across tests in the session."""
    from smartchunk import AzureOpenAIProvider
    return AzureOpenAIProvider(
        deployment=azure_credentials["deployment"],
        endpoint=azure_credentials["endpoint"],
        api_key=azure_credentials["api_key"],
        api_version=azure_credentials["api_version"],
        max_tokens=1024,
        temperature=0.0,
        timeout=60.0,
    )
