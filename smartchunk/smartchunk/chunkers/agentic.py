"""
Agentic Chunker — provider-agnostic LLM-powered chunking.

Supported backends (configured via ChunkingConfig.agentic_provider):
  "anthropic"     — Claude (default)
  "openai"        — GPT-4o / GPT-4
  "azure_openai"  — GPT-4o via Azure OpenAI Service
  "ollama"        — Local Llama / Mistral / Gemma (via Ollama)
  "openai_compat" — Any OpenAI-compatible server (vLLM, LM Studio, …)
  <class path>    — Your own BaseLLMProvider subclass

You can also pass a pre-built provider instance directly:
    cfg = ChunkingConfig(agentic_provider_instance=OllamaProvider("llama3.1"))
"""

from __future__ import annotations
import json
import logging
import hashlib
from typing import List, Optional

from ..models import (
    Chunk, ChunkingConfig, ChunkingStrategy, ChunkMetadata,
    ContentType, Document, TextBlock,
)
from ..utils.token_counter import count_tokens

logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = """\
You are an expert document chunker for a RAG (Retrieval-Augmented Generation) pipeline.
Your task is to split the provided text into semantically coherent, self-contained chunks
that will be stored in a vector database and retrieved independently.

CHUNKING PRINCIPLES:
1. Each chunk should be self-contained — a reader should understand it without needing adjacent chunks.
2. Keep related ideas together; split at natural topic transitions.
3. Respect sentence boundaries — never split mid-sentence.
4. Aim for chunks of roughly {target_tokens} tokens each (range: {min_tokens}–{max_tokens}).
5. Do not artificially split short, cohesive passages just to hit a token target.
6. Headings and their immediately following content should stay together.

OUTPUT FORMAT — respond ONLY with valid JSON, no markdown fences, no preamble:
{{
  "chunks": [
    {{
      "text": "<chunk text, verbatim from input>",
      "rationale": "<one sentence explaining the split boundary>"
    }}
  ]
}}

The concatenation of all chunk "text" fields MUST exactly reproduce the input text.
"""

_USER_TEMPLATE = """\
Document section context: {context}

Text to chunk:
---
{text}
---
"""


def _chunk_id(source: str, idx: int, text: str) -> str:
    h = hashlib.sha1(f"{source}:{idx}:{text[:80]}".encode()).hexdigest()[:12]
    return f"ag_{h}"


def _clean_json(raw: str) -> str:
    """Strip accidental markdown code fences that some models emit."""
    raw = raw.strip()
    if raw.startswith("```"):
        lines = raw.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    return raw


class AgenticChunker:
    """
    LLM-powered chunker that delegates boundary decisions to any configured
    LLM provider.

    Provider resolution order:
    1. config.agentic_provider_instance — a pre-built BaseLLMProvider object.
    2. config.agentic_provider + config.agentic_provider_kwargs — resolved
       via the provider registry.
    3. Legacy fallback: defaults to "anthropic" using config.agentic_model.
    """

    def __init__(self, config: ChunkingConfig):
        self.config = config
        self._provider = None  # lazy-initialised

    def _get_provider(self):
        if self._provider is not None:
            return self._provider

        cfg = self.config

        # 1. Pre-built instance
        if getattr(cfg, "agentic_provider_instance", None) is not None:
            self._provider = cfg.agentic_provider_instance
            logger.debug("AgenticChunker using pre-built provider: %s", self._provider)
            return self._provider

        # 2. Registry lookup
        provider_name = getattr(cfg, "agentic_provider", "anthropic")
        provider_kwargs = dict(getattr(cfg, "agentic_provider_kwargs", None) or {})

        # Inject legacy config fields as defaults
        if provider_name == "anthropic":
            provider_kwargs.setdefault("model", cfg.agentic_model)
            provider_kwargs.setdefault("max_tokens", cfg.agentic_max_tokens)
            provider_kwargs.setdefault("temperature", cfg.agentic_temperature)
        elif provider_name == "openai":
            provider_kwargs.setdefault("model", getattr(cfg, "agentic_model", "gpt-4o"))
            provider_kwargs.setdefault("max_tokens", cfg.agentic_max_tokens)
            provider_kwargs.setdefault("temperature", cfg.agentic_temperature)

        try:
            from ..providers.base import get_provider
            self._provider = get_provider(provider_name, provider_kwargs)
            logger.debug("AgenticChunker resolved provider: %s", self._provider)
            return self._provider
        except Exception as e:
            logger.warning("AgenticChunker: could not init provider %r: %s", provider_name, e)
            return None

    def chunk(self, document: Document) -> List[Chunk]:
        cfg = self.config
        chunks: List[Chunk] = []
        chunk_index = 0

        passages = self._build_passages(document.blocks)

        for passage_blocks in passages:
            passage_text = "\n\n".join(b.text for b in passage_blocks if b.text.strip())
            if not passage_text.strip():
                continue
            context = " > ".join(passage_blocks[-1].section_path) if passage_blocks else ""
            new_chunks = self._chunk_passage(
                passage_text, passage_blocks, context, document, chunk_index
            )
            chunks.extend(new_chunks)
            chunk_index += len(new_chunks)

        for c in chunks:
            c.metadata.total_chunks = len(chunks)
        return chunks

    def _build_passages(self, blocks: List[TextBlock]) -> List[List[TextBlock]]:
        cfg = self.config
        budget = cfg.max_chunk_tokens * 2
        passages: List[List[TextBlock]] = []
        current: List[TextBlock] = []
        current_tokens = 0

        for block in blocks:
            t = count_tokens(block.text, cfg.tokenizer)
            if current_tokens + t > budget and current:
                passages.append(current)
                current = []
                current_tokens = 0
            current.append(block)
            current_tokens += t

        if current:
            passages.append(current)
        return passages

    def _chunk_passage(
        self,
        text: str,
        source_blocks: List[TextBlock],
        context: str,
        doc: Document,
        start_index: int,
    ) -> List[Chunk]:
        cfg = self.config
        provider = self._get_provider()

        if provider is None or not cfg.agentic_enabled:
            if cfg.agentic_fallback_to_semantic:
                return self._fallback_split(text, source_blocks, doc, start_index)
            return []

        system = _SYSTEM_PROMPT.format(
            target_tokens=cfg.target_chunk_tokens,
            min_tokens=cfg.min_chunk_tokens,
            max_tokens=cfg.max_chunk_tokens,
        )
        user = _USER_TEMPLATE.format(context=context or "N/A", text=text)

        try:
            raw = provider.complete(system, user)
            raw = _clean_json(raw)
            result = json.loads(raw)
            llm_chunks = result.get("chunks", [])
        except json.JSONDecodeError as e:
            logger.warning("AgenticChunker [%s]: JSON parse error (%s). Falling back.", provider, e)
            return self._fallback_split(text, source_blocks, doc, start_index)
        except Exception as e:
            logger.warning("AgenticChunker [%s]: provider error (%s). Falling back.", provider, e)
            return self._fallback_split(text, source_blocks, doc, start_index)

        if not llm_chunks:
            return self._fallback_split(text, source_blocks, doc, start_index)

        reconstructed = " ".join(c["text"] for c in llm_chunks)
        if not self._texts_equivalent(text, reconstructed):
            logger.warning("AgenticChunker [%s]: reconstruction mismatch. Falling back.", provider)
            return self._fallback_split(text, source_blocks, doc, start_index)

        section_path = source_blocks[-1].section_path if source_blocks else []
        h_ctx = " > ".join(section_path) if section_path else None
        pages = sorted({b.page_number for b in source_blocks if b.page_number})

        chunks: List[Chunk] = []
        provider_label = repr(provider)
        for i, lc in enumerate(llm_chunks):
            chunk_text = lc["text"].strip()
            rationale = lc.get("rationale", "")
            if cfg.add_heading_context and h_ctx:
                chunk_text = f"[Section: {h_ctx}]\n\n{chunk_text}"
            tokens = count_tokens(chunk_text, cfg.tokenizer)
            idx = start_index + i
            chunks.append(Chunk(
                chunk_id=_chunk_id(doc.source_path, idx, chunk_text),
                text=chunk_text,
                metadata=ChunkMetadata(
                    source_path=doc.source_path,
                    doc_type=doc.doc_type,
                    chunk_index=idx,
                    total_chunks=0,
                    strategy_used=ChunkingStrategy.AGENTIC,
                    content_types=[ContentType.PROSE],
                    section_path=section_path,
                    page_numbers=pages,
                    bounding_boxes=[],
                    heading_context=h_ctx,
                    char_count=len(chunk_text),
                    token_estimate=tokens,
                    agentic_rationale=rationale,
                    extra={"llm_provider": provider_label},
                ),
            ))
        return chunks

    @staticmethod
    def _texts_equivalent(a: str, b: str) -> bool:
        normalize = lambda s: " ".join(s.split())
        return normalize(a) == normalize(b)

    def _fallback_split(
        self,
        text: str,
        source_blocks: List[TextBlock],
        doc: Document,
        start_index: int,
    ) -> List[Chunk]:
        from ..utils.token_counter import split_at_token_boundary
        cfg = self.config
        sub_texts = split_at_token_boundary(
            text, cfg.target_chunk_tokens, cfg.overlap_tokens, cfg.tokenizer
        )
        section_path = source_blocks[-1].section_path if source_blocks else []
        h_ctx = " > ".join(section_path) if section_path else None
        pages = sorted({b.page_number for b in source_blocks if b.page_number})
        chunks = []
        for i, sub in enumerate(sub_texts):
            if cfg.add_heading_context and h_ctx:
                sub = f"[Section: {h_ctx}]\n\n{sub}"
            tokens = count_tokens(sub, cfg.tokenizer)
            idx = start_index + i
            chunks.append(Chunk(
                chunk_id=_chunk_id(doc.source_path, idx, sub),
                text=sub,
                metadata=ChunkMetadata(
                    source_path=doc.source_path,
                    doc_type=doc.doc_type,
                    chunk_index=idx,
                    total_chunks=0,
                    strategy_used=ChunkingStrategy.AGENTIC,
                    content_types=[ContentType.PROSE],
                    section_path=section_path,
                    page_numbers=pages,
                    bounding_boxes=[],
                    heading_context=h_ctx,
                    char_count=len(sub),
                    token_estimate=tokens,
                    is_continuation=i > 0,
                    agentic_rationale="Fallback: token-budget split (LLM unavailable)",
                ),
            ))
        return chunks
