"""
Agentic Chunker — provider-agnostic LLM-powered chunking.

Supported backends (configured via ChunkingConfig.agentic_provider):
  "anthropic"     — Claude (default)
  "openai"        — GPT-4o / GPT-4
  "azure_openai"  — GPT-4o / GPT-35-turbo via Azure OpenAI Service
  "ollama"        — Local Llama / Mistral / Gemma (via Ollama)
  "openai_compat" — Any OpenAI-compatible server (vLLM, LM Studio, …)
  <class path>    — Your own BaseLLMProvider subclass

You can also pass a pre-built provider instance directly:
    cfg = ChunkingConfig(agentic_provider_instance=OllamaProvider("llama3.1"))
"""

from __future__ import annotations
import json
import logging
import re
import hashlib
from typing import List, Optional

from ..models import (
    Chunk, ChunkingConfig, ChunkingStrategy, ChunkMetadata,
    ContentType, Document, TextBlock,
)
from ..utils.token_counter import count_tokens

logger = logging.getLogger(__name__)


# ── Prompts ────────────────────────────────────────────────────────────────────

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

CRITICAL OUTPUT RULES:
- Respond ONLY with a valid JSON object. No markdown fences. No preamble. No explanation after the JSON.
- Use double quotes for all JSON strings.
- Escape any double quotes that appear inside text values with a backslash: \\"
- Do NOT include trailing commas.

JSON FORMAT:
{{
  "chunks": [
    {{
      "text": "chunk text verbatim from input",
      "rationale": "one sentence explaining this split boundary"
    }}
  ]
}}

The concatenation of all "text" values MUST reproduce the original input text exactly.
"""

_USER_TEMPLATE = """\
Document section context: {context}

Text to chunk:
---
{text}
---

Respond with JSON only:"""


# ── JSON cleaning and repair ───────────────────────────────────────────────────

def _clean_json(raw: str) -> str:
    """
    Strip markdown fences and leading/trailing whitespace.
    Also truncates any prose that appears after the closing brace.
    """
    raw = raw.strip()

    # Strip ```json ... ``` or ``` ... ``` fences
    if raw.startswith("```"):
        lines = raw.split("\n")
        lines = lines[1:]  # drop opening fence
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]  # drop closing fence
        raw = "\n".join(lines).strip()

    # Truncate anything after the last closing brace (prose leaking out of JSON)
    last_brace = raw.rfind("}")
    if last_brace != -1:
        raw = raw[: last_brace + 1]

    return raw.strip()


def _repair_json(raw: str) -> Optional[str]:
    """
    Attempt lightweight structural repairs on malformed JSON that models
    commonly produce, especially weaker models like gpt-35-turbo:

    1. Remove trailing commas before ] or }
    2. Fix single-quoted strings → double-quoted
    3. Truncate at the last complete chunk object if the JSON is cut off mid-stream
    4. Strip any control characters that break the parser

    Returns repaired JSON string, or None if repair is not possible.
    """
    if not raw:
        return None

    # Remove ASCII control characters (except tab/newline/CR)
    raw = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', raw)

    # Remove trailing commas before closing brackets/braces
    raw = re.sub(r',\s*([\]}])', r'\1', raw)

    # Replace smart/curly quotes with straight ones
    raw = raw.replace('\u201c', '"').replace('\u201d', '"')
    raw = raw.replace('\u2018', "'").replace('\u2019', "'")

    # If the JSON ends mid-chunk-object (truncated response), try to salvage
    # the complete chunks that were emitted before the truncation point.
    if not raw.rstrip().endswith("}"):
        # Find all complete chunk objects already present
        chunk_objects = re.findall(
            r'\{\s*"text"\s*:\s*"(?:[^"\\]|\\.)*"\s*,\s*"rationale"\s*:\s*"(?:[^"\\]|\\.)*"\s*\}',
            raw,
            re.DOTALL,
        )
        if chunk_objects:
            repaired = '{"chunks": [' + ", ".join(chunk_objects) + "]}"
            logger.debug("JSON repair: salvaged %d complete chunk objects from truncated response", len(chunk_objects))
            return repaired
        return None

    return raw


def _parse_llm_response(raw: str) -> Optional[List[dict]]:
    """
    Attempt to parse the LLM response into a list of chunk dicts.
    Tries clean → repair in order, logging what worked.
    Returns the list of chunk dicts, or None if all attempts fail.
    """
    cleaned = _clean_json(raw)

    # Attempt 1: parse as-is after cleaning
    try:
        result = json.loads(cleaned)
        return result.get("chunks", [])
    except json.JSONDecodeError:
        pass

    # Attempt 2: repair then parse
    repaired = _repair_json(cleaned)
    if repaired:
        try:
            result = json.loads(repaired)
            chunks = result.get("chunks", [])
            if chunks:
                logger.debug("JSON repair succeeded — recovered %d chunks", len(chunks))
                return chunks
        except json.JSONDecodeError:
            pass

    # Attempt 3: extract text values directly with regex as last resort
    # This is deliberately lenient — catches cases where rationale is broken
    # but the text content is intact.
    text_matches = re.findall(
        r'"text"\s*:\s*"((?:[^"\\]|\\.)*)"',
        cleaned,
        re.DOTALL,
    )
    if text_matches:
        logger.debug(
            "JSON repair (regex fallback): extracted %d text values", len(text_matches)
        )
        return [{"text": t.replace('\\"', '"'), "rationale": "recovered"} for t in text_matches]

    return None


# ── ID helper ──────────────────────────────────────────────────────────────────

def _chunk_id(source: str, idx: int, text: str) -> str:
    h = hashlib.sha1(f"{source}:{idx}:{text[:80]}".encode()).hexdigest()[:12]
    return f"ag_{h}"


# ── Main class ─────────────────────────────────────────────────────────────────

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

        # Inject legacy config fields as defaults for backward compatibility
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
            return self._fallback_split(text, source_blocks, doc, start_index)

        system = _SYSTEM_PROMPT.format(
            target_tokens=cfg.target_chunk_tokens,
            min_tokens=cfg.min_chunk_tokens,
            max_tokens=cfg.max_chunk_tokens,
        )
        user = _USER_TEMPLATE.format(context=context or "N/A", text=text)

        raw = ""
        try:
            raw = provider.complete(system, user)
        except Exception as e:
            logger.warning(
                "AgenticChunker [%s]: provider error (%s). Falling back.", provider, e
            )
            return self._fallback_split(text, source_blocks, doc, start_index)

        # Parse with repair — handles gpt-35-turbo and other weaker models
        llm_chunks = _parse_llm_response(raw)

        if not llm_chunks:
            logger.warning(
                "AgenticChunker [%s]: could not parse response (raw[:200]=%r). Falling back.",
                provider, raw[:200],
            )
            return self._fallback_split(text, source_blocks, doc, start_index)

        # Validate reconstruction using word-overlap so content mismatches
        # are caught regardless of whether the lengths happen to be similar.
        reconstructed = " ".join(c.get("text", "") for c in llm_chunks)
        if not self._texts_equivalent(text, reconstructed):
            overlap = self._word_overlap(text, reconstructed)
            if overlap < 0.5:
                logger.warning(
                    "AgenticChunker [%s]: low word-overlap (%.0f%%) — LLM may have "                    "hallucinated or changed the text. Falling back.",
                    provider, overlap * 100,
                )
                return self._fallback_split(text, source_blocks, doc, start_index)
            logger.debug(
                "AgenticChunker [%s]: reconstruction partial (overlap=%.0f%%) — accepted.",
                provider, overlap * 100,
            )

        # Build Chunk objects
        section_path = source_blocks[-1].section_path if source_blocks else []
        h_ctx = " > ".join(section_path) if section_path else None
        pages = sorted({b.page_number for b in source_blocks if b.page_number})
        provider_label = repr(provider)

        chunks: List[Chunk] = []
        for i, lc in enumerate(llm_chunks):
            chunk_text = lc.get("text", "").strip()
            if not chunk_text:
                continue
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

        if not chunks:
            return self._fallback_split(text, source_blocks, doc, start_index)

        return chunks

    @staticmethod
    def _texts_equivalent(a: str, b: str) -> bool:
        normalize = lambda s: " ".join(s.split())
        return normalize(a) == normalize(b)

    @staticmethod
    def _word_overlap(original: str, reconstructed: str) -> float:
        """
        Return the fraction of words in *original* that appear in *reconstructed*.
        Used to catch cases where the LLM hallucinated or replaced content.
        Returns 1.0 if original is empty (nothing to check).
        """
        import re
        orig_words = set(re.findall(r'\w+', original.lower()))
        if not orig_words:
            return 1.0
        recon_words = set(re.findall(r'\w+', reconstructed.lower()))
        return len(orig_words & recon_words) / len(orig_words)

    def _fallback_split(
        self,
        text: str,
        source_blocks: List[TextBlock],
        doc: Document,
        start_index: int,
    ) -> List[Chunk]:
        """Sentence-boundary-aware fallback when the LLM is unavailable or fails."""
        cfg = self.config
        section_path = source_blocks[-1].section_path if source_blocks else []
        h_ctx = " > ".join(section_path) if section_path else None
        pages = sorted({b.page_number for b in source_blocks if b.page_number})

        # Split on sentence boundaries first, then group by token budget
        sub_texts = self._sentence_split(text, cfg.target_chunk_tokens, cfg.tokenizer)

        chunks = []
        for i, sub in enumerate(sub_texts):
            if not sub.strip():
                continue
            display = sub
            if cfg.add_heading_context and h_ctx:
                display = f"[Section: {h_ctx}]\n\n{sub}"
            tokens = count_tokens(display, cfg.tokenizer)
            idx = start_index + i
            chunks.append(Chunk(
                chunk_id=_chunk_id(doc.source_path, idx, display),
                text=display,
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
                    char_count=len(display),
                    token_estimate=tokens,
                    is_continuation=i > 0,
                    agentic_rationale="Fallback: sentence-boundary split (LLM parse failed)",
                ),
            ))
        return chunks

    @staticmethod
    def _sentence_split(text: str, target_tokens: int, tokenizer: str) -> List[str]:
        """
        Split text into groups of sentences that fit within target_tokens.
        Uses regex sentence splitting — no NLTK/spaCy needed.
        """
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z"\'])', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return [text] if text.strip() else []

        groups: List[str] = []
        current_sentences: List[str] = []
        current_tokens = 0

        for sent in sentences:
            sent_tokens = count_tokens(sent, tokenizer)
            if current_tokens + sent_tokens > target_tokens and current_sentences:
                groups.append(" ".join(current_sentences))
                current_sentences = []
                current_tokens = 0
            current_sentences.append(sent)
            current_tokens += sent_tokens

        if current_sentences:
            groups.append(" ".join(current_sentences))

        return groups
