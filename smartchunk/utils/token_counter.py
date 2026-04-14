"""
Token counting utilities — backed by tiktoken with a char-based fallback.
"""

from __future__ import annotations
from functools import lru_cache
from typing import Optional

_tiktoken_available = False
try:
    import tiktoken
    _tiktoken_available = True
except ImportError:
    pass


@lru_cache(maxsize=4)
def _get_encoding(encoding_name: str):
    if not _tiktoken_available:
        return None
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        return None


def count_tokens(text: str, encoding: str = "cl100k_base") -> int:
    """Return the number of tokens in *text* using tiktoken if available."""
    enc = _get_encoding(encoding)
    if enc is not None:
        return len(enc.encode(text))
    # Fallback: ~4 chars per token for English
    return max(1, len(text) // 4)


def truncate_to_tokens(text: str, max_tokens: int, encoding: str = "cl100k_base") -> str:
    """Truncate *text* to at most *max_tokens* tokens."""
    enc = _get_encoding(encoding)
    if enc is not None:
        tokens = enc.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return enc.decode(tokens[:max_tokens])
    # Char fallback
    char_limit = max_tokens * 4
    return text[:char_limit]


def split_at_token_boundary(
    text: str,
    max_tokens: int,
    overlap_tokens: int = 0,
    encoding: str = "cl100k_base",
) -> list[str]:
    """
    Split *text* into chunks of at most *max_tokens*, with optional overlap.
    Returns a list of text strings.
    """
    enc = _get_encoding(encoding)
    if enc is not None:
        tokens = enc.encode(text)
        if len(tokens) <= max_tokens:
            return [text]
        chunks = []
        start = 0
        while start < len(tokens):
            end = min(start + max_tokens, len(tokens))
            chunks.append(enc.decode(tokens[start:end]))
            start = end - overlap_tokens if overlap_tokens < max_tokens else end
        return chunks
    # Char fallback
    char_max = max_tokens * 4
    char_overlap = overlap_tokens * 4
    if len(text) <= char_max:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + char_max, len(text))
        chunks.append(text[start:end])
        start = end - char_overlap if char_overlap < char_max else end
    return chunks
