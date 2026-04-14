"""
SmartChunk — Document-aware, semantically-intelligent chunking for RAG pipelines.
"""

from .pipeline import ChunkingPipeline
from .chunkers.semantic import SemanticChunker
from .chunkers.structural import StructuralChunker
from .chunkers.agentic import AgenticChunker
from .chunkers.hybrid import HybridChunker
from .parsers.pdf_parser import PDFParser
from .parsers.docx_parser import DocxParser
from .models import (
    Chunk, ChunkMetadata, Document, ChunkingConfig,
    ChunkingStrategy, DocumentType, ContentType,
)
from .providers import (
    BaseLLMProvider, get_provider, list_providers,
    AnthropicProvider, OpenAIProvider, OpenAICompatProvider,
    AzureOpenAIProvider, OllamaProvider,
)

__version__ = "0.1.0"
__all__ = [
    # Pipeline
    "ChunkingPipeline",
    # Chunkers
    "SemanticChunker",
    "StructuralChunker",
    "AgenticChunker",
    "HybridChunker",
    # Parsers
    "PDFParser",
    "DocxParser",
    # Models
    "Chunk",
    "ChunkMetadata",
    "Document",
    "ChunkingConfig",
    "ChunkingStrategy",
    "DocumentType",
    "ContentType",
    # Providers
    "BaseLLMProvider",
    "get_provider",
    "list_providers",
    "AnthropicProvider",
    "OpenAIProvider",
    "OpenAICompatProvider",
    "AzureOpenAIProvider",
    "OllamaProvider",
]
