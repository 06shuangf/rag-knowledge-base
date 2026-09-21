"""RAG Knowledge Base: retrieval-augmented QA over local documents.

Hybrid retrieval (BM25 + TF-IDF cosine, fused with RRF) feeding a GLM
generator that must cite chunk ids. Retrieval runs 100% locally.
"""

from .config import load_settings
from .indexer import KnowledgeIndex

__all__ = ["load_settings", "KnowledgeIndex"]
