"""
Medical Graph RAG - Towards Safe Medical Large Language Model via Graph Retrieval-Augmented Generation

A Graph RAG system specifically designed for medical applications with hierarchical knowledge graphs.
Supports both OpenAI and Qwen models for flexible deployment scenarios.
"""

__version__ = "0.1.0"
__author__ = "Medical Graph RAG Team"
__description__ = "Medical Graph RAG system with Qwen integration for safe medical language models"

# Import main components for easy access
try:
    from nano_graphrag import GraphRAG, QueryParam
except ImportError:
    # Handle case where packages aren't installed yet
    GraphRAG = None
    QueryParam = None

__all__ = [
    "__version__",
    "__author__",
    "__description__",
    "GraphRAG",
    "QueryParam",
]
