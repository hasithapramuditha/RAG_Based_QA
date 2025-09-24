"""
RAG-Based Question Answering System

A comprehensive system for document-based question answering using
Retrieval-Augmented Generation (RAG) with semantic search and LLM generation.
"""

__version__ = "1.0.0"
__author__ = "RAG QA System"
__description__ = "RAG-based Question Answering System with Streamlit UI"

from .rag_chain import create_rag_chain, RAGChain
from .preprocessing import DocumentProcessor
from .embeddings import create_embedding_generator, create_langchain_embeddings
from .retrieval import VectorRetriever, create_vector_retriever
from .generation import LLMGenerator, RAGGenerator, create_llm_generator, create_rag_generator
from .evaluation import RAGEvaluator, run_comprehensive_evaluation

__all__ = [
    "create_rag_chain",
    "RAGChain",
    "DocumentProcessor", 
    "create_embedding_generator",
    "create_langchain_embeddings",
    "VectorRetriever",
    "create_vector_retriever",
    "LLMGenerator",
    "RAGGenerator",
    "create_llm_generator",
    "create_rag_generator",
    "RAGEvaluator",
    "run_comprehensive_evaluation"
]
