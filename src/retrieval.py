"""
Vector retrieval module using FAISS for efficient similarity search.
"""

import os
import logging
import pickle
from typing import List, Dict, Any, Tuple
import numpy as np
import faiss
from langchain.schema import Document
from langchain.vectorstores import FAISS
from langchain.vectorstores.base import VectorStore

from .embeddings import create_langchain_embeddings
from .config import VECTOR_STORE_PATH, TOP_K_RESULTS, SIMILARITY_THRESHOLD

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorRetriever:
    """Handles vector storage and retrieval using FAISS."""
    
    def __init__(self, embeddings_model=None, vector_store_path: str = VECTOR_STORE_PATH):
        """
        Initialize the vector retriever.
        
        Args:
            embeddings_model: LangChain embeddings model
            vector_store_path: Path to store/load vector database
        """
        self.vector_store_path = vector_store_path
        self.embeddings = embeddings_model or create_langchain_embeddings()
        self.vector_store = None
        self.is_initialized = False
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(vector_store_path), exist_ok=True)
    
    def build_vector_store(self, documents: List[Document]) -> None:
        """
        Build FAISS vector store from documents.
        
        Args:
            documents: List of Langchain Document objects
        """
        if not documents:
            logger.warning("No documents provided for vector store creation")
            return
        
        logger.info(f"Building vector store with {len(documents)} documents...")
        
        try:
            # Create FAISS vector store
            self.vector_store = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )
            
            self.is_initialized = True
            logger.info("Vector store built successfully")
            
        except Exception as e:
            logger.error(f"Error building vector store: {str(e)}")
            raise
    
    def save_vector_store(self, path: str = None) -> None:
        """
        Save vector store to disk.
        
        Args:
            path: Path to save the vector store (uses default if None)
        """
        if not self.is_initialized:
            logger.warning("Vector store not initialized, cannot save")
            return
        
        save_path = path or self.vector_store_path
        
        try:
            self.vector_store.save_local(save_path)
            logger.info(f"Vector store saved to {save_path}")
        except Exception as e:
            logger.error(f"Error saving vector store: {str(e)}")
            raise
    
    def load_vector_store(self, path: str = None) -> bool:
        """
        Load vector store from disk.
        
        Args:
            path: Path to load the vector store from (uses default if None)
            
        Returns:
            True if loaded successfully, False otherwise
        """
        load_path = path or self.vector_store_path
        
        if not os.path.exists(load_path):
            logger.info(f"Vector store not found at {load_path}")
            return False
        
        try:
            self.vector_store = FAISS.load_local(
                load_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            self.is_initialized = True
            logger.info(f"Vector store loaded from {load_path}")
            return True
        except Exception as e:
            logger.error(f"Error loading vector store: {str(e)}")
            return False
    
    def retrieve_documents(
        self, 
        query: str, 
        k: int = TOP_K_RESULTS,
        similarity_threshold: float = SIMILARITY_THRESHOLD
    ) -> List[Tuple[Document, float]]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Query text
            k: Number of documents to retrieve
            similarity_threshold: Minimum similarity score threshold
            
        Returns:
            List of tuples (document, similarity_score)
        """
        if not self.is_initialized:
            logger.error("Vector store not initialized")
            return []
        
        try:
            # Retrieve documents with similarity scores
            docs_with_scores = self.vector_store.similarity_search_with_score(
                query, k=k
            )
            
            # Filter by similarity threshold
            filtered_docs = [
                (doc, score) for doc, score in docs_with_scores
                if score >= similarity_threshold
            ]
            
            logger.info(f"Retrieved {len(filtered_docs)} documents for query")
            return filtered_docs
            
        except Exception as e:
            logger.error(f"Error retrieving documents: {str(e)}")
            return []
    
    def get_retriever(self, search_kwargs: Dict[str, Any] = None) -> Any:
        """
        Get a LangChain retriever object.
        
        Args:
            search_kwargs: Additional search parameters
            
        Returns:
            LangChain retriever
        """
        if not self.is_initialized:
            logger.error("Vector store not initialized")
            return None
        
        default_kwargs = {"k": TOP_K_RESULTS}
        if search_kwargs:
            default_kwargs.update(search_kwargs)
        
        return self.vector_store.as_retriever(search_kwargs=default_kwargs)
    
    def similarity_search(self, query: str, k: int = TOP_K_RESULTS) -> List[Document]:
        """
        Perform similarity search without scores.
        
        Args:
            query: Query text
            k: Number of documents to retrieve
            
        Returns:
            List of relevant documents
        """
        if not self.is_initialized:
            logger.error("Vector store not initialized")
            return []
        
        try:
            return self.vector_store.similarity_search(query, k=k)
        except Exception as e:
            logger.error(f"Error in similarity search: {str(e)}")
            return []
    
    def get_context_for_query(
        self, 
        query: str, 
        max_context_length: int = 2000
    ) -> str:
        """
        Get formatted context string for a query.
        
        Args:
            query: Query text
            max_context_length: Maximum length of context string
            
        Returns:
            Formatted context string
        """
        retrieved_docs = self.retrieve_documents(query)
        
        if not retrieved_docs:
            return "No relevant information found in the provided documents."
        
        context_parts = []
        current_length = 0
        
        for i, (doc, score) in enumerate(retrieved_docs):
            # Add document content
            content = doc.page_content.strip()
            if current_length + len(content) > max_context_length:
                # Truncate if needed
                remaining_length = max_context_length - current_length
                if remaining_length > 100:  # Only add if meaningful length remains
                    content = content[:remaining_length] + "..."
                    context_parts.append(f"Document {i+1} (similarity: {score:.3f}):\n{content}")
                break
            
            context_parts.append(f"Document {i+1} (similarity: {score:.3f}):\n{content}")
            current_length += len(content) + 50  # Add some padding for formatting
        
        return "\n\n".join(context_parts)
    
    def get_document_sources(self, query: str, k: int = TOP_K_RESULTS) -> List[Dict[str, Any]]:
        """
        Get source information for retrieved documents.
        
        Args:
            query: Query text
            k: Number of documents to retrieve
            
        Returns:
            List of source metadata dictionaries
        """
        retrieved_docs = self.retrieve_documents(query, k=k)
        
        sources = []
        for doc, score in retrieved_docs:
            source_info = {
                'content': doc.page_content,
                'metadata': doc.metadata,
                'similarity_score': float(score)
            }
            sources.append(source_info)
        
        return sources
    
    def add_documents(self, documents: List[Document]) -> None:
        """
        Add new documents to existing vector store.
        
        Args:
            documents: List of new documents to add
        """
        if not documents:
            logger.warning("No documents provided for addition")
            return
        
        if not self.is_initialized:
            logger.info("Vector store not initialized, creating new one")
            self.build_vector_store(documents)
            return
        
        try:
            # Add documents to existing vector store
            self.vector_store.add_documents(documents)
            logger.info(f"Added {len(documents)} documents to vector store")
        except Exception as e:
            logger.error(f"Error adding documents: {str(e)}")
            raise
    
    def get_vector_store_info(self) -> Dict[str, Any]:
        """
        Get information about the current vector store.
        
        Returns:
            Dictionary with vector store information
        """
        if not self.is_initialized:
            return {"status": "not_initialized"}
        
        try:
            # Get basic info
            info = {
                "status": "initialized",
                "vector_store_path": self.vector_store_path,
                "embedding_model": self.embeddings.model_name if hasattr(self.embeddings, 'model_name') else "unknown"
            }
            
            # Try to get document count (this might not be available in all FAISS implementations)
            if hasattr(self.vector_store, 'index') and hasattr(self.vector_store.index, 'ntotal'):
                info["document_count"] = self.vector_store.index.ntotal
            
            return info
        except Exception as e:
            logger.error(f"Error getting vector store info: {str(e)}")
            return {"status": "error", "error": str(e)}


def create_vector_retriever(embeddings_model=None) -> VectorRetriever:
    """
    Create and return a vector retriever instance.
    
    Args:
        embeddings_model: Optional embeddings model to use
        
    Returns:
        VectorRetriever instance
    """
    return VectorRetriever(embeddings_model=embeddings_model)


def test_retrieval_system():
    """Test function to verify retrieval system works correctly."""
    logger.info("Testing retrieval system...")
    
    try:
        # Create test documents
        test_docs = [
            Document(
                page_content="Machine learning is a subset of artificial intelligence that focuses on algorithms.",
                metadata={"source": "test1", "topic": "ml"}
            ),
            Document(
                page_content="Deep learning uses neural networks with multiple layers to learn complex patterns.",
                metadata={"source": "test2", "topic": "dl"}
            ),
            Document(
                page_content="Natural language processing deals with understanding and generating human language.",
                metadata={"source": "test3", "topic": "nlp"}
            )
        ]
        
        # Create retriever and build vector store
        retriever = create_vector_retriever()
        retriever.build_vector_store(test_docs)
        
        # Test retrieval
        query = "What is machine learning?"
        results = retriever.retrieve_documents(query, k=2)
        
        logger.info(f"Retrieved {len(results)} documents for test query")
        for i, (doc, score) in enumerate(results):
            logger.info(f"Result {i+1}: {doc.page_content[:100]}... (score: {score:.3f})")
        
        # Test context generation
        context = retriever.get_context_for_query(query)
        logger.info(f"Generated context length: {len(context)}")
        
        logger.info("Retrieval system test completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Retrieval system test failed: {str(e)}")
        return False


if __name__ == "__main__":
    test_retrieval_system()
