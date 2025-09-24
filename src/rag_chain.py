"""
Main RAG chain that orchestrates the entire pipeline.
"""

import logging
from typing import List, Dict, Any, Optional
from langchain.schema import Document
from langchain.chains import RetrievalQA

from .preprocessing import DocumentProcessor
from .embeddings import create_langchain_embeddings
from .retrieval import VectorRetriever
from .generation import LLMGenerator, RAGGenerator

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGChain:
    """Main RAG pipeline that orchestrates document processing, retrieval, and generation."""
    
    def __init__(self, 
                 embedding_model_name: str = "all-MiniLM-L6-v2",
                 llm_model_name: str = "gpt2",
                 chunk_size: int = 500,
                 chunk_overlap: int = 50):
        """
        Initialize the RAG chain.
        
        Args:
            embedding_model_name: Name of the embedding model
            llm_model_name: Name of the LLM model
            chunk_size: Size of document chunks
            chunk_overlap: Overlap between chunks
        """
        self.embedding_model_name = embedding_model_name
        self.llm_model_name = llm_model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize components
        self.document_processor = DocumentProcessor(chunk_size, chunk_overlap)
        self.embeddings = create_langchain_embeddings(embedding_model_name)
        self.retriever = VectorRetriever(embeddings_model=self.embeddings)
        self.generator = LLMGenerator(llm_model_name)
        self.rag_generator = RAGGenerator(self.retriever, self.generator)
        
        self.is_initialized = False
        
        logger.info("RAG chain initialized")
    
    def load_documents(self, 
                      file_paths: List[str] = None,
                      directory_path: str = None,
                      use_sample_data: bool = False) -> bool:
        """
        Load documents into the RAG system.
        
        Args:
            file_paths: List of specific file paths to load
            directory_path: Directory containing documents
            use_sample_data: Whether to create and use sample data
            
        Returns:
            True if documents loaded successfully, False otherwise
        """
        try:
            documents = []
            
            if use_sample_data:
                logger.info("Creating and using sample data...")
                self.document_processor.create_sample_document()
                documents = self.document_processor.process_directory("data/sample")
            
            elif file_paths:
                logger.info(f"Loading {len(file_paths)} files...")
                for file_path in file_paths:
                    chunks = self.document_processor.process_file(file_path)
                    documents.extend(chunks)
            
            elif directory_path:
                logger.info(f"Loading documents from directory: {directory_path}")
                documents = self.document_processor.process_directory(directory_path)
            
            else:
                logger.error("No documents specified for loading")
                return False
            
            if not documents:
                logger.error("No documents were processed")
                return False
            
            # Build vector store
            logger.info(f"Building vector store with {len(documents)} document chunks...")
            self.retriever.build_vector_store(documents)
            
            self.is_initialized = True
            logger.info("Documents loaded and vector store built successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error loading documents: {str(e)}")
            return False
    
    def add_documents(self, file_paths: List[str]) -> bool:
        """
        Add new documents to the existing vector store.
        
        Args:
            file_paths: List of file paths to add
            
        Returns:
            True if documents added successfully, False otherwise
        """
        try:
            if not self.is_initialized:
                logger.error("RAG chain not initialized. Load documents first.")
                return False
            
            documents = []
            for file_path in file_paths:
                chunks = self.document_processor.process_file(file_path)
                documents.extend(chunks)
            
            if documents:
                self.retriever.add_documents(documents)
                logger.info(f"Added {len(documents)} document chunks")
                return True
            else:
                logger.warning("No new documents to add")
                return False
                
        except Exception as e:
            logger.error(f"Error adding documents: {str(e)}")
            return False
    
    def query(self, 
              question: str, 
              k: int = 5,
              return_sources: bool = True,
              max_context_length: int = 2000) -> Dict[str, Any]:
        """
        Query the RAG system with a question.
        
        Args:
            question: The question to ask
            k: Number of documents to retrieve
            return_sources: Whether to return source documents
            max_context_length: Maximum context length for generation
            
        Returns:
            Dictionary containing answer and optional sources
        """
        if not self.is_initialized:
            return {
                "answer": "RAG system not initialized. Please load documents first.",
                "sources": [],
                "error": "System not initialized"
            }
        
        try:
            # Use RAG generator to get answer
            result = self.rag_generator.generate_answer(
                question, 
                k=k, 
                max_context_length=max_context_length
            )
            
            # Filter sources if requested
            if not return_sources:
                result["sources"] = []
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            return {
                "answer": "I apologize, but I encountered an error while processing your question.",
                "sources": [],
                "error": str(e)
            }
    
    def get_similar_documents(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Get similar documents for a query without generating an answer.
        
        Args:
            query: Query text
            k: Number of documents to retrieve
            
        Returns:
            List of similar documents with metadata
        """
        if not self.is_initialized:
            return []
        
        try:
            return self.retriever.get_document_sources(query, k=k)
        except Exception as e:
            logger.error(f"Error retrieving similar documents: {str(e)}")
            return []
    
    def save_vector_store(self, path: str = None) -> bool:
        """
        Save the vector store to disk.
        
        Args:
            path: Path to save the vector store
            
        Returns:
            True if saved successfully, False otherwise
        """
        try:
            self.retriever.save_vector_store(path)
            return True
        except Exception as e:
            logger.error(f"Error saving vector store: {str(e)}")
            return False
    
    def load_vector_store(self, path: str = None) -> bool:
        """
        Load the vector store from disk.
        
        Args:
            path: Path to load the vector store from
            
        Returns:
            True if loaded successfully, False otherwise
        """
        try:
            success = self.retriever.load_vector_store(path)
            if success:
                self.is_initialized = True
            return success
        except Exception as e:
            logger.error(f"Error loading vector store: {str(e)}")
            return False
    
    def get_system_info(self) -> Dict[str, Any]:
        """
        Get information about the RAG system.
        
        Returns:
            Dictionary with system information
        """
        info = {
            "initialized": self.is_initialized,
            "embedding_model": self.embedding_model_name,
            "llm_model": self.llm_model_name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap
        }
        
        if self.is_initialized:
            info.update(self.retriever.get_vector_store_info())
            info["llm_info"] = self.generator.get_model_info()
        
        return info
    
    def evaluate_query(self, 
                      question: str, 
                      expected_answer: str = None,
                      k: int = 5) -> Dict[str, Any]:
        """
        Evaluate a query with optional expected answer.
        
        Args:
            question: The question to ask
            expected_answer: Expected answer for comparison
            k: Number of documents to retrieve
            
        Returns:
            Dictionary with evaluation results
        """
        try:
            # Get answer
            result = self.query(question, k=k)
            
            evaluation = {
                "question": question,
                "generated_answer": result["answer"],
                "retrieved_documents": result["retrieved_count"],
                "sources": len(result["sources"]),
                "has_error": "error" in result
            }
            
            if expected_answer:
                evaluation["expected_answer"] = expected_answer
                # Simple evaluation metrics
                generated_words = set(result["answer"].lower().split())
                expected_words = set(expected_answer.lower().split())
                
                if expected_words:
                    word_overlap = len(generated_words.intersection(expected_words))
                    word_recall = word_overlap / len(expected_words)
                    word_precision = word_overlap / len(generated_words) if generated_words else 0
                    
                    evaluation["word_recall"] = word_recall
                    evaluation["word_precision"] = word_precision
                    evaluation["word_f1"] = 2 * (word_recall * word_precision) / (word_recall + word_precision) if (word_recall + word_precision) > 0 else 0
            
            return evaluation
            
        except Exception as e:
            logger.error(f"Error evaluating query: {str(e)}")
            return {
                "question": question,
                "error": str(e),
                "has_error": True
            }


def create_rag_chain(embedding_model: str = "all-MiniLM-L6-v2",
                    llm_model: str = "gpt2") -> RAGChain:
    """
    Create and return a RAG chain instance.
    
    Args:
        embedding_model: Name of the embedding model
        llm_model: Name of the LLM model
        
    Returns:
        RAGChain instance
    """
    return RAGChain(
        embedding_model_name=embedding_model,
        llm_model_name=llm_model
    )


def test_rag_chain():
    """Test function to verify the complete RAG chain works."""
    logger.info("Testing complete RAG chain...")
    
    try:
        # Create RAG chain
        rag = create_rag_chain()
        
        # Load sample data
        success = rag.load_documents(use_sample_data=True)
        if not success:
            logger.error("Failed to load sample data")
            return False
        
        # Test query
        test_question = "What is RAG and how does it work?"
        result = rag.query(test_question)
        
        logger.info(f"Question: {test_question}")
        logger.info(f"Answer: {result['answer']}")
        logger.info(f"Retrieved {result['retrieved_count']} documents")
        
        # Test system info
        info = rag.get_system_info()
        logger.info(f"System info: {info}")
        
        logger.info("RAG chain test completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"RAG chain test failed: {str(e)}")
        return False


if __name__ == "__main__":
    test_rag_chain()
