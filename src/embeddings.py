"""
Embedding generation module using Sentence-Transformers.
"""

import logging
import numpy as np
from typing import List, Union
import torch
from sentence_transformers import SentenceTransformer
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document

from .config import DEVICE, EMBEDDING_MODEL

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Handles embedding generation for documents and queries."""
    
    def __init__(self, model_name: str = EMBEDDING_MODEL, device: str = None):
        """
        Initialize the embedding generator.
        
        Args:
            model_name: Name of the sentence transformer model
            device: Device to run the model on (auto-detected if None)
        """
        self.model_name = model_name
        self.device = device or str(DEVICE)
        
        # Initialize the model
        logger.info(f"Loading embedding model: {model_name}")
        logger.info(f"Using device: {self.device}")
        
        try:
            self.model = SentenceTransformer(model_name)
            # Move model to device
            if self.device == "mps":
                self.model = self.model.to(self.device)
            elif self.device == "cuda":
                self.model = self.model.to(self.device)
            
            logger.info("Embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading embedding model: {str(e)}")
            raise
    
    def generate_embeddings(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Generate embeddings for input texts.
        
        Args:
            texts: Single text or list of texts to embed
            
        Returns:
            Numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        try:
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=len(texts) > 10
            )
            return embeddings
        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise
    
    def embed_documents(self, documents: List[Document]) -> List[np.ndarray]:
        """
        Generate embeddings for a list of documents.
        
        Args:
            documents: List of Langchain Document objects
            
        Returns:
            List of embedding arrays
        """
        texts = [doc.page_content for doc in documents]
        embeddings = self.generate_embeddings(texts)
        
        # Convert to list of individual embeddings
        return [embeddings[i] for i in range(len(embeddings))]
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query.
        
        Args:
            query: Query text to embed
            
        Returns:
            Embedding array
        """
        return self.generate_embeddings(query)[0]
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embeddings."""
        # Generate a dummy embedding to get dimension
        dummy_embedding = self.generate_embeddings("dummy")
        return dummy_embedding.shape[1]


class LangchainEmbeddingWrapper:
    """Wrapper to make Sentence-Transformers compatible with LangChain."""
    
    def __init__(self, embedding_generator: EmbeddingGenerator):
        self.embedding_generator = embedding_generator
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents."""
        embeddings = self.embedding_generator.generate_embeddings(texts)
        return [emb.tolist() for emb in embeddings]
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query."""
        embedding = self.embedding_generator.embed_query(text)
        return embedding.tolist()


def create_embedding_generator(model_name: str = EMBEDDING_MODEL) -> EmbeddingGenerator:
    """
    Create and return an embedding generator instance.
    
    Args:
        model_name: Name of the model to use
        
    Returns:
        EmbeddingGenerator instance
    """
    return EmbeddingGenerator(model_name=model_name)


def create_langchain_embeddings(model_name: str = EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """
    Create LangChain compatible embeddings.
    
    Args:
        model_name: Name of the model to use
        
    Returns:
        HuggingFaceEmbeddings instance
    """
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={'device': DEVICE},
        encode_kwargs={'normalize_embeddings': True}
    )


def test_embedding_generation():
    """Test function to verify embedding generation works correctly."""
    logger.info("Testing embedding generation...")
    
    try:
        # Create embedding generator
        generator = create_embedding_generator()
        
        # Test texts
        test_texts = [
            "This is a test document about machine learning.",
            "RAG systems combine retrieval and generation.",
            "Attention mechanisms are important in transformers."
        ]
        
        # Generate embeddings
        embeddings = generator.generate_embeddings(test_texts)
        
        logger.info(f"Generated embeddings shape: {embeddings.shape}")
        logger.info(f"Embedding dimension: {generator.get_embedding_dimension()}")
        
        # Test similarity calculation
        from sklearn.metrics.pairwise import cosine_similarity
        similarity_matrix = cosine_similarity(embeddings)
        logger.info(f"Similarity matrix shape: {similarity_matrix.shape}")
        
        logger.info("Embedding generation test completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Embedding generation test failed: {str(e)}")
        return False


if __name__ == "__main__":
    test_embedding_generation()
