"""
LLM generation module for answer generation using Hugging Face models.
"""

import logging
import torch
from typing import List, Dict, Any, Optional
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    pipeline,
    GenerationConfig
)
from langchain.llms import HuggingFacePipeline
from langchain.schema import Document

from .config import DEVICE, LLM_MODEL, MAX_TOKENS

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMGenerator:
    """Handles LLM-based answer generation."""
    
    def __init__(self, model_name: str = LLM_MODEL, device: str = None):
        """
        Initialize the LLM generator.
        
        Args:
            model_name: Name of the Hugging Face model
            device: Device to run the model on (auto-detected if None)
        """
        self.model_name = model_name
        self.device = device or str(DEVICE)
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        self.llm = None
        
        logger.info(f"Initializing LLM generator with model: {model_name}")
        logger.info(f"Using device: {self.device}")
        
        self._load_model()
    
    def _load_model(self):
        """Load the model and tokenizer."""
        try:
            logger.info("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # Set pad token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            logger.info("Loading model...")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                device_map="auto" if self.device == "cuda" else None
            )
            
            # Move to device if not using device_map
            if self.device != "cuda":
                if self.device == "mps":
                    self.model = self.model.to(self.device)
                elif self.device == "cpu":
                    self.model = self.model.to(self.device)
            
            logger.info("Creating text generation pipeline...")
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                return_full_text=False
            )
            
            # Create LangChain wrapper
            self.llm = HuggingFacePipeline(pipeline=self.pipeline)
            
            logger.info("LLM generator initialized successfully")
            
        except Exception as e:
            logger.error(f"Error loading LLM model: {str(e)}")
            raise
    
    def generate_answer(
        self, 
        query: str, 
        context: str, 
        max_length: int = MAX_TOKENS
    ) -> str:
        """
        Generate an answer based on query and context.
        
        Args:
            query: User's question
            context: Retrieved context from documents
            max_length: Maximum length of generated response
            
        Returns:
            Generated answer
        """
        try:
            # Create prompt
            prompt = self._create_prompt(query, context)
            
            # Generate response
            response = self.pipeline(
                prompt,
                max_length=max_length,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            # Extract generated text
            generated_text = response[0]['generated_text']
            
            # Clean up the response
            answer = self._clean_response(generated_text, query)
            
            return answer
            
        except Exception as e:
            logger.error(f"Error generating answer: {str(e)}")
            return "I apologize, but I encountered an error while generating a response."
    
    def _create_prompt(self, query: str, context: str) -> str:
        """
        Create a prompt for the LLM.
        
        Args:
            query: User's question
            context: Retrieved context
            
        Returns:
            Formatted prompt
        """
        prompt = f"""Based on the following context, please answer the question. If the answer cannot be found in the context, please say so.

Context:
{context}

Question: {query}

Answer:"""
        
        return prompt
    
    def _clean_response(self, response: str, query: str) -> str:
        """
        Clean and format the generated response.
        
        Args:
            response: Raw generated response
            query: Original query (for context)
            
        Returns:
            Cleaned response
        """
        # Remove the prompt part if it's still in the response
        if "Answer:" in response:
            response = response.split("Answer:")[-1].strip()
        
        # Remove repeated query
        if query.lower() in response.lower():
            response = response.replace(query, "").strip()
        
        # Clean up common artifacts
        response = response.replace("Question:", "").strip()
        response = response.replace("Context:", "").strip()
        
        # Ensure it ends properly
        if not response.endswith(('.', '!', '?')):
            response += "."
        
        return response.strip()
    
    def generate_with_langchain(
        self, 
        query: str, 
        context: str
    ) -> str:
        """
        Generate answer using LangChain LLM wrapper.
        
        Args:
            query: User's question
            context: Retrieved context
            
        Returns:
            Generated answer
        """
        try:
            prompt = self._create_prompt(query, context)
            
            response = self.llm(prompt)
            
            # Clean the response
            answer = self._clean_response(response, query)
            
            return answer
            
        except Exception as e:
            logger.error(f"Error generating answer with LangChain: {str(e)}")
            return "I apologize, but I encountered an error while generating a response."
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        try:
            info = {
                "model_name": self.model_name,
                "device": self.device,
                "max_length": self.tokenizer.model_max_length,
                "vocab_size": self.tokenizer.vocab_size,
                "model_loaded": self.model is not None,
                "pipeline_loaded": self.pipeline is not None
            }
            return info
        except Exception as e:
            logger.error(f"Error getting model info: {str(e)}")
            return {"error": str(e)}


class RAGGenerator:
    """Combined RAG system that integrates retrieval and generation."""
    
    def __init__(self, retriever, generator):
        """
        Initialize RAG generator.
        
        Args:
            retriever: VectorRetriever instance
            generator: LLMGenerator instance
        """
        self.retriever = retriever
        self.generator = generator
    
    def generate_answer(
        self, 
        query: str, 
        k: int = 5,
        max_context_length: int = 2000
    ) -> Dict[str, Any]:
        """
        Generate an answer using RAG pipeline.
        
        Args:
            query: User's question
            k: Number of documents to retrieve
            max_context_length: Maximum context length
            
        Returns:
            Dictionary with answer and metadata
        """
        try:
            # Retrieve relevant documents
            retrieved_docs = self.retriever.retrieve_documents(query, k=k)
            
            if not retrieved_docs:
                return {
                    "answer": "I couldn't find any relevant information in the provided documents to answer your question.",
                    "sources": [],
                    "context": "",
                    "retrieved_count": 0
                }
            
            # Get context
            context = self.retriever.get_context_for_query(query, max_context_length)
            
            # Generate answer
            answer = self.generator.generate_answer(query, context)
            
            # Prepare sources
            sources = []
            for doc, score in retrieved_docs:
                sources.append({
                    "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "metadata": doc.metadata,
                    "similarity_score": float(score)
                })
            
            return {
                "answer": answer,
                "sources": sources,
                "context": context,
                "retrieved_count": len(retrieved_docs)
            }
            
        except Exception as e:
            logger.error(f"Error in RAG generation: {str(e)}")
            return {
                "answer": "I apologize, but I encountered an error while processing your question.",
                "sources": [],
                "context": "",
                "retrieved_count": 0,
                "error": str(e)
            }


def create_llm_generator(model_name: str = LLM_MODEL) -> LLMGenerator:
    """
    Create and return an LLM generator instance.
    
    Args:
        model_name: Name of the model to use
        
    Returns:
        LLMGenerator instance
    """
    return LLMGenerator(model_name=model_name)


def create_rag_generator(retriever, generator) -> RAGGenerator:
    """
    Create and return a RAG generator instance.
    
    Args:
        retriever: VectorRetriever instance
        generator: LLMGenerator instance
        
    Returns:
        RAGGenerator instance
    """
    return RAGGenerator(retriever, generator)


def test_generation_system():
    """Test function to verify generation system works correctly."""
    logger.info("Testing generation system...")
    
    try:
        # Create generator
        generator = create_llm_generator()
        
        # Test basic generation
        test_query = "What is machine learning?"
        test_context = "Machine learning is a subset of artificial intelligence that focuses on algorithms that can learn from data."
        
        answer = generator.generate_answer(test_query, test_context)
        
        logger.info(f"Generated answer: {answer}")
        
        # Test model info
        model_info = generator.get_model_info()
        logger.info(f"Model info: {model_info}")
        
        logger.info("Generation system test completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Generation system test failed: {str(e)}")
        return False


if __name__ == "__main__":
    test_generation_system()
