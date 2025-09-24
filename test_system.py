"""
Test script to verify the RAG system components work correctly.
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.rag_chain import create_rag_chain
from src.preprocessing import DocumentProcessor
from src.embeddings import create_embedding_generator
from src.retrieval import create_vector_retriever
from src.generation import create_llm_generator
from src.evaluation import run_comprehensive_evaluation

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_preprocessing():
    """Test document preprocessing."""
    logger.info("Testing document preprocessing...")
    
    try:
        processor = DocumentProcessor()
        
        # Create a sample document
        sample_content = "This is a test document about machine learning. Machine learning is a subset of artificial intelligence."
        
        # Create temporary file
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(sample_content)
            temp_path = f.name
        
        # Process the document
        chunks = processor.process_file(temp_path)
        
        # Clean up
        import os
        os.unlink(temp_path)
        
        assert len(chunks) > 0, "No chunks created"
        assert chunks[0].page_content, "Empty chunk content"
        
        logger.info(f"✅ Preprocessing test passed: {len(chunks)} chunks created")
        return True
        
    except Exception as e:
        logger.error(f"❌ Preprocessing test failed: {e}")
        return False


def test_embeddings():
    """Test embedding generation."""
    logger.info("Testing embedding generation...")
    
    try:
        generator = create_embedding_generator()
        
        # Test embedding generation
        test_texts = ["This is a test sentence.", "Another test sentence."]
        embeddings = generator.generate_embeddings(test_texts)
        
        assert embeddings.shape[0] == len(test_texts), "Wrong number of embeddings"
        assert embeddings.shape[1] > 0, "Empty embedding dimension"
        
        logger.info(f"✅ Embeddings test passed: {embeddings.shape}")
        return True
        
    except Exception as e:
        logger.error(f"❌ Embeddings test failed: {e}")
        return False


def test_retrieval():
    """Test vector retrieval."""
    logger.info("Testing vector retrieval...")
    
    try:
        # Create test documents
        from langchain.schema import Document
        test_docs = [
            Document(page_content="Machine learning is a subset of AI.", metadata={"source": "test1"}),
            Document(page_content="Deep learning uses neural networks.", metadata={"source": "test2"}),
            Document(page_content="Natural language processing deals with text.", metadata={"source": "test3"})
        ]
        
        # Create retriever and build vector store
        retriever = create_vector_retriever()
        retriever.build_vector_store(test_docs)
        
        # Test retrieval
        results = retriever.retrieve_documents("What is machine learning?", k=2)
        
        assert len(results) > 0, "No retrieval results"
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results), "Invalid result format"
        
        logger.info(f"✅ Retrieval test passed: {len(results)} results")
        return True
        
    except Exception as e:
        logger.error(f"❌ Retrieval test failed: {e}")
        return False


def test_generation():
    """Test LLM generation."""
    logger.info("Testing LLM generation...")
    
    try:
        generator = create_llm_generator()
        
        # Test basic generation
        query = "What is machine learning?"
        context = "Machine learning is a subset of artificial intelligence."
        answer = generator.generate_answer(query, context)
        
        assert len(answer) > 0, "Empty generated answer"
        assert isinstance(answer, str), "Answer is not a string"
        
        logger.info(f"✅ Generation test passed: Generated answer of length {len(answer)}")
        return True
        
    except Exception as e:
        logger.error(f"❌ Generation test failed: {e}")
        return False


def test_rag_chain():
    """Test complete RAG chain."""
    logger.info("Testing complete RAG chain...")
    
    try:
        # Create RAG chain
        rag = create_rag_chain()
        
        # Create sample data
        from src.preprocessing import create_sample_document
        create_sample_document()
        
        # Load sample data
        success = rag.load_documents(use_sample_data=True)
        assert success, "Failed to load sample data"
        
        # Test query
        result = rag.query("What is RAG?")
        
        assert "answer" in result, "No answer in result"
        assert len(result["answer"]) > 0, "Empty answer"
        assert result["retrieved_count"] > 0, "No documents retrieved"
        
        logger.info(f"✅ RAG chain test passed: Retrieved {result['retrieved_count']} docs")
        return True
        
    except Exception as e:
        logger.error(f"❌ RAG chain test failed: {e}")
        return False


def run_all_tests():
    """Run all tests."""
    logger.info("Running RAG system tests...")
    
    tests = [
        ("Preprocessing", test_preprocessing),
        ("Embeddings", test_embeddings),
        ("Retrieval", test_retrieval),
        ("Generation", test_generation),
        ("RAG Chain", test_rag_chain)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        logger.info(f"\n{'='*50}")
        logger.info(f"Running {test_name} test...")
        logger.info(f"{'='*50}")
        
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            logger.error(f"Test {test_name} crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    logger.info(f"\n{'='*50}")
    logger.info("TEST SUMMARY")
    logger.info(f"{'='*50}")
    
    passed = 0
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASSED" if success else "❌ FAILED"
        logger.info(f"{test_name}: {status}")
        if success:
            passed += 1
    
    logger.info(f"\nResults: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("🎉 All tests passed! The RAG system is working correctly.")
        return True
    else:
        logger.error(f"❌ {total - passed} tests failed. Please check the errors above.")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
