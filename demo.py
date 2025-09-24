"""
Demo script to showcase the RAG system capabilities.
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.rag_chain import create_rag_chain
from src.preprocessing import create_sample_document

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_demo():
    """Run a comprehensive demo of the RAG system."""
    
    print("🤖 RAG-Based Question Answering System Demo")
    print("=" * 60)
    
    # Initialize system
    print("\n1. Initializing RAG System...")
    rag = create_rag_chain()
    
    # Create and load sample data
    print("\n2. Setting up sample data...")
    create_sample_document()
    success = rag.load_documents(use_sample_data=True)
    
    if not success:
        print("❌ Failed to load sample data")
        return
    
    print("✅ System initialized successfully!")
    
    # Demo questions
    demo_questions = [
        "What is RAG and how does it work?",
        "What are the benefits of using RAG?",
        "How does the attention mechanism work in Transformers?",
        "What is BERT and how is it different from other models?",
        "What are vector databases used for?"
    ]
    
    print(f"\n3. Running {len(demo_questions)} demo questions...")
    print("=" * 60)
    
    for i, question in enumerate(demo_questions, 1):
        print(f"\n📝 Question {i}: {question}")
        print("-" * 50)
        
        try:
            result = rag.query(question, k=3, return_sources=True)
            
            print(f"💡 Answer: {result['answer']}")
            print(f"📊 Retrieved {result['retrieved_count']} documents")
            
            if result.get('sources'):
                print(f"📚 Top sources:")
                for j, source in enumerate(result['sources'][:2], 1):
                    print(f"   {j}. {source['metadata']['source']} (similarity: {source['similarity_score']:.3f})")
                    print(f"      {source['content'][:100]}...")
            
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print("-" * 50)
    
    # System information
    print(f"\n4. System Information:")
    print("=" * 60)
    info = rag.get_system_info()
    
    print(f"✅ Status: {'Ready' if info['initialized'] else 'Not Ready'}")
    print(f"🧠 Embedding Model: {info['embedding_model']}")
    print(f"🤖 LLM Model: {info['llm_model']}")
    print(f"📄 Document Count: {info.get('document_count', 'Unknown')}")
    print(f"🔧 Chunk Size: {info['chunk_size']}")
    print(f"🔄 Chunk Overlap: {info['chunk_overlap']}")
    
    # Performance summary
    print(f"\n5. Demo Summary:")
    print("=" * 60)
    print("✅ Successfully demonstrated:")
    print("   • Document loading and processing")
    print("   • Semantic search and retrieval")
    print("   • Answer generation with LLM")
    print("   • Source citation and similarity scoring")
    print("   • System configuration and monitoring")
    
    print(f"\n🎉 Demo completed successfully!")
    print(f"💡 To run the full web interface: streamlit run app.py")


def interactive_demo():
    """Run an interactive demo where users can ask questions."""
    
    print("🤖 Interactive RAG Demo")
    print("=" * 40)
    
    # Initialize system
    print("Initializing system...")
    rag = create_rag_chain()
    create_sample_document()
    success = rag.load_documents(use_sample_data=True)
    
    if not success:
        print("❌ Failed to initialize system")
        return
    
    print("✅ System ready! Ask me anything about the loaded documents.")
    print("Type 'quit' to exit.\n")
    
    while True:
        try:
            question = input("❓ Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not question:
                continue
            
            print("🔍 Searching...")
            result = rag.query(question, k=3)
            
            print(f"\n💡 Answer: {result['answer']}")
            print(f"📊 Retrieved {result['retrieved_count']} relevant documents\n")
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG System Demo")
    parser.add_argument("--interactive", "-i", action="store_true", 
                       help="Run interactive demo")
    
    args = parser.parse_args()
    
    if args.interactive:
        interactive_demo()
    else:
        run_demo()
