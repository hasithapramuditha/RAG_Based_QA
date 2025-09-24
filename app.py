"""
Streamlit web interface for the RAG-based Question Answering System.
"""

import streamlit as st
import os
import tempfile
import logging
from typing import List, Dict, Any
import pandas as pd

# Import our RAG components
from src.rag_chain import create_rag_chain
from src.config import STREAMLIT_CONFIG

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure Streamlit page
st.set_page_config(**STREAMLIT_CONFIG)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .sidebar-header {
        font-size: 1.2rem;
        font-weight: bold;
        margin-bottom: 1rem;
        color: #ff7f0e;
    }
    .answer-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .source-box {
        background-color: #fff2e6;
        padding: 0.8rem;
        border-radius: 0.3rem;
        border-left: 3px solid #ff7f0e;
        margin: 0.5rem 0;
    }
    .metric-box {
        background-color: #e6f3ff;
        padding: 0.5rem;
        border-radius: 0.3rem;
        text-align: center;
        margin: 0.2rem;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables."""
    if 'rag_chain' not in st.session_state:
        st.session_state.rag_chain = None
    if 'documents_loaded' not in st.session_state:
        st.session_state.documents_loaded = False
    if 'query_history' not in st.session_state:
        st.session_state.query_history = []
    if 'system_info' not in st.session_state:
        st.session_state.system_info = None

def create_rag_instance():
    """Create and return a RAG chain instance."""
    try:
        with st.spinner("Initializing RAG system..."):
            rag = create_rag_chain()
            return rag
    except Exception as e:
        st.error(f"Error initializing RAG system: {str(e)}")
        return None

def load_documents(uploaded_files: List, use_sample: bool = False):
    """Load documents into the RAG system."""
    if st.session_state.rag_chain is None:
        st.error("Please initialize the RAG system first.")
        return False
    
    try:
        if use_sample:
            with st.spinner("Loading sample documents..."):
                success = st.session_state.rag_chain.load_documents(use_sample_data=True)
        else:
            if not uploaded_files:
                st.error("Please upload at least one document.")
                return False
            
            # Save uploaded files temporarily
            temp_dir = tempfile.mkdtemp()
            file_paths = []
            
            for uploaded_file in uploaded_files:
                temp_path = os.path.join(temp_dir, uploaded_file.name)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                file_paths.append(temp_path)
            
            with st.spinner("Processing uploaded documents..."):
                success = st.session_state.rag_chain.load_documents(file_paths=file_paths)
            
            # Clean up temporary files
            for file_path in file_paths:
                try:
                    os.remove(file_path)
                except:
                    pass
            os.rmdir(temp_dir)
        
        if success:
            st.session_state.documents_loaded = True
            st.session_state.system_info = st.session_state.rag_chain.get_system_info()
            st.success("Documents loaded successfully!")
            return True
        else:
            st.error("Failed to load documents.")
            return False
            
    except Exception as e:
        st.error(f"Error loading documents: {str(e)}")
        return False

def display_system_info():
    """Display system information."""
    if st.session_state.system_info:
        st.markdown("### 📊 System Information")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-box">
                <strong>Status</strong><br>
                {'✅ Ready' if st.session_state.system_info.get('initialized', False) else '❌ Not Ready'}
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            embedding_model = st.session_state.system_info.get('embedding_model', 'Unknown')
            st.markdown(f"""
            <div class="metric-box">
                <strong>Embedding Model</strong><br>
                {embedding_model}
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            llm_model = st.session_state.system_info.get('llm_model', 'Unknown')
            st.markdown(f"""
            <div class="metric-box">
                <strong>LLM Model</strong><br>
                {llm_model}
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            doc_count = st.session_state.system_info.get('document_count', 'Unknown')
            st.markdown(f"""
            <div class="metric-box">
                <strong>Documents</strong><br>
                {doc_count}
            </div>
            """, unsafe_allow_html=True)

def display_query_history():
    """Display query history."""
    if st.session_state.query_history:
        st.markdown("### 📝 Query History")
        
        for i, entry in enumerate(reversed(st.session_state.query_history[-5:])):  # Show last 5
            with st.expander(f"Q: {entry['question'][:50]}..."):
                st.markdown(f"**Question:** {entry['question']}")
                st.markdown(f"**Answer:** {entry['answer']}")
                if entry.get('sources'):
                    st.markdown(f"**Sources:** {len(entry['sources'])} documents")

def main():
    """Main Streamlit application."""
    initialize_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">🤖 RAG-Based Question Answering System</h1>', unsafe_allow_html=True)
    st.markdown("Upload documents and ask questions to get AI-powered answers based on your content.")
    
    # Sidebar
    st.sidebar.markdown('<div class="sidebar-header">⚙️ System Setup</div>', unsafe_allow_html=True)
    
    # Initialize RAG system
    if st.sidebar.button("🚀 Initialize RAG System", type="primary"):
        st.session_state.rag_chain = create_rag_instance()
        if st.session_state.rag_chain:
            st.sidebar.success("RAG system initialized!")
    
    # Document loading section
    st.sidebar.markdown('<div class="sidebar-header">📄 Document Management</div>', unsafe_allow_html=True)
    
    # Option to use sample data
    use_sample = st.sidebar.checkbox("📚 Use Sample Data", value=False)
    
    if use_sample and st.session_state.rag_chain:
        if st.sidebar.button("Load Sample Documents"):
            load_documents([], use_sample=True)
    
    # File upload
    uploaded_files = st.sidebar.file_uploader(
        "📁 Upload Documents",
        type=['pdf', 'txt', 'md', 'docx'],
        accept_multiple_files=True,
        help="Supported formats: PDF, TXT, MD, DOCX"
    )
    
    if uploaded_files and st.session_state.rag_chain:
        if st.sidebar.button("📥 Load Uploaded Documents"):
            load_documents(uploaded_files)
    
    # Main content area
    if st.session_state.documents_loaded:
        # Display system info
        display_system_info()
        
        # Query interface
        st.markdown("### 💬 Ask a Question")
        
        # Query input
        query = st.text_area(
            "Enter your question:",
            height=100,
            placeholder="e.g., What is machine learning? How does RAG work? Explain the attention mechanism..."
        )
        
        # Query options
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            k_docs = st.slider("Number of documents to retrieve", 1, 10, 5)
        
        with col2:
            show_sources = st.checkbox("Show Sources", value=True)
        
        with col3:
            max_context = st.selectbox("Context Length", [1000, 2000, 3000, 4000], index=1)
        
        # Process query
        if st.button("🔍 Get Answer", type="primary") and query.strip():
            with st.spinner("Processing your question..."):
                try:
                    result = st.session_state.rag_chain.query(
                        question=query,
                        k=k_docs,
                        return_sources=show_sources,
                        max_context_length=max_context
                    )
                    
                    # Display answer
                    st.markdown("### 💡 Answer")
                    st.markdown(f"""
                    <div class="answer-box">
                        {result['answer']}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Display metrics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Documents Retrieved", result['retrieved_count'])
                    with col2:
                        st.metric("Sources Found", len(result.get('sources', [])))
                    with col3:
                        st.metric("Context Length", len(result.get('context', '')))
                    
                    # Display sources
                    if show_sources and result.get('sources'):
                        st.markdown("### 📚 Sources")
                        for i, source in enumerate(result['sources']):
                            st.markdown(f"""
                            <div class="source-box">
                                <strong>Source {i+1}</strong> (Similarity: {source['similarity_score']:.3f})
                                <br><strong>File:</strong> {source['metadata'].get('source', 'Unknown')}
                                <br><strong>Content:</strong> {source['content'][:200]}...
                            </div>
                            """, unsafe_allow_html=True)
                    
                    # Add to query history
                    st.session_state.query_history.append({
                        'question': query,
                        'answer': result['answer'],
                        'sources': result.get('sources', []),
                        'retrieved_count': result['retrieved_count']
                    })
                    
                except Exception as e:
                    st.error(f"Error processing query: {str(e)}")
        
        # Display query history
        display_query_history()
        
        # Additional features
        st.markdown("### 🔧 Additional Features")
        
        tab1, tab2, tab3 = st.tabs(["📊 Similar Documents", "🧪 Evaluation", "💾 Save/Load"])
        
        with tab1:
            st.markdown("#### Find Similar Documents")
            similar_query = st.text_input("Enter a query to find similar documents:")
            if st.button("Find Similar") and similar_query:
                similar_docs = st.session_state.rag_chain.get_similar_documents(similar_query)
                if similar_docs:
                    for i, doc in enumerate(similar_docs):
                        st.markdown(f"""
                        <div class="source-box">
                            <strong>Document {i+1}</strong> (Score: {doc['similarity_score']:.3f})
                            <br><strong>Source:</strong> {doc['metadata'].get('source', 'Unknown')}
                            <br><strong>Content:</strong> {doc['content']}
                        </div>
                        """, unsafe_allow_html=True)
        
        with tab2:
            st.markdown("#### Evaluate Query Performance")
            eval_question = st.text_input("Question to evaluate:")
            eval_answer = st.text_area("Expected answer (optional):")
            
            if st.button("Evaluate") and eval_question:
                eval_result = st.session_state.rag_chain.evaluate_query(
                    eval_question, 
                    eval_answer if eval_answer.strip() else None
                )
                
                if not eval_result.get('has_error', False):
                    st.markdown("**Evaluation Results:**")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Documents Retrieved", eval_result['retrieved_documents'])
                        st.metric("Sources Found", eval_result['sources'])
                    with col2:
                        if 'word_recall' in eval_result:
                            st.metric("Word Recall", f"{eval_result['word_recall']:.3f}")
                            st.metric("Word Precision", f"{eval_result['word_precision']:.3f}")
                            st.metric("Word F1 Score", f"{eval_result['word_f1']:.3f}")
        
        with tab3:
            st.markdown("#### Save/Load Vector Store")
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("💾 Save Vector Store"):
                    if st.session_state.rag_chain.save_vector_store():
                        st.success("Vector store saved successfully!")
                    else:
                        st.error("Failed to save vector store.")
            
            with col2:
                if st.button("📂 Load Vector Store"):
                    if st.session_state.rag_chain.load_vector_store():
                        st.session_state.documents_loaded = True
                        st.session_state.system_info = st.session_state.rag_chain.get_system_info()
                        st.success("Vector store loaded successfully!")
                    else:
                        st.error("Failed to load vector store.")
    
    else:
        # Welcome screen
        st.markdown("### 👋 Welcome to the RAG QA System!")
        
        st.markdown("""
        This system allows you to:
        - 📄 Upload documents (PDF, TXT, MD, DOCX)
        - 🤖 Ask questions about your documents
        - 🔍 Get AI-powered answers with source citations
        - 📊 Evaluate system performance
        
        **To get started:**
        1. Click "Initialize RAG System" in the sidebar
        2. Upload documents or use sample data
        3. Ask questions and get answers!
        """)
        
        # Display sample questions
        st.markdown("### 💡 Sample Questions")
        sample_questions = [
            "What is RAG and how does it work?",
            "Explain the components of a RAG system",
            "What are the benefits of using RAG?",
            "How does retrieval work in RAG?",
            "What is the difference between RAG and traditional LLMs?"
        ]
        
        for i, question in enumerate(sample_questions, 1):
            st.markdown(f"{i}. {question}")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "Built with ❤️ using Streamlit, LangChain, and Hugging Face Transformers | "
        "Optimized for Apple Silicon with MPS support"
    )

if __name__ == "__main__":
    main()
