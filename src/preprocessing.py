"""
Document preprocessing module for loading and chunking documents.
"""

import os
import logging
from typing import List, Dict, Any
from pathlib import Path

import PyPDF2
from docx import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document as LangchainDocument

from .config import CHUNK_SIZE, CHUNK_OVERLAP

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Handles document loading and preprocessing."""
    
    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_pdf(self, file_path: str) -> str:
        """Load text content from a PDF file."""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            logger.error(f"Error loading PDF {file_path}: {str(e)}")
            return ""
    
    def load_txt(self, file_path: str) -> str:
        """Load text content from a text file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except Exception as e:
            logger.error(f"Error loading text file {file_path}: {str(e)}")
            return ""
    
    def load_docx(self, file_path: str) -> str:
        """Load text content from a DOCX file."""
        try:
            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            logger.error(f"Error loading DOCX file {file_path}: {str(e)}")
            return ""
    
    def load_document(self, file_path: str) -> Dict[str, Any]:
        """Load a document based on its file extension."""
        file_path = Path(file_path)
        file_name = file_path.name
        file_ext = file_path.suffix.lower()
        
        if file_ext == '.pdf':
            content = self.load_pdf(str(file_path))
        elif file_ext in ['.txt', '.md']:
            content = self.load_txt(str(file_path))
        elif file_ext == '.docx':
            content = self.load_docx(str(file_path))
        else:
            logger.warning(f"Unsupported file type: {file_ext}")
            return None
        
        if not content.strip():
            logger.warning(f"No content extracted from {file_name}")
            return None
        
        return {
            'content': content,
            'filename': file_name,
            'file_path': str(file_path),
            'file_type': file_ext
        }
    
    def chunk_document(self, document: Dict[str, Any]) -> List[LangchainDocument]:
        """Split document into chunks."""
        content = document['content']
        filename = document['filename']
        
        # Create chunks
        chunks = self.text_splitter.split_text(content)
        
        # Convert to Langchain Document objects
        langchain_docs = []
        for i, chunk in enumerate(chunks):
            if chunk.strip():  # Skip empty chunks
                doc = LangchainDocument(
                    page_content=chunk,
                    metadata={
                        'source': filename,
                        'chunk_id': i,
                        'file_path': document['file_path'],
                        'file_type': document['file_type']
                    }
                )
                langchain_docs.append(doc)
        
        logger.info(f"Created {len(langchain_docs)} chunks from {filename}")
        return langchain_docs
    
    def process_directory(self, directory_path: str) -> List[LangchainDocument]:
        """Process all documents in a directory."""
        all_chunks = []
        directory = Path(directory_path)
        
        if not directory.exists():
            logger.error(f"Directory not found: {directory_path}")
            return all_chunks
        
        # Supported file extensions
        supported_extensions = ['.pdf', '.txt', '.md', '.docx']
        
        for file_path in directory.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                logger.info(f"Processing: {file_path.name}")
                document = self.load_document(str(file_path))
                if document:
                    chunks = self.chunk_document(document)
                    all_chunks.extend(chunks)
        
        logger.info(f"Total chunks created: {len(all_chunks)}")
        return all_chunks
    
    def process_file(self, file_path: str) -> List[LangchainDocument]:
        """Process a single file."""
        document = self.load_document(file_path)
        if document:
            return self.chunk_document(document)
        return []


def create_sample_document() -> None:
    """Create a sample document for testing."""
    sample_content = """
    Retrieval-Augmented Generation (RAG) combines retrieval and generation to improve Large Language Models (LLMs). 
    
    RAG Architecture:
    The RAG system consists of two main components:
    1. Retrieval Component: Uses vector databases like FAISS for semantic search
    2. Generation Component: Uses LLMs to generate answers based on retrieved context
    
    Key Benefits:
    - Reduces hallucinations by providing relevant context
    - Improves answer accuracy and factual consistency
    - Enables knowledge-intensive tasks without fine-tuning
    
    Implementation:
    - Embeddings are generated using models like Sentence-BERT
    - Documents are chunked into smaller pieces for efficient retrieval
    - Vector similarity search finds relevant chunks for each query
    - The LLM generates answers using both the query and retrieved context
    
    Applications:
    - Question answering systems
    - Chatbots with domain knowledge
    - Document search and summarization
    - Enterprise knowledge management
    """
    
    os.makedirs("data/sample", exist_ok=True)
    with open("data/sample/rag_overview.txt", "w", encoding="utf-8") as f:
        f.write(sample_content)
    
    logger.info("Sample document created at data/sample/rag_overview.txt")
