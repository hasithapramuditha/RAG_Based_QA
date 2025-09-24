"""
Configuration settings for the RAG system.
"""

import torch

# Device configuration for Apple Silicon support
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Model configurations
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Lightweight, fast embeddings
LLM_MODEL = "gpt2"  # Base model, can be upgraded to larger models

# Text processing settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
MAX_TOKENS = 512

# Retrieval settings
TOP_K_RESULTS = 5
SIMILARITY_THRESHOLD = 0.7

# File paths
DATA_DIR = "data"
SAMPLE_DATA_DIR = "data/sample"
VECTOR_STORE_PATH = "data/vector_store"

# UI settings
STREAMLIT_CONFIG = {
    "page_title": "RAG QA System",
    "page_icon": "🤖",
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}
