"""
Script to download sample documents for the RAG system.
"""

import os
import requests
import logging
from pathlib import Path
from urllib.parse import urlparse

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Sample documents to download
SAMPLE_DOCUMENTS = [
    {
        "name": "rag_overview.txt",
        "content": """
Retrieval-Augmented Generation (RAG) combines retrieval and generation to improve Large Language Models (LLMs). 

RAG Architecture:
The RAG system consists of two main components:
1. Retrieval Component: Uses vector databases like FAISS for semantic search
2. Generation Component: Uses LLMs to generate answers based on retrieved context

Key Benefits:
- Reduces hallucinations by providing relevant context
- Improves answer accuracy and factual consistency
- Enables knowledge-intensive tasks without fine-tuning
- Provides source citations for transparency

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

Technical Details:
RAG systems typically use transformer-based models for both retrieval and generation. The retrieval component creates dense vector representations of documents and queries, enabling semantic similarity search. The generation component uses pre-trained language models fine-tuned on question-answering tasks.

Performance Considerations:
- Chunk size affects retrieval precision and recall
- Embedding model choice impacts semantic understanding
- LLM model size balances quality and computational cost
- Vector database selection affects search speed and scalability
"""
    },
    {
        "name": "machine_learning_basics.txt",
        "content": """
Machine Learning Fundamentals

Machine learning is a subset of artificial intelligence that focuses on algorithms that can learn from data without being explicitly programmed.

Types of Machine Learning:

1. Supervised Learning:
- Uses labeled training data
- Examples: classification, regression
- Algorithms: linear regression, decision trees, neural networks

2. Unsupervised Learning:
- Finds patterns in unlabeled data
- Examples: clustering, dimensionality reduction
- Algorithms: k-means, PCA, autoencoders

3. Reinforcement Learning:
- Learns through interaction with environment
- Examples: game playing, robotics
- Algorithms: Q-learning, policy gradient methods

Key Concepts:

Feature Engineering:
- Selecting relevant input variables
- Transforming raw data into features
- Handling missing values and outliers

Model Evaluation:
- Training vs. testing data
- Cross-validation techniques
- Metrics: accuracy, precision, recall, F1-score

Overfitting and Underfitting:
- Overfitting: model performs well on training data but poorly on test data
- Underfitting: model is too simple to capture underlying patterns
- Solutions: regularization, dropout, early stopping

Deep Learning:
Deep learning uses neural networks with multiple hidden layers to learn complex patterns in data.

Convolutional Neural Networks (CNNs):
- Specialized for image processing
- Use convolutional layers to detect features
- Applications: image classification, object detection

Recurrent Neural Networks (RNNs):
- Process sequential data
- Maintain hidden state across time steps
- Applications: natural language processing, time series

Transformers:
- Attention-based architecture
- Parallel processing of sequences
- Foundation for modern NLP models like BERT and GPT

Applications of Machine Learning:
- Computer vision: image recognition, medical imaging
- Natural language processing: translation, chatbots
- Recommendation systems: e-commerce, streaming
- Autonomous vehicles: perception, decision making
- Healthcare: drug discovery, diagnosis assistance
"""
    },
    {
        "name": "transformer_attention.txt",
        "content": """
The Transformer Architecture and Attention Mechanism

The Transformer architecture, introduced in "Attention Is All You Need" (Vaswani et al., 2017), revolutionized natural language processing by replacing recurrent and convolutional layers with attention mechanisms.

Key Innovation - Attention:
The attention mechanism allows the model to focus on different parts of the input sequence when processing each element. This enables the model to capture long-range dependencies more effectively than RNNs.

Self-Attention:
Self-attention computes a weighted sum of all input positions, where the weights are determined by the compatibility between the current position and all other positions.

Mathematical Formulation:
Attention(Q,K,V) = softmax(QK^T/√d_k)V

Where:
- Q: Query matrix
- K: Key matrix  
- V: Value matrix
- d_k: dimension of key vectors

Multi-Head Attention:
Instead of using a single attention function, the Transformer uses multiple attention heads in parallel. This allows the model to attend to different types of relationships simultaneously.

MultiHead(Q,K,V) = Concat(head_1, ..., head_h)W^O

Where each head is:
head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)

Position Encoding:
Since the Transformer doesn't have inherent notion of sequence order, positional encodings are added to input embeddings to provide position information.

PE(pos, 2i) = sin(pos/10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos/10000^(2i/d_model))

Transformer Architecture:
The Transformer consists of an encoder and decoder, each containing multiple identical layers:

Encoder Layer:
1. Multi-head self-attention
2. Add & Norm (residual connection + layer normalization)
3. Position-wise feed-forward network
4. Add & Norm

Decoder Layer:
1. Masked multi-head self-attention
2. Add & Norm
3. Multi-head attention over encoder output
4. Add & Norm
5. Position-wise feed-forward network
6. Add & Norm

Advantages of Transformers:
- Parallelization: Unlike RNNs, all positions can be processed simultaneously
- Long-range dependencies: Attention mechanism captures relationships across the entire sequence
- Interpretability: Attention weights provide insights into model decisions
- Scalability: Architecture scales well with increased model size and data

Applications:
- Machine translation: BLEU score improvements over previous methods
- Language modeling: GPT models use decoder-only architecture
- Text understanding: BERT uses encoder-only architecture
- Image processing: Vision Transformers (ViTs) apply attention to image patches

Modern Developments:
- BERT: Bidirectional encoder representations
- GPT: Generative pre-trained transformers
- T5: Text-to-text transfer transformer
- Vision Transformers: Applying attention to computer vision tasks
"""
    },
    {
        "name": "bert_explanation.txt",
        "content": """
BERT: Bidirectional Encoder Representations from Transformers

BERT (Bidirectional Encoder Representations from Transformers) is a revolutionary model introduced by Google in 2018 that achieved state-of-the-art results across multiple NLP tasks.

Key Innovation - Bidirectional Training:
Unlike previous language models that process text left-to-right or right-to-left, BERT is trained bidirectionally. This means it can see the entire input sequence at once, leading to better understanding of context.

Architecture:
BERT uses the Transformer encoder architecture with several modifications:

1. Bidirectional Training:
- Masked Language Modeling (MLM): Randomly masks 15% of input tokens and predicts them
- Next Sentence Prediction (NSP): Predicts whether two sentences follow each other

2. Input Representation:
- Token embeddings: WordPiece tokenization
- Segment embeddings: Distinguish between sentence A and B
- Position embeddings: Indicate token position

Pre-training Tasks:

Masked Language Modeling (MLM):
- Randomly masks 15% of tokens in each sequence
- 80% replaced with [MASK] token
- 10% replaced with random token
- 10% left unchanged
- Model predicts original token

Next Sentence Prediction (NSP):
- Takes two sentences as input
- 50% of time, second sentence follows first
- 50% of time, second sentence is random
- Model predicts if sentences are consecutive

BERT Variants:

BERT-Base:
- 12 transformer layers
- 12 attention heads
- 768 hidden dimensions
- 110M parameters

BERT-Large:
- 24 transformer layers
- 16 attention heads
- 1024 hidden dimensions
- 340M parameters

Fine-tuning for Downstream Tasks:
BERT can be fine-tuned for various NLP tasks by adding task-specific layers:

1. Classification: Add classification head on [CLS] token
2. Named Entity Recognition: Predict label for each token
3. Question Answering: Predict start and end positions
4. Sentiment Analysis: Binary or multi-class classification

Performance Improvements:
BERT achieved significant improvements over previous models:
- GLUE benchmark: 7.7% improvement
- SQuAD 1.1: 1.5 F1 improvement
- SQuAD 2.0: 5.1 F1 improvement

Impact on NLP:
BERT's success led to numerous follow-up models:
- RoBERTa: Improved training procedure
- ALBERT: Reduced parameter count
- DistilBERT: Smaller, faster version
- ELECTRA: More efficient pre-training

Applications:
- Search engines: Better understanding of queries and documents
- Chatbots: Improved conversation understanding
- Text classification: Sentiment, topic, intent classification
- Information extraction: Named entities, relationships
- Question answering: Reading comprehension systems

Limitations:
- Computational cost: Requires significant resources for training and inference
- Context length: Limited by attention mechanism complexity
- Task-specific fine-tuning: Still requires labeled data for each task
"""
    },
    {
        "name": "vector_databases.txt",
        "content": """
Vector Databases for Semantic Search

Vector databases are specialized databases designed to store, index, and search high-dimensional vectors efficiently. They are essential components in modern AI applications, particularly in retrieval-augmented generation (RAG) systems.

What are Vector Databases?
Vector databases store data as high-dimensional vectors (embeddings) and enable similarity search based on vector distance metrics. They are optimized for operations like:
- Approximate nearest neighbor (ANN) search
- Cosine similarity computation
- Euclidean distance calculations

Key Features:

1. High-Dimensional Storage:
- Handle vectors with hundreds to thousands of dimensions
- Efficient storage and compression techniques
- Support for various data types and metadata

2. Fast Similarity Search:
- Indexing algorithms for sub-linear search time
- Approximate search for large-scale applications
- Multiple distance metrics (cosine, euclidean, dot product)

3. Scalability:
- Horizontal scaling across multiple machines
- Distributed indexing and search
- Real-time updates and insertions

Popular Vector Databases:

FAISS (Facebook AI Similarity Search):
- Library for efficient similarity search
- GPU acceleration support
- Multiple indexing algorithms
- Used by many production systems

Pinecone:
- Managed vector database service
- Real-time updates and filtering
- Built-in vector search capabilities
- REST API and SDK support

Weaviate:
- Open-source vector database
- GraphQL API
- Built-in ML models
- Hybrid search capabilities

Chroma:
- Open-source embedding database
- Simple Python API
- Persistent storage
- Collection-based organization

Vector Search Algorithms:

1. Exact Search:
- Brute force comparison
- Guaranteed accuracy
- O(n) complexity
- Suitable for small datasets

2. Approximate Search:
- Hashing-based methods (LSH)
- Tree-based methods (KD-trees, Ball trees)
- Graph-based methods (HNSW)
- Trade accuracy for speed

Hierarchical Navigable Small World (HNSW):
- Graph-based indexing algorithm
- Logarithmic search complexity
- Good balance of accuracy and speed
- Used by many modern vector databases

Applications in RAG Systems:

Document Retrieval:
- Convert documents to embeddings
- Store in vector database
- Retrieve relevant chunks for queries
- Enable semantic search over large corpora

Real-time Search:
- Index new documents as they arrive
- Support dynamic updates
- Maintain search performance
- Enable live knowledge bases

Hybrid Search:
- Combine vector search with keyword search
- Filter by metadata attributes
- Support complex query types
- Improve search precision

Performance Considerations:

Index Size:
- Larger indices provide better accuracy
- Memory requirements scale with index size
- Choose appropriate index parameters
- Consider compression techniques

Search Speed:
- Trade-off between speed and accuracy
- Batch processing for multiple queries
- Caching frequently accessed vectors
- Optimize for your use case

Accuracy Metrics:
- Recall@k: Percentage of relevant results in top-k
- Precision@k: Percentage of relevant results among top-k
- Mean Average Precision (MAP)
- Normalized Discounted Cumulative Gain (NDCG)

Best Practices:

1. Embedding Quality:
- Use appropriate embedding models
- Consider domain-specific embeddings
- Regularize embeddings for better performance
- Fine-tune embeddings on your data

2. Chunking Strategy:
- Optimal chunk size for your use case
- Overlap between chunks
- Preserve semantic boundaries
- Consider hierarchical chunking

3. Index Configuration:
- Choose appropriate distance metric
- Set proper index parameters
- Monitor index quality
- Regular reindexing for updates

Future Trends:
- Multi-modal vector search (text, images, audio)
- Federated vector databases
- Real-time learning and adaptation
- Integration with edge computing
"""
    }
]


def create_sample_data_directory():
    """Create the sample data directory."""
    sample_dir = Path("data/sample")
    sample_dir.mkdir(parents=True, exist_ok=True)
    return sample_dir


def create_sample_documents():
    """Create sample documents from the predefined content."""
    sample_dir = create_sample_data_directory()
    
    logger.info("Creating sample documents...")
    
    for doc in SAMPLE_DOCUMENTS:
        file_path = sample_dir / doc["name"]
        
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(doc["content"])
        
        logger.info(f"Created: {file_path}")
    
    logger.info(f"Created {len(SAMPLE_DOCUMENTS)} sample documents in {sample_dir}")


def download_paper_from_arxiv(arxiv_id: str, filename: str):
    """Download a paper from arXiv."""
    try:
        # Construct arXiv URL
        url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        
        # Download the PDF
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        # Save to file
        sample_dir = create_sample_data_directory()
        file_path = sample_dir / filename
        
        with open(file_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        logger.info(f"Downloaded: {file_path}")
        return True
        
    except Exception as e:
        logger.error(f"Error downloading {arxiv_id}: {e}")
        return False


def create_test_queries():
    """Create test queries for evaluation."""
    test_queries = [
        {
            "question": "What is RAG and how does it work?",
            "expected_answer": "RAG (Retrieval-Augmented Generation) combines retrieval and generation to improve Large Language Models by first retrieving relevant documents using vector similarity search, then using an LLM to generate answers based on the retrieved context."
        },
        {
            "question": "What are the benefits of using RAG?",
            "expected_answer": "RAG reduces hallucinations, improves answer accuracy and factual consistency, enables knowledge-intensive tasks without fine-tuning, and provides source citations for transparency."
        },
        {
            "question": "How does the attention mechanism work in Transformers?",
            "expected_answer": "The attention mechanism allows the model to focus on different parts of the input sequence when processing each element. It computes a weighted sum of all input positions, where weights are determined by compatibility between positions."
        },
        {
            "question": "What is BERT and how is it different from other models?",
            "expected_answer": "BERT (Bidirectional Encoder Representations from Transformers) is a model that uses bidirectional training, unlike previous models that process text left-to-right or right-to-left. It can see the entire input sequence at once."
        },
        {
            "question": "What are vector databases used for?",
            "expected_answer": "Vector databases are specialized databases designed to store, index, and search high-dimensional vectors efficiently. They enable similarity search based on vector distance metrics and are essential for semantic search in RAG systems."
        },
        {
            "question": "What is machine learning?",
            "expected_answer": "Machine learning is a subset of artificial intelligence that focuses on algorithms that can learn from data without being explicitly programmed."
        },
        {
            "question": "What are the types of machine learning?",
            "expected_answer": "The main types are supervised learning (uses labeled data for classification/regression), unsupervised learning (finds patterns in unlabeled data like clustering), and reinforcement learning (learns through interaction with environment)."
        },
        {
            "question": "How does multi-head attention work?",
            "expected_answer": "Multi-head attention uses multiple attention heads in parallel, allowing the model to attend to different types of relationships simultaneously. Each head computes attention independently, and the results are concatenated."
        }
    ]
    
    # Save test queries to JSON file
    import json
    sample_dir = create_sample_data_directory()
    queries_file = sample_dir / "test_queries.json"
    
    with open(queries_file, 'w', encoding='utf-8') as f:
        json.dump(test_queries, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Created test queries file: {queries_file}")
    return test_queries


def main():
    """Main function to set up sample data."""
    logger.info("Setting up sample data for RAG system...")
    
    # Create sample documents
    create_sample_documents()
    
    # Create test queries
    create_test_queries()
    
    # Optional: Download papers from arXiv (uncomment if needed)
    # logger.info("Downloading papers from arXiv...")
    # download_paper_from_arxiv("1706.03762", "attention_paper.pdf")  # Attention is All You Need
    # download_paper_from_arxiv("1810.04805", "bert_paper.pdf")        # BERT paper
    # download_paper_from_arxiv("2005.11401", "rag_paper.pdf")         # RAG paper
    
    logger.info("Sample data setup completed!")
    logger.info("You can now run the RAG system with: streamlit run app.py")


if __name__ == "__main__":
    main()
