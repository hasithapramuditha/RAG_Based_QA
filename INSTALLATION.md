# Installation Guide

This guide will help you set up the RAG-based Question Answering System on your macOS machine.

## Prerequisites

- **macOS** (optimized for Apple Silicon M1/M2/M3 chips)
- **Python 3.12+** (recommended)
- **8GB+ RAM** (recommended)
- **Internet connection** for downloading models

## Step-by-Step Installation

### 1. Install Homebrew (if not already installed)

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

### 2. Install Python 3.12

```bash
brew install python@3.12
```

### 3. Clone the Repository

```bash
git clone <repository-url>
cd RAG_Based_QA
```

### 4. Create Virtual Environment

```bash
python3.12 -m venv rag_env
source rag_env/bin/activate
```

### 5. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Verify Installation

Run the test script to verify everything is working:

```bash
python test_system.py
```

You should see output indicating all tests passed.

### 7. Set Up Sample Data (Optional)

```bash
python scripts/download_sample_data.py
```

## Troubleshooting

### Common Issues

#### 1. PyTorch MPS Issues
If you encounter issues with MPS (Apple Silicon GPU acceleration):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

#### 2. Memory Issues
If you run out of memory:
- Reduce `CHUNK_SIZE` in `src/config.py`
- Use smaller models (e.g., `distilbert-base-uncased` instead of `gpt2`)
- Close other applications

#### 3. Model Download Issues
If models fail to download:
- Check your internet connection
- Try using a VPN if you're in a restricted region
- Download models manually from Hugging Face

#### 4. FAISS Installation Issues
If FAISS fails to install:

```bash
pip install faiss-cpu --no-cache-dir
```

Or for GPU support (if available):

```bash
pip install faiss-gpu --no-cache-dir
```

## Performance Optimization

### For Apple Silicon Macs

1. **Enable MPS acceleration** (automatic in the code)
2. **Use appropriate model sizes**:
   - Embeddings: `all-MiniLM-L6-v2` (lightweight)
   - LLM: `gpt2` (base model) or `distilgpt2` (smaller)

### For Intel Macs

1. **Use CPU-optimized models**
2. **Consider using smaller chunk sizes**
3. **Monitor memory usage**

## Environment Variables

Create a `.env` file in the project root for configuration:

```env
# Optional: OpenAI API key for better embeddings
OPENAI_API_KEY=your_api_key_here

# Optional: Hugging Face token for private models
HUGGINGFACE_HUB_TOKEN=your_token_here

# Model configuration
EMBEDDING_MODEL=all-MiniLM-L6-v2
LLM_MODEL=gpt2
CHUNK_SIZE=500
CHUNK_OVERLAP=50
```

## Verification

After installation, verify your setup by running:

```bash
# Test individual components
python -c "from src.embeddings import test_embedding_generation; test_embedding_generation()"
python -c "from src.retrieval import test_retrieval_system; test_retrieval_system()"
python -c "from src.generation import test_generation_system; test_generation_system()"

# Test complete system
python test_system.py

# Run the web interface
streamlit run app.py
```

## Next Steps

1. **Run the Streamlit app**: `streamlit run app.py`
2. **Upload your own documents** or use sample data
3. **Ask questions** and explore the system
4. **Check the evaluation tab** for performance metrics

## Support

If you encounter issues:

1. Check the logs for error messages
2. Verify all dependencies are installed correctly
3. Ensure you have sufficient memory and storage
4. Try running individual components to isolate issues

For additional help, refer to the main README.md or create an issue in the repository.
