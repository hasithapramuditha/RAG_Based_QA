# Usage Guide

This guide explains how to use the RAG-based Question Answering System effectively.

## Quick Start

### 1. Launch the Web Interface

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`.

### 2. Initialize the System

1. Click **"🚀 Initialize RAG System"** in the sidebar
2. Wait for the system to load (this may take a few minutes on first run)
3. You'll see a success message when ready

### 3. Load Documents

**Option A: Use Sample Data**
- Check **"📚 Use Sample Data"**
- Click **"Load Sample Documents"**

**Option B: Upload Your Own Documents**
- Click **"📁 Upload Documents"**
- Select PDF, TXT, MD, or DOCX files
- Click **"📥 Load Uploaded Documents"**

### 4. Ask Questions

1. Type your question in the text area
2. Adjust settings if needed:
   - Number of documents to retrieve (1-10)
   - Show/hide sources
   - Context length
3. Click **"🔍 Get Answer"**

## Interface Overview

### Main Components

#### 1. System Information Panel
- Shows system status and configuration
- Displays model information
- Shows document count

#### 2. Query Interface
- Text area for entering questions
- Settings for retrieval and generation
- Answer display with formatting

#### 3. Sources Panel
- Lists retrieved documents
- Shows similarity scores
- Provides source citations

#### 4. Additional Features
- **Similar Documents**: Find documents similar to a query
- **Evaluation**: Test system performance
- **Save/Load**: Persist vector stores

## Best Practices

### Writing Effective Queries

**Good Questions:**
- "What is machine learning?"
- "How does the attention mechanism work in transformers?"
- "What are the benefits of using RAG?"
- "Explain the difference between BERT and GPT"

**Avoid:**
- Very vague questions: "Tell me about AI"
- Multiple questions in one: "What is ML and how does it work and what are its applications?"
- Questions unrelated to your documents

### Document Preparation

**Optimal Document Structure:**
- Use clear headings and sections
- Avoid very long paragraphs
- Include relevant context
- Ensure good text quality (not scanned images)

**Supported Formats:**
- **PDF**: Text-based PDFs work best
- **TXT**: Plain text files
- **MD**: Markdown files
- **DOCX**: Microsoft Word documents

### Performance Tips

**For Better Results:**
- Use specific, focused questions
- Adjust the number of retrieved documents (3-5 is often optimal)
- Check similarity scores in sources
- Use appropriate context length

**For Faster Performance:**
- Use smaller chunk sizes for large documents
- Limit the number of retrieved documents
- Use sample data for testing

## Advanced Features

### 1. Similar Document Search

Use this to find documents related to a topic without generating an answer:

1. Go to the **"📊 Similar Documents"** tab
2. Enter a query
3. Click **"Find Similar"**
4. Review the results with similarity scores

### 2. System Evaluation

Test the system's performance on known questions:

1. Go to the **"🧪 Evaluation"** tab
2. Enter a question
3. Optionally provide an expected answer
4. Click **"Evaluate"**
5. Review performance metrics

### 3. Vector Store Management

**Save Vector Store:**
- Click **"💾 Save Vector Store"** to persist your indexed documents
- Useful for avoiding re-processing large document sets

**Load Vector Store:**
- Click **"📂 Load Vector Store"** to load previously saved indexes
- Faster startup for repeated use

### 4. Query History

- View your last 5 queries and answers
- Click on any entry to see full details
- Useful for tracking system performance

## Configuration Options

### Retrieval Settings

- **Number of Documents (k)**: How many document chunks to retrieve (1-10)
- **Similarity Threshold**: Minimum similarity score (adjustable in config)
- **Context Length**: Maximum length of combined context

### Generation Settings

- **Temperature**: Controls randomness in generation (adjustable in code)
- **Max Tokens**: Maximum length of generated answer
- **Model Selection**: Choose different LLM models

## Troubleshooting

### Common Issues

**1. No Results Found**
- Check if documents are loaded
- Try broader questions
- Verify document content is relevant

**2. Poor Answer Quality**
- Adjust the number of retrieved documents
- Check similarity scores of sources
- Try rephrasing your question

**3. Slow Performance**
- Reduce number of retrieved documents
- Use smaller context length
- Check system memory usage

**4. Memory Issues**
- Close other applications
- Reduce chunk size in configuration
- Use smaller models

### Error Messages

**"RAG system not initialized"**
- Click "Initialize RAG System" first

**"No documents loaded"**
- Upload documents or use sample data

**"Error processing query"**
- Check the logs for detailed error information
- Try a simpler question
- Restart the system if needed

## Examples

### Example 1: Technical Question

**Question:** "How does the attention mechanism work in transformers?"

**Expected Result:** Detailed explanation of attention, including mathematical formulation and multi-head attention.

### Example 2: Comparison Question

**Question:** "What's the difference between BERT and GPT?"

**Expected Result:** Clear comparison highlighting bidirectional vs unidirectional training, different architectures, and use cases.

### Example 3: Definition Question

**Question:** "What is RAG?"

**Expected Result:** Comprehensive definition with key components and benefits.

## Tips for Different Use Cases

### Academic Research
- Upload research papers and technical documents
- Use specific, technical questions
- Check source citations for verification

### Business Documentation
- Upload company documents, manuals, and procedures
- Ask specific questions about processes or policies
- Use the evaluation feature to test accuracy

### Educational Content
- Upload textbooks and educational materials
- Ask conceptual questions
- Use the similar documents feature to explore related topics

## Performance Metrics

### Understanding the Metrics

- **Documents Retrieved**: Number of document chunks found
- **Sources Found**: Number of unique source documents
- **Similarity Scores**: Relevance of retrieved chunks (0-1 scale)
- **Context Length**: Total length of retrieved context

### Benchmark Expectations

On sample data:
- **Retrieval Accuracy**: ~90%
- **Response Time**: <2 seconds
- **ROUGE-1 Score**: ~0.75 (when evaluated)

## Support

For additional help:
1. Check the logs for error messages
2. Refer to the troubleshooting section
3. Try the test script: `python test_system.py`
4. Review the configuration in `src/config.py`
