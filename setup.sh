#!/bin/bash

# RAG-Based Question Answering System Setup Script
# This script sets up the RAG system on macOS

echo "🤖 RAG-Based Question Answering System Setup"
echo "=============================================="

# Check if Python 3.12+ is installed
echo "📋 Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.12+ first."
    echo "   Run: brew install python@3.12"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "✅ Found Python $PYTHON_VERSION"

# Create virtual environment
echo "📦 Creating virtual environment..."
if [ ! -d "rag_env" ]; then
    python3 -m venv rag_env
    echo "✅ Virtual environment created"
else
    echo "✅ Virtual environment already exists"
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source rag_env/bin/activate

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "📚 Installing dependencies..."
pip install -r requirements.txt

# Create sample data
echo "📄 Creating sample data..."
python scripts/download_sample_data.py

# Run tests
echo "🧪 Running system tests..."
python test_system.py

if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 Setup completed successfully!"
    echo ""
    echo "Next steps:"
    echo "1. Activate the virtual environment: source rag_env/bin/activate"
    echo "2. Run the web interface: streamlit run app.py"
    echo "3. Or run the demo: python demo.py"
    echo ""
    echo "For interactive demo: python demo.py --interactive"
else
    echo ""
    echo "⚠️  Setup completed with some test failures."
    echo "The system may still work, but please check the errors above."
fi

echo ""
echo "📖 For more information, see:"
echo "   • README.md - Project overview"
echo "   • INSTALLATION.md - Detailed installation guide"
echo "   • USAGE.md - How to use the system"
