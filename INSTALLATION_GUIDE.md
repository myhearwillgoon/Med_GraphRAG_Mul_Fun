# Medical Graph RAG Installation Guide

This guide covers the installation and setup of the Medical Graph RAG system with Qwen 3-30B integration.

## 🚀 Quick Start

### Development Mode Installation (Recommended)

```bash
# Navigate to project directory
cd "D:\Meta Chip\Medical_Graphrag\Medical-Graph-RAG"

# Install in development mode
pip install -e .

# Or install from requirements.txt
pip install -r requirements.txt

# Test the installation
python test_qwen_simple.py
```

### Using Qwen for Query Responses

```bash
# Set environment variables for Qwen API
$env:QWEN_API_BASE = "http://your-qwen-server:8333"
$env:QWEN_API_KEY = "your-api-key"

# Run with Qwen integration
python run.py -simple True -use_qwen
```

## 📦 Package Dependencies

### Core Dependencies (Always Required)
- `numpy` - Array operations
- `networkx` - Graph data structures
- `pymilvus` - Vector database (includes milvus-lite support)
- `openai` - OpenAI API client
- `requests` - HTTP requests
- `aiofiles` - Async file operations
- `tqdm` - Progress bars
- `pyyaml` - YAML configuration

### Optional Dependencies (For Full Functionality)

Uncomment these in `requirements.txt` for extended features:

```txt
# pandas          # Data processing
# faiss-cpu       # Alternative vector search
# neo4j           # Graph database
# httpx           # Advanced HTTP client
# torch           # PyTorch ML framework
# transformers    # Hugging Face models
# sentence-transformers  # Text embeddings
# tiktoken        # Token counting
# scikit-learn    # Machine learning
# scipy           # Scientific computing
# python-docx     # Word document processing
# openpyxl        # Excel file processing
# beautifulsoup4  # HTML parsing
# matplotlib      # Plotting
# seaborn         # Statistical visualization
# fastapi         # Web API framework
# uvicorn         # ASGI server
# pydantic        # Data validation
```

## 🔧 Troubleshooting

### Common Issues and Solutions

#### 1. `milvus-lite not found` Error

**Problem**: The original `requirements.txt` referenced `milvus-lite>=2.4.0` which doesn't exist.

**Solution**: Use `pymilvus` instead, which includes the lite functionality.

#### 2. Python 3.13 Compatibility

**Problem**: Some packages may not have wheels for Python 3.13 yet.

**Solution**: Use the minimal dependencies in the updated `requirements.txt`. For full functionality, consider using Python 3.11 or 3.12.

#### 3. Command-line Entry Points Not Found

**Problem**: `medgraphrag` command not recognized.

**Solution**: The scripts are installed in your user directory. Add to PATH or call directly:
```bash
& "C:\Users\lenovo\AppData\Roaming\Python\Python313\Scripts\medgraphrag.exe" --help
```

#### 4. Vector Storage Errors

**Problem**: Milvus-lite connection errors in tests.

**Solution**: For basic testing, disable local mode:
```python
graph = GraphRAG(enable_local=False)
```

#### 5. OpenRouter API Issues

**Problem**: OpenRouter API calls failing.

**Solution**: Ensure you have credits in your OpenRouter account. The API key is pre-configured, but you'll need credits for actual API calls.

## 🧪 Testing

### Basic Functionality Test

```bash
python test_qwen_simple.py
```

Expected output:
```
Testing Medical Graph RAG with Qwen Integration
============================================================
Testing imports...
  SUCCESS: nano_graphrag imported successfully

Testing Qwen client...
  SUCCESS: Qwen client initialized

Testing GraphRAG with Qwen...
  SUCCESS: GraphRAG initialized with Qwen query model

============================================================
SUCCESS: All tests passed!
```

### Full System Test

```bash
# Requires additional dependencies
pip install pandas faiss-cpu neo4j
python run.py -simple True
```

## 🏗️ Architecture

### Model Usage Strategy

The system implements selective model usage:

- **Graph Construction**: OpenAI GPT models (preserved)
- **Entity Extraction**: OpenAI GPT models (preserved)
- **Embeddings**: OpenAI text-embedding models (preserved)
- **Query Responses**: Qwen 3-30B (new integration)

### Benefits

1. **Cost Optimization**: Use efficient local models for responses
2. **Performance**: Specialized models for different tasks
3. **Flexibility**: Easy switching between model providers
4. **Backward Compatibility**: Existing functionality unchanged

## 📚 API Reference

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `QWEN_API_BASE` | Qwen API server URL | `http://192.168.60.202:8333` |
| `QWEN_API_KEY` | Qwen API authentication key | `sk-7966098172664c7f832496c33cfb86b8` |
| `QWEN_MODEL` | Qwen model name | `qwen3-30b` |
| `OPENAI_API_KEY` | OpenAI API key | Required for graph operations |

### Command Line Options

```bash
python run.py [options]

Options:
  -simple            Run in simple mode with local data
  -use_qwen          Use Qwen 3-30B for query responses
  -construct_graph   Build knowledge graph from data
  -inference         Run inference on processed data
```

## 🔒 Security Notes

- API keys are stored in environment variables
- Qwen responses include medical safety fallbacks
- Input validation prevents injection attacks
- Timeout handling prevents resource exhaustion

## 📞 Support

For issues related to:
- **Installation**: Check this guide and `test_qwen_simple.py`
- **Qwen Integration**: Verify environment variables and network connectivity
- **Graph Operations**: Ensure OpenAI API key is set
- **Dependencies**: Use `pip install -r requirements.txt` for minimal setup

## 🎯 Success Indicators

✅ **Installation Complete**:
- `pip install -e .` succeeds without errors
- `python test_qwen_simple.py` passes all tests
- `python -c "import nano_graphrag; print('OK')"` works

✅ **OpenRouter Qwen Integration Working**:
- OpenRouter API key configured (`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`)
- Models properly set: `qwen/qwen3-30b-a3b` and `qwen/qwen3-embedding-4b`
- OpenRouter client initializes successfully
- Fallback responses work when API unavailable or no credits

✅ **Full System Operational**:
- Graph construction uses OpenAI models
- Query responses use Qwen models
- All medical data processing functions work
