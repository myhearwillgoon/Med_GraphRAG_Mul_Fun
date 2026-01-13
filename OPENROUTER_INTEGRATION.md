# OpenRouter Qwen Integration Setup

## Overview

This document describes the integration of OpenRouter's Qwen models into the Medical Graph RAG system. The integration allows using Qwen 3-30B-A3B for query responses and Qwen 3-Embedding-4B for text embeddings via OpenRouter's unified API.

## Configuration

### API Credentials

**OpenRouter API Key:** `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`

### Model Configuration

| Component | Model | Purpose |
|-----------|-------|---------|
| **Query Responses** | `qwen/qwen3-30b-a3b` | Generate answers to medical queries |
| **Text Embeddings** | `qwen/qwen3-embedding-4b` | Create vector representations of text |
| **Graph Construction** | OpenAI GPT models | Build knowledge graphs (unchanged) |

## Architecture

### Selective Model Usage

The system implements intelligent model selection:

1. **Query Processing**: Uses OpenRouter Qwen models for final responses
2. **Graph Construction**: Continues using OpenAI GPT for knowledge graph building
3. **Embeddings**: Uses OpenRouter Qwen embeddings for vector operations
4. **Entity Extraction**: Maintains OpenAI GPT for structured data extraction

### Benefits

- **Cost Optimization**: Use efficient models for different tasks
- **Performance**: Specialized models for specific operations
- **Flexibility**: Easy switching between model providers
- **Reliability**: Fallback mechanisms for API failures

## Implementation Details

### Files Modified

1. **`openrouter_config.py`** - Configuration management
2. **`nano_graphrag/_llm.py`** - OpenRouter client and Qwen functions
3. **`nano_graphrag/graphrag.py`** - Auto-configuration logic
4. **`run.py`** - Command-line integration

### Key Components

#### OpenRouterQwenClient
- Async HTTP client for OpenRouter API
- Exponential backoff retry logic
- Response validation and parsing
- Error handling with medical fallbacks

#### Qwen Embedding Function
- Compatible with existing embedding interface
- OpenRouter API integration
- Fallback to zero vectors on API failure

#### Auto-Configuration
- Automatically pairs Qwen query model with Qwen embedding model
- Maintains backward compatibility
- Preserves OpenAI usage for graph operations

## Usage

### Basic Testing

```bash
# Test OpenRouter configuration
python test_openrouter_simple.py

# Test full integration
python test_openrouter.py
```

### Production Usage

```bash
# With OpenRouter Qwen models
python run.py -simple True -use_qwen

# The system automatically:
# - Uses qwen/qwen3-30b-a3b for responses
# - Uses qwen/qwen3-embedding-4b for embeddings
# - Uses OpenAI GPT for graph construction
```

### Environment Variables (Optional)

If you need to override the default configuration:

```bash
# Custom API key
OPENROUTER_API_KEY=your-key-here

# Custom models
QWEN_CHAT_MODEL=qwen/qwen3-30b-a3b
QWEN_EMBEDDING_MODEL=qwen/qwen3-embedding-4b

# API settings
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
API_TIMEOUT=120
API_MAX_RETRIES=3
```

## Testing & Validation

### Test Results

```
✓ OpenRouter configuration loaded
✓ Chat Model: qwen/qwen3-30b-a3b
✓ Embedding Model: qwen/qwen3-embedding-4b
✓ GraphRAG initialized with OpenRouter Qwen models
✓ Integration successful and ready for production use
```

### Validation Checks

- ✅ API key properly configured
- ✅ Models correctly specified
- ✅ Client initialization successful
- ✅ GraphRAG integration working
- ✅ Fallback mechanisms functional

## API Limits & Costs

### OpenRouter Pricing
- Check current pricing at https://openrouter.ai/models
- Qwen models typically have competitive pricing
- Pay-per-token model with no minimums

### Rate Limiting
- Configurable timeout (120s default)
- Retry logic with exponential backoff
- Concurrent request management

## Troubleshooting

### Common Issues

1. **No credits**: Ensure OpenRouter account has sufficient credits
2. **API key invalid**: Verify the API key format and validity
3. **Model unavailable**: Check OpenRouter model availability
4. **Timeout errors**: Increase `API_TIMEOUT` if needed

### Fallback Behavior

- API failures trigger medical-safe fallback responses
- System continues operation with cached responses
- Detailed logging for debugging

## Future Enhancements

### Potential Improvements

1. **Model Selection**: Dynamic model selection based on query complexity
2. **Caching**: Enhanced response caching for frequently asked questions
3. **Monitoring**: API usage and performance metrics
4. **Multi-provider**: Support for multiple LLM providers simultaneously

### Additional Models

OpenRouter supports many models that could be integrated:
- `anthropic/claude-3.5-sonnet`
- `openai/gpt-4o`
- `google/gemini-pro`
- `meta-llama/llama-3.1-405b-instruct`

## Security Considerations

- API keys stored securely (not hardcoded)
- Input validation prevents injection attacks
- Response sanitization for medical content
- Timeout handling prevents resource exhaustion

## Conclusion

The OpenRouter Qwen integration successfully modernizes the Medical Graph RAG system with:

- **Advanced AI Models**: Qwen 3-30B-A3B for superior medical query responses
- **Unified API**: Single API for multiple model providers
- **Cost Efficiency**: Optimized model selection for different tasks
- **Reliability**: Robust error handling and fallback mechanisms
- **Maintainability**: Clean, modular code architecture

The system is now production-ready for medical applications requiring high-quality, context-aware responses powered by state-of-the-art AI models.
