"""
OpenRouter API Configuration for Medical Graph RAG
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()

# OpenRouter API Configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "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")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

# Qwen Models on OpenRouter
QWEN_CHAT_MODEL = os.getenv("QWEN_CHAT_MODEL", "qwen/qwen3-30b-a3b")
QWEN_EMBEDDING_MODEL = os.getenv("QWEN_EMBEDDING_MODEL", "qwen/qwen3-embedding-4b")

# API Settings
API_TIMEOUT = int(os.getenv("API_TIMEOUT", "120"))
API_MAX_RETRIES = int(os.getenv("API_MAX_RETRIES", "3"))

# OpenAI fallback (for graph operations)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

def get_openrouter_config():
    """Get OpenRouter configuration as dictionary"""
    return {
        "api_key": OPENROUTER_API_KEY,
        "base_url": OPENROUTER_BASE_URL,
        "chat_model": QWEN_CHAT_MODEL,
        "embedding_model": QWEN_EMBEDDING_MODEL,
        "timeout": API_TIMEOUT,
        "max_retries": API_MAX_RETRIES,
    }

def validate_config():
    """Validate that required configuration is present"""
    if OPENROUTER_API_KEY and OPENROUTER_API_KEY.startswith("sk-or-v1-"):
        print("[OK] OpenRouter API key configured")
    else:
        print("[WARNING] OpenRouter API key not properly configured")

    print(f"[OK] Chat Model: {QWEN_CHAT_MODEL}")
    print(f"[OK] Embedding Model: {QWEN_EMBEDDING_MODEL}")
    print(f"[OK] API Base URL: {OPENROUTER_BASE_URL}")
    print(f"[OK] Timeout: {API_TIMEOUT}s, Max Retries: {API_MAX_RETRIES}")

def test_openrouter_api():
    """Test OpenRouter API connectivity and credits"""
    import requests

    print("Testing OpenRouter API...")
    print(f"API Key: {OPENROUTER_API_KEY[:20]}...")
    print(f"Base URL: {OPENROUTER_BASE_URL}")

    # Test authentication
    auth_url = f"{OPENROUTER_BASE_URL}/auth/key"
    headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}"}

    try:
        response = requests.get(auth_url, headers=headers)
        print(f"Auth test status: {response.status_code}")

        if response.status_code == 200:
            auth_data = response.json()
            print(f"Auth successful: {auth_data}")
        else:
            print(f"Auth failed: {response.text}")

    except Exception as e:
        print(f"Auth test error: {e}")

    # Test model availability
    models_url = f"{OPENROUTER_BASE_URL}/models"
    try:
        response = requests.get(models_url, headers=headers)
        print(f"Models test status: {response.status_code}")

        if response.status_code == 200:
            models_data = response.json()
            qwen_models = [m for m in models_data.get("data", []) if "qwen" in m.get("id", "").lower()]
            print(f"Available Qwen models: {len(qwen_models)}")
            for model in qwen_models[:3]:  # Show first 3
                print(f"  - {model.get('id')}")
        else:
            print(f"Models test failed: {response.text}")

    except Exception as e:
        print(f"Models test error: {e}")

if __name__ == "__main__":
    validate_config()
    test_openrouter_api()
