import numpy as np
import os
import requests
import time
import asyncio
from typing import Optional
from openai import AsyncOpenAI

from ._utils import compute_args_hash, wrap_embedding_func_with_attrs, logger
from .base import BaseKVStorage

# Import OpenRouter configuration
try:
    from openrouter_config import get_openrouter_config, OPENROUTER_API_KEY, OPENROUTER_BASE_URL, QWEN_CHAT_MODEL, QWEN_EMBEDDING_MODEL
except ImportError:
    # Fallback configuration if config file not found
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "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")
    OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    QWEN_CHAT_MODEL = os.getenv("QWEN_CHAT_MODEL", "qwen/qwen3-30b-a3b")
    QWEN_EMBEDDING_MODEL = os.getenv("QWEN_EMBEDDING_MODEL", "qwen/qwen3-embedding-4b")


async def openai_complete_if_cache(
    model, prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    openai_async_client = AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_API_BASE_URL")
    )
    hashing_kv: BaseKVStorage = kwargs.pop("hashing_kv", None)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})
    if hashing_kv is not None:
        args_hash = compute_args_hash(model, messages)
        if_cache_return = await hashing_kv.get_by_id(args_hash)
        if if_cache_return is not None:
            return if_cache_return["return"]

    response = await openai_async_client.chat.completions.create(
        model=model, messages=messages, **kwargs
    )

    if hashing_kv is not None:
        await hashing_kv.upsert(
            {args_hash: {"return": response.choices[0].message.content, "model": model}}
        )
    return response.choices[0].message.content


async def gpt_4o_complete(
    prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    return await openai_complete_if_cache(
        "gpt-4o",
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )


async def gpt_4o_mini_complete(
    prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    return await openai_complete_if_cache(
        "gpt-4o-mini",
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )


@wrap_embedding_func_with_attrs(embedding_dim=1536, max_token_size=8192)
async def openai_embedding(texts: list[str]) -> np.ndarray:
    openai_async_client = AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_API_BASE_URL")
    )
    response = await openai_async_client.embeddings.create(
        model="text-embedding-3-small", input=texts, encoding_format="float"
    )
    return np.array([dp.embedding for dp in response.data])


@wrap_embedding_func_with_attrs(embedding_dim=1536, max_token_size=8192)
async def qwen_embedding(texts: list[str]) -> np.ndarray:
    """Qwen embedding function via OpenRouter"""
    openrouter_client = AsyncOpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
    )

    try:
        response = await openrouter_client.embeddings.create(
            model=QWEN_EMBEDDING_MODEL,
            input=texts,
            encoding_format="float"
        )
        return np.array([dp.embedding for dp in response.data])
    except Exception as e:
        logger.error(f"OpenRouter embedding error: {e}")
        # Fallback to zero embeddings if API fails
        logger.warning("Using zero embeddings as fallback")
        return np.zeros((len(texts), 1536))


# OpenRouter Qwen Integration for query responses only
class OpenRouterQwenClient:
    def __init__(self):
        self.api_key = OPENROUTER_API_KEY
        self.base_url = OPENROUTER_BASE_URL
        self.model_name = QWEN_CHAT_MODEL
        self.timeout = 120  # Extended timeout for complex medical queries
        self.max_retries = 3

        # Initialize OpenAI-compatible client for OpenRouter
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )

    async def _make_request_async(self, messages, **kwargs):
        """Make async request to OpenRouter API"""
        for attempt in range(self.max_retries):
            try:
                response = await self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    timeout=self.timeout,
                    **kwargs
                )
                return response
            except Exception as e:
                if attempt < self.max_retries - 1:
                    wait_time = (2 ** attempt) + (0.1 * attempt)
                    logger.warning(f"OpenRouter API retry {attempt + 1} in {wait_time:.1f}s... Error: {e}")
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(f"OpenRouter API failed after {self.max_retries} attempts: {e}")
                    raise

    def _parse_response(self, response):
        """Parse and clean OpenRouter response"""
        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError) as e:
            logger.error(f"Invalid OpenRouter response format: {e}")
            raise ValueError("Invalid response format from OpenRouter API")

        # Remove Qwen reasoning tags if present
        if "</think>" in content:
            content = content.split("</think>")[-1]
        content = content.replace("<think>", "").replace("</think>", "")

        # Basic validation for medical responses
        content = content.strip()
        if not content:
            logger.warning("Empty response from OpenRouter API")
            raise ValueError("Empty response from OpenRouter API")

        return content

    def _validate_medical_response(self, content):
        """Validate response quality for medical queries"""
        # Check for basic coherence (not just error messages)
        error_indicators = [
            "i apologize", "sorry", "error", "unable to", "cannot provide",
            "technical issue", "try again", "unavailable"
        ]

        content_lower = content.lower()
        if any(indicator in content_lower for indicator in error_indicators):
            logger.warning(f"Potentially low-quality medical response detected: {content[:100]}...")
            return False

        # Check minimum length for meaningful medical response
        if len(content) < 50:
            logger.warning(f"Response too short for medical query: {len(content)} characters")
            return False

        return True


_openrouter_client = None

def get_openrouter_client():
    """Get or create OpenRouter client singleton"""
    global _openrouter_client
    if _openrouter_client is None:
        _openrouter_client = OpenRouterQwenClient()
    return _openrouter_client


async def qwen_30b_complete(
    prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    """Qwen 3-30B completion function for query responses via OpenRouter"""
    client = get_openrouter_client()
    hashing_kv: Optional[BaseKVStorage] = kwargs.pop("hashing_kv", None)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})

    # Check cache first
    if hashing_kv is not None:
        args_hash = compute_args_hash(client.model_name, messages)
        if_cache_return = await hashing_kv.get_by_id(args_hash)
        if if_cache_return is not None:
            return if_cache_return["return"]

    try:
        # Make the API call via OpenRouter
        response = await client._make_request_async(messages, **kwargs)
        content = client._parse_response(response)

        # Debug: Check for empty responses
        if not content or not content.strip():
            logger.error(f"OpenRouter API returned empty content. Response status: {getattr(response, 'status_code', 'unknown')}")
            logger.error(f"Raw response: {response}")
            logger.error(f"Messages sent: {messages}")
            raise ValueError("OpenRouter API returned empty response")

        # Validate response quality for medical queries
        if not client._validate_medical_response(content):
            logger.warning("OpenRouter Qwen response failed validation, using fallback")
            raise ValueError("Response validation failed")

        # Cache the response
        if hashing_kv is not None:
            await hashing_kv.upsert(
                {args_hash: {"return": content, "model": client.model_name}}
            )

        return content

    except Exception as e:
        logger.error(f"OpenRouter API error: {e}")
        logger.error(f"Error type: {type(e).__name__}")
        logger.error(f"Messages that caused error: {messages[:2]}...")  # First 2 messages for debugging

        # Provide context-aware fallback for medical queries
        fallback_response = (
            "I apologize, but I'm currently experiencing technical difficulties and cannot provide "
            "a complete medical analysis at this time. For accurate medical information and diagnosis, "
            "please consult with a qualified healthcare professional. If this is a medical emergency, "
            "seek immediate medical attention."
        )

        # Cache the fallback response to avoid repeated API calls
        if hashing_kv is not None:
            await hashing_kv.upsert(
                {args_hash: {"return": fallback_response, "model": "fallback", "error": str(e)}}
            )

        return fallback_response
