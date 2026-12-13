"""
LLM module - LLM client implementations.

Provides abstract base class and concrete implementations for LLM backends.
Currently supports OpenAI-compatible providers.
"""

from hydroautoscientist.model_clients.base import LLMClient
from hydroautoscientist.model_clients.openai_compatible import OpenAICompatibleClient

__all__ = ["LLMClient", "OpenAICompatibleClient"]
