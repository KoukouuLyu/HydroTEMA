"""
LLM client abstract base class.

Defines the interface for LLM client implementations.
"""

from abc import ABC, abstractmethod
from typing import AsyncIterator, Dict, List, Optional


class LLMClient(ABC):
    """Abstract base class for LLM clients."""

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Generate a response from the LLM.

        Parameters
        ----------
        prompt : str
            The user prompt.
        system_prompt : Optional[str]
            System prompt to set the context.
        temperature : float
            Sampling temperature (0-1).
        max_tokens : Optional[int]
            Maximum tokens to generate.
        **kwargs
            Additional provider-specific parameters.

        Returns
        -------
        str
            The generated response.
        """
        pass

    @abstractmethod
    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """
        Generate a streaming response from the LLM.

        Parameters
        ----------
        prompt : str
            The user prompt.
        system_prompt : Optional[str]
            System prompt to set the context.
        temperature : float
            Sampling temperature (0-1).
        max_tokens : Optional[int]
            Maximum tokens to generate.
        **kwargs
            Additional provider-specific parameters.

        Returns
        -------
        AsyncIterator[str]
            Stream of response chunks.
        """
        pass

    @abstractmethod
    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Generate a response in chat mode.

        Parameters
        ----------
        messages : List[Dict[str, str]]
            List of message dictionaries with 'role' and 'content'.
            Roles: 'system', 'user', 'assistant'.
        temperature : float
            Sampling temperature (0-1).
        max_tokens : Optional[int]
            Maximum tokens to generate.
        **kwargs
            Additional provider-specific parameters.

        Returns
        -------
        str
            The generated response.
        """
        pass

    async def close(self) -> None:
        """
        Close the client and release resources.

        Optional to implement, useful for cleanup.
        """
        pass