"""
OpenAI-compatible LLM client implementation.
"""

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator, Dict, List, Optional

import httpx

from hydroautoscientist.config.settings import get_settings
from hydroautoscientist.model_clients.base import LLMClient
from hydroautoscientist.utils.llm_logger import log_llm_call


DEEPSEEK_V4_MODELS = {"deepseek-v4-flash", "deepseek-v4-pro"}
DEEPSEEK_V4_PROVIDERS = {"deepseek", "opencode_go"}


class OpenAICompatibleClient(LLMClient):
    """
    Supported via OpenAI-compatible endpoints. Provider/base URL/API key can be
    supplied directly or read from project settings.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
        provider: Optional[str] = None,
        session_id: Optional[str] = None,
        failover: Optional[Dict] = None,
    ):
        """
        Initialize OpenAI-compatible client.

        Parameters
        ----------
        api_key : Optional[str]
            Provider API key. If not provided, reads from project config or env var.
        base_url : Optional[str]
            Base URL for API. If not provided, reads from project config/env var.
        model : Optional[str]
            Model to use.
        timeout : float
            Request timeout in seconds.
        """
        settings = get_settings()
        provider_value = provider if provider not in (None, "") else settings.llm_provider
        if provider_value in (None, ""):
            raise ValueError("OpenAICompatibleClient requires an explicit provider or config llm.fallback.provider")
        self.provider = str(provider_value).strip().lower()
        self.api_key = api_key or settings.get_llm_api_key(self.provider)
        if self.api_key in (None, ""):
            raise ValueError(f"No API key configured for provider '{self.provider}'")
        self.base_url = base_url or settings.get_llm_base_url(self.provider)
        if self.base_url in (None, ""):
            raise ValueError(f"No base_url configured for provider '{self.provider}'")
        model_value = model if model not in (None, "") else settings.llm_model
        if model_value in (None, ""):
            raise ValueError("OpenAICompatibleClient requires an explicit model or config llm.fallback.model")
        self.model = str(model_value)
        self.timeout = float(timeout if timeout is not None else settings.llm_timeout)
        # OpenCode Go routes and caches requests by conversation. Keep the ID
        # stable across HTTP-client reconnections; a workflow can share it
        # across agents through HAS_LLM_SESSION_ID.
        self.session_id = session_id or os.environ.get("HAS_LLM_SESSION_ID") or uuid.uuid4().hex

        self._client: Optional[httpx.AsyncClient] = None
        self._usage_totals: Dict[str, int] = {}
        self._failover = dict(failover if failover is not None else
                              settings.get_project_config("llm", "failover", default={}) or {})
        self._failover_used = False

    @staticmethod
    def _quota_exhausted(response: httpx.Response) -> bool:
        """Separate exhausted credit from ordinary short-window throttling."""
        if response.status_code == 402:
            return True
        if response.status_code not in {400, 403, 429}:
            return False
        detail = response.text[:16384].lower().replace("_", " ").replace("-", " ")
        return any(marker in detail for marker in (
            "usage exceeded", "usage limit exceeded", "insufficient quota",
            "quota exceeded", "quota exhausted", "insufficient balance",
            "insufficient credits", "credits exhausted", "credit balance exhausted",
            "billing hard limit", "monthly limit exceeded", "weekly limit exceeded",
            "reached your weekly usage limit",
            "reached your 5 hour usage limit",
        ))

    def _record_transport_event(self, event: Dict) -> None:
        """Keep routing events separate from successful-call token accounting."""
        entry = {"at": datetime.now(timezone.utc).isoformat(), "session_id": self.session_id, **event}
        logging.getLogger(__name__).warning("LLM transport: %s", json.dumps(entry))
        journal = os.environ.get("HAS_LLM_EVENT_LOG")
        if journal:
            path = Path(journal).with_name("llm_failover.jsonl")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")

    async def _activate_failover(self, reason: str, status_code: int) -> None:
        settings = get_settings()
        target = str(self._failover.get("to_provider") or "").strip().lower()
        model = str(self._failover.get("model") or "").strip()
        key = settings.get_llm_api_key(target)
        url = settings.get_llm_base_url(target)
        if not target or target == self.provider or not model or not key or not url:
            raise RuntimeError("LLM failover target is missing a distinct provider, model, URL or credential")
        event = {"event": "provider_failover", "reason": reason, "http_status": status_code,
                 "from_provider": self.provider, "from_model": self.model,
                 "to_provider": target, "to_model": model}
        await self.close()
        self.provider, self.model, self.api_key, self.base_url = target, model, key, url
        self._failover_used = True
        self._record_transport_event(event)

    async def _post_completion(self, request_body: Dict) -> httpx.Response:
        """Retry throttling; switch once on quota exhaustion when explicitly enabled.

        Preserve the prompt and inference options. Only the configured model
        identifier and endpoint change; partial streaming responses are never replayed.
        """
        retries = 0
        policy = self._failover
        while True:
            body = {**request_body, "model": self.model}
            client = await self._get_client()
            response = await client.post("/chat/completions", json=body)
            eligible = (policy.get("enabled") is True and not self._failover_used
                        and self.provider == policy.get("from_provider"))
            if eligible and self._quota_exhausted(response):
                await self._activate_failover("quota_exhausted", response.status_code)
                continue
            if eligible and response.status_code == 429:
                maximum = max(0, int(policy.get("rate_limit_retries", 2)))
                if retries < maximum:
                    delay = max(0.0, float(policy.get("retry_delay_seconds", 10))) * (2 ** retries)
                    try:
                        delay = max(delay, float(response.headers.get("Retry-After", 0)))
                    except ValueError:
                        pass
                    delay = min(delay, max(0.0, float(policy.get("max_retry_delay_seconds", 60))))
                    retries += 1
                    self._record_transport_event({"event": "rate_limit_retry", "provider": self.provider,
                                                  "model": self.model, "retry": retries, "delay_seconds": delay})
                    await asyncio.sleep(delay)
                    continue
                await self._activate_failover("rate_limit_retries_exhausted", response.status_code)
                continue
            response.raise_for_status()
            return response

    def _apply_provider_request_options(self, request_body: Dict) -> None:
        if self.provider in DEEPSEEK_V4_PROVIDERS and self.model in DEEPSEEK_V4_MODELS:
            thinking_mode = str(
                os.environ.get("HAS_LLM_THINKING_MODE") or "enabled"
            ).strip().lower()
            if thinking_mode not in {"enabled", "disabled"}:
                raise ValueError(
                    "HAS_LLM_THINKING_MODE must be 'enabled' or 'disabled'"
                )
            request_body.setdefault("thinking", {"type": thinking_mode})
            if thinking_mode == "enabled":
                request_body.setdefault("reasoning_effort", "max")

    def _finalize_provider_request_options(self, request_body: Dict) -> None:
        thinking = request_body.get("thinking")
        if isinstance(thinking, dict) and thinking.get("type") == "disabled":
            request_body.pop("reasoning_effort", None)

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create async HTTP client."""
        if self._client is None:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            if self.provider == "opencode_go":
                headers["x-opencode-session"] = self.session_id
                headers["User-Agent"] = "HydroAutoScientist"
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers=headers,
                timeout=self.timeout,
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _record_usage(self, usage: object) -> None:
        if not isinstance(usage, dict):
            return
        for key, value in usage.items():
            if isinstance(value, bool):
                continue
            if isinstance(value, int):
                self._usage_totals[str(key)] = (
                    self._usage_totals.get(str(key), 0) + int(value)
                )
            elif isinstance(value, dict):
                for nested_key, nested_value in value.items():
                    if isinstance(nested_value, int) and not isinstance(nested_value, bool):
                        flat_key = f"{key}.{nested_key}"
                        self._usage_totals[flat_key] = (
                            self._usage_totals.get(flat_key, 0) + int(nested_value)
                        )

    def usage_totals(self) -> Dict[str, int]:
        """Return provider-reported token/cache counters accumulated by this client."""
        return dict(self._usage_totals)

    def _build_messages(
        self,
        prompt: str,
        system_prompt: Optional[str] = None
    ) -> List[Dict[str, str]]:
        """Build messages list for chat API."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Generate a response from an OpenAI-compatible provider.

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
            Additional parameters (top_p, frequency_penalty, etc.)

        Returns
        -------
        str
            The generated response.
        """
        messages = self._build_messages(prompt, system_prompt)

        request_body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if max_tokens:
            request_body["max_tokens"] = max_tokens

        self._apply_provider_request_options(request_body)

        # Add additional kwargs
        for key in [
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "stop",
            "thinking",
            "reasoning_effort",
            "response_format",
        ]:
            if key in kwargs:
                request_body[key] = kwargs[key]
        self._finalize_provider_request_options(request_body)

        try:
            response = await self._post_completion(request_body)
            data = response.json()
            choice = data["choices"][0]
            result = choice["message"]["content"]
        except httpx.TimeoutException as exc:
            raise RuntimeError(
                f"{self.provider} request timed out after {self.timeout:.0f}s "
                f"(model={self.model}, operation=generate)"
            ) from exc
        except Exception as exc:
            detail = str(exc).strip() or exc.__class__.__name__
            raise RuntimeError(
                f"{self.provider} request failed (model={self.model}, operation=generate): {detail}"
            ) from exc

        self._record_usage(data.get("usage"))
        # Log the LLM call
        log_llm_call(
            provider=self.provider,
            model=self.model,
            messages=messages,
            response=str(result or ""),
            metadata={
                "temperature": temperature,
                "max_tokens": max_tokens,
                "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage") or {},
                "response_model": data.get("model"),
                "thinking": request_body.get("thinking"),
                "response_format": request_body.get("response_format"),
            },
        )

        return result

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """
        Generate a streaming response from an OpenAI-compatible provider.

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
            Additional parameters.

        Returns
        -------
        AsyncIterator[str]
            Stream of response chunks.
        """
        messages = self._build_messages(prompt, system_prompt)

        request_body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens:
            request_body["max_tokens"] = max_tokens

        self._apply_provider_request_options(request_body)

        for key in [
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "stop",
            "thinking",
            "reasoning_effort",
            "response_format",
        ]:
            if key in kwargs:
                request_body[key] = kwargs[key]
        self._finalize_provider_request_options(request_body)

        try:
            response = await self._post_completion(request_body)
        except httpx.TimeoutException as exc:
            raise RuntimeError(
                f"{self.provider} request timed out after {self.timeout:.0f}s "
                f"(model={self.model}, operation=generate_stream)"
            ) from exc
        except Exception as exc:
            detail = str(exc).strip() or exc.__class__.__name__
            raise RuntimeError(
                f"{self.provider} request failed (model={self.model}, operation=generate_stream): {detail}"
            ) from exc

        # Process SSE stream
        async for line in response.aiter_lines():
            if line.startswith("data: "):
                data_str = line[6:]
                if data_str == "[DONE]":
                    break
                try:
                    import json
                    data = json.loads(data_str)
                    if "choices" in data and len(data["choices"]) > 0:
                        delta = data["choices"][0].get("delta", {})
                        if "content" in delta:
                            yield delta["content"]
                except json.JSONDecodeError:
                    continue

    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Generate a response in chat mode with full message history.

        Parameters
        ----------
        messages : List[Dict[str, str]]
            List of message dictionaries with 'role' and 'content'.
        temperature : float
            Sampling temperature (0-1).
        max_tokens : Optional[int]
            Maximum tokens to generate.
        **kwargs
            Additional parameters.

        Returns
        -------
        str
            The generated response.
        """
        request_body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if max_tokens:
            request_body["max_tokens"] = max_tokens

        self._apply_provider_request_options(request_body)

        for key in [
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "stop",
            "thinking",
            "reasoning_effort",
            "response_format",
        ]:
            if key in kwargs:
                request_body[key] = kwargs[key]
        self._finalize_provider_request_options(request_body)

        try:
            response = await self._post_completion(request_body)
            data = response.json()
            choice = data["choices"][0]
            result = choice["message"]["content"]
        except httpx.TimeoutException as exc:
            raise RuntimeError(
                f"{self.provider} request timed out after {self.timeout:.0f}s "
                f"(model={self.model}, operation=chat)"
            ) from exc
        except Exception as exc:
            detail = str(exc).strip() or exc.__class__.__name__
            raise RuntimeError(
                f"{self.provider} request failed (model={self.model}, operation=chat): {detail}"
            ) from exc

        self._record_usage(data.get("usage"))
        # Log the LLM call
        log_llm_call(
            provider=self.provider,
            model=self.model,
            messages=messages,
            response=str(result or ""),
            metadata={
                "temperature": temperature,
                "max_tokens": max_tokens,
                "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage") or {},
                "response_model": data.get("model"),
                "thinking": request_body.get("thinking"),
                "response_format": request_body.get("response_format"),
            },
        )

        return result

    async def count_tokens(self, text: str) -> int:
        """
        Estimate token count for text.

        This is a rough estimate. For accurate counting,
        use tiktoken or the model's tokenizer.

        Parameters
        ----------
        text : str
            Text to count tokens for.

        Returns
        -------
        int
            Estimated token count.
        """
        # Rough estimate: ~4 characters per token for English
        return len(text) // 4
