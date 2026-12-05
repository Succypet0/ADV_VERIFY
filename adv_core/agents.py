"""Async LLM client abstractions with multi-provider routing and budget guards."""

import os
from dataclasses import dataclass
from typing import Dict, Optional, Protocol, Tuple

from openai import AsyncOpenAI


PROVIDER_CONFIGS: Dict[str, Tuple[Optional[str], str]] = {
    "aimlapi": ("https://api.aimlapi.com/v1", "AIML_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "nvidia": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "openai": (None, "OPENAI_API_KEY"),
    "local_vllm": ("http://localhost:8000/v1", "VLLM_API_KEY"),
}


@dataclass
class LLMResponse:
    """Normalized response from an LLM provider."""

    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMClient(Protocol):
    """Protocol for async LLM clients (real APIs or test mocks)."""

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> LLMResponse: ...


class OpenAICompatibleClient:
    """Async client supporting AI/ML API, OpenRouter, NVIDIA NIM, OpenAI, and vLLM."""

    def __init__(
        self,
        model: str,
        provider: str = "aimlapi",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        if provider not in PROVIDER_CONFIGS and base_url is None:
            raise ValueError(f"Unknown provider '{provider}' and no base_url provided.")

        default_url, env_var = PROVIDER_CONFIGS.get(provider, (None, "OPENAI_API_KEY"))
        resolved_url = base_url or (
            os.getenv("VLLM_BASE_URL", default_url) if provider == "local_vllm" else default_url
        )
        resolved_key = api_key or os.getenv(env_var) or ("EMPTY" if provider == "local_vllm" else "")
        if not resolved_key:
            raise ValueError(f"Missing API key for provider '{provider}' (env var: {env_var}).")

        self.model = model
        self.provider = provider
        self._client = AsyncOpenAI(api_key=resolved_key, base_url=resolved_url)

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        resp = await self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice = resp.choices[0].message
        content = choice.content or getattr(choice, "reasoning_content", "") or ""
        usage = resp.usage
        return LLMResponse(
            content=content,
            model=self.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )
