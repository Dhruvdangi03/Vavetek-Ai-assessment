"""LLM providers behind one tiny interface: `chat(messages, tools) -> LLMReply`.

The provider is chosen by one setting, LLM_PROVIDER (in .env), with no code change:
- openai : any OpenAI-compatible endpoint (OPENAI_BASE_URL, OPENAI_MODEL, OPENAI_API_KEY)
- ollama : a local Ollama model through its OpenAI-compatible /v1 API (OLLAMA_BASE_URL, OLLAMA_MODEL)
- stub   : an offline rule-based policy (see stub_llm.py), used by the tests
Messages and tools use the OpenAI chat-completions format.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol


class LLMError(RuntimeError):
    """The LLM call failed (network, auth, rate limit, bad response...).

    `retry_after_s` is how long the server asked us to wait (None = not said).
    """

    def __init__(self, message: str, retry_after_s: float | None = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s


class ConfigError(ValueError):
    """The LLM settings are missing or wrong."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str            # raw JSON text, exactly as the model produced it


@dataclass
class LLMReply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLM(Protocol):
    name: str

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply: ...


# ---------------------------------------------------------------- settings

@dataclass(frozen=True)
class LLMSettings:
    provider: str
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    defaulted: bool = False     # True when LLM_PROVIDER was not set and the stub was chosen


STUB_DEFAULT_NOTICE = ("note: LLM_PROVIDER is not set, so the offline stub LLM is used. "
                       "Copy .env.example to .env and set LLM_PROVIDER to use a real model.")


def settings_from_env(env: dict | None = None) -> LLMSettings:
    env = os.environ if env is None else env
    provider = env.get("LLM_PROVIDER", "").strip().lower()
    if not provider:
        return LLMSettings("stub", defaulted=True)
    if provider == "openai":
        return LLMSettings("openai",
                           env.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                           env.get("OPENAI_MODEL", ""),
                           env.get("OPENAI_API_KEY", ""))
    if provider == "ollama":
        base = env.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        return LLMSettings("ollama", f"{base}/v1", env.get("OLLAMA_MODEL", "qwen2.5:7b"), "ollama")
    return LLMSettings(provider)


def make_llm(settings: LLMSettings) -> LLM:
    if settings.provider == "stub":
        from .stub_llm import StubLLM
        return StubLLM()
    if settings.provider in ("openai", "ollama"):
        if not settings.model:
            raise ConfigError(f"no model configured for provider {settings.provider!r}")
        if not settings.api_key:
            raise ConfigError("OPENAI_API_KEY is empty (put it in .env, never in the code)")
        return OpenAICompatibleLLM(settings)
    raise ConfigError(f"unknown LLM_PROVIDER {settings.provider!r} (use openai, ollama or stub)")


# --------------------------------------------------------------- providers

class OpenAICompatibleLLM:
    """Chat completions with tool calling, for OpenAI-compatible servers (incl. Ollama)."""

    def __init__(self, settings: LLMSettings, timeout_s: float = 60):
        from openai import OpenAI          # imported here so the stub works without it
        self.name = f"{settings.provider}:{settings.model}"
        self.model = settings.model
        # max_retries=0: retries are done (and logged) by the agent, not hidden in the SDK
        self.client = OpenAI(base_url=settings.base_url, api_key=settings.api_key,
                             timeout=timeout_s, max_retries=0)

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, tools=tools,
                tool_choice="auto", temperature=0)
            message = response.choices[0].message
        except Exception as exc:          # any SDK/network error becomes one error type
            raise LLMError(f"{type(exc).__name__}: {exc}", retry_after(exc)) from exc
        calls = [ToolCall(c.id, c.function.name, c.function.arguments or "{}")
                 for c in (message.tool_calls or [])]
        return LLMReply(message.content or "", calls)


def retry_after(exc: Exception) -> float | None:
    """The server's Retry-After header in seconds, if the error carries one (e.g. HTTP 429)."""
    response = getattr(exc, "response", None)
    try:
        return float(response.headers["retry-after"])
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
