"""Thin Groq API client wrapper with safe secret redaction, retries, and model discovery."""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass

from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq, RateLimitError

from src.config import Settings, get_settings

_KEY_PATTERN = re.compile(r"gsk_[A-Za-z0-9_\-]+")


def sanitize_error_message(message: str, api_key: str = "") -> str:
    """Scrub API keys and Groq token patterns from any error string before logging/returning."""
    cleaned = str(message)
    if api_key and api_key in cleaned:
        cleaned = cleaned.replace(api_key, "[REDACTED_API_KEY]")
    cleaned = _KEY_PATTERN.sub("[REDACTED_GROQ_KEY]", cleaned)
    return cleaned


@dataclass
class LLMResult:
    """Normalized LLM completion output with latency and token usage telemetry."""

    text: str
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


class GroqClientError(RuntimeError):
    """Raised when Groq cannot be called or returns an unrecoverable error (secret-redacted)."""


class GroqLLMClient:
    """Configurable wrapper around the official Groq Python SDK."""

    def __init__(
        self,
        settings: Settings | None = None,
        api_key: str | None = None,
        model: str | None = None,
        max_retries: int = 2,
    ) -> None:
        self.settings = settings or get_settings()
        self._api_key = (api_key if api_key is not None else self.settings.groq_api_key).strip()
        self.model = (model if model is not None else self.settings.groq_model).strip()
        self.max_retries = max_retries
        self._client: Groq | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key and self._api_key != "your_groq_api_key_here")

    def _get_client(self) -> Groq:
        if not self.is_configured:
            raise GroqClientError(
                "GROQ_API_KEY is not configured. Add a valid key to .env (see .env.example)."
            )
        if self._client is None:
            self._client = Groq(api_key=self._api_key, timeout=30.0)
        return self._client

    def list_available_models(self) -> list[str]:
        """Query the Groq API for currently active model IDs (never assumes stale model names)."""
        client = self._get_client()
        try:
            resp = client.models.list()
            return sorted(m.id for m in resp.data if getattr(m, "id", None))
        except Exception as exc:
            raise GroqClientError(
                f"Failed to list Groq models: {sanitize_error_message(str(exc), self._api_key)}"
            ) from None

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> LLMResult:
        """Send a chat completion request to Groq with retries and redacted error messages."""
        client = self._get_client()
        use_model = (model or self.model).strip()
        if not use_model:
            raise GroqClientError(
                "GROQ_MODEL is empty. Set GROQ_MODEL in .env to an active Groq model ID."
            )
        use_temp = self.settings.groq_temperature if temperature is None else float(temperature)
        use_max_tokens = self.settings.groq_max_tokens if max_tokens is None else int(max_tokens)

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = client.chat.completions.create(
                    model=use_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=use_temp,
                    max_tokens=use_max_tokens,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                content = (resp.choices[0].message.content or "").strip() if resp.choices else ""
                usage = getattr(resp, "usage", None)
                return LLMResult(
                    text=content,
                    model=getattr(resp, "model", use_model) or use_model,
                    latency_ms=round(elapsed_ms, 2),
                    prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                    completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                )
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
            except APIStatusError as exc:
                msg = sanitize_error_message(str(exc), self._api_key)
                raise GroqClientError(f"Groq API error (HTTP {exc.status_code}): {msg}") from None
            except Exception as exc:
                msg = sanitize_error_message(str(exc), self._api_key)
                raise GroqClientError(f"Groq request failed: {msg}") from None

        safe_msg = sanitize_error_message(str(last_err), self._api_key)
        raise GroqClientError(f"Groq request failed after retries: {safe_msg}") from None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect active Groq models (never prints API key).")
    parser.add_argument("--list-models", action="store_true", help="List available Groq model IDs.")
    args = parser.parse_args()
    client = GroqLLMClient()
    if args.list_models:
        if not client.is_configured:
            print("GROQ_API_KEY is not configured in .env.")
            raise SystemExit(1)
        for mid in client.list_available_models():
            print(mid)
