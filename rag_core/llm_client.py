"""
LLM provider layer for the Enterprise Knowledge Agent.

Supported providers:
    - gemini
    - openai
    - anthropic
    - none

Gemini is used as the primary provider for the local academic demo.
"""

from __future__ import annotations

import logging
import socket
import time
from dataclasses import dataclass

from django.conf import settings


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Networking workaround
# ---------------------------------------------------------------------
# This machine has working IPv4 connectivity but broken IPv6 connectivity.
# Python's HTTP stack can otherwise spend a long time attempting IPv6
# connections before falling back to IPv4.
_original_getaddrinfo = socket.getaddrinfo


def _ipv4_only_getaddrinfo(
    host,
    port,
    family=0,
    type=0,
    proto=0,
    flags=0,
):
    return _original_getaddrinfo(
        host,
        port,
        socket.AF_INET,
        type,
        proto,
        flags,
    )


socket.getaddrinfo = _ipv4_only_getaddrinfo


# ---------------------------------------------------------------------
# Custom provider error
# ---------------------------------------------------------------------

class LLMUnavailableError(RuntimeError):
    """Raised when the configured LLM is temporarily unavailable."""

    pass


# ---------------------------------------------------------------------
# Response object
# ---------------------------------------------------------------------

@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str


# ---------------------------------------------------------------------
# No-op provider
# ---------------------------------------------------------------------

class NoOpProvider:
    name = "none"
    model = "none"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
    ) -> str:
        return (
            "[LLM not configured] Set GEMINI_API_KEY, ANTHROPIC_API_KEY, "
            "or OPENAI_API_KEY (and LLM_PROVIDER) in your .env to enable "
            "grounded generation. Retrieval, permission checks, and "
            "citations are still real - only the generation step is stubbed."
        )


# ---------------------------------------------------------------------
# Gemini provider
# ---------------------------------------------------------------------

class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str, model: str):
        from google import genai
        from google.genai import types

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(
                    attempts=1,
                )
            ),
        )

        self.model = model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
    ) -> str:

        from google.genai import types
        from google.genai.errors import ServerError

        # The Google SDK already has its own retry behavior.
        # These explicit retries handle a final temporary 503 gracefully.
        max_retries = 3
        retry_delays = [1, 2, 4]

        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        max_output_tokens=max_tokens,
                    ),
                )

                return (response.text or "").strip()

            except ServerError as exc:
                error_text = str(exc)

                is_503 = (
                    "503" in error_text
                    or "UNAVAILABLE" in error_text
                    or "high demand" in error_text.lower()
                )

                if not is_503:
                    raise

                if attempt == max_retries - 1:
                    logger.error(
                        "Gemini model %s remained unavailable after %d attempts.",
                        self.model,
                        max_retries,
                    )
                    raise LLMUnavailableError(
                        "The AI model is temporarily unavailable because "
                        "the provider is experiencing high demand. "
                        "Please try again in a moment."
                    ) from exc

                delay = retry_delays[attempt]

                logger.warning(
                    "Gemini temporarily unavailable (503). "
                    "Retry %d/%d in %d seconds.",
                    attempt + 1,
                    max_retries,
                    delay,
                )

                time.sleep(delay)

        raise LLMUnavailableError(
            "The AI model is temporarily unavailable. Please try again."
        )


# ---------------------------------------------------------------------
# Anthropic provider
# ---------------------------------------------------------------------

class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, model: str):
        import anthropic

        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
    ) -> str:

        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[
                {
                    "role": "user",
                    "content": user_prompt,
                }
            ],
        )

        parts = [
            block.text
            for block in response.content
            if getattr(block, "type", None) == "text"
        ]

        return "".join(parts).strip()


# ---------------------------------------------------------------------
# OpenAI provider
# ---------------------------------------------------------------------

class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str, model: str):
        import openai

        self.client = openai.OpenAI(api_key=api_key)
        self.model = model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
    ) -> str:

        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
        )

        return (
            response.choices[0].message.content or ""
        ).strip()


# ---------------------------------------------------------------------
# Provider singleton
# ---------------------------------------------------------------------

_client = None


def get_llm_client():
    global _client

    if _client is not None:
        return _client

    provider = getattr(settings, "LLM_PROVIDER", "none")

    if (
        provider == "gemini"
        and getattr(settings, "GEMINI_API_KEY", None)
    ):
        _client = GeminiProvider(
            settings.GEMINI_API_KEY,
            settings.GEMINI_MODEL,
        )

    elif (
        provider == "anthropic"
        and getattr(settings, "ANTHROPIC_API_KEY", None)
    ):
        _client = AnthropicProvider(
            settings.ANTHROPIC_API_KEY,
            settings.ANTHROPIC_MODEL,
        )

    elif (
        provider == "openai"
        and getattr(settings, "OPENAI_API_KEY", None)
    ):
        _client = OpenAIProvider(
            settings.OPENAI_API_KEY,
            settings.OPENAI_MODEL,
        )

    else:
        _client = NoOpProvider()

    return _client


def reset_llm_client_singleton():
    global _client
    _client = None