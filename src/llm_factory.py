"""Multi-provider LangChain LLM factory with model-specific token ingestion profiles."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI


@dataclass(frozen=True)
class ProviderSpec:
    """Configuration metadata for a supported LLM provider."""

    key: str
    display_name: str
    api_key_env: str
    model_env: str
    default_model: str
    clean_default_model: str
    model_options: tuple[dict[str, str], ...]


DEFAULT_GEMINI_CLEAN_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_THINKING_LEVEL = "MEDIUM"

# Static ingestion dictionary: context window + ideal per-chunk ingestion size & ~10% overlap
# (~4 characters per token) to prevent lost-in-the-middle degradation and free-tier TPM spikes.
MODEL_INGESTION_PROFILES: dict[str, dict[str, int]] = {
    "gemini-3.5-flash-lite": {
        "context_window_tokens": 1_048_576,
        "ideal_chunk_tokens": 4_000,
        "ideal_chunk_chars": 16_000,
        "overlap_chars": 1_600,
    },
    "gemini-3.8-flash": {
        "context_window_tokens": 1_048_576,
        "ideal_chunk_tokens": 4_000,
        "ideal_chunk_chars": 16_000,
        "overlap_chars": 1_600,
    },
    "gemini-4-hydrogen": {
        "context_window_tokens": 1_048_576,
        "ideal_chunk_tokens": 6_000,
        "ideal_chunk_chars": 24_000,
        "overlap_chars": 2_400,
    },
    "gemini-4-argon": {
        "context_window_tokens": 1_048_576,
        "ideal_chunk_tokens": 6_000,
        "ideal_chunk_chars": 24_000,
        "overlap_chars": 2_400,
    },
    "gpt-4o-mini": {
        "context_window_tokens": 128_000,
        "ideal_chunk_tokens": 3_000,
        "ideal_chunk_chars": 12_000,
        "overlap_chars": 1_200,
    },
    "gpt-4o": {
        "context_window_tokens": 128_000,
        "ideal_chunk_tokens": 3_500,
        "ideal_chunk_chars": 14_000,
        "overlap_chars": 1_400,
    },
    "o3-mini": {
        "context_window_tokens": 200_000,
        "ideal_chunk_tokens": 4_000,
        "ideal_chunk_chars": 16_000,
        "overlap_chars": 1_600,
    },
    "claude-3-5-haiku-latest": {
        "context_window_tokens": 200_000,
        "ideal_chunk_tokens": 3_500,
        "ideal_chunk_chars": 14_000,
        "overlap_chars": 1_400,
    },
    "claude-3-5-sonnet-latest": {
        "context_window_tokens": 200_000,
        "ideal_chunk_tokens": 4_000,
        "ideal_chunk_chars": 16_000,
        "overlap_chars": 1_600,
    },
    "claude-3-7-sonnet-latest": {
        "context_window_tokens": 200_000,
        "ideal_chunk_tokens": 4_000,
        "ideal_chunk_chars": 16_000,
        "overlap_chars": 1_600,
    },
}

DEFAULT_INGESTION_PROFILE: dict[str, int] = {
    "context_window_tokens": 128_000,
    "ideal_chunk_tokens": 3_000,
    "ideal_chunk_chars": 12_000,
    "overlap_chars": 1_200,
}

PROVIDER_SPECS: dict[str, ProviderSpec] = {
    "gemini": ProviderSpec(
        key="gemini",
        display_name="Google Gemini (Default)",
        api_key_env="GOOGLE_API_KEY",
        model_env="GEMINI_MODEL",
        default_model=DEFAULT_GEMINI_CLEAN_MODEL,
        clean_default_model=DEFAULT_GEMINI_CLEAN_MODEL,
        model_options=(
            {
                "value": "gemini-3.5-flash-lite|",
                "label": "Gemini 3.5 Flash-Lite — Lowest Cost / Free (Default)",
                "model": "gemini-3.5-flash-lite",
                "thinking_level": "",
            },
            {
                "value": "gemini-3.8-flash|",
                "label": "Gemini 3.8 Flash",
                "model": "gemini-3.8-flash",
                "thinking_level": "",
            },
            {
                "value": "gemini-4-hydrogen|LOW",
                "label": "Gemini 4 Hydrogen — Low Thinking",
                "model": "gemini-4-hydrogen",
                "thinking_level": "LOW",
            },
            {
                "value": "gemini-4-hydrogen|MEDIUM",
                "label": "Gemini 4 Hydrogen — Medium Thinking",
                "model": "gemini-4-hydrogen",
                "thinking_level": "MEDIUM",
            },
            {
                "value": "gemini-4-hydrogen|HIGH",
                "label": "Gemini 4 Hydrogen — High Thinking",
                "model": "gemini-4-hydrogen",
                "thinking_level": "HIGH",
            },
            {
                "value": "gemini-4-argon|",
                "label": "Gemini 4 Argon",
                "model": "gemini-4-argon",
                "thinking_level": "",
            },
        ),
    ),
    "openai": ProviderSpec(
        key="openai",
        display_name="OpenAI",
        api_key_env="OPENAI_API_KEY",
        model_env="OPENAI_MODEL",
        default_model="gpt-4o-mini",
        clean_default_model="gpt-4o-mini",
        model_options=(
            {"value": "gpt-4o-mini|", "label": "GPT-4o mini — Lowest Cost (Default)", "model": "gpt-4o-mini", "thinking_level": ""},
            {"value": "gpt-4o|", "label": "GPT-4o", "model": "gpt-4o", "thinking_level": ""},
            {"value": "o3-mini|", "label": "o3-mini", "model": "o3-mini", "thinking_level": ""},
        ),
    ),
    "claude": ProviderSpec(
        key="claude",
        display_name="Anthropic Claude",
        api_key_env="ANTHROPIC_API_KEY",
        model_env="ANTHROPIC_MODEL",
        default_model="claude-3-5-haiku-latest",
        clean_default_model="claude-3-5-haiku-latest",
        model_options=(
            {
                "value": "claude-3-5-haiku-latest|",
                "label": "Claude 3.5 Haiku — Lowest Cost (Default)",
                "model": "claude-3-5-haiku-latest",
                "thinking_level": "",
            },
            {
                "value": "claude-3-5-sonnet-latest|",
                "label": "Claude 3.5 Sonnet",
                "model": "claude-3-5-sonnet-latest",
                "thinking_level": "",
            },
            {
                "value": "claude-3-7-sonnet-latest|",
                "label": "Claude 3.7 Sonnet",
                "model": "claude-3-7-sonnet-latest",
                "thinking_level": "",
            },
        ),
    ),
}


def _is_configured_secret(value: str | None) -> bool:
    """Return True if an API key env var is present and not a placeholder."""
    if not value:
        return False
    stripped = value.strip()
    return bool(stripped) and not stripped.startswith("your_")


def get_ingestion_profile(model_name: str | None) -> dict[str, int]:
    """Return the static token/char ingestion and overlap profile for a model."""
    key = (model_name or "").strip().lower()
    return dict(MODEL_INGESTION_PROFILES.get(key, DEFAULT_INGESTION_PROFILE))


def resolve_clean_target(provider: str | None = None) -> tuple[str, str]:
    """Return ``(provider, model_name)`` for the lowest-tier cleaning/auxiliary model."""
    selected = (provider or os.getenv("DEFAULT_LLM_PROVIDER") or "gemini").strip().lower()
    clean_gemini = (os.getenv("GEMINI_CLEAN_MODEL") or DEFAULT_GEMINI_CLEAN_MODEL).strip()

    if selected == "gemini" or _is_configured_secret(os.getenv("GOOGLE_API_KEY")):
        return "gemini", clean_gemini

    spec = PROVIDER_SPECS.get(selected)
    if spec is None:
        supported = ", ".join(PROVIDER_SPECS)
        raise ValueError(f"Unsupported LLM provider {selected!r}. Choose from: {supported}.")
    return selected, spec.clean_default_model


def get_available_providers() -> list[dict[str, Any]]:
    """Return provider metadata, model choices, and API key configuration status."""
    default_provider = (os.getenv("DEFAULT_LLM_PROVIDER") or "gemini").strip().lower()
    providers: list[dict[str, Any]] = []
    for spec in PROVIDER_SPECS.values():
        providers.append(
            {
                "key": spec.key,
                "display_name": spec.display_name,
                "model": os.getenv(spec.model_env) or spec.default_model,
                "configured": _is_configured_secret(os.getenv(spec.api_key_env)),
                "is_default": spec.key == default_provider,
                "model_options": list(spec.model_options),
            }
        )
    return providers


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0.2,
    thinking_level: str | None = None,
):
    """Instantiate a LangChain chat model for ``gemini`` (default), ``openai``, or ``claude``."""
    selected = (provider or os.getenv("DEFAULT_LLM_PROVIDER") or "gemini").strip().lower()
    spec = PROVIDER_SPECS.get(selected)
    if spec is None:
        supported = ", ".join(PROVIDER_SPECS)
        raise ValueError(f"Unsupported LLM provider {selected!r}. Choose from: {supported}.")

    api_key = os.getenv(spec.api_key_env)
    if not _is_configured_secret(api_key):
        raise ValueError(
            f"Missing API key for {spec.display_name}. "
            f"Set {spec.api_key_env} in your .env file."
        )

    chosen_model = (model or os.getenv(spec.model_env) or spec.default_model).strip()

    if selected == "gemini":
        kwargs: dict[str, Any] = {
            "model": chosen_model,
            "google_api_key": api_key,
            "temperature": temperature,
        }
        resolved_thinking = (
            thinking_level
            if thinking_level is not None
            else (
                os.getenv("GEMINI_THINKING_LEVEL", DEFAULT_GEMINI_THINKING_LEVEL)
                if "hydrogen" in chosen_model or chosen_model.startswith("gemini-4")
                else ""
            )
        ).strip().upper()
        if resolved_thinking:
            kwargs["thinking_config"] = {"thinking_level": resolved_thinking}
        return ChatGoogleGenerativeAI(**kwargs)

    if selected == "openai":
        return ChatOpenAI(
            model=chosen_model,
            api_key=api_key,
            temperature=temperature,
        )
    return ChatAnthropic(
        model=chosen_model,
        api_key=api_key,
        temperature=temperature,
    )


def get_clean_llm(
    provider: str | None = None,
    temperature: float = 0.1,
):
    """Instantiate the lowest-tier model (Gemini 3.5 Flash-Lite by default) for non-planning/non-code tasks."""
    target_provider, target_model = resolve_clean_target(provider)
    return get_llm(
        provider=target_provider,
        model=target_model,
        temperature=temperature,
        thinking_level="",
    )
