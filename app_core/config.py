"""Configuration loading with .env, environment, and Streamlit secrets fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

SUPPORTED_PROVIDERS: tuple[str, ...] = ("gemini", "openai", "ollama")
DEFAULT_CHAT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4o-mini",
    "ollama": "llama3.2",
}
DEFAULT_EMBED_MODELS: dict[str, str] = {
    "gemini": "gemini-embedding-001",
    "openai": "text-embedding-3-small",
    "ollama": "nomic-embed-text",
}
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"

_PLACEHOLDER_KEYS: set[str] = {
    "your_gemini_api_key_here",
    "your_openai_api_key_here",
    "your-api-key-here",
    "changeme",
}


class ConfigError(ValueError):
    """Raised when configuration or secret settings are invalid."""


def mask_secret(value: str | None) -> str:
    """Return a masked representation of an API key."""
    if not value or not value.strip():
        return "<not set>"
    cleaned = value.strip()
    if len(cleaned) <= 4:
        return "****"
    return f"****{cleaned[-4:]}"


def _has_streamlit_secrets_file() -> bool:
    candidates = (
        Path(".streamlit/secrets.toml"),
        Path.home() / ".streamlit" / "secrets.toml",
    )
    return any(p.is_file() for p in candidates)


def _read_setting(name: str, default: str | None = None) -> str | None:
    """Read setting from OS environment first, then Streamlit st.secrets if a secrets file exists."""
    env_val = os.getenv(name)
    if env_val is not None and env_val.strip() != "":
        return env_val.strip()
    if _has_streamlit_secrets_file():
        try:
            import streamlit as st

            if name in st.secrets:
                sec_val = str(st.secrets[name]).strip()
                if sec_val:
                    return sec_val
        except Exception:  # noqa: BLE001 - safe outside Streamlit runtime
            pass
    return default


def _parse_int(raw: str, name: str, min_val: int, max_val: int) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}.") from exc
    if not (min_val <= val <= max_val):
        raise ConfigError(f"{name} must be between {min_val} and {max_val}, got {val}.")
    return val


def _parse_float(raw: str, name: str, min_val: float, max_val: float) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}.") from exc
    if not (min_val <= val <= max_val):
        raise ConfigError(f"{name} must be between {min_val} and {max_val}, got {val}.")
    return val


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime configuration for CampusAssist AI."""

    provider: str
    model: str
    embed_model: str
    api_key: str | None
    base_url: str | None
    chunk_size: int = 500
    chunk_overlap: int = 80
    top_k: int = 4
    max_distance: float = 1.15
    temperature: float = 0.2
    max_tokens: int = 768
    timeout_seconds: float = 30.0
    max_retries: int = 2
    cost_input_per_1m_usd: float = 0.075
    cost_output_per_1m_usd: float = 0.30
    cost_embed_per_1m_usd: float = 0.02

    def require_api_key(self) -> str:
        """Ensure an API key is available when required by the configured provider."""
        if self.provider == "ollama":
            return (self.api_key or "ollama").strip()
        if not self.api_key or not self.api_key.strip():
            env_name = "GEMINI_API_KEY" if self.provider == "gemini" else "OPENAI_API_KEY"
            raise ConfigError(
                f"Missing API key for provider '{self.provider}'. "
                f"Set {env_name} in .env or Streamlit Secrets."
            )
        cleaned = self.api_key.strip()
        if cleaned.lower() in _PLACEHOLDER_KEYS:
            env_name = "GEMINI_API_KEY" if self.provider == "gemini" else "OPENAI_API_KEY"
            raise ConfigError(
                f"{env_name} still contains a placeholder value. "
                "Replace it with a real API key."
            )
        return cleaned


def load_config(
    *,
    env_file: Path | str | None = None,
    provider_override: str | None = None,
    model_override: str | None = None,
    top_k_override: int | None = None,
) -> AppConfig:
    """Load configuration from .env, environment variables, and Streamlit Secrets."""
    if env_file is not None:
        load_dotenv(dotenv_path=Path(env_file), override=False)
    else:
        load_dotenv(override=False)

    raw_provider = (provider_override or _read_setting("LLM_PROVIDER", "gemini") or "gemini").lower()
    if raw_provider not in SUPPORTED_PROVIDERS:
        raise ConfigError(
            f"Unsupported LLM_PROVIDER '{raw_provider}'. "
            f"Choose one of: {', '.join(SUPPORTED_PROVIDERS)}."
        )

    if raw_provider == "gemini":
        api_key = _read_setting("GEMINI_API_KEY")
        env_model = _read_setting("GEMINI_MODEL")
        env_embed = _read_setting("GEMINI_EMBED_MODEL")
        base_url = None
    elif raw_provider == "ollama":
        api_key = _read_setting("OLLAMA_API_KEY", "ollama")
        env_model = _read_setting("OLLAMA_MODEL")
        env_embed = _read_setting("OLLAMA_EMBED_MODEL")
        base_url = _read_setting("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
    else:
        api_key = _read_setting("OPENAI_API_KEY")
        env_model = _read_setting("OPENAI_MODEL")
        env_embed = _read_setting("OPENAI_EMBED_MODEL")
        base_url = _read_setting("OPENAI_BASE_URL")

    model = (model_override or env_model or DEFAULT_CHAT_MODELS[raw_provider]).strip()
    embed_model = (env_embed or DEFAULT_EMBED_MODELS[raw_provider]).strip()
    if not model or not embed_model:
        raise ConfigError("Chat and embedding model names cannot be empty.")

    chunk_size = _parse_int(_read_setting("RAG_CHUNK_SIZE", "500") or "500", "RAG_CHUNK_SIZE", 150, 4000)
    chunk_overlap = _parse_int(_read_setting("RAG_CHUNK_OVERLAP", "80") or "80", "RAG_CHUNK_OVERLAP", 0, 1000)
    if chunk_overlap >= chunk_size:
        raise ConfigError("RAG_CHUNK_OVERLAP must be strictly smaller than RAG_CHUNK_SIZE.")

    top_k = (
        _parse_int(str(top_k_override), "top_k", 1, 20)
        if top_k_override is not None
        else _parse_int(_read_setting("RAG_TOP_K", "4") or "4", "RAG_TOP_K", 1, 20)
    )
    max_distance = _parse_float(_read_setting("RAG_MAX_DISTANCE", "1.15") or "1.15", "RAG_MAX_DISTANCE", 0.1, 2.0)
    temperature = _parse_float(_read_setting("LLM_TEMPERATURE", "0.2") or "0.2", "LLM_TEMPERATURE", 0.0, 2.0)
    max_tokens = _parse_int(_read_setting("LLM_MAX_TOKENS", "768") or "768", "LLM_MAX_TOKENS", 64, 32768)
    timeout_seconds = _parse_float(_read_setting("LLM_TIMEOUT_SECONDS", "30") or "30", "LLM_TIMEOUT_SECONDS", 1.0, 300.0)
    max_retries = _parse_int(_read_setting("LLM_MAX_RETRIES", "2") or "2", "LLM_MAX_RETRIES", 0, 5)

    cost_in = _parse_float(_read_setting("COST_INPUT_PER_1M_USD", "0.075") or "0.075", "COST_INPUT_PER_1M_USD", 0.0, 100.0)
    cost_out = _parse_float(_read_setting("COST_OUTPUT_PER_1M_USD", "0.30") or "0.30", "COST_OUTPUT_PER_1M_USD", 0.0, 200.0)
    cost_emb = _parse_float(_read_setting("COST_EMBED_PER_1M_USD", "0.02") or "0.02", "COST_EMBED_PER_1M_USD", 0.0, 50.0)

    return AppConfig(
        provider=raw_provider,
        model=model,
        embed_model=embed_model,
        api_key=api_key,
        base_url=base_url,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
        max_distance=max_distance,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        cost_input_per_1m_usd=cost_in,
        cost_output_per_1m_usd=cost_out,
        cost_embed_per_1m_usd=cost_emb,
    )
