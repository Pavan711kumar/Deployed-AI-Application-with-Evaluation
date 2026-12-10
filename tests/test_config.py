"""Unit tests for app_core.config."""

from __future__ import annotations

from app_core.config import load_config, mask_secret


def test_mask_secret() -> None:
    assert mask_secret(None) == "<not set>"
    assert mask_secret("AIzaSecretKey1234ABCD") == "****ABCD"


def test_load_config_defaults_and_cost_rates(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    empty = tmp_path / ".env"
    empty.write_text("", encoding="utf-8")
    cfg = load_config(env_file=empty)
    assert cfg.provider == "gemini"
    assert cfg.model == "gemini-3.5-flash-lite"
    assert cfg.embed_model == "gemini-embedding-001"
    assert cfg.cost_input_per_1m_usd == 0.075
