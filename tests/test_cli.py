"""CLI integration tests for Task 6."""

from __future__ import annotations

import io

from rich.console import Console

from main import main


def test_cli_config_check_masks_key(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaCampusKey1234WXYZ")
    buf = io.StringIO()
    code = main(["config-check"], console=Console(file=buf, force_terminal=False, width=100))
    assert code == 0
    out = buf.getvalue()
    assert "****WXYZ" in out
    assert "AIzaCampusKey1234WXYZ" not in out
    assert "0.075" in out
