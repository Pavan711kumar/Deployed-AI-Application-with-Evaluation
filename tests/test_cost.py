"""Unit tests for app_core.cost."""

from __future__ import annotations

import csv
from pathlib import Path

from app_core.config import AppConfig
from app_core.cost import append_query_cost_log, calculate_query_cost, estimate_token_count


def test_calculate_query_cost_and_csv_log(tmp_path: Path) -> None:
    cfg = AppConfig(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        api_key="k",
        base_url=None,
        cost_input_per_1m_usd=0.10,
        cost_output_per_1m_usd=0.40,
        cost_embed_per_1m_usd=0.02,
    )
    emb_tok = estimate_token_count("What is the hostel curfew?")
    assert emb_tok > 0
    cost = calculate_query_cost(
        input_tokens=1000,
        output_tokens=500,
        embed_tokens=100,
        config=cfg,
    )
    assert cost.total_tokens == 1600
    assert cost.total_cost_usd > 0.0

    log_csv = append_query_cost_log(
        question="What is the hostel curfew?",
        refused=False,
        latency_ms=120.5,
        cost=cost,
        config=cfg,
        log_path=tmp_path / "query_cost_log.csv",
    )
    assert log_csv.is_file()
    with log_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["total_tokens"] == "1600"
