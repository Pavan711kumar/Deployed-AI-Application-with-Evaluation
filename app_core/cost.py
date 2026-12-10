"""Per-query token cost calculation and telemetry logging."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from app_core.config import AppConfig

COST_LOG_COLUMNS: tuple[str, ...] = (
    "timestamp_utc",
    "provider",
    "model",
    "question_preview",
    "refused",
    "latency_ms",
    "embed_tokens",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "estimated_cost_usd",
)


@dataclass(frozen=True)
class QueryCostBreakdown:
    """Detailed token and USD cost breakdown for one RAG query."""

    embed_tokens: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    embed_cost_usd: float
    input_cost_usd: float
    output_cost_usd: float
    total_cost_usd: float


def estimate_token_count(text: str) -> int:
    """Approximate token count (~4 chars/token) when an embedding API omits usage metadata."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


def calculate_query_cost(
    *,
    input_tokens: int,
    output_tokens: int,
    embed_tokens: int,
    config: AppConfig,
) -> QueryCostBreakdown:
    """Compute estimated USD cost for a single query using configured per-1M rates."""
    in_tok = max(0, input_tokens)
    out_tok = max(0, output_tokens)
    emb_tok = max(0, embed_tokens)

    in_cost = (in_tok / 1_000_000.0) * config.cost_input_per_1m_usd
    out_cost = (out_tok / 1_000_000.0) * config.cost_output_per_1m_usd
    emb_cost = (emb_tok / 1_000_000.0) * config.cost_embed_per_1m_usd
    total_cost = in_cost + out_cost + emb_cost

    return QueryCostBreakdown(
        embed_tokens=emb_tok,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=in_tok + out_tok + emb_tok,
        embed_cost_usd=round(emb_cost, 8),
        input_cost_usd=round(in_cost, 8),
        output_cost_usd=round(out_cost, 8),
        total_cost_usd=round(total_cost, 8),
    )


def append_query_cost_log(
    *,
    question: str,
    refused: bool,
    latency_ms: float,
    cost: QueryCostBreakdown,
    config: AppConfig,
    log_path: Path | str = Path("results/query_cost_log.csv"),
) -> Path:
    """Append a single live query's cost and latency record to CSV."""
    target = Path(log_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    write_header = not target.is_file() or target.stat().st_size == 0

    preview = question.replace("\n", " ").strip()[:120]
    with target.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COST_LOG_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "provider": config.provider,
                "model": config.model,
                "question_preview": preview,
                "refused": refused,
                "latency_ms": round(latency_ms, 2),
                "embed_tokens": cost.embed_tokens,
                "input_tokens": cost.input_tokens,
                "output_tokens": cost.output_tokens,
                "total_tokens": cost.total_tokens,
                "estimated_cost_usd": f"{cost.total_cost_usd:.8f}",
            }
        )
    return target
