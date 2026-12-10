"""Unit tests for the 25-question evaluation and metrics module."""

from __future__ import annotations

from pathlib import Path

from app_core.config import AppConfig
from app_core.cost import calculate_query_cost
from app_core.evaluation import load_eval_questions, save_eval_25_reports, score_item, Eval25Summary
from app_core.rag import RAGQueryResult, RetrievedChunk


def test_eval_25_questions_json_has_25_entries() -> None:
    q_path = Path(__file__).resolve().parent.parent / "data" / "eval_25_questions.json"
    questions = load_eval_questions(q_path)
    assert len(questions) == 25
    assert sum(1 for q in questions if not q.answerable) == 3


def test_score_item_and_save_reports(tmp_path: Path) -> None:
    q_path = Path(__file__).resolve().parent.parent / "data" / "eval_25_questions.json"
    q1 = load_eval_questions(q_path)[0]
    cfg = AppConfig(provider="gemini", model="gemini-3.5-flash-lite", embed_model="gemini-embedding-001", api_key="k", base_url=None)
    cost = calculate_query_cost(input_tokens=100, output_tokens=30, embed_tokens=10, config=cfg)
    chunk = RetrievedChunk("c1", "01_admissions_and_fees.md", "sec.2", "60% JEE Main HIT-SAT", 0.1)
    res = RAGQueryResult(
        question=q1.question,
        answer="Requires 60% in Class 12 PCM and JEE Main or HIT-SAT [01_admissions_and_fees.md, sec.2].",
        citations=["[01_admissions_and_fees.md, sec.2]"],
        retrieved_chunks=[chunk],
        refused=False,
        latency_ms=110.0,
        cost=cost,
    )
    scored = score_item(q1, res)
    assert scored.verdict == "Correct"

    summary = Eval25Summary(
        total_questions=1,
        correct=1,
        partial=0,
        wrong=0,
        accuracy_pct=100.0,
        retrieval_hit_rate_pct=100.0,
        mean_latency_ms=110.0,
        p50_latency_ms=110.0,
        p95_latency_ms=110.0,
        mean_tokens_per_query=140.0,
        total_tokens=140,
        mean_cost_per_query_usd=cost.total_cost_usd,
        total_cost_usd=cost.total_cost_usd,
        projected_cost_per_1000_queries_usd=cost.total_cost_usd * 1000.0,
        results=[scored],
    )
    csv_p, json_p, md_p = save_eval_25_reports(summary, results_dir=tmp_path)
    assert csv_p.is_file()
    assert json_p.is_file()
    assert md_p.is_file()
