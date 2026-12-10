"""25-question evaluation suite measuring accuracy, latency percentiles, and cost per query."""

from __future__ import annotations

import csv
import json
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from app_core.rag import CampusRAGPipeline, RAGQueryResult


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    category: str
    question: str
    expected_answer: str
    expected_sources: tuple[str, ...]
    required_keywords: tuple[str, ...]
    answerable: bool


@dataclass(frozen=True)
class EvalItemResult:
    id: str
    category: str
    question: str
    answerable: bool
    verdict: str  # "Correct", "Partial", or "Wrong"
    keyword_hits: int
    keyword_total: int
    source_hit: bool
    citations: tuple[str, ...]
    retrieved_sources: tuple[str, ...]
    latency_ms: float
    embed_tokens: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    answer: str
    reason: str


@dataclass(frozen=True)
class Eval25Summary:
    total_questions: int
    correct: int
    partial: int
    wrong: int
    accuracy_pct: float
    retrieval_hit_rate_pct: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    mean_tokens_per_query: float
    total_tokens: int
    mean_cost_per_query_usd: float
    total_cost_usd: float
    projected_cost_per_1000_queries_usd: float
    results: list[EvalItemResult]


def load_eval_questions(path: Path | str) -> list[EvalQuestion]:
    q_path = Path(path)
    if not q_path.is_file():
        raise FileNotFoundError(f"Evaluation file not found: {q_path}")
    raw = json.loads(q_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Evaluation JSON must contain a non-empty list.")
    return [
        EvalQuestion(
            id=str(row["id"]),
            category=str(row["category"]),
            question=str(row["question"]),
            expected_answer=str(row["expected_answer"]),
            expected_sources=tuple(row.get("expected_sources", [])),
            required_keywords=tuple(row.get("required_keywords", [])),
            answerable=bool(row.get("answerable", True)),
        )
        for row in raw
    ]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def score_item(q: EvalQuestion, res: RAGQueryResult) -> EvalItemResult:
    retrieved_sources = tuple(dict.fromkeys(c.source for c in res.retrieved_chunks))
    cites = tuple(res.citations)

    if not q.answerable:
        verdict = "Correct" if res.refused else "Wrong"
        reason = (
            "Properly refused out-of-scope question."
            if res.refused
            else "Answered out-of-scope question instead of refusing."
        )
        return EvalItemResult(
            id=q.id,
            category=q.category,
            question=q.question,
            answerable=q.answerable,
            verdict=verdict,
            keyword_hits=0,
            keyword_total=0,
            source_hit=True,
            citations=cites,
            retrieved_sources=retrieved_sources,
            latency_ms=res.latency_ms,
            embed_tokens=res.cost.embed_tokens,
            input_tokens=res.cost.input_tokens,
            output_tokens=res.cost.output_tokens,
            total_tokens=res.cost.total_tokens,
            estimated_cost_usd=res.cost.total_cost_usd,
            answer=res.answer,
            reason=reason,
        )

    norm_ans = _norm(res.answer)
    hits = sum(1 for kw in q.required_keywords if _norm(kw) in norm_ans)
    total_kw = len(q.required_keywords)
    source_hit = all(src in retrieved_sources for src in q.expected_sources)
    has_cite = len(res.citations) > 0

    if res.refused:
        verdict = "Wrong"
        reason = "Refused an answerable question."
    elif hits == total_kw and source_hit and has_cite:
        verdict = "Correct"
        reason = "All required facts matched with expected source citation."
    elif hits > 0 or (source_hit and not res.refused):
        verdict = "Partial"
        issues: list[str] = []
        if hits < total_kw:
            issues.append(f"keywords {hits}/{total_kw}")
        if not source_hit:
            issues.append("missing expected source")
        if not has_cite:
            issues.append("missing inline citation")
        reason = "Partial match: " + ", ".join(issues)
    else:
        verdict = "Wrong"
        reason = "Missing expected facts and source grounding."

    return EvalItemResult(
        id=q.id,
        category=q.category,
        question=q.question,
        answerable=q.answerable,
        verdict=verdict,
        keyword_hits=hits,
        keyword_total=total_kw,
        source_hit=source_hit,
        citations=cites,
        retrieved_sources=retrieved_sources,
        latency_ms=res.latency_ms,
        embed_tokens=res.cost.embed_tokens,
        input_tokens=res.cost.input_tokens,
        output_tokens=res.cost.output_tokens,
        total_tokens=res.cost.total_tokens,
        estimated_cost_usd=res.cost.total_cost_usd,
        answer=res.answer,
        reason=reason,
    )


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 2)


def run_eval_25(
    pipeline: CampusRAGPipeline,
    questions: Sequence[EvalQuestion],
    *,
    pacing_seconds: float = 0.0,
) -> Eval25Summary:
    results: list[EvalItemResult] = []
    for idx, q in enumerate(questions):
        if idx > 0 and pacing_seconds > 0:
            time.sleep(pacing_seconds)
        res = pipeline.ask(q.question)
        results.append(score_item(q, res))

    n = len(results)
    correct = sum(1 for r in results if r.verdict == "Correct")
    partial = sum(1 for r in results if r.verdict == "Partial")
    wrong = sum(1 for r in results if r.verdict == "Wrong")
    answerable = [r for r in results if r.answerable]
    hit_rate = (
        round((sum(1 for r in answerable if r.source_hit) / len(answerable)) * 100.0, 2)
        if answerable
        else 100.0
    )

    latencies = sorted(r.latency_ms for r in results)
    total_tok = sum(r.total_tokens for r in results)
    total_cost = sum(r.estimated_cost_usd for r in results)
    mean_cost = total_cost / n if n else 0.0

    return Eval25Summary(
        total_questions=n,
        correct=correct,
        partial=partial,
        wrong=wrong,
        accuracy_pct=round((correct / n) * 100.0, 2) if n else 0.0,
        retrieval_hit_rate_pct=hit_rate,
        mean_latency_ms=round(statistics.mean(latencies), 2) if latencies else 0.0,
        p50_latency_ms=round(statistics.median(latencies), 2) if latencies else 0.0,
        p95_latency_ms=_percentile(latencies, 95.0),
        mean_tokens_per_query=round(total_tok / n, 1) if n else 0.0,
        total_tokens=total_tok,
        mean_cost_per_query_usd=round(mean_cost, 8),
        total_cost_usd=round(total_cost, 8),
        projected_cost_per_1000_queries_usd=round(mean_cost * 1000.0, 4),
        results=results,
    )


def save_eval_25_reports(
    summary: Eval25Summary,
    results_dir: Path | str = Path("results"),
) -> tuple[Path, Path, Path]:
    res_dir = Path(results_dir).resolve()
    res_dir.mkdir(parents=True, exist_ok=True)
    csv_path = (res_dir / "eval_25_results.csv").resolve()
    json_path = (res_dir / "eval_25_summary.json").resolve()
    md_path = (res_dir / "eval_25_report.md").resolve()

    cols = (
        "id",
        "category",
        "question",
        "answerable",
        "verdict",
        "keyword_hits",
        "keyword_total",
        "source_hit",
        "citations",
        "latency_ms",
        "embed_tokens",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "estimated_cost_usd",
        "answer",
        "reason",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for r in summary.results:
            writer.writerow(
                {
                    "id": r.id,
                    "category": r.category,
                    "question": r.question,
                    "answerable": r.answerable,
                    "verdict": r.verdict,
                    "keyword_hits": r.keyword_hits,
                    "keyword_total": r.keyword_total,
                    "source_hit": r.source_hit,
                    "citations": "; ".join(r.citations),
                    "latency_ms": r.latency_ms,
                    "embed_tokens": r.embed_tokens,
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "total_tokens": r.total_tokens,
                    "estimated_cost_usd": f"{r.estimated_cost_usd:.8f}",
                    "answer": r.answer,
                    "reason": r.reason,
                }
            )

    summary_payload = {
        "total_questions": summary.total_questions,
        "correct": summary.correct,
        "partial": summary.partial,
        "wrong": summary.wrong,
        "accuracy_pct": summary.accuracy_pct,
        "retrieval_hit_rate_pct": summary.retrieval_hit_rate_pct,
        "mean_latency_ms": summary.mean_latency_ms,
        "p50_latency_ms": summary.p50_latency_ms,
        "p95_latency_ms": summary.p95_latency_ms,
        "mean_tokens_per_query": summary.mean_tokens_per_query,
        "total_tokens": summary.total_tokens,
        "mean_cost_per_query_usd": summary.mean_cost_per_query_usd,
        "total_cost_usd": summary.total_cost_usd,
        "projected_cost_per_1000_queries_usd": summary.projected_cost_per_1000_queries_usd,
        "results": [asdict(r) for r in summary.results],
    }
    json_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# CampusAssist AI — 25-Question Evaluation & Cost Report",
        "",
        f"- **Questions Evaluated:** {summary.total_questions}",
        f"- **Accuracy:** {summary.correct}/{summary.total_questions} Correct ({summary.accuracy_pct}%) | {summary.partial} Partial | {summary.wrong} Wrong",
        f"- **Retrieval Hit Rate (Answerable):** {summary.retrieval_hit_rate_pct}%",
        f"- **Latency (Mean / P50 / P95):** {summary.mean_latency_ms:.1f} ms / {summary.p50_latency_ms:.1f} ms / {summary.p95_latency_ms:.1f} ms",
        f"- **Tokens (Mean / Total):** {summary.mean_tokens_per_query:.1f} / {summary.total_tokens}",
        f"- **Estimated Cost (Mean / Total / Per 1k Queries):** USD {summary.mean_cost_per_query_usd:.6f} / USD {summary.total_cost_usd:.6f} / USD {summary.projected_cost_per_1000_queries_usd:.4f}",
        "",
        "| ID | Category | Verdict | Keywords | Source Hit | Latency (ms) | Tokens | Est. Cost (USD) |",
        "| --- | --- | :---: | :---: | :---: | ---: | ---: | ---: |",
    ]
    for r in summary.results:
        kw = "Refusal" if not r.answerable else f"{r.keyword_hits}/{r.keyword_total}"
        lines.append(
            f"| {r.id} | {r.category} | **{r.verdict}** | {kw} | "
            f"{'PASS' if r.source_hit else 'FAIL'} | {r.latency_ms:.1f} | {r.total_tokens} | USD {r.estimated_cost_usd:.6f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, json_path, md_path
