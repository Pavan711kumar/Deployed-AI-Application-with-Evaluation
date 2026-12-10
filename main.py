"""CLI entry point for CampusAssist AI ingestion, Q&A, and 25-question evaluation."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from app_core.config import ConfigError, SUPPORTED_PROVIDERS, load_config, mask_secret


def main(argv: list[str] | None = None, console: Console | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="campus-assist",
        description="CampusAssist AI — College FAQ RAG Assistant with 25-Question Evaluation & Cost Tracking.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cfg_cmd = sub.add_parser("config-check", help="Display active config and pricing rates.")
    cfg_cmd.add_argument("--provider", choices=SUPPORTED_PROVIDERS, default=None)
    cfg_cmd.add_argument("--model", default=None)

    ing_cmd = sub.add_parser("ingest", help="Index data/knowledge_base into ChromaDB.")
    ing_cmd.add_argument("--kb-dir", default="data/knowledge_base")
    ing_cmd.add_argument("--persist-dir", default="chroma_db")
    ing_cmd.add_argument("--reset", action="store_true")
    ing_cmd.add_argument("--provider", choices=SUPPORTED_PROVIDERS, default=None)

    ask_cmd = sub.add_parser("ask", help="Ask a single FAQ question with citations and cost.")
    ask_cmd.add_argument("question")
    ask_cmd.add_argument("--persist-dir", default="chroma_db")
    ask_cmd.add_argument("--kb-dir", default="data/knowledge_base")
    ask_cmd.add_argument("--top-k", type=int, default=None)
    ask_cmd.add_argument("--provider", choices=SUPPORTED_PROVIDERS, default=None)
    ask_cmd.add_argument("--model", default=None)

    ev_cmd = sub.add_parser("evaluate", help="Run the 25-question evaluation and export CSV/JSON/MD.")
    ev_cmd.add_argument("--kb-dir", default="data/knowledge_base")
    ev_cmd.add_argument("--questions", default="data/eval_25_questions.json")
    ev_cmd.add_argument("--persist-dir", default="chroma_db")
    ev_cmd.add_argument("--results-dir", default="results")
    ev_cmd.add_argument("--reset", action="store_true")
    ev_cmd.add_argument("--provider", choices=SUPPORTED_PROVIDERS, default=None)
    ev_cmd.add_argument("--model", default=None)
    ev_cmd.add_argument(
        "--pacing-seconds",
        type=float,
        default=4.5,
        help="Delay between live queries to respect free-tier RPM limits (default: 4.5s).",
    )
    ev_cmd.add_argument("--verbose", action="store_true")

    args = parser.parse_args(argv)
    out = console or Console()
    logging.basicConfig(
        level=logging.DEBUG if getattr(args, "verbose", False) else logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    try:
        if args.command == "config-check":
            cfg = load_config(provider_override=args.provider, model_override=args.model)
            table = Table(title="Active CampusAssist Configuration")
            table.add_column("Setting", style="bold cyan")
            table.add_column("Value")
            table.add_row("Provider", cfg.provider)
            table.add_row("Chat Model", cfg.model)
            table.add_row("Embed Model", cfg.embed_model)
            table.add_row("API Key", mask_secret(cfg.api_key))
            table.add_row("Chunk Size / Overlap", f"{cfg.chunk_size} / {cfg.chunk_overlap}")
            table.add_row("Input / Output / Embed ($/1M)", f"${cfg.cost_input_per_1m_usd} / ${cfg.cost_output_per_1m_usd} / ${cfg.cost_embed_per_1m_usd}")
            out.print(table)
            return 0

        from app_core.evaluation import load_eval_questions, run_eval_25, save_eval_25_reports
        from app_core.rag import CampusRAGPipeline, ChromaKnowledgeStore, RAGError

        if args.command == "ingest":
            cfg = load_config(provider_override=args.provider)
            store = ChromaKnowledgeStore(persist_dir=Path(args.persist_dir))
            pipe = CampusRAGPipeline(config=cfg, store=store)
            docs_n, chunks_n = pipe.ingest_directory(Path(args.kb_dir), reset=args.reset)
            out.print(f"[bold green]Indexed {docs_n} sections into {chunks_n} chunks.[/bold green]")
            return 0

        if args.command == "ask":
            cfg = load_config(provider_override=args.provider, model_override=args.model, top_k_override=args.top_k)
            store = ChromaKnowledgeStore(persist_dir=Path(args.persist_dir))
            pipe = CampusRAGPipeline(config=cfg, store=store)
            pipe.ensure_indexed(Path(args.kb_dir))
            res = pipe.ask(args.question)
            cites = ", ".join(res.citations) if res.citations else "None"
            out.print(
                Panel(
                    f"{res.answer}\n\n"
                    f"[bold]Citations:[/bold] {cites}\n"
                    f"[bold]Latency:[/bold] {res.latency_ms:.1f} ms | "
                    f"[bold]Tokens:[/bold] {res.cost.total_tokens} | "
                    f"[bold]Est. Cost:[/bold] ${res.cost.total_cost_usd:.6f}",
                    title=f"CampusAssist AI ({cfg.model})",
                    border_style="yellow" if res.refused else "green",
                )
            )
            return 0

        if args.command == "evaluate":
            cfg = load_config(provider_override=args.provider, model_override=args.model)
            cfg.require_api_key()
            store = ChromaKnowledgeStore(persist_dir=Path(args.persist_dir))
            pipe = CampusRAGPipeline(config=cfg, store=store)
            if args.reset or store.count == 0:
                docs_n, chunks_n = pipe.ingest_directory(Path(args.kb_dir), reset=args.reset)
                out.print(f"[cyan]Indexed {docs_n} sections ({chunks_n} chunks) into ChromaDB.[/cyan]")

            questions = load_eval_questions(Path(args.questions))
            summary = run_eval_25(pipe, questions, pacing_seconds=max(0.0, args.pacing_seconds))
            csv_p, json_p, md_p = save_eval_25_reports(summary, results_dir=Path(args.results_dir))

            table = Table(title="CampusAssist AI — 25-Question Evaluation Summary")
            table.add_column("ID", style="bold cyan")
            table.add_column("Category")
            table.add_column("Verdict")
            table.add_column("Source Hit", justify="center")
            table.add_column("Latency (ms)", justify="right")
            table.add_column("Tokens", justify="right")
            table.add_column("Est. Cost (USD)", justify="right")
            for r in summary.results:
                style = "green" if r.verdict == "Correct" else ("yellow" if r.verdict == "Partial" else "red")
                table.add_row(
                    r.id,
                    r.category,
                    f"[{style}]{r.verdict}[/{style}]",
                    "[green]PASS[/green]" if r.source_hit else "[red]FAIL[/red]",
                    f"{r.latency_ms:.1f}",
                    str(r.total_tokens),
                    f"${r.estimated_cost_usd:.6f}",
                )
            out.print(table)
            out.print(
                f"[bold]Accuracy:[/bold] {summary.correct}/{summary.total_questions} ({summary.accuracy_pct}%) | "
                f"[bold]Hit Rate:[/bold] {summary.retrieval_hit_rate_pct}% | "
                f"[bold]Mean / P95 Latency:[/bold] {summary.mean_latency_ms:.1f} / {summary.p95_latency_ms:.1f} ms | "
                f"[bold]Mean Cost/Query:[/bold] ${summary.mean_cost_per_query_usd:.6f}"
            )
            out.print(f"[bold green]Saved:[/bold green] {csv_p}, {json_p}, {md_p}")
            return 0 if summary.wrong == 0 else 1

        return 1
    except (ConfigError, ValueError, FileNotFoundError, RuntimeError) as exc:
        out.print(f"[bold red]Error:[/bold red] {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001
        if exc.__class__.__name__ == "RAGError":
            out.print(f"[bold red]Error:[/bold red] {exc}")
            return 1
        raise


if __name__ == "__main__":
    sys.exit(main())
