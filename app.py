"""Streamlit Web Application for CampusAssist AI (Deployed AI App with Evaluation & Cost Tracking)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from app_core.config import ConfigError, load_config, mask_secret
from app_core.cost import append_query_cost_log
from app_core.rag import CampusRAGPipeline, ChromaKnowledgeStore

KB_DIR = Path("data/knowledge_base")
CHROMA_DIR = Path("chroma_db")
EVAL_SUMMARY_PATH = Path("results/eval_25_summary.json")
EVAL_RESULTS_CSV = Path("results/eval_25_results.csv")
QUERY_COST_LOG = Path("results/query_cost_log.csv")

st.set_page_config(
    page_title="CampusAssist AI — College FAQ & Cost-Tracked RAG",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 CampusAssist AI — Horizon Institute FAQ Assistant")
st.caption(
    "Production-ready RAG assistant with source citations, per-query token/cost tracking, "
    "and 25-question evaluation metrics."
)

try:
    cfg = load_config()
    cfg.require_api_key()
except ConfigError as exc:
    st.error(
        f"Configuration Error: {exc}\n\n"
        "Set `GEMINI_API_KEY` in `.env` (local) or Streamlit Secrets (cloud deployment)."
    )
    st.stop()


@st.cache_resource
def _get_store() -> ChromaKnowledgeStore:
    return ChromaKnowledgeStore(persist_dir=CHROMA_DIR)


store = _get_store()
pipeline = CampusRAGPipeline(config=cfg, store=store)

if store.count == 0 and KB_DIR.is_dir():
    with st.spinner("First-time setup: indexing Horizon Institute knowledge base into ChromaDB..."):
        pipeline.ensure_indexed(KB_DIR)

if "qa_history" not in st.session_state:
    st.session_state["qa_history"] = []
if "session_cost_usd" not in st.session_state:
    st.session_state["session_cost_usd"] = 0.0
if "session_tokens" not in st.session_state:
    st.session_state["session_tokens"] = 0

with st.sidebar:
    st.header("System Status & Cost Telemetry")
    st.info(
        f"**Provider:** `{cfg.provider}`\n\n"
        f"**Chat Model:** `{cfg.model}`\n\n"
        f"**Embed Model:** `{cfg.embed_model}`\n\n"
        f"**API Key:** `{mask_secret(cfg.api_key)}`"
    )
    top_k = st.slider("Top-K Chunks Retrieved", min_value=1, max_value=8, value=cfg.top_k)

    c1, c2 = st.columns(2)
    c1.metric("Indexed Chunks", store.count)
    c2.metric("Session Queries", len(st.session_state["qa_history"]))
    c3, c4 = st.columns(2)
    c3.metric("Session Tokens", st.session_state["session_tokens"])
    c4.metric("Session Est. Cost", f"${st.session_state['session_cost_usd']:.6f}")

    st.caption(
        f"Rates: ${cfg.cost_input_per_1m_usd}/1M in | "
        f"${cfg.cost_output_per_1m_usd}/1M out | "
        f"${cfg.cost_embed_per_1m_usd}/1M embed"
    )

    if st.button("Re-Index Knowledge Base", use_container_width=True):
        with st.spinner("Re-indexing data/knowledge_base..."):
            docs_n, chunks_n = pipeline.ingest_directory(KB_DIR, reset=True)
            st.success(f"Re-indexed {docs_n} sections into {chunks_n} chunks.")

tab_chat, tab_eval, tab_kb = st.tabs(
    ["💬 FAQ Assistant", "📊 25-Question Evaluation & Cost", "📚 Knowledge Base"]
)

with tab_chat:
    st.subheader("Ask About Admissions, Exams, Hostels, Library, or Placements")
    quick_questions = [
        "What is the minimum attendance required and when is medical condonation allowed?",
        "What is the B.Tech tuition fee, Twin-Sharing hostel fee, and mess fee per semester?",
        "Explain Standard, Dream, and Super-Dream placement offer rules.",
        "What is the current monthly rent for a 2BHK apartment in Bengaluru?",
    ]
    q_cols = st.columns(2)
    selected_q = None
    for idx, qq in enumerate(quick_questions):
        if q_cols[idx % 2].button(qq, key=f"qq_{idx}", use_container_width=True):
            selected_q = qq

    typed_q = st.text_input(
        "Enter your college FAQ question:",
        value=selected_q or "",
        placeholder="e.g., How many books can B.Tech students borrow from the library?",
    )

    if st.button("Ask CampusAssist AI", type="primary") or selected_q:
        active_q = selected_q or typed_q
        if not active_q.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Retrieving relevant policy sections and computing cost..."):
                try:
                    res = pipeline.ask(active_q, top_k=top_k)
                    st.session_state["qa_history"].insert(0, res)
                    st.session_state["session_cost_usd"] += res.cost.total_cost_usd
                    st.session_state["session_tokens"] += res.cost.total_tokens
                    append_query_cost_log(
                        question=res.question,
                        refused=res.refused,
                        latency_ms=res.latency_ms,
                        cost=res.cost,
                        config=cfg,
                        log_path=QUERY_COST_LOG,
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Query error: {exc}")

    for idx, res in enumerate(st.session_state["qa_history"]):
        with st.container(border=True):
            st.markdown(f"**Q:** {res.question}")
            if res.refused:
                st.warning(res.answer)
            else:
                st.markdown(res.answer)

            cites = ", ".join(res.citations) if res.citations else "None (Refused)"
            st.caption(
                f"Citations: {cites} | Latency: {res.latency_ms:.1f} ms | "
                f"Tokens: {res.cost.total_tokens} (in={res.cost.input_tokens}, out={res.cost.output_tokens}, emb={res.cost.embed_tokens}) | "
                f"Est. Cost: ${res.cost.total_cost_usd:.6f}"
            )
            with st.expander(f"Retrieved Source Chunks ({len(res.retrieved_chunks)})", expanded=(idx == 0)):
                for rank, chunk in enumerate(res.retrieved_chunks, start=1):
                    st.markdown(
                        f"**#{rank} {chunk.citation}** — Distance: `{chunk.distance:.4f}` | Similarity: `{chunk.similarity:.4f}`"
                    )
                    st.text(chunk.text)

with tab_eval:
    st.subheader("25-Question Evaluation & Cost Metrics")
    if EVAL_SUMMARY_PATH.is_file() and EVAL_RESULTS_CSV.is_file():
        summary = json.loads(EVAL_SUMMARY_PATH.read_text(encoding="utf-8"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy (25 Qs)", f"{summary['accuracy_pct']}%", f"{summary['correct']}/{summary['total_questions']} Correct")
        m2.metric("Retrieval Hit Rate", f"{summary['retrieval_hit_rate_pct']}%")
        m3.metric("Mean / P95 Latency", f"{summary['mean_latency_ms']:.0f} ms", f"P95: {summary['p95_latency_ms']:.0f} ms")
        m4.metric(
            "Mean Cost / Query",
            f"${summary['mean_cost_per_query_usd']:.6f}",
            f"${summary['projected_cost_per_1000_queries_usd']:.4f} / 1k Qs",
        )

        df_eval = pd.read_csv(EVAL_RESULTS_CSV)
        st.dataframe(
            df_eval[
                [
                    "id",
                    "category",
                    "verdict",
                    "keyword_hits",
                    "keyword_total",
                    "source_hit",
                    "latency_ms",
                    "total_tokens",
                    "estimated_cost_usd",
                    "citations",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Run `python main.py evaluate` to generate the 25-question evaluation report.")

    if QUERY_COST_LOG.is_file():
        st.subheader("Live Session Query Cost Log")
        df_live = pd.read_csv(QUERY_COST_LOG)
        st.dataframe(df_live.tail(15), use_container_width=True, hide_index=True)

with tab_kb:
    st.subheader("Indexed College FAQ Documents")
    for src in store.list_sources():
        st.markdown(f"- `{src}`")

    uploaded = st.file_uploader(
        "Upload additional college policy files (.md, .txt, .pdf)",
        type=["md", "txt", "pdf"],
        accept_multiple_files=True,
    )
    if uploaded and st.button("Index Uploaded Documents"):
        with st.spinner("Indexing uploaded files..."):
            files = [(f.name, f.getvalue()) for f in uploaded]
            docs_n, chunks_n = pipeline.ingest_uploaded_files(files, reset=False)
            st.success(f"Added {docs_n} sections ({chunks_n} chunks) to ChromaDB.")

    for doc_file in sorted(KB_DIR.glob("*.md")):
        with st.expander(doc_file.name):
            st.markdown(doc_file.read_text(encoding="utf-8"))
