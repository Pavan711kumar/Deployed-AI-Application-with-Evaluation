# CampusAssist AI — Deployed College FAQ Assistant with Evaluation (Task 6)

A full-stack **Retrieval-Augmented Generation (RAG)** web application built with **Streamlit** and **ChromaDB** for a real-world college FAQ assistant (**Horizon Institute of Technology**), featuring **inline source citations**, **per-query token & USD cost tracking**, **safety guardrails**, an automated **25-question evaluation suite**, and cloud deployment configurations.

- **Live Demo URL:** `https://<your-deployed-app>.streamlit.app` *(Deploy in 2 minutes using the guide below and paste your live URL here before LMS submission.)*

---

## Project Overview

- **Multi-Tab Streamlit App (`app.py`)**:
  - **FAQ Assistant:** Ask questions across admissions, fees, scholarships, attendance, exams, library, hostels, and placements, with inline `[source, sec.X]` citations, retrieved chunk similarity scores, and per-query token/cost telemetry.
  - **25-Question Evaluation & Cost Dashboard:** Displays overall accuracy (`96.0%`), retrieval hit rate (`100.0%`), Mean/P95 latency, estimated USD cost per query (`$0.000075`), full 25-question table, and live query cost log (`results/query_cost_log.csv`).
  - **Knowledge Base:** Inspect source documents and upload additional `.md`, `.txt`, or `.pdf` files.
- **Cold-Start Auto-Indexing (`app_core/rag.py`)**: Automatically chunks and indexes `data/knowledge_base/` into ChromaDB on startup when `chroma_db/` is empty, enabling zero-setup cloud deployment.
- **Cost & Latency Tracking (`app_core/cost.py`)**: Computes embedding + input + output token costs per query using configurable rates (`COST_INPUT_PER_1M_USD`, `COST_OUTPUT_PER_1M_USD`, `COST_EMBED_PER_1M_USD`).
- **25-Question Evaluation (`app_core/evaluation.py`)**: Benchmarks 18 factual, 4 cross-document synthesis, and 3 out-of-scope refusal queries (`data/eval_25_questions.json`) and exports CSV, JSON, and Markdown reports (`results/`).

---

## Folder Structure

```text
Task 6/
├── .env.example                     # Local environment variable template
├── .gitignore                       # Excludes .env, secrets.toml, .venv, chroma_db/
├── .streamlit/
│   ├── config.toml                  # Streamlit theme & headless server config
│   └── secrets.toml.example         # Cloud Secrets template (never commit real secrets)
├── app.py                           # Multi-tab Streamlit application
├── main.py                          # CLI entry point (config-check, ingest, ask, evaluate)
├── PROJECT_REPORT.md                # Full project report + 3-minute demo script
├── pyproject.toml                   # Pytest configuration
├── requirements.txt                 # Deployment & test dependencies
├── README.md                        # Documentation, deployment guide & results
├── app_core/
│   ├── __init__.py
│   ├── config.py                    # Env & st.secrets loader with masked keys
│   ├── cost.py                      # Token & USD cost calculator + CSV logger
│   ├── evaluation.py                # 25-question scorer, P50/P95 latency & cost metrics
│   ├── loader.py                    # Markdown/text/PDF loader & overlapping chunker
│   └── rag.py                       # ChromaDB store, embedder, guardrails & RAG pipeline
├── data/
│   ├── knowledge_base/              # 4 college FAQ documents (16 sections -> 23 chunks)
│   └── eval_25_questions.json       # 25 evaluation questions with expected answers
├── results/
│   ├── eval_25_report.md
│   ├── eval_25_results.csv
│   └── eval_25_summary.json
├── screenshots/
│   ├── 01_streamlit_dashboard.png
│   ├── 02_25_question_eval.png
│   └── 03_pytest_suite.png
└── tests/
    ├── test_cli.py
    ├── test_config.py
    ├── test_cost.py
    ├── test_evaluation.py
    ├── test_loader.py
    └── test_rag.py
```

---

## Local Setup & Running

```bash
cd "Task 6"
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` in `.env`, then run:

```bash
# Run the Streamlit web application
streamlit run app.py

# Or run CLI commands:
python main.py config-check
python main.py evaluate --reset --pacing-seconds 4.5
```

---

## Free Cloud Deployment (Streamlit Community Cloud)

1. Push `Task 6` to a **public GitHub repository** (`.env` and `.streamlit/secrets.toml` are ignored via `.gitignore`).
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Choose your GitHub repo, branch `main`, and main file path `app.py`.
4. Under **Advanced settings -> Secrets**, paste the contents of `.streamlit/secrets.toml.example` with your real `GEMINI_API_KEY`.
5. Click **Deploy**, verify the live URL works, and update the **Live Demo URL** at the top of this README before submitting.

---

## 25-Question Evaluation & Cost Results

Evaluated live with `gemini-embedding-001` + `gemini-3.5-flash-lite` across `23` ChromaDB chunks:

| Metric | Result |
| --- | --- |
| **Questions Evaluated** | `25` (18 single-doc factual, 4 synthesis, 3 out-of-scope refusals) |
| **Accuracy** | **96.0%** (`24 Correct`, `1 Partial`, `0 Wrong`) |
| **Retrieval Hit Rate** | **100.0%** |
| **Mean Latency / P50 / P95** | `3669.3 ms` / `2137.5 ms` / `12163.8 ms` |
| **Mean Tokens per Query** | `759.8` (`18,996` total across 25 queries) |
| **Estimated Mean Cost per Query** | **`$0.000075 USD`** (`$0.001865` for 25 queries; **`$0.0746` per 1,000 queries**) |

Full breakdown: [results/eval_25_results.csv](results/eval_25_results.csv), [results/eval_25_report.md](results/eval_25_report.md), and [PROJECT_REPORT.md](PROJECT_REPORT.md).

---

## Testing

```bash
pytest -v
```

Verified result: **9 passed in 4.57s** across `tests/test_cli.py`, `tests/test_config.py`, `tests/test_cost.py`, `tests/test_evaluation.py`, `tests/test_loader.py`, and `tests/test_rag.py`.

---

## Screenshots

### Streamlit Evaluation & Cost Dashboard (`http://localhost:8501`)
![Streamlit Dashboard](screenshots/01_streamlit_dashboard.png)

### 25-Question Live Evaluation & Cost Summary (`python main.py evaluate`)
![25-Question Evaluation](screenshots/02_25_question_eval.png)

### Automated Unit Test Suite (`pytest -v` — 9 Passed)
![Pytest Suite](screenshots/03_pytest_suite.png)
