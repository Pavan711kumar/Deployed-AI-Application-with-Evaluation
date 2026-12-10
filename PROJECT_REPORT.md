# Project Report — CampusAssist AI (Deployed AI Application with Evaluation)

## 1. Executive Summary & Use Case

- **Live Deployed Demo:** https://deployed-ai-application-with-evaluation-awmubvby6slearmzla5nx4.streamlit.app/
- **GitHub Repository:** https://github.com/Pavan711kumar/Deployed-AI-Application-with-Evaluation

**CampusAssist AI** is an end-to-end Retrieval-Augmented Generation (RAG) college FAQ assistant built for **Horizon Institute of Technology**. Prospective applicants and enrolled students routinely search across scattered PDFs and policy pages for tuition fees, hostel rules, attendance condonation, exam revaluation, library borrowing limits, and placement eligibility. CampusAssist AI unifies these policies into an interactive **Streamlit** application backed by **ChromaDB**, grounded source citations, per-query **token & USD cost tracking**, and an automated **25-question evaluation suite**.

---

## 2. System Architecture

1. **Knowledge Base (`data/knowledge_base/`)**: 4 structured Markdown documents (`01_admissions_and_fees.md`, `02_academics_and_exams.md`, `03_campus_hostel_library.md`, `04_placements_and_clubs.md`), split into `16` logical sections and `23` overlapping chunks (`chunk_size=500`, `chunk_overlap=80`).
2. **Vector Retrieval (`app_core/rag.py`)**: Uses `gemini-embedding-001` (with `openai` / `ollama` alternatives) and a persistent `ChromaKnowledgeStore` (`hnsw:space=cosine`). Cold-start `ensure_indexed()` automatically builds the index on cloud deployment when `chroma_db/` is absent.
3. **Grounded Generation & Guardrails (`app_core/rag.py`)**: Answers strictly from `<context>...</context>` with inline citations (`[filename, sec.X]`), enforces a cosine-distance guardrail (`RAG_MAX_DISTANCE=1.15`), refuses out-of-scope queries cleanly, and blocks prompt-injection / PII patterns prior to calling the LLM.
4. **Cost & Latency Telemetry (`app_core/cost.py`)**: Records `embed_tokens`, `input_tokens`, `output_tokens`, `total_tokens`, `latency_ms`, and estimated USD cost per query into `results/query_cost_log.csv` and the Streamlit sidebar/dashboard.
5. **Cloud Deployment & Secret Safety (`.streamlit/`, `app_core/config.py`)**: Reads credentials from OS environment variables first and falls back to `st.secrets` only when a `secrets.toml` file is present, ensuring zero hardcoded secrets and clean local or cloud execution.

---

## 3. 25-Question Evaluation Results & Metrics

Evaluated live across all **25 questions** (`data/eval_25_questions.json`: 18 factual, 4 cross-document synthesis, 3 out-of-scope refusals) using `gemini-embedding-001` and `gemini-3.5-flash-lite`:

| Metric | Observed Result |
| --- | --- |
| **Overall Accuracy** | **96.0%** (`24 / 25 Correct`, `1 Partial`, `0 Wrong`) |
| **Retrieval Source Hit Rate (Answerable)** | **100.0%** (`22 / 22`) |
| **Out-of-Scope Refusal Accuracy** | **100.0%** (`3 / 3` cleanly refused) |
| **Latency (Mean / P50 / P95)** | **3,669.3 ms** / **2,137.5 ms** / **12,163.8 ms** |
| **Tokens (Mean / Total 25 Qs)** | **759.8 tokens/query** / **18,996 total tokens** |
| **Estimated Cost (Mean / Total / Per 1k Queries)** | **\$0.000075 USD** / **\$0.001865 USD** / **\$0.0746 USD** |

### Error Analysis (`Q16` — Partial Match)
- **What happened**: On `Q16` (*"What CGPA and attendance are required to be eligible for campus placements?"*), the model answered `"6.5 CGPA and >= 75% attendance in mandatory pre-placement training sessions [04_placements_and_clubs.md, sec.2]"` (`2/3` keywords matched).
- **Why**: The keyword check also looked for `"zero"` (from `"zero active backlogs"` in the policy), which the model omitted because `Q16` specifically asked about CGPA and attendance rather than backlogs. Retrieval hit the exact right chunk (`100%` hit rate), and there was zero hallucination.

---

## 4. Deployment Guide (Streamlit Community Cloud / Hugging Face Spaces)

1. Push `Task 6` to a **public GitHub repository** (`.env` and `.streamlit/secrets.toml` are excluded by `.gitignore`).
2. On **Streamlit Community Cloud** (`https://share.streamlit.io`):
   - Click **New app**, select your repository, branch `main`, and main file `app.py`.
   - Open **Advanced settings -> Secrets** and paste:
     ```toml
     LLM_PROVIDER = "gemini"
     GEMINI_API_KEY = "your_actual_gemini_api_key"
     GEMINI_MODEL = "gemini-3.5-flash-lite"
     GEMINI_EMBED_MODEL = "gemini-embedding-001"
     ```
   - Click **Deploy**. On first load, `ensure_indexed()` automatically indexes `data/knowledge_base/` into ChromaDB.
3. *(Alternative)* On **Hugging Face Spaces**, create a **Streamlit** Space, upload/sync the repo, and add `GEMINI_API_KEY` under **Settings -> Variables and secrets**.

---

## 5. 3-Minute Demo Video Script (Walkthrough Guide)

- **0:00 – 0:30 (Problem & Architecture):** Show the repo structure (`app.py`, `app_core/`, `data/knowledge_base/`), explain the Horizon Institute FAQ use case and RAG + ChromaDB + cost-tracking pipeline.
- **0:30 – 1:30 (Live Q&A + Citations + Guardrails):** On the **FAQ Assistant** tab, ask an academic/fee question and a placement question; highlight inline citations (`[04_placements_and_clubs.md, sec.2]`), similarity scores in **Retrieved Source Chunks**, and the out-of-scope refusal on the Bengaluru 2BHK rent question.
- **1:30 – 2:20 (Evaluation & Cost Dashboard):** Switch to **25-Question Evaluation & Cost**, highlight `96.0%` accuracy (`24/25`), `100.0%` retrieval hit rate, P50/P95 latency, `$0.000075` cost per query (`$0.0746 / 1k queries`), and the live session cost log.
- **2:20 – 3:00 (Deployment & Summary):** Show `.streamlit/secrets.toml.example` and `.gitignore` (safe secret management), show the live deployed Streamlit Cloud URL, and wrap up with key learnings.
