# StudyMate AI – Multi-Agent Study Material and Quiz Generator with RAG

A cloud-compatible multi-agent educational system that ingests PDF course handouts, retrieves grounded evidence with **LangChain + FAISS**, collaborates across three **CrewAI** agents, performs independent verification via a **separate-process A2A Protocol Specialist**, coordinates conflict resolution and **Human-in-the-Loop (HITL)** teacher approval in **LangGraph**, and triggers **n8n** webhooks for logging, real email delivery, and **IMAP inbox receipt verification**.

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Technology Stack](#4-technology-stack)
5. [System Architecture & Mermaid Diagram](#5-system-architecture--mermaid-diagram)
6. [Agent Roles & Responsibilities](#6-agent-roles--responsibilities)
7. [Core Subsystem Details](#7-core-subsystem-details)
8. [Installation & Environment Configuration](#8-installation--environment-configuration)
9. [Local Execution](#9-local-execution)
10. [Google Colab Execution](#10-google-colab-execution)
11. [n8n & Real Email Verification Setup](#11-n8n--real-email-verification-setup)
12. [Testing (Offline Mocked vs. Live Integration)](#12-testing-offline-mocked-vs-live-integration)
13. [GitHub Setup](#13-github-setup)
14. [Project Limitations](#14-project-limitations)

---

## 1. Project Overview

**StudyMate AI** automates the creation of verifiable study notes and quizzes from academic PDF documents while keeping a human teacher in full control before anything is distributed. Rather than trusting a single LLM prompt, it enforces **grounded RAG retrieval**, **internal CrewAI peer review**, **external A2A specialist verification**, **automated conflict resolution**, **LangGraph HITL approval**, and **end-to-end IMAP delivery confirmation**.

---

## 2. Problem Statement

General-purpose LLMs frequently hallucinate facts, fabricate page citations, or generate quiz answers contradicted by course textbooks. Teachers need an automated assistant that:
- Grounds every note and quiz item strictly in uploaded course PDFs with exact source filename and page numbers.
- Audits generated content independently to catch unsupported claims before a teacher sees them.
- Never silently approves unverified questions or distributes unapproved materials.
- Verifies that approved materials actually arrive in the recipient's inbox rather than assuming webhook success equals email delivery.

---

## 3. Objectives

1. Extract text page-by-page from uploaded PDFs while retaining `source` and 1-indexed `page` metadata.
2. Index and retrieve semantically relevant chunks using **LangChain**, **Gemini Embeddings**, and **FAISS** (CPU-only, Colab-ready).
3. Orchestrate three specialized **CrewAI** agents (**Content Analyst**, **Quiz Creator**, **Accuracy Reviewer**) powered by **Groq (`openai/gpt-oss-120b`)**.
4. Run an independent verification specialist in a **separate FastAPI OS process** implementing the official **Agent-to-Agent (A2A) protocol**.
5. Coordinate shared state, CrewAI-vs-A2A **conflict detection**, bounded auto-revision (max 2 retries), and **LangGraph `interrupt()` HITL approval**.
6. Trigger **n8n** webhooks for persistent logging and real email delivery, then confirm arrival via **IMAP inbox verification**.

---

## 4. Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Generation LLM** | Groq API (`openai/gpt-oss-120b` via `https://api.groq.com/openai/v1`) |
| **Embeddings** | Google Gemini API (`models/gemini-embedding-001`) |
| **RAG & Vector Store** | LangChain (`langchain`, `langchain-google-genai`), `pypdf`, `faiss-cpu` |
| **Multi-Agent Collaboration** | CrewAI (`Agent`, `Task`, `Crew`, `Process.sequential`) |
| **External Agent Protocol** | Official `a2a-sdk` + FastAPI + Uvicorn (separate OS process) |
| **Workflow & HITL** | LangGraph (`StateGraph`, `MemorySaver`, `interrupt()`, `Command(resume=...)`) |
| **Automation & Logging** | n8n Webhook Workflow JSON + SQLite (`ExecutionLogger`) |
| **Email & Verification** | n8n SMTP/Gmail + Direct SSL SMTP + `imaplib.IMAP4_SSL` |
| **User Interface** | Streamlit (`app/streamlit_app.py`) |
| **Cloud Runtime** | Google Colab (`colab/run_in_colab.ipynb`) |
| **Testing & VCS** | `pytest`, GitHub |

---

## 5. System Architecture & Mermaid Diagram

```mermaid
flowchart LR
    PDF["PDF Upload (Course Handouts)"] --> RAG["RAG Pipeline (pypdf + Chunking + Gemini Embeddings + FAISS)"]
    RAG --> CREW["CrewAI Agents (Content Analyst -> Quiz Creator -> Accuracy Reviewer)"]
    CREW --> A2A["A2A Specialist (Separate FastAPI Process via /.well-known/agent-card.json)"]
    A2A --> CONFLICT["LangGraph Conflict Resolution (Auto-Revise <= 2 Retries / Escalate)"]
    CONFLICT -->|"Retry Fixable Questions"| CREW
    CONFLICT --> HITL["Teacher Approval (LangGraph interrupt() / Streamlit HITL)"]
    HITL -->|"Request Revision"| CREW
    HITL -->|"Teacher Approved"| N8N["n8n Webhook (Validate -> Format -> Log -> Send)"]
    N8N --> EMAIL["Real Email Delivery (Gmail / SMTP)"]
    EMAIL --> VERIFY["Inbox Verification (IMAP Poll by Run-ID -> EMAIL_RECEIVED)"]
```

For full module-by-module design details, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## 6. Agent Roles & Responsibilities

1. **Content Analyst (`src/crew/agents.py`)**:
   - Analyzes retrieved RAG passages.
   - Generates structured study notes (`StudyNotesOutput`) with `section_id`, explanations, key points, glossary `key_terms`, and `[filename, p. N]` citations.
2. **Quiz Creator (`src/crew/agents.py`)**:
   - Produces 4-option MCQs (`MCQItem`) with correct answers and explanations plus descriptive questions (`DescriptiveQuestionItem`) with model answers and grading points.
   - Attaches `source`, `page`, and `citation` to every question.
3. **Accuracy Reviewer (`src/crew/agents.py`)**:
   - Audits every note section (`NOTE-*`) and question (`MCQ-*`, `DESC-*`) against the retrieved passages.
   - Classifies each item as `SUPPORTED`, `PARTIALLY_SUPPORTED`, or `UNSUPPORTED`, checks citation/answer validity, and recommends `KEEP`, `REVISE`, or `REJECT`.
4. **A2A Verification Specialist (`src/a2a_specialist/`)**:
   - Runs as a **standalone FastAPI + `a2a-sdk` server** in its own OS process.
   - Independently audits notes and questions against supplied RAG passages and returns structured `A2AItemVerdict` verdicts with reasoning and relevant source pages.

---

## 7. Core Subsystem Details

### RAG Implementation (`src/rag/`)
- `pdf_processor.py` extracts PDF text page-by-page (`1`-indexed) from paths or uploaded bytes and chunks text with `RecursiveCharacterTextSplitter`, attaching `source`, `page`, `chunk_id`, and `citation`.
- `vector_store.py` builds/saves/loads CPU-based `FAISS` indexes using Gemini API embeddings (`src/llm/gemini_factory.py`).
- `retriever.py` runs similarity search, deduplicates chunks, and formats numbered evidence blocks with citations.

### CrewAI Collaboration (`src/crew/`)
- `agents.py`, `tasks.py`, `models.py`, and `crew_runner.py` assemble sequential `Crew` runs using Pydantic `output_pydantic` schemas and also expose `revise_flagged_questions(...)` for targeted question regeneration.

### A2A Protocol Implementation (`src/a2a_specialist/`)
- `server.py` exposes an official A2A `AgentCard` at `GET /.well-known/agent-card.json`, JSON-RPC `POST /` via `DefaultRequestHandler` + `InMemoryTaskStore`, and `GET /health`.
- `client.py` (`A2ASpecialistClient`) resolves the Agent Card via `A2ACardResolver`, builds an A2A client with `ClientFactory`, sends `SendMessageRequest`, parses `verification_report` artifacts, and handles connection/timeout errors cleanly.
- See [docs/A2A_SPECIALIST.md](docs/A2A_SPECIALIST.md) for process launch details.

### LangGraph Workflow, Conflict Resolution & HITL (`src/graph/`)
- `StudyWorkflowState` (`state.py`) shares PDFs, topic, passages, notes, quiz, `crew_review`, `a2a_verdict`, `conflicts`, `revision_attempts`, `teacher_decision`, `teacher_approval_status`, `final_output`, and `node_trace`.
- `nodes.py` & `workflow.py` wire 7 nodes:
  `retrieve_context → crew_generate → a2a_verify → resolve_conflicts → (crew_revise ↔ a2a_verify up to 2 retries) → human_review (interrupt()) → finalize_output`.
- Conflicts between CrewAI and A2A (or items flagged by either reviewer) trigger automatic revision up to `max_revisions=2`. Unresolved conflicts are escalated to the teacher—never silently approved.
- `human_review` calls LangGraph `interrupt()` with `MemorySaver` checkpointing and resumes on the same `thread_id` via `Command(resume=...)` for **Approve**, **Reject**, or **Request Revision**.

### n8n Integration, Logging & Real Email Verification (`src/integrations/`)
- `n8n_client.py` enforces `status == "APPROVED"` (raising `UnapprovedOutputError` for `PENDING`/`REJECTED`), embeds `[Run-ID: <run_id>]` in the subject and body, and posts JSON to `N8N_WEBHOOK_URL`.
- `execution_logger.py` persists `run_id`, `timestamp`, `topic`, `generation_status`, `teacher_approval_status`, `email_status`, `recipient`, and `execution_result` in SQLite (`data/outputs/execution_logs.db`).
- `email_verifier.py` (`IMAPEmailVerifier`) polls the recipient inbox via `imaplib.IMAP4_SSL`, decodes MIME subjects and bodies, verifies `run_id` arrival, and returns `EMAIL_RECEIVED` or `EMAIL_VERIFICATION_FAILED`.

---

## 8. Installation & Environment Configuration

```bash
git clone https://github.com/MRIDULACHARYA/Multi-Agent-Study-Material-Generator.git
cd Multi-Agent-Study-Material-Generator
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and populate your credentials (never commit `.env`):

```bash
cp .env.example .env
```

Required / optional variables:
- `GROQ_API_KEY`: Groq API key for all generation tasks (CrewAI agents & A2A specialist). Obtain one from the [Groq Console](https://console.groq.com/keys).
- `GROQ_MODEL`, `GROQ_BASE_URL`: Defaults to `openai/gpt-oss-120b` and `https://api.groq.com/openai/v1`.
- `GEMINI_API_KEY`: Google Gemini API key (used **only** for RAG embeddings via `models/gemini-embedding-001`).
- `A2A_SERVER_HOST`, `A2A_SERVER_PORT`, `A2A_SERVER_URL`: Defaults to `http://127.0.0.1:8001`.
- `N8N_WEBHOOK_URL`, `N8N_WEBHOOK_SECRET`: Production webhook URL for your active n8n workflow.
- `EMAIL_RECIPIENT`, `SMTP_*`, `IMAP_*`: Gmail/SMTP and IMAP App Password credentials for real delivery and inbox verification.

---

## 9. Local Execution

1. **Generate sample PDFs (optional, also bundled in `data/sample_docs/`)**:
   ```bash
   python data/sample_docs/generate_samples.py
   ```
2. **Terminal 1 — Launch the standalone A2A Specialist Server**:
   ```bash
   python scripts/run_a2a_server.py --host 127.0.0.1 --port 8001 --mode auto
   ```
3. **Terminal 2 — Launch the Streamlit Frontend**:
   ```bash
   streamlit run app/streamlit_app.py
   ```

---

## 10. Google Colab Execution

Open [colab/run_in_colab.ipynb](colab/run_in_colab.ipynb) in Google Colab:
1. Add `GROQ_API_KEY` (generation) and `GEMINI_API_KEY` (RAG embeddings), plus optionally `N8N_WEBHOOK_URL`, `EMAIL_RECIPIENT`, `SMTP_*`, `IMAP_*` in Colab **Secrets**.
2. Run the cells in order to clone the repo, install CPU dependencies, start `scripts/run_a2a_server.py` as a background OS process, verify `/.well-known/agent-card.json`, and launch Streamlit via a `cloudflared` tunnel.

---

## 11. n8n & Real Email Verification Setup

1. Import [n8n/study_material_workflow.json](n8n/study_material_workflow.json) into n8n (**Workflows → Import from File**).
2. Configure Gmail SMTP credentials (`smtp.gmail.com`, port `465`, 16-character App Password) on the **Send Email** node and activate the workflow.
3. Follow [docs/N8N_EMAIL_SETUP.md](docs/N8N_EMAIL_SETUP.md) for detailed n8n and Gmail IMAP setup.

---

## 12. Testing (Offline Mocked vs. Live Integration)

Run all offline unit and multi-process integration tests without paid API calls:

```bash
pytest -v
```

### Offline / Mocked Test Coverage
- `tests/test_rag.py` — PDF page extraction, metadata chunking, FAISS save/load, and semantic retrieval using `DeterministicKeywordEmbeddings`.
- `tests/test_crew.py` — 3-agent CrewAI execution and revision using `DeterministicMockCrewLLM(BaseLLM)`.
- `tests/test_a2a.py` — Spawns `scripts/run_a2a_server.py` as a **real separate OS subprocess**, tests `/.well-known/agent-card.json` discovery, JSON-RPC verification (`SUPPORTED` & `UNSUPPORTED`), and connection/timeout errors in offline `heuristic` mode.
- `tests/test_graph_hitl.py` — Tests LangGraph `StateGraph`, CrewAI-vs-A2A conflict detection, 2-retry cap, escalation, `interrupt()` pause, and same-`thread_id` teacher approval/rejection/revision.
- `tests/test_n8n_email.py` — Validates `n8n/study_material_workflow.json`, webhook approval gating, SQLite `ExecutionLogger`, `httpx.MockTransport` webhook responses, `MockIMAPConnection` `run_id` receipt matching, and `DirectSMTPSender` mocks.

### Live External Service Tests (Opt-In)
Live tests are explicitly skipped unless enabled with real credentials:
- Live Groq CrewAI generation: `RUN_LIVE_GROQ_TESTS=1 pytest tests/test_crew.py -v` (with `GROQ_API_KEY` set).
- Live Gemini embeddings RAG test: `pytest tests/test_rag.py -v` (runs `test_live_gemini_embeddings_if_configured` when `GEMINI_API_KEY` is set).
- Live n8n/SMTP + IMAP inbox verification: `RUN_LIVE_EMAIL_TESTS=1 pytest tests/test_n8n_email.py -v` (with `EMAIL_RECIPIENT`, `IMAP_USER`, `IMAP_PASSWORD`, and `N8N_WEBHOOK_URL` or `SMTP_*` set).

---

## 13. GitHub Setup

```bash
git init
git add .
git status   # Confirm .env and runtime artifacts are ignored
git commit -m "Initial commit: StudyMate AI Multi-Agent Study Material & Quiz Generator"
git branch -M main
git remote add origin https://github.com/MRIDULACHARYA/Multi-Agent-Study-Material-Generator.git
git push -u origin main
```

---

## 14. Project Limitations

- **Single-process in-memory checkpointer (`MemorySaver`)**: LangGraph HITL state is preserved across Streamlit reruns and workflow resumes within a running server session; for multi-instance production persistence across restarts, swap `MemorySaver` for `SqliteSaver`.
- **Colab ephemeral tunnels**: `cloudflared` URLs expire when the Colab runtime stops; n8n Cloud or a publicly hosted n8n instance is required for n8n webhooks triggered from Colab.
- **PDF quality**: `pypdf` extracts embedded text from digital PDFs; scanned image-only PDFs would require an OCR pre-processing step.
- **Email provider policies**: Live Gmail SMTP/IMAP requires 2-Step Verification with an App Password and IMAP enabled on the target inbox.
