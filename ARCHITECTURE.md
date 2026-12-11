# Project Architecture: Multi-Agent Study Material and Quiz Generator with RAG

## 1. High-Level Overview

This system ingests PDF course materials, builds a grounded FAISS vector index using Gemini embeddings, and orchestrates a multi-agent workflow with **LangGraph** to produce cited study notes and assessments (**MCQs** and **descriptive questions**).

Quality assurance is enforced through **two independent verification layers**:
1. **Internal CrewAI Review**: A 3-agent CrewAI pipeline (Notes Synthesizer, Assessment Designer, Evidence Reviewer) creates and self-audits content against retrieved passages.
2. **External A2A Specialist Process**: A separate HTTP server implementing the **Agent-to-Agent (A2A) protocol** independently verifies factual grounding, citation accuracy, and unsupported claims.

Disagreements between the internal CrewAI reviewer and the external A2A specialist trigger **conflict resolution** (automated revision loop or escalation to the teacher). Before any output is distributed, **LangGraph pauses via Human-in-the-Loop (HITL) `interrupt()`** so a teacher can inspect citations, conflicts, and evidence in **Streamlit**, then approve, edit, or reject items. Approved output is dispatched via **n8n webhooks** for logging and **real email delivery**, followed by **real IMAP inbox receipt verification**.

---

## 2. Workflow Architecture Diagram

```mermaid
flowchart TD
    UI["Streamlit UI / Colab Runner"] -->|"1. Upload PDFs and Topic"| RAG["RAG Pipeline (LangChain + FAISS + Gemini Embeddings)"]
    RAG -->|"2. Retrieve Top-K Passages with Page Citations"| LG_START["LangGraph StateGraph: retrieve_context"]

    LG_START -->|"3. Shared State: chunks + citations"| CREW["CrewAI Multi-Agent Crew (3 Agents)"]
    subgraph CREW_AGENTS["CrewAI Collaboration"]
        A1["Agent 1: Study Notes Synthesizer"] -->|"Drafted Notes + Citations"| A2["Agent 2: Assessment Designer"]
        A2 -->|"MCQs + Descriptive Questions"| A3["Agent 3: Evidence & Quality Reviewer"]
    end
    CREW --> CREW_AGENTS
    CREW_AGENTS -->|"4. Initial Notes, Questions, Internal Verdict"| A2A_CLIENT["LangGraph Node: a2a_verify"]

    A2A_CLIENT <-->|"5. A2A Protocol (Agent Card + JSON-RPC over HTTP)"| A2A_SRV["Separate Process: A2A Specialist Server"]
    A2A_SRV -->|"Independent Grounding & Evidence Verdict"| A2A_CLIENT

    A2A_CLIENT -->|"6. Compare CrewAI vs A2A Verdicts"| CONFLICT["LangGraph Node: resolve_conflicts"]
    CONFLICT -->|"Unsupported / Fixable & Retries Left"| REVISE["LangGraph Node: crew_revise"]
    REVISE -->|"Revised Questions"| A2A_CLIENT

    CONFLICT -->|"Resolved or Escalated to Teacher"| HITL["LangGraph HITL Gate: interrupt()"]
    HITL <-->|"7. Teacher Approves / Edits / Rejects in Streamlit"| UI

    HITL -->|"8. Approved Content"| N8N_NODE["LangGraph Node: dispatch_to_n8n"]
    N8N_NODE -->|"9. HTTP Webhook POST (Run ID + Approved Payload)"| N8N["n8n Workflow (Log + Real Email Delivery)"]
    N8N -->|"10. SMTP / Gmail Dispatch"| INBOX["Recipient Inbox"]
    N8N_NODE -->|"11. Poll IMAP by Run ID"| VERIFY["Email Receipt Verifier (IMAP)"]
    INBOX -.->|"Confirmed Receipt"| VERIFY
    VERIFY -->|"12. Verified Status to UI"| UI
```

---

## 3. Directory Structure

```text
multi-agent-study-rag/
├── ARCHITECTURE.md                  # System architecture, diagrams, data contracts, phase plan
├── README.md                        # Complete setup, Colab, n8n, IMAP, and GitHub instructions
├── .env.example                     # Environment variable template (never commit real secrets)
├── .gitignore                       # Ignores .env, caches, FAISS indexes, temporary uploads
├── requirements.txt                 # CPU-friendly Python dependencies for Google Colab & local runs
│
├── config/
│   ├── __init__.py
│   └── settings.py                  # Typed settings loader from environment variables / Colab secrets
│
├── src/
│   ├── __init__.py
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── groq_factory.py          # Factory for Groq generation LLM (CrewAI & A2A specialist)
│   │   └── gemini_factory.py        # Factory for Gemini Embeddings (RAG FAISS vector store)
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── pdf_processor.py         # PDF text extraction (per-page) & metadata-preserving chunking
│   │   ├── vector_store.py          # FAISS index build, save, load, and similarity search
│   │   └── retriever.py             # High-level retrieval API formatting chunks with source/page citations
│   ├── crew/
│   │   ├── __init__.py
│   │   ├── agents.py                # 3 distinct CrewAI agents (Notes Synthesizer, Quiz Designer, Reviewer)
│   │   ├── tasks.py                 # Structured CrewAI tasks for notes, quizzes, auditing, and revision
│   │   └── crew_runner.py           # Orchestrates initial generation crew and targeted revision crew
│   ├── a2a_specialist/
│   │   ├── __init__.py
│   │   ├── models.py                # Pydantic schemas for A2A verification requests & verdicts
│   │   ├── verifier_logic.py        # Grounding & factual verification logic against source passages
│   │   ├── server.py                # Standalone A2A HTTP server (/.well-known/agent.json + JSON-RPC)
│   │   └── client.py                # A2A protocol client for Agent Card discovery & task dispatch
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── state.py                 # LangGraph shared state schema (notes, questions, conflicts, HITL)
│   │   ├── nodes.py                 # Graph node functions connecting RAG, CrewAI, A2A, HITL, and n8n
│   │   └── workflow.py              # Compiled StateGraph with checkpointer and conditional routing
│   └── integrations/
│       ├── __init__.py
│       ├── n8n_client.py            # Sends structured payloads & audit logs to n8n webhook URLs
│       └── email_verifier.py        # Polls real IMAP inbox for delivery confirmation using Run ID
│
├── app/
│   ├── __init__.py
│   └── streamlit_app.py             # Teacher-facing UI: PDF upload, workflow execution, HITL review, status
│
├── n8n/
│   └── study_material_workflow.json # Exported, import-ready n8n workflow JSON
│
├── data/
│   └── sample_docs/                 # Sample academic PDFs for reproducible demos & testing
│
├── colab/
│   └── run_in_colab.ipynb           # Cloud execution notebook (A2A subprocess + Streamlit tunnel)
│
└── tests/
    ├── test_rag.py                  # Unit/integration tests for PDF parsing, FAISS, and retrieval
    ├── test_crew.py                 # Tests for 3-agent CrewAI output structure and citations
    ├── test_a2a.py                  # Tests for separate-process A2A Agent Card & JSON-RPC call
    ├── test_graph_hitl.py           # Tests for LangGraph conflict resolution and HITL interrupt/resume
    └── test_n8n_email.py            # Tests for n8n webhook delivery and IMAP inbox verification
```

---

## 4. Module-by-Module Purpose

### Configuration & LLM Layer
- **`config/settings.py`**: Centralizes configuration using environment variables (`.env` locally or `google.colab.userdata` in Colab): `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_BASE_URL`, `GEMINI_API_KEY` (for embeddings), chunk size/overlap, `A2A_SERVER_URL`, `N8N_WEBHOOK_URL`, and IMAP/SMTP settings. Guarantees zero hardcoded keys.
- **`src/llm/groq_factory.py`**: Builds OpenAI-compatible Groq clients and CrewAI `LLM` configuration (`openai/gpt-oss-120b` via `https://api.groq.com/openai/v1`) for CrewAI agents and the A2A specialist.
- **`src/llm/gemini_factory.py`**: Builds Gemini Embedding clients (`GoogleGenerativeAIEmbeddings` with `models/gemini-embedding-001`) so no local GPU or local embedding weights are required.

### RAG Layer (`src/rag/`)
- **`pdf_processor.py`**: Extracts text page-by-page from uploaded PDFs (using `pypdf`/`PyMuPDF`), normalizes whitespace, and splits into overlapping chunks while strictly preserving `source` (filename) and `page` (1-indexed page number) metadata.
- **`vector_store.py`**: Creates, persists, and reloads local **FAISS** indexes from chunked `Document` objects using Gemini API embeddings.
- **`retriever.py`**: Queries FAISS for a requested topic/learning objective, deduplicates overlapping chunks, and formats context blocks with explicit citation tags (e.g., `[lecture_01.pdf, p. 4]`).

### Multi-Agent Collaboration Layer (`src/crew/`)
- **`agents.py`**: Defines three distinct CrewAI agents:
  1. **Study Notes Synthesizer**: Produces clear, structured study notes grounded exclusively in retrieved passages with inline `(source, p. X)` citations.
  2. **Assessment Designer**: Generates MCQs (stem, 4 options, correct answer, explanation, source/page citation) and descriptive questions (prompt, model answer, grading rubric, source/page citation).
  3. **Evidence & Quality Reviewer**: Audits every note section and question against the retrieved passages, marks items as `SUPPORTED`, `PARTIALLY_SUPPORTED`, or `UNSUPPORTED`, and identifies missing citations or hallucinations.
- **`tasks.py`**: Defines Pydantic-validated CrewAI task schemas and prompts for both initial generation and targeted revision of flagged questions.
- **`crew_runner.py`**: Assembles sequential CrewAI crews (`generate_study_package` and `revise_flagged_items`) and converts outputs into serializable dictionaries for LangGraph state.

### A2A Protocol Specialist (`src/a2a_specialist/`)
- **`models.py`**: Defines the JSON payload contract sent over A2A (topic, retrieved evidence passages, generated questions, CrewAI reviewer status) and returned specialist verdicts (grounding score, supporting quote, verdict: `APPROVE` / `REVISE` / `REJECT`, rationale).
- **`verifier_logic.py`**: Independent fact-checking and citation-grounding engine executed by the specialist process using Groq (`openai/gpt-oss-120b`) and strict evidence comparison.
- **`server.py`**: Runs as a **separate OS process** (Uvicorn + A2A-compliant HTTP endpoints). Serves the Agent Card at `/.well-known/agent.json` and processes JSON-RPC `message/send` / task requests via the A2A protocol.
- **`client.py`**: Used by LangGraph to fetch the remote Agent Card, verify capabilities, send A2A verification tasks over HTTP, and parse the specialist's structured response.

### LangGraph Orchestration & HITL Layer (`src/graph/`)
- **`state.py`**: Defines the shared `StudyWorkflowState` (`TypedDict` / Pydantic) tracking uploaded PDFs, topic, retrieved chunks, study notes, MCQs, descriptive questions, CrewAI review results, A2A specialist verdicts, detected conflicts, revision count, teacher HITL decisions, n8n response, and email verification status.
- **`nodes.py`**: Implements modular graph nodes:
  - `retrieve_context`: Runs RAG retrieval.
  - `crew_generate`: Invokes the 3-agent CrewAI pipeline.
  - `a2a_verify`: Calls the external A2A specialist server process.
  - `resolve_conflicts`: Compares CrewAI Reviewer vs. A2A Specialist verdicts. Automatically routes fixable unsupported questions to `crew_revise` (up to `max_revisions`), rejects irredeemably ungrounded questions, and flags disagreements for teacher resolution.
  - `crew_revise`: Re-runs CrewAI to revise flagged questions with explicit feedback.
  - `hitl_review`: Triggers LangGraph `interrupt()` with the full review package (notes, questions, citations, conflicts) and waits for teacher approval/edits/rejections.
  - `dispatch_and_verify`: Sends teacher-approved material to n8n and verifies real inbox receipt.
- **`workflow.py`**: Wires nodes, conditional edges, and a persistent checkpointer (`MemorySaver` / `SqliteSaver`) into a runnable LangGraph `StateGraph`.

### Integrations Layer (`src/integrations/`)
- **`n8n_client.py`**: Sends authenticated/structured HTTP POST requests to `N8N_WEBHOOK_URL` containing a unique `run_id`, teacher metadata, approved study notes, approved quiz items, and audit summary.
- **`email_verifier.py`**: Connects to the recipient's real mailbox over IMAP (`imaplib`) and polls for the delivered email matching `[Run-ID: <run_id>]` in the subject/body, returning concrete verification metadata (UID, timestamp, subject) instead of assuming delivery succeeded.

### UI, Automation, Colab & Sample Data
- **`app/streamlit_app.py`**: Interactive dashboard where teachers upload PDFs, trigger generation, inspect page-cited study notes, review CrewAI vs. A2A conflicts side-by-side, approve/reject/edit questions (resuming LangGraph), trigger n8n, and view live email receipt verification.
- **`n8n/study_material_workflow.json`**: Exported n8n workflow containing Webhook Trigger -> Data Formatting -> Execution Logging -> Email Delivery (SMTP/Gmail) -> Webhook Response.
- **`data/sample_docs/`**: Lightweight academic sample PDFs (e.g., an ML/RAG or Operating Systems lecture handout) so anyone can run and verify the pipeline immediately.
- **`colab/run_in_colab.ipynb`**: Step-by-step Google Colab notebook that mounts/clones the repo, loads Colab secrets, starts `src/a2a_specialist/server.py` in the background, verifies its Agent Card, launches Streamlit with a public tunnel, and runs end-to-end checks.

---

## 5. Phased Development & Testing Plan

We will build and verify the project step-by-step across 6 phases:

1. **Phase 1 — Project Scaffold, Config & RAG Pipeline**
   - Create `.env.example`, `.gitignore`, `requirements.txt`, `config/settings.py`, `src/llm/groq_factory.py`, `src/llm/gemini_factory.py`, `src/rag/*`, and sample PDFs in `data/sample_docs/`.
   - **Test**: Run `tests/test_rag.py` to confirm PDF extraction, page/source metadata preservation, FAISS indexing, and relevant passage retrieval.
2. **Phase 2 — CrewAI Multi-Agent Collaboration (3 Distinct Agents)**
   - Implement `src/crew/agents.py`, `tasks.py`, and `crew_runner.py`.
   - **Test**: Run `tests/test_crew.py` on retrieved sample passages to verify cited study notes, MCQs, descriptive questions, and reviewer flags.
3. **Phase 3 — Separate-Process A2A Specialist Server & Client**
   - Implement `src/a2a_specialist/models.py`, `verifier_logic.py`, `server.py`, and `client.py`.
   - **Test**: Start `server.py` in a separate process and run `tests/test_a2a.py` to verify Agent Card discovery (`/.well-known/agent.json`) and real JSON-RPC verification calls.
4. **Phase 4 — LangGraph State Orchestration, Conflict Resolution & HITL**
   - Implement `src/graph/state.py`, `nodes.py`, and `workflow.py`.
   - **Test**: Run `tests/test_graph_hitl.py` to verify state transitions, CrewAI-vs-A2A conflict resolution, revision loop, and `interrupt()` / `Command(resume=...)` teacher approval/rejection.
5. **Phase 5 — n8n Webhook Integration & Real Email Receipt Verification**
   - Create `n8n/study_material_workflow.json`, `src/integrations/n8n_client.py`, and `src/integrations/email_verifier.py`.
   - **Test**: Run `tests/test_n8n_email.py` against a live n8n webhook and real mailbox to verify webhook logging, real email delivery, and IMAP receipt confirmation.
6. **Phase 6 — Streamlit UI, Google Colab Notebook & Documentation**
   - Build `app/streamlit_app.py`, `colab/run_in_colab.ipynb`, and complete `README.md`.
   - **Test**: End-to-end walkthrough in Streamlit and Google Colab checklist verification.
