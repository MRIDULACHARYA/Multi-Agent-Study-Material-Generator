"""StudyMate AI – Multi-Agent Study Material & Quiz Generator (Streamlit Frontend)."""

from __future__ import annotations

import faiss  # noqa: F401  # Preload native FAISS bindings before downstream SDKs

import json
from pathlib import Path
import sys
from typing import Any

import httpx
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from data.sample_docs.generate_samples import generate_all_samples
from src.a2a_specialist import A2ASpecialistClient
from src.crew import StudyCrewRunner
from src.graph import StudyWorkflowOrchestrator, TeacherReviewDecision
from src.integrations import (
    DeliveryPipeline,
    ExecutionLogRecord,
    ExecutionLogger,
    UnapprovedOutputError,
)
from src.rag import StudyMaterialRetriever, build_faiss_index, load_and_chunk_pdfs

st.set_page_config(
    page_title="StudyMate AI – Multi-Agent Study Material & Quiz Generator",
    page_icon="📚",
    layout="wide",
)


def _check_a2a_health(base_url: str) -> tuple[bool, str]:
    """Probe the standalone A2A specialist server /health and Agent Card endpoints."""
    clean = base_url.rstrip("/")
    try:
        health = httpx.get(f"{clean}/health", timeout=2.0)
        card = httpx.get(f"{clean}/.well-known/agent-card.json", timeout=2.0)
        if health.status_code == 200 and card.status_code == 200:
            card_data = card.json()
            return True, f"Online — {card_data.get('name', 'A2A Specialist')}"
        return False, f"HTTP {health.status_code} / {card.status_code}"
    except Exception as exc:
        return False, f"Offline ({exc})"


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "orchestrator": None,
        "thread_id": None,
        "step_result": None,
        "delivery_result": None,
        "uploaded_doc_names": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _current_payload() -> dict[str, Any]:
    """Return the active review_package or state dictionary from the latest LangGraph step."""
    step = st.session_state.get("step_result")
    if step is None:
        return {}
    if step.review_package:
        return step.review_package
    return step.state or {}


def _render_sidebar(settings: Any) -> tuple[str, str, str, bool]:
    st.sidebar.header("⚙️ Runtime & Connections")

    has_groq = bool(
        settings.groq_api_key
        and settings.groq_api_key != "your_groq_api_key_here"
    )
    if has_groq:
        st.sidebar.success(f"Groq API Key: Configured ({settings.groq_model})")
    else:
        st.sidebar.error("Groq API Key: Missing (.env or Colab Secrets)")

    has_gemini = bool(
        settings.gemini_api_key
        and settings.gemini_api_key != "your_gemini_api_key_here"
    )
    if has_gemini:
        st.sidebar.success("Gemini Embeddings Key: Configured")
    else:
        st.sidebar.error("Gemini Embeddings Key: Missing (.env or Colab Secrets)")

    a2a_url = st.sidebar.text_input("A2A Specialist URL", value=settings.a2a_server_url)
    a2a_ok, a2a_msg = _check_a2a_health(a2a_url)
    if a2a_ok:
        st.sidebar.success(f"A2A Server: {a2a_msg}")
    else:
        st.sidebar.warning(f"A2A Server: {a2a_msg}")
        st.sidebar.caption("Start via: `python scripts/run_a2a_server.py`")

    st.sidebar.divider()
    st.sidebar.subheader("📬 Delivery & Verification")
    transport = st.sidebar.selectbox("Email Transport", options=["n8n", "smtp"], index=0)
    recipient = st.sidebar.text_input("Recipient Email", value=settings.email_recipient)
    verify_inbox = st.sidebar.checkbox("Verify Receipt via IMAP", value=True)

    if transport == "n8n":
        if settings.n8n_webhook_url and "example.com" not in settings.n8n_webhook_url:
            st.sidebar.success("n8n Webhook: Configured")
        else:
            st.sidebar.info("n8n Webhook: Not configured yet")

    if verify_inbox:
        imap_ready = bool(
            settings.imap_user
            and settings.imap_user != "your_email@gmail.com"
            and settings.imap_password
        )
        if imap_ready:
            st.sidebar.success("IMAP Credentials: Configured")
        else:
            st.sidebar.info("IMAP Credentials: Not configured yet")

    return a2a_url, transport, recipient, verify_inbox


def _render_home_tab(settings: Any, a2a_url: str) -> None:
    st.subheader("1. Course Material Upload & Workflow Launch")
    st.markdown(
        "Upload course PDF handouts, retrieve grounded passages with **LangChain + FAISS**, "
        "collaborate across three **CrewAI** agents, verify independently via the **A2A Specialist** "
        "server, resolve conflicts in **LangGraph**, pause for **Teacher HITL Approval**, and "
        "dispatch verified emails via **n8n + IMAP**."
    )

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        uploaded_files = st.file_uploader(
            "Upload Course PDF Documents",
            type=["pdf"],
            accept_multiple_files=True,
        )
        use_samples = st.checkbox(
            "Include bundled sample academic PDFs (data/sample_docs)",
            value=not bool(uploaded_files),
        )

    with col_right:
        subject = st.text_input("Subject / Course", value="Computer Science")
        topic = st.text_input(
            "Topic / Learning Objective",
            value="Deadlocks, Coffman Conditions, and CPU Scheduling",
        )
        c1, c2, c3, c4 = st.columns(4)
        top_k = c1.number_input("Top-K RAG", min_value=2, max_value=12, value=settings.rag_top_k)
        num_mcqs = c2.number_input("MCQs", min_value=1, max_value=10, value=3)
        num_desc = c3.number_input("Descriptive", min_value=1, max_value=6, value=2)
        max_rev = c4.number_input("Max Retries", min_value=0, max_value=3, value=2)

    if st.button("🚀 Generate Study Material", type="primary", use_container_width=True):
        if not topic.strip():
            st.error("Please enter a topic before generating study materials.")
            return

        pdf_sources: list[Any] = []
        source_names: list[str] = []

        if uploaded_files:
            for uf in uploaded_files:
                pdf_sources.append(uf.getvalue())
                source_names.append(uf.name)

        if use_samples:
            for sample_path in generate_all_samples():
                if sample_path.name not in source_names:
                    pdf_sources.append(sample_path)
                    source_names.append(sample_path.name)

        if not pdf_sources:
            st.error("Upload at least one PDF or enable bundled sample PDFs.")
            return

        full_topic = f"{subject.strip()}: {topic.strip()}" if subject.strip() else topic.strip()

        with st.status("Running RAG + CrewAI + A2A + LangGraph...", expanded=True) as status_box:
            try:
                st.write("📄 Extracting pages and building FAISS vector index...")
                chunks = load_and_chunk_pdfs(pdf_sources, source_names=source_names)
                vector_store = build_faiss_index(chunks)
                retriever = StudyMaterialRetriever(vector_store, default_top_k=int(top_k))

                st.write("🤖 Initializing CrewAI (3 agents), A2A client, and LangGraph...")
                crew_runner = StudyCrewRunner(retriever=retriever, verbose=False)
                a2a_client = A2ASpecialistClient(base_url=a2a_url, timeout_seconds=45.0)
                orchestrator = StudyWorkflowOrchestrator(
                    retriever=retriever,
                    crew_runner=crew_runner,
                    a2a_client=a2a_client,
                )

                st.write("⚖️ Executing workflow until Teacher HITL gate...")
                step_result = orchestrator.start(
                    topic=full_topic,
                    uploaded_documents=source_names,
                    top_k=int(top_k),
                    num_mcqs=int(num_mcqs),
                    num_descriptive=int(num_desc),
                    max_revisions=int(max_rev),
                )

                st.session_state["orchestrator"] = orchestrator
                st.session_state["thread_id"] = step_result.thread_id
                st.session_state["step_result"] = step_result
                st.session_state["delivery_result"] = None
                st.session_state["uploaded_doc_names"] = source_names

                run_id = step_result.state.get("run_id") or (
                    (step_result.review_package or {}).get("run_id", "unknown-run")
                )
                ExecutionLogger().record_execution(
                    ExecutionLogRecord(
                        run_id=str(run_id),
                        topic=full_topic,
                        generation_status="AWAITING_TEACHER_REVIEW",
                        teacher_approval_status="PENDING",
                        email_status="NOT_SENT",
                        recipient="",
                        execution_result={
                            "thread_id": step_result.thread_id,
                            "uploaded_documents": source_names,
                            "node_trace": step_result.state.get("node_trace", []),
                        },
                    )
                )
                status_box.update(
                    label="Workflow paused at Teacher Approval (HITL)!",
                    state="complete",
                )
            except Exception as exc:
                status_box.update(label=f"Generation failed: {exc}", state="error")
                st.exception(exc)
                return

    step = st.session_state.get("step_result")
    if step is not None:
        st.divider()
        st.subheader("Workflow Progress")
        trace = step.state.get("node_trace", [])
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Workflow Status", step.status)
        m2.metric("Thread ID", step.thread_id)
        m3.metric("Revision Attempts", step.state.get("revision_attempts", 0))
        m4.metric("Conflicts Flagged", len(_current_payload().get("conflicts", [])))
        if trace:
            st.info(" → ".join(trace))


def _render_study_notes_tab() -> None:
    st.subheader("2. Generated Study Notes with Citations")
    payload = _current_payload()
    notes = payload.get("study_notes") or (
        (payload.get("final_output") or {}).get("study_notes") if payload else None
    )
    if not notes:
        st.info("Run generation on the Home Dashboard to view study notes.")
        return

    st.markdown(f"**Topic:** {notes.get('topic', '')}")
    st.write(notes.get("overview", ""))

    for sec in notes.get("sections", []):
        cits = ", ".join(sec.get("citations", [])) or "No citation"
        with st.expander(f"{sec.get('section_id', 'NOTE')}: {sec.get('heading', '')} — {cits}", expanded=True):
            st.write(sec.get("explanation", ""))
            for kp in sec.get("key_points", []):
                st.markdown(f"- {kp}")
            st.caption(f"Citations: {cits}")

    if notes.get("key_terms"):
        st.markdown("### Key Concepts & Definitions")
        for term in notes.get("key_terms", []):
            st.markdown(
                f"- **{term.get('term')}**: {term.get('definition')} "
                f"`{term.get('citation', '')}`"
            )

    passages = (st.session_state["step_result"].state or {}).get("retrieved_passages", []) if st.session_state.get("step_result") else []
    if passages:
        with st.expander("Retrieved RAG Source Passages"):
            for idx, p in enumerate(passages, start=1):
                st.markdown(f"**Passage {idx}** — `{p.get('citation')}` (L2={p.get('score', 0.0):.4f})")
                st.text(p.get("content", ""))


def _render_quiz_tab() -> None:
    st.subheader("3. Quiz Generator (MCQs & Descriptive Questions)")
    payload = _current_payload()
    quiz = payload.get("quiz") or (
        (payload.get("final_output") or {}).get("quiz") if payload else None
    )
    if not quiz:
        st.info("Run generation on the Home Dashboard to view generated quiz questions.")
        return

    st.markdown("### Multiple-Choice Questions (MCQs)")
    for mcq in quiz.get("mcqs", []):
        with st.container(border=True):
            st.markdown(f"**{mcq.get('question_id')}: {mcq.get('question')}**")
            for idx, opt in enumerate(mcq.get("options", [])):
                label = chr(65 + idx)
                marker = "✅" if opt == mcq.get("correct_answer") else "•"
                st.markdown(f"{marker} **{label}.** {opt}")
            st.success(f"Correct Answer: {mcq.get('correct_answer')}")
            st.write(f"**Explanation:** {mcq.get('explanation')}")
            st.caption(f"Source Citation: {mcq.get('citation')} (file={mcq.get('source')}, p. {mcq.get('page')})")

    st.markdown("### Descriptive Questions")
    for desc in quiz.get("descriptive_questions", []):
        with st.container(border=True):
            st.markdown(f"**{desc.get('question_id')}: {desc.get('question')}**")
            st.info(f"**Model Answer:** {desc.get('model_answer')}")
            if desc.get("grading_points"):
                st.markdown("**Grading Rubric Points:**")
                for gp in desc.get("grading_points", []):
                    st.markdown(f"- {gp}")
            st.caption(f"Source Citation: {desc.get('citation')} (file={desc.get('source')}, p. {desc.get('page')})")


def _render_agent_review_tab() -> None:
    st.subheader("4. Multi-Agent Review & Conflict Dashboard")
    step = st.session_state.get("step_result")
    if step is None:
        st.info("Run generation on the Home Dashboard to inspect CrewAI and A2A reviews.")
        return

    state = step.state or {}
    payload = _current_payload()
    notes = payload.get("study_notes") or {}
    quiz = payload.get("quiz") or {}
    crew_review = payload.get("crew_review") or state.get("crew_review") or {}
    a2a_verdict = payload.get("a2a_verdict") or state.get("a2a_verdict") or {}
    conflicts = payload.get("conflicts") if "conflicts" in payload else state.get("conflicts", [])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Content Analyst Sections", len(notes.get("sections", [])))
    c2.metric(
        "Quiz Creator Questions",
        len(quiz.get("mcqs", [])) + len(quiz.get("descriptive_questions", [])),
    )
    c3.metric("CrewAI Reviewer", crew_review.get("overall_verdict", "N/A"))
    c4.metric("A2A Specialist", a2a_verdict.get("overall_status", "N/A"))

    col_crew, col_a2a = st.columns(2)
    with col_crew:
        st.markdown("#### CrewAI Accuracy Reviewer")
        st.write(f"Study Notes Status: **{crew_review.get('study_notes_status', 'N/A')}**")
        if crew_review.get("item_reviews"):
            st.dataframe(crew_review["item_reviews"], use_container_width=True)

    with col_a2a:
        st.markdown("#### Separate-Process A2A Specialist")
        st.write(
            f"Mode: **{a2a_verdict.get('mode_used', 'N/A')}** | "
            f"Summary: {a2a_verdict.get('summary', '')}"
        )
        if a2a_verdict.get("item_verdicts"):
            st.dataframe(a2a_verdict["item_verdicts"], use_container_width=True)

    st.markdown("#### Conflict Detection & Revision Attempts")
    st.write(
        f"**Revision Attempts:** {state.get('revision_attempts', 0)} / {state.get('max_revisions', 2)} | "
        f"**Unresolved Conflicts:** {payload.get('has_unresolved_conflicts', False)}"
    )
    if conflicts:
        for conflict in conflicts:
            st.warning(
                f"**{conflict.get('item_id')}** ({conflict.get('conflict_type')}) — "
                f"CrewAI=`{conflict.get('crew_status')}` vs A2A=`{conflict.get('a2a_status')}` | "
                f"Resolution=`{conflict.get('resolution_status')}`\n\n"
                f"A2A Reasoning: {conflict.get('a2a_reasoning', '')}"
            )
    else:
        st.success("No unresolved conflicts between CrewAI Accuracy Reviewer and A2A Specialist.")


def _render_teacher_approval_tab() -> None:
    st.subheader("5. Human-in-the-Loop (HITL) Teacher Approval")
    step = st.session_state.get("step_result")
    orchestrator = st.session_state.get("orchestrator")
    if step is None or orchestrator is None:
        st.info("No active workflow run yet. Start a run from the Home Dashboard.")
        return

    if step.status == "COMPLETED":
        final_out = step.state.get("final_output", {})
        status = final_out.get("status", "UNKNOWN")
        if status == "APPROVED":
            st.success(
                f"Teacher Approved (Run ID: `{final_out.get('run_id')}`, "
                f"Thread ID: `{step.thread_id}`). Proceed to the Email Delivery tab."
            )
        else:
            st.error(
                f"Teacher Rejected (Run ID: `{final_out.get('run_id')}`). "
                "Output will not be emailed."
            )
        with st.expander("Final Output JSON"):
            st.json(final_out)
        return

    review_pkg = step.review_package or {}
    st.warning(
        f"Workflow is **PAUSED** at LangGraph `interrupt()` awaiting teacher decision "
        f"(Thread ID: `{step.thread_id}`, Run ID: `{review_pkg.get('run_id')}`)."
    )

    st.markdown("**All Source Citations:**")
    st.write(", ".join(review_pkg.get("citations", [])) or "None")

    if review_pkg.get("conflicts"):
        st.error("Unresolved Conflicts Escalated to Teacher:")
        st.json(review_pkg["conflicts"])

    quiz = review_pkg.get("quiz") or {}
    all_q_ids = [m.get("question_id") for m in quiz.get("mcqs", [])] + [
        d.get("question_id") for d in quiz.get("descriptive_questions", [])
    ]

    teacher_name = st.text_input("Teacher Name", value="Course Instructor")
    feedback = st.text_area("Teacher Feedback / Revision Guidance", value="")
    target_ids = st.multiselect(
        "Optional Target Question IDs (for Revision, or to Exclude on Approval)",
        options=[qid for qid in all_q_ids if qid],
    )

    b1, b2, b3 = st.columns(3)
    action: str | None = None
    if b1.button("✅ Approve Output", type="primary", use_container_width=True):
        action = "approve"
    if b2.button("🔄 Request Revision", use_container_width=True):
        action = "revise"
    if b3.button("❌ Reject Output", use_container_width=True):
        action = "reject"

    if action is not None:
        with st.spinner(f"Resuming LangGraph thread '{step.thread_id}' with '{action}'..."):
            decision = TeacherReviewDecision(
                action=action,  # type: ignore[arg-type]
                teacher_name=teacher_name,
                feedback=feedback,
                target_item_ids=target_ids,
            )
            resumed = orchestrator.resume(step.thread_id, decision)
            st.session_state["step_result"] = resumed

            run_id = str(review_pkg.get("run_id") or resumed.state.get("run_id") or "unknown")
            ExecutionLogger().record_execution(
                ExecutionLogRecord(
                    run_id=run_id,
                    topic=str(review_pkg.get("topic", "")),
                    generation_status="COMPLETED" if resumed.status == "COMPLETED" else "REVISION_REQUESTED",
                    teacher_approval_status=str(resumed.state.get("teacher_approval_status", "PENDING")),
                    email_status="NOT_SENT",
                    recipient="",
                    execution_result={
                        "thread_id": resumed.thread_id,
                        "teacher_decision": decision.model_dump(),
                        "node_trace": resumed.state.get("node_trace", []),
                    },
                )
            )
        st.rerun()


def _render_email_delivery_tab(transport: str, recipient: str, verify_inbox: bool) -> None:
    st.subheader("6. n8n Automation, Email Delivery & Inbox Verification")
    step = st.session_state.get("step_result")
    if step is not None and step.status == "COMPLETED":
        final_output = step.state.get("final_output", {})
        run_id = final_output.get("run_id", "unknown")
        st.markdown(f"**Active Run ID:** `{run_id}` | **Approval Status:** `{final_output.get('status')}`")

        if final_output.get("status") != "APPROVED":
            st.error("Output was rejected or unapproved. Email dispatch is blocked.")
        else:
            if st.button("📨 Send Approved Output & Verify Inbox Receipt", type="primary"):
                if not recipient or "@" not in recipient:
                    st.error("Please enter a valid Recipient Email in the sidebar.")
                else:
                    with st.spinner("Dispatching approved package and verifying inbox receipt..."):
                        try:
                            pipeline = DeliveryPipeline()
                            res = pipeline.execute(
                                final_output=final_output,
                                recipient=recipient,
                                transport=transport,  # type: ignore[arg-type]
                                verify_inbox=verify_inbox,
                                verify_timeout_seconds=45.0,
                                verify_poll_interval_seconds=3.0,
                            )
                            st.session_state["delivery_result"] = res
                        except UnapprovedOutputError as exc:
                            st.error(str(exc))
                        except Exception as exc:
                            st.error(f"Delivery pipeline error: {exc}")

        delivery = st.session_state.get("delivery_result")
        if delivery is not None:
            d1, d2, d3 = st.columns(3)
            d1.metric("Run ID", delivery.run_id)
            d2.metric("Dispatch Status", delivery.dispatch.status if delivery.dispatch else "EMAIL_FAILED")
            d3.metric("Final Email Status", delivery.email_status)

            if delivery.error:
                st.error(f"Dispatch Error: {delivery.error}")
            if delivery.verification is not None:
                if delivery.verification.status == "EMAIL_RECEIVED":
                    st.success(delivery.verification.details)
                else:
                    st.warning(delivery.verification.details)
                st.json(delivery.verification.model_dump())
    else:
        st.info("Complete Teacher Approval in Tab 5 before sending via n8n/email.")

    st.divider()
    st.markdown("### Persistent Execution Logs (SQLite)")
    records = ExecutionLogger().list_recent(limit=25)
    if records:
        st.dataframe(
            [
                {
                    "run_id": r.run_id,
                    "timestamp": r.timestamp,
                    "topic": r.topic,
                    "generation_status": r.generation_status,
                    "teacher_approval_status": r.teacher_approval_status,
                    "email_status": r.email_status,
                    "recipient": r.recipient,
                }
                for r in records
            ],
            use_container_width=True,
        )
    else:
        st.caption("No execution logs recorded yet.")


def main() -> None:
    _init_session_state()
    settings = get_settings()

    st.title("📚 StudyMate AI – Multi-Agent Study Material & Quiz Generator")
    st.caption(
        "Powered by LangChain + FAISS RAG, CrewAI (3 Agents), A2A Protocol Specialist, "
        "LangGraph HITL, n8n Webhooks, and Real IMAP Receipt Verification"
    )

    a2a_url, transport, recipient, verify_inbox = _render_sidebar(settings)

    tabs = st.tabs(
        [
            "🏠 Home Dashboard",
            "📖 Study Notes",
            "📝 Quiz Generator",
            "🤖 Agent Review",
            "👩‍🏫 Teacher Approval",
            "📧 Email Delivery",
        ]
    )
    with tabs[0]:
        _render_home_tab(settings, a2a_url)
    with tabs[1]:
        _render_study_notes_tab()
    with tabs[2]:
        _render_quiz_tab()
    with tabs[3]:
        _render_agent_review_tab()
    with tabs[4]:
        _render_teacher_approval_tab()
    with tabs[5]:
        _render_email_delivery_tab(transport, recipient, verify_inbox)


if __name__ == "__main__":
    main()
