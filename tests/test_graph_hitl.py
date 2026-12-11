"""Phase 4 tests: LangGraph orchestration, CrewAI vs A2A conflict resolution, and HITL interrupt/resume."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator

import httpx
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.sample_docs.generate_samples import generate_all_samples
from src.a2a_specialist import A2ASpecialistClient
from src.crew import StudyCrewRunner
from src.graph import StudyWorkflowOrchestrator, TeacherReviewDecision
from src.rag import StudyMaterialRetriever, build_faiss_index, load_and_chunk_pdfs
from tests.test_crew import (
    DeterministicMockCrewLLM,
    _build_approved_review_json,
    _build_flagged_review_json,
    _build_initial_quiz_with_unsupported_item_json,
    _build_mock_notes_json,
    _build_revised_quiz_json,
)
from tests.test_rag import DeterministicKeywordEmbeddings


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_server(base_url: str, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"A2A server at {base_url} failed to become healthy.")


@pytest.fixture(scope="module")
def live_a2a_url() -> Iterator[str]:
    """Start the standalone A2A specialist server in a separate OS process."""
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["A2A_VERIFIER_MODE"] = "heuristic"

    proc = subprocess.Popen(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_a2a_server.py"),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--mode",
            "heuristic",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_server(base_url)
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


@pytest.fixture(scope="module")
def sample_retriever() -> StudyMaterialRetriever:
    paths = generate_all_samples()
    chunks = load_and_chunk_pdfs(paths, chunk_size=700, chunk_overlap=120)
    store = build_faiss_index(chunks, embeddings=DeterministicKeywordEmbeddings())
    return StudyMaterialRetriever(store, default_top_k=8)


def _grounded_notes_json() -> str:
    return json.dumps(
        {
            "topic": "Deadlocks and CPU Scheduling",
            "overview": "Deadlocks require four Coffman conditions, and Round Robin uses a fixed time quantum q.",
            "sections": [
                {
                    "section_id": "NOTE-1",
                    "heading": "Four Coffman Conditions for Deadlock",
                    "explanation": (
                        "According to Coffman et al., a deadlock arises only when Mutual Exclusion, "
                        "Hold and Wait, No Preemption, and Circular Wait hold simultaneously."
                    ),
                    "key_points": [
                        "Mutual Exclusion: non-sharable resource.",
                        "Circular Wait: closed chain of waiting processes.",
                    ],
                    "citations": ["[operating_systems_scheduling.pdf, p. 3]"],
                }
            ],
            "key_terms": [
                {
                    "term": "Convoy Effect",
                    "definition": "Short CPU-bound processes waiting behind one long CPU-bound process in FCFS.",
                    "citation": "[operating_systems_scheduling.pdf, p. 2]",
                }
            ],
        }
    )


def _grounded_quiz_json() -> str:
    return json.dumps(
        {
            "topic": "Deadlocks and CPU Scheduling",
            "mcqs": [
                {
                    "question_id": "MCQ-1",
                    "question": "Which deadlock condition is broken by imposing a global resource ordering?",
                    "options": ["Mutual Exclusion", "Hold and Wait", "No Preemption", "Circular Wait"],
                    "correct_answer": "Circular Wait",
                    "explanation": "Imposing a strict global ordering on resource types breaks Circular Wait.",
                    "source": "operating_systems_scheduling.pdf",
                    "page": 3,
                    "citation": "[operating_systems_scheduling.pdf, p. 3]",
                },
                {
                    "question_id": "MCQ-2",
                    "question": "What happens in Round Robin scheduling if time quantum q is chosen too large?",
                    "options": [
                        "It triggers deadlock",
                        "It degrades into FCFS",
                        "It guarantees shortest burst",
                        "It skips ready queue",
                    ],
                    "correct_answer": "It degrades into FCFS",
                    "explanation": "Choosing q too large causes Round Robin to behave like FCFS.",
                    "source": "operating_systems_scheduling.pdf",
                    "page": 2,
                    "citation": "[operating_systems_scheduling.pdf, p. 2]",
                },
            ],
            "descriptive_questions": [
                {
                    "question_id": "DESC-1",
                    "question": "Explain the convoy effect in FCFS scheduling.",
                    "model_answer": "In FCFS, short CPU-bound processes wait behind one long CPU-bound process, inflating average waiting time.",
                    "grading_points": ["Non-preemptive FIFO order", "Short processes delayed behind long CPU burst"],
                    "source": "operating_systems_scheduling.pdf",
                    "page": 2,
                    "citation": "[operating_systems_scheduling.pdf, p. 2]",
                }
            ],
        }
    )


def _lenient_crew_review_approving_unsupported_mcq2() -> str:
    """Simulates a lenient CrewAI review that misses unsupported MCQ-2 (creating a Crew vs A2A conflict)."""
    return json.dumps(
        {
            "overall_verdict": "APPROVED",
            "study_notes_status": "SUPPORTED",
            "study_notes_issues": [],
            "item_reviews": [
                {
                    "item_id": "NOTE-1",
                    "item_type": "note_section",
                    "status": "SUPPORTED",
                    "citation_valid": True,
                    "answer_accurate": True,
                    "issues": [],
                    "recommended_action": "KEEP",
                    "revision_guidance": "",
                },
                {
                    "item_id": "MCQ-1",
                    "item_type": "mcq",
                    "status": "SUPPORTED",
                    "citation_valid": True,
                    "answer_accurate": True,
                    "issues": [],
                    "recommended_action": "KEEP",
                    "revision_guidance": "",
                },
                {
                    "item_id": "MCQ-2",
                    "item_type": "mcq",
                    "status": "SUPPORTED",
                    "citation_valid": True,
                    "answer_accurate": True,
                    "issues": [],
                    "recommended_action": "KEEP",
                    "revision_guidance": "",
                },
                {
                    "item_id": "DESC-1",
                    "item_type": "descriptive",
                    "status": "SUPPORTED",
                    "citation_valid": True,
                    "answer_accurate": True,
                    "issues": [],
                    "recommended_action": "KEEP",
                    "revision_guidance": "",
                },
            ],
            "unsupported_or_flagged_ids": [],
        }
    )


def test_workflow_clean_path_pause_and_teacher_approval(
    sample_retriever: StudyMaterialRetriever,
    live_a2a_url: str,
) -> None:
    mock_llm = DeterministicMockCrewLLM(
        model="mock-groq-openai/gpt-oss-120b",
        responses=[
            _grounded_notes_json(),
            _grounded_quiz_json(),
            _build_approved_review_json(),
        ],
    )
    crew_runner = StudyCrewRunner(retriever=sample_retriever, llm=mock_llm, verbose=False)
    a2a_client = A2ASpecialistClient(base_url=live_a2a_url, timeout_seconds=15.0)

    orchestrator = StudyWorkflowOrchestrator(
        retriever=sample_retriever,
        crew_runner=crew_runner,
        a2a_client=a2a_client,
        a2a_verification_mode="heuristic",
    )

    step1 = orchestrator.start(
        topic="Four Coffman conditions for deadlock Mutual Exclusion Circular Wait Round Robin",
        uploaded_documents=["operating_systems_scheduling.pdf"],
        thread_id="thread-clean-1",
        top_k=8,
        num_mcqs=2,
        num_descriptive=1,
    )

    assert step1.status == "AWAITING_TEACHER_REVIEW"
    assert step1.review_package is not None
    assert step1.review_package["conflicts"] == []
    assert step1.review_package["has_unresolved_conflicts"] is False
    assert "[operating_systems_scheduling.pdf, p. 3]" in step1.review_package["citations"]
    assert step1.review_package["a2a_verdict"]["overall_status"] == "APPROVED"

    snapshot = orchestrator.get_state("thread-clean-1")
    assert snapshot.next == ("human_review",)

    step2 = orchestrator.resume(
        "thread-clean-1",
        TeacherReviewDecision(
            action="approve",
            teacher_name="Dr. Sharma",
            feedback="Verified citations and questions.",
        ),
    )

    assert step2.status == "COMPLETED"
    assert step2.state["teacher_approval_status"] == "APPROVED"
    assert step2.state["final_output"]["status"] == "APPROVED"
    assert step2.state["final_output"]["teacher_name"] == "Dr. Sharma"
    assert len(step2.state["final_output"]["quiz"]["mcqs"]) == 2
    assert step2.state["node_trace"] == [
        "retrieve_context",
        "crew_generate",
        "a2a_verify",
        "resolve_conflicts",
        "human_review",
        "finalize_output",
    ]


def test_conflict_detection_triggers_auto_revision_before_hitl(
    sample_retriever: StudyMaterialRetriever,
    live_a2a_url: str,
) -> None:
    # Call 1-3: Initial generation (CrewAI approves MCQ-2 leniently, but MCQ-2 has page 99 -> A2A flags UNSUPPORTED!)
    # Call 4-6: Auto-revision triggered by conflict -> replaces MCQ-2 with grounded p. 2 question -> A2A approves!
    mock_llm = DeterministicMockCrewLLM(
        model="mock-groq-openai/gpt-oss-120b",
        responses=[
            _grounded_notes_json(),
            _build_initial_quiz_with_unsupported_item_json(),
            _lenient_crew_review_approving_unsupported_mcq2(),
            _grounded_notes_json(),
            _build_revised_quiz_json(),
            _build_approved_review_json(),
        ],
    )
    crew_runner = StudyCrewRunner(retriever=sample_retriever, llm=mock_llm, verbose=False)
    a2a_client = A2ASpecialistClient(base_url=live_a2a_url, timeout_seconds=15.0)

    orchestrator = StudyWorkflowOrchestrator(
        retriever=sample_retriever,
        crew_runner=crew_runner,
        a2a_client=a2a_client,
        a2a_verification_mode="heuristic",
    )

    step1 = orchestrator.start(
        topic="Four Coffman conditions for deadlock Mutual Exclusion Circular Wait Round Robin",
        thread_id="thread-conflict-1",
        top_k=8,
        num_mcqs=2,
        num_descriptive=1,
        max_revisions=2,
    )

    assert step1.status == "AWAITING_TEACHER_REVIEW"
    assert step1.state["revision_attempts"] == 1
    assert step1.review_package is not None
    assert step1.review_package["conflicts"] == []
    assert step1.review_package["a2a_verdict"]["overall_status"] == "APPROVED"
    assert step1.state["node_trace"] == [
        "retrieve_context",
        "crew_generate",
        "a2a_verify",
        "resolve_conflicts",
        "crew_revise",
        "a2a_verify",
        "resolve_conflicts",
    ]

    step2 = orchestrator.resume("thread-conflict-1", {"action": "approve"})
    assert step2.status == "COMPLETED"
    assert step2.state["final_output"]["status"] == "APPROVED"
    assert step2.state["final_output"]["quiz"]["mcqs"][1]["page"] == 2


def test_max_revisions_caps_retries_and_escalates_to_teacher_rejection(
    sample_retriever: StudyMaterialRetriever,
    live_a2a_url: str,
) -> None:
    # Initial + 2 revision attempts ALL keep unsupported MCQ-2 (page 99).
    mock_llm = DeterministicMockCrewLLM(
        model="mock-groq-openai/gpt-oss-120b",
        responses=[
            # Initial crew
            _grounded_notes_json(),
            _build_initial_quiz_with_unsupported_item_json(),
            _lenient_crew_review_approving_unsupported_mcq2(),
            # Revision attempt 1 (still unsupported)
            _grounded_notes_json(),
            _build_initial_quiz_with_unsupported_item_json(),
            _build_flagged_review_json(),
            # Revision attempt 2 (still unsupported)
            _grounded_notes_json(),
            _build_initial_quiz_with_unsupported_item_json(),
            _build_flagged_review_json(),
        ],
    )
    crew_runner = StudyCrewRunner(retriever=sample_retriever, llm=mock_llm, verbose=False)
    a2a_client = A2ASpecialistClient(base_url=live_a2a_url, timeout_seconds=15.0)

    orchestrator = StudyWorkflowOrchestrator(
        retriever=sample_retriever,
        crew_runner=crew_runner,
        a2a_client=a2a_client,
        a2a_verification_mode="heuristic",
    )

    step1 = orchestrator.start(
        topic="Four Coffman conditions for deadlock Mutual Exclusion Circular Wait Round Robin",
        thread_id="thread-max-retry-1",
        top_k=8,
        max_revisions=2,
    )

    assert step1.status == "AWAITING_TEACHER_REVIEW"
    assert step1.state["revision_attempts"] == 2
    assert step1.state["has_unresolved_conflicts"] is True
    assert step1.review_package is not None
    assert step1.review_package["has_unresolved_conflicts"] is True
    escalated = step1.review_package["conflicts"]
    assert len(escalated) == 1
    assert escalated[0]["item_id"] == "MCQ-2"
    assert escalated[0]["resolution_status"] == "ESCALATED_TO_TEACHER"

    # Teacher rejects due to unresolved unsupported question
    step2 = orchestrator.resume(
        "thread-max-retry-1",
        TeacherReviewDecision(
            action="reject",
            teacher_name="Prof. Mehta",
            feedback="MCQ-2 remained unsupported after 2 retries.",
        ),
    )

    assert step2.status == "COMPLETED"
    assert step2.state["teacher_approval_status"] == "REJECTED"
    assert step2.state["final_output"]["status"] == "REJECTED"
    assert step2.state["final_output"]["study_notes"] is None
    assert step2.state["final_output"]["quiz"] is None


def test_teacher_requests_revision_then_approves_same_thread(
    sample_retriever: StudyMaterialRetriever,
    live_a2a_url: str,
) -> None:
    mock_llm = DeterministicMockCrewLLM(
        model="mock-groq-openai/gpt-oss-120b",
        responses=[
            # Initial pass (all supported)
            _grounded_notes_json(),
            _grounded_quiz_json(),
            _build_approved_review_json(),
            # Teacher-requested revision pass
            _grounded_notes_json(),
            _build_revised_quiz_json(),
            _build_approved_review_json(),
        ],
    )
    crew_runner = StudyCrewRunner(retriever=sample_retriever, llm=mock_llm, verbose=False)
    a2a_client = A2ASpecialistClient(base_url=live_a2a_url, timeout_seconds=15.0)

    orchestrator = StudyWorkflowOrchestrator(
        retriever=sample_retriever,
        crew_runner=crew_runner,
        a2a_client=a2a_client,
        a2a_verification_mode="heuristic",
    )

    step1 = orchestrator.start(
        topic="Four Coffman conditions for deadlock Mutual Exclusion Circular Wait Round Robin",
        thread_id="thread-hitl-revise-1",
        top_k=8,
    )
    assert step1.status == "AWAITING_TEACHER_REVIEW"

    # Teacher requests a revision -> graph loops through crew_revise -> a2a_verify -> resolve_conflicts -> human_review
    step2 = orchestrator.resume(
        "thread-hitl-revise-1",
        TeacherReviewDecision(
            action="revise",
            teacher_name="Dr. Kapoor",
            feedback="Reword MCQ-2 to emphasize FCFS degradation.",
            target_item_ids=["MCQ-2"],
        ),
    )
    assert step2.status == "AWAITING_TEACHER_REVIEW"
    assert step2.state["revision_attempts"] == 1
    assert step2.state["node_trace"][-4:] == [
        "human_review",
        "crew_revise",
        "a2a_verify",
        "resolve_conflicts",
    ]

    # Same thread_id resumes again and teacher approves
    step3 = orchestrator.resume(
        "thread-hitl-revise-1",
        TeacherReviewDecision(action="approve", teacher_name="Dr. Kapoor", feedback="Approved."),
    )
    assert step3.status == "COMPLETED"
    assert step3.state["final_output"]["status"] == "APPROVED"
    assert step3.state["final_output"]["teacher_name"] == "Dr. Kapoor"


def test_async_langgraph_workflow_with_conflict_and_hitl_resume(
    sample_retriever: StudyMaterialRetriever,
    live_a2a_url: str,
) -> None:
    """Verify LangGraph async execution (start_async/resume_async) awaiting CrewAI kickoff_async."""
    import asyncio

    async def _run_colab_async_workflow() -> None:
        mock_llm = DeterministicMockCrewLLM(
            model="mock-groq-openai/gpt-oss-120b",
            responses=[
                _grounded_notes_json(),
                _build_initial_quiz_with_unsupported_item_json(),
                _lenient_crew_review_approving_unsupported_mcq2(),
                _grounded_notes_json(),
                _build_revised_quiz_json(),
                _build_approved_review_json(),
            ],
        )
        crew_runner = StudyCrewRunner(retriever=sample_retriever, llm=mock_llm, verbose=False)
        a2a_client = A2ASpecialistClient(base_url=live_a2a_url, timeout_seconds=15.0)
        orchestrator = StudyWorkflowOrchestrator(
            retriever=sample_retriever,
            crew_runner=crew_runner,
            a2a_client=a2a_client,
            a2a_verification_mode="heuristic",
        )

        step1 = await orchestrator.start_async(
            topic="Four Coffman conditions for deadlock Mutual Exclusion Circular Wait Round Robin",
            thread_id="thread-async-colab-1",
            top_k=8,
            max_revisions=2,
        )
        assert step1.status == "AWAITING_TEACHER_REVIEW"
        assert step1.state["revision_attempts"] == 1
        assert step1.review_package is not None
        assert step1.review_package["a2a_verdict"]["overall_status"] == "APPROVED"

        step2 = await orchestrator.resume_async(
            "thread-async-colab-1",
            TeacherReviewDecision(action="approve", teacher_name="Colab Prof", feedback="Async OK"),
        )
        assert step2.status == "COMPLETED"
        assert step2.state["final_output"]["status"] == "APPROVED"
        assert step2.state["final_output"]["teacher_name"] == "Colab Prof"

    asyncio.run(_run_colab_async_workflow())


def test_sync_orchestrator_inside_running_event_loop_colab_compat(
    sample_retriever: StudyMaterialRetriever,
    live_a2a_url: str,
) -> None:
    """Verify even synchronous orchestrator.start()/resume() succeed inside an active event loop."""
    import asyncio

    async def _run_sync_calls_inside_loop() -> tuple[str, str]:
        mock_llm = DeterministicMockCrewLLM(
            model="mock-groq-openai/gpt-oss-120b",
            responses=[
                _grounded_notes_json(),
                _grounded_quiz_json(),
                _build_approved_review_json(),
            ],
        )
        crew_runner = StudyCrewRunner(retriever=sample_retriever, llm=mock_llm, verbose=False)
        a2a_client = A2ASpecialistClient(base_url=live_a2a_url, timeout_seconds=15.0)
        orchestrator = StudyWorkflowOrchestrator(
            retriever=sample_retriever,
            crew_runner=crew_runner,
            a2a_client=a2a_client,
            a2a_verification_mode="heuristic",
        )

        paused = orchestrator.start(
            topic="Four Coffman conditions for deadlock Mutual Exclusion Circular Wait Round Robin",
            thread_id="thread-sync-in-loop-1",
            top_k=8,
        )
        resumed = orchestrator.resume(
            "thread-sync-in-loop-1",
            TeacherReviewDecision(action="approve", teacher_name="Colab Sync", feedback="Safe"),
        )
        return paused.status, resumed.state["final_output"]["status"]

    paused_status, final_status = asyncio.run(_run_sync_calls_inside_loop())
    assert paused_status == "AWAITING_TEACHER_REVIEW"
    assert final_status == "APPROVED"


def test_regression_ainvoke_dispatches_native_async_nodes_and_never_calls_sync_crew(
    sample_retriever: StudyMaterialRetriever,
    live_a2a_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test: build actual workflow, invoke via graph.ainvoke(), and prove zero sync CrewAI calls."""
    import asyncio
    from crewai import Crew
    from langgraph.types import Command
    from src.graph import build_study_workflow

    def _forbid_sync_kickoff(*args: object, **kwargs: object) -> object:
        raise AssertionError("Synchronous Crew.kickoff() must never be called inside graph.ainvoke().")

    monkeypatch.setattr(Crew, "kickoff", _forbid_sync_kickoff)

    async def _verify_native_async_dispatch() -> None:
        mock_llm = DeterministicMockCrewLLM(
            model="mock-groq-openai/gpt-oss-120b",
            responses=[
                _grounded_notes_json(),
                _build_initial_quiz_with_unsupported_item_json(),
                _lenient_crew_review_approving_unsupported_mcq2(),
                _grounded_notes_json(),
                _build_revised_quiz_json(),
                _build_approved_review_json(),
            ],
        )
        crew_runner = StudyCrewRunner(retriever=sample_retriever, llm=mock_llm, verbose=False)

        sync_calls: list[str] = []
        async_calls: list[str] = []

        orig_sync_gen = crew_runner.run_from_passages
        orig_async_gen = crew_runner.run_from_passages_async
        orig_sync_rev = crew_runner.revise_flagged_questions
        orig_async_rev = crew_runner.revise_flagged_questions_async

        def spy_sync_gen(*args: object, **kwargs: object) -> object:
            sync_calls.append("run_from_passages")
            return orig_sync_gen(*args, **kwargs)  # type: ignore[arg-type]

        async def spy_async_gen(*args: object, **kwargs: object) -> object:
            async_calls.append("run_from_passages_async")
            return await orig_async_gen(*args, **kwargs)  # type: ignore[arg-type]

        def spy_sync_rev(*args: object, **kwargs: object) -> object:
            sync_calls.append("revise_flagged_questions")
            return orig_sync_rev(*args, **kwargs)  # type: ignore[arg-type]

        async def spy_async_rev(*args: object, **kwargs: object) -> object:
            async_calls.append("revise_flagged_questions_async")
            return await orig_async_rev(*args, **kwargs)  # type: ignore[arg-type]

        crew_runner.run_from_passages = spy_sync_gen  # type: ignore[method-assign]
        crew_runner.run_from_passages_async = spy_async_gen  # type: ignore[method-assign]
        crew_runner.revise_flagged_questions = spy_sync_rev  # type: ignore[method-assign]
        crew_runner.revise_flagged_questions_async = spy_async_rev  # type: ignore[method-assign]

        a2a_client = A2ASpecialistClient(base_url=live_a2a_url, timeout_seconds=15.0)
        graph = build_study_workflow(
            retriever=sample_retriever,
            crew_runner=crew_runner,
            a2a_client=a2a_client,
            a2a_verification_mode="heuristic",
        )
        config = {"configurable": {"thread_id": "regression-async-graph-1"}}

        paused = await graph.ainvoke(
            {
                "topic": "Four Coffman conditions for deadlock Mutual Exclusion Circular Wait Round Robin",
                "top_k": 8,
                "max_revisions": 2,
                "revision_attempts": 0,
                "node_trace": [],
            },
            config=config,
        )
        assert "__interrupt__" in paused
        assert sync_calls == []
        assert async_calls == ["run_from_passages_async", "revise_flagged_questions_async"]
        assert len(mock_llm.call_log) == 6

        resumed = await graph.ainvoke(
            Command(
                resume=TeacherReviewDecision(
                    action="approve",
                    teacher_name="Regression Reviewer",
                    feedback="Verified async path",
                ).model_dump()
            ),
            config=config,
        )
        assert resumed["final_output"]["status"] == "APPROVED"
        assert resumed["final_output"]["teacher_name"] == "Regression Reviewer"
        assert sync_calls == []

    asyncio.run(_verify_native_async_dispatch())
