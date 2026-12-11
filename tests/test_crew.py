"""Phase 2 tests: 3-agent CrewAI pipeline, RAG integration, and mocked LLM verification."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure src.crew initializes writable storage before importing CrewAI BaseLLM.
import src.crew  # noqa: F401
from crewai.llms.base_llm import BaseLLM
from pydantic import BaseModel, Field

from config.settings import get_settings
from data.sample_docs.generate_samples import generate_all_samples
from src.crew import (
    AccuracyReviewOutput,
    CrewGenerationResult,
    QuizOutput,
    StudyCrewRunner,
    StudyNotesOutput,
    build_accuracy_reviewer_agent,
    build_content_analyst_agent,
    build_crew_groq_llm,
    build_quiz_creator_agent,
)
from src.rag import StudyMaterialRetriever, build_faiss_index, load_and_chunk_pdfs
from tests.test_rag import DeterministicKeywordEmbeddings


class DeterministicMockCrewLLM(BaseLLM):
    """Mock CrewAI BaseLLM that returns deterministic JSON responses per task stage."""

    model: str = "mock-groq-openai/gpt-oss-120b"
    responses: list[str] = Field(default_factory=list)
    call_log: list[dict[str, Any]] = Field(default_factory=list)

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def _record_and_return(
        self,
        mode: str,
        from_agent: Any,
        response_model: type[BaseModel] | None,
    ) -> str | Any:
        idx = len(self.call_log)
        role = getattr(from_agent, "role", "unknown")
        self.call_log.append(
            {
                "call_index": idx,
                "agent_role": role,
                "has_response_model": response_model is not None,
                "mode": mode,
            }
        )
        if idx >= len(self.responses):
            raise IndexError(f"No mock response configured for call index {idx} (role={role}).")
        payload = self.responses[idx]
        if response_model is not None:
            return response_model.model_validate_json(payload)
        return payload

    def call(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        return self._record_and_return("sync", from_agent, response_model)

    async def acall(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        return self._record_and_return("async", from_agent, response_model)


def _build_mock_notes_json() -> str:
    return json.dumps(
        {
            "topic": "Deadlocks and CPU Scheduling",
            "overview": "Deadlocks require four Coffman conditions simultaneously, while CPU scheduling optimizes throughput and waiting time.",
            "sections": [
                {
                    "section_id": "NOTE-1",
                    "heading": "Four Coffman Conditions for Deadlock",
                    "explanation": "A deadlock arises only when Mutual Exclusion, Hold and Wait, No Preemption, and Circular Wait hold simultaneously.",
                    "key_points": [
                        "Mutual Exclusion: at least one non-sharable resource.",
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


def _build_initial_quiz_with_unsupported_item_json() -> str:
    return json.dumps(
        {
            "topic": "Deadlocks and CPU Scheduling",
            "mcqs": [
                {
                    "question_id": "MCQ-1",
                    "question": "Which deadlock condition is broken by imposing a global resource ordering?",
                    "options": [
                        "Mutual Exclusion",
                        "Hold and Wait",
                        "No Preemption",
                        "Circular Wait",
                    ],
                    "correct_answer": "Circular Wait",
                    "explanation": "Imposing a strict global ordering on resource types breaks Circular Wait.",
                    "source": "operating_systems_scheduling.pdf",
                    "page": 3,
                    "citation": "[operating_systems_scheduling.pdf, p. 3]",
                },
                {
                    "question_id": "MCQ-2",
                    "question": "What default GPU kernel timeout does Windows 11 enforce in Round Robin?",
                    "options": ["2 ms", "5 ms", "10 ms", "50 ms"],
                    "correct_answer": "2 ms",
                    "explanation": "Unsupported external claim not present in course PDFs.",
                    "source": "operating_systems_scheduling.pdf",
                    "page": 99,
                    "citation": "[operating_systems_scheduling.pdf, p. 99]",
                },
            ],
            "descriptive_questions": [
                {
                    "question_id": "DESC-1",
                    "question": "Explain the convoy effect in FCFS scheduling.",
                    "model_answer": "In FCFS, short CPU-bound processes wait behind one long process, inflating average waiting time.",
                    "grading_points": ["Non-preemptive FIFO order", "Short processes delayed behind long CPU burst"],
                    "source": "operating_systems_scheduling.pdf",
                    "page": 2,
                    "citation": "[operating_systems_scheduling.pdf, p. 2]",
                }
            ],
        }
    )


def _build_flagged_review_json() -> str:
    return json.dumps(
        {
            "overall_verdict": "NEEDS_REVISION",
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
                    "status": "UNSUPPORTED",
                    "citation_valid": False,
                    "answer_accurate": False,
                    "issues": [
                        "Page 99 does not exist in operating_systems_scheduling.pdf.",
                        "Windows 11 GPU kernel timeout is not mentioned in retrieved passages.",
                    ],
                    "recommended_action": "REJECT",
                    "revision_guidance": "Replace MCQ-2 with a Round Robin time quantum question grounded in p. 2.",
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
            "unsupported_or_flagged_ids": ["MCQ-2"],
        }
    )


def _build_revised_quiz_json() -> str:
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
                    "question": "What happens in Round Robin scheduling if the time quantum q is chosen too large?",
                    "options": [
                        "It triggers immediate deadlock",
                        "It degrades into FCFS",
                        "It guarantees shortest remaining time",
                        "It eliminates all context switches forever",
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
                    "model_answer": "In FCFS, short CPU-bound processes wait behind one long process, inflating average waiting time.",
                    "grading_points": ["Non-preemptive FIFO order", "Short processes delayed behind long CPU burst"],
                    "source": "operating_systems_scheduling.pdf",
                    "page": 2,
                    "citation": "[operating_systems_scheduling.pdf, p. 2]",
                }
            ],
        }
    )


def _build_approved_review_json() -> str:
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


@pytest.fixture(scope="module")
def sample_retriever() -> StudyMaterialRetriever:
    paths = generate_all_samples()
    chunks = load_and_chunk_pdfs(paths, chunk_size=650, chunk_overlap=120)
    store = build_faiss_index(chunks, embeddings=DeterministicKeywordEmbeddings())
    return StudyMaterialRetriever(store, default_top_k=4)


def test_three_distinct_agents_and_groq_llm_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    from crewai.llms.providers.openai.completion import OpenAICompletion

    monkeypatch.setenv("GROQ_API_KEY", "gsk-dummy-test-key")
    get_settings.cache_clear()
    try:
        llm = build_crew_groq_llm(api_key="gsk-dummy-test-key")
        assert isinstance(llm, OpenAICompletion)
        assert llm.provider == "openai"
        assert llm.model == "openai/gpt-oss-120b"
        assert llm.base_url == "https://api.groq.com/openai/v1"
    finally:
        get_settings.cache_clear()

    analyst = build_content_analyst_agent(llm)
    creator = build_quiz_creator_agent(llm)
    reviewer = build_accuracy_reviewer_agent(llm)

    roles = [analyst.role, creator.role, reviewer.role]
    assert roles == ["Content Analyst", "Quiz Creator", "Accuracy Reviewer"]
    assert len(set(roles)) == 3
    assert len({analyst.goal, creator.goal, reviewer.goal}) == 3
    assert analyst.llm.model == "openai/gpt-oss-120b"
    assert creator.llm.model == "openai/gpt-oss-120b"
    assert reviewer.llm.model == "openai/gpt-oss-120b"
    assert not analyst.allow_delegation
    assert not creator.allow_delegation
    assert not reviewer.allow_delegation


def test_crew_pipeline_with_rag_and_mocked_llm(sample_retriever: StudyMaterialRetriever) -> None:
    mock_llm = DeterministicMockCrewLLM(
        model="mock-groq-openai/gpt-oss-120b",
        responses=[
            _build_mock_notes_json(),
            _build_initial_quiz_with_unsupported_item_json(),
            _build_flagged_review_json(),
        ]
    )
    runner = StudyCrewRunner(retriever=sample_retriever, llm=mock_llm, verbose=False)

    result = runner.run(
        topic="Deadlocks and CPU Scheduling",
        top_k=4,
        num_mcqs=2,
        num_descriptive=1,
    )

    assert isinstance(result, CrewGenerationResult)
    assert [c["agent_role"] for c in mock_llm.call_log] == [
        "Content Analyst",
        "Quiz Creator",
        "Accuracy Reviewer",
    ]
    assert len(result.retrieved_passages) == 4
    assert isinstance(result.study_notes, StudyNotesOutput)
    assert result.study_notes.sections[0].citations == ["[operating_systems_scheduling.pdf, p. 3]"]
    assert isinstance(result.quiz, QuizOutput)
    assert len(result.quiz.mcqs) == 2
    assert len(result.quiz.mcqs[0].options) == 4
    assert len(result.quiz.descriptive_questions) == 1
    assert isinstance(result.review, AccuracyReviewOutput)
    assert result.review.overall_verdict == "NEEDS_REVISION"
    assert result.review.unsupported_or_flagged_ids == ["MCQ-2"]

    # Confirm LangGraph-compatible JSON serialization
    serialized = result.model_dump()
    assert serialized["review"]["unsupported_or_flagged_ids"] == ["MCQ-2"]


def test_crew_revision_replaces_unsupported_question(sample_retriever: StudyMaterialRetriever) -> None:
    mock_llm = DeterministicMockCrewLLM(
        model="mock-groq-openai/gpt-oss-120b",
        responses=[
            _build_mock_notes_json(),
            _build_initial_quiz_with_unsupported_item_json(),
            _build_flagged_review_json(),
            _build_mock_notes_json(),
            _build_revised_quiz_json(),
            _build_approved_review_json(),
        ]
    )
    runner = StudyCrewRunner(retriever=sample_retriever, llm=mock_llm, verbose=False)
    initial = runner.run(topic="Deadlocks and CPU Scheduling", top_k=4, num_mcqs=2, num_descriptive=1)

    passages = sample_retriever.retrieve("Deadlocks and CPU Scheduling", top_k=4)
    revised_quiz, updated_review = runner.revise_flagged_questions(
        topic="Deadlocks and CPU Scheduling",
        passages=passages,
        study_notes=initial.study_notes,
        current_quiz=initial.quiz,
        review=initial.review,
    )

    assert revised_quiz.mcqs[1].page == 2
    assert "Round Robin" in revised_quiz.mcqs[1].question
    assert updated_review.overall_verdict == "APPROVED"
    assert updated_review.unsupported_or_flagged_ids == []


def test_async_crew_execution_and_revision(
    sample_retriever: StudyMaterialRetriever,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify native async CrewAI execution (await crew.akickoff()) never calls Crew.kickoff()."""
    import asyncio
    from crewai import Crew

    def _forbid_sync_kickoff(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Synchronous Crew.kickoff() must not be called in async mode.")

    monkeypatch.setattr(Crew, "kickoff", _forbid_sync_kickoff)

    async def _run_async_flow() -> None:
        mock_llm = DeterministicMockCrewLLM(
            model="mock-groq-openai/gpt-oss-120b",
            responses=[
                _build_mock_notes_json(),
                _build_initial_quiz_with_unsupported_item_json(),
                _build_flagged_review_json(),
                _build_mock_notes_json(),
                _build_revised_quiz_json(),
                _build_approved_review_json(),
            ],
        )
        runner = StudyCrewRunner(retriever=sample_retriever, llm=mock_llm, verbose=False)
        initial = await runner.run_async(
            topic="Deadlocks and CPU Scheduling",
            top_k=4,
            num_mcqs=2,
            num_descriptive=1,
        )
        assert initial.review.overall_verdict == "NEEDS_REVISION"

        passages = sample_retriever.retrieve("Deadlocks and CPU Scheduling", top_k=4)
        revised_quiz, updated_review = await runner.revise_flagged_questions_async(
            topic="Deadlocks and CPU Scheduling",
            passages=passages,
            study_notes=initial.study_notes,
            current_quiz=initial.quiz,
            review=initial.review,
        )
        assert revised_quiz.mcqs[1].page == 2
        assert updated_review.overall_verdict == "APPROVED"
        assert len(mock_llm.call_log) == 6

    asyncio.run(_run_async_flow())


def test_sync_crew_inside_running_event_loop_colab_compat(
    sample_retriever: StudyMaterialRetriever,
) -> None:
    """Simulate Google Colab's active event loop and verify sync runner calls do not crash."""
    import asyncio

    async def _inside_running_loop() -> CrewGenerationResult:
        mock_llm = DeterministicMockCrewLLM(
            model="mock-groq-openai/gpt-oss-120b",
            responses=[
                _build_mock_notes_json(),
                _build_initial_quiz_with_unsupported_item_json(),
                _build_flagged_review_json(),
            ],
        )
        runner = StudyCrewRunner(retriever=sample_retriever, llm=mock_llm, verbose=False)
        return runner.run(topic="Deadlocks and CPU Scheduling", top_k=4, num_mcqs=2, num_descriptive=1)

    result = asyncio.run(_inside_running_loop())
    assert isinstance(result, CrewGenerationResult)
    assert result.quiz.mcqs[0].question_id == "MCQ-1"


def test_live_crewai_with_groq_if_configured() -> None:
    """Optional live Groq (openai/gpt-oss-120b) CrewAI smoke test when RUN_LIVE_GROQ_TESTS=1."""
    if os.getenv("RUN_LIVE_GROQ_TESTS") != "1":
        pytest.skip("Set RUN_LIVE_GROQ_TESTS=1 with GROQ_API_KEY and GEMINI_API_KEY to run live API tests.")
    get_settings.cache_clear()
    settings = get_settings()
    groq_key = settings.groq_api_key or os.getenv("GROQ_API_KEY", "")
    gemini_key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
    if (
        not groq_key
        or groq_key in {"your_groq_api_key_here", "dummy-test-key"}
        or not gemini_key
        or gemini_key in {"your_gemini_api_key_here", "dummy-test-key"}
    ):
        pytest.skip("GROQ_API_KEY or GEMINI_API_KEY (embeddings) not configured; skipping live CrewAI test.")

    paths = generate_all_samples()
    chunks = load_and_chunk_pdfs(paths, chunk_size=700, chunk_overlap=120)
    store = build_faiss_index(chunks)
    retriever = StudyMaterialRetriever(store, default_top_k=3)

    runner = StudyCrewRunner(retriever=retriever, verbose=False)
    result = runner.run(
        topic="Four Coffman Conditions for Deadlock",
        top_k=3,
        num_mcqs=2,
        num_descriptive=1,
    )
    assert result.study_notes.sections
    assert len(result.quiz.mcqs) == 2
    assert result.review.item_reviews
