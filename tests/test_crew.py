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
from tests.helpers import (
    DeterministicKeywordEmbeddings,
    DeterministicMockCrewLLM,
    _build_approved_review_json,
    _build_flagged_review_json,
    _build_initial_quiz_with_unsupported_item_json,
    _build_mock_notes_json,
    _build_revised_quiz_json,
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
        assert llm.max_completion_tokens == 8192
        params = llm._prepare_completion_params(messages=[{"role": "user", "content": "hi"}])
        assert params["max_completion_tokens"] == 8192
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
    assert analyst.llm.max_completion_tokens == 8192
    assert creator.llm.max_completion_tokens == 8192
    assert reviewer.llm.max_completion_tokens == 8192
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


def test_crew_length_limit_triggers_single_concise_retry(
    sample_retriever: StudyMaterialRetriever,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify LengthFinishReasonError triggers a single concise retry and recovers cleanly."""
    from types import SimpleNamespace
    from crewai import Crew
    from openai import LengthFinishReasonError

    original_akickoff = Crew.akickoff
    attempt_counter = {"count": 0}
    seen_descriptions: list[str] = []

    async def _fail_once_on_length(self: Crew, *args: object, **kwargs: object) -> object:
        attempt_counter["count"] += 1
        seen_descriptions.append(self.tasks[0].description)
        if attempt_counter["count"] == 1:
            raise LengthFinishReasonError(
                completion=SimpleNamespace(usage=SimpleNamespace(completion_tokens=3072))  # type: ignore[arg-type]
            )
        return await original_akickoff(self, *args, **kwargs)

    monkeypatch.setattr(Crew, "akickoff", _fail_once_on_length)

    mock_llm = DeterministicMockCrewLLM(
        model="mock-groq-openai/gpt-oss-120b",
        responses=[
            _build_mock_notes_json(),
            _build_initial_quiz_with_unsupported_item_json(),
            _build_flagged_review_json(),
        ],
    )
    runner = StudyCrewRunner(retriever=sample_retriever, llm=mock_llm, verbose=False)
    result = runner.run(topic="Deadlocks and CPU Scheduling", top_k=4, num_mcqs=2, num_descriptive=1)

    assert attempt_counter["count"] == 2
    assert "LENGTH-LIMIT RETRY" not in seen_descriptions[0]
    assert "LENGTH-LIMIT RETRY" in seen_descriptions[1]
    assert isinstance(result, CrewGenerationResult)
    assert len(result.quiz.mcqs) == 2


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
