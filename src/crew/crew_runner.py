"""CrewAI orchestration runner integrating Phase 1 RAG retrieval with 3 specialist agents."""

from __future__ import annotations

import json
import re
from typing import Any, Optional, TypeVar

from crewai import Crew, Process, Task
from pydantic import BaseModel

from src.crew.agents import (
    build_accuracy_reviewer_agent,
    build_content_analyst_agent,
    build_crew_gemini_llm,
    build_quiz_creator_agent,
)
from src.crew.models import (
    AccuracyReviewOutput,
    CrewGenerationResult,
    QuizOutput,
    StudyNotesOutput,
)
from src.crew.tasks import (
    create_accuracy_review_task,
    create_quiz_generation_task,
    create_quiz_revision_task,
    create_study_notes_task,
)
from src.rag.retriever import RetrievedPassage, StudyMaterialRetriever

ModelT = TypeVar("ModelT", bound=BaseModel)


def _strip_json_fences(raw_text: str) -> str:
    """Strip markdown code fences and isolate the outermost JSON object."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
    if brace_match:
        return brace_match.group(1).strip()
    return cleaned


def _extract_task_model(task: Task, model_cls: type[ModelT]) -> ModelT:
    """Extract and validate a Pydantic output model from a completed CrewAI Task."""
    output = task.output
    if output is None:
        raise RuntimeError(f"CrewAI task '{task.description[:40]}...' produced no output.")

    if isinstance(output.pydantic, model_cls):
        return output.pydantic
    if isinstance(output.pydantic, BaseModel):
        return model_cls.model_validate(output.pydantic.model_dump())

    if getattr(output, "json_dict", None):
        return model_cls.model_validate(output.json_dict)

    raw_json = _strip_json_fences(output.raw or "")
    try:
        return model_cls.model_validate_json(raw_json)
    except Exception as exc:
        raise ValueError(
            f"Failed to parse {model_cls.__name__} from CrewAI output: {exc}\nRaw output:\n{output.raw}"
        ) from exc


class StudyCrewRunner:
    """Coordinates Content Analyst, Quiz Creator, and Accuracy Reviewer via CrewAI."""

    def __init__(
        self,
        retriever: Optional[StudyMaterialRetriever] = None,
        llm: Optional[Any] = None,
        verbose: bool = False,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.verbose = verbose

    def _get_llm(self) -> Any:
        if self.llm is not None:
            return self.llm
        return build_crew_gemini_llm()

    def run_from_passages(
        self,
        topic: str,
        passages: list[RetrievedPassage],
        num_mcqs: int = 4,
        num_descriptive: int = 2,
    ) -> CrewGenerationResult:
        """Execute the 3-agent CrewAI pipeline over pre-retrieved RAG passages."""
        clean_topic = topic.strip()
        if not clean_topic:
            raise ValueError("Topic must not be empty.")
        if not passages:
            raise ValueError("At least one RetrievedPassage is required.")

        formatted_context = StudyMaterialRetriever.format_context(passages)
        llm = self._get_llm()

        content_analyst = build_content_analyst_agent(llm=llm, verbose=self.verbose)
        quiz_creator = build_quiz_creator_agent(llm=llm, verbose=self.verbose)
        accuracy_reviewer = build_accuracy_reviewer_agent(llm=llm, verbose=self.verbose)

        notes_task = create_study_notes_task(
            agent=content_analyst,
            topic=clean_topic,
            formatted_context=formatted_context,
        )
        quiz_task = create_quiz_generation_task(
            agent=quiz_creator,
            topic=clean_topic,
            formatted_context=formatted_context,
            notes_task=notes_task,
            num_mcqs=num_mcqs,
            num_descriptive=num_descriptive,
        )
        review_task = create_accuracy_review_task(
            agent=accuracy_reviewer,
            topic=clean_topic,
            formatted_context=formatted_context,
            notes_task=notes_task,
            quiz_task=quiz_task,
        )

        crew = Crew(
            agents=[content_analyst, quiz_creator, accuracy_reviewer],
            tasks=[notes_task, quiz_task, review_task],
            process=Process.sequential,
            verbose=self.verbose,
        )
        crew.kickoff()

        study_notes = _extract_task_model(notes_task, StudyNotesOutput)
        quiz = _extract_task_model(quiz_task, QuizOutput)
        review = _extract_task_model(review_task, AccuracyReviewOutput)

        return CrewGenerationResult(
            topic=clean_topic,
            retrieved_passages=[p.model_dump() for p in passages],
            formatted_context=formatted_context,
            study_notes=study_notes,
            quiz=quiz,
            review=review,
        )

    def run(
        self,
        topic: str,
        top_k: Optional[int] = None,
        num_mcqs: int = 4,
        num_descriptive: int = 2,
    ) -> CrewGenerationResult:
        """Retrieve relevant passages via FAISS RAG and execute the 3-agent CrewAI pipeline."""
        if self.retriever is None:
            raise ValueError(
                "StudyMaterialRetriever is required to call run(). "
                "Provide retriever=... or call run_from_passages()."
            )
        passages = self.retriever.retrieve(topic, top_k=top_k)
        return self.run_from_passages(
            topic=topic,
            passages=passages,
            num_mcqs=num_mcqs,
            num_descriptive=num_descriptive,
        )

    def revise_flagged_questions(
        self,
        topic: str,
        passages: list[RetrievedPassage],
        study_notes: StudyNotesOutput,
        current_quiz: QuizOutput,
        review: AccuracyReviewOutput,
    ) -> tuple[QuizOutput, AccuracyReviewOutput]:
        """Regenerate flagged/unsupported quiz questions and re-run the Accuracy Reviewer."""
        if not passages:
            raise ValueError("Passages are required for revision.")

        formatted_context = StudyMaterialRetriever.format_context(passages)
        llm = self._get_llm()

        quiz_creator = build_quiz_creator_agent(llm=llm, verbose=self.verbose)
        accuracy_reviewer = build_accuracy_reviewer_agent(llm=llm, verbose=self.verbose)

        revision_task = create_quiz_revision_task(
            agent=quiz_creator,
            topic=topic,
            formatted_context=formatted_context,
            current_quiz_json=current_quiz.model_dump_json(indent=2),
            review_json=review.model_dump_json(indent=2),
        )

        # Anchor notes context for the Accuracy Reviewer using a lightweight synthetic context string.
        notes_summary_task = Task(
            description=(
                f"Confirm the existing study notes for '{topic}' as baseline reference:\n"
                f"{study_notes.model_dump_json()}"
            ),
            expected_output="Valid StudyNotesOutput JSON.",
            agent=build_content_analyst_agent(llm=llm, verbose=self.verbose),
            output_pydantic=StudyNotesOutput,
        )
        re_review_task = create_accuracy_review_task(
            agent=accuracy_reviewer,
            topic=topic,
            formatted_context=formatted_context,
            notes_task=notes_summary_task,
            quiz_task=revision_task,
        )

        crew = Crew(
            agents=[notes_summary_task.agent, quiz_creator, accuracy_reviewer],
            tasks=[notes_summary_task, revision_task, re_review_task],
            process=Process.sequential,
            verbose=self.verbose,
        )
        crew.kickoff()

        revised_quiz = _extract_task_model(revision_task, QuizOutput)
        updated_review = _extract_task_model(re_review_task, AccuracyReviewOutput)
        return revised_quiz, updated_review
