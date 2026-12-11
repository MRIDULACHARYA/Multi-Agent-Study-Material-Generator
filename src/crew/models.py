"""Structured Pydantic schemas for CrewAI study notes, quizzes, and accuracy reviews."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

SupportStatus = Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]
ReviewAction = Literal["KEEP", "REVISE", "REJECT"]


class KeyTerm(BaseModel):
    """Glossary term extracted from course passages with citation."""

    term: str
    definition: str
    citation: str


class StudyNoteSection(BaseModel):
    """Structured study-note section grounded in retrieved PDF passages."""

    section_id: str = Field(description="Short identifier such as NOTE-1.")
    heading: str
    explanation: str
    key_points: list[str] = Field(default_factory=list)
    citations: list[str] = Field(
        default_factory=list,
        description="Source and page citations like '[file.pdf, p. 2]'.",
    )


class StudyNotesOutput(BaseModel):
    """Complete structured output produced by the Content Analyst agent."""

    topic: str
    overview: str
    sections: list[StudyNoteSection] = Field(default_factory=list)
    key_terms: list[KeyTerm] = Field(default_factory=list)


class MCQItem(BaseModel):
    """Single four-option multiple-choice question with explanation and citation."""

    question_id: str = Field(description="Unique identifier such as MCQ-1.")
    question: str
    options: list[str] = Field(min_length=4, max_length=4)
    correct_answer: str = Field(description="Exact text of the correct option.")
    explanation: str
    source: str
    page: int = Field(ge=1)
    citation: str

    @field_validator("options")
    @classmethod
    def _validate_four_non_empty_options(cls, value: list[str]) -> list[str]:
        cleaned = [opt.strip() for opt in value if opt and opt.strip()]
        if len(cleaned) != 4:
            raise ValueError("Each MCQ must contain exactly 4 non-empty options.")
        return cleaned


class DescriptiveQuestionItem(BaseModel):
    """Open-ended descriptive question with model answer, rubric, and citation."""

    question_id: str = Field(description="Unique identifier such as DESC-1.")
    question: str
    model_answer: str
    grading_points: list[str] = Field(default_factory=list)
    source: str
    page: int = Field(ge=1)
    citation: str


class QuizOutput(BaseModel):
    """Complete assessment package produced by the Quiz Creator agent."""

    topic: str
    mcqs: list[MCQItem] = Field(default_factory=list)
    descriptive_questions: list[DescriptiveQuestionItem] = Field(default_factory=list)


class ItemReview(BaseModel):
    """Accuracy audit entry for a single note section or quiz question."""

    item_id: str
    item_type: Literal["note_section", "mcq", "descriptive"]
    status: SupportStatus
    citation_valid: bool
    answer_accurate: bool
    issues: list[str] = Field(default_factory=list)
    recommended_action: ReviewAction
    revision_guidance: str = ""


class AccuracyReviewOutput(BaseModel):
    """Audit report produced by the Accuracy Reviewer agent."""

    overall_verdict: Literal["APPROVED", "NEEDS_REVISION"]
    study_notes_status: SupportStatus
    study_notes_issues: list[str] = Field(default_factory=list)
    item_reviews: list[ItemReview] = Field(default_factory=list)
    unsupported_or_flagged_ids: list[str] = Field(default_factory=list)


class CrewGenerationResult(BaseModel):
    """Serializable multi-agent bundle ready for LangGraph shared state."""

    topic: str
    retrieved_passages: list[dict[str, Any]]
    formatted_context: str
    study_notes: StudyNotesOutput
    quiz: QuizOutput
    review: AccuracyReviewOutput
