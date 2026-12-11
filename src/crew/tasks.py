"""CrewAI task definitions for study notes, quiz creation, accuracy review, and revision."""

from __future__ import annotations

from crewai import Agent, Task

from src.crew.models import AccuracyReviewOutput, QuizOutput, StudyNotesOutput

_CONCISE_GUIDANCE = (
    "Keep every field concise (1-2 crisp sentences per explanation or bullet) "
    "so the complete JSON response fits cleanly without truncation."
)
_CONCISE_RETRY_GUIDANCE = (
    "LENGTH-LIMIT RETRY: Be ultra-concise (1 short sentence per explanation, key point, "
    "or issue; brief key_points; no redundant prose) so the complete JSON is never truncated."
)


def _brevity_note(concise_retry: bool) -> str:
    return _CONCISE_RETRY_GUIDANCE if concise_retry else _CONCISE_GUIDANCE


def create_study_notes_task(
    agent: Agent,
    topic: str,
    formatted_context: str,
    *,
    concise_retry: bool = False,
) -> Task:
    """Task 1: Synthesize grounded, cited study notes from retrieved passages."""
    return Task(
        description=(
            f"Create structured study notes for '{topic}' using ONLY the Retrieved Passages.\n"
            "RULES:\n"
            "- No external facts, formulas, dates, or examples.\n"
            "- Assign section_ids NOTE-1, NOTE-2, ... (2-4 focused sections).\n"
            "- Include exact '[filename, p. N]' citations matching passage headers.\n"
            f"- {_brevity_note(concise_retry)}\n\n"
            f"RETRIEVED PASSAGES:\n{formatted_context}"
        ),
        expected_output=(
            "Concise valid StudyNotesOutput JSON with topic, overview, cited sections "
            "(NOTE-1..), and cited key_terms."
        ),
        agent=agent,
        output_pydantic=StudyNotesOutput,
    )


def create_quiz_generation_task(
    agent: Agent,
    topic: str,
    formatted_context: str,
    notes_task: Task,
    num_mcqs: int = 4,
    num_descriptive: int = 2,
    *,
    concise_retry: bool = False,
) -> Task:
    """Task 2: Generate MCQs and descriptive questions grounded in retrieved passages."""
    return Task(
        description=(
            f"Generate {num_mcqs} MCQs and {num_descriptive} descriptive questions for '{topic}' "
            "using ONLY the Retrieved Passages and study notes.\n"
            "RULES:\n"
            "- MCQs: question_id 'MCQ-1'.., 4 distinct concise options, verbatim correct_answer, "
            "short explanation, source, 1-indexed int page, citation '[filename, p. N]'.\n"
            "- Descriptive: question_id 'DESC-1'.., question, concise model_answer, "
            "2-3 short grading_points, source, 1-indexed int page, citation.\n"
            "- Omit any claim not directly verifiable in the passages.\n"
            f"- {_brevity_note(concise_retry)}\n\n"
            f"RETRIEVED PASSAGES:\n{formatted_context}"
        ),
        expected_output=(
            f"Concise valid QuizOutput JSON with {num_mcqs} MCQs and "
            f"{num_descriptive} descriptive_questions and exact citations."
        ),
        agent=agent,
        context=[notes_task],
        output_pydantic=QuizOutput,
    )


def create_accuracy_review_task(
    agent: Agent,
    topic: str,
    formatted_context: str,
    notes_task: Task,
    quiz_task: Task,
    *,
    concise_retry: bool = False,
) -> Task:
    """Task 3: Audit notes and quiz items for factual support and valid citations."""
    return Task(
        description=(
            f"Audit all study-note sections (NOTE-*) and questions (MCQ-*, DESC-*) for '{topic}' "
            "against the Retrieved Passages.\n"
            "CRITERIA:\n"
            "- status: SUPPORTED, PARTIALLY_SUPPORTED, or UNSUPPORTED.\n"
            "- Verify citation_valid (filename+page exist and support item) and answer_accurate.\n"
            "- recommended_action: KEEP, REVISE, or REJECT.\n"
            "- List every non-SUPPORTED or invalid item_id in unsupported_or_flagged_ids.\n"
            "- overall_verdict: 'NEEDS_REVISION' if unsupported_or_flagged_ids is non-empty, else 'APPROVED'.\n"
            f"- {_brevity_note(concise_retry)}\n\n"
            f"RETRIEVED PASSAGES:\n{formatted_context}"
        ),
        expected_output="Concise valid AccuracyReviewOutput JSON auditing every item.",
        agent=agent,
        context=[notes_task, quiz_task],
        output_pydantic=AccuracyReviewOutput,
    )


def create_quiz_revision_task(
    agent: Agent,
    topic: str,
    formatted_context: str,
    current_quiz_json: str,
    review_json: str,
    *,
    concise_retry: bool = False,
) -> Task:
    """Revision task: Regenerate or fix flagged/unsupported questions using reviewer feedback."""
    return Task(
        description=(
            f"Revise the quiz for '{topic}' using Reviewer feedback and Retrieved Passages.\n"
            "RULES:\n"
            "- Keep KEEP items unchanged; rewrite/replace REVISE or REJECT items so all fields "
            "are 100% supported with valid source, page, and '[filename, p. N]' citation.\n"
            "- Preserve sequential question_ids (MCQ-1.., DESC-1..).\n"
            f"- {_brevity_note(concise_retry)}\n\n"
            f"CURRENT QUIZ:\n{current_quiz_json}\n\n"
            f"REVIEW FEEDBACK:\n{review_json}\n\n"
            f"RETRIEVED PASSAGES:\n{formatted_context}"
        ),
        expected_output="Concise valid QuizOutput JSON with all items grounded and cited.",
        agent=agent,
        output_pydantic=QuizOutput,
    )
