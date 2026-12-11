"""CrewAI task definitions for study notes, quiz creation, accuracy review, and revision."""

from __future__ import annotations

from crewai import Agent, Task

from src.crew.models import AccuracyReviewOutput, QuizOutput, StudyNotesOutput


def create_study_notes_task(
    agent: Agent,
    topic: str,
    formatted_context: str,
) -> Task:
    """Task 1: Synthesize grounded, cited study notes from retrieved passages."""
    return Task(
        description=(
            f"Analyze the retrieved course passages for the topic '{topic}' and produce "
            "structured, student-friendly study notes.\n\n"
            "STRICT GROUNDING RULES:\n"
            "1. Use ONLY facts explicitly present in the Retrieved Passages below.\n"
            "2. Never invent external facts, formulas, dates, or examples.\n"
            "3. Every section must include exact citations in the format '[filename, p. N]' "
            "matching the passage headers.\n"
            "4. Assign sequential section_ids such as NOTE-1, NOTE-2, etc.\n\n"
            f"RETRIEVED PASSAGES:\n{formatted_context}"
        ),
        expected_output=(
            "A valid StudyNotesOutput JSON object containing topic, overview, "
            "cited sections (NOTE-1, NOTE-2, ...), and cited key_terms."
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
) -> Task:
    """Task 2: Generate MCQs and descriptive questions grounded in retrieved passages."""
    return Task(
        description=(
            f"Using ONLY the Retrieved Passages below and the Content Analyst's study notes "
            f"for '{topic}', generate {num_mcqs} multiple-choice questions (MCQs) and "
            f"{num_descriptive} descriptive questions.\n\n"
            "STRICT RULES:\n"
            "1. Each MCQ must have question_id ('MCQ-1', 'MCQ-2', ...), exactly 4 distinct options, "
            "correct_answer (matching one of the 4 options verbatim), a grounded explanation, "
            "source filename, 1-indexed integer page, and citation '[filename, p. N]'.\n"
            "2. Each descriptive question must have question_id ('DESC-1', ...), question, "
            "model_answer, grading_points, source filename, 1-indexed integer page, and citation.\n"
            "3. Do NOT include any question whose answer cannot be verified directly from the passages.\n\n"
            f"RETRIEVED PASSAGES:\n{formatted_context}"
        ),
        expected_output=(
            f"A valid QuizOutput JSON object containing {num_mcqs} MCQs and "
            f"{num_descriptive} descriptive_questions with source and page citations."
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
) -> Task:
    """Task 3: Audit notes and quiz items for factual support and valid citations."""
    return Task(
        description=(
            f"Audit the Content Analyst's study notes and the Quiz Creator's questions for "
            f"'{topic}' against the Retrieved Passages below.\n\n"
            "AUDIT CRITERIA:\n"
            "1. Evaluate every study-note section (NOTE-*) and every question (MCQ-*, DESC-*).\n"
            "2. Classify each item's status strictly as SUPPORTED, PARTIALLY_SUPPORTED, or UNSUPPORTED.\n"
            "3. Check whether citation_valid is true (source filename and page exist in passages "
            "and actually support the item) and answer_accurate is true.\n"
            "4. Set recommended_action to KEEP (if SUPPORTED and valid), REVISE (if fixable), "
            "or REJECT (if unsupported or contradicted).\n"
            "5. Populate unsupported_or_flagged_ids with all item_ids that are NOT SUPPORTED "
            "or have citation_valid=false or answer_accurate=false.\n"
            "6. Set overall_verdict to 'NEEDS_REVISION' if unsupported_or_flagged_ids is non-empty, "
            "otherwise 'APPROVED'.\n\n"
            f"RETRIEVED PASSAGES:\n{formatted_context}"
        ),
        expected_output=(
            "A valid AccuracyReviewOutput JSON object auditing every note section and question."
        ),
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
) -> Task:
    """Revision task: Regenerate or fix flagged/unsupported questions using reviewer feedback."""
    return Task(
        description=(
            f"Revise the quiz for '{topic}' based strictly on the Accuracy Reviewer's feedback "
            "and the Retrieved Passages.\n\n"
            "REVISION RULES:\n"
            "1. Keep all items marked KEEP unchanged.\n"
            "2. For every item marked REVISE or REJECT, rewrite or replace it so that the question, "
            "options, correct_answer/model_answer, explanation, source, page, and citation are "
            "100% supported by the Retrieved Passages.\n"
            "3. Preserve sequential question_ids (MCQ-1.., DESC-1..).\n\n"
            f"CURRENT QUIZ:\n{current_quiz_json}\n\n"
            f"REVIEW FEEDBACK:\n{review_json}\n\n"
            f"RETRIEVED PASSAGES:\n{formatted_context}"
        ),
        expected_output="A revised, valid QuizOutput JSON object with all items grounded and cited.",
        agent=agent,
        output_pydantic=QuizOutput,
    )
