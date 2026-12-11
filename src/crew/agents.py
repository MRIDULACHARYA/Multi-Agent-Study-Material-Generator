"""Definitions for the three distinct CrewAI agents."""

from __future__ import annotations

import os
from typing import Any, Optional

from crewai import LLM, Agent

from config.settings import get_settings
from src.llm.gemini_factory import get_crewai_gemini_model_id


def build_crew_gemini_llm(
    model: Optional[str] = None,
    temperature: float = 0.2,
    api_key: Optional[str] = None,
) -> LLM:
    """Create a CrewAI LLM instance backed by Gemini 3.5 Flash-Lite via existing config/factory."""
    settings = get_settings()
    resolved_key = api_key or settings.require_gemini_key()
    if api_key is None:
        os.environ.setdefault("GEMINI_API_KEY", resolved_key)
        os.environ.setdefault("GOOGLE_API_KEY", resolved_key)

    return LLM(
        model=get_crewai_gemini_model_id(model),
        api_key=resolved_key,
        temperature=temperature,
    )


def build_content_analyst_agent(llm: Any, verbose: bool = False) -> Agent:
    """Agent 1: Content Analyst that synthesizes cited study notes from RAG passages."""
    return Agent(
        role="Content Analyst",
        goal=(
            "Analyze retrieved course passages and synthesize clear, structured, "
            "easy-to-understand study notes with accurate source filename and page citations, "
            "without ever introducing unsupported information."
        ),
        backstory=(
            "You are a meticulous academic curriculum analyst. You read retrieved textbook "
            "and lecture handouts carefully, organize key ideas into logical study sections, "
            "define essential terms, and attach exact '[filename, p. N]' citations to every claim."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=verbose,
    )


def build_quiz_creator_agent(llm: Any, verbose: bool = False) -> Agent:
    """Agent 2: Quiz Creator that authors grounded MCQs and descriptive questions."""
    return Agent(
        role="Quiz Creator",
        goal=(
            "Generate rigorous 4-option MCQs (with correct answers and explanations) and "
            "descriptive questions (with model answers and grading points) strictly from the "
            "retrieved course material, attaching exact source and page citations to every question."
        ),
        backstory=(
            "You are an experienced university assessment designer. You craft unambiguous "
            "multiple-choice questions with plausible distractors and thought-provoking "
            "descriptive questions whose answers are 100% verifiable from the provided passages."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=verbose,
    )


def build_accuracy_reviewer_agent(llm: Any, verbose: bool = False) -> Agent:
    """Agent 3: Accuracy Reviewer that verifies claims, answers, and citations."""
    return Agent(
        role="Accuracy Reviewer",
        goal=(
            "Audit all generated study notes and quiz questions against the retrieved passages, "
            "classify every item as SUPPORTED, PARTIALLY_SUPPORTED, or UNSUPPORTED, flag "
            "incorrect answers or missing/inaccurate citations, and recommend KEEP, REVISE, or REJECT."
        ),
        backstory=(
            "You are a strict academic quality auditor and fact-checker. You compare every "
            "note section, MCQ option, correct answer, explanation, and descriptive model answer "
            "directly against the source text, ensuring zero hallucinations reach students or teachers."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=verbose,
    )
