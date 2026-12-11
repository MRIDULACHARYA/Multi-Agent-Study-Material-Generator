"""Definitions for the three distinct CrewAI agents."""

from __future__ import annotations

from typing import Any, Optional

from crewai import LLM, Agent

from src.llm.groq_factory import get_groq_llm_config


def build_crew_groq_llm(
    model: Optional[str] = None,
    temperature: float = 0.2,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    max_completion_tokens: Optional[int] = None,
) -> LLM:
    """Create a CrewAI LLM instance backed by Groq's OpenAI-compatible API."""
    llm_config = get_groq_llm_config(
        model=model,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
        max_completion_tokens=max_completion_tokens,
    )
    return LLM(**llm_config)


def build_content_analyst_agent(llm: Any, verbose: bool = False) -> Agent:
    """Agent 1: Content Analyst that synthesizes cited study notes from RAG passages."""
    return Agent(
        role="Content Analyst",
        goal=(
            "Synthesize concise, structured study notes strictly from retrieved passages "
            "with exact '[filename, p. N]' citations and zero unsupported facts."
        ),
        backstory=(
            "You are a precise academic curriculum analyst who distills passages into "
            "concise cited study sections and key terms without filler."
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
            "Generate grounded 4-option MCQs and descriptive questions strictly from "
            "retrieved passages with concise explanations and '[filename, p. N]' citations."
        ),
        backstory=(
            "You are a concise university assessment designer who writes unambiguous "
            "questions whose answers and explanations are 100% verifiable from source text."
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
            "Audit study notes and quiz items against retrieved passages, classify each as "
            "SUPPORTED, PARTIALLY_SUPPORTED, or UNSUPPORTED, and recommend KEEP, REVISE, or REJECT."
        ),
        backstory=(
            "You are a strict academic auditor who checks claims, answers, and citations "
            "directly against source passages with crisp, non-verbose verdicts."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=verbose,
    )
