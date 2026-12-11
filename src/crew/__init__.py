"""CrewAI multi-agent system: Content Analyst, Quiz Creator, and Accuracy Reviewer."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _ensure_writable_crewai_environment() -> None:
    """Ensure CrewAI credential/storage directories are writable and telemetry is opt-out safe."""
    os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")

    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        needs_fallback = True
        if local_app_data:
            probe_dir = Path(local_app_data) / "crewai" / "credentials"
            try:
                probe_dir.mkdir(parents=True, exist_ok=True)
                probe_file = probe_dir / ".write_probe"
                probe_file.write_text("ok", encoding="utf-8")
                probe_file.unlink(missing_ok=True)
                needs_fallback = False
            except OSError:
                needs_fallback = True

        if needs_fallback:
            cache_dir = Path(__file__).resolve().parent.parent.parent / ".crewai_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            os.environ["LOCALAPPDATA"] = str(cache_dir)


_ensure_writable_crewai_environment()

from src.crew.agents import (
    build_accuracy_reviewer_agent,
    build_content_analyst_agent,
    build_crew_gemini_llm,
    build_quiz_creator_agent,
)
from src.crew.crew_runner import StudyCrewRunner
from src.crew.models import (
    AccuracyReviewOutput,
    CrewGenerationResult,
    DescriptiveQuestionItem,
    ItemReview,
    KeyTerm,
    MCQItem,
    QuizOutput,
    StudyNoteSection,
    StudyNotesOutput,
)

__all__ = [
    "AccuracyReviewOutput",
    "CrewGenerationResult",
    "DescriptiveQuestionItem",
    "ItemReview",
    "KeyTerm",
    "MCQItem",
    "QuizOutput",
    "StudyCrewRunner",
    "StudyNoteSection",
    "StudyNotesOutput",
    "build_accuracy_reviewer_agent",
    "build_content_analyst_agent",
    "build_crew_gemini_llm",
    "build_quiz_creator_agent",
]
