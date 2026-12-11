"""Shared LangGraph workflow state and HITL decision/conflict schemas."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

ApprovalStatus = Literal["PENDING", "APPROVED", "REJECTED", "REVISION_REQUESTED"]
TeacherAction = Literal["approve", "reject", "revise"]


class ConflictItem(BaseModel):
    """Represents a disagreement or unsupported-content flag between CrewAI and A2A."""

    item_id: str
    item_type: Literal["note_section", "mcq", "descriptive", "unknown"] = "unknown"
    conflict_type: Literal["VERDICT_DISAGREEMENT", "BOTH_FLAGGED"]
    crew_status: str
    a2a_status: str
    crew_issues: list[str] = Field(default_factory=list)
    a2a_reasoning: str = ""
    relevant_sources: list[str] = Field(default_factory=list)
    fixable: bool = True
    resolution_status: Literal[
        "NEEDS_AUTO_REVISION",
        "ESCALATED_TO_TEACHER",
        "RESOLVED",
    ] = "NEEDS_AUTO_REVISION"


class TeacherReviewDecision(BaseModel):
    """Structured Human-in-the-Loop teacher decision submitted to resume LangGraph."""

    action: TeacherAction
    teacher_name: str = "Course Instructor"
    feedback: str = ""
    target_item_ids: list[str] = Field(
        default_factory=list,
        description="Optional item IDs to focus on when action='revise', or exclude if rejected.",
    )


class StudyWorkflowState(TypedDict, total=False):
    """Shared LangGraph state flowing across RAG, CrewAI, A2A, conflict resolution, and HITL."""

    run_id: str
    uploaded_documents: list[str]
    topic: str
    top_k: int
    num_mcqs: int
    num_descriptive: int
    max_revisions: int

    # Phase 1 RAG
    retrieved_passages: list[dict[str, Any]]
    formatted_context: str

    # Phase 2 CrewAI
    study_notes: dict[str, Any]
    quiz: dict[str, Any]
    crew_review: dict[str, Any]

    # Phase 3 A2A Specialist
    a2a_verdict: dict[str, Any]

    # Phase 4 Conflict Resolution & HITL
    conflicts: list[dict[str, Any]]
    has_unresolved_conflicts: bool
    revision_attempts: int
    needs_auto_revision: bool
    teacher_decision: dict[str, Any]
    teacher_approval_status: ApprovalStatus
    final_output: dict[str, Any]

    # Execution trace for auditability & UI progress
    node_trace: list[str]
