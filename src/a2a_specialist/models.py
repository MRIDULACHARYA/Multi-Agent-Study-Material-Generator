"""Pydantic contracts for A2A specialist verification requests and responses."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

A2AVerdictStatus = Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]
A2AAction = Literal["KEEP", "REVISE", "REJECT"]


class A2AVerificationRequest(BaseModel):
    """Payload sent over A2A to the independent verification specialist."""

    topic: str
    passages: list[dict[str, Any]] = Field(default_factory=list)
    study_notes: dict[str, Any] = Field(default_factory=dict)
    quiz: dict[str, Any] = Field(default_factory=dict)
    crew_review: Optional[dict[str, Any]] = None
    verification_mode: Literal["auto", "gemini", "heuristic"] = "auto"


class A2AItemVerdict(BaseModel):
    """Independent specialist grounding and accuracy verdict for a single item."""

    item_id: str
    item_type: Literal["note_section", "mcq", "descriptive"]
    verdict: A2AVerdictStatus
    citation_valid: bool
    answer_accurate: bool
    relevant_sources: list[str] = Field(default_factory=list)
    supporting_evidence: str = ""
    reasoning: str
    recommended_action: A2AAction


class A2AVerificationResponse(BaseModel):
    """Structured verification report returned by the A2A specialist."""

    specialist_name: str = "Academic Evidence & Citation Specialist"
    protocol: str = "A2A"
    mode_used: Literal["gemini", "heuristic"] = "heuristic"
    overall_status: Literal["APPROVED", "NEEDS_REVISION"]
    item_verdicts: list[A2AItemVerdict] = Field(default_factory=list)
    flagged_item_ids: list[str] = Field(default_factory=list)
    summary: str = ""
