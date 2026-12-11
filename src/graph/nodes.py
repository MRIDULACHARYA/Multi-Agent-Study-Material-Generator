"""LangGraph node implementations coordinating RAG, CrewAI, A2A, conflict resolution, and HITL."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine
import uuid

from langgraph.types import interrupt

from src.a2a_specialist.client import A2ASpecialistClient
from src.a2a_specialist.models import A2AVerificationRequest, A2AVerificationResponse
from src.crew.crew_runner import StudyCrewRunner
from src.crew.models import AccuracyReviewOutput, ItemReview, QuizOutput, StudyNotesOutput
from src.graph.state import ConflictItem, StudyWorkflowState, TeacherReviewDecision
from src.rag.retriever import RetrievedPassage, StudyMaterialRetriever


def _append_trace(state: StudyWorkflowState, node_name: str) -> list[str]:
    return [*state.get("node_trace", []), node_name]


def _collect_citations(study_notes: dict[str, Any], quiz: dict[str, Any]) -> list[str]:
    """Gather all unique source/page citations across study notes and quiz items."""
    citations: list[str] = []
    seen: set[str] = set()

    def _add(cit: str) -> None:
        clean = cit.strip()
        if clean and clean not in seen:
            seen.add(clean)
            citations.append(clean)

    for sec in study_notes.get("sections", []):
        for cit in sec.get("citations", []):
            _add(str(cit))
    for term in study_notes.get("key_terms", []):
        _add(str(term.get("citation", "")))
    for mcq in quiz.get("mcqs", []):
        _add(str(mcq.get("citation", "")))
    for desc in quiz.get("descriptive_questions", []):
        _add(str(desc.get("citation", "")))

    return citations


def detect_and_evaluate_conflicts(
    crew_review: dict[str, Any],
    a2a_verdict: dict[str, Any],
    revision_attempts: int,
    max_revisions: int,
) -> tuple[list[ConflictItem], bool, bool]:
    """Compare CrewAI and A2A Specialist verdicts to detect conflicts and unsupported items.

    Returns:
        (conflicts, needs_auto_revision, has_unresolved_conflicts)
    """
    crew_by_id: dict[str, dict[str, Any]] = {
        str(item.get("item_id")): item
        for item in crew_review.get("item_reviews", [])
        if item.get("item_id")
    }
    a2a_by_id: dict[str, dict[str, Any]] = {
        str(item.get("item_id")): item
        for item in a2a_verdict.get("item_verdicts", [])
        if item.get("item_id")
    }

    all_ids: list[str] = []
    for item_id in [*crew_by_id.keys(), *a2a_by_id.keys()]:
        if item_id not in all_ids:
            all_ids.append(item_id)

    conflicts: list[ConflictItem] = []
    can_auto_retry = revision_attempts < max_revisions
    has_fixable_question_issue = False

    for item_id in all_ids:
        c_item = crew_by_id.get(item_id, {})
        a_item = a2a_by_id.get(item_id, {})

        crew_status = str(c_item.get("status", "MISSING"))
        a2a_status = str(a_item.get("verdict", "MISSING"))
        item_type = str(a_item.get("item_type") or c_item.get("item_type") or "unknown")

        if crew_status == "SUPPORTED" and a2a_status == "SUPPORTED":
            continue

        conflict_type = "VERDICT_DISAGREEMENT" if crew_status != a2a_status else "BOTH_FLAGGED"
        is_question = item_type in {"mcq", "descriptive"}
        # Questions flagged as unsupported or partially supported are fixable via CrewAI revision
        # until the maximum retry cap is reached.
        fixable = is_question and can_auto_retry
        if fixable:
            has_fixable_question_issue = True

        resolution_status = "NEEDS_AUTO_REVISION" if fixable else "ESCALATED_TO_TEACHER"
        conflicts.append(
            ConflictItem(
                item_id=item_id,
                item_type=item_type if item_type in {"note_section", "mcq", "descriptive"} else "unknown",
                conflict_type=conflict_type,  # type: ignore[arg-type]
                crew_status=crew_status,
                a2a_status=a2a_status,
                crew_issues=list(c_item.get("issues", [])),
                a2a_reasoning=str(a_item.get("reasoning", "")),
                relevant_sources=list(a_item.get("relevant_sources", [])),
                fixable=fixable,
                resolution_status=resolution_status,  # type: ignore[arg-type]
            )
        )

    needs_auto_revision = bool(conflicts) and has_fixable_question_issue and can_auto_retry
    has_unresolved_conflicts = bool(conflicts) and not needs_auto_revision
    return conflicts, needs_auto_revision, has_unresolved_conflicts


def _prepare_retrieve_update(
    state: StudyWorkflowState,
    passages: list[RetrievedPassage],
) -> dict[str, Any]:
    formatted_context = StudyMaterialRetriever.format_context(passages)
    uploaded_docs = state.get("uploaded_documents") or sorted({p.source for p in passages})
    return {
        "run_id": state.get("run_id") or f"run-{uuid.uuid4().hex[:10]}",
        "uploaded_documents": uploaded_docs,
        "retrieved_passages": [p.model_dump() for p in passages],
        "formatted_context": formatted_context,
        "revision_attempts": int(state.get("revision_attempts", 0)),
        "max_revisions": int(state.get("max_revisions", 2)),
        "teacher_approval_status": state.get("teacher_approval_status", "PENDING"),
        "node_trace": _append_trace(state, "retrieve_context"),
    }


def _prepare_revision_inputs(
    state: StudyWorkflowState,
) -> tuple[list[RetrievedPassage], StudyNotesOutput, QuizOutput, AccuracyReviewOutput]:
    passages = [RetrievedPassage.model_validate(p) for p in state["retrieved_passages"]]
    study_notes = StudyNotesOutput.model_validate(state["study_notes"])
    current_quiz = QuizOutput.model_validate(state["quiz"])
    base_review = AccuracyReviewOutput.model_validate(state["crew_review"])

    enriched_items = list(base_review.item_reviews)
    flagged_ids = set(base_review.unsupported_or_flagged_ids)

    for conflict_dict in state.get("conflicts", []):
        cid = str(conflict_dict.get("item_id", ""))
        if not cid:
            continue
        flagged_ids.add(cid)
        a2a_reason = str(conflict_dict.get("a2a_reasoning", ""))
        matching = [ir for ir in enriched_items if ir.item_id == cid]
        if matching:
            target = matching[0]
            if conflict_dict.get("a2a_status") != "SUPPORTED":
                target.status = conflict_dict.get("a2a_status", target.status)
                target.recommended_action = "REVISE"
                if a2a_reason and a2a_reason not in target.revision_guidance:
                    target.revision_guidance = f"{target.revision_guidance} | A2A: {a2a_reason}".strip(" |")
        else:
            enriched_items.append(
                ItemReview(
                    item_id=cid,
                    item_type=conflict_dict.get("item_type", "mcq"),
                    status=conflict_dict.get("a2a_status", "UNSUPPORTED"),
                    citation_valid=False,
                    answer_accurate=False,
                    issues=list(conflict_dict.get("crew_issues", [])),
                    recommended_action="REVISE",
                    revision_guidance=a2a_reason,
                )
            )

    teacher_decision = state.get("teacher_decision") or {}
    if state.get("teacher_approval_status") == "REVISION_REQUESTED" and teacher_decision:
        feedback = str(teacher_decision.get("feedback", "")).strip()
        targets = list(teacher_decision.get("target_item_ids") or [])
        if not targets:
            targets = [m.question_id for m in current_quiz.mcqs] + [
                d.question_id for d in current_quiz.descriptive_questions
            ]
        for tid in targets:
            flagged_ids.add(tid)
            matching = [ir for ir in enriched_items if ir.item_id == tid]
            if matching:
                matching[0].recommended_action = "REVISE"
                matching[0].revision_guidance = (
                    f"{matching[0].revision_guidance} | Teacher feedback: {feedback}".strip(" |")
                )

    merged_review = AccuracyReviewOutput(
        overall_verdict="NEEDS_REVISION" if flagged_ids else base_review.overall_verdict,
        study_notes_status=base_review.study_notes_status,
        study_notes_issues=base_review.study_notes_issues,
        item_reviews=enriched_items,
        unsupported_or_flagged_ids=sorted(flagged_ids),
    )
    return passages, study_notes, current_quiz, merged_review


def _build_a2a_request(state: StudyWorkflowState, verification_mode: str) -> A2AVerificationRequest:
    return A2AVerificationRequest(
        topic=state["topic"],
        passages=state["retrieved_passages"],
        study_notes=state["study_notes"],
        quiz=state["quiz"],
        crew_review=state.get("crew_review"),
        verification_mode=verification_mode,  # type: ignore[arg-type]
    )


def _resolve_conflicts_node(state: StudyWorkflowState) -> dict[str, Any]:
    revision_attempts = int(state.get("revision_attempts", 0))
    max_revisions = int(state.get("max_revisions", 2))
    conflicts, needs_auto_revision, has_unresolved_conflicts = detect_and_evaluate_conflicts(
        crew_review=state.get("crew_review", {}),
        a2a_verdict=state.get("a2a_verdict", {}),
        revision_attempts=revision_attempts,
        max_revisions=max_revisions,
    )
    return {
        "conflicts": [c.model_dump() for c in conflicts],
        "needs_auto_revision": needs_auto_revision,
        "has_unresolved_conflicts": has_unresolved_conflicts,
        "node_trace": _append_trace(state, "resolve_conflicts"),
    }


def _human_review_node(state: StudyWorkflowState) -> dict[str, Any]:
    study_notes = state.get("study_notes", {})
    quiz = state.get("quiz", {})
    citations = _collect_citations(study_notes, quiz)

    review_package = {
        "run_id": state.get("run_id"),
        "topic": state.get("topic"),
        "uploaded_documents": state.get("uploaded_documents", []),
        "study_notes": study_notes,
        "quiz": quiz,
        "citations": citations,
        "crew_review": state.get("crew_review", {}),
        "a2a_verdict": state.get("a2a_verdict", {}),
        "conflicts": state.get("conflicts", []),
        "has_unresolved_conflicts": bool(state.get("has_unresolved_conflicts", False)),
        "revision_attempts": int(state.get("revision_attempts", 0)),
    }

    # Pause workflow until the teacher provides a real HITL decision via Command(resume=...).
    raw_decision = interrupt(review_package)
    decision = TeacherReviewDecision.model_validate(raw_decision)

    status_map = {
        "approve": "APPROVED",
        "reject": "REJECTED",
        "revise": "REVISION_REQUESTED",
    }
    return {
        "teacher_decision": decision.model_dump(),
        "teacher_approval_status": status_map[decision.action],
        "node_trace": _append_trace(state, "human_review"),
    }


def _finalize_output_node(state: StudyWorkflowState) -> dict[str, Any]:
    status = state.get("teacher_approval_status", "REJECTED")
    decision = state.get("teacher_decision") or {}
    study_notes = state.get("study_notes", {})
    quiz = state.get("quiz", {})
    citations = _collect_citations(study_notes, quiz)
    timestamp = datetime.now(timezone.utc).isoformat()

    if status == "APPROVED":
        excluded_ids = set(decision.get("target_item_ids") or [])
        filtered_mcqs = [
            m for m in quiz.get("mcqs", []) if m.get("question_id") not in excluded_ids
        ]
        filtered_desc = [
            d
            for d in quiz.get("descriptive_questions", [])
            if d.get("question_id") not in excluded_ids
        ]
        final_quiz = {
            **quiz,
            "mcqs": filtered_mcqs,
            "descriptive_questions": filtered_desc,
        }
        final_output = {
            "status": "APPROVED",
            "run_id": state.get("run_id"),
            "topic": state.get("topic"),
            "uploaded_documents": state.get("uploaded_documents", []),
            "teacher_name": decision.get("teacher_name", "Course Instructor"),
            "teacher_feedback": decision.get("feedback", ""),
            "study_notes": study_notes,
            "quiz": final_quiz,
            "citations": citations,
            "crew_review": state.get("crew_review", {}),
            "a2a_verdict": state.get("a2a_verdict", {}),
            "conflicts": state.get("conflicts", []),
            "revision_attempts": int(state.get("revision_attempts", 0)),
            "finalized_at": timestamp,
        }
    else:
        final_output = {
            "status": "REJECTED",
            "run_id": state.get("run_id"),
            "topic": state.get("topic"),
            "uploaded_documents": state.get("uploaded_documents", []),
            "teacher_name": decision.get("teacher_name", "Course Instructor"),
            "teacher_feedback": decision.get("feedback", ""),
            "study_notes": None,
            "quiz": None,
            "rejected_draft": {"study_notes": study_notes, "quiz": quiz},
            "citations": citations,
            "conflicts": state.get("conflicts", []),
            "revision_attempts": int(state.get("revision_attempts", 0)),
            "finalized_at": timestamp,
        }

    return {
        "final_output": final_output,
        "node_trace": _append_trace(state, "finalize_output"),
    }


def build_workflow_nodes(
    retriever: StudyMaterialRetriever,
    crew_runner: StudyCrewRunner,
    a2a_client: A2ASpecialistClient,
    a2a_verification_mode: str = "auto",
) -> dict[str, Callable[[StudyWorkflowState], dict[str, Any]]]:
    """Create synchronous LangGraph node callables bound to Phase 1-3 components."""

    def retrieve_context(state: StudyWorkflowState) -> dict[str, Any]:
        passages = retriever.retrieve(state["topic"].strip(), top_k=int(state.get("top_k", 5)))
        return _prepare_retrieve_update(state, passages)

    def crew_generate(state: StudyWorkflowState) -> dict[str, Any]:
        passages = [RetrievedPassage.model_validate(p) for p in state["retrieved_passages"]]
        result = crew_runner.run_from_passages(
            topic=state["topic"],
            passages=passages,
            num_mcqs=int(state.get("num_mcqs", 4)),
            num_descriptive=int(state.get("num_descriptive", 2)),
        )
        return {
            "study_notes": result.study_notes.model_dump(),
            "quiz": result.quiz.model_dump(),
            "crew_review": result.review.model_dump(),
            "node_trace": _append_trace(state, "crew_generate"),
        }

    def a2a_verify(state: StudyWorkflowState) -> dict[str, Any]:
        req = _build_a2a_request(state, a2a_verification_mode)
        verdict: A2AVerificationResponse = a2a_client.verify(req)
        return {
            "a2a_verdict": verdict.model_dump(),
            "node_trace": _append_trace(state, "a2a_verify"),
        }

    def crew_revise(state: StudyWorkflowState) -> dict[str, Any]:
        passages, study_notes, current_quiz, merged_review = _prepare_revision_inputs(state)
        revised_quiz, updated_review = crew_runner.revise_flagged_questions(
            topic=state["topic"],
            passages=passages,
            study_notes=study_notes,
            current_quiz=current_quiz,
            review=merged_review,
        )
        return {
            "quiz": revised_quiz.model_dump(),
            "crew_review": updated_review.model_dump(),
            "revision_attempts": int(state.get("revision_attempts", 0)) + 1,
            "needs_auto_revision": False,
            "teacher_approval_status": "PENDING",
            "node_trace": _append_trace(state, "crew_revise"),
        }

    return {
        "retrieve_context": retrieve_context,
        "crew_generate": crew_generate,
        "a2a_verify": a2a_verify,
        "resolve_conflicts": _resolve_conflicts_node,
        "crew_revise": crew_revise,
        "human_review": _human_review_node,
        "finalize_output": _finalize_output_node,
    }


def build_async_workflow_nodes(
    retriever: StudyMaterialRetriever,
    crew_runner: StudyCrewRunner,
    a2a_client: A2ASpecialistClient,
    a2a_verification_mode: str = "auto",
) -> dict[str, Callable[[StudyWorkflowState], Coroutine[Any, Any, dict[str, Any]]]]:
    """Create asynchronous LangGraph node coroutines awaiting CrewAI kickoff_async and A2A HTTP."""

    async def retrieve_context(state: StudyWorkflowState) -> dict[str, Any]:
        passages = await asyncio.to_thread(
            retriever.retrieve,
            state["topic"].strip(),
            int(state.get("top_k", 5)),
        )
        return _prepare_retrieve_update(state, passages)

    async def crew_generate(state: StudyWorkflowState) -> dict[str, Any]:
        passages = [RetrievedPassage.model_validate(p) for p in state["retrieved_passages"]]
        result = await crew_runner.run_from_passages_async(
            topic=state["topic"],
            passages=passages,
            num_mcqs=int(state.get("num_mcqs", 4)),
            num_descriptive=int(state.get("num_descriptive", 2)),
        )
        return {
            "study_notes": result.study_notes.model_dump(),
            "quiz": result.quiz.model_dump(),
            "crew_review": result.review.model_dump(),
            "node_trace": _append_trace(state, "crew_generate"),
        }

    async def a2a_verify(state: StudyWorkflowState) -> dict[str, Any]:
        req = _build_a2a_request(state, a2a_verification_mode)
        verdict: A2AVerificationResponse = await a2a_client.verify_async(req)
        return {
            "a2a_verdict": verdict.model_dump(),
            "node_trace": _append_trace(state, "a2a_verify"),
        }

    async def resolve_conflicts(state: StudyWorkflowState) -> dict[str, Any]:
        return _resolve_conflicts_node(state)

    async def crew_revise(state: StudyWorkflowState) -> dict[str, Any]:
        passages, study_notes, current_quiz, merged_review = _prepare_revision_inputs(state)
        revised_quiz, updated_review = await crew_runner.revise_flagged_questions_async(
            topic=state["topic"],
            passages=passages,
            study_notes=study_notes,
            current_quiz=current_quiz,
            review=merged_review,
        )
        return {
            "quiz": revised_quiz.model_dump(),
            "crew_review": updated_review.model_dump(),
            "revision_attempts": int(state.get("revision_attempts", 0)) + 1,
            "needs_auto_revision": False,
            "teacher_approval_status": "PENDING",
            "node_trace": _append_trace(state, "crew_revise"),
        }

    async def human_review(state: StudyWorkflowState) -> dict[str, Any]:
        return _human_review_node(state)

    async def finalize_output(state: StudyWorkflowState) -> dict[str, Any]:
        return _finalize_output_node(state)

    return {
        "retrieve_context": retrieve_context,
        "crew_generate": crew_generate,
        "a2a_verify": a2a_verify,
        "resolve_conflicts": resolve_conflicts,
        "crew_revise": crew_revise,
        "human_review": human_review,
        "finalize_output": finalize_output,
    }
