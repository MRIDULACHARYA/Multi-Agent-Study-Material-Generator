"""Compiled LangGraph StateGraph with conflict resolution and HITL checkpointing."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Coroutine, Literal, Optional, TypeVar
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.a2a_specialist.client import A2ASpecialistClient
from src.crew.crew_runner import StudyCrewRunner
from src.graph.nodes import build_async_workflow_nodes, build_workflow_nodes
from src.graph.state import StudyWorkflowState, TeacherReviewDecision
from src.rag.retriever import StudyMaterialRetriever

ResultT = TypeVar("ResultT")


def _run_coro_sync(coro: Coroutine[Any, Any, ResultT]) -> ResultT:
    """Run an async workflow coroutine from synchronous callers, safely handling running loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _route_after_conflict_resolution(state: StudyWorkflowState) -> str:
    if state.get("needs_auto_revision"):
        return "crew_revise"
    return "human_review"


def _route_after_human_review(state: StudyWorkflowState) -> str:
    if state.get("teacher_approval_status") == "REVISION_REQUESTED":
        return "crew_revise"
    return "finalize_output"


def _wire_workflow_edges(graph: StateGraph) -> StateGraph:
    graph.add_edge(START, "retrieve_context")
    graph.add_edge("retrieve_context", "crew_generate")
    graph.add_edge("crew_generate", "a2a_verify")
    graph.add_edge("a2a_verify", "resolve_conflicts")

    graph.add_conditional_edges(
        "resolve_conflicts",
        _route_after_conflict_resolution,
        {
            "crew_revise": "crew_revise",
            "human_review": "human_review",
        },
    )
    graph.add_edge("crew_revise", "a2a_verify")

    graph.add_conditional_edges(
        "human_review",
        _route_after_human_review,
        {
            "crew_revise": "crew_revise",
            "finalize_output": "finalize_output",
        },
    )
    graph.add_edge("finalize_output", END)
    return graph


def build_async_study_workflow(
    retriever: StudyMaterialRetriever,
    crew_runner: StudyCrewRunner,
    a2a_client: A2ASpecialistClient,
    checkpointer: Optional[Any] = None,
    a2a_verification_mode: str = "auto",
) -> Any:
    """Build and compile the StateGraph with native async def nodes for graph.ainvoke()."""
    async_nodes = build_async_workflow_nodes(
        retriever=retriever,
        crew_runner=crew_runner,
        a2a_client=a2a_client,
        a2a_verification_mode=a2a_verification_mode,
    )

    graph = StateGraph(StudyWorkflowState)
    for name, async_fn in async_nodes.items():
        graph.add_node(name, async_fn)

    _wire_workflow_edges(graph)
    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return graph.compile(checkpointer=active_checkpointer)


def build_sync_study_workflow(
    retriever: StudyMaterialRetriever,
    crew_runner: StudyCrewRunner,
    a2a_client: A2ASpecialistClient,
    checkpointer: Optional[Any] = None,
    a2a_verification_mode: str = "auto",
) -> Any:
    """Build and compile the StateGraph with synchronous nodes for pure sync graph.invoke()."""
    sync_nodes = build_workflow_nodes(
        retriever=retriever,
        crew_runner=crew_runner,
        a2a_client=a2a_client,
        a2a_verification_mode=a2a_verification_mode,
    )

    graph = StateGraph(StudyWorkflowState)
    for name, sync_fn in sync_nodes.items():
        graph.add_node(name, sync_fn)

    _wire_workflow_edges(graph)
    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return graph.compile(checkpointer=active_checkpointer)


def build_study_workflow(
    retriever: StudyMaterialRetriever,
    crew_runner: StudyCrewRunner,
    a2a_client: A2ASpecialistClient,
    checkpointer: Optional[Any] = None,
    a2a_verification_mode: str = "auto",
    mode: Literal["async", "sync"] = "async",
) -> Any:
    """Build and compile the 7-node LangGraph StateGraph (native async by default)."""
    if mode == "sync":
        return build_sync_study_workflow(
            retriever=retriever,
            crew_runner=crew_runner,
            a2a_client=a2a_client,
            checkpointer=checkpointer,
            a2a_verification_mode=a2a_verification_mode,
        )
    return build_async_study_workflow(
        retriever=retriever,
        crew_runner=crew_runner,
        a2a_client=a2a_client,
        checkpointer=checkpointer,
        a2a_verification_mode=a2a_verification_mode,
    )


class WorkflowStepResult(BaseModel):
    """Structured snapshot returned after starting or resuming a LangGraph run."""

    thread_id: str
    status: str = Field(description="'AWAITING_TEACHER_REVIEW' or 'COMPLETED'")
    review_package: Optional[dict[str, Any]] = None
    state: dict[str, Any] = Field(default_factory=dict)


class StudyWorkflowOrchestrator:
    """High-level helper managing thread_id checkpointing and HITL pause/resume."""

    def __init__(
        self,
        retriever: StudyMaterialRetriever,
        crew_runner: StudyCrewRunner,
        a2a_client: A2ASpecialistClient,
        checkpointer: Optional[Any] = None,
        a2a_verification_mode: str = "auto",
    ) -> None:
        self.checkpointer = checkpointer if checkpointer is not None else MemorySaver()
        self.graph = build_async_study_workflow(
            retriever=retriever,
            crew_runner=crew_runner,
            a2a_client=a2a_client,
            checkpointer=self.checkpointer,
            a2a_verification_mode=a2a_verification_mode,
        )

    def _to_step_result(self, thread_id: str, raw_result: dict[str, Any]) -> WorkflowStepResult:
        interrupts = raw_result.get("__interrupt__")
        if interrupts:
            first_interrupt = interrupts[0]
            payload = getattr(first_interrupt, "value", first_interrupt)
            return WorkflowStepResult(
                thread_id=thread_id,
                status="AWAITING_TEACHER_REVIEW",
                review_package=payload,
                state={k: v for k, v in raw_result.items() if k != "__interrupt__"},
            )

        return WorkflowStepResult(
            thread_id=thread_id,
            status="COMPLETED",
            review_package=None,
            state={k: v for k, v in raw_result.items() if k != "__interrupt__"},
        )

    async def start_async(
        self,
        topic: str,
        uploaded_documents: Optional[list[str]] = None,
        thread_id: Optional[str] = None,
        top_k: int = 5,
        num_mcqs: int = 4,
        num_descriptive: int = 2,
        max_revisions: int = 2,
    ) -> WorkflowStepResult:
        """Asynchronously start a workflow run (awaiting CrewAI akickoff) until HITL gate."""
        tid = thread_id or f"thread-{uuid.uuid4().hex[:10]}"
        config = {"configurable": {"thread_id": tid}}
        initial_state: StudyWorkflowState = {
            "topic": topic,
            "uploaded_documents": uploaded_documents or [],
            "top_k": top_k,
            "num_mcqs": num_mcqs,
            "num_descriptive": num_descriptive,
            "max_revisions": max_revisions,
            "revision_attempts": 0,
            "node_trace": [],
        }
        result = await self.graph.ainvoke(initial_state, config=config)
        return self._to_step_result(tid, result)

    def start(
        self,
        topic: str,
        uploaded_documents: Optional[list[str]] = None,
        thread_id: Optional[str] = None,
        top_k: int = 5,
        num_mcqs: int = 4,
        num_descriptive: int = 2,
        max_revisions: int = 2,
    ) -> WorkflowStepResult:
        """Start a workflow execution and pause at HITL (safe inside running event loops)."""
        return _run_coro_sync(
            self.start_async(
                topic=topic,
                uploaded_documents=uploaded_documents,
                thread_id=thread_id,
                top_k=top_k,
                num_mcqs=num_mcqs,
                num_descriptive=num_descriptive,
                max_revisions=max_revisions,
            )
        )

    async def resume_async(
        self,
        thread_id: str,
        decision: TeacherReviewDecision | dict[str, Any],
    ) -> WorkflowStepResult:
        """Asynchronously resume a paused workflow with a teacher decision on the same thread_id."""
        validated = (
            decision
            if isinstance(decision, TeacherReviewDecision)
            else TeacherReviewDecision.model_validate(decision)
        )
        config = {"configurable": {"thread_id": thread_id}}
        result = await self.graph.ainvoke(Command(resume=validated.model_dump()), config=config)
        return self._to_step_result(thread_id, result)

    def resume(
        self,
        thread_id: str,
        decision: TeacherReviewDecision | dict[str, Any],
    ) -> WorkflowStepResult:
        """Resume a paused workflow with a real teacher decision (safe inside running event loops)."""
        return _run_coro_sync(self.resume_async(thread_id=thread_id, decision=decision))

    def get_state(self, thread_id: str) -> Any:
        """Inspect the checkpointed LangGraph StateSnapshot for a thread."""
        return self.graph.get_state({"configurable": {"thread_id": thread_id}})
