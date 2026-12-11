"""Shared offline deterministic test helpers for StudyMate AI test suite and examples."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from langchain_core.embeddings import Embeddings
from pydantic import BaseModel, Field

# Ensure src.crew initializes writable storage before importing CrewAI BaseLLM.
import src.crew  # noqa: F401
from crewai.llms.base_llm import BaseLLM


class DeterministicKeywordEmbeddings(Embeddings):
    """Lightweight deterministic embeddings for offline FAISS testing.

    Combines domain-concept projections with character trigram hashing so
    semantically related passages cluster predictably without network calls.
    """

    CONCEPTS = [
        ("rag", "retrieval", "augmented", "generation", "hallucination", "citation", "grounding"),
        ("faiss", "vector", "embedding", "chunk", "chunking", "index", "similarity", "overlap"),
        ("cpu", "scheduling", "fcfs", "sjf", "round", "robin", "quantum", "waiting", "convoy"),
        ("deadlock", "coffman", "mutual", "exclusion", "circular", "wait", "banker", "preemption"),
    ]
    HASH_DIMS = 64

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [0.0] * (len(self.CONCEPTS) + self.HASH_DIMS)

        for idx, keywords in enumerate(self.CONCEPTS):
            score = sum(lowered.count(kw) for kw in keywords)
            vec[idx] = float(score) * 3.0

        for i in range(max(len(lowered) - 2, 1)):
            tri = lowered[i : i + 3]
            digest = hashlib.md5(tri.encode("utf-8")).digest()
            bucket = len(self.CONCEPTS) + (digest[0] % self.HASH_DIMS)
            vec[bucket] += 0.25

        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class DeterministicMockCrewLLM(BaseLLM):
    """Mock CrewAI BaseLLM that returns deterministic JSON responses per task stage."""

    model: str = "mock-groq-openai/gpt-oss-120b"
    responses: list[str] = Field(default_factory=list)
    call_log: list[dict[str, Any]] = Field(default_factory=list)

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def _record_and_return(
        self,
        mode: str,
        from_agent: Any,
        response_model: type[BaseModel] | None,
    ) -> str | Any:
        idx = len(self.call_log)
        role = getattr(from_agent, "role", "unknown")
        self.call_log.append(
            {
                "call_index": idx,
                "agent_role": role,
                "has_response_model": response_model is not None,
                "mode": mode,
            }
        )
        if idx >= len(self.responses):
            raise IndexError(f"No mock response configured for call index {idx} (role={role}).")
        payload = self.responses[idx]
        if response_model is not None:
            return response_model.model_validate_json(payload)
        return payload

    def call(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        return self._record_and_return("sync", from_agent, response_model)

    async def acall(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        return self._record_and_return("async", from_agent, response_model)


def _build_mock_notes_json() -> str:
    return json.dumps(
        {
            "topic": "Deadlocks and CPU Scheduling",
            "overview": "Deadlocks require four Coffman conditions simultaneously, while CPU scheduling optimizes throughput and waiting time.",
            "sections": [
                {
                    "section_id": "NOTE-1",
                    "heading": "Four Coffman Conditions for Deadlock",
                    "explanation": "A deadlock arises only when Mutual Exclusion, Hold and Wait, No Preemption, and Circular Wait hold simultaneously.",
                    "key_points": [
                        "Mutual Exclusion: at least one non-sharable resource.",
                        "Circular Wait: closed chain of waiting processes.",
                    ],
                    "citations": ["[operating_systems_scheduling.pdf, p. 3]"],
                }
            ],
            "key_terms": [
                {
                    "term": "Convoy Effect",
                    "definition": "Short CPU-bound processes waiting behind one long CPU-bound process in FCFS.",
                    "citation": "[operating_systems_scheduling.pdf, p. 2]",
                }
            ],
        }
    )


def _build_initial_quiz_with_unsupported_item_json() -> str:
    return json.dumps(
        {
            "topic": "Deadlocks and CPU Scheduling",
            "mcqs": [
                {
                    "question_id": "MCQ-1",
                    "question": "Which deadlock condition is broken by imposing a global resource ordering?",
                    "options": [
                        "Mutual Exclusion",
                        "Hold and Wait",
                        "No Preemption",
                        "Circular Wait",
                    ],
                    "correct_answer": "Circular Wait",
                    "explanation": "Imposing a strict global ordering on resource types breaks Circular Wait.",
                    "source": "operating_systems_scheduling.pdf",
                    "page": 3,
                    "citation": "[operating_systems_scheduling.pdf, p. 3]",
                },
                {
                    "question_id": "MCQ-2",
                    "question": "What default GPU kernel timeout does Windows 11 enforce in Round Robin?",
                    "options": ["2 ms", "5 ms", "10 ms", "50 ms"],
                    "correct_answer": "2 ms",
                    "explanation": "Unsupported external claim not present in course PDFs.",
                    "source": "operating_systems_scheduling.pdf",
                    "page": 99,
                    "citation": "[operating_systems_scheduling.pdf, p. 99]",
                },
            ],
            "descriptive_questions": [
                {
                    "question_id": "DESC-1",
                    "question": "Explain the convoy effect in FCFS scheduling.",
                    "model_answer": "In FCFS, short CPU-bound processes wait behind one long process, inflating average waiting time.",
                    "grading_points": ["Non-preemptive FIFO order", "Short processes delayed behind long CPU burst"],
                    "source": "operating_systems_scheduling.pdf",
                    "page": 2,
                    "citation": "[operating_systems_scheduling.pdf, p. 2]",
                }
            ],
        }
    )


def _build_flagged_review_json() -> str:
    return json.dumps(
        {
            "overall_verdict": "NEEDS_REVISION",
            "study_notes_status": "SUPPORTED",
            "study_notes_issues": [],
            "item_reviews": [
                {
                    "item_id": "NOTE-1",
                    "item_type": "note_section",
                    "status": "SUPPORTED",
                    "citation_valid": True,
                    "answer_accurate": True,
                    "issues": [],
                    "recommended_action": "KEEP",
                    "revision_guidance": "",
                },
                {
                    "item_id": "MCQ-1",
                    "item_type": "mcq",
                    "status": "SUPPORTED",
                    "citation_valid": True,
                    "answer_accurate": True,
                    "issues": [],
                    "recommended_action": "KEEP",
                    "revision_guidance": "",
                },
                {
                    "item_id": "MCQ-2",
                    "item_type": "mcq",
                    "status": "UNSUPPORTED",
                    "citation_valid": False,
                    "answer_accurate": False,
                    "issues": [
                        "Page 99 does not exist in operating_systems_scheduling.pdf.",
                        "Windows 11 GPU kernel timeout is not mentioned in retrieved passages.",
                    ],
                    "recommended_action": "REJECT",
                    "revision_guidance": "Replace MCQ-2 with a Round Robin time quantum question grounded in p. 2.",
                },
                {
                    "item_id": "DESC-1",
                    "item_type": "descriptive",
                    "status": "SUPPORTED",
                    "citation_valid": True,
                    "answer_accurate": True,
                    "issues": [],
                    "recommended_action": "KEEP",
                    "revision_guidance": "",
                },
            ],
            "unsupported_or_flagged_ids": ["MCQ-2"],
        }
    )


def _build_revised_quiz_json() -> str:
    return json.dumps(
        {
            "topic": "Deadlocks and CPU Scheduling",
            "mcqs": [
                {
                    "question_id": "MCQ-1",
                    "question": "Which deadlock condition is broken by imposing a global resource ordering?",
                    "options": ["Mutual Exclusion", "Hold and Wait", "No Preemption", "Circular Wait"],
                    "correct_answer": "Circular Wait",
                    "explanation": "Imposing a strict global ordering on resource types breaks Circular Wait.",
                    "source": "operating_systems_scheduling.pdf",
                    "page": 3,
                    "citation": "[operating_systems_scheduling.pdf, p. 3]",
                },
                {
                    "question_id": "MCQ-2",
                    "question": "What happens in Round Robin scheduling if the time quantum q is chosen too large?",
                    "options": [
                        "It triggers immediate deadlock",
                        "It degrades into FCFS",
                        "It guarantees shortest remaining time",
                        "It eliminates all context switches forever",
                    ],
                    "correct_answer": "It degrades into FCFS",
                    "explanation": "Choosing q too large causes Round Robin to behave like FCFS.",
                    "source": "operating_systems_scheduling.pdf",
                    "page": 2,
                    "citation": "[operating_systems_scheduling.pdf, p. 2]",
                },
            ],
            "descriptive_questions": [
                {
                    "question_id": "DESC-1",
                    "question": "Explain the convoy effect in FCFS scheduling.",
                    "model_answer": "In FCFS, short CPU-bound processes wait behind one long process, inflating average waiting time.",
                    "grading_points": ["Non-preemptive FIFO order", "Short processes delayed behind long CPU burst"],
                    "source": "operating_systems_scheduling.pdf",
                    "page": 2,
                    "citation": "[operating_systems_scheduling.pdf, p. 2]",
                }
            ],
        }
    )


def _build_approved_review_json() -> str:
    return json.dumps(
        {
            "overall_verdict": "APPROVED",
            "study_notes_status": "SUPPORTED",
            "study_notes_issues": [],
            "item_reviews": [
                {
                    "item_id": "NOTE-1",
                    "item_type": "note_section",
                    "status": "SUPPORTED",
                    "citation_valid": True,
                    "answer_accurate": True,
                    "issues": [],
                    "recommended_action": "KEEP",
                    "revision_guidance": "",
                },
                {
                    "item_id": "MCQ-1",
                    "item_type": "mcq",
                    "status": "SUPPORTED",
                    "citation_valid": True,
                    "answer_accurate": True,
                    "issues": [],
                    "recommended_action": "KEEP",
                    "revision_guidance": "",
                },
                {
                    "item_id": "MCQ-2",
                    "item_type": "mcq",
                    "status": "SUPPORTED",
                    "citation_valid": True,
                    "answer_accurate": True,
                    "issues": [],
                    "recommended_action": "KEEP",
                    "revision_guidance": "",
                },
                {
                    "item_id": "DESC-1",
                    "item_type": "descriptive",
                    "status": "SUPPORTED",
                    "citation_valid": True,
                    "answer_accurate": True,
                    "issues": [],
                    "recommended_action": "KEEP",
                    "revision_guidance": "",
                },
            ],
            "unsupported_or_flagged_ids": [],
        }
    )
