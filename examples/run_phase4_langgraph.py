"""Sample Phase 4 script demonstrating LangGraph + RAG + CrewAI + A2A + HITL."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from data.sample_docs.generate_samples import generate_all_samples
from src.a2a_specialist import A2ASpecialistClient
from src.crew import StudyCrewRunner
from src.graph import StudyWorkflowOrchestrator, TeacherReviewDecision
from src.rag import StudyMaterialRetriever, build_faiss_index, load_and_chunk_pdfs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 LangGraph HITL workflow demo.")
    parser.add_argument("--topic", default="Four Coffman conditions for deadlock and Round Robin scheduling")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--decision", choices=["approve", "reject"], default="approve")
    parser.add_argument("--mock", action="store_true", help="Run offline with mocked CrewAI LLM.")
    args = parser.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    mode = "heuristic" if args.mock else "auto"
    proc = subprocess.Popen(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "run_a2a_server.py"), "--host", "127.0.0.1", "--port", str(args.port), "--mode", mode],
        cwd=str(PROJECT_ROOT),
    )
    for _ in range(40):
        try:
            if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                break
        except Exception:
            time.sleep(0.25)

    try:
        sample_paths = generate_all_samples()
        chunks = load_and_chunk_pdfs(sample_paths)

        if args.mock:
            from tests.test_crew import (
                DeterministicMockCrewLLM,
                _build_approved_review_json,
                _build_initial_quiz_with_unsupported_item_json,
                _build_revised_quiz_json,
            )
            from tests.test_graph_hitl import _grounded_notes_json, _lenient_crew_review_approving_unsupported_mcq2
            from tests.test_rag import DeterministicKeywordEmbeddings

            store = build_faiss_index(chunks, embeddings=DeterministicKeywordEmbeddings())
            retriever = StudyMaterialRetriever(store, default_top_k=8)
            llm = DeterministicMockCrewLLM(
                model="mock-groq-openai/gpt-oss-120b",
                responses=[
                    _grounded_notes_json(),
                    _build_initial_quiz_with_unsupported_item_json(),
                    _lenient_crew_review_approving_unsupported_mcq2(),
                    _grounded_notes_json(),
                    _build_revised_quiz_json(),
                    _build_approved_review_json(),
                ],
            )
            crew_runner = StudyCrewRunner(retriever=retriever, llm=llm, verbose=False)
        else:
            settings = get_settings()
            settings.require_groq_key()
            settings.require_gemini_key()
            store = build_faiss_index(chunks)
            retriever = StudyMaterialRetriever(store, default_top_k=6)
            crew_runner = StudyCrewRunner(retriever=retriever, verbose=True)

        a2a_client = A2ASpecialistClient(base_url=base_url)
        orchestrator = StudyWorkflowOrchestrator(
            retriever=retriever,
            crew_runner=crew_runner,
            a2a_client=a2a_client,
            a2a_verification_mode=mode,
        )

        paused = orchestrator.start(topic=args.topic, thread_id="demo-phase4-thread", top_k=8)
        print(f"Workflow paused: {paused.status} | Revisions: {paused.state.get('revision_attempts')}")
        print(f"Node trace so far: {paused.state.get('node_trace')}")

        resumed = orchestrator.resume(
            "demo-phase4-thread",
            TeacherReviewDecision(action=args.decision, teacher_name="Demo Teacher", feedback="CLI demo decision"),
        )
        print(json.dumps(resumed.state["final_output"], indent=2))
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
