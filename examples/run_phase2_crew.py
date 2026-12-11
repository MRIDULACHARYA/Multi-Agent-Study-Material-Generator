"""Sample Phase 2 execution script demonstrating Phase 1 RAG + 3-agent CrewAI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from data.sample_docs.generate_samples import generate_all_samples
from src.crew import StudyCrewRunner
from src.rag import StudyMaterialRetriever, build_faiss_index, load_and_chunk_pdfs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 CrewAI study material & quiz demo.")
    parser.add_argument(
        "--topic",
        default="Deadlocks, Coffman Conditions, and CPU Scheduling Algorithms",
        help="Study topic to query from the sample course PDFs.",
    )
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--mcqs", type=int, default=3)
    parser.add_argument("--descriptive", type=int, default=2)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with offline deterministic embeddings and mocked CrewAI LLM responses.",
    )
    args = parser.parse_args()

    sample_paths = generate_all_samples()
    chunks = load_and_chunk_pdfs(sample_paths)

    if args.mock:
        from tests.test_crew import (
            DeterministicMockCrewLLM,
            _build_flagged_review_json,
            _build_initial_quiz_with_unsupported_item_json,
            _build_mock_notes_json,
        )
        from tests.test_rag import DeterministicKeywordEmbeddings

        vector_store = build_faiss_index(chunks, embeddings=DeterministicKeywordEmbeddings())
        retriever = StudyMaterialRetriever(vector_store, default_top_k=args.top_k)
        llm = DeterministicMockCrewLLM(
            model="mock-groq-openai/gpt-oss-120b",
            responses=[
                _build_mock_notes_json(),
                _build_initial_quiz_with_unsupported_item_json(),
                _build_flagged_review_json(),
            ],
        )
        runner = StudyCrewRunner(retriever=retriever, llm=llm, verbose=False)
    else:
        settings = get_settings()
        settings.require_groq_key()
        settings.require_gemini_key()
        vector_store = build_faiss_index(chunks)
        retriever = StudyMaterialRetriever(vector_store, default_top_k=args.top_k)
        runner = StudyCrewRunner(retriever=retriever, verbose=True)

    result = runner.run(
        topic=args.topic,
        top_k=args.top_k,
        num_mcqs=args.mcqs,
        num_descriptive=args.descriptive,
    )

    print("\n=== PHASE 2 CREWAI OUTPUT SUMMARY ===")
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
