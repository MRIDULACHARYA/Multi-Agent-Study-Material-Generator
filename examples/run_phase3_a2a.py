"""Sample Phase 3 script demonstrating separate-process A2A communication."""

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

from data.sample_docs.generate_samples import generate_all_samples
from src.a2a_specialist import A2ASpecialistClient, A2AVerificationRequest
from src.rag import StudyMaterialRetriever, build_faiss_index, load_and_chunk_pdfs
from tests.test_rag import DeterministicKeywordEmbeddings


def main() -> None:
    parser = argparse.ArgumentParser(description="Demonstrate standalone A2A specialist verification.")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--spawn-server", action="store_true", help="Launch A2A server subprocess automatically.")
    args = parser.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    proc: subprocess.Popen[str] | None = None

    if args.spawn_server:
        proc = subprocess.Popen(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "run_a2a_server.py"),
                "--host",
                "127.0.0.1",
                "--port",
                str(args.port),
                "--mode",
                "heuristic",
            ],
            cwd=str(PROJECT_ROOT),
        )
        for _ in range(40):
            try:
                if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                    break
            except Exception:
                time.sleep(0.25)

    try:
        paths = generate_all_samples()
        chunks = load_and_chunk_pdfs(paths)
        store = build_faiss_index(chunks, embeddings=DeterministicKeywordEmbeddings())
        retriever = StudyMaterialRetriever(store, default_top_k=3)
        passages = [p.model_dump() for p in retriever.retrieve("Coffman deadlock conditions", top_k=3)]

        client = A2ASpecialistClient(base_url=base_url)
        card = client.discover_agent_card()
        print(f"Discovered A2A Specialist: {card.name} (version {card.version})")

        req = A2AVerificationRequest(
            topic="Deadlocks",
            passages=passages,
            study_notes={
                "topic": "Deadlocks",
                "sections": [
                    {
                        "section_id": "NOTE-1",
                        "heading": "Coffman Conditions",
                        "explanation": "Mutual Exclusion, Hold and Wait, No Preemption, and Circular Wait.",
                        "key_points": ["Circular Wait"],
                        "citations": ["[operating_systems_scheduling.pdf, p. 3]"],
                    }
                ],
            },
            quiz={
                "topic": "Deadlocks",
                "mcqs": [],
                "descriptive_questions": [],
            },
            verification_mode="heuristic",
        )
        report = client.verify(req)
        print(json.dumps(report.model_dump(), indent=2))
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == "__main__":
    main()
