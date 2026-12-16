"""Phase 3 tests: Separate-process A2A server, Agent Card discovery, and A2A JSON-RPC verification."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Iterator

import httpx
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.sample_docs.generate_samples import generate_all_samples
from src.a2a_specialist import (
    A2AConnectionError,
    A2ASpecialistClient,
    A2ATimeoutError,
    A2AVerificationRequest,
)
from src.rag import StudyMaterialRetriever, build_faiss_index, load_and_chunk_pdfs
from tests.helpers import DeterministicKeywordEmbeddings


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_server(base_url: str, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{base_url}/health", timeout=1.0)
            if resp.status_code == 200:
                return
        except Exception as exc:
            last_err = exc
        time.sleep(0.25)
    raise RuntimeError(f"A2A server at {base_url} did not become healthy within {timeout_s}s: {last_err}")


@pytest.fixture(scope="module")
def a2a_server_url() -> Iterator[str]:
    """Launch the A2A specialist server as a genuine separate OS process."""
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    launcher = PROJECT_ROOT / "scripts" / "run_a2a_server.py"

    env = os.environ.copy()
    env["A2A_VERIFIER_MODE"] = "heuristic"

    proc = subprocess.Popen(
        [
            sys.executable,
            str(launcher),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--mode",
            "heuristic",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_server(base_url, timeout_s=25.0)
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


@pytest.fixture(scope="module")
def sample_passages() -> list[dict]:
    paths = generate_all_samples()
    chunks = load_and_chunk_pdfs(paths, chunk_size=700, chunk_overlap=120)
    store = build_faiss_index(chunks, embeddings=DeterministicKeywordEmbeddings())
    retriever = StudyMaterialRetriever(store, default_top_k=8)
    passages = retriever.retrieve(
        "Four Coffman conditions for deadlock Mutual Exclusion Circular Wait Round Robin",
        top_k=8,
    )
    return [p.model_dump() for p in passages]


def test_agent_card_discovery_at_well_known_endpoint(a2a_server_url: str) -> None:
    raw_resp = httpx.get(f"{a2a_server_url}/.well-known/agent-card.json", timeout=5.0)
    assert raw_resp.status_code == 200
    card_json = raw_resp.json()
    assert card_json["name"] == "Academic Evidence & Citation Specialist"
    assert card_json["skills"][0]["id"] == "verify_study_materials"

    client = A2ASpecialistClient(base_url=a2a_server_url, timeout_seconds=10.0)
    card = client.discover_agent_card()
    assert card.name == "Academic Evidence & Citation Specialist"
    assert card.supported_interfaces[0].protocol_binding == "JSONRPC"
    assert card.skills[0].id == "verify_study_materials"


def test_a2a_verification_supported_items(a2a_server_url: str, sample_passages: list[dict]) -> None:
    # Ensure at least one passage from operating_systems_scheduling.pdf p. 3 and p. 2 is present.
    assert any(
        p["source"] == "operating_systems_scheduling.pdf" and p["page"] == 3
        for p in sample_passages
    )

    request = A2AVerificationRequest(
        topic="Deadlocks and CPU Scheduling",
        passages=sample_passages,
        study_notes={
            "topic": "Deadlocks and CPU Scheduling",
            "sections": [
                {
                    "section_id": "NOTE-1",
                    "heading": "Coffman Deadlock Conditions",
                    "explanation": (
                        "A deadlock arises when Mutual Exclusion, Hold and Wait, "
                        "No Preemption, and Circular Wait hold simultaneously."
                    ),
                    "key_points": ["Mutual Exclusion", "Circular Wait"],
                    "citations": ["[operating_systems_scheduling.pdf, p. 3]"],
                }
            ],
        },
        quiz={
            "topic": "Deadlocks and CPU Scheduling",
            "mcqs": [
                {
                    "question_id": "MCQ-1",
                    "question": "Which condition exists when processes form a closed chain waiting for resources?",
                    "options": ["Mutual Exclusion", "Hold and Wait", "No Preemption", "Circular Wait"],
                    "correct_answer": "Circular Wait",
                    "explanation": "Circular Wait means a closed chain of processes waiting on resources.",
                    "source": "operating_systems_scheduling.pdf",
                    "page": 3,
                    "citation": "[operating_systems_scheduling.pdf, p. 3]",
                }
            ],
            "descriptive_questions": [
                {
                    "question_id": "DESC-1",
                    "question": "List the four Coffman conditions required for deadlock.",
                    "model_answer": "Mutual Exclusion, Hold and Wait, No Preemption, and Circular Wait.",
                    "grading_points": ["Mutual Exclusion", "Circular Wait"],
                    "source": "operating_systems_scheduling.pdf",
                    "page": 3,
                    "citation": "[operating_systems_scheduling.pdf, p. 3]",
                }
            ],
        },
        verification_mode="heuristic",
    )

    client = A2ASpecialistClient(base_url=a2a_server_url, timeout_seconds=15.0)
    response = client.verify(request)

    assert response.protocol == "A2A"
    assert response.mode_used == "heuristic"
    assert response.overall_status == "APPROVED"
    assert response.flagged_item_ids == []
    assert len(response.item_verdicts) == 3
    for verdict in response.item_verdicts:
        assert verdict.verdict == "SUPPORTED"
        assert verdict.citation_valid is True
        assert verdict.answer_accurate is True
        assert verdict.recommended_action == "KEEP"
        assert verdict.relevant_sources


def test_a2a_verification_flags_unsupported_and_uncited_items(
    a2a_server_url: str,
    sample_passages: list[dict],
) -> None:
    request = A2AVerificationRequest(
        topic="Deadlocks and CPU Scheduling",
        passages=sample_passages,
        study_notes={"topic": "Deadlocks", "sections": []},
        quiz={
            "topic": "Deadlocks",
            "mcqs": [
                {
                    "question_id": "MCQ-1",
                    "question": "What are the four Coffman conditions?",
                    "options": [
                        "Mutual Exclusion, Hold and Wait, No Preemption, Circular Wait",
                        "Paging, Swapping, Thrashing, Buffering",
                        "FCFS, SJF, RR, SRTF",
                        "Compile, Link, Load, Execute",
                    ],
                    "correct_answer": "Mutual Exclusion, Hold and Wait, No Preemption, Circular Wait",
                    "explanation": "Coffman conditions define when deadlock can arise.",
                    "source": "operating_systems_scheduling.pdf",
                    "page": 3,
                    "citation": "[operating_systems_scheduling.pdf, p. 3]",
                },
                {
                    "question_id": "MCQ-2",
                    "question": "What default GPU shader timeout does Windows 11 enforce in Round Robin?",
                    "options": ["2 ms", "5 ms", "12 ms", "50 ms"],
                    "correct_answer": "2 ms",
                    "explanation": "Fabricated GPU shader timeout claim not in course handouts.",
                    "source": "operating_systems_scheduling.pdf",
                    "page": 99,
                    "citation": "[operating_systems_scheduling.pdf, p. 99]",
                },
            ],
            "descriptive_questions": [
                {
                    "question_id": "DESC-2",
                    "question": "Explain quantum mechanics tunneling inside quantum CPUs.",
                    "model_answer": "Particles tunnel through energy barriers.",
                    "grading_points": ["Wavefunction"],
                    "source": "",
                    "page": 1,
                    "citation": "",
                }
            ],
        },
        verification_mode="heuristic",
    )

    client = A2ASpecialistClient(base_url=a2a_server_url, timeout_seconds=15.0)
    response = client.verify(request)

    assert response.overall_status == "NEEDS_REVISION"
    assert "MCQ-2" in response.flagged_item_ids
    assert "DESC-2" in response.flagged_item_ids

    by_id = {v.item_id: v for v in response.item_verdicts}
    assert by_id["MCQ-1"].verdict == "SUPPORTED"
    assert by_id["MCQ-2"].verdict == "UNSUPPORTED"
    assert by_id["MCQ-2"].citation_valid is False
    assert by_id["MCQ-2"].recommended_action == "REJECT"
    assert by_id["DESC-2"].verdict == "UNSUPPORTED"
    assert by_id["DESC-2"].citation_valid is False


def test_a2a_client_handles_unreachable_server_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    default_client = A2ASpecialistClient()
    assert default_client.timeout_seconds == 120.0

    unused_port = _find_free_port()
    dead_client = A2ASpecialistClient(base_url=f"http://127.0.0.1:{unused_port}", timeout_seconds=5.0)
    with pytest.raises(A2AConnectionError):
        dead_client.discover_agent_card()

    # Local stalling TCP server to verify timeout error handling cleanly
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    stall_port = int(srv.getsockname()[1])
    stop_event = threading.Event()

    def _accept_and_stall() -> None:
        try:
            srv.settimeout(1.0)
            while not stop_event.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                time.sleep(0.8)
                conn.close()
        finally:
            srv.close()

    t = threading.Thread(target=_accept_and_stall, daemon=True)
    t.start()
    try:
        slow_client = A2ASpecialistClient(base_url=f"http://127.0.0.1:{stall_port}", timeout_seconds=0.2)
        with pytest.raises(A2ATimeoutError):
            slow_client.discover_agent_card()
    finally:
        stop_event.set()
        t.join(timeout=2.0)

    # Verify A2AClientTimeoutError during send_message maps to A2ATimeoutError (not A2AProtocolError)
    from a2a.client.errors import A2AClientTimeoutError

    class _FakeResolver:
        def __init__(self, **_: object) -> None:
            pass

        async def get_agent_card(self) -> object:
            return object()

    class _TimeoutA2AClient:
        async def send_message(self, *_: object, **__: object):
            if False:
                yield None
            raise A2AClientTimeoutError("Client Request timed out")

        async def close(self) -> None:
            return None

    class _FakeClientFactory:
        def __init__(self, *_: object, **__: object) -> None:
            pass

        def create(self, *_: object) -> _TimeoutA2AClient:
            return _TimeoutA2AClient()

    monkeypatch.setattr("src.a2a_specialist.client.A2ACardResolver", _FakeResolver)
    monkeypatch.setattr("src.a2a_specialist.client.ClientFactory", _FakeClientFactory)
    req = A2AVerificationRequest(topic="Timeout test", verification_mode="heuristic")
    with pytest.raises(A2ATimeoutError):
        default_client.verify(req)


def test_a2a_groq_verifier_wiring_and_structured_response(
    monkeypatch: pytest.MonkeyPatch,
    sample_passages: list[dict],
) -> None:
    """Verify A2A specialist routes verification calls through Groq's OpenAI-compatible API."""
    import json
    import httpx
    from openai import OpenAI
    from src.a2a_specialist.verifier_logic import run_specialist_verification

    captured: dict[str, str] = {}

    def _mock_groq_handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        body = json.loads(request.content.decode("utf-8"))
        captured["model"] = body["model"]
        payload = {
            "specialist_name": "Academic Evidence & Citation Specialist",
            "protocol": "A2A",
            "mode_used": "groq",
            "overall_status": "APPROVED",
            "item_verdicts": [
                {
                    "item_id": "NOTE-1",
                    "item_type": "note_section",
                    "verdict": "SUPPORTED",
                    "citation_valid": True,
                    "answer_accurate": True,
                    "relevant_sources": ["[operating_systems_scheduling.pdf, p. 3]"],
                    "supporting_evidence": "Four Coffman conditions.",
                    "reasoning": "Verified against passage.",
                    "recommended_action": "KEEP",
                }
            ],
            "flagged_item_ids": [],
            "summary": "Verified via Groq mock.",
        }
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(payload)},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    mock_openai = OpenAI(
        api_key="gsk-mock-key",
        base_url="https://api.groq.com/openai/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(_mock_groq_handler)),
    )
    monkeypatch.setattr("src.llm.groq_factory.get_groq_client", lambda **_: mock_openai)

    req = A2AVerificationRequest(
        topic="Deadlock Coffman Conditions",
        passages=sample_passages,
        study_notes={"topic": "Deadlocks", "sections": [{"section_id": "NOTE-1", "heading": "Deadlock", "explanation": "Four conditions", "citations": ["[operating_systems_scheduling.pdf, p. 3]"]}]},
        quiz={"topic": "Deadlocks", "mcqs": [], "descriptive_questions": []},
        verification_mode="groq",
    )
    res = run_specialist_verification(req)
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured["model"] == "openai/gpt-oss-120b"
    assert res.mode_used == "groq"
    assert res.protocol == "A2A"
    assert res.overall_status == "APPROVED"
