"""Phase 5 tests: n8n workflow JSON, webhook client, SQLite logging, and IMAP receipt verification."""

from __future__ import annotations

from email.message import EmailMessage
import json
import os
from pathlib import Path
import sys
from typing import Any

import httpx
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from src.integrations import (
    DeliveryPipeline,
    DirectSMTPSender,
    ExecutionLogRecord,
    ExecutionLogger,
    IMAPEmailVerifier,
    N8nTimeoutError,
    N8nWebhookClient,
    N8nWebhookError,
    UnapprovedOutputError,
    build_n8n_webhook_payload,
)


def _make_approved_output(run_id: str = "run-abc12345") -> dict[str, Any]:
    return {
        "status": "APPROVED",
        "run_id": run_id,
        "topic": "Coffman Deadlock Conditions",
        "teacher_name": "Dr. Rao",
        "teacher_feedback": "All citations verified.",
        "study_notes": {
            "topic": "Coffman Deadlock Conditions",
            "overview": "Four conditions must hold simultaneously for deadlock.",
            "sections": [
                {
                    "section_id": "NOTE-1",
                    "heading": "Four Coffman Conditions",
                    "explanation": "Mutual Exclusion, Hold and Wait, No Preemption, Circular Wait.",
                    "key_points": ["Circular Wait can be broken via ordering."],
                    "citations": ["[operating_systems_scheduling.pdf, p. 3]"],
                }
            ],
            "key_terms": [],
        },
        "quiz": {
            "topic": "Coffman Deadlock Conditions",
            "mcqs": [
                {
                    "question_id": "MCQ-1",
                    "question": "Which condition is broken by global resource ordering?",
                    "options": ["Mutual Exclusion", "Hold and Wait", "No Preemption", "Circular Wait"],
                    "correct_answer": "Circular Wait",
                    "explanation": "Global ordering prevents cycles.",
                    "source": "operating_systems_scheduling.pdf",
                    "page": 3,
                    "citation": "[operating_systems_scheduling.pdf, p. 3]",
                }
            ],
            "descriptive_questions": [],
        },
        "citations": ["[operating_systems_scheduling.pdf, p. 3]"],
        "conflicts": [],
        "revision_attempts": 0,
        "finalized_at": "2026-12-11T15:00:00+00:00",
    }


def _build_raw_rfc822(subject: str, body: str, to_addr: str = "teacher@example.com") -> bytes:
    msg = EmailMessage()
    msg["From"] = "sender@example.com"
    msg["To"] = to_addr
    msg["Subject"] = subject
    msg["Date"] = "Fri, 11 Dec 2026 15:05:00 +0000"
    msg.set_content(body)
    return msg.as_bytes()


class MockIMAPConnection:
    """In-memory IMAP4_SSL test double exercising real IMAPEmailVerifier search/fetch/MIME logic."""

    def __init__(self, messages: list[bytes], fail_login: bool = False) -> None:
        self._messages = messages
        self._fail_login = fail_login
        self.logged_out = False

    def login(self, user: str, password: str) -> tuple[str, list[bytes]]:
        if self._fail_login:
            raise RuntimeError("Invalid IMAP credentials")
        return ("OK", [b"Logged in"])

    def select(self, mailbox: str = "INBOX", readonly: bool = True) -> tuple[str, list[bytes]]:
        return ("OK", [str(len(self._messages)).encode("ascii")])

    def search(self, charset: Any, *criteria: str) -> tuple[str, list[bytes]]:
        if criteria == ("ALL",):
            ids = b" ".join(str(i).encode("ascii") for i in range(1, len(self._messages) + 1))
            return ("OK", [ids])
        if len(criteria) == 3 and criteria[0] == "HEADER" and criteria[1] == "Subject":
            needle = criteria[2].encode("utf-8")
            matched = [
                str(idx).encode("ascii")
                for idx, raw in enumerate(self._messages, start=1)
                if needle in raw
            ]
            return ("OK", [b" ".join(matched)])
        return ("OK", [b""])

    def fetch(self, msg_num: bytes, parts: str) -> tuple[str, list[tuple[bytes, bytes]]]:
        index = int(msg_num.decode("ascii")) - 1
        return ("OK", [(b"1 (RFC822)", self._messages[index])])

    def logout(self) -> tuple[str, list[bytes]]:
        self.logged_out = True
        return ("BYE", [b"Logout"])


def test_n8n_workflow_json_is_valid_and_complete() -> None:
    workflow_path = PROJECT_ROOT / "n8n" / "study_material_workflow.json"
    assert workflow_path.exists()
    data = json.loads(workflow_path.read_text(encoding="utf-8"))

    node_names = {node["name"] for node in data["nodes"]}
    assert {
        "Webhook Trigger",
        "Validate Payload",
        "Is Payload Approved?",
        "Format Approved Output",
        "Record Execution",
        "Send Email",
        "Respond to Webhook",
        "Reject Unapproved Payload",
    }.issubset(node_names)
    assert "Webhook Trigger" in data["connections"]
    assert "Send Email" in data["connections"]


def test_webhook_payload_validation_and_unapproved_rejection() -> None:
    approved = _make_approved_output("run-valid-01")
    payload = build_n8n_webhook_payload(approved, recipient="teacher@example.com")
    assert payload["run_id"] == "run-valid-01"
    assert "[Run-ID: run-valid-01]" in payload["subject"]
    assert "run-valid-01" in payload["text_body"]
    assert "run-valid-01" in payload["html_body"]

    for bad_status in ("PENDING", "REJECTED", "REVISION_REQUESTED"):
        bad = {**_make_approved_output("run-bad-01"), "status": bad_status}
        with pytest.raises(UnapprovedOutputError):
            build_n8n_webhook_payload(bad, recipient="teacher@example.com")


def test_execution_logger_persists_all_required_fields(tmp_path: Path) -> None:
    db_file = tmp_path / "logs.db"
    logger = ExecutionLogger(db_path=db_file)

    record = ExecutionLogRecord(
        run_id="run-log-01",
        topic="CPU Scheduling",
        generation_status="COMPLETED",
        teacher_approval_status="APPROVED",
        email_status="EMAIL_SENT",
        recipient="teacher@example.com",
        execution_result={"mcq_count": 3, "revision_attempts": 1},
    )
    logger.record_execution(record)
    logger.update_email_status("run-log-01", "EMAIL_RECEIVED", details={"matched_uid": "42"})

    # Re-open from disk to prove SQLite persistence
    reloaded = ExecutionLogger(db_path=db_file).get_by_run_id("run-log-01")
    assert reloaded is not None
    assert reloaded.run_id == "run-log-01"
    assert reloaded.topic == "CPU Scheduling"
    assert reloaded.generation_status == "COMPLETED"
    assert reloaded.teacher_approval_status == "APPROVED"
    assert reloaded.email_status == "EMAIL_RECEIVED"
    assert reloaded.recipient == "teacher@example.com"
    assert reloaded.execution_result["matched_uid"] == "42"
    assert len(ExecutionLogger(db_path=db_file).list_recent()) == 1


def test_n8n_webhook_client_success_error_and_timeout() -> None:
    approved = _make_approved_output("run-hook-01")

    # 1. Success response
    captured_payload: dict[str, Any] = {}

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        captured_payload = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"status": "EMAIL_SENT", "run_id": captured_payload["run_id"]})

    client_ok = N8nWebhookClient(
        webhook_url="https://n8n.local/webhook/study-material",
        http_client=httpx.Client(transport=httpx.MockTransport(_ok_handler)),
    )
    res = client_ok.send_approved_output(approved, recipient="teacher@example.com")
    assert res.status == "EMAIL_SENT"
    assert res.run_id == "run-hook-01"
    assert captured_payload["status"] == "APPROVED"

    # 2. HTTP 500 error
    client_500 = N8nWebhookClient(
        webhook_url="https://n8n.local/webhook/study-material",
        http_client=httpx.Client(
            transport=httpx.MockTransport(lambda req: httpx.Response(500, text="SMTP relay down"))
        ),
    )
    with pytest.raises(N8nWebhookError, match="HTTP 500"):
        client_500.send_approved_output(approved, recipient="teacher@example.com")

    # 3. Timeout error
    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Webhook timed out", request=request)

    client_timeout = N8nWebhookClient(
        webhook_url="https://n8n.local/webhook/study-material",
        http_client=httpx.Client(transport=httpx.MockTransport(_timeout_handler)),
    )
    with pytest.raises(N8nTimeoutError):
        client_timeout.send_approved_output(approved, recipient="teacher@example.com")


def test_imap_receipt_verifier_run_id_matching_and_failures() -> None:
    unrelated = _build_raw_rfc822(
        "[Study Material & Quiz] Other [Run-ID: run-other-999]",
        "Body for run-other-999",
    )
    matching = _build_raw_rfc822(
        "[Study Material & Quiz] Deadlocks [Run-ID: run-match-777]",
        "Run ID: run-match-777\nApproved By: Dr. Rao",
    )

    # 1. Exact run_id match -> EMAIL_RECEIVED
    verifier_ok = IMAPEmailVerifier(
        imap_host="imap.gmail.com",
        imap_port=993,
        imap_user="inbox@example.com",
        imap_password="app-password",
        imap_factory=lambda h, p: MockIMAPConnection([unrelated, matching]),
    )
    res_ok = verifier_ok.verify_receipt(
        "run-match-777",
        recipient="inbox@example.com",
        timeout_seconds=1.0,
        poll_interval_seconds=0.1,
    )
    assert res_ok.status == "EMAIL_RECEIVED"
    assert res_ok.matched_uid == "2"
    assert "run-match-777" in res_ok.matched_subject

    # 2. Wrong run_id -> EMAIL_VERIFICATION_FAILED
    res_missing = verifier_ok.verify_receipt(
        "run-nonexistent-000",
        recipient="inbox@example.com",
        timeout_seconds=0.2,
        poll_interval_seconds=0.1,
    )
    assert res_missing.status == "EMAIL_VERIFICATION_FAILED"

    # 3. Auth failure -> EMAIL_VERIFICATION_FAILED
    verifier_auth_fail = IMAPEmailVerifier(
        imap_host="imap.gmail.com",
        imap_port=993,
        imap_user="inbox@example.com",
        imap_password="bad-password",
        imap_factory=lambda h, p: MockIMAPConnection([], fail_login=True),
    )
    res_auth = verifier_auth_fail.verify_receipt(
        "run-match-777",
        timeout_seconds=0.1,
        poll_interval_seconds=0.1,
    )
    assert res_auth.status == "EMAIL_VERIFICATION_FAILED"
    assert "Invalid IMAP credentials" in res_auth.details


def test_delivery_pipeline_blocks_rejected_and_logs_verified_delivery(tmp_path: Path) -> None:
    logger = ExecutionLogger(db_path=tmp_path / "pipeline.db")

    # 1. Rejected output must NOT be sent and must be logged as NOT_SENT
    rejected = {**_make_approved_output("run-rej-01"), "status": "REJECTED"}
    pipeline = DeliveryPipeline(logger=logger)
    with pytest.raises(UnapprovedOutputError):
        pipeline.execute(rejected, recipient="teacher@example.com")

    rej_record = logger.get_by_run_id("run-rej-01")
    assert rej_record is not None
    assert rej_record.teacher_approval_status == "REJECTED"
    assert rej_record.email_status == "NOT_SENT"

    # 2. Approved output -> mocked n8n webhook -> mocked IMAP verification -> EMAIL_RECEIVED
    approved = _make_approved_output("run-pipe-99")
    delivered_email = _build_raw_rfc822(
        "[Study Material & Quiz] Coffman Deadlock Conditions [Run-ID: run-pipe-99]",
        "Run ID: run-pipe-99\nApproved study notes and quiz.",
    )
    n8n_client = N8nWebhookClient(
        webhook_url="https://n8n.local/webhook/study-material",
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json={"status": "EMAIL_SENT", "run_id": "run-pipe-99"})
            )
        ),
    )
    verifier = IMAPEmailVerifier(
        imap_host="imap.gmail.com",
        imap_port=993,
        imap_user="teacher@example.com",
        imap_password="app-password",
        imap_factory=lambda h, p: MockIMAPConnection([delivered_email]),
    )
    pipeline_ok = DeliveryPipeline(logger=logger, n8n_client=n8n_client, email_verifier=verifier)
    result = pipeline_ok.execute(
        approved,
        recipient="teacher@example.com",
        transport="n8n",
        verify_inbox=True,
        verify_timeout_seconds=1.0,
        verify_poll_interval_seconds=0.1,
    )
    assert result.email_status == "EMAIL_RECEIVED"
    assert result.dispatch is not None and result.dispatch.status == "EMAIL_SENT"
    assert result.verification is not None and result.verification.status == "EMAIL_RECEIVED"
    assert logger.get_by_run_id("run-pipe-99").email_status == "EMAIL_RECEIVED"

    # 3. Webhook failure -> EMAIL_FAILED logged
    failing_n8n = N8nWebhookClient(
        webhook_url="https://n8n.local/webhook/study-material",
        http_client=httpx.Client(
            transport=httpx.MockTransport(lambda req: httpx.Response(502, text="Bad Gateway"))
        ),
    )
    pipeline_fail = DeliveryPipeline(logger=logger, n8n_client=failing_n8n, email_verifier=verifier)
    approved_fail = _make_approved_output("run-fail-55")
    res_fail = pipeline_fail.execute(approved_fail, recipient="teacher@example.com", verify_inbox=True)
    assert res_fail.email_status == "EMAIL_FAILED"
    assert "HTTP 502" in res_fail.error
    assert logger.get_by_run_id("run-fail-55").email_status == "EMAIL_FAILED"


def test_direct_smtp_sender_with_mock_smtp() -> None:
    sent_messages: list[EmailMessage] = []

    class _MockSMTP:
        def __init__(self, host: str, port: int) -> None:
            self.host = host
            self.port = port

        def __enter__(self) -> "_MockSMTP":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def login(self, user: str, password: str) -> None:
            assert user == "sender@gmail.com"
            assert password == "secret-app-pw"

        def send_message(self, msg: EmailMessage) -> None:
            sent_messages.append(msg)

    sender = DirectSMTPSender(
        smtp_host="smtp.gmail.com",
        smtp_port=465,
        smtp_user="sender@gmail.com",
        smtp_password="secret-app-pw",
        smtp_factory=_MockSMTP,
    )
    res = sender.send_approved_output(_make_approved_output("run-smtp-12"), recipient="teacher@example.com")
    assert res.status == "EMAIL_SENT"
    assert len(sent_messages) == 1
    assert "run-smtp-12" in sent_messages[0]["Subject"]


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_EMAIL_TESTS") != "1",
    reason="Live email delivery & IMAP receipt test requires RUN_LIVE_EMAIL_TESTS=1 and real credentials.",
)
def test_live_n8n_and_imap_receipt_if_configured(tmp_path: Path) -> None:
    """Real end-to-end n8n webhook + Gmail/SMTP + IMAP inbox receipt test."""
    settings = get_settings()
    assert settings.email_recipient, "EMAIL_RECIPIENT must be set."
    assert settings.imap_user and settings.imap_password, "IMAP_USER and IMAP_PASSWORD must be set."

    run_id = f"run-live-{os.getpid()}"
    pipeline = DeliveryPipeline(logger=ExecutionLogger(db_path=tmp_path / "live_logs.db"))
    transport = "n8n" if settings.n8n_webhook_url and "example.com" not in settings.n8n_webhook_url else "smtp"
    result = pipeline.execute(
        _make_approved_output(run_id),
        recipient=settings.email_recipient,
        transport=transport,  # type: ignore[arg-type]
        verify_inbox=True,
        verify_timeout_seconds=45.0,
        verify_poll_interval_seconds=3.0,
    )
    assert result.email_status == "EMAIL_RECEIVED", f"Live verification failed: {result.model_dump()}"
