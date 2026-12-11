"""n8n webhook client enforcing teacher approval before triggering email automation."""

from __future__ import annotations

import html
from typing import Any, Optional

import httpx
from pydantic import BaseModel, Field

from config.settings import get_settings


class N8nClientError(RuntimeError):
    """Base error for n8n integration failures."""


class UnapprovedOutputError(N8nClientError):
    """Raised when attempting to dispatch unapproved or rejected outputs."""


class N8nConfigError(N8nClientError):
    """Raised when required n8n webhook URL or recipient configuration is missing."""


class N8nWebhookError(N8nClientError):
    """Raised when the n8n webhook returns an error status or cannot be reached."""


class N8nTimeoutError(N8nClientError):
    """Raised when the n8n webhook request times out."""


class N8nDispatchResult(BaseModel):
    """Structured result returned after sending an approved package to n8n/SMTP."""

    status: str = "EMAIL_SENT"
    run_id: str
    recipient: str
    subject: str
    http_status: Optional[int] = None
    response_body: dict[str, Any] = Field(default_factory=dict)


def format_email_subject_and_body(final_output: dict[str, Any]) -> tuple[str, str, str]:
    """Render subject, plain-text, and HTML email content embedding run_id."""
    run_id = str(final_output.get("run_id", "")).strip()
    topic = str(final_output.get("topic", "Course Study Material")).strip()
    teacher_name = str(final_output.get("teacher_name", "Course Instructor"))
    teacher_feedback = str(final_output.get("teacher_feedback", "") or "None")
    study_notes = final_output.get("study_notes") or {}
    quiz = final_output.get("quiz") or {}
    citations = list(final_output.get("citations") or [])

    subject = f"[Study Material & Quiz] {topic} [Run-ID: {run_id}]"

    lines: list[str] = [
        f"Run ID: {run_id}",
        f"Topic: {topic}",
        f"Approval Status: {final_output.get('status')}",
        f"Approved By: {teacher_name}",
        f"Teacher Feedback: {teacher_feedback}",
        "",
        "=== STUDY NOTES ===",
        str(study_notes.get("overview", "")),
        "",
    ]

    for sec in study_notes.get("sections", []):
        lines.append(f"## {sec.get('heading', sec.get('section_id', 'Section'))}")
        lines.append(str(sec.get("explanation", "")))
        for kp in sec.get("key_points", []):
            lines.append(f"  - {kp}")
        sec_cits = sec.get("citations", [])
        if sec_cits:
            lines.append(f"  Citations: {', '.join(str(c) for c in sec_cits)}")
        lines.append("")

    if study_notes.get("key_terms"):
        lines.append("Key Terms:")
        for term in study_notes.get("key_terms", []):
            lines.append(
                f"  * {term.get('term')}: {term.get('definition')} ({term.get('citation', '')})"
            )
        lines.append("")

    lines.append("=== MULTIPLE CHOICE QUESTIONS ===")
    for mcq in quiz.get("mcqs", []):
        lines.append(f"{mcq.get('question_id', 'MCQ')}: {mcq.get('question', '')}")
        for idx, opt in enumerate(mcq.get("options", [])):
            lines.append(f"  {chr(65 + idx)}. {opt}")
        lines.append(f"  Correct Answer: {mcq.get('correct_answer', '')}")
        lines.append(f"  Explanation: {mcq.get('explanation', '')} {mcq.get('citation', '')}")
        lines.append("")

    lines.append("=== DESCRIPTIVE QUESTIONS ===")
    for desc in quiz.get("descriptive_questions", []):
        lines.append(f"{desc.get('question_id', 'DESC')}: {desc.get('question', '')}")
        lines.append(f"  Model Answer: {desc.get('model_answer', '')} {desc.get('citation', '')}")
        if desc.get("grading_points"):
            lines.append(
                f"  Grading Points: {'; '.join(str(gp) for gp in desc.get('grading_points', []))}"
            )
        lines.append("")

    lines.append(f"Sources Cited: {', '.join(str(c) for c in citations) or 'None'}")

    text_body = "\n".join(lines)
    escaped = html.escape(text_body)
    html_body = (
        f"<html><body>"
        f"<h2>{html.escape(topic)}</h2>"
        f"<p><strong>Run-ID:</strong> <code>{html.escape(run_id)}</code><br/>"
        f"<strong>Approved By:</strong> {html.escape(teacher_name)}<br/>"
        f"<strong>Feedback:</strong> {html.escape(teacher_feedback)}</p>"
        f"<pre style='font-family: Arial, sans-serif; white-space: pre-wrap;'>{escaped}</pre>"
        f"</body></html>"
    )
    return subject, text_body, html_body


def build_n8n_webhook_payload(
    final_output: dict[str, Any],
    recipient: Optional[str] = None,
) -> dict[str, Any]:
    """Validate teacher approval and assemble the JSON payload for n8n."""
    if not isinstance(final_output, dict):
        raise UnapprovedOutputError("final_output must be a dictionary.")

    status = final_output.get("status")
    if status != "APPROVED":
        raise UnapprovedOutputError(
            f"Refusing to dispatch output with status='{status}'. Only teacher-APPROVED outputs may be sent."
        )

    run_id = str(final_output.get("run_id", "")).strip()
    if not run_id:
        raise UnapprovedOutputError("Approved output is missing a unique run_id.")

    study_notes = final_output.get("study_notes")
    quiz = final_output.get("quiz")
    if not study_notes or not quiz:
        raise UnapprovedOutputError("Approved output must contain both study_notes and quiz.")

    target_recipient = (recipient or get_settings().email_recipient or "").strip()
    if not target_recipient or "@" not in target_recipient:
        raise N8nConfigError("A valid recipient email address is required (set EMAIL_RECIPIENT or pass recipient).")

    subject, text_body, html_body = format_email_subject_and_body(final_output)

    return {
        "run_id": run_id,
        "status": "APPROVED",
        "topic": final_output.get("topic", ""),
        "recipient": target_recipient,
        "subject": subject,
        "text_body": text_body,
        "html_body": html_body,
        "teacher_name": final_output.get("teacher_name", "Course Instructor"),
        "teacher_feedback": final_output.get("teacher_feedback", ""),
        "study_notes": study_notes,
        "quiz": quiz,
        "citations": final_output.get("citations", []),
        "crew_review": final_output.get("crew_review", {}),
        "a2a_verdict": final_output.get("a2a_verdict", {}),
        "conflicts": final_output.get("conflicts", []),
        "revision_attempts": final_output.get("revision_attempts", 0),
        "finalized_at": final_output.get("finalized_at", ""),
    }


class N8nWebhookClient:
    """HTTP client posting teacher-approved study packages to an n8n webhook."""

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        webhook_secret: Optional[str] = None,
        timeout_seconds: float = 30.0,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        settings = get_settings()
        self.webhook_url = (webhook_url if webhook_url is not None else settings.n8n_webhook_url).strip()
        self.webhook_secret = (
            webhook_secret if webhook_secret is not None else settings.n8n_webhook_secret
        ).strip()
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    def send_approved_output(
        self,
        final_output: dict[str, Any],
        recipient: Optional[str] = None,
    ) -> N8nDispatchResult:
        """Validate teacher approval and trigger the n8n webhook workflow."""
        payload = build_n8n_webhook_payload(final_output, recipient=recipient)

        if not self.webhook_url or "your-n8n-instance.example.com" in self.webhook_url:
            raise N8nConfigError(
                "N8N_WEBHOOK_URL is not configured. Set a live n8n webhook URL in .env or Colab Secrets."
            )

        headers = {"Content-Type": "application/json"}
        if self.webhook_secret:
            headers["X-Webhook-Secret"] = self.webhook_secret

        try:
            if self._http_client is not None:
                response = self._http_client.post(
                    self.webhook_url,
                    json=payload,
                    headers=headers,
                    timeout=self.timeout_seconds,
                )
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    response = client.post(self.webhook_url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise N8nTimeoutError(
                f"n8n webhook timed out after {self.timeout_seconds}s: {self.webhook_url}"
            ) from exc
        except httpx.HTTPError as exc:
            raise N8nWebhookError(f"Failed to connect to n8n webhook {self.webhook_url}: {exc}") from exc

        if response.status_code >= 400:
            raise N8nWebhookError(
                f"n8n webhook returned HTTP {response.status_code}: {response.text[:300]}"
            )

        try:
            body = response.json() if response.content else {}
        except Exception:
            body = {"raw_text": response.text}

        if isinstance(body, dict) and body.get("status") == "REJECTED_BY_N8N":
            raise N8nWebhookError(f"n8n rejected payload: {body.get('errors')}")

        return N8nDispatchResult(
            status="EMAIL_SENT",
            run_id=payload["run_id"],
            recipient=payload["recipient"],
            subject=payload["subject"],
            http_status=response.status_code,
            response_body=body if isinstance(body, dict) else {"data": body},
        )
