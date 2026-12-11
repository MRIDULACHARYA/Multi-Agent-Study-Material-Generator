"""End-to-end delivery pipeline combining persistent logging, n8n/SMTP dispatch, and IMAP verification."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from src.integrations.email_verifier import EmailVerificationResult, IMAPEmailVerifier
from src.integrations.execution_logger import ExecutionLogRecord, ExecutionLogger
from src.integrations.n8n_client import (
    N8nClientError,
    N8nDispatchResult,
    N8nWebhookClient,
    UnapprovedOutputError,
)
from src.integrations.smtp_sender import DirectSMTPSender


class DeliveryPipelineResult(BaseModel):
    """Combined audit result of logging, dispatch, and IMAP receipt verification."""

    run_id: str
    email_status: str
    dispatch: Optional[N8nDispatchResult] = None
    verification: Optional[EmailVerificationResult] = None
    log_record: ExecutionLogRecord
    error: str = ""


class DeliveryPipeline:
    """Coordinates persistent execution logging, n8n/SMTP dispatch, and IMAP inbox verification."""

    def __init__(
        self,
        logger: Optional[ExecutionLogger] = None,
        n8n_client: Optional[N8nWebhookClient] = None,
        smtp_sender: Optional[DirectSMTPSender] = None,
        email_verifier: Optional[IMAPEmailVerifier] = None,
    ) -> None:
        self.logger = logger or ExecutionLogger()
        self.n8n_client = n8n_client or N8nWebhookClient()
        self.smtp_sender = smtp_sender or DirectSMTPSender()
        self.email_verifier = email_verifier or IMAPEmailVerifier()

    def execute(
        self,
        final_output: dict[str, Any],
        recipient: str,
        transport: Literal["n8n", "smtp"] = "n8n",
        verify_inbox: bool = True,
        verify_timeout_seconds: float = 30.0,
        verify_poll_interval_seconds: float = 3.0,
    ) -> DeliveryPipelineResult:
        """Log, dispatch approved output via n8n or SMTP, and verify inbox arrival."""
        run_id = str(final_output.get("run_id") or "unknown-run")
        topic = str(final_output.get("topic") or "Untitled Topic")
        approval_status = str(final_output.get("status") or "PENDING")

        quiz = final_output.get("quiz") or {}
        summary_meta: dict[str, Any] = {
            "mcq_count": len(quiz.get("mcqs", [])) if isinstance(quiz, dict) else 0,
            "descriptive_count": (
                len(quiz.get("descriptive_questions", [])) if isinstance(quiz, dict) else 0
            ),
            "citation_count": len(final_output.get("citations") or []),
            "revision_attempts": final_output.get("revision_attempts", 0),
            "conflicts_count": len(final_output.get("conflicts") or []),
            "transport": transport,
        }

        record = self.logger.record_execution(
            ExecutionLogRecord(
                run_id=run_id,
                topic=topic,
                generation_status="COMPLETED" if final_output.get("study_notes") else "REJECTED_OR_EMPTY",
                teacher_approval_status=approval_status,
                email_status="NOT_SENT",
                recipient=recipient,
                execution_result=summary_meta,
            )
        )

        # Enforce approval gate before any network dispatch
        if approval_status != "APPROVED":
            err = f"Output for run_id='{run_id}' has status='{approval_status}' and cannot be emailed."
            updated = self.logger.update_email_status(
                run_id,
                "NOT_SENT",
                details={"blocked_reason": err},
            )
            raise UnapprovedOutputError(err)

        try:
            if transport == "smtp":
                dispatch_result = self.smtp_sender.send_approved_output(
                    final_output, recipient=recipient
                )
            else:
                dispatch_result = self.n8n_client.send_approved_output(
                    final_output, recipient=recipient
                )
        except N8nClientError as exc:
            updated = self.logger.update_email_status(
                run_id,
                "EMAIL_FAILED",
                details={"dispatch_error": str(exc)},
            )
            return DeliveryPipelineResult(
                run_id=run_id,
                email_status="EMAIL_FAILED",
                dispatch=None,
                verification=None,
                log_record=updated,
                error=str(exc),
            )

        updated = self.logger.update_email_status(
            run_id,
            "EMAIL_SENT",
            details={
                "subject": dispatch_result.subject,
                "dispatch_response": dispatch_result.response_body,
            },
        )

        if not verify_inbox:
            return DeliveryPipelineResult(
                run_id=run_id,
                email_status="EMAIL_SENT",
                dispatch=dispatch_result,
                verification=None,
                log_record=updated,
            )

        verification = self.email_verifier.verify_receipt(
            run_id=run_id,
            recipient=recipient,
            timeout_seconds=verify_timeout_seconds,
            poll_interval_seconds=verify_poll_interval_seconds,
        )
        updated = self.logger.update_email_status(
            run_id,
            verification.status,
            details={"verification": verification.model_dump()},
        )
        return DeliveryPipelineResult(
            run_id=run_id,
            email_status=verification.status,
            dispatch=dispatch_result,
            verification=verification,
            log_record=updated,
        )
