"""Sample Phase 5 script demonstrating logging, n8n/SMTP delivery, and IMAP verification."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from src.integrations import DeliveryPipeline


def _sample_approved_package(run_id: str) -> dict:
    return {
        "status": "APPROVED",
        "run_id": run_id,
        "topic": "Deadlocks and the Four Coffman Conditions",
        "teacher_name": "Prof. Instructor",
        "teacher_feedback": "Verified against course PDFs.",
        "study_notes": {
            "topic": "Deadlocks and the Four Coffman Conditions",
            "overview": "Deadlock requires four simultaneous conditions: Mutual Exclusion, Hold and Wait, No Preemption, and Circular Wait.",
            "sections": [
                {
                    "section_id": "NOTE-1",
                    "heading": "Coffman Conditions",
                    "explanation": "Breaking Circular Wait via global resource ordering prevents deadlock.",
                    "key_points": ["Mutual Exclusion", "Hold and Wait", "No Preemption", "Circular Wait"],
                    "citations": ["[operating_systems_scheduling.pdf, p. 3]"],
                }
            ],
            "key_terms": [],
        },
        "quiz": {
            "topic": "Deadlocks and the Four Coffman Conditions",
            "mcqs": [
                {
                    "question_id": "MCQ-1",
                    "question": "Which Coffman condition is broken by global resource ordering?",
                    "options": ["Mutual Exclusion", "Hold and Wait", "No Preemption", "Circular Wait"],
                    "correct_answer": "Circular Wait",
                    "explanation": "Global resource ordering eliminates circular wait cycles.",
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 n8n/email delivery and IMAP verification.")
    parser.add_argument("--transport", choices=["n8n", "smtp"], default="n8n")
    parser.add_argument("--recipient", default=get_settings().email_recipient)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    run_id = f"run-{uuid.uuid4().hex[:10]}"
    approved = _sample_approved_package(run_id)
    pipeline = DeliveryPipeline()

    result = pipeline.execute(
        final_output=approved,
        recipient=args.recipient,
        transport=args.transport,
        verify_inbox=True,
        verify_timeout_seconds=args.timeout,
    )
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
