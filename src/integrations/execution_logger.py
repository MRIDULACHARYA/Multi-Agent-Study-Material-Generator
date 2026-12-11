"""Persistent SQLite execution logger for generation, approval, and email delivery audit trails."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Optional

from pydantic import BaseModel, Field

from config.settings import get_settings


class ExecutionLogRecord(BaseModel):
    """Structured audit log entry stored in SQLite."""

    run_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    topic: str
    generation_status: str
    teacher_approval_status: str
    email_status: str = "NOT_SENT"
    recipient: str = ""
    execution_result: dict[str, Any] = Field(default_factory=dict)


class ExecutionLogger:
    """SQLite-backed persistent execution and delivery logger."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = Path(db_path) if db_path else get_settings().execution_log_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS execution_logs (
                    run_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    generation_status TEXT NOT NULL,
                    teacher_approval_status TEXT NOT NULL,
                    email_status TEXT NOT NULL,
                    recipient TEXT NOT NULL,
                    execution_result_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def record_execution(self, record: ExecutionLogRecord) -> ExecutionLogRecord:
        """Insert or update a complete execution record keyed by run_id."""
        payload_json = json.dumps(record.execution_result, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO execution_logs (
                    run_id, timestamp, topic, generation_status,
                    teacher_approval_status, email_status, recipient, execution_result_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    timestamp = excluded.timestamp,
                    topic = excluded.topic,
                    generation_status = excluded.generation_status,
                    teacher_approval_status = excluded.teacher_approval_status,
                    email_status = excluded.email_status,
                    recipient = excluded.recipient,
                    execution_result_json = excluded.execution_result_json
                """,
                (
                    record.run_id,
                    record.timestamp,
                    record.topic,
                    record.generation_status,
                    record.teacher_approval_status,
                    record.email_status,
                    record.recipient,
                    payload_json,
                ),
            )
            conn.commit()
        return record

    def update_email_status(
        self,
        run_id: str,
        email_status: str,
        details: Optional[dict[str, Any]] = None,
    ) -> ExecutionLogRecord:
        """Update email_status and merge email verification/delivery metadata for a run_id."""
        existing = self.get_by_run_id(run_id)
        if existing is None:
            raise KeyError(f"Execution log record not found for run_id='{run_id}'.")

        merged_result = dict(existing.execution_result)
        if details:
            merged_result.update(details)

        updated = existing.model_copy(
            update={
                "email_status": email_status,
                "execution_result": merged_result,
            }
        )
        return self.record_execution(updated)

    def get_by_run_id(self, run_id: str) -> Optional[ExecutionLogRecord]:
        """Fetch a single execution record by run_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM execution_logs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return ExecutionLogRecord(
            run_id=row["run_id"],
            timestamp=row["timestamp"],
            topic=row["topic"],
            generation_status=row["generation_status"],
            teacher_approval_status=row["teacher_approval_status"],
            email_status=row["email_status"],
            recipient=row["recipient"],
            execution_result=json.loads(row["execution_result_json"]),
        )

    def list_recent(self, limit: int = 50) -> list[ExecutionLogRecord]:
        """Return the most recent execution records."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM execution_logs ORDER BY timestamp DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [
            ExecutionLogRecord(
                run_id=row["run_id"],
                timestamp=row["timestamp"],
                topic=row["topic"],
                generation_status=row["generation_status"],
                teacher_approval_status=row["teacher_approval_status"],
                email_status=row["email_status"],
                recipient=row["recipient"],
                execution_result=json.loads(row["execution_result_json"]),
            )
            for row in rows
        ]
